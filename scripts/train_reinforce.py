"""CLI R1 pour entraîner et évaluer REINFORCE avec une factory Gymnasium.

Exemple :
python scripts/train_reinforce.py \
  --train-env-factory mon_projet.env:create_train_env \
  --eval-env-factory mon_projet.env:create_validation_env \
  --episodes 1000 --eval-episodes 100 --output-dir results/reinforce/run_01

Les factories doivent retourner un environnement Gymnasium et accepter les
arguments JSON passés par --train-env-kwargs / --eval-env-kwargs.
"""
from __future__ import annotations

import argparse
import csv
import importlib
import json
import random
import statistics
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch

# Autorise l'exécution directe depuis la racine du dépôt sans installation du package.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.agents.reinforce import ReinforceAgent, ReinforceConfig
from src.training.reinforce import evaluate_reinforce, train_reinforce


def load_factory(spec: str) -> Callable[..., Any]:
    """Charge une factory au format package.module:function."""
    if ":" not in spec:
        raise ValueError("La factory doit être au format package.module:function")
    module_name, function_name = spec.split(":", 1)
    module = importlib.import_module(module_name)
    factory = getattr(module, function_name)
    if not callable(factory):
        raise TypeError(f"{spec} n'est pas appelable")
    return factory


def write_metrics(path: Path, logs: list[Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=["episode", "reward", "length", "policy_loss", "stop_count", "stop_rate"]
        )
        writer.writeheader()
        for log in logs:
            writer.writerow(asdict(log))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Entraînement REINFORCE — R1")
    parser.add_argument("--train-env-factory", required=True)
    parser.add_argument("--eval-env-factory", required=True)
    parser.add_argument("--train-env-kwargs", default="{}")
    parser.add_argument("--eval-env-kwargs", default="{}")
    parser.add_argument("--episodes", type=int, default=1000)
    parser.add_argument("--eval-episodes", type=int, default=100)
    parser.add_argument("--eval-every-updates", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--entropy-coef", type=float, default=0.0)
    parser.add_argument("--mask-invalid-actions", action="store_true")
    parser.add_argument(
        "--validation-reward-is-label-free", action="store_true",
        help=("Autorise la sélection du meilleur checkpoint sur la récompense de validation. "
              "À activer uniquement si cette récompense ne dépend d’aucun label."),
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.episodes <= 0 or args.eval_episodes <= 0 or args.batch_size <= 0 or args.eval_every_updates <= 0:
        raise ValueError("episodes, eval-episodes et batch-size doivent être > 0")
    train_kwargs = json.loads(args.train_env_kwargs)
    eval_kwargs = json.loads(args.eval_env_kwargs)
    if not isinstance(train_kwargs, dict) or not isinstance(eval_kwargs, dict):
        raise ValueError("Les arguments des factories doivent être des objets JSON")

    # Fixe les sources usuelles d'aléa avant l'initialisation du réseau et l'échantillonnage.
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    config = ReinforceConfig(
        learning_rate=args.learning_rate, gamma=args.gamma, device=args.device,
        entropy_coef=args.entropy_coef, mask_invalid_actions=args.mask_invalid_actions
    )
    agent = ReinforceAgent(config)
    train_env = load_factory(args.train_env_factory)(**train_kwargs)
    eval_env = load_factory(args.eval_env_factory)(**eval_kwargs)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    try:
        validation_history: list[dict[str, float | int | str | None]] = []
        best_validation_reward = float("-inf")

        def validate_after_update(episode: int, _loss: float) -> None:
            nonlocal best_validation_reward
            update_number = (episode + args.batch_size - 1) // args.batch_size
            if update_number % args.eval_every_updates != 0 and episode != args.episodes:
                return
            eval_logs = evaluate_reinforce(
                eval_env, agent, episodes=args.eval_episodes,
                seed=args.seed + 1_000_000,
            )

            # Conserver chaque politique évaluée. La validation de classification
            # (labels réservés aux métriques hors agent) pourra choisir le checkpoint.
            candidate_path = args.output_dir / f"reinforce_checkpoint_episode_{episode:06d}.pt"
            agent.save(candidate_path)

            mean_reward = None
            std_reward = None
            if args.validation_reward_is_label_free:
                rewards = [log.reward for log in eval_logs]
                mean_reward = statistics.fmean(rewards)
                std_reward = statistics.pstdev(rewards)
                if mean_reward > best_validation_reward:
                    best_validation_reward = mean_reward
                    agent.save(args.output_dir / "best_reinforce_checkpoint.pt")

            validation_history.append({
                "episode": episode,
                "mean_reward": mean_reward,
                "std_reward": std_reward,
                "mean_length": statistics.fmean(log.length for log in eval_logs),
                "mean_stop_rate": statistics.fmean(log.stop_rate for log in eval_logs),
                "checkpoint": candidate_path.name,
            })

        train_logs = train_reinforce(
            train_env, agent, episodes=args.episodes,
            batch_size=args.batch_size, seed=args.seed,
            on_update=validate_after_update,
        )
        agent.save(args.output_dir / "reinforce_checkpoint.pt")
        write_metrics(args.output_dir / "train_metrics.csv", train_logs)
        with (args.output_dir / "eval_metrics.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(
                stream, fieldnames=["episode", "mean_reward", "std_reward", "mean_length", "mean_stop_rate", "checkpoint"]
            )
            writer.writeheader()
            writer.writerows(validation_history)
        metadata = {
            "agent": "REINFORCE",
            "seed": args.seed,
            "config": asdict(config),
            "episodes": args.episodes,
            "eval_episodes": args.eval_episodes,
            "eval_every_updates": args.eval_every_updates,
            "batch_size": args.batch_size,
            "train_env_factory": args.train_env_factory,
            "eval_env_factory": args.eval_env_factory,
            "train_env_kwargs": train_kwargs,
            "eval_env_kwargs": eval_kwargs,
            "validation_reward_is_label_free": args.validation_reward_is_label_free,
            "checkpoint_selection": (
                "best_validation_reward" if args.validation_reward_is_label_free
                else "external_validation_classification_metrics"
            ),
            "note": (
                "La politique reçoit uniquement les observations et récompenses de l’environnement. "
                "Par défaut, aucune récompense de validation ne sélectionne le checkpoint."
            ),
        }
        (args.output_dir / "run_config.json").write_text(
            json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
        )
    finally:
        for env in (train_env, eval_env):
            close = getattr(env, "close", None)
            if callable(close):
                close()


if __name__ == "__main__":
    main()
