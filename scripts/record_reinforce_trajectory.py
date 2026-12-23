"""Enregistre et visualise un épisode REINFORCE sur validation/test."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from PIL import Image
from src.agents.reinforce import ReinforceAgent, act_in_env
from src.environment import create_env_from_manifest, plot_trajectory, summarize_trajectory
from src.models.classifier import SceneClassifier


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--classifier", type=Path, required=True)
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    parser.add_argument("--image-index", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-steps", type=int, default=10)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--plot", type=Path)
    args = parser.parse_args()
    if args.image_index < 0 or args.max_steps < 1:
        parser.error("image-index doit être >= 0 et max-steps > 0")

    with args.manifest.open(newline="", encoding="utf-8") as stream:
        rows = [row for row in csv.DictReader(stream) if row["split"] == args.split]
    if not rows or args.image_index >= len(rows):
        raise IndexError("image-index hors du split demandé")

    classifier = SceneClassifier(args.classifier)
    agent = ReinforceAgent.load(args.policy)
    v2 = agent.config.mask_invalid_actions
    env = create_env_from_manifest(
        data_root=args.data_root, manifest_path=args.manifest,
        checkpoint_path=args.classifier, split=args.split,
        classifier=classifier, max_steps=args.max_steps,
        initial_window_ratio=1.0 if v2 else .75, relative_reward=v2, enforce_action_mask=v2,
    )
    try:
        observation, info = env.reset(
            seed=args.seed, options={"image_index": args.image_index}
        )
        total_reward = 0.0
        terminated = truncated = False
        while not (terminated or truncated):
            action = act_in_env(agent, observation, env, deterministic=True)
            observation, reward, terminated, truncated, info = env.step(action)
            total_reward += float(reward)
        payload = {
            "seed": args.seed, "split": args.split, "image_index": args.image_index,
            "reward": total_reward,
            **summarize_trajectory(info["trajectory"], stop_reason=info["stop_reason"]),
            "stop_reason": info["stop_reason"],
            "best_score": info["best_score"],
            "best_window_xyxy": info["best_window_xyxy"],
            "classifier_probabilities": info["classifier_probabilities"].tolist(),
            "trajectory": info["trajectory"],
        }
    finally:
        env.close()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Trajectoire écrite : {args.output}")
    if args.plot:
        image_path = args.data_root / rows[args.image_index]["filepath"]
        plot_trajectory(Image.open(image_path), payload["trajectory"], args.plot)
        print(f"Figure écrite : {args.plot}")


if __name__ == "__main__":
    main()
