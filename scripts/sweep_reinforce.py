"""Balayage reproductible des hyperparamètres REINFORCE sur validation Intel."""
from __future__ import annotations

import argparse
import csv
import json
import statistics
import subprocess
import sys
from collections import defaultdict
from pathlib import Path


METRICS = ("macro_f1", "accuracy", "mean_steps", "stop_episode_fraction")


def parse_values(raw: str, cast=float):
    values = [cast(part.strip()) for part in raw.split(",") if part.strip()]
    if not values:
        raise ValueError("La liste de configurations ne peut pas être vide.")
    return values


def aggregate_results(rows):
    """Agrège les seeds par (learning rate, gamma, reward mode)."""
    if not rows:
        raise ValueError("Au moins un résultat est nécessaire.")
    groups = defaultdict(list)
    for row in rows:
        key = (float(row["learning_rate"]), float(row["gamma"]), row["train_reward_mode"])
        groups[key].append(row)
    summary = []
    for (learning_rate, gamma, reward_mode), items in sorted(groups.items()):
        entry = {
            "learning_rate": learning_rate,
            "gamma": gamma,
            "train_reward_mode": reward_mode,
            "seeds": [int(item["seed"]) for item in items],
            "runs": len(items),
        }
        for metric in METRICS:
            values = [float(item[metric]) for item in items]
            entry[metric + "_mean"] = statistics.fmean(values)
            entry[metric + "_std"] = statistics.pstdev(values)
        summary.append(entry)
    return summary


def build_command(args, learning_rate, gamma, reward_mode, seed, output_dir):
    """Construit une commande indépendante et testable pour un run."""
    return [
        sys.executable, str(args.runner),
        "--data-root", str(args.data_root),
        "--manifest", str(args.manifest),
        "--classifier", str(args.classifier),
        "--output-dir", str(output_dir),
        "--seed", str(seed),
        "--episodes", str(args.episodes),
        "--batch-size", str(args.batch_size),
        "--eval-episodes", str(args.eval_episodes),
        "--eval-every-updates", str(args.eval_every_updates),
        "--validation-limit", str(args.validation_limit),
        "--max-steps", str(args.max_steps),
        "--learning-rate", str(learning_rate),
        "--gamma", str(gamma),
        "--train-reward-mode", reward_mode,
        "--device", args.device,
    ]


def write_outputs(output_root: Path, rows):
    summary = aggregate_results(rows)
    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / "sweep_summary.json").write_text(
        json.dumps({"runs": rows, "summary": summary}, indent=2), encoding="utf-8"
    )
    if summary:
        with (output_root / "sweep_summary.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(summary[0]))
            writer.writeheader()
            writer.writerows(summary)
    try:
        import matplotlib.pyplot as plt
        labels = [
            f"lr={item['learning_rate']:g}\ngamma={item['gamma']:g}\n{item['train_reward_mode']}"
            for item in summary
        ]
        means = [item["macro_f1_mean"] for item in summary]
        errors = [item["macro_f1_std"] for item in summary]
        fig, ax = plt.subplots(figsize=(max(8, len(labels) * 1.2), 5))
        ax.bar(range(len(labels)), means, yerr=errors, capsize=4)
        ax.set_xticks(range(len(labels)), labels, rotation=25, ha="right")
        ax.set_ylabel("Macro-F1 validation (moyenne ± écart-type)")
        ax.set_ylim(0, 1)
        ax.set_title("Balayage REINFORCE — validation uniquement")
        fig.tight_layout()
        fig.savefig(output_root / "sweep_macro_f1.png", dpi=150)
        plt.close(fig)
    except ImportError:
        pass
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--classifier", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--runner", type=Path, default=Path("scripts/run_reinforce_intel.py"))
    parser.add_argument("--learning-rates", default="0.0001,0.00005")
    parser.add_argument("--gammas", default="0.95,0.99")
    parser.add_argument("--reward-modes", default="label,confidence",
                        help="Ablations de reward à entraîner sur le split train.")
    parser.add_argument("--seeds", default="42,43,44")
    parser.add_argument("--episodes", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--eval-episodes", type=int, default=30)
    parser.add_argument("--eval-every-updates", type=int, default=25)
    parser.add_argument("--validation-limit", type=int, default=300)
    parser.add_argument("--max-steps", type=int, default=10)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    learning_rates = parse_values(args.learning_rates)
    gammas = parse_values(args.gammas)
    reward_modes = parse_values(args.reward_modes, str)
    seeds = parse_values(args.seeds, int)
    if any(value <= 0 for value in learning_rates):
        parser.error("Tous les learning rates doivent être > 0.")
    if any(not 0 <= value <= 1 for value in gammas):
        parser.error("Tous les gammas doivent être dans [0, 1].")
    if any(value not in {"label", "confidence"} for value in reward_modes):
        parser.error("reward-modes accepte uniquement label,confidence.")
    if min(args.episodes, args.batch_size, args.eval_episodes,
           args.eval_every_updates, args.max_steps) < 1 or args.validation_limit < 0:
        parser.error("Budget expérimental invalide.")

    args.output_root.mkdir(parents=True, exist_ok=True)
    rows = []
    for reward_mode in reward_modes:
        for learning_rate in learning_rates:
            for gamma in gammas:
                for seed in seeds:
                    run_name = f"lr_{learning_rate:g}_gamma_{gamma:g}_{reward_mode}_seed_{seed}"
                    output_dir = args.output_root / run_name
                    if output_dir.exists() and any(output_dir.iterdir()):
                        raise FileExistsError(f"Le dossier {output_dir} existe déjà et n'est pas vide.")
                    command = build_command(args, learning_rate, gamma, reward_mode, seed, output_dir)
                    subprocess.run(command, check=True, cwd=Path(__file__).resolve().parents[1])
                    subprocess.run(
                        [sys.executable, str(Path("scripts/plot_reinforce.py")),
                         "--run-dir", str(output_dir)],
                        check=True, cwd=Path(__file__).resolve().parents[1],
                    )
                    report_path = output_dir / "validation_selection.json"
                    report = json.loads(report_path.read_text(encoding="utf-8"))
                    metrics = report["full_validation"]
                    rows.append({
                        "seed": seed,
                        "learning_rate": learning_rate,
                        "gamma": gamma,
                        "train_reward_mode": reward_mode,
                        "macro_f1": metrics["macro_f1"],
                        "accuracy": metrics["accuracy"],
                        "mean_steps": metrics["mean_steps"],
                        "stop_episode_fraction": metrics["stop_episode_fraction"],
                        "training_seconds": report["training_seconds"],
                        "run_dir": str(output_dir),
                    })
                    write_outputs(args.output_root, rows)
    write_outputs(args.output_root, rows)
    print(f"{len(rows)} runs terminés ; synthèse : {args.output_root / 'sweep_summary.csv'}")


if __name__ == "__main__":
    main()
