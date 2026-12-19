"""Génère les courbes de convergence à partir des CSV de train/eval R1."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt


def read_column(path: Path, column: str) -> list[float]:
    with path.open(newline="", encoding="utf-8") as stream:
        return [float(row[column]) for row in csv.DictReader(stream) if row[column] != ""]


def moving_average(values: list[float], window: int) -> list[float]:
    if window <= 0:
        raise ValueError("window doit être strictement positif")
    return [
        sum(values[max(0, i - window + 1):i + 1]) / len(values[max(0, i - window + 1):i + 1])
        for i in range(len(values))
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Courbes de convergence REINFORCE")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--window", type=int, default=20)
    args = parser.parse_args()

    train_csv = args.run_dir / "train_metrics.csv"
    eval_csv = args.run_dir / "eval_metrics.csv"
    train_rewards = read_column(train_csv, "reward")
    eval_rewards = read_column(eval_csv, "mean_reward")
    eval_episodes = [int(value) for value in read_column(eval_csv, "episode")]
    if not train_rewards:
        raise ValueError("train_metrics.csv doit contenir des épisodes")

    fig, ax = plt.subplots()
    ax.plot(range(1, len(train_rewards) + 1), train_rewards, alpha=0.2, label="Récompense train")
    ax.plot(range(1, len(train_rewards) + 1), moving_average(train_rewards, args.window),
            label=f"Moyenne glissante train ({args.window})")
    ax.set_xlabel("Épisode d'entraînement")
    ax.set_ylabel("Récompense cumulée")
    ax.set_title("Convergence REINFORCE — entraînement")
    ax.legend()
    fig.tight_layout()
    fig.savefig(args.run_dir / "train_convergence.png", dpi=160)
    plt.close(fig)

    # La récompense de validation est volontairement absente par défaut :
    # elle ne peut sélectionner un checkpoint que si elle est garantie sans label.
    if eval_rewards:
        fig, ax = plt.subplots()
        ax.errorbar(eval_episodes, eval_rewards,
                    yerr=read_column(eval_csv, "std_reward"), marker="o",
                    label="Récompense moyenne validation ± écart-type")
        ax.set_xlabel("Épisode d'entraînement au checkpoint")
        ax.set_ylabel("Récompense cumulée")
        ax.set_title("Convergence de la récompense en validation")
        ax.legend()
        fig.tight_layout()
        fig.savefig(args.run_dir / "eval_reward.png", dpi=160)
        plt.close(fig)

    fig, ax = plt.subplots()
    ax.plot(eval_episodes, read_column(eval_csv, "mean_stop_rate"), marker="o",
            label="Taux moyen de STOP")
    ax.set_xlabel("Épisode d'entraînement au checkpoint")
    ax.set_ylabel("Proportion d'actions STOP")
    ax.set_ylim(0.0, 1.0)
    ax.set_title("Comportement d'arrêt de la politique")
    ax.legend()
    fig.tight_layout()
    fig.savefig(args.run_dir / "eval_stop_rate.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
