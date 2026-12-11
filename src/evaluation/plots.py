"""Figures R4 (Matplotlib, backend non interactif). Chaque fonction écrit un PNG."""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

LABELS_FR = {
    "full_image": "CNN image entière",
    "center_crop": "Recadrage central",
    "random_crop": "Recadrage aléatoire",
    "reinforce": "CNN + REINFORCE",
    "max_confidence_grid": "Grille (confiance max)",
    "oracle_grid": "Grille oracle (label, non déployable)",
}
COLOURS = {
    "full_image": "#3b6fb6",
    "center_crop": "#9aa5b1",
    "random_crop": "#c8ced6",
    "reinforce": "#d9822b",
    "max_confidence_grid": "#5a9e6f",
    "oracle_grid": "#7b5ea7",
}


def _save(fig, path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_method_comparison(summary: dict, path: Path, title: str = "Test Intel — conditions propres") -> Path:
    methods = list(summary["methods"])
    acc = [summary["methods"][m]["accuracy"] * 100 for m in methods]
    f1 = [summary["methods"][m]["macro_f1"] * 100 for m in methods]
    ci = np.array([summary["methods"][m]["accuracy_ci95"] for m in methods]) * 100
    err = np.vstack([np.array(acc) - ci[:, 0], ci[:, 1] - np.array(acc)])
    x = np.arange(len(methods))
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.bar(x - 0.2, acc, 0.4, yerr=err, capsize=3, label="Accuracy (IC 95 % Wilson)",
           color=[COLOURS.get(m, "#888") for m in methods])
    ax.bar(x + 0.2, f1, 0.4, label="F1 macro", color=[COLOURS.get(m, "#888") for m in methods], alpha=0.55, hatch="//")
    for xi, v in zip(x, acc):
        ax.text(xi - 0.2, v + 0.6, f"{v:.1f}", ha="center", fontsize=8)
    ax.set_xticks(x, [LABELS_FR.get(m, m) for m in methods], rotation=15, ha="right", fontsize=8)
    low = max(0.0, min(min(acc), min(f1)) - 8)
    ax.set_ylim(low, 100)
    ax.set_ylabel("%")
    ax.set_title(title)
    ax.legend(fontsize=8, loc="lower right")
    return _save(fig, path)


def plot_robustness(rows: Sequence[dict], path: Path, methods: Sequence[str] = ("full_image", "center_crop", "reinforce")) -> Path:
    """rows : dicts {condition, method, accuracy} issus de robustness_table.csv."""
    conditions = list(dict.fromkeys(r["condition"] for r in rows))
    fig, ax = plt.subplots(figsize=(max(8, 0.7 * len(conditions)), 4.5))
    width = 0.8 / len(methods)
    x = np.arange(len(conditions))
    for i, method in enumerate(methods):
        values = []
        for cond in conditions:
            match = [float(r["accuracy"]) for r in rows if r["condition"] == cond and r["method"] == method]
            values.append(match[0] * 100 if match else np.nan)
        ax.bar(x + (i - (len(methods) - 1) / 2) * width, values, width, label=LABELS_FR.get(method, method),
               color=COLOURS.get(method, None))
    ax.set_xticks(x, conditions, rotation=35, ha="right", fontsize=8)
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Robustesse aux perturbations synthétiques (test Intel)")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    return _save(fig, path)


def plot_delta_vs_cnn(rows: Sequence[dict], path: Path, method: str = "reinforce") -> Path:
    """Écart d'accuracy (méthode - CNN) par condition avec IC 95 % bootstrap apparié."""
    data = [r for r in rows if r["method"] == method and r.get("delta_vs_full") not in (None, "")]
    conds = [r["condition"] for r in data]
    delta = np.array([float(r["delta_vs_full"]) for r in data]) * 100
    low = np.array([float(r["delta_ci_low"]) for r in data]) * 100
    high = np.array([float(r["delta_ci_high"]) for r in data]) * 100
    fig, ax = plt.subplots(figsize=(max(7, 0.6 * len(conds)), 4))
    colours = ["#2e7d32" if lo > 0 else "#c62828" if hi < 0 else "#757575" for lo, hi in zip(low, high)]
    ax.bar(conds, delta, color=colours, yerr=np.vstack([delta - low, high - delta]), capsize=3)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_ylabel("Δ accuracy (points)")
    ax.set_title(f"{LABELS_FR.get(method, method)} − CNN image entière (vert/rouge : IC 95 % hors de 0)")
    ax.tick_params(axis="x", rotation=35, labelsize=8)
    return _save(fig, path)


def plot_confusions(summary: dict, path: Path, methods: Sequence[str] = ("full_image", "reinforce")) -> Path:
    present = [m for m in methods if m in summary["methods"]]
    fig, axes = plt.subplots(1, len(present), figsize=(5.2 * len(present), 4.6))
    axes = np.atleast_1d(axes)
    for ax, method in zip(axes, present):
        data = summary["methods"][method]
        matrix = np.asarray(data["confusion_matrix"], dtype=float)
        norm = matrix / np.maximum(matrix.sum(axis=1, keepdims=True), 1)
        ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
        names = data["class_names"]
        ax.set_xticks(range(len(names)), names, rotation=45, ha="right", fontsize=8)
        ax.set_yticks(range(len(names)), names, fontsize=8)
        for i in range(len(names)):
            for j in range(len(names)):
                ax.text(j, i, int(matrix[i, j]), ha="center", va="center", fontsize=7,
                        color="white" if norm[i, j] > 0.6 else "black")
        ax.set_xlabel("Prédit")
        ax.set_ylabel("Réel")
        ax.set_title(f"{LABELS_FR.get(method, method)} — acc. {data['accuracy'] * 100:.2f} %", fontsize=10)
    return _save(fig, path)


def _read_csv(path: Path) -> list[dict]:
    with Path(path).open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def plot_training_curves(train_csv: Path, path: Path, eval_csv: Path | None = None, window: int = 50) -> Path:
    """Convergence REINFORCE : reward, longueur d'épisode et taux de STOP (moyennes glissantes)."""
    rows = _read_csv(train_csv)
    episodes = np.array([int(r["episode"]) for r in rows])

    def series(key):
        return np.array([float(r[key]) if r.get(key) not in (None, "") else np.nan for r in rows])

    def smooth(values):
        if len(values) < window:
            return values
        kernel = np.ones(window) / window
        valid = np.convolve(np.nan_to_num(values), kernel, mode="valid")
        return np.concatenate([np.full(window - 1, np.nan), valid])

    fig, axes = plt.subplots(1, 3, figsize=(14, 3.8))
    for ax, key, label in zip(axes, ("reward", "length", "stop_rate"),
                              ("Reward d'épisode", "Actions par épisode", "Taux de STOP")):
        values = series(key)
        ax.plot(episodes, values, alpha=0.25, linewidth=0.7, color="#d9822b")
        ax.plot(episodes, smooth(values), color="#d9822b", linewidth=1.6, label=f"moyenne glissante {window}")
        ax.set_xlabel("Épisode d'entraînement")
        ax.set_title(label)
        ax.grid(alpha=0.3)
    if eval_csv is not None and Path(eval_csv).is_file():
        ev = _read_csv(eval_csv)
        xs = [int(r["episode"]) for r in ev]
        if ev and ev[0].get("mean_length") not in (None, ""):
            axes[1].plot(xs, [float(r["mean_length"]) for r in ev], "o-", color="#3b6fb6", label="validation")
        if ev and ev[0].get("mean_stop_rate") not in (None, ""):
            axes[2].plot(xs, [float(r["mean_stop_rate"]) for r in ev], "o-", color="#3b6fb6", label="validation")
    for ax in axes:
        ax.legend(fontsize=7)
    fig.suptitle("Convergence de l'agent REINFORCE (entraînement, seed 42)")
    return _save(fig, path)


def plot_action_histogram(records: Sequence[dict], path: Path) -> Path:
    from collections import Counter
    counter: Counter = Counter()
    steps = []
    for r in records:
        if "reinforce" in r:
            counter.update(r["reinforce"]["actions"])
            steps.append(r["reinforce"]["steps"])
    names = ["up", "down", "left", "right", "shrink", "stop"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    axes[0].bar(names, [counter.get(n, 0) for n in names], color="#d9822b")
    axes[0].set_title("Actions choisies par la politique (test)")
    if steps:
        axes[1].hist(steps, bins=np.arange(0.5, max(steps) + 1.5, 1), color="#3b6fb6")
    axes[1].set_title("Nombre d'actions par épisode")
    axes[1].set_xlabel("actions")
    return _save(fig, path)


def plot_examples(examples: Sequence[dict], path: Path, class_names: Sequence[str], columns: int = 4) -> Path:
    """examples : {image, truth, pred: {method: idx}, box: {method: xyxy}, title}."""
    from matplotlib.patches import Rectangle
    if not examples:
        fig, ax = plt.subplots(figsize=(4, 1))
        ax.axis("off")
        ax.text(0.5, 0.5, "Aucun exemple", ha="center")
        return _save(fig, path)
    rows = int(np.ceil(len(examples) / columns))
    fig, axes = plt.subplots(rows, columns, figsize=(3.4 * columns, 3.6 * rows))
    axes = np.atleast_1d(axes).ravel()
    for ax in axes:
        ax.axis("off")
    for ax, ex in zip(axes, examples):
        ax.imshow(ex["image"])
        for method, style in (("center_crop", ":"), ("reinforce", "-")):
            if method in ex["box"]:
                x0, y0, x1, y1 = ex["box"][method]
                ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, linestyle=style, linewidth=1.8,
                                       edgecolor=COLOURS[method]))
        truth = class_names[ex["truth"]]
        full = class_names[ex["pred"]["full_image"]]
        rl = class_names[ex["pred"].get("reinforce", ex["pred"]["full_image"])]
        ax.set_title(f"{ex.get('title', '')}\nvrai: {truth} | CNN: {full} | RL: {rl}", fontsize=7.5)
    return _save(fig, path)
