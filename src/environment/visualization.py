"""Visualisation compacte des trajectoires de sélection de régions."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from PIL import Image


def plot_trajectory(
    image: np.ndarray | Image.Image,
    trajectory: Sequence[dict[str, Any]],
    output_path: str | Path,
    *,
    title: str = "Trajectoire de sélection de régions",
) -> Path:
    """Sauvegarde une figure image + fenêtres visitées + évolution du score.

    Les coordonnées sont des boîtes (x0, y0, x1, y1) en pixels de l'image
    originale. La fenêtre sélectionnée finale est dessinée en trait plein.
    """
    if not trajectory:
        raise ValueError("trajectory must contain at least the reset state")
    rgb = np.asarray(image.convert("RGB") if isinstance(image, Image.Image) else image)
    if rgb.ndim != 3 or rgb.shape[2] not in (3, 4) or min(rgb.shape[:2]) < 1:
        raise ValueError("image must have shape (H, W, 3) or (H, W, 4)")
    rgb = np.asarray(rgb[:, :, :3], dtype=np.uint8)
    height, width = rgb.shape[:2]

    entries = []
    for position, item in enumerate(trajectory):
        box = item.get("window_xyxy")
        if not isinstance(box, (tuple, list)) or len(box) != 4:
            raise ValueError(f"trajectory[{position}] has no valid window_xyxy")
        x0, y0, x1, y1 = map(int, box)
        if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
            raise ValueError(f"trajectory[{position}] window is outside image bounds")
        entries.append((item, (x0, y0, x1, y1)))

    final_box = trajectory[-1].get("selected_window_xyxy")
    if final_box is None:
        final_box = trajectory[-1].get("window_xyxy")
    fx0, fy0, fx1, fy1 = map(int, final_box)
    if not (0 <= fx0 < fx1 <= width and 0 <= fy0 < fy1 <= height):
        raise ValueError("final selected window is outside image bounds")

    fig, (image_ax, score_ax) = plt.subplots(
        1, 2, figsize=(13, 5), gridspec_kw={"width_ratios": [1.15, 1]}
    )
    image_ax.imshow(rgb)
    for index, (item, (x0, y0, x1, y1)) in enumerate(entries):
        is_final = index == len(entries) - 1
        image_ax.add_patch(Rectangle(
            (x0, y0), x1 - x0, y1 - y0, fill=False,
            linewidth=3 if is_final else 1.4,
            linestyle="-" if is_final else "--",
            label="Fenêtre finale" if is_final else None,
        ))
        image_ax.text(x0, max(0, y0 - 3), str(item.get("step", index)),
                      fontsize=8, bbox={"alpha": 0.65})
    image_ax.add_patch(Rectangle(
        (fx0, fy0), fx1 - fx0, fy1 - fy0, fill=False,
        linewidth=2.5, linestyle="-", label="Région retenue",
    ))
    image_ax.set_title("Fenêtres visitées (numéro = étape)")
    image_ax.axis("off")
    image_ax.legend(loc="lower right")

    steps = [int(item.get("step", index)) for index, (item, _) in enumerate(entries)]
    scores = [item.get("score", np.nan) for item, _ in entries]
    best_scores = [item.get("best_score", np.nan) for item, _ in entries]
    if np.isfinite(np.asarray(scores, dtype=float)).any():
        score_ax.plot(steps, scores, marker="o", label="Score de la fenêtre visitée")
    if np.isfinite(np.asarray(best_scores, dtype=float)).any():
        score_ax.plot(steps, best_scores, marker=".", label="Meilleur score")
    actions = [str(item.get("action", "—")) for item, _ in entries]
    score_ax.set_xticks(steps)
    score_ax.set_xticklabels(
        [f"{step}\n{action}" for step, action in zip(steps, actions)],
        rotation=35, ha="right",
    )
    score_ax.set_xlabel("Étape / action")
    score_ax.set_ylabel("Score du classificateur")
    score_ax.set_title("Progression de la trajectoire")
    score_ax.grid(True, alpha=0.25)
    if score_ax.lines:
        score_ax.legend()
    fig.suptitle(title)
    fig.tight_layout()

    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destination, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return destination
