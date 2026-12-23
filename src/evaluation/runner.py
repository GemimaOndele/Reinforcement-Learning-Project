"""Boucle d'évaluation commune CNN seul / recadrages / REINFORCE / recherche en grille.

Le cœur est indépendant de PyTorch : on injecte ``predict`` (image RGB uint8 ->
six probabilités), ``act`` (observation -> action) et ``make_env`` (séquence
d'images -> environnement Gymnasium sans label). Les labels ne sont utilisés
qu'après coup pour les métriques, et pour la borne « oracle » explicitement
marquée comme non déployable.
"""
from __future__ import annotations

import random
import time
from typing import Callable, Sequence

import numpy as np
from PIL import Image

from .metrics import agreement_table, bootstrap_accuracy_delta, classification_metrics, mcnemar_exact

METHODS = ("full_image", "center_crop", "random_crop", "reinforce")
GRID_METHODS = ("max_confidence_grid", "oracle_grid")


def crop_box(width: int, height: int, ratio: float, *, mode: str, seed: int = 0) -> tuple[int, int, int, int]:
    """Recadrage de même taille relative que la fenêtre initiale de l'environnement."""
    if width < 1 or height < 1 or not 0 < ratio <= 1:
        raise ValueError("positive image dimensions and ratio in (0, 1] are required")
    cw, ch = max(1, round(width * ratio)), max(1, round(height * ratio))
    if mode == "center":
        x0, y0 = (width - cw) // 2, (height - ch) // 2
    elif mode == "random":
        rng = random.Random(seed)
        x0, y0 = rng.randint(0, width - cw), rng.randint(0, height - ch)
    else:
        raise ValueError("mode must be 'center' or 'random'")
    return x0, y0, x0 + cw, y0 + ch


def crop_resize(image: np.ndarray, box: Sequence[int], size: int = 224) -> np.ndarray:
    """Même convention de recadrage/redimensionnement que RegionSelectionEnv."""
    x0, y0, x1, y1 = (int(v) for v in box)
    return np.asarray(
        Image.fromarray(image[y0:y1, x0:x1]).resize((size, size), Image.Resampling.BILINEAR),
        dtype=np.uint8,
    ).copy()


def grid_boxes(width: int, height: int, scales: Sequence[float] = (0.75, 0.5)) -> list[tuple[int, int, int, int]]:
    """Image entière + fenêtres 3x3 à chaque échelle (19 fenêtres par défaut)."""
    boxes = [(0, 0, width, height)]
    for scale in scales:
        cw, ch = max(1, round(width * scale)), max(1, round(height * scale))
        for fy in (0.0, 0.5, 1.0):
            for fx in (0.0, 0.5, 1.0):
                x0, y0 = round((width - cw) * fx), round((height - ch) * fy)
                boxes.append((x0, y0, x0 + cw, y0 + ch))
    return boxes


def _timed(fn, *args):
    start = time.perf_counter()
    result = fn(*args)
    return result, time.perf_counter() - start


def evaluate_images(
    images: Sequence[np.ndarray],
    *,
    predict: Callable[[np.ndarray], Sequence[float]],
    act: Callable[[np.ndarray], int] | None,
    make_env: Callable[[Sequence[np.ndarray]], object] | None,
    window_ratio: float = 0.75,
    seed: int = 42,
    labels: Sequence[int] | None = None,
    with_grid: bool = False,
    act_with_env=None,
) -> list[dict]:
    """Évalue chaque image avec toutes les méthodes ; renvoie un enregistrement par image.

    ``labels`` n'est requis que pour ``oracle_grid`` et n'est jamais transmis à
    ``make_env``/``act``.
    """
    if with_grid and labels is None:
        raise ValueError("labels are required for the oracle grid upper bound")
    env = make_env(images) if (act is not None and make_env is not None) else None
    if env is not None and getattr(env, "labels", None) is not None:
        raise RuntimeError("evaluation environment must be label-free")
    records = []
    try:
        for index in range(len(images)):
            image = np.asarray(images[index], dtype=np.uint8)
            h, w = image.shape[:2]
            rec: dict = {"index": index, "pred": {}, "conf": {}, "latency": {}, "box": {}}

            probs, dt = _timed(predict, image)
            probs = np.asarray(probs, dtype=np.float64)
            rec["pred"]["full_image"], rec["conf"]["full_image"] = int(probs.argmax()), float(probs.max())
            rec["latency"]["full_image"], rec["box"]["full_image"] = dt, [0, 0, w, h]

            for method, mode in (("center_crop", "center"), ("random_crop", "random")):
                box = crop_box(w, h, window_ratio, mode=mode, seed=seed * 1_000_003 + index)
                probs, dt = _timed(predict, crop_resize(image, box))
                probs = np.asarray(probs, dtype=np.float64)
                rec["pred"][method], rec["conf"][method] = int(probs.argmax()), float(probs.max())
                rec["latency"][method], rec["box"][method] = dt, list(box)

            if env is not None:
                start = time.perf_counter()
                obs, info = env.reset(seed=seed + index, options={"image_index": index})
                steps, total_reward, done = 0, 0.0, False
                while not done:
                    obs, reward, terminated, truncated, info = env.step(int(act_with_env(obs, env) if act_with_env is not None else act(obs)))
                    steps += 1
                    total_reward += float(reward)
                    done = terminated or truncated
                probs = np.asarray(info["classifier_probabilities"], dtype=np.float64)
                rec["pred"]["reinforce"], rec["conf"]["reinforce"] = int(probs.argmax()), float(probs.max())
                rec["latency"]["reinforce"] = time.perf_counter() - start
                rec["box"]["reinforce"] = [int(v) for v in info["best_window_xyxy"]]
                rec["reinforce"] = {
                    "steps": steps,
                    "classifier_calls": int(info["step"]) + (2 if "baseline_score" in info else 1),
                    "reward": total_reward,
                    "stop_reason": info.get("stop_reason"),
                    "actions": [t["action"] for t in info.get("trajectory", [])[1:]],
                }

            if with_grid:
                start = time.perf_counter()
                boxes = grid_boxes(w, h)
                all_probs = np.asarray([predict(crop_resize(image, b)) for b in boxes], dtype=np.float64)
                elapsed = time.perf_counter() - start
                best = int(all_probs.max(axis=1).argmax())
                rec["pred"]["max_confidence_grid"] = int(all_probs[best].argmax())
                rec["conf"]["max_confidence_grid"] = float(all_probs[best].max())
                rec["box"]["max_confidence_grid"] = list(boxes[best])
                rec["latency"]["max_confidence_grid"] = elapsed
                truth = int(labels[index])
                hits = np.flatnonzero(all_probs.argmax(axis=1) == truth)
                chosen = int(hits[0]) if hits.size else best
                rec["pred"]["oracle_grid"] = int(all_probs[chosen].argmax())
                rec["box"]["oracle_grid"] = list(boxes[chosen])
                rec["latency"]["oracle_grid"] = elapsed
                rec["grid_windows"] = len(boxes)
            records.append(rec)
    finally:
        if env is not None and hasattr(env, "close"):
            env.close()
    return records


def summarize(records: Sequence[dict], truth: Sequence[int], class_names: Sequence[str], *, seed: int = 0) -> dict:
    """Métriques par méthode + comparaisons appariées avec le CNN image entière."""
    if len(records) != len(truth) or not records:
        raise ValueError("records and truth must be non-empty and aligned")
    methods = [m for m in (*METHODS, *GRID_METHODS) if m in records[0]["pred"]]
    out: dict = {"images": len(records), "methods": {}, "paired_vs_full_image": {}}
    for method in methods:
        preds = [r["pred"][method] for r in records]
        metrics = classification_metrics(truth, preds, class_names)
        metrics["mean_latency_ms"] = 1000 * float(np.mean([r["latency"][method] for r in records]))
        if method == "reinforce":
            metrics["mean_steps"] = float(np.mean([r["reinforce"]["steps"] for r in records]))
            metrics["mean_classifier_calls"] = float(np.mean([r["reinforce"]["classifier_calls"] for r in records]))
            metrics["mean_episode_reward"] = float(np.mean([r["reinforce"]["reward"] for r in records]))
            changed_roi = [
                tuple(r["box"]["reinforce"]) != tuple(r["box"]["full_image"])
                for r in records
            ]
            metrics["changed_final_roi_fraction"] = float(np.mean(changed_roi))
            changed_indices = [i for i, changed in enumerate(changed_roi) if changed]
            metrics["changed_final_roi_images"] = len(changed_indices)
            metrics["changed_final_roi_accuracy"] = (
                float(np.mean([preds[i] == truth[i] for i in changed_indices]))
                if changed_indices else None
            )
            stops: dict[str, int] = {}
            for r in records:
                key = str(r["reinforce"]["stop_reason"])
                stops[key] = stops.get(key, 0) + 1
            metrics["stop_reasons"] = stops
        elif method in GRID_METHODS:
            metrics["mean_classifier_calls"] = float(records[0].get("grid_windows", 0))
        else:
            metrics["mean_classifier_calls"] = 1.0
        if method == "oracle_grid":
            metrics["note"] = "borne supérieure utilisant le label : NON déployable"
        out["methods"][method] = metrics
        if method != "full_image":
            base = [r["pred"]["full_image"] for r in records]
            table = agreement_table(truth, base, preds)
            out["paired_vs_full_image"][method] = {
                **table,
                "mcnemar_p": mcnemar_exact(table["only_a_correct"], table["only_b_correct"]),
                "accuracy_delta": bootstrap_accuracy_delta(truth, base, preds, seed=seed),
            }
    return out
