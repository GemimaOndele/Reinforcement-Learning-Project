"""Métriques de classification et tests statistiques appariés.

Les étiquettes ne sont lues qu'ici, hors ligne, après les prédictions : elles ne
sont jamais transmises à l'environnement ni à la politique.
"""
from __future__ import annotations

import math
from typing import Sequence

import numpy as np


def _validate(truth: Sequence[int], predictions: Sequence[int], num_classes: int):
    truth_arr = np.asarray(truth, dtype=np.int64)
    pred_arr = np.asarray(predictions, dtype=np.int64)
    if truth_arr.ndim != 1 or truth_arr.size == 0 or truth_arr.shape != pred_arr.shape:
        raise ValueError("truth and predictions must be non-empty 1-D sequences of equal length")
    if num_classes < 2:
        raise ValueError("num_classes must be at least 2")
    for arr in (truth_arr, pred_arr):
        if arr.min() < 0 or arr.max() >= num_classes:
            raise ValueError("class index outside [0, num_classes)")
    return truth_arr, pred_arr


def confusion_matrix(truth, predictions, num_classes: int) -> np.ndarray:
    truth_arr, pred_arr = _validate(truth, predictions, num_classes)
    matrix = np.zeros((num_classes, num_classes), dtype=np.int64)
    np.add.at(matrix, (truth_arr, pred_arr), 1)
    return matrix


def classification_metrics(truth, predictions, class_names: Sequence[str]) -> dict:
    """Accuracy, précision/rappel/F1 macro et par classe, matrice de confusion."""
    names = list(class_names)
    matrix = confusion_matrix(truth, predictions, len(names))
    per_class = {}
    precisions, recalls, f1s = [], [], []
    for index, name in enumerate(names):
        tp = int(matrix[index, index])
        predicted = int(matrix[:, index].sum())
        actual = int(matrix[index, :].sum())
        precision = tp / predicted if predicted else 0.0
        recall = tp / actual if actual else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class[name] = {"precision": precision, "recall": recall, "f1": f1, "support": actual}
        precisions.append(precision)
        recalls.append(recall)
        f1s.append(f1)
    n = int(matrix.sum())
    correct = int(np.trace(matrix))
    low, high = wilson_interval(correct, n)
    return {
        "images": n,
        "accuracy": correct / n,
        "accuracy_ci95": [low, high],
        "macro_precision": float(np.mean(precisions)),
        "macro_recall": float(np.mean(recalls)),
        "macro_f1": float(np.mean(f1s)),
        "per_class": per_class,
        "confusion_matrix": matrix.tolist(),
        "class_names": names,
    }


def wilson_interval(successes: int, total: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Intervalle de confiance de Wilson (95 % par défaut) pour une proportion."""
    if total <= 0 or not 0 <= successes <= total:
        raise ValueError("require 0 <= successes <= total and total > 0")
    p = successes / total
    denom = 1 + z * z / total
    centre = (p + z * z / (2 * total)) / denom
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def agreement_table(truth, pred_a, pred_b) -> dict:
    """Tableau 2x2 apparié : qui a raison quand l'autre se trompe."""
    t = np.asarray(truth)
    a = np.asarray(pred_a) == t
    b = np.asarray(pred_b) == t
    if not (t.shape == a.shape == b.shape) or t.size == 0:
        raise ValueError("inputs must be non-empty and aligned")
    return {
        "both_correct": int(np.sum(a & b)),
        "only_a_correct": int(np.sum(a & ~b)),
        "only_b_correct": int(np.sum(~a & b)),
        "both_wrong": int(np.sum(~a & ~b)),
    }


def mcnemar_exact(only_a_correct: int, only_b_correct: int) -> float:
    """p-value bilatérale exacte du test de McNemar (binomiale, p=0,5)."""
    if only_a_correct < 0 or only_b_correct < 0:
        raise ValueError("counts must be non-negative")
    n = only_a_correct + only_b_correct
    if n == 0:
        return 1.0
    k = min(only_a_correct, only_b_correct)
    # Somme en log pour rester stable avec n de l'ordre de quelques milliers.
    log_terms = [
        math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) - n * math.log(2)
        for i in range(k + 1)
    ]
    peak = max(log_terms)
    tail = math.exp(peak) * sum(math.exp(v - peak) for v in log_terms)
    return min(1.0, 2.0 * tail)


def bootstrap_accuracy_delta(truth, pred_a, pred_b, *, n_resamples: int = 2000, seed: int = 0) -> dict:
    """Différence d'accuracy (b - a) et IC 95 % bootstrap apparié par image."""
    t = np.asarray(truth)
    a = (np.asarray(pred_a) == t).astype(np.float64)
    b = (np.asarray(pred_b) == t).astype(np.float64)
    if not (t.shape == a.shape == b.shape) or t.size == 0:
        raise ValueError("inputs must be non-empty and aligned")
    if n_resamples < 100:
        raise ValueError("n_resamples must be >= 100")
    rng = np.random.default_rng(seed)
    diff = b - a
    idx = rng.integers(0, diff.size, size=(n_resamples, diff.size))
    samples = diff[idx].mean(axis=1)
    low, high = np.percentile(samples, [2.5, 97.5])
    return {"delta": float(diff.mean()), "ci95": [float(low), float(high)], "n_resamples": n_resamples, "seed": seed}
