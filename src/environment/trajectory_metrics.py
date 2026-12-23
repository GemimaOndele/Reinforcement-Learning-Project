"""Métriques d'épisodes pour l'exploration et la validation REINFORCE."""
from __future__ import annotations

import math
import statistics
from collections import Counter
from typing import Any, Iterable, Mapping


def summarize_trajectory(trajectory: list[Mapping[str, Any]], *, stop_reason: str | None = None) -> dict:
    """Calcule les coûts d'un épisode depuis info['trajectory'].

    Le reset évalue l'image entière comme référence puis le crop initial ;
    chaque transition (y compris STOP) ajoute une inférence :
    classifier_calls = actions + 2.
    """
    if not trajectory:
        raise ValueError("trajectory must contain the reset state")
    if trajectory[0].get("action") != "reset":
        raise ValueError("trajectory must start with the reset state")
    actions = [str(item.get("action", "")) for item in trajectory[1:]]
    if any(not action for action in actions):
        raise ValueError("each transition must contain an action")
    scores = [
        float(item["score"]) for item in trajectory[1:] if item.get("score") is not None
    ]
    best_scores = [
        float(item["best_score"]) for item in trajectory[1:] if item.get("best_score") is not None
    ]
    if any(not math.isfinite(value) for value in scores + best_scores):
        raise ValueError("trajectory scores must be finite")
    return {
        "steps": len(actions),
        "classifier_calls": len(actions) + 2,
        "action_counts": dict(sorted(Counter(actions).items())),
        "stop_reason": stop_reason,
        "best_score": max(best_scores, default=None),
        "final_score": scores[-1] if scores else None,
    }


def summarize_episode_metrics(episodes: Iterable[Mapping[str, Any]]) -> dict:
    """Agrège les coûts sur plusieurs épisodes, avec moyenne et écart-type."""
    items = list(episodes)
    if not items:
        raise ValueError("at least one episode is required")
    steps = [int(item["steps"]) for item in items]
    calls = [int(item["classifier_calls"]) for item in items]
    if any(step < 0 for step in steps) or any(call != step + 2 for step, call in zip(steps, calls)):
        raise ValueError("classifier_calls must equal steps + 2")
    return {
        "episodes": len(items),
        "mean_steps": statistics.fmean(steps),
        "std_steps": statistics.pstdev(steps),
        "mean_classifier_calls": statistics.fmean(calls),
        "std_classifier_calls": statistics.pstdev(calls),
        "stop_reasons": dict(sorted(Counter(item.get("stop_reason") for item in items).items())),
    }
