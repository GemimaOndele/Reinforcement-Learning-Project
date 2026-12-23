"""R4 — évaluation scientifique CNN seul / CNN + REINFORCE.

Modules purs (NumPy/PIL/Matplotlib) : ils ne dépendent pas des branches R1-R3
et peuvent être testés seuls. Les scripts ``scripts/r4_*.py`` branchent ces
fonctions sur le classificateur R2, l'environnement R3 et l'agent R1.
"""
from .metrics import (
    agreement_table,
    bootstrap_accuracy_delta,
    classification_metrics,
    mcnemar_exact,
    wilson_interval,
)
from .perturbations import PERTURBATIONS, PerturbedImages, apply_perturbation, condition_grid

__all__ = [
    "PERTURBATIONS",
    "PerturbedImages",
    "agreement_table",
    "apply_perturbation",
    "bootstrap_accuracy_delta",
    "classification_metrics",
    "condition_grid",
    "mcnemar_exact",
    "wilson_interval",
]
