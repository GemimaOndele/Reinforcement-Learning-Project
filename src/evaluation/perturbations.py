"""Perturbations synthétiques reproductibles pour l'évaluation de robustesse.

Elles ne servent qu'à l'évaluation (test). Elles s'appliquent à l'image
complète *avant* toute sélection de région : CNN seul, recadrages et REINFORCE
voient exactement la même image perturbée. Chaque perturbation est
déterministe pour un couple (seed, index d'image).
"""
from __future__ import annotations

from typing import Callable, Sequence

import numpy as np
from PIL import Image, ImageFilter


def _as_uint8_rgb(image) -> np.ndarray:
    if isinstance(image, Image.Image):
        image = np.asarray(image.convert("RGB"))
    arr = np.asarray(image)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError("expected an RGB image of shape (H, W, 3)")
    return np.ascontiguousarray(arr.astype(np.uint8, copy=False))


def gaussian_blur(image: np.ndarray, severity: float, rng: np.random.Generator) -> np.ndarray:
    """Flou gaussien ; severity = rayon en pixels."""
    if severity <= 0:
        return image.copy()
    return np.asarray(Image.fromarray(image).filter(ImageFilter.GaussianBlur(radius=float(severity))), dtype=np.uint8)


def brightness(image: np.ndarray, severity: float, rng: np.random.Generator) -> np.ndarray:
    """Facteur multiplicatif de luminosité (<1 assombrit, >1 éclaircit)."""
    if severity <= 0:
        raise ValueError("brightness factor must be positive")
    return np.clip(image.astype(np.float32) * float(severity), 0, 255).astype(np.uint8)


def gaussian_noise(image: np.ndarray, severity: float, rng: np.random.Generator) -> np.ndarray:
    """Bruit gaussien additif ; severity = écart-type en niveaux de gris (0-255)."""
    noise = rng.normal(0.0, float(severity), size=image.shape)
    return np.clip(image.astype(np.float32) + noise, 0, 255).astype(np.uint8)


def occlusion(image: np.ndarray, severity: float, rng: np.random.Generator) -> np.ndarray:
    """Rectangle gris couvrant ``severity`` de la surface, position tirée au hasard."""
    if not 0 < severity < 1:
        raise ValueError("occlusion fraction must be in (0, 1)")
    out = image.copy()
    h, w = out.shape[:2]
    side = float(np.sqrt(severity))
    oh, ow = max(1, round(h * side)), max(1, round(w * side))
    y0 = int(rng.integers(0, h - oh + 1))
    x0 = int(rng.integers(0, w - ow + 1))
    out[y0:y0 + oh, x0:x0 + ow] = 127
    return out


def border_distractor(image: np.ndarray, severity: float, rng: np.random.Generator) -> np.ndarray:
    """Distracteurs colorés sur les bords (zone hors de la fenêtre centrale).

    Simule des éléments parasites (panneaux, reflets) en périphérie : c'est le
    cas où une sélection de région devrait, en principe, aider le CNN.
    ``severity`` = fraction de la largeur occupée par la bande de chaque bord.
    """
    if not 0 < severity < 0.5:
        raise ValueError("distractor band must be in (0, 0.5)")
    out = image.copy()
    h, w = out.shape[:2]
    bw, bh = max(1, round(w * severity)), max(1, round(h * severity))
    bands = [(slice(0, bh), slice(0, w)), (slice(h - bh, h), slice(0, w)),
             (slice(0, h), slice(0, bw)), (slice(0, h), slice(w - bw, w))]
    for rows, cols in bands:
        region = out[rows, cols]
        stripes = rng.integers(0, 256, size=(1, 1, 3), dtype=np.int64)
        pattern = (np.indices(region.shape[:2]).sum(axis=0) // 6) % 2
        colour = np.where(pattern[..., None] == 1, stripes, 255 - stripes)
        out[rows, cols] = colour.astype(np.uint8)
    return out


def jpeg_compression(image: np.ndarray, severity: float, rng: np.random.Generator) -> np.ndarray:
    """Recompression JPEG ; severity = qualité (1-95, plus bas = plus dégradé)."""
    import io
    quality = int(severity)
    if not 1 <= quality <= 95:
        raise ValueError("JPEG quality must be in [1, 95]")
    buffer = io.BytesIO()
    Image.fromarray(image).save(buffer, format="JPEG", quality=quality)
    buffer.seek(0)
    with Image.open(buffer) as decoded:
        return np.asarray(decoded.convert("RGB"), dtype=np.uint8)


PERTURBATIONS: dict[str, Callable[[np.ndarray, float, np.random.Generator], np.ndarray]] = {
    "blur": gaussian_blur,
    "brightness": brightness,
    "noise": gaussian_noise,
    "occlusion": occlusion,
    "distractor": border_distractor,
    "jpeg": jpeg_compression,
}

#: Grille par défaut : deux niveaux par perturbation, documentés dans le protocole.
DEFAULT_SEVERITIES: dict[str, tuple[float, ...]] = {
    "blur": (1.5, 3.0),
    "brightness": (0.4, 1.8),
    "noise": (15.0, 35.0),
    "occlusion": (0.15, 0.30),
    "distractor": (0.10, 0.18),
    "jpeg": (20, 8),
}


def condition_grid(names: Sequence[str] | None = None) -> list[tuple[str, float | None]]:
    """Conditions d'évaluation : ``("clean", None)`` puis (perturbation, sévérité)."""
    selected = list(DEFAULT_SEVERITIES) if names is None else list(names)
    grid: list[tuple[str, float | None]] = [("clean", None)]
    for name in selected:
        if name == "clean":
            continue
        if name not in PERTURBATIONS:
            raise ValueError(f"unknown perturbation {name!r}; choose from {sorted(PERTURBATIONS)}")
        grid.extend((name, severity) for severity in DEFAULT_SEVERITIES[name])
    return grid


def apply_perturbation(image, name: str, severity: float | None, *, seed: int, index: int) -> np.ndarray:
    """Applique une perturbation de façon déterministe pour (seed, index)."""
    arr = _as_uint8_rgb(image)
    if name == "clean":
        return arr.copy()
    if name not in PERTURBATIONS:
        raise ValueError(f"unknown perturbation {name!r}")
    if severity is None:
        raise ValueError("severity is required for a perturbation")
    rng = np.random.default_rng([int(seed), int(index), sum(map(ord, name))])
    return PERTURBATIONS[name](arr, float(severity), rng)


class PerturbedImages:
    """Séquence paresseuse d'images perturbées, compatible avec RegionSelectionEnv."""

    def __init__(self, images: Sequence, name: str, severity: float | None, *, seed: int) -> None:
        if len(images) == 0:
            raise ValueError("images must not be empty")
        self.images = images
        self.name = name
        self.severity = severity
        self.seed = int(seed)
        # Valide le nom tout de suite plutôt qu'au premier accès.
        if name != "clean" and name not in PERTURBATIONS:
            raise ValueError(f"unknown perturbation {name!r}")

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, index: int) -> np.ndarray:
        if isinstance(index, slice):
            return [self[i] for i in range(*index.indices(len(self)))]
        return apply_perturbation(self.images[index], self.name, self.severity, seed=self.seed, index=index)
