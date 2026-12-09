"""Factories d'intégration entre le manifeste R2, ResNet18 et Gymnasium.

Le module importe le classificateur R2 à la demande : la branche R3 peut être
développée séparément, puis fonctionner dès que la PR R2 est intégrée à dev.
"""
import csv
from pathlib import Path

import numpy as np
from PIL import Image

from .region_selection import RegionSelectionEnv


def create_env_from_manifest(
    data_root,
    manifest_path,
    checkpoint_path=None,
    *,
    split="train",
    classifier=None,
    reward_mode=None,
    seed=42,
    **env_kwargs,
):
    """Construit l'environnement à partir du CSV produit par R2.

    train utilise par défaut la récompense label-based. validation/test utilisent
    la confiance sans transmettre les labels à l'environnement.
    """
    if split not in {"train", "validation", "test"}:
        raise ValueError("split must be train, validation or test")
    expected_reward = "label" if split == "train" else "confidence"
    reward_mode = expected_reward if reward_mode is None else reward_mode
    if split != "train" and reward_mode == "label":
        raise ValueError("validation/test must not use label-based rewards")
    if reward_mode == "confidence" and split == "train":
        # Explicitly allowed for debugging, but no labels are passed to env.
        pass

    root = Path(data_root).expanduser()
    manifest = Path(manifest_path).expanduser()
    if not manifest.is_file():
        raise FileNotFoundError(manifest)
    with manifest.open(newline="", encoding="utf-8") as stream:
        rows = [row for row in csv.DictReader(stream) if row.get("split") == split]
    if not rows:
        raise ValueError(f"manifest contains no rows for split={split!r}")

    class_names = sorted({row["label"] for row in rows})
    if len(class_names) != 6:
        raise ValueError(f"expected six classes in split {split!r}, got {class_names}")
    mapping = {name: index for index, name in enumerate(class_names)}
    images, labels = [], []
    for row in rows:
        image_path = root / row["filepath"]
        if not image_path.is_file():
            raise FileNotFoundError(image_path)
        with Image.open(image_path) as image:
            images.append(np.asarray(image.convert("RGB"), dtype=np.uint8))
        labels.append(mapping[row["label"]])

    if classifier is None:
        if checkpoint_path is None:
            raise ValueError("checkpoint_path is required when classifier is not supplied")
        from src.models.classifier import SceneClassifier
        classifier = SceneClassifier(checkpoint_path)

    model_classes = getattr(classifier, "class_names", None)
    if model_classes is not None and list(model_classes) != class_names:
        raise ValueError(
            f"classifier class order {list(model_classes)} differs from manifest {class_names}"
        )

    return RegionSelectionEnv(
        images=images,
        classifier=classifier,
        labels=labels if reward_mode == "label" else None,
        reward_mode=reward_mode,
        **env_kwargs,
    )
