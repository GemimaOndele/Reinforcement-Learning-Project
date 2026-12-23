"""Factories d'intégration entre le manifeste R2, ResNet18 et Gymnasium.

Le module importe le classificateur R2 à la demande : la branche R3 peut être
développée séparément, puis fonctionner dès que la PR R2 est intégrée à dev.
"""
import csv
from pathlib import Path

from .data import ImagePathDataset
from .region_selection import RegionSelectionEnv


def create_env_from_manifest(
    data_root,
    manifest_path,
    checkpoint_path=None,
    *,
    split="train",
    classifier=None,
    reward_mode=None,
    initial_window_ratio=0.75,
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
    root = Path(data_root).expanduser().resolve()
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
    image_paths, labels, seen_paths = [], [], set()
    for row in rows:
        relative_path = Path(row.get("filepath", ""))
        if not row.get("filepath") or relative_path.is_absolute() or ".." in relative_path.parts:
            raise ValueError(f"manifest filepath must be a safe relative path: {row.get('filepath')!r}")
        image_path = (root / relative_path).resolve()
        # Also reject symlinks that would escape the declared dataset root.
        if not image_path.is_relative_to(root):
            raise ValueError(f"manifest filepath escapes data_root: {row['filepath']!r}")
        if image_path in seen_paths:
            raise ValueError(f"manifest contains duplicate filepath: {row['filepath']!r}")
        seen_paths.add(image_path)
        if not image_path.is_file():
            raise FileNotFoundError(image_path)
        if row.get("label") not in mapping:
            raise ValueError(f"unknown label in manifest row: {row.get('label')!r}")
        image_paths.append(image_path)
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
        images=ImagePathDataset(image_paths),
        classifier=classifier,
        labels=labels if reward_mode == "label" else None,
        reward_mode=reward_mode,
        initial_window_ratio=initial_window_ratio,
        **env_kwargs,
    )
