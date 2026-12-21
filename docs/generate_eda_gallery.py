"""Galerie EDA reproductible d'images Intel (RL-10), à usage local.

Usage depuis la racine du dépôt:
  python docs/generate_eda_gallery.py --data-root /path/to/intel \\
      --manifest outputs/data_manifest.csv --output-dir outputs/eda_gallery

Source : https://www.kaggle.com/datasets/puneet6060/intel-image-classification
Les photographies ne sont pas incluses dans le dépôt. Respecter les droits
des images avant toute redistribution. Aucun test officiel n'est utilisé.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from PIL import Image, ImageDraw, ImageOps

CLASSES = ("buildings", "forest", "glacier", "mountain", "sea", "street")


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def generate(root, manifest, output, per_class=4):
    root, manifest, output = root.resolve(), manifest.resolve(), output.resolve()
    if not 1 <= per_class <= 10:
        raise ValueError("per_class must be between 1 and 10")
    with manifest.open(newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    selected = []
    for label in CLASSES:
        candidates = sorted(
            (r for r in rows if r["split"] == "train" and r["label"] == label),
            key=lambda r: (r["sha256"], r["filepath"]),
        )
        unique = []
        seen = set()
        for row in candidates:
            if row["sha256"] not in seen:
                unique.append(row)
                seen.add(row["sha256"])
        if len(unique) < per_class:
            raise ValueError(f"Too few distinct train images for {label}")
        selected.extend(unique[:per_class])
    cell_w, cell_h, label_w, top = 170, 170, 120, 52
    gallery = Image.new("RGB", (label_w + per_class * cell_w, top + len(CLASSES) * cell_h), "#f4f6f7")
    draw = ImageDraw.Draw(gallery)
    draw.text((12, 12), "SceneFocus AI | Intel training examples | frozen manifest", fill="#152938")
    for idx, row in enumerate(selected):
        path = (root / row["filepath"]).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            raise ValueError(f"Invalid dataset path: {row['filepath']}")
        if sha(path) != row["sha256"]:
            raise ValueError(f"Dataset hash differs: {row['filepath']}")
        y, x = divmod(idx, per_class)
        if x == 0:
            draw.text((12, top + y * cell_h + 75), row["label"], fill="#152938")
        with Image.open(path) as source:
            thumb = ImageOps.contain(source.convert("RGB"), (150, 150))
        left = label_w + x * cell_w
        upper = top + y * cell_h
        gallery.paste(thumb, (left + (cell_w - thumb.width) // 2, upper + (cell_h - thumb.height) // 2))
    output.mkdir(parents=True, exist_ok=True)
    file = output / "intel_train_gallery.png"
    gallery.save(file)
    provenance = {
        "dataset": "puneet6060/intel-image-classification",
        "manifest_sha256": sha(manifest),
        "gallery_sha256": sha(file),
        "split": "train",
        "selection": "first distinct SHA-256 per class, sorted deterministically",
        "images": selected,
    }
    (output / "gallery_provenance.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    print(f"{len(selected)} verified training images -> {file}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--per-class", type=int, default=4)
    args = p.parse_args()
    generate(args.data_root, args.manifest, args.output_dir, args.per_class)
