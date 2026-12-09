"""Build a reproducible manifest; keep seg_test untouched."""
import argparse
import csv
from pathlib import Path
from sklearn.model_selection import train_test_split

EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

def scan(root, folder, split):
    base = root / folder
    if not base.is_dir():
        raise FileNotFoundError(base)
    rows = []
    for class_dir in sorted(p for p in base.iterdir() if p.is_dir()):
        for path in sorted(class_dir.rglob("*")):
            if path.is_file() and path.suffix.lower() in EXTENSIONS:
                rows.append({"filepath": path.relative_to(root).as_posix(),
                             "label": class_dir.name, "split": split, "source": folder})
    if not rows:
        raise ValueError(f"No images found in {base}")
    return rows

def build_manifest(root, validation_fraction=0.2, seed=42):
    if not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must be between 0 and 1")
    train = scan(root, "seg_train", "train")
    test = scan(root, "seg_test", "test")
    classes = sorted({r["label"] for r in train})
    if len(classes) != 6 or {r["label"] for r in test} != set(classes):
        raise ValueError(f"Expected matching six classes; train={classes}")
    train_idx, val_idx = train_test_split(
        range(len(train)), test_size=validation_fraction, random_state=seed,
        stratify=[r["label"] for r in train])
    rows = ([train[i] for i in train_idx] +
            [{**train[i], "split": "validation"} for i in val_idx] + test)
    paths = {s: {r["filepath"] for r in rows if r["split"] == s}
             for s in ("train", "validation", "test")}
    if paths["train"] & paths["validation"] or (paths["train"] | paths["validation"]) & paths["test"]:
        raise RuntimeError("Data leakage detected between splits")
    return sorted(rows, key=lambda r: (r["split"], r["label"], r["filepath"]))

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("outputs/data_manifest.csv"))
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    rows = build_manifest(args.data_root, args.validation_fraction, args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["filepath", "label", "split", "source"])
        writer.writeheader()
        writer.writerows(rows)
    for split in ("train", "validation", "test"):
        print(f"{split}: {sum(r['split'] == split for r in rows)} images")
    print(f"Manifest: {args.output}")

if __name__ == "__main__":
    main()
