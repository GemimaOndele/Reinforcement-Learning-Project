"""Build a reproducible, content-deduplicated Intel manifest and audit."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

from sklearn.model_selection import train_test_split

EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
CLASSES = ("buildings", "forest", "glacier", "mountain", "sea", "street")


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def scan(root, folder, split):
    root = Path(root).resolve()
    base = root / folder
    if not base.is_dir():
        raise FileNotFoundError(base)
    nested = base / folder
    if nested.is_dir():
        base = nested
    rows = []
    for class_dir in sorted(path for path in base.iterdir() if path.is_dir()):
        for path in sorted(class_dir.rglob("*")):
            if path.is_file() and path.suffix.lower() in EXTENSIONS:
                rows.append({
                    "filepath": path.resolve().relative_to(root).as_posix(),
                    "label": class_dir.name, "split": split, "source": folder,
                    "sha256": sha256_file(path),
                })
    if not rows:
        raise ValueError(f"No images found in {base}")
    return rows


def build_manifest(root, validation_fraction=0.2, seed=42, audit_output=None):
    """Keep official test rows and optionally write a reproducible collision audit.

    The audit is generated from the exact same scan as the manifest. It records
    every repeated content hash, its paths/labels/splits, and the explicit
    policy applied; it never silently relabels or deletes source images.
    """
    root = Path(root).resolve()
    if not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must be between 0 and 1")
    train_all = scan(root, "seg_train", "train")
    test = scan(root, "seg_test", "test")

    rows_by_hash = {}
    for row in train_all + test:
        rows_by_hash.setdefault(row["sha256"], []).append(row)

    test_labels_by_hash = {}
    for row in test:
        test_labels_by_hash.setdefault(row["sha256"], set()).add(row["label"])
    ambiguous_test = {
        digest: labels for digest, labels in test_labels_by_hash.items()
        if len(labels) > 1
    }
    if ambiguous_test:
        details = [
            {"sha256": digest, "labels": sorted(labels),
             "occurrences": sorted(
                 [{"filepath": row["filepath"], "label": row["label"], "split": row["split"]}
                  for row in rows_by_hash[digest]], key=lambda item: item["filepath"])}
            for digest, labels in sorted(ambiguous_test.items())
        ]
        raise ValueError(
            "Official test contains identical image content with conflicting labels; "
            "cannot preserve an unambiguous test cohort: " + json.dumps(details)
        )

    test_hashes = set(test_labels_by_hash)
    ambiguous_train_only = {
        digest for digest, occurrences in rows_by_hash.items()
        if digest not in test_hashes
        and len({row["label"] for row in occurrences if row["split"] == "train"}) > 1
    }

    audit_entries = []
    for digest, occurrences in sorted(rows_by_hash.items()):
        if len(occurrences) < 2:
            continue
        labels = sorted({row["label"] for row in occurrences})
        splits = sorted({row["split"] for row in occurrences})
        if digest in test_hashes and len(labels) > 1:
            rule = "preserve_official_test_exclude_all_train_copies"
        elif digest in test_hashes:
            rule = "preserve_official_test_exclude_all_train_copies"
        elif digest in ambiguous_train_only:
            rule = "quarantine_all_train_occurrences_due_to_conflicting_labels"
        else:
            rule = "keep_one_train_occurrence_drop_exact_duplicates"
        audit_entries.append({
            "sha256": digest,
            "labels": labels,
            "splits": splits,
            "rule_applied": rule,
            "occurrences": sorted(
                [{"filepath": row["filepath"], "label": row["label"], "split": row["split"]}
                 for row in occurrences], key=lambda item: (item["split"], item["filepath"])),
        })

    seen = set()
    train = []
    for row in sorted(train_all, key=lambda item: (item["label"], item["filepath"])):
        digest = row["sha256"]
        if digest in test_hashes or digest in ambiguous_train_only or digest in seen:
            continue
        seen.add(digest)
        train.append(row)

    classes = sorted({row["label"] for row in train})
    if tuple(classes) != CLASSES or {row["label"] for row in test} != set(CLASSES):
        raise ValueError(f"Expected matching six classes; train={classes}")
    counts = {name: sum(row["label"] == name for row in train) for name in CLASSES}
    if min(counts.values()) < 2:
        raise ValueError(f"Need at least two unique training images per class: {counts}")

    train_idx, val_idx = train_test_split(
        range(len(train)), test_size=validation_fraction, random_state=seed,
        stratify=[row["label"] for row in train],
    )
    rows = ([train[i] for i in train_idx]
            + [{**train[i], "split": "validation"} for i in val_idx]
            + test)
    paths = {s: {r["filepath"] for r in rows if r["split"] == s}
             for s in ("train", "validation", "test")}
    hashes = {s: {r["sha256"] for r in rows if r["split"] == s}
              for s in ("train", "validation", "test")}
    if paths["train"] & paths["validation"] or (paths["train"] | paths["validation"]) & paths["test"]:
        raise RuntimeError("Path leakage detected")
    if hashes["train"] & hashes["validation"] or (hashes["train"] | hashes["validation"]) & hashes["test"]:
        raise RuntimeError("Content-hash leakage detected")

    if audit_output is not None:
        audit_path = Path(audit_output)
        audit_path.parent.mkdir(parents=True, exist_ok=True)
        audit = {
            "schema_version": 1,
            "dataset_root": str(root),
            "seed": seed,
            "validation_fraction": validation_fraction,
            "policy": {
                "official_test": "preserve every official test row; never relabel or remove it",
                "train_test_duplicate": "exclude matching train copies",
                "train_only_conflicting_labels": "quarantine all occurrences",
                "train_only_same_label_duplicate": "keep one deterministic occurrence",
            },
            "counts": {
                "scanned_train": len(train_all),
                "scanned_test": len(test),
                "manifest_train": sum(r["split"] == "train" for r in rows),
                "manifest_validation": sum(r["split"] == "validation" for r in rows),
                "manifest_test": sum(r["split"] == "test" for r in rows),
                "repeated_hash_groups": len(audit_entries),
                "ambiguous_train_only_hashes": len(ambiguous_train_only),
                "official_test_unique_hashes": len(test_hashes),
                "train_test_shared_hashes": len(test_hashes & {r["sha256"] for r in train_all}),
            },
            "duplicate_groups": audit_entries,
        }
        audit_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    return sorted(rows, key=lambda r: (r["split"], r["label"], r["filepath"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("outputs/data_manifest.csv"))
    parser.add_argument("--audit-output", type=Path, default=Path("outputs/duplicate_label_audit.json"))
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    rows = build_manifest(args.data_root, args.validation_fraction, args.seed, args.audit_output)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["filepath", "label", "split", "source", "sha256"])
        writer.writeheader()
        writer.writerows(rows)
    for split in ("train", "validation", "test"):
        subset = [row for row in rows if row["split"] == split]
        print(f"{split}: {len(subset)} images / {len({r['label'] for r in subset})} classes")
    print("Exact-content hashes: no overlap between train, validation and test.")
    print(f"Manifest: {args.output}")
    print(f"Duplicate audit: {args.audit_output}")


if __name__ == "__main__":
    main()
