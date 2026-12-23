import hashlib
from pathlib import Path

import pytest
from PIL import Image

from src.data.prepare_dataset import build_manifest


def make_image(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    color = tuple(hashlib.sha256(path.as_posix().encode("utf-8")).digest()[:3])
    Image.new("RGB", (16, 16), color=color).save(path)


def test_manifest_split_is_reproducible_and_disjoint(tmp_path):
    classes = ["buildings", "forest", "glacier", "mountain", "sea", "street"]
    for name in classes:
        for i in range(5):
            make_image(tmp_path / "seg_train" / name / f"{i}.jpg")
        make_image(tmp_path / "seg_test" / name / "test.jpg")

    rows = build_manifest(tmp_path, seed=42)
    assert rows == build_manifest(tmp_path, seed=42)
    train = {r["filepath"] for r in rows if r["split"] == "train"}
    val = {r["filepath"] for r in rows if r["split"] == "validation"}
    test = {r["filepath"] for r in rows if r["split"] == "test"}
    assert len(train) == 24 and len(val) == 6 and len(test) == 6
    assert not train & val and not (train | val) & test
    assert all(r["source"] == "seg_test" for r in rows if r["split"] == "test")


def test_manifest_removes_byte_identical_training_duplicates_and_keeps_official_test(tmp_path):
    classes = ["buildings", "forest", "glacier", "mountain", "sea", "street"]
    for index, name in enumerate(classes):
        train_dir = tmp_path / "seg_train" / name
        test_dir = tmp_path / "seg_test" / name
        train_dir.mkdir(parents=True)
        test_dir.mkdir(parents=True)
        image = Image.new("RGB", (16, 16), color=(index * 20, 10, 10))
        image.save(train_dir / "duplicate.jpg")
        image.save(test_dir / "official.jpg")
        for variant in range(1, 7):
            color = (index * 20, variant * 30, 250 - variant * 30)
            Image.new("RGB", (16, 16), color=color).save(train_dir / f"unique_{variant}.jpg")

    rows = build_manifest(tmp_path, seed=42)
    train = [row for row in rows if row["split"] == "train"]
    validation = [row for row in rows if row["split"] == "validation"]
    test = [row for row in rows if row["split"] == "test"]
    train_hashes = {row["sha256"] for row in train}
    validation_hashes = {row["sha256"] for row in validation}
    test_hashes = {row["sha256"] for row in test}
    assert len(test) == 6
    assert not train_hashes & test_hashes
    assert not validation_hashes & test_hashes
    assert not train_hashes & validation_hashes
    assert all(len(row["sha256"]) == 64 for row in rows)


def test_manifest_quarantines_train_only_hashes_with_conflicting_labels(tmp_path):
    classes = ["buildings", "forest", "glacier", "mountain", "sea", "street"]
    for index, name in enumerate(classes):
        for index in range(6):
            make_image(tmp_path / "seg_train" / name / f"unique_{index}.jpg")
        make_image(tmp_path / "seg_test" / name / "test.jpg")

    ambiguous = tmp_path / "seg_train" / "buildings" / "ambiguous.jpg"
    ambiguous.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (16, 16), color=(7, 8, 9)).save(ambiguous)
    conflict = tmp_path / "seg_train" / "street" / "ambiguous.jpg"
    conflict.parent.mkdir(parents=True, exist_ok=True)
    conflict.write_bytes(ambiguous.read_bytes())

    rows = build_manifest(tmp_path, seed=42)
    ambiguous_hash = hashlib.sha256(ambiguous.read_bytes()).hexdigest()
    assert all(row["sha256"] != ambiguous_hash for row in rows if row["split"] != "test")
    assert len({row["label"] for row in rows if row["split"] == "train"}) == 6


def test_manifest_preserves_official_test_and_excludes_conflicting_train_copy(tmp_path):
    classes = ["buildings", "forest", "glacier", "mountain", "sea", "street"]
    for index, name in enumerate(classes):
        for index in range(6):
            make_image(tmp_path / "seg_train" / name / f"unique_{index}.jpg")
        make_image(tmp_path / "seg_test" / name / "test.jpg")

    official = tmp_path / "seg_test" / "mountain" / "official.jpg"
    official.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (16, 16), color=(21, 22, 23)).save(official)
    conflicting_train = tmp_path / "seg_train" / "glacier" / "same_content.jpg"
    conflicting_train.parent.mkdir(parents=True, exist_ok=True)
    conflicting_train.write_bytes(official.read_bytes())

    rows = build_manifest(tmp_path, seed=42)
    digest = hashlib.sha256(official.read_bytes()).hexdigest()
    test_rows = [row for row in rows if row["sha256"] == digest]
    assert len(test_rows) == 1
    assert test_rows[0]["split"] == "test"
    assert test_rows[0]["label"] == "mountain"
    assert all(row["sha256"] != digest for row in rows if row["split"] != "test")


def test_manifest_rejects_conflicting_labels_inside_official_test(tmp_path):
    classes = ["buildings", "forest", "glacier", "mountain", "sea", "street"]
    for name in classes:
        make_image(tmp_path / "seg_train" / name / "train.jpg")
        make_image(tmp_path / "seg_test" / name / "test.jpg")

    official = tmp_path / "seg_test" / "glacier" / "ambiguous.jpg"
    official.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (16, 16), color=(31, 32, 33)).save(official)
    conflict = tmp_path / "seg_test" / "mountain" / "ambiguous.jpg"
    conflict.parent.mkdir(parents=True, exist_ok=True)
    conflict.write_bytes(official.read_bytes())

    with pytest.raises(ValueError, match="Official test contains identical image content"):
        build_manifest(tmp_path, seed=42)


def test_audit_matches_manifest_and_preserves_selection(tmp_path):
    import json
    from src.data.prepare_dataset import CLASSES
    for name in CLASSES:
        for i in range(8):
            make_image(tmp_path / "seg_train" / name / f"{i}.jpg")
        make_image(tmp_path / "seg_test" / name / "official.jpg")
    official = tmp_path / "seg_test" / "forest" / "official.jpg"
    copy = tmp_path / "seg_train" / "street" / "copy.jpg"
    copy.write_bytes(official.read_bytes())
    audit_path = tmp_path / "audit.json"
    rows = build_manifest(tmp_path, seed=42, audit_output=audit_path)
    assert rows == build_manifest(tmp_path, seed=42)
    audit = json.loads(audit_path.read_text())
    for split in ("train", "validation", "test"):
        assert audit["counts"]["manifest_" + split] == sum(r["split"] == split for r in rows)
    digest = hashlib.sha256(official.read_bytes()).hexdigest()
    group = next(g for g in audit["duplicate_groups"] if g["sha256"] == digest)
    assert group["rule_applied"] == "preserve_official_test_exclude_all_train_copies"
    assert {r["label"] for r in group["occurrences"]} == {"forest", "street"}
    assert all(r["split"] == "test" for r in rows if r["sha256"] == digest)

def test_manifest_writes_reproducible_duplicate_audit(tmp_path):
    import json

    classes = ["buildings", "forest", "glacier", "mountain", "sea", "street"]
    for index, name in enumerate(classes):
        for variant in range(5):
            make_image(tmp_path / "seg_train" / name / f"unique_{variant}.jpg")
        make_image(tmp_path / "seg_test" / name / "test.jpg")

    duplicate = tmp_path / "seg_train" / "buildings" / "ambiguous.jpg"
    duplicate.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (16, 16), color=(9, 8, 7)).save(duplicate)
    conflicting = tmp_path / "seg_train" / "street" / "ambiguous.jpg"
    conflicting.parent.mkdir(parents=True, exist_ok=True)
    conflicting.write_bytes(duplicate.read_bytes())

    audit_path = tmp_path / "outputs" / "duplicate_label_audit.json"
    rows = build_manifest(tmp_path, seed=42, audit_output=audit_path)
    audit = json.loads(audit_path.read_text(encoding="utf-8"))

    digest = hashlib.sha256(duplicate.read_bytes()).hexdigest()
    group = next(item for item in audit["duplicate_groups"] if item["sha256"] == digest)
    assert group["rule_applied"] == "quarantine_all_train_occurrences_due_to_conflicting_labels"
    assert {item["label"] for item in group["occurrences"]} == {"buildings", "street"}
    assert {item["split"] for item in group["occurrences"]} == {"train"}
    assert all(row["sha256"] != digest for row in rows)
    assert audit["counts"]["ambiguous_train_only_hashes"] == 1
