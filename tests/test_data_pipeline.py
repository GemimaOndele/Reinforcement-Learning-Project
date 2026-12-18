import hashlib
from pathlib import Path
from PIL import Image
from src.data.prepare_dataset import build_manifest
def make_image(path:Path):
    path.parent.mkdir(parents=True,exist_ok=True)
    color=tuple(hashlib.sha256(path.as_posix().encode("utf-8")).digest()[:3])
    Image.new("RGB",(16,16),color=color).save(path)
def test_manifest_split_is_reproducible_and_disjoint(tmp_path):
    classes=["buildings","forest","glacier","mountain","sea","street"]
    for name in classes:
        for i in range(5):make_image(tmp_path/"seg_train"/name/f"{i}.jpg")
        make_image(tmp_path/"seg_test"/name/"test.jpg")
    rows=build_manifest(tmp_path,seed=42);assert rows==build_manifest(tmp_path,seed=42)
    train={r["filepath"] for r in rows if r["split"]=="train"}
    val={r["filepath"] for r in rows if r["split"]=="validation"}
    test={r["filepath"] for r in rows if r["split"]=="test"}
    assert len(train)==24 and len(val)==6 and len(test)==6
    assert not train&val and not (train|val)&test
    assert all(r["source"]=="seg_test" for r in rows if r["split"]=="test")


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


def test_manifest_rejects_identical_image_with_conflicting_labels(tmp_path):
    import pytest
    classes = ["buildings", "forest", "glacier", "mountain", "sea", "street"]
    duplicate_bytes = None
    for index, name in enumerate(classes):
        train_dir = tmp_path / "seg_train" / name
        test_dir = tmp_path / "seg_test" / name
        train_dir.mkdir(parents=True)
        test_dir.mkdir(parents=True)
        path = train_dir / "sample.jpg"
        Image.new("RGB", (16, 16), color=(index * 20, 10, 10)).save(path)
        Image.new("RGB", (16, 16), color=(index * 20, 50, 90)).save(test_dir / "sample.jpg")
        if index == 0:
            duplicate_bytes = path.read_bytes()
    (tmp_path / "seg_train" / "forest" / "conflict.jpg").write_bytes(duplicate_bytes)
    with pytest.raises(ValueError, match="conflicting labels") as exc:
        build_manifest(tmp_path, seed=42)
    message = str(exc.value)
    assert "seg_train/buildings/sample.jpg" in message
    assert "seg_train/forest/conflict.jpg" in message
    assert "label=buildings" in message and "label=forest" in message
    assert "split=train" in message
    assert "No manifest was written" in message


def test_manifest_reports_conflicting_labels_across_official_splits(tmp_path):
    import pytest
    classes = ["buildings", "forest", "glacier", "mountain", "sea", "street"]
    for index, name in enumerate(classes):
        make_image(tmp_path / "seg_train" / name / "train.jpg")
        make_image(tmp_path / "seg_test" / name / "test.jpg")

    conflicting_train = tmp_path / "seg_train" / "glacier" / "same.jpg"
    conflicting_train.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (16, 16), color=(1, 2, 3)).save(conflicting_train)
    conflicting_test = tmp_path / "seg_test" / "mountain" / "same.jpg"
    conflicting_test.parent.mkdir(parents=True, exist_ok=True)
    conflicting_test.write_bytes(conflicting_train.read_bytes())

    with pytest.raises(ValueError, match="conflicting labels") as exc:
        build_manifest(tmp_path, seed=42)
    message = str(exc.value)
    assert "seg_train/glacier/same.jpg" in message
    assert "seg_test/mountain/same.jpg" in message
    assert "split=train" in message and "split=test" in message
    assert "label=glacier" in message and "label=mountain" in message
