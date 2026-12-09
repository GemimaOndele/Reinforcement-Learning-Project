from pathlib import Path
from PIL import Image
from src.data.prepare_dataset import build_manifest

def make_image(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (16, 16)).save(path)

def test_manifest_split_is_reproducible_and_disjoint(tmp_path):
    classes = ["buildings", "forest", "glacier", "mountain", "sea", "street"]
    for name in classes:
        for i in range(5):
            make_image(tmp_path / "seg_train" / name / f"{i}.jpg")
        make_image(tmp_path / "seg_test" / name / "test.jpg")
    first = build_manifest(tmp_path, seed=42)
    assert first == build_manifest(tmp_path, seed=42)
    train = {r["filepath"] for r in first if r["split"] == "train"}
    val = {r["filepath"] for r in first if r["split"] == "validation"}
    test = {r["filepath"] for r in first if r["split"] == "test"}
    assert len(train) == 24 and len(val) == 6 and len(test) == 6
    assert not train & val
    assert not (train | val) & test
    assert all(r["source"] == "seg_test" for r in first if r["split"] == "test")
