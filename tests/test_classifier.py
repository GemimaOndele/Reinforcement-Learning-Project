import numpy as np
import pytest
import torch

from src.models import classifier as classifier_module


class TinyLogitModel(torch.nn.Module):
    def forward(self, tensor):
        return torch.tensor([[5.0, 4.0, 3.0, 2.0, 1.0, 0.0]]).repeat(tensor.shape[0], 1)


def make_checkpoint(path, class_names=None):
    torch.save({
        "model_state_dict": {},
        "class_names": class_names or list(classifier_module.CLASS_NAMES),
        "architecture": "resnet18",
        "image_size": 224,
        "normalization": {
            "mean": list(classifier_module.MEAN),
            "std": list(classifier_module.STD),
        },
    }, path)


def test_scene_classifier_predict_matches_shared_dict_contract(tmp_path, monkeypatch):
    checkpoint = tmp_path / "model.pt"
    make_checkpoint(checkpoint)
    monkeypatch.setattr(classifier_module, "build_resnet18",
                        lambda *args, **kwargs: TinyLogitModel())
    model = classifier_module.SceneClassifier(checkpoint, device="cpu")
    probabilities = model.predict(np.zeros((80, 120, 3), dtype=np.uint8))
    assert list(probabilities) == list(classifier_module.CLASS_NAMES)
    assert sum(probabilities.values()) == pytest.approx(1.0)
    assert model.predict_top1(np.zeros((80, 120, 3), dtype=np.uint8))[0] == "buildings"


@pytest.mark.parametrize("image", [
    np.zeros((20, 20), dtype=np.uint8),
    np.zeros((20, 20, 4), dtype=np.uint8),
    np.full((20, 20, 3), np.nan, dtype=np.float32),
    np.full((20, 20, 3), 256, dtype=np.uint16),
])
def test_scene_classifier_rejects_invalid_numpy_images(tmp_path, monkeypatch, image):
    checkpoint = tmp_path / "model.pt"
    make_checkpoint(checkpoint)
    monkeypatch.setattr(classifier_module, "build_resnet18",
                        lambda *args, **kwargs: TinyLogitModel())
    model = classifier_module.SceneClassifier(checkpoint, device="cpu")
    with pytest.raises(ValueError):
        model.predict(image)


def test_scene_classifier_rejects_incompatible_class_mapping(tmp_path, monkeypatch):
    checkpoint = tmp_path / "model.pt"
    make_checkpoint(checkpoint, class_names=["a", "b", "c", "d", "e", "f"])
    monkeypatch.setattr(classifier_module, "build_resnet18",
                        lambda *args, **kwargs: TinyLogitModel())
    with pytest.raises(ValueError, match="Checkpoint class_names must match"):
        classifier_module.SceneClassifier(checkpoint, device="cpu")


def test_evaluation_rejects_manifest_checkpoint_mismatch(tmp_path):
    from scripts.evaluate_classifier import verify_checkpoint_manifest
    checkpoint = tmp_path / "checkpoint.pt"
    torch.save({"manifest_sha256": "a" * 64}, checkpoint)
    with pytest.raises(ValueError, match="Manifest SHA-256 does not match"):
        verify_checkpoint_manifest(checkpoint, "b" * 64)


def test_evaluation_accepts_matching_manifest_checkpoint(tmp_path):
    from scripts.evaluate_classifier import verify_checkpoint_manifest
    checkpoint = tmp_path / "checkpoint.pt"
    torch.save({"manifest_sha256": "a" * 64}, checkpoint)
    assert verify_checkpoint_manifest(checkpoint, "a" * 64) == "a" * 64
