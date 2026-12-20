"""R1 integration contract tests; tiny synthetic data is not scientific evidence."""
import csv
import json
import subprocess
import sys
from pathlib import Path
import numpy as np
import pytest
import torch
from PIL import Image
from scripts.run_reinforce_intel import CLASSES, read_manifest, validation_indices, score_candidate


def test_stratified_selection_is_reproducible():
    rows = [{"label": c} for c in CLASSES for _ in range(10)]
    ids = validation_indices(rows, 17, 42)
    assert ids == validation_indices(rows, 17, 42)
    assert len(set(ids)) == 17
    assert {rows[i]["label"] for i in ids} == set(CLASSES)


def test_manifest_rejects_repeated_paths(tmp_path):
    p = tmp_path / "manifest.csv"
    p.write_text("filepath,label,split\nx.jpg,forest,train\nx.jpg,forest,test\n")
    with pytest.raises(ValueError, match="Duplicate"):
        read_manifest(p)


def test_candidate_scoring_uses_labels_only_outside_env():
    class Env:
        reward_mode = "confidence"
        labels = None
        def reset(self, seed=None, options=None):
            self.i = options["image_index"]
            return np.zeros((224,224,3), dtype=np.uint8), {"window_xyxy": (0,0,224,224)}
        def step(self, action):
            assert action == 5
            return np.zeros((224,224,3), dtype=np.uint8), 0.0, True, False, {
                "classifier_probabilities": np.eye(6)[self.i], "window_xyxy": (0,0,224,224)}
    class Agent:
        def act(self, obs, deterministic=False):
            assert deterministic and obs.dtype == np.uint8
            return 5
    rows = [{"label": c} for c in CLASSES]
    score = score_candidate(Env(), Agent(), rows, list(range(6)), 42, 2)
    assert score["macro_f1"] == 1 and score["mean_steps"] == 1
    assert score["unique_final_roi_count"] == 1
    assert score["directional_first_action_fraction"] == 0
    assert score["first_stop_fraction"] == 1
    env = Env()
    env.labels = [0]
    with pytest.raises(ValueError, match="label-free"):
        score_candidate(env, Agent(), rows, [0], 42, 2)


def test_real_r2_r3_interfaces_with_synthetic_fixture(tmp_path):
    # This test is intentionally skipped on R1 alone. The dedicated integration
    # workflow overlays the pinned R2/R3 source files and runs it explicitly.
    pytest.importorskip("src.models.classifier")
    pytest.importorskip("src.environment.factory")
    from src.models.classifier import build_resnet18
    root = tmp_path / "images"
    manifest = tmp_path / "manifest.csv"
    rows = []
    for split in ("train", "validation", "test"):
        for i, label in enumerate(CLASSES):
            rel = f"{split}/{label}/sample.png"
            path = root / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (40, 40), (i*35, 40, 80)).save(path)
            rows.append({"filepath": rel, "label": label, "split": split})
    with manifest.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["filepath","label","split"])
        writer.writeheader()
        writer.writerows(rows)
    cnn = tmp_path / "fixture.pt"
    torch.manual_seed(42)
    model = build_resnet18(6, pretrained=False)
    torch.save({"class_names": list(CLASSES), "model_state_dict": model.state_dict()}, cnn)
    out = tmp_path / "run"
    script = Path(__file__).resolve().parents[1] / "scripts/run_reinforce_intel.py"
    subprocess.run([sys.executable, str(script), "--data-root", str(root),
                    "--manifest", str(manifest), "--classifier", str(cnn),
                    "--output-dir", str(out), "--episodes", "2", "--batch-size", "2",
                    "--eval-episodes", "1", "--eval-every-updates", "1",
                    "--validation-limit", "6", "--max-steps", "2", "--initial-window-ratio", "1.0", "--device", "cpu"],
                   check=True)
    report = json.loads((out / "validation_selection.json").read_text())
    assert report["test_used_for_selection"] is False
    assert report["full_validation"]["images"] == 6
    assert report["environment_kwargs"]["initial_window_ratio"] == 1.0
    assert (out / "best_reinforce_checkpoint.pt").is_file()
    assert len(report["classifier_sha256"]) == 64

    # Confidence reward is an explicit label-free training ablation.
    confidence_out = tmp_path / "run-confidence"
    subprocess.run([sys.executable, str(script), "--data-root", str(root),
                    "--manifest", str(manifest), "--classifier", str(cnn),
                    "--output-dir", str(confidence_out), "--episodes", "1",
                    "--batch-size", "1", "--eval-episodes", "1",
                    "--eval-every-updates", "1", "--validation-limit", "6",
                    "--max-steps", "2", "--train-reward-mode", "confidence",
                    "--device", "cpu"], check=True)
    confidence_report = json.loads(
        (confidence_out / "validation_selection.json").read_text()
    )
    assert confidence_report["train_reward_mode"] == "confidence"
    assert confidence_report["environment_kwargs"]["initial_window_ratio"] == 0.75
