import json
import subprocess
import sys
from pathlib import Path


def test_v2_r4_aggregator_combines_policy_seeds_and_keeps_shared_eval_seed(tmp_path):
    root = tmp_path / "artifacts"
    for seed, accuracy, macro_f1, delta in (
        (42, 0.60, 0.58, -0.15),
        (43, 0.70, 0.68, -0.05),
        (44, 0.80, 0.78, 0.05),
    ):
        folder = root / f"v2-r4-test-seed-{seed}"
        folder.mkdir(parents=True)
        payload = {
            "meta": {
                "policy_seed": seed,
                "seed": 42,
                "classifier_sha256": "cnn-sha",
                "manifest_sha256": "manifest-sha",
                "split": "test",
                "images": 3000,
            },
            "conditions": {
                "clean": {
                    "methods": {
                        "full_image": {"accuracy": 0.75, "macro_f1": 0.74},
                        "reinforce": {
                            "accuracy": accuracy,
                            "macro_f1": macro_f1,
                            "changed_final_roi_fraction": 0.5,
                            "changed_final_roi_accuracy": accuracy,
                        },
                    },
                    "paired_vs_full_image": {
                        "reinforce": {"accuracy_delta": {"delta": delta}}
                    },
                }
            },
        }
        (folder / "r4_summary.json").write_text(json.dumps(payload), encoding="utf-8")

    output = tmp_path / "summary"
    script = Path(__file__).resolve().parents[1] / "scripts" / "aggregate_v2_r4.py"
    subprocess.run(
        [sys.executable, str(script), str(root), str(output)],
        check=True,
        capture_output=True,
        text=True,
    )
    result = json.loads((output / "r4_multi_seed_summary.json").read_text(encoding="utf-8"))
    assert result["policy_seeds"] == [42, 43, 44]
    assert result["perturbation_bootstrap_seed"] == 42
    reinforce = next(row for row in result["rows"] if row["method"] == "reinforce")
    assert abs(reinforce["accuracy"]["mean"] - 0.70) < 1e-12
    assert reinforce["accuracy"]["sample_std"] > 0
    assert abs(reinforce["delta_vs_full"]["mean"] + 0.05) < 1e-12
    assert abs(reinforce["changed_final_roi_accuracy"]["mean"] - 0.70) < 1e-12
    assert (output / "r4_multi_seed_summary.csv").is_file()
    assert (output / "r4_multi_seed_summary.md").is_file()


def test_v2_r4_aggregator_rejects_mismatched_cnn_hashes(tmp_path):
    root = tmp_path / "artifacts"
    for seed in (42, 43, 44):
        folder = root / f"seed-{seed}"
        folder.mkdir(parents=True)
        payload = {
            "meta": {
                "policy_seed": seed,
                "seed": 42,
                "classifier_sha256": "cnn-sha" if seed != 44 else "other-cnn",
                "manifest_sha256": "manifest-sha",
                "split": "test",
                "images": 3000,
            },
            "conditions": {"clean": {"methods": {"full_image": {"accuracy": 1, "macro_f1": 1}}}},
        }
        (folder / "r4_summary.json").write_text(json.dumps(payload), encoding="utf-8")
    script = Path(__file__).resolve().parents[1] / "scripts" / "aggregate_v2_r4.py"
    result = subprocess.run(
        [sys.executable, str(script), str(root), str(tmp_path / "out")],
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0
    assert "Inconsistent classifier_sha256" in result.stderr
