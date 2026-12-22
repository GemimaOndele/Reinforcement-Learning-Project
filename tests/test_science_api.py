"""The R4 dashboard must distinguish partial seed artifacts from a complete set."""
import json

import pytest

pytest.importorskip("fastapi")
from webapp import api


def _write_seed(root, seed):
    folder = root / "r4" / f"seed_{seed}"
    folder.mkdir(parents=True)
    (folder / "r4_summary.json").write_text(json.dumps({
        "meta": {
            "policy_seed": seed, "split": "test", "images": 3000,
            "classifier_sha256": "c" * 64, "manifest_sha256": "m" * 64,
        },
        "conditions": {
            "clean": {
                "methods": {
                    "full_image": {
                        "accuracy": 0.9, "macro_f1": 0.9, "mean_latency_ms": 10
                    }
                }
            }
        },
    }), encoding="utf-8")


def test_science_endpoint_marks_partial_seed_set(monkeypatch, tmp_path):
    _write_seed(tmp_path, 42)
    monkeypatch.setenv("SCENEFOCUS_RESULTS", str(tmp_path))

    result = api.science()

    assert result["complete"] is False
    assert result["available_seeds"] == [42]
    assert result["missing_seeds"] == [43, 44]
    assert len(result["runs"]) == 1


def test_science_endpoint_marks_three_seed_set_complete(monkeypatch, tmp_path):
    for seed in (42, 43, 44):
        _write_seed(tmp_path, seed)
    monkeypatch.setenv("SCENEFOCUS_RESULTS", str(tmp_path))

    result = api.science()

    assert result["complete"] is True
    assert result["available_seeds"] == [42, 43, 44]
    assert result["missing_seeds"] == []
    assert len(result["runs"]) == 3


def test_science_endpoint_rejects_mixed_model_or_manifest_provenance(monkeypatch, tmp_path):
    for seed, manifest_sha in ((42, "a" * 64), (43, "b" * 64), (44, "a" * 64)):
        folder = tmp_path / "r4" / f"seed_{seed}"
        folder.mkdir(parents=True)
        payload = {
            "meta": {
                "policy_seed": seed, "split": "test",
                "classifier_sha256": "c" * 64,
                "manifest_sha256": manifest_sha, "images": 3000,
            },
            "conditions": {"clean": {"methods": {
                "full_image": {"accuracy": 0.9, "macro_f1": 0.9, "mean_latency_ms": 10}
            }}},
        }
        (folder / "r4_summary.json").write_text(json.dumps(payload), encoding="utf-8")
    monkeypatch.setenv("SCENEFOCUS_RESULTS", str(tmp_path))

    result = api.science()

    assert result["provenance_consistent"] is False
    assert result["complete"] is False
    assert result["runs"] == []


def test_science_endpoint_exposes_paired_mcnemar_p(monkeypatch, tmp_path):
    folder = tmp_path / "r4" / "seed_42"
    folder.mkdir(parents=True)
    (folder / "r4_summary.json").write_text(json.dumps({
        "meta": {
            "policy_seed": 42, "split": "test", "images": 3000,
            "classifier_sha256": "c" * 64, "manifest_sha256": "m" * 64,
        },
        "conditions": {
            "clean": {
                "methods": {
                    "full_image": {"accuracy": 0.9277, "macro_f1": 0.9288, "mean_latency_ms": 17},
                    "reinforce": {"accuracy": 0.929, "macro_f1": 0.9302, "mean_latency_ms": 73},
                },
                "paired_vs_full_image": {"reinforce": {"mcnemar_p": 0.42}},
            }
        },
    }), encoding="utf-8")
    monkeypatch.setenv("SCENEFOCUS_RESULTS", str(tmp_path))

    rows = {row["method"]: row for row in api.science()["runs"][0]["rows"]}

    assert rows["reinforce"]["mcnemar_p"] == 0.42
    assert rows["full_image"]["mcnemar_p"] is None
