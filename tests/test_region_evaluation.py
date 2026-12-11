import numpy as np
import pytest
from PIL import Image

from scripts.evaluate_region_selection import (
    aggregate_seed_reports,
    crop_box,
    crop_rgb,
    metric_summary,
)


def test_center_crop_is_centered_and_respects_ratio():
    assert crop_box(100, 80, 0.5, mode="center", seed=1) == (25, 20, 75, 60)


def test_random_crop_is_reproducible_and_inside_image():
    first = crop_box(101, 83, 0.6, mode="random", seed=42)
    second = crop_box(101, 83, 0.6, mode="random", seed=42)
    assert first == second
    x0, y0, x1, y1 = first
    assert 0 <= x0 < x1 <= 101
    assert 0 <= y0 < y1 <= 83


def test_crop_rgb_returns_resized_uint8_rgb():
    image = Image.fromarray(np.zeros((40, 60, 3), dtype=np.uint8), mode="RGB")
    result = crop_rgb(image, (10, 5, 50, 35), size=32)
    assert result.shape == (32, 32, 3)
    assert result.dtype == np.uint8


def test_metric_summary_reports_macro_metrics_and_confusion_matrix():
    result = metric_summary([0, 1, 2], [0, 2, 2], ["buildings", "forest", "glacier"])
    assert result["images"] == 3
    assert result["accuracy"] == pytest.approx(2 / 3)
    assert result["macro_f1"] >= 0
    assert len(result["confusion_matrix"]) == 3


def test_seed_aggregation_reports_mean_and_standard_deviation():
    def report(seed, accuracy):
        return {
            "seed": seed,
            "methods": {
                "full_image": {
                    "accuracy": accuracy, "macro_precision": accuracy,
                    "macro_recall": accuracy, "macro_f1": accuracy,
                    "mean_classifier_calls": 1, "mean_steps": 0,
                    "mean_latency_seconds": 0.01,
                }
            },
        }

    result = aggregate_seed_reports([report(42, 0.5), report(43, 0.7)])
    metrics = result["methods"]["full_image"]["accuracy"]
    assert metrics["mean"] == pytest.approx(0.6)
    assert metrics["std"] == pytest.approx(0.1)


@pytest.mark.parametrize("ratio", [0, -0.1, 1.1])
def test_crop_box_rejects_invalid_ratio(ratio):
    with pytest.raises(ValueError, match="ratio"):
        crop_box(100, 80, ratio, mode="center", seed=0)
