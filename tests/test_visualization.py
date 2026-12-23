import numpy as np
import pytest

matplotlib = pytest.importorskip("matplotlib")
from src.environment.visualization import plot_trajectory


def test_plot_trajectory_creates_png_with_scores_and_actions(tmp_path):
    image = np.zeros((80, 100, 3), dtype=np.uint8)
    trajectory = [
        {"step": 0, "action": "reset", "window_xyxy": (10, 10, 90, 70), "score": 0.5, "best_score": 0.5},
        {"step": 1, "action": "right", "window_xyxy": (20, 10, 90, 70), "selected_window_xyxy": (20, 10, 90, 70), "score": 0.7, "best_score": 0.7},
        {"step": 2, "action": "stop", "window_xyxy": (20, 10, 90, 70), "selected_window_xyxy": (20, 10, 90, 70), "score": 0.7, "best_score": 0.7},
    ]
    output = plot_trajectory(image, trajectory, tmp_path / "trajectory.png")
    assert output.is_file()
    assert output.stat().st_size > 0


def test_plot_trajectory_rejects_out_of_bounds_window(tmp_path):
    image = np.zeros((20, 30, 3), dtype=np.uint8)
    with pytest.raises(ValueError, match="outside image bounds"):
        plot_trajectory(image, [{"step": 0, "window_xyxy": (0, 0, 40, 10)}], tmp_path / "bad.png")


def test_plot_trajectory_rejects_empty_trajectory(tmp_path):
    with pytest.raises(ValueError, match="at least the reset state"):
        plot_trajectory(np.zeros((10, 10, 3), dtype=np.uint8), [], tmp_path / "empty.png")
