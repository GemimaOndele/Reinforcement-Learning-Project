import pytest

from src.environment.trajectory_metrics import summarize_episode_metrics, summarize_trajectory


def test_summarize_trajectory_counts_reset_and_stop_inferences():
    result = summarize_trajectory([
        {"step": 0, "action": "reset"},
        {"step": 1, "action": "right", "score": 0.6, "best_score": 0.6},
        {"step": 2, "action": "stop", "score": 0.7, "best_score": 0.7},
    ], stop_reason="agent_stop")
    assert result["steps"] == 2
    assert result["classifier_calls"] == 4
    assert result["action_counts"] == {"right": 1, "stop": 1}
    assert result["best_score"] == pytest.approx(0.7)


def test_summarize_trajectory_rejects_missing_reset_and_nonfinite_scores():
    with pytest.raises(ValueError, match="start with the reset"):
        summarize_trajectory([{"action": "left"}])
    with pytest.raises(ValueError, match="finite"):
        summarize_trajectory([
            {"action": "reset"},
            {"action": "left", "score": float("nan")},
        ])


def test_summarize_episode_metrics_reports_cost_variability():
    result = summarize_episode_metrics([
        {"steps": 2, "classifier_calls": 4, "stop_reason": "agent_stop"},
        {"steps": 4, "classifier_calls": 6, "stop_reason": "max_steps"},
    ])
    assert result["mean_steps"] == pytest.approx(3)
    assert result["std_steps"] == pytest.approx(1)
    assert result["mean_classifier_calls"] == pytest.approx(5)
    assert result["stop_reasons"] == {"agent_stop": 1, "max_steps": 1}


def test_summarize_episode_metrics_rejects_inconsistent_call_counts():
    with pytest.raises(ValueError, match=r"steps \+ 2"):
        summarize_episode_metrics([{"steps": 2, "classifier_calls": 2}])


def test_summarize_episode_metrics_rejects_empty_input():
    with pytest.raises(ValueError, match="at least one episode"):
        summarize_episode_metrics([])
