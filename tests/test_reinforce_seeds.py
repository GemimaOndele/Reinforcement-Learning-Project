import pytest
from scripts.run_reinforce_seeds import summarize_runs


def _report(seed, f1=0.7, sha="same", mean_steps=4.0):
    return {
        "seed": seed, "classifier_sha256": sha, "manifest_sha256": "manifest",
        "full_validation": {
            "accuracy": f1, "macro_f1": f1, "mean_steps": mean_steps,
            "stop_episode_fraction": 0.5,
        },
    }


def test_summarize_runs_reports_mean_std_seeds_and_classifier_calls():
    result = summarize_runs([_report(42, 0.6), _report(43, 0.8)])
    assert result["seeds"] == [42, 43]
    assert result["runs"] == 2
    assert result["macro_f1"]["mean"] == pytest.approx(0.7)
    assert result["macro_f1"]["std"] == pytest.approx(0.1)
    # reset = full-image baseline + initial crop; each action adds one call.
    assert result["mean_classifier_calls"]["values"] == [6.0, 6.0]
    assert result["mean_classifier_calls"]["mean"] == pytest.approx(6.0)


def test_summarize_runs_classifier_calls_include_two_reset_inferences():
    result = summarize_runs([_report(42, mean_steps=0)])
    assert result["mean_classifier_calls"]["mean"] == pytest.approx(2.0)


def test_summarize_runs_rejects_mixed_classifier_checkpoints():
    with pytest.raises(ValueError, match="classifier_sha256"):
        summarize_runs([_report(42), _report(43, sha="different")])


def test_summarize_runs_rejects_empty_input():
    with pytest.raises(ValueError, match="Au moins un rapport"):
        summarize_runs([])
