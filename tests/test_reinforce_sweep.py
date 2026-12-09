import pytest
from types import SimpleNamespace
from pathlib import Path

from scripts.sweep_reinforce import aggregate_results, build_command, parse_values


def _row(seed, f1, lr=1e-4, gamma=0.99, reward="label"):
    return {
        "seed": seed, "learning_rate": lr, "gamma": gamma,
        "train_reward_mode": reward, "macro_f1": f1,
        "accuracy": f1, "mean_steps": 4.0,
        "stop_episode_fraction": 0.5,
    }


def test_aggregate_results_groups_configs_and_reports_mean_std():
    summary = aggregate_results([
        _row(42, 0.6), _row(43, 0.8), _row(42, 0.7, gamma=0.95),
    ])
    assert len(summary) == 2
    label = next(item for item in summary if item["gamma"] == 0.99)
    assert label["runs"] == 2
    assert label["macro_f1_mean"] == pytest.approx(0.7)
    assert label["macro_f1_std"] == pytest.approx(0.1)


def test_aggregate_results_separates_reward_variants():
    summary = aggregate_results([
        _row(42, 0.6, reward="label"),
        _row(42, 0.7, reward="confidence"),
    ])
    assert {item["train_reward_mode"] for item in summary} == {"label", "confidence"}


def test_aggregate_results_rejects_empty_results():
    with pytest.raises(ValueError, match="Au moins un résultat"):
        aggregate_results([])


def test_parse_values_rejects_empty_list():
    with pytest.raises(ValueError):
        parse_values(" , ")


def test_build_command_passes_experiment_configuration(tmp_path):
    args = SimpleNamespace(
        runner=Path("scripts/run_reinforce_intel.py"),
        data_root=tmp_path / "data", manifest=tmp_path / "manifest.csv",
        classifier=tmp_path / "cnn.pt", episodes=20, batch_size=4,
        eval_episodes=5, eval_every_updates=2, validation_limit=30,
        max_steps=8, device="cpu",
    )
    command = build_command(args, 5e-5, 0.95, "confidence", 43, tmp_path / "run")
    assert "--learning-rate" in command
    assert command[command.index("--gamma") + 1] == "0.95"
    assert command[command.index("--train-reward-mode") + 1] == "confidence"
    assert command[command.index("--seed") + 1] == "43"
