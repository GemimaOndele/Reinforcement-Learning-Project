"""Tests unitaires de REINFORCE sans dataset ni CNN pré-entraîné."""
import numpy as np
import pytest
import torch
from src.agents.reinforce import ReinforceAgent, ReinforceConfig, Trajectory, discounted_returns


def test_discounted_returns():
    assert torch.allclose(
        discounted_returns([1.0, 1.0, 1.0], 0.5),
        torch.tensor([1.75, 1.5, 1.0]),
    )


def test_discounted_returns_rejects_invalid_gamma():
    with pytest.raises(ValueError):
        discounted_returns([1.0], 1.5)


def test_agent_returns_valid_action_for_rgb_observation():
    agent = ReinforceAgent(ReinforceConfig(device="cpu"))
    action = agent.act(np.zeros((224, 224, 3), dtype=np.uint8))
    assert 0 <= action < 6


def test_update_changes_policy_parameters():
    torch.manual_seed(7)
    np.random.seed(7)
    agent = ReinforceAgent(ReinforceConfig(normalize_advantages=False))
    before = [parameter.detach().clone() for parameter in agent.policy.parameters()]
    obs = np.random.randint(0, 256, (224, 224, 3), dtype=np.uint8)
    trajectory = Trajectory([obs, obs.copy()], [0, 1], [0.5, 1.0])
    loss = agent.update([trajectory])
    assert np.isfinite(loss)
    assert any(not torch.equal(old, new) for old, new in zip(before, agent.policy.parameters()))


def test_save_and_load_round_trip(tmp_path):
    agent = ReinforceAgent(ReinforceConfig(device="cpu"))
    path = tmp_path / "reinforce.pt"
    agent.save(path)
    restored = ReinforceAgent.load(path)
    obs = np.zeros((224, 224, 3), dtype=np.uint8)
    assert restored.act(obs, deterministic=True) == agent.act(obs, deterministic=True)


class _FakeGymnasiumEnv:
    """Petit environnement déterministe pour tester le contrat reset/step."""

    def __init__(self, episode_length=2):
        self.episode_length = episode_length
        self.steps = 0
        self.reset_seeds = []

    def reset(self, *, seed=None):
        self.steps = 0
        self.reset_seeds.append(seed)
        return np.zeros((224, 224, 3), dtype=np.uint8), {}

    def step(self, action):
        assert 0 <= action < 6
        self.steps += 1
        observation = np.full((224, 224, 3), self.steps, dtype=np.uint8)
        terminated = self.steps >= self.episode_length
        truncated = False
        return observation, 1.0, terminated, truncated, {}


class _FakeAgent:
    """Double de test : expose l'API minimale attendue par la boucle."""

    def __init__(self):
        self.update_batch_sizes = []
        self.deterministic_calls = []

    def act(self, observation, deterministic=False):
        assert observation.shape == (224, 224, 3)
        self.deterministic_calls.append(deterministic)
        return 5

    def update(self, trajectories):
        self.update_batch_sizes.append(len(trajectories))
        return 0.25


def test_collect_episode_respects_gymnasium_terminated():
    from src.training.reinforce import collect_episode

    env = _FakeGymnasiumEnv(episode_length=3)
    trajectory, total_reward = collect_episode(env, _FakeAgent(), seed=123)

    assert len(trajectory.actions) == 3
    assert trajectory.actions == [5, 5, 5]
    assert trajectory.rewards == [1.0, 1.0, 1.0]
    assert total_reward == 3.0
    assert env.reset_seeds == [123]


def test_train_reinforce_updates_full_and_final_partial_batches():
    from src.training.reinforce import train_reinforce

    env = _FakeGymnasiumEnv(episode_length=1)
    agent = _FakeAgent()
    logs = train_reinforce(env, agent, episodes=3, batch_size=2, seed=10)

    assert len(logs) == 3
    assert agent.update_batch_sizes == [2, 1]
    assert [log.episode for log in logs] == [1, 2, 3]
    assert [log.policy_loss for log in logs] == [0.25, 0.25, 0.25]
    assert all(log.stop_count == 1 and log.stop_rate == 1.0 for log in logs)
    assert env.reset_seeds == [10, 11, 12]


def test_train_reinforce_rejects_non_positive_episode_count():
    from src.training.reinforce import train_reinforce

    with pytest.raises(ValueError):
        train_reinforce(_FakeGymnasiumEnv(), _FakeAgent(), episodes=0)


def test_evaluate_reinforce_is_deterministic_and_does_not_update():
    from src.training.reinforce import evaluate_reinforce

    env = _FakeGymnasiumEnv(episode_length=2)
    agent = _FakeAgent()
    logs = evaluate_reinforce(env, agent, episodes=2, seed=50)

    assert len(logs) == 2
    assert [log.reward for log in logs] == [2.0, 2.0]
    assert [log.length for log in logs] == [2, 2]
    assert all(log.policy_loss is None for log in logs)
    assert all(log.stop_count == 2 and log.stop_rate == 1.0 for log in logs)
    assert agent.deterministic_calls == [True, True, True, True]
    assert agent.update_batch_sizes == []
    assert env.reset_seeds == [50, 51]


def test_collect_episode_respects_gymnasium_truncated():
    from src.training.reinforce import collect_episode

    class TruncatedEnv(_FakeGymnasiumEnv):
        def step(self, action):
            observation, reward, _terminated, _truncated, info = super().step(action)
            return observation, reward, False, self.steps >= 2, info

    env = TruncatedEnv(episode_length=10)
    trajectory, total_reward = collect_episode(env, _FakeAgent(), seed=77)

    assert len(trajectory.actions) == 2
    assert total_reward == 2.0


def test_update_accepts_trajectories_of_different_lengths():
    torch.manual_seed(3)
    agent = ReinforceAgent(ReinforceConfig(normalize_advantages=False))
    obs = np.zeros((224, 224, 3), dtype=np.uint8)
    trajectories = [
        Trajectory([obs, obs.copy()], [0, 1], [1.0, 0.5]),
        Trajectory([obs.copy()], [2], [0.25]),
    ]
    loss = agent.update(trajectories)
    assert np.isfinite(loss)


def test_moving_average_for_convergence_plot():
    from scripts.plot_reinforce import moving_average

    assert moving_average([1.0, 3.0, 5.0], 2) == [1.0, 2.0, 4.0]


def test_moving_average_rejects_non_positive_window():
    from scripts.plot_reinforce import moving_average

    with pytest.raises(ValueError):
        moving_average([1.0], 0)


def test_train_reinforce_calls_update_callback_for_partial_batch():
    from src.training.reinforce import train_reinforce

    updates = []
    train_reinforce(
        _FakeGymnasiumEnv(episode_length=1), _FakeAgent(),
        episodes=3, batch_size=2, seed=5,
        on_update=lambda episode, loss: updates.append((episode, loss)),
    )
    assert updates == [(2, 0.25), (3, 0.25)]


def create_runner_test_env():
    """Factory importable par le runner pour son test smoke de bout en bout."""
    return _FakeGymnasiumEnv(episode_length=1)


def test_experiment_runner_writes_checkpoints_and_validation_csv(tmp_path, monkeypatch):
    import csv
    import sys
    from scripts.train_reinforce import main

    output_dir = tmp_path / "reinforce-smoke"
    monkeypatch.setattr(sys, "argv", [
        "train_reinforce.py",
        "--train-env-factory", "test_reinforce:create_runner_test_env",
        "--eval-env-factory", "test_reinforce:create_runner_test_env",
        "--episodes", "2",
        "--eval-episodes", "1",
        "--eval-every-updates", "1",
        "--batch-size", "1",
        "--output-dir", str(output_dir),
    ])
    main()

    assert (output_dir / "reinforce_checkpoint.pt").exists()
    assert (output_dir / "reinforce_checkpoint_episode_000001.pt").exists()
    assert (output_dir / "reinforce_checkpoint_episode_000002.pt").exists()
    assert not (output_dir / "best_reinforce_checkpoint.pt").exists()
    assert (output_dir / "run_config.json").exists()
    with (output_dir / "train_metrics.csv").open(newline="", encoding="utf-8") as stream:
        assert len(list(csv.DictReader(stream))) == 2
    with (output_dir / "eval_metrics.csv").open(newline="", encoding="utf-8") as stream:
        validation_rows = list(csv.DictReader(stream))
    assert len(validation_rows) == 2
    assert [row["episode"] for row in validation_rows] == ["1", "2"]
    assert all(0.0 <= float(row["mean_stop_rate"]) <= 1.0 for row in validation_rows)
    assert all(row["mean_reward"] == "" and row["std_reward"] == "" for row in validation_rows)
    assert all(row["checkpoint"].endswith(".pt") for row in validation_rows)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"num_actions": 1},
        {"learning_rate": 0.0},
        {"gamma": -0.1},
        {"hidden_dim": 0},
    ],
)
def test_reinforce_config_rejects_invalid_hyperparameters(kwargs):
    with pytest.raises(ValueError):
        ReinforceConfig(**kwargs)



def test_experiment_runner_uses_validation_reward_only_when_explicitly_label_free(tmp_path, monkeypatch):
    import sys
    from scripts.train_reinforce import main

    output_dir = tmp_path / "reinforce-label-free-validation"
    monkeypatch.setattr(sys, "argv", [
        "train_reinforce.py",
        "--train-env-factory", "test_reinforce:create_runner_test_env",
        "--eval-env-factory", "test_reinforce:create_runner_test_env",
        "--episodes", "1",
        "--eval-episodes", "1",
        "--eval-every-updates", "1",
        "--batch-size", "1",
        "--validation-reward-is-label-free",
        "--output-dir", str(output_dir),
    ])
    main()

    assert (output_dir / "best_reinforce_checkpoint.pt").exists()
    import json
    metadata = json.loads((output_dir / "run_config.json").read_text(encoding="utf-8"))
    assert metadata["validation_reward_is_label_free"] is True
    assert metadata["checkpoint_selection"] == "best_validation_reward"


def test_uint8_dark_crop_is_scaled_even_when_maximum_is_one():
    from src.agents.reinforce import _to_chw_float
    obs = np.ones((224, 224, 3), dtype=np.uint8)
    assert torch.allclose(_to_chw_float(obs), torch.full((3, 224, 224), 1 / 255))


def test_normalized_float_crop_is_not_rescaled():
    from src.agents.reinforce import _to_chw_float
    obs = np.ones((224, 224, 3), dtype=np.float32)
    assert torch.equal(_to_chw_float(obs), torch.ones((3, 224, 224)))


@pytest.mark.parametrize("kwargs", [
    {"learning_rate": float("nan")},
    {"learning_rate": float("inf")},
    {"gamma": float("nan")},
    {"gamma": float("inf")},
])
def test_reinforce_config_rejects_non_finite_hyperparameters(kwargs):
    with pytest.raises(ValueError):
        ReinforceConfig(**kwargs)


@pytest.mark.parametrize("rewards", [[float("nan")], [float("inf")], [-float("inf")]])
def test_discounted_returns_rejects_non_finite_rewards(rewards):
    with pytest.raises(ValueError):
        discounted_returns(rewards, 0.99)


def test_trajectory_rejects_non_finite_rewards():
    with pytest.raises(ValueError, match="valeurs finies"):
        Trajectory([np.zeros((224, 224, 3), dtype=np.uint8)], [0], [float("nan")])


def test_trajectory_rejects_negative_or_non_integer_actions():
    observation = np.zeros((224, 224, 3), dtype=np.uint8)
    for action in (-1, 1.5):
        with pytest.raises(ValueError, match="entiers"):
            Trajectory([observation], [action], [0.0])
