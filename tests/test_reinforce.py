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
