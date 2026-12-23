"""Boucle d'entraînement REINFORCE compatible avec l'API Gymnasium."""
from __future__ import annotations
from dataclasses import dataclass
from typing import Any, Callable
import numpy as np
from src.agents.reinforce import ReinforceAgent, Trajectory, act_in_env


@dataclass
class EpisodeLog:
    episode: int
    reward: float
    length: int
    policy_loss: float | None
    stop_count: int = 0
    stop_rate: float = 0.0


def collect_episode(
    env: Any, agent: ReinforceAgent, seed: int | None = None,
    deterministic: bool = False,
) -> tuple[Trajectory, float]:
    """Collecte un épisode complet ; aucune étiquette n'est transmise à l'agent."""
    observation, _info = env.reset(seed=seed)
    observations, actions, rewards = [], [], []
    masks = [] if getattr(getattr(agent, "config", None), "mask_invalid_actions", False) else None
    total_reward = 0.0
    terminated = truncated = False
    while not (terminated or truncated):
        if masks is not None:
            masks.append(env.action_mask().copy())
        action = act_in_env(agent, observation, env, deterministic)
        next_observation, reward, terminated, truncated, _info = env.step(action)
        observations.append(np.asarray(observation).copy())
        actions.append(action)
        rewards.append(float(reward))
        total_reward += float(reward)
        observation = next_observation
    return Trajectory(observations, actions, rewards, masks), total_reward


def train_reinforce(
    env: Any, agent: ReinforceAgent, episodes: int = 1000,
    batch_size: int = 8, seed: int = 42,
    on_update: Callable[[int, float], None] | None = None,
) -> list[EpisodeLog]:
    """Entraîne on-policy par lots de trajectoires complètes."""
    if episodes <= 0 or batch_size <= 0:
        raise ValueError("episodes et batch_size doivent être strictement positifs.")
    logs: list[EpisodeLog] = []
    pending, pending_indices = [], []
    for episode_index in range(episodes):
        trajectory, total_reward = collect_episode(
            env, agent, seed=seed + episode_index, deterministic=False
        )
        logs.append(EpisodeLog(
            episode=episode_index + 1, reward=total_reward,
            length=len(trajectory.actions), policy_loss=None,
            stop_count=trajectory.actions.count(5),
            stop_rate=trajectory.actions.count(5) / len(trajectory.actions),
        ))
        pending.append(trajectory)
        pending_indices.append(len(logs) - 1)
        if len(pending) == batch_size or episode_index == episodes - 1:
            loss = agent.update(pending)
            for log_index in pending_indices:
                logs[log_index].policy_loss = loss
            if on_update is not None:
                on_update(episode_index + 1, loss)
            pending.clear()
            pending_indices.clear()
    return logs


def evaluate_reinforce(
    env: Any, agent: ReinforceAgent, episodes: int = 100,
    seed: int = 10_000,
) -> list[EpisodeLog]:
    """Évalue une politique sans mise à jour, avec sélection d'action déterministe."""
    if episodes <= 0:
        raise ValueError("episodes doit être strictement positif.")
    logs: list[EpisodeLog] = []
    for episode_index in range(episodes):
        _trajectory, total_reward = collect_episode(
            env, agent, seed=seed + episode_index, deterministic=True
        )
        logs.append(EpisodeLog(
            episode=episode_index + 1,
            reward=total_reward,
            length=len(_trajectory.actions),
            policy_loss=None,
            stop_count=_trajectory.actions.count(5),
            stop_rate=_trajectory.actions.count(5) / len(_trajectory.actions),
        ))
    return logs
