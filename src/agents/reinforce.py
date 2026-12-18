"""Implémentation REINFORCE pour l'environnement visuel Gymnasium.

Contrat : observations RGB uint8 (H, W, 3), espace d'action Discrete(6).
Le classificateur et le calcul de la récompense restent dans l'environnement partagé.
L'agent ne reçoit jamais les labels : il optimise les récompenses de env.step().
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical


@dataclass(frozen=True)
class ReinforceConfig:
    num_actions: int = 6
    learning_rate: float = 1e-4
    gamma: float = 0.99
    normalize_advantages: bool = True
    hidden_dim: int = 256
    device: str = "cpu"
    entropy_coef: float = 0.0
    mask_invalid_actions: bool = False

    def __post_init__(self) -> None:
        if self.num_actions <= 1:
            raise ValueError("num_actions doit être supérieur à 1.")
        if not math.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("learning_rate doit être fini et strictement positif.")
        if not math.isfinite(self.gamma) or not 0.0 <= self.gamma <= 1.0:
            raise ValueError("gamma doit être fini et compris entre 0 et 1.")
        if not math.isfinite(self.entropy_coef) or self.entropy_coef < 0:
            raise ValueError("entropy_coef must be finite and nonnegative")
        if self.hidden_dim <= 0:
            raise ValueError("hidden_dim doit être strictement positif.")


@dataclass
class Trajectory:
    observations: list[np.ndarray]
    actions: list[int]
    rewards: list[float]
    masks: list[np.ndarray] | None = None

    def __post_init__(self) -> None:
        if not (len(self.observations) == len(self.actions) == len(self.rewards)):
            raise ValueError("Une trajectoire doit avoir autant d'états, actions et récompenses.")
        if self.masks is not None and len(self.masks) != len(self.actions):
            raise ValueError("Each action needs its original mask")
        if not self.actions:
            raise ValueError("Une trajectoire vide ne peut pas être optimisée.")
        if any(not isinstance(action, (int, np.integer)) or action < 0
               for action in self.actions):
            raise ValueError("Les actions doivent être des entiers positifs ou nuls.")
        if any(not math.isfinite(float(reward)) for reward in self.rewards):
            raise ValueError("Les récompenses doivent être des valeurs finies.")


class PolicyNetwork(nn.Module):
    """Politique catégorielle convolutionnelle pour une observation RGB."""

    def __init__(self, num_actions: int, hidden_dim: int = 256) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=8, stride=4), nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=4, stride=2), nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, stride=1), nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((4, 4)), nn.Flatten(),
        )
        self.policy_head = nn.Sequential(
            nn.Linear(64 * 4 * 4, hidden_dim), nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, num_actions),
        )

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        return self.policy_head(self.features(observations))


def _to_chw_float(observation: np.ndarray | torch.Tensor) -> torch.Tensor:
    """Convertit HWC uint8 ou CHW en tenseur float CHW [0, 1]."""
    tensor = torch.as_tensor(
        observation if isinstance(observation, torch.Tensor) else np.asarray(observation)
    )
    if tensor.ndim != 3:
        raise ValueError(f"Observation attendue en 3 dimensions, reçu {tuple(tensor.shape)}.")
    if tensor.shape[-1] == 3:
        tensor = tensor.permute(2, 0, 1)
    elif tensor.shape[0] != 3:
        raise ValueError("L'observation doit avoir 3 canaux RGB (HWC ou CHW).")
    is_uint8 = tensor.dtype == torch.uint8
    tensor = tensor.contiguous().to(dtype=torch.float32)
    if is_uint8 or (tensor.numel() and tensor.max().item() > 1.0):
        tensor = tensor / 255.0
    return tensor


def discounted_returns(rewards: Sequence[float], gamma: float) -> torch.Tensor:
    """Calcule G_t = r_(t+1) + gamma * G_(t+1)."""
    if not math.isfinite(gamma) or not 0.0 <= gamma <= 1.0:
        raise ValueError("gamma doit être fini et compris entre 0 et 1.")
    if any(not math.isfinite(float(reward)) for reward in rewards):
        raise ValueError("Les récompenses doivent être des valeurs finies.")
    result = torch.zeros(len(rewards), dtype=torch.float32)
    running_return = 0.0
    for index in reversed(range(len(rewards))):
        running_return = float(rewards[index]) + gamma * running_return
        result[index] = running_return
    return result


class ReinforceAgent:
    """Agent REINFORCE on-policy avec baseline batch facultative."""

    def __init__(self, config: ReinforceConfig | None = None) -> None:
        self.config = config or ReinforceConfig()
        self.device = torch.device(self.config.device)
        self.policy = PolicyNetwork(
            self.config.num_actions, self.config.hidden_dim
        ).to(self.device)
        self.optimizer = torch.optim.Adam(
            self.policy.parameters(), lr=self.config.learning_rate
        )

    def _distribution(self, logits, mask=None):
        if self.config.mask_invalid_actions and mask is None:
            raise ValueError("Masked policy requires action mask")
        if mask is not None:
            mask = torch.as_tensor(np.asarray(mask), dtype=torch.bool, device=self.device)
            if mask.ndim == 1:
                mask = mask.unsqueeze(0)
            if mask.shape != logits.shape or not mask.any(dim=-1).all():
                raise ValueError("Invalid action mask")
            logits = logits.masked_fill(~mask, torch.finfo(logits.dtype).min)
        return Categorical(logits=logits)

    def action_distribution(self, observation: np.ndarray | torch.Tensor, mask=None) -> Categorical:
        state = _to_chw_float(observation).unsqueeze(0).to(self.device)
        return self._distribution(self.policy(state), mask)

    @torch.no_grad()
    def act(self, observation: np.ndarray | torch.Tensor, deterministic: bool = False, mask=None) -> int:
        """Échantillonne pendant le train ; argmax pour l'évaluation."""
        distribution = self.action_distribution(observation, mask)
        if deterministic:
            return int(distribution.logits.argmax(dim=-1).item())
        return int(distribution.sample().item())

    def update(self, trajectories: Sequence[Trajectory]) -> float:
        """Mise à jour Monte-Carlo sur des trajectoires complètes on-policy."""
        if not trajectories:
            raise ValueError("Au moins une trajectoire est nécessaire.")

        returns_batch = [
            discounted_returns(item.rewards, self.config.gamma)
            for item in trajectories
        ]

        # Baseline temporelle : moyenne des autres épisodes au même pas.
        advantages = []
        for episode_index, returns in enumerate(returns_batch):
            baseline_values = []
            for timestep in range(len(returns)):
                peers = [
                    other[timestep]
                    for other_index, other in enumerate(returns_batch)
                    if other_index != episode_index and len(other) > timestep
                ]
                baseline_values.append(
                    torch.stack(peers).mean() if peers else torch.tensor(0.0)
                )
            advantages.append(returns - torch.stack(baseline_values))

        flat_advantages = torch.cat(advantages)
        if self.config.normalize_advantages and flat_advantages.numel() > 1:
            std = flat_advantages.std(unbiased=False)
            if std > 1e-8:
                flat_advantages = (flat_advantages - flat_advantages.mean()) / (std + 1e-8)

        log_probabilities, entropies = [], []
        for trajectory in trajectories:
            states = torch.stack([_to_chw_float(obs) for obs in trajectory.observations]).to(self.device)
            actions = torch.as_tensor(trajectory.actions, dtype=torch.long, device=self.device)
            distribution = self._distribution(self.policy(states), trajectory.masks)
            if trajectory.masks is not None:
                masks = torch.as_tensor(np.asarray(trajectory.masks), dtype=torch.bool, device=self.device)
                if not masks.gather(1, actions[:, None]).all():
                    raise ValueError("Trajectory contains a masked action")
            log_probabilities.append(distribution.log_prob(actions))
            entropies.append(distribution.entropy())

        # Une moyenne sur toutes les transitions évite de donner le même poids
        # à chaque épisode lorsque leurs longueurs sont différentes.
        flat_log_probabilities = torch.cat(log_probabilities)
        loss = -(
            flat_log_probabilities
            * flat_advantages.to(self.device).detach()
        ).mean()

        loss = loss - self.config.entropy_coef * torch.cat(entropies).mean()
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(self.policy.parameters(), max_norm=1.0)
        self.optimizer.step()
        return float(loss.detach().cpu().item())

    def save(self, path: str | Path) -> None:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "config": asdict(self.config),
            "policy_state_dict": self.policy.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
        }, destination)

    @classmethod
    def load(cls, path: str | Path, device: str | None = None) -> "ReinforceAgent":
        target = device or "cpu"
        checkpoint = torch.load(path, map_location=target, weights_only=True)
        config_values = dict(checkpoint["config"])
        config_values["device"] = target
        agent = cls(ReinforceConfig(**config_values))
        agent.policy.load_state_dict(checkpoint["policy_state_dict"])
        if "optimizer_state_dict" in checkpoint:
            agent.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        return agent


def act_in_env(agent, observation, env, deterministic=False):
    """Central dispatch: old policies retain original action API; v2 requires masks."""
    if getattr(getattr(agent, "config", None), "mask_invalid_actions", False):
        return agent.act(observation, deterministic=deterministic, mask=env.action_mask())
    return agent.act(observation, deterministic=deterministic)
