"""Environment wrapper for the SRU fork of rsl_rl, which predates the TensorDict interface of Isaac Lab 2.3."""

from __future__ import annotations

from typing import Dict, Tuple

import torch
from isaaclab.envs import ManagerBasedRLEnv


class SruVecEnv:
    """Expose ``(obs, {"observations": groups})`` and time-out flags as rsl_rl 2.x expects them."""

    def __init__(self, env) -> None:
        self.env = env
        base: ManagerBasedRLEnv = env.unwrapped
        self.num_envs, self.device, self.max_episode_length = base.num_envs, base.device, base.max_episode_length
        self.num_actions = base.action_manager.total_action_dim
        self.env.reset()

    @property
    def unwrapped(self) -> ManagerBasedRLEnv:
        return self.env.unwrapped

    @property
    def cfg(self):
        return self.unwrapped.cfg

    @property
    def episode_length_buf(self) -> torch.Tensor:
        return self.unwrapped.episode_length_buf

    @episode_length_buf.setter
    def episode_length_buf(self, value: torch.Tensor) -> None:
        self.unwrapped.episode_length_buf = value

    def get_observations(self) -> Tuple[torch.Tensor, Dict]:
        groups = self.unwrapped.observation_manager.compute()
        return groups["policy"], {"observations": groups}

    def reset(self) -> Tuple[torch.Tensor, Dict]:
        groups, _ = self.env.reset()
        return groups["policy"], {"observations": groups}

    def step(self, actions: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict]:
        groups, rewards, terminated, truncated, extras = self.env.step(actions)
        extras["observations"] = groups
        extras["time_outs"] = truncated
        return groups["policy"], rewards, (terminated | truncated).long(), extras

    def close(self) -> None:
        self.env.close()
