"""Load a trained Kerl actor and critic from a ``train.py`` checkpoint."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from agents.kerl.feature_maps import goal_features as _goal_features
from agents.kerl.utils import RFGoalCritic
from utils.mlp import Actor
from utils.utils import get_activation, load_params


@dataclass(frozen=True)
class EnvDims:
    """Critic input is ``obs[..., :state_dim]``; the achieved goal is ``state[..., goal_start_idx:goal_end_idx]``."""

    state_dim: int
    action_dim: int
    obs_dim: int
    goal_start_idx: int
    goal_end_idx: int

    @property
    def goal_dim(self) -> int:
        return self.goal_end_idx - self.goal_start_idx


def env_dims_from_env_id(env_id: str) -> EnvDims:
    from utils.make_env import make_env

    env, state_dim, goal_start_idx, goal_end_idx = make_env(env_id)
    return EnvDims(
        state_dim=int(state_dim),
        action_dim=int(env.action_size),
        obs_dim=int(env.observation_size),
        goal_start_idx=int(goal_start_idx),
        goal_end_idx=int(goal_end_idx),
    )


def build_networks(config: Mapping[str, Any], action_dim: int, embed_dim: int) -> tuple[Actor, RFGoalCritic]:
    arch = config["architecture"]
    activation = get_activation(arch["activation"])
    actor = Actor(
        action_dim=int(action_dim),
        activation=activation,
        network_width=int(arch["actor_network_width"]),
        network_depth=int(arch["actor_network_depth"]),
        depth_skip=int(arch["depth_skip"]),
        use_residuals=bool(arch["use_residuals"]),
    )
    critic = RFGoalCritic(
        embed_dim=int(embed_dim),
        network_width=int(arch["critic_network_width"]),
        network_depth=int(arch["critic_network_depth"]),
        depth_skip=int(arch["depth_skip"]),
        activation=activation,
        use_residuals=bool(arch["use_residuals"]),
    )
    return actor, critic


@dataclass(frozen=True)
class KerlCheckpoint:
    """A loaded Kerl run (``actor`` is ``None`` if the file has no actor parameters)."""

    path: Path
    config: dict[str, Any]
    dims: EnvDims
    actor: Actor | None
    critic: RFGoalCritic
    actor_params: Any
    critic_params: Any
    feature_bank: dict[str, Any]
    epoch: int
    env_steps: int

    @property
    def env_id(self) -> str:
        return str(self.config["env"]["env_id"])

    def embed(self, state: np.ndarray, action: np.ndarray) -> np.ndarray:
        """``mu_omega(s, a)`` as float64 ``(..., output_dim)``."""
        state = jnp.asarray(state, dtype=jnp.float32)
        action = jnp.asarray(action, dtype=jnp.float32)
        squeeze = state.ndim == 1
        if squeeze:
            state, action = state[None, :], action[None, :]
        if int(self.config["agent"].get("num_critics", 1)) > 1:  # several critics: decode their mean embedding
            mu = jax.vmap(self.critic.apply, in_axes=(0, None, None))(self.critic_params, state, action).mean(0)
        else:
            mu = self.critic.apply(self.critic_params, state, action)
        mu = np.asarray(mu, dtype=np.float64)
        return mu[0] if squeeze else mu

    def goal_features(self, goal: np.ndarray) -> np.ndarray:
        return np.asarray(_goal_features(jnp.asarray(goal, dtype=jnp.float32), self.feature_bank))

    def act(self, obs: np.ndarray) -> np.ndarray:
        if self.actor is None:
            raise ValueError(f"{self.path} has no actor parameters.")
        mean, _ = self.actor.apply(self.actor_params, jnp.asarray(obs, dtype=jnp.float32))
        return np.asarray(jnp.tanh(mean))


def find_checkpoint(run_dir: str | Path, which: str = "final") -> Path:
    """``which="last"``: final.pkl, else last.pkl, else the highest checkpoint_epoch_<k>.pkl."""
    run_dir = Path(run_dir)
    if run_dir.is_file():
        return run_dir
    if not run_dir.is_dir():
        raise FileNotFoundError(f"No such checkpoint file or run directory: {run_dir}")
    if which not in ("final", "last"):
        raise ValueError(f"which must be 'final' or 'last', got {which!r}.")

    candidates = [run_dir / "final.pkl"]
    if which == "last":
        candidates.append(run_dir / "last.pkl")
        epochs = []
        for path in run_dir.glob("checkpoint_epoch_*.pkl"):
            match = re.fullmatch(r"checkpoint_epoch_(\d+)\.pkl", path.name)
            if match:
                epochs.append((int(match.group(1)), path))
        candidates.extend(path for _, path in sorted(epochs, reverse=True))
    for path in candidates:
        if path.is_file():
            return path
    found = sorted(p.name for p in run_dir.glob("*.pkl"))
    raise FileNotFoundError(
        f"No {which!r} checkpoint in {run_dir} (found: {found or 'no .pkl files'}). "
        "Checkpoints are written with train.checkpoint=true."
    )


def _to_numpy(tree: Any) -> Any:
    return jax.tree_util.tree_map(np.asarray, tree)


def load_checkpoint(path: str | Path, *, dims: EnvDims | None = None, which: str = "final") -> KerlCheckpoint:
    path = find_checkpoint(path, which)
    saved = load_params(str(path))
    if not isinstance(saved, Mapping):
        raise ValueError(f"{path} is not a Kerl checkpoint (expected a dict).")
    missing = [key for key in ("critic_params", "feature_bank", "config") if key not in saved]
    if missing:
        raise ValueError(
            f"{path} has no {', '.join(missing)}: it is not a full Kerl checkpoint "
            "(actor_epoch_*.pkl snapshots only contain the actor)."
        )

    config = dict(saved["config"])
    feature_bank = dict(saved["feature_bank"])

    if dims is None:
        if "env_dims" in saved:
            dims = EnvDims(**{k: int(v) for k, v in dict(saved["env_dims"]).items()})
        else:
            dims = env_dims_from_env_id(str(config["env"]["env_id"]))

    if "omegas" in feature_bank:
        bank_goal_dim = int(np.shape(feature_bank["omegas"])[1])
        if bank_goal_dim != dims.goal_dim:
            raise ValueError(
                f"Feature bank goal dimension {bank_goal_dim} does not match the environment goal dimension "
                f"{dims.goal_dim}."
            )

    actor, critic = build_networks(config, dims.action_dim, int(feature_bank["output_dim"]))
    actor_params = saved.get("actor_params")
    return KerlCheckpoint(
        path=path,
        config=config,
        dims=dims,
        actor=actor if actor_params is not None else None,
        critic=critic,
        actor_params=_to_numpy(actor_params) if actor_params is not None else None,
        critic_params=_to_numpy(saved["critic_params"]),
        feature_bank=feature_bank,
        epoch=int(saved.get("epoch", -1)),
        env_steps=int(saved.get("env_steps", -1)),
    )
