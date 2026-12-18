"""Checkpointing: periodic checkpoint_epoch_<k>.pkl + final.pkl, or a rolling resumable last.pkl."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import jax.numpy as jnp
import wandb
from flax.training.train_state import TrainState
from omegaconf import DictConfig, OmegaConf

from agents.kerl.utils import TrainingState
from utils.utils import load_params, save_params

LAST_CHECKPOINT = "last.pkl"


def get_or_create_wandb_id(run_dir: str) -> str:
    """Return the W&B run id stored in run_dir (created on first call), shared by resumed segments."""
    os.makedirs(run_dir, exist_ok=True)
    id_file = Path(run_dir) / "wandb_id.txt"
    if id_file.exists():
        return id_file.read_text().strip()
    wandb_id = wandb.util.generate_id()
    id_file.write_text(wandb_id)
    return wandb_id


def _train_state_to_dict(train_state: TrainState) -> dict:
    return {
        "params": train_state.params,
        "opt_state": train_state.opt_state,
        "step": train_state.step,
    }


def _restore_train_state(train_state: TrainState, saved: dict) -> TrainState:
    return train_state.replace(
        params=saved["params"],
        opt_state=saved["opt_state"],
        step=saved["step"],
    )


def _params_dict(training_state: TrainingState) -> dict:
    return {
        "actor_params": training_state.actor_state.params,
        "critic_params": training_state.critic_state.params,
        "alpha_params": training_state.alpha_state.params,
    }


def save_checkpoint(
    path: Path,
    training_state: TrainingState,
    feature_bank: dict,
    epoch: int,
    cfg: DictConfig,
) -> None:
    save_params(
        str(path),
        {
            **_params_dict(training_state),
            "feature_bank": feature_bank,
            "env_steps": int(training_state.env_steps),
            "gradient_steps": int(training_state.gradient_steps),
            "epoch": epoch,
            "config": OmegaConf.to_container(cfg, resolve=True),
        },
    )


def save_last_checkpoint(
    run_dir: Path,
    training_state: TrainingState,
    feature_bank: dict,
    epoch: int,
    key: jnp.ndarray,
    final_results: dict,
    training_walltime: float,
    cfg: DictConfig,
) -> None:
    """Atomically write the resumable last.pkl."""
    state_dict = {
        "actor": _train_state_to_dict(training_state.actor_state),
        "critic": _train_state_to_dict(training_state.critic_state),
        "alpha": _train_state_to_dict(training_state.alpha_state),
        **_params_dict(training_state),
        "feature_bank": feature_bank,
        "env_steps": int(training_state.env_steps),
        "gradient_steps": int(training_state.gradient_steps),
        "epoch": epoch,
        "key": key,
        "final_results": final_results,
        "training_walltime": training_walltime,
        "config": OmegaConf.to_container(cfg, resolve=True),
    }
    tmp_path = run_dir / f"{LAST_CHECKPOINT}.tmp"
    save_params(str(tmp_path), state_dict)
    os.replace(tmp_path, run_dir / LAST_CHECKPOINT)


def load_last_checkpoint(
    path: Path,
    training_state: TrainingState,
) -> tuple[TrainingState, dict]:
    saved = load_params(str(path))
    restored = TrainingState(
        env_steps=jnp.asarray(saved["env_steps"], dtype=jnp.float32),
        gradient_steps=jnp.asarray(saved["gradient_steps"], dtype=jnp.float32),
        actor_state=_restore_train_state(training_state.actor_state, saved["actor"]),
        critic_state=_restore_train_state(training_state.critic_state, saved["critic"]),
        alpha_state=_restore_train_state(training_state.alpha_state, saved["alpha"]),
    )
    return restored, saved


def save_actor_snapshot(
    path: Path,
    training_state: TrainingState,
    epoch: int,
    cfg: DictConfig,
) -> None:
    snapshot: dict[str, Any] = {
        "actor_params": training_state.actor_state.params,
        "env_steps": int(training_state.env_steps),
        "epoch": epoch,
        "config": OmegaConf.to_container(cfg, resolve=True),
    }
    save_params(str(path), snapshot)
