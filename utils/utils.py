"""Config, run-naming and checkpoint I/O helpers."""

from __future__ import annotations

import pickle
from collections.abc import Callable, Sequence
from typing import Any

import jax
from etils import epath
from flax import linen as nn
from omegaconf import DictConfig, OmegaConf
from rich.console import Console
from rich.rule import Rule
from rich.syntax import Syntax


def load_params(path: str) -> Any:
    with epath.Path(path).open("rb") as fin:
        return pickle.loads(fin.read())


def save_params(path: str, params: Any) -> None:
    """Pickle params after device_get, so the file loads without jax's private array classes."""
    params = jax.device_get(params)
    with epath.Path(path).open("wb") as fout:
        fout.write(pickle.dumps(params))


def print_config(cfg: DictConfig, resolve: bool = True) -> None:
    console = Console()
    cfg_yaml = OmegaConf.to_yaml(cfg, resolve=resolve)
    syntax = Syntax(cfg_yaml, "yaml", theme="monokai", line_numbers=False)

    console.print()
    console.print(Rule("[bold blue] CONFIGURATION "))
    console.print(syntax)
    console.print(Rule())
    console.print()


ACTIVATIONS = {
    "swish": nn.swish,
    "gelu": nn.gelu,
    "relu": nn.relu,
}


def get_activation(name: str) -> Callable:
    if name.lower() not in ACTIVATIONS:
        raise ValueError(f"Unknown activation '{name}'. Choose from {list(ACTIVATIONS)}.")
    return ACTIVATIONS[name.lower()]


def calculate_steps(cfg: DictConfig) -> DictConfig:
    """Derive the step counters of cfg.train (modified in place)."""
    train = cfg.train
    env_cfg = cfg.env
    cfg.train.env_steps_per_actor_step = train.unroll_length * env_cfg.num_envs
    cfg.train.num_prefill_env_steps = train.min_replay_size * env_cfg.num_envs
    cfg.train.num_prefill_actor_steps = train.min_replay_size // train.unroll_length
    numerator = train.total_env_steps - train.num_prefill_env_steps
    denominator = train.num_epochs * train.env_steps_per_actor_step
    cfg.train.num_training_steps_per_epoch = numerator // denominator
    return cfg


def make_run_name(
    cfg: DictConfig,
    kernel: str | None = None,
    bandwidth: Sequence[float] | None = None,
) -> str:
    run_name = (
        f"{cfg.agent.agent_name}_{cfg.env.env_id}"
        f"_seed:{cfg.seed}"
        f"_B:{cfg.train.batch_size}"
        f"_nenvs:{cfg.env.num_envs}"
        f"_criticwidth:{cfg.architecture.critic_network_width}"
        f"_actorwidth:{cfg.architecture.actor_network_width}"
        f"_criticdepth:{cfg.architecture.critic_network_depth}"
        f"_actordepth:{cfg.architecture.actor_network_depth}"
        f"_embed:{cfg.agent.embed_dim}"
        f"_nepoch:{cfg.train.num_epochs}"
        f"_kernel:{kernel}"
        f"_bw:{bandwidth}"
    )
    return run_name
