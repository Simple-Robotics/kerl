"""Policy evaluation on a batch of evaluation environments."""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from typing import Any

import jax
import numpy as np
from brax import envs

# Episode metrics reported when the environment provides them.
_EPISODE_METRICS = (
    "reward",
    "success",
    "success_easy",
    "success_hard",
    "dist",
    "distance_from_origin",
)


def generate_unroll(
    actor_step: Callable,
    training_state: Any,
    env: envs.Env,
    env_state: envs.State,
    unroll_length: int,
    extra_fields: Sequence[str] = (),
) -> tuple[envs.State, Any]:
    """Roll out actor_step(training_state, env, state, extra_fields) -> (next_state, transition)."""

    @jax.jit
    def f(carry, unused_t):
        state = carry
        nstate, transition = actor_step(training_state, env, state, extra_fields)
        return nstate, transition

    final_state, data = jax.lax.scan(f, env_state, (), length=unroll_length)
    return final_state, data


class Evaluator:
    def __init__(
        self,
        actor_step: Callable,
        eval_env: envs.Env,
        num_eval_envs: int,
        episode_length: int,
        key: jax.Array,
    ):
        self._key = key
        self._eval_walltime = 0.0

        eval_env = envs.training.EvalWrapper(eval_env)

        def generate_eval_unroll(training_state, key):
            reset_keys = jax.random.split(key, num_eval_envs)
            eval_first_state = eval_env.reset(reset_keys)
            return generate_unroll(
                actor_step,
                training_state,
                eval_env,
                eval_first_state,
                unroll_length=episode_length,
            )[0]

        self._generate_eval_unroll = jax.jit(generate_eval_unroll)
        self._steps_per_unroll = episode_length * num_eval_envs

    def run_evaluation(
        self,
        training_state: Any,
        training_metrics: dict[str, Any],
        aggregate_episodes: bool = True,
    ) -> dict[str, Any]:
        """eval/episode_success_any is the fraction of episodes that reached the goal at least once."""
        self._key, unroll_key = jax.random.split(self._key)

        t = time.time()
        eval_state = self._generate_eval_unroll(training_state, unroll_key)
        eval_metrics = eval_state.info["eval_metrics"]
        eval_metrics.active_episodes.block_until_ready()
        epoch_eval_time = time.time() - t

        episode_metrics = eval_metrics.episode_metrics
        metrics = {
            f"eval/episode_{name}": (np.mean(episode_metrics[name]) if aggregate_episodes else episode_metrics[name])
            for name in _EPISODE_METRICS
            if name in episode_metrics
        }

        if "success" in episode_metrics:
            metrics["eval/episode_success_any"] = np.mean(episode_metrics["success"] > 0.0)

        metrics["eval/avg_episode_length"] = np.mean(eval_metrics.episode_steps)
        metrics["eval/epoch_eval_time"] = epoch_eval_time
        metrics["eval/sps"] = self._steps_per_unroll / epoch_eval_time
        self._eval_walltime = self._eval_walltime + epoch_eval_time
        metrics = {"eval/walltime": self._eval_walltime, **training_metrics, **metrics}

        return metrics
