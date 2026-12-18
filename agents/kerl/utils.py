"""Kerl learner state, future-goal relabelling, critic network and actor scores."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any, NamedTuple

import flax
import jax
import jax.numpy as jnp
from flax import linen as nn
from flax.training.train_state import TrainState

from utils.mlp import Actor, build_mlp, dense
from utils.utils import get_activation

Array = jax.Array
# ``critic.apply``: (params, state, action) -> predicted embedding mu(s, a).
CriticApply = Callable[[Any, Array, Array], Array]
# (gamma, state_dim, goal_start_idx, goal_end_idx), see ``relabel_future_goals``.
RelabelConfig = tuple[float, int, int, int]


@flax.struct.dataclass
class TrainingState:
    env_steps: jnp.ndarray
    gradient_steps: jnp.ndarray
    actor_state: TrainState
    critic_state: TrainState
    alpha_state: TrainState


class Transition(NamedTuple):
    """One environment transition (or a stacked trajectory of them)."""

    observation: jnp.ndarray
    action: jnp.ndarray
    reward: jnp.ndarray
    discount: jnp.ndarray
    extras: Any = ()


def relabel_future_goals(
    buffer_config: RelabelConfig,
    transition: Transition,
    sample_key: Array,
) -> Transition:
    """Relabel a (T, ...) segment with future goals, P(t' | t) ∝ gamma^(t' - t); returns T - 1 steps."""
    gamma, obs_dim, goal_start_idx, goal_end_idx = buffer_config

    seq_len = transition.observation.shape[0]
    time_indices = jnp.arange(seq_len)

    is_future = (time_indices[:, None] < time_indices[None, :]).astype(jnp.float32)
    temporal_distance = (time_indices[None, :] - time_indices[:, None]).astype(jnp.float32)
    probabilities = is_future * gamma**temporal_distance

    seeds = transition.extras["state_extras"]["seed"]
    same_trajectory = seeds[:, None] == seeds[None, :]
    # Tiny diagonal mass keeps the categorical defined when t has no future in its episode.
    probabilities = probabilities * same_trajectory.astype(jnp.float32) + jnp.eye(seq_len, dtype=jnp.float32) * 1e-5

    future_indices = jax.random.categorical(
        sample_key,
        jnp.log(probabilities),
        axis=-1,
    )

    future_states = jnp.take(transition.observation, future_indices[:-1], axis=0)
    goals = future_states[:, goal_start_idx:goal_end_idx]
    states = transition.observation[:-1, :obs_dim]
    observations = jnp.concatenate([states, goals], axis=-1)

    extras = {
        "policy_extras": {},
        "state_extras": {
            "truncation": jnp.squeeze(transition.extras["state_extras"]["truncation"][:-1]),
            "seed": jnp.squeeze(transition.extras["state_extras"]["seed"][:-1]),
        },
    }

    return transition._replace(
        observation=jnp.squeeze(observations),
        action=jnp.squeeze(transition.action[:-1]),
        reward=jnp.squeeze(transition.reward[:-1]),
        discount=jnp.squeeze(transition.discount[:-1]),
        extras=extras,
    )


class RFGoalCritic(nn.Module):
    """MLP on concat(s, a) with a linear head of size embed_dim (= feature bank output_dim)."""

    embed_dim: int = 256
    network_width: int = 256
    network_depth: int = 4
    depth_skip: int = 4
    activation: Any = nn.swish
    use_residuals: bool = True

    @nn.compact
    def __call__(self, state: jnp.ndarray, action: jnp.ndarray) -> jnp.ndarray:
        x = jnp.concatenate([state, action], axis=-1)
        x = build_mlp(
            self.network_width,
            self.network_depth,
            self.depth_skip,
            self.activation,
            self.use_residuals,
        )(x)
        return dense(self.embed_dim)(x)


def build_networks(
    config: Mapping[str, Any],
    action_dim: int,
    embed_dim: int,
) -> tuple[Actor, RFGoalCritic]:
    """Build the (uninitialised) actor and critic from a run config, e.g. checkpoint["config"]."""
    arch = config["architecture"]
    activation = get_activation(arch["activation"])
    use_residuals = bool(arch["use_residuals"])
    actor = Actor(
        action_dim=action_dim,
        activation=activation,
        network_width=arch["actor_network_width"],
        network_depth=arch["actor_network_depth"],
        depth_skip=arch["depth_skip"],
        use_residuals=use_residuals,
    )
    critic = RFGoalCritic(
        embed_dim=embed_dim,
        network_width=arch["critic_network_width"],
        network_depth=arch["critic_network_depth"],
        depth_skip=arch["depth_skip"],
        activation=activation,
        use_residuals=use_residuals,
    )
    return actor, critic


def actor_similarity_score(
    critic_apply: CriticApply,
    critic_params: Any,
    state: jnp.ndarray,
    action: jnp.ndarray,
    goal_feat: jnp.ndarray,
) -> jnp.ndarray:
    """Inner product ``<mu(s, a), z(g)>``, the RF estimate of ``E[k(g+, g)]``."""
    prediction = critic_apply(critic_params, state, action)
    return jnp.sum(prediction * goal_feat, axis=-1)


def actor_mmd_score(
    critic_apply: CriticApply,
    critic_params: Any,
    state: jnp.ndarray,
    action: jnp.ndarray,
    goal_feat: jnp.ndarray,
) -> jnp.ndarray:
    """-||mu - z(g)||^2 = 2 <mu, z(g)> - ||mu||^2 up to an action-independent constant."""
    prediction = critic_apply(critic_params, state, action)
    return -jnp.sum(jnp.square(prediction - goal_feat), axis=-1)


_ACTOR_SCORE_FUNCTIONS: dict[str, Callable[..., jnp.ndarray]] = {
    "similarity": actor_similarity_score,
    "mmd": actor_mmd_score,
}


def rf_actor_score(
    critic_apply: CriticApply,
    critic_params: Any,
    state: jnp.ndarray,
    action: jnp.ndarray,
    goal_feat: jnp.ndarray,
    score_type: str = "mmd",
) -> jnp.ndarray:
    """Actor score of shape (B,); score_type in {"mmd", "similarity"}."""
    try:
        score_fn = _ACTOR_SCORE_FUNCTIONS[score_type]
    except KeyError as error:
        supported = ", ".join(sorted(_ACTOR_SCORE_FUNCTIONS))
        raise ValueError(f"Unsupported actor score type {score_type!r}. Supported types: {supported}.") from error

    return score_fn(critic_apply, critic_params, state, action, goal_feat)
