"""Kerl critic regression loss and tanh-Gaussian policy sampling."""

from __future__ import annotations

import flax.linen as nn
import jax
import jax.numpy as jnp


def sample_tanh_gaussian(
    mean: jnp.ndarray,
    log_std: jnp.ndarray,
    key: jax.Array,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Sample a = tanh(u), u ~ N(mean, std^2), with its tanh-corrected log-density."""
    std = jnp.exp(log_std)
    pre_tanh = mean + std * jax.random.normal(key, shape=mean.shape, dtype=mean.dtype)
    action = nn.tanh(pre_tanh)

    log_probability = jax.scipy.stats.norm.logpdf(pre_tanh, loc=mean, scale=std)
    log_probability -= jnp.log(1.0 - jnp.square(action) + 1e-6)
    log_probability = jnp.sum(log_probability, axis=-1)
    return action, log_probability


def regression_loss(
    predicted_embedding: jnp.ndarray,
    target_goal_feat: jnp.ndarray,
) -> jnp.ndarray:
    """Squared error ||mu(s, a) - z(g+)||^2; its minimiser is the feature-space mean embedding."""
    squared_error = jnp.sum(jnp.square(predicted_embedding - target_goal_feat), axis=-1)
    return jnp.mean(squared_error)
