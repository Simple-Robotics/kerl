"""MLP / residual-MLP encoders and the Gaussian actor."""

from __future__ import annotations

import warnings
from collections.abc import Callable
from typing import Any

import jax.numpy as jnp
from flax import linen as nn
from jax.nn.initializers import variance_scaling, zeros


def default_init() -> Callable:
    """Lecun-uniform kernel initializer."""
    return variance_scaling(1 / 3, "fan_in", "uniform")


def bias_init() -> Callable:
    return zeros


def dense(features: int, **kwargs) -> nn.Dense:
    return nn.Dense(features, kernel_init=default_init(), bias_init=bias_init(), **kwargs)


class _MLPBase(nn.Module):
    network_width: int = 256
    network_depth: int = 4
    activation: Any = nn.swish
    depth_skip: int = 4


class MLP(_MLPBase):
    @nn.compact
    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        for _ in range(self.network_depth):
            x = dense(self.network_width)(x)
            x = nn.LayerNorm()(x)
            x = self.activation(x)
        return x


class ResidualBlock(nn.Module):
    width: int
    depth: int
    activation: Any

    @nn.compact
    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        identity = x
        if x.shape[-1] != self.width:
            identity = dense(self.width, name="proj")(identity)

        for i in range(self.depth):
            x = dense(self.width, name=f"dense_{i}")(x)
            x = nn.LayerNorm(name=f"norm_{i}")(x)
            x = self.activation(x)
        return x + identity


class ResidualMLP(_MLPBase):
    """Input layer followed by ``network_depth // depth_skip`` residual blocks."""

    @nn.compact
    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        x = dense(self.network_width)(x)
        x = nn.LayerNorm()(x)
        x = self.activation(x)

        for i in range(self.network_depth // self.depth_skip):
            x = ResidualBlock(
                width=self.network_width,
                depth=self.depth_skip,
                activation=self.activation,
                name=f"block_{i}",
            )(x)
        return x


def build_mlp(
    width: int,
    depth: int,
    depth_skip: int,
    act: Callable,
    use_residual: bool,
    name: str | None = None,
) -> nn.Module:
    kwargs = dict(network_width=width, network_depth=depth, depth_skip=depth_skip, activation=act)
    if name:
        kwargs["name"] = name

    if use_residual and depth <= depth_skip:
        warnings.warn(
            f"use_residual=True requires depth > depth_skip ; got depth={depth}. Falling back to plain MLP.",
            stacklevel=2,
        )

    cls = ResidualMLP if (use_residual and depth > depth_skip) else MLP
    return cls(**kwargs)


class Actor(nn.Module):
    """Returns (mean, log_std) of a diagonal Gaussian over pre-tanh actions."""

    action_dim: int
    network_width: int = 256
    network_depth: int = 4
    depth_skip: int = 4
    use_residuals: bool = True
    activation: Any = nn.swish

    LOG_STD_MAX: float = 2.0
    LOG_STD_MIN: float = -5.0

    @nn.compact
    def __call__(self, x: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray]:
        x = build_mlp(
            self.network_width,
            self.network_depth,
            self.depth_skip,
            self.activation,
            self.use_residuals,
        )(x)

        mean = dense(self.action_dim)(x)
        log_std = dense(self.action_dim)(x)

        log_std = nn.tanh(log_std)
        log_std = self.LOG_STD_MIN + 0.5 * (self.LOG_STD_MAX - self.LOG_STD_MIN) * (log_std + 1)

        return mean, log_std
