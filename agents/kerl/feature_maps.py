"""Fixed random Fourier goal features z: R^D -> R^m for a (multiscale) shift-invariant kernel.

A bank is a dict holding Python strings: close over it rather than passing it through jax.jit.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import jax
import jax.numpy as jnp

Array = jax.Array
FeatureBank = dict[str, Any]

# Numerical floor for bandwidths.
_EPS = 1e-6


def _sample_cauchy(
    key: Array,
    shape: tuple[int, ...],
    dtype: Any = jnp.float32,
) -> Array:
    """Standard Cauchy samples by inverse-CDF: ``tan(pi (u - 1/2))``, u ~ U(0, 1)."""
    uniform = jax.random.uniform(
        key,
        shape,
        minval=1e-6,
        maxval=1.0 - 1e-6,
        dtype=dtype,
    )
    return jnp.tan(jnp.pi * (uniform - 0.5))


def _features_per_scale(total: int, num_scales: int) -> list[int]:
    """Split ``total`` features across ``num_scales`` bandwidths as evenly as possible."""
    base, remainder = divmod(total, num_scales)
    return [base + int(index < remainder) for index in range(num_scales)]


def _sample_frequencies(
    key: Array,
    kernel: str,
    shape: tuple[int, int],
    bandwidth: float,
) -> Array:
    if kernel == "gaussian":
        standard = jax.random.normal(key, shape, dtype=jnp.float32)
    elif kernel == "laplacian":
        standard = _sample_cauchy(key, shape, dtype=jnp.float32)
    elif kernel == "cauchy":
        standard = jax.random.laplace(key, shape, dtype=jnp.float32)
    else:
        raise ValueError(f"Unsupported RFF kernel: {kernel!r}.")
    return standard / bandwidth


def build_rff_features(
    *,
    key: Array,
    goal_dim: int,
    num_frequencies: int,
    kernel: str,
    bandwidths: Sequence[float],
    rff_embedding: str,
) -> FeatureBank:
    """Sample an RFF bank; frequencies are stratified across bandwidths, omegas rows grouped by bandwidth."""
    omega_key, bias_key = jax.random.split(key)
    scale_keys = jax.random.split(omega_key, len(bandwidths))
    counts = _features_per_scale(int(num_frequencies), len(bandwidths))

    omegas = jnp.concatenate(
        [
            _sample_frequencies(scale_key, kernel, (count, goal_dim), scale)
            for scale_key, scale, count in zip(scale_keys, bandwidths, counts, strict=True)
        ],
        axis=0,
    )

    if rff_embedding == "cosine_bias":
        biases = jax.random.uniform(
            bias_key,
            shape=(omegas.shape[0],),
            minval=0.0,
            maxval=2.0 * jnp.pi,
            dtype=jnp.float32,
        )
        output_dim = int(omegas.shape[0])
    elif rff_embedding == "sincos":
        biases = None
        output_dim = 2 * int(omegas.shape[0])
    else:
        raise ValueError(f"Unsupported RFF embedding: {rff_embedding!r}.")

    return {
        "type": "rff",
        "kernel": kernel,
        "rff_embedding": rff_embedding,
        "omegas": omegas,
        "biases": biases,
        "output_dim": output_dim,
    }


def rff_goal_features(goal: Array, bank: FeatureBank) -> Array:
    omegas = bank["omegas"]
    num_frequencies = omegas.shape[0]
    phase = goal @ omegas.T

    if bank["rff_embedding"] == "cosine_bias":
        phase = phase + bank["biases"]
        scale = jnp.sqrt(jnp.asarray(2.0 / num_frequencies, dtype=goal.dtype))
        return scale * jnp.cos(phase)

    if bank["rff_embedding"] == "sincos":
        # Block order (all cos, then all sin); inner products equal the interleaved form.
        features = jnp.concatenate([jnp.cos(phase), jnp.sin(phase)], axis=-1)
        return features / jnp.sqrt(jnp.asarray(num_frequencies, dtype=goal.dtype))

    raise ValueError(f"Unknown RFF embedding: {bank['rff_embedding']!r}.")


def build_goal_feature_bank(
    *,
    key: Array,
    goal_dim: int,
    embed_dim: int,
    kernel: str,
    bandwidth: Sequence[float],
    rff_embedding: str = "cosine_bias",
) -> FeatureBank:
    """Sample the frozen feature bank; bank["output_dim"] is the critic's output dimension."""
    kernel = kernel.lower()
    rff_embedding = rff_embedding.lower()
    bandwidths = [max(float(value), _EPS) for value in bandwidth]
    if not bandwidths:
        raise ValueError("bandwidth must contain at least one value.")

    if rff_embedding == "sincos":
        if embed_dim % 2 != 0:
            raise ValueError("embed_dim must be even for the sincos RFF embedding.")
        num_frequencies = embed_dim // 2
    else:
        num_frequencies = embed_dim

    return build_rff_features(
        key=key,
        goal_dim=goal_dim,
        num_frequencies=num_frequencies,
        kernel=kernel,
        bandwidths=bandwidths,
        rff_embedding=rff_embedding,
    )


def goal_features(goal: Array, bank: FeatureBank) -> Array:
    if str(bank["type"]) != "rff":
        raise ValueError(f"Unsupported feature bank type {bank['type']!r} (only 'rff').")
    return rff_goal_features(goal, bank)
