"""Cell-averaged random Fourier features ``Z`` (the decoder's dictionary).

For a box cell, the average of cos(w.g + b) is cos(w.c + b) * prod_d sinc(w_d Delta_d / 2).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from agents.kerl.feature_maps import goal_features
from kerl_recon.grid import GoalGrid

FeatureBank = dict[str, Any]

FEATURE_BATCH_SIZE = 4096


def point_features(points: np.ndarray, bank: FeatureBank, batch_size: int = FEATURE_BATCH_SIZE) -> np.ndarray:
    """Return the ``(m, N)`` matrix whose column ``i`` is ``z(points[i])``."""
    points = np.asarray(points)
    if points.ndim != 2:
        raise ValueError(f"points must have shape (N, D), got {points.shape}.")

    # The bank holds Python strings: close over it instead of passing it to jit.
    feature_batch = jax.jit(lambda goals: jax.vmap(lambda goal: goal_features(goal, bank))(goals))

    blocks = []
    for start in range(0, len(points), batch_size):
        stop = min(start + batch_size, len(points))
        block = feature_batch(jnp.asarray(points[start:stop], dtype=jnp.float32))
        blocks.append(np.asarray(block, dtype=np.float32))
    if not blocks:
        return np.zeros((int(bank["output_dim"]), 0), dtype=np.float32)
    return np.ascontiguousarray(np.concatenate(blocks, axis=0).T, dtype=np.float32)


def cell_attenuation(bank: FeatureBank, widths: Sequence[float]) -> np.ndarray:
    """``a_k = prod_d sinc(W_kd Delta_d / 2)``, tiled as ``[a; a]`` for the sincos embedding."""
    if str(bank["type"]) != "rff":
        raise ValueError("Exact cell averaging requires RFF features; use cell_features(..., exact=False).")

    omegas = np.asarray(jax.device_get(bank["omegas"]), dtype=np.float64)
    widths = [float(w) for w in widths]
    if len(widths) != omegas.shape[1]:
        raise ValueError(f"Got {len(widths)} cell widths for a feature bank of goal dimension {omegas.shape[1]}.")

    # np.sinc(x) = sin(pi x) / (pi x), so sin(t) / t = np.sinc(t / pi).
    attenuation = np.sinc(omegas[:, 0] * widths[0] / 2.0 / np.pi)
    for d in range(1, len(widths)):
        attenuation = attenuation * np.sinc(omegas[:, d] * widths[d] / 2.0 / np.pi)

    embedding = str(bank["rff_embedding"])
    if embedding == "cosine_bias":
        return attenuation.astype(np.float32)
    if embedding == "sincos":
        return np.concatenate([attenuation, attenuation]).astype(np.float32)
    raise ValueError(f"Unsupported RFF embedding: {embedding!r}")


def cell_features(
    grid: GoalGrid,
    bank: FeatureBank,
    exact: bool = True,
    batch_size: int = FEATURE_BATCH_SIZE,
) -> np.ndarray:
    """``(m, N)`` cell features; ``exact=False`` uses cell-center point features (non-RFF banks)."""
    phi = point_features(grid.centers, bank, batch_size=batch_size)
    if not exact:
        return phi
    attenuation = cell_attenuation(bank, grid.widths)
    if phi.shape[0] != attenuation.shape[0]:
        raise RuntimeError("Feature dimension mismatch.")
    return np.ascontiguousarray(phi * attenuation[:, None], dtype=np.float32)
