"""Decode an embedding mu into cell masses: argmin_{p in simplex} 1/2 ||Z p - mu||^2.

Ridge warm start, then exponentiated gradient (entropic mirror descent).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from kerl_recon.features import cell_features
from kerl_recon.grid import GoalGrid


@dataclass(frozen=True)
class SolverConfig:
    """Decoder hyperparameters.

    ``step`` is in units of ``1 / max_j ||Z_j||^2`` (1.0 = guaranteed descent); ``eps`` lets
    cells zeroed by the ridge start regain mass; ``num_segments`` only splits the jitted loop.
    """

    ridge_lambda: float = 1e-3
    num_iterations: int = 10_000
    num_segments: int = 6
    step: float = 2.0
    eps: float = 1e-12
    blend: float = 0.5
    chunk_size: int = 8192


@dataclass(frozen=True)
class Decoder:
    """Cholesky factor of ``Z Z^T + lambda I`` and EG step, reused across embeddings on a fixed ``Z``."""

    Z: np.ndarray
    Z_device: jax.Array
    chol: np.ndarray
    ridge: float
    eta: float
    config: SolverConfig

    @classmethod
    def create(cls, Z: np.ndarray, config: SolverConfig | None = None) -> Decoder:
        config = SolverConfig() if config is None else config
        Z = np.ascontiguousarray(Z, dtype=np.float32)
        if Z.ndim != 2 or Z.shape[1] == 0:
            raise ValueError(f"Z must have shape (m, N) with N > 0, got {Z.shape}.")
        feature_dim, n_cells = Z.shape

        gram = np.zeros((feature_dim, feature_dim), dtype=np.float64)
        max_sq_norm = 0.0
        for start in range(0, n_cells, config.chunk_size):
            block = Z[:, start : start + config.chunk_size].astype(np.float64)
            gram += block @ block.T
            max_sq_norm = max(max_sq_norm, float(np.max(np.einsum("ij,ij->j", block, block))))

        diagonal_scale = float(np.trace(gram) / max(feature_dim, 1))
        ridge = config.ridge_lambda * max(diagonal_scale, 1e-12)
        chol = np.linalg.cholesky(gram + ridge * np.eye(feature_dim, dtype=np.float64))
        eta = config.step / max(max_sq_norm, 1e-12)

        return cls(
            Z=Z,
            Z_device=jnp.asarray(Z, dtype=jnp.float32),
            chol=chol,
            ridge=ridge,
            eta=eta,
            config=config,
        )

    @property
    def n_cells(self) -> int:
        return int(self.Z.shape[1])

    def matvec(self, p: np.ndarray) -> np.ndarray:
        p = np.asarray(p, dtype=np.float64)
        result = np.zeros(self.Z.shape[0], dtype=np.float64)
        for start in range(0, self.n_cells, self.config.chunk_size):
            stop = min(start + self.config.chunk_size, self.n_cells)
            result += self.Z[:, start:stop].astype(np.float64) @ p[start:stop]
        return result

    def rmatvec(self, v: np.ndarray) -> np.ndarray:
        v = np.asarray(v, dtype=np.float64)
        result = np.empty(self.n_cells, dtype=np.float64)
        for start in range(0, self.n_cells, self.config.chunk_size):
            stop = min(start + self.config.chunk_size, self.n_cells)
            result[start:stop] = self.Z[:, start:stop].astype(np.float64).T @ v
        return result

    def residual(self, p: np.ndarray, mu: np.ndarray) -> float:
        return float(np.linalg.norm(self.matvec(p) - np.asarray(mu, dtype=np.float64)))


def ridge_warm_start(decoder: Decoder, mu: np.ndarray) -> np.ndarray:
    """Unprojected ridge solution ``Z^T (Z Z^T + lambda I)^{-1} mu``."""
    lower = np.linalg.solve(decoder.chol, np.asarray(mu, dtype=np.float64))
    dual = np.linalg.solve(decoder.chol.T, lower)
    return decoder.rmatvec(dual)


def project_to_simplex(p: np.ndarray, eps: float) -> np.ndarray:
    p = np.maximum(np.asarray(p, dtype=np.float64), 0.0) + eps
    return p / p.sum()


@partial(jax.jit, static_argnames=("n_iterations", "eps"))
def eg_iterations(
    Z: jax.Array,
    mu: jax.Array,
    p: jax.Array,
    step_size: jax.Array,
    n_iterations: int,
    eps: float,
) -> jax.Array:
    z_mu = Z.T @ mu

    def body(_: int, current: jax.Array) -> jax.Array:
        gradient = Z.T @ (Z @ current) - z_mu
        log_p = jnp.log(current + eps) - step_size * gradient
        log_p -= jax.scipy.special.logsumexp(log_p)
        return jnp.exp(log_p)

    return jax.lax.fori_loop(0, n_iterations, body, p)


def reconstruct_simplex_mass(
    decoder: Decoder,
    mu: np.ndarray,
    previous_p: np.ndarray | None = None,
) -> tuple[np.ndarray, float]:
    """Return ``(p, ||Z p - mu||)``; ``previous_p`` (previous keyframe) is blended into the warm start for temporal smoothness."""
    config = decoder.config
    mu = np.asarray(mu, dtype=np.float64)
    if mu.shape != (decoder.Z.shape[0],):
        raise ValueError(f"mu must have shape ({decoder.Z.shape[0]},), got {mu.shape}.")

    ridge_p = project_to_simplex(ridge_warm_start(decoder, mu), config.eps)
    if previous_p is None:
        p0 = ridge_p
    else:
        p0 = project_to_simplex(config.blend * ridge_p + (1.0 - config.blend) * previous_p, config.eps)

    p = jnp.asarray(p0, dtype=jnp.float32)
    mu_device = jnp.asarray(mu, dtype=jnp.float32)
    step_size = jnp.asarray(decoder.eta, dtype=jnp.float32)

    segment_size = max(config.num_iterations // max(config.num_segments, 1), 1)
    completed = 0
    while completed < config.num_iterations:
        n_iterations = min(segment_size, config.num_iterations - completed)
        p = eg_iterations(decoder.Z_device, mu_device, p, step_size, int(n_iterations), float(config.eps))
        completed += n_iterations

    result = np.maximum(np.asarray(p, dtype=np.float64), 0.0)
    result /= result.sum()
    return result, decoder.residual(result, mu)


@dataclass(frozen=True)
class DecodeResult:
    """Cell masses ``p``, densities ``p / cell_volume`` and residual ``||Z p - mu||``."""

    p: np.ndarray
    density: np.ndarray
    residual: float


def decode(
    decoder: Decoder,
    grid: GoalGrid,
    mu: np.ndarray,
    previous_p: np.ndarray | None = None,
) -> DecodeResult:
    if decoder.n_cells != grid.n_cells:
        raise ValueError(f"Decoder has {decoder.n_cells} cells but the grid has {grid.n_cells}.")
    p, residual = reconstruct_simplex_mass(decoder, mu, previous_p)
    return DecodeResult(p=p, density=p / grid.cell_volume, residual=residual)


def decode_on_grid(
    grid: GoalGrid,
    bank: dict,
    mu: np.ndarray,
    config: SolverConfig | None = None,
    exact: bool = True,
) -> DecodeResult:
    decoder = Decoder.create(cell_features(grid, bank, exact=exact), config)
    return decode(decoder, grid, mu)
