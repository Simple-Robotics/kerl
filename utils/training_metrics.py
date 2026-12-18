from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp


def gradient_norm(grads: Any) -> jnp.ndarray:
    leaves = jax.tree_util.tree_leaves(grads)
    return jnp.sqrt(sum(jnp.sum(g**2) for g in leaves))


def embedding_norms(embeddings: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray]:
    norms = jnp.linalg.norm(embeddings, axis=-1)
    return jnp.mean(norms), jnp.std(norms)


def cosine_similarity_batch(pred: jnp.ndarray, target: jnp.ndarray) -> jnp.ndarray:
    pred_norm = pred / (jnp.linalg.norm(pred, axis=-1, keepdims=True) + 1e-8)
    target_norm = target / (jnp.linalg.norm(target, axis=-1, keepdims=True) + 1e-8)
    return jnp.mean(jnp.sum(pred_norm * target_norm, axis=-1))
