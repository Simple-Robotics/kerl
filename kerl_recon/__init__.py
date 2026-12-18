"""Decode a Kerl critic embedding mu(s, a) into a distribution over goal cells."""

from kerl_recon.features import cell_attenuation, cell_features, point_features
from kerl_recon.grid import GoalGrid, grid_for_env, grid_from_bounds, grid_from_maze, maze_free_fn, maze_layout_for_env
from kerl_recon.loading import (
    EnvDims,
    KerlCheckpoint,
    build_networks,
    env_dims_from_env_id,
    find_checkpoint,
    load_checkpoint,
)
from kerl_recon.solver import (
    Decoder,
    DecodeResult,
    SolverConfig,
    decode,
    decode_on_grid,
    eg_iterations,
    project_to_simplex,
    reconstruct_simplex_mass,
    ridge_warm_start,
)

__all__ = [
    "DecodeResult",
    "Decoder",
    "EnvDims",
    "GoalGrid",
    "KerlCheckpoint",
    "SolverConfig",
    "build_networks",
    "cell_attenuation",
    "cell_features",
    "decode",
    "decode_on_grid",
    "eg_iterations",
    "env_dims_from_env_id",
    "find_checkpoint",
    "grid_for_env",
    "grid_from_bounds",
    "grid_from_maze",
    "load_checkpoint",
    "maze_free_fn",
    "maze_layout_for_env",
    "point_features",
    "project_to_simplex",
    "reconstruct_simplex_mass",
    "ridge_warm_start",
]
