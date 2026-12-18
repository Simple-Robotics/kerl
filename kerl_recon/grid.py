"""Regular grids of goal cells; cells are ordered like ``np.meshgrid(..., indexing="ij")`` flattened."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

FreeFn = Callable[[np.ndarray], np.ndarray]

# World size of one maze block (``maze_size_scaling``).
ANT_MAZE_CELL_SIZE = 4.0
HUMANOID_MAZE_CELL_SIZE = 2.0


@dataclass(frozen=True)
class GoalGrid:
    """Kept cells of a regular grid; ``index`` is each cell's lattice index in ``shape``."""

    centers: np.ndarray
    index: np.ndarray
    widths: np.ndarray
    shape: tuple[int, ...]
    lower: np.ndarray
    upper: np.ndarray

    @property
    def n_cells(self) -> int:
        return int(self.centers.shape[0])

    @property
    def dim(self) -> int:
        return int(self.centers.shape[1])

    @property
    def cell_volume(self) -> float:
        return float(np.prod(self.widths))

    def to_dense(self, values: np.ndarray, fill: float = np.nan) -> np.ndarray:
        """Scatter ``(N,)`` values onto the full lattice; dropped cells (walls) get ``fill``."""
        values = np.asarray(values)
        if values.shape != (self.n_cells,):
            raise ValueError(f"Expected values of shape ({self.n_cells},), got {values.shape}.")
        dense = np.full(self.shape, fill, dtype=np.result_type(values.dtype, np.asarray(fill).dtype))
        dense[tuple(self.index.T)] = values
        return dense


def _per_axis(value: int | Sequence[int], dim: int, name: str) -> tuple[int, ...]:
    values = (int(value),) * dim if np.isscalar(value) else tuple(int(v) for v in value)
    if len(values) != dim:
        raise ValueError(f"{name} must have {dim} entries, got {len(values)}.")
    if min(values) < 1:
        raise ValueError(f"{name} must be positive, got {values}.")
    return values


def grid_from_bounds(
    lower: Sequence[float],
    upper: Sequence[float],
    resolution: int | Sequence[int],
    free_fn: FreeFn | None = None,
) -> GoalGrid:
    """Grid of ``resolution`` cells per axis on ``[lower, upper]``, keeping cells whose center passes ``free_fn``."""
    lower_arr = np.asarray(lower, dtype=np.float64)
    upper_arr = np.asarray(upper, dtype=np.float64)
    if lower_arr.ndim != 1 or lower_arr.shape != upper_arr.shape:
        raise ValueError("lower and upper must be 1D sequences of the same length.")
    if np.any(upper_arr <= lower_arr):
        raise ValueError(f"Empty box: lower={lower_arr}, upper={upper_arr}.")
    dim = lower_arr.shape[0]
    shape = _per_axis(resolution, dim, "resolution")

    widths = np.asarray([(float(upper_arr[d]) - float(lower_arr[d])) / shape[d] for d in range(dim)])
    axes = [
        np.linspace(
            float(lower_arr[d]) + widths[d] / 2.0,
            float(upper_arr[d]) - widths[d] / 2.0,
            shape[d],
            dtype=np.float32,
        )
        for d in range(dim)
    ]

    lattice = np.meshgrid(*[np.arange(n) for n in shape], indexing="ij")
    index = np.column_stack([axis.ravel() for axis in lattice]).astype(np.int32)
    centers = np.column_stack([axes[d][index[:, d]] for d in range(dim)]).astype(np.float32)

    if free_fn is not None:
        mask = np.asarray(free_fn(centers.astype(np.float64)), dtype=bool)
        if mask.shape != (centers.shape[0],):
            raise ValueError(f"free_fn must return a ({centers.shape[0]},) mask, got {mask.shape}.")
        centers = centers[mask]
        index = index[mask]

    return GoalGrid(
        centers=np.ascontiguousarray(centers, dtype=np.float32),
        index=np.ascontiguousarray(index, dtype=np.int32),
        widths=widths.astype(np.float64),
        shape=shape,
        lower=lower_arr,
        upper=upper_arr,
    )


def _wall_mask(layout: Sequence[Sequence[object]]) -> np.ndarray:
    # Layout entries are 1 (wall), 0 or the "r"/"g" markers (free).
    return np.asarray([[1 if value == 1 else 0 for value in row] for row in layout], dtype=np.int8)


def maze_free_fn(layout: Sequence[Sequence[object]], cell_size: float) -> FreeFn:
    """Free-space test on the first two coordinates; block ``(i, j)`` is centred at ``(i*c, j*c)``."""
    walls = _wall_mask(layout)
    nrows, ncols = walls.shape
    c = float(cell_size)

    def free(points: np.ndarray) -> np.ndarray:
        points = np.asarray(points, dtype=np.float64)
        row = np.floor((points[:, 0] + 0.5 * c) / c).astype(np.int64)
        col = np.floor((points[:, 1] + 0.5 * c) / c).astype(np.int64)
        inside = (row >= 0) & (row < nrows) & (col >= 0) & (col < ncols)
        result = np.zeros(points.shape[0], dtype=bool)
        result[inside] = walls[row[inside], col[inside]] == 0
        return result

    return free


def grid_from_maze(
    layout: Sequence[Sequence[object]],
    cell_size: float,
    resolution: int,
    z_range: tuple[float, float] | None = None,
    z_resolution: int | None = None,
) -> GoalGrid:
    """Grid on the free part of a maze (row index -> x, column -> y); ``z_range`` adds a height axis."""
    walls = _wall_mask(layout)
    nrows, ncols = walls.shape
    c = float(cell_size)
    lower = [-0.5 * c, -0.5 * c]
    upper = [(nrows - 0.5) * c, (ncols - 0.5) * c]
    res: list[int] = [int(resolution), int(resolution)]
    if z_range is not None:
        if z_resolution is None:
            raise ValueError("z_resolution is required with z_range.")
        lower.append(float(z_range[0]))
        upper.append(float(z_range[1]))
        res.append(int(z_resolution))
    return grid_from_bounds(lower, upper, res, free_fn=maze_free_fn(layout, c))


def maze_layout_for_env(env_id: str) -> tuple[list[list[object]], float, int]:
    """Return ``(layout, cell_size, goal_dim)``; ``ant_<maze>_gen_*`` ids share the walls of ``ant_<maze>``."""
    if env_id.startswith("ant_"):
        from envs import ant_maze

        name = env_id[len("ant_") :].split("_gen_")[0]
        layouts = {
            "u_maze": ant_maze.U_MAZE,
            "u_maze_eval": ant_maze.U_MAZE_EVAL,
            "u4_maze": ant_maze.U4_MAZE,
            "u5_maze": ant_maze.U5_MAZE,
            "big_maze": ant_maze.BIG_MAZE,
            "hardest_maze": ant_maze.HARDEST_MAZE,
        }
        if name in layouts:
            return layouts[name], ANT_MAZE_CELL_SIZE, 2
    elif env_id.startswith("humanoid_"):
        from envs import humanoid_maze

        name = env_id[len("humanoid_") :]
        layouts = {
            "u_maze": humanoid_maze.U_MAZE,
            "big_maze": humanoid_maze.BIG_MAZE,
            "hardest_maze": humanoid_maze.HARDEST_MAZE,
        }
        if name in layouts:
            return layouts[name], HUMANOID_MAZE_CELL_SIZE, 3
    raise ValueError(f"{env_id!r} is not a maze environment; build the grid with grid_from_bounds.")


def grid_for_env(
    env_id: str,
    resolution: int = 300,
    z_range: tuple[float, float] = (0.0, 2.0),
    z_resolution: int = 50,
) -> GoalGrid:
    layout, cell_size, goal_dim = maze_layout_for_env(env_id)
    if goal_dim == 2:
        return grid_from_maze(layout, cell_size, resolution)
    return grid_from_maze(layout, cell_size, resolution, z_range=z_range, z_resolution=z_resolution)
