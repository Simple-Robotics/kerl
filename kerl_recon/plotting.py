"""Plot a decoded goal distribution over a maze layout (matplotlib is imported lazily)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from kerl_recon.grid import GoalGrid

DENSITY_PERCENTILE = 99.5
DENSITY_GAMMA = 0.42
DEFAULT_CMAP = "magma"
WALL_COLOR = "#b8b8b8"


def marginal_xy_density(grid: GoalGrid, p: np.ndarray) -> np.ndarray:
    """Marginal density on the ``(R_x, R_y)`` lattice; cells with no kept goal cell are NaN."""
    if grid.dim < 2:
        raise ValueError("Plotting needs a goal grid with at least two axes.")
    p = np.asarray(p, dtype=np.float64)
    if p.shape != (grid.n_cells,):
        raise ValueError(f"Expected p of shape ({grid.n_cells},), got {p.shape}.")
    shape_xy = tuple(grid.shape[:2])
    mass = np.zeros(shape_xy, dtype=np.float64)
    np.add.at(mass, (grid.index[:, 0], grid.index[:, 1]), p)
    kept = np.zeros(shape_xy, dtype=bool)
    kept[grid.index[:, 0], grid.index[:, 1]] = True
    density = mass / float(grid.widths[0] * grid.widths[1])
    density[~kept] = np.nan
    return density


def density_scale(densities: Sequence[np.ndarray], percentile: float = DENSITY_PERCENTILE) -> float:
    """Shared display scale: ``percentile`` of the positive finite densities of all panels."""
    positive = [d[np.isfinite(d) & (d > 0.0)] for d in (np.asarray(x) for x in densities)]
    positive = [d for d in positive if d.size]
    if not positive:
        return 1.0
    return max(float(np.percentile(np.concatenate(positive), percentile)), 1e-12)


def visual_intensity(density: np.ndarray, scale: float, gamma: float = DENSITY_GAMMA) -> np.ndarray:
    density = np.asarray(density, dtype=np.float64)
    return np.clip(density / max(scale, 1e-12), 0.0, 1.0) ** gamma


def draw_maze_walls(ax: Any, layout: Sequence[Sequence[object]], cell_size: float, color: str = WALL_COLOR) -> None:
    from matplotlib.patches import Rectangle

    c = float(cell_size)
    for i, row in enumerate(layout):
        for j, value in enumerate(row):
            if value == 1:
                ax.add_patch(
                    Rectangle((i * c - 0.5 * c, j * c - 0.5 * c), c, c, facecolor=color, edgecolor="none", zorder=2)
                )


def plot_density(
    ax: Any,
    grid: GoalGrid,
    p: np.ndarray,
    *,
    scale: float | None = None,
    gamma: float = DENSITY_GAMMA,
    cmap: str = DEFAULT_CMAP,
    layout: Sequence[Sequence[object]] | None = None,
    cell_size: float | None = None,
    agent_xy: Sequence[float] | None = None,
    goal_xy: Sequence[float] | None = None,
    trajectory_xy: np.ndarray | None = None,
    title: str | None = None,
) -> Any:
    """Draw one decoded distribution on ``ax`` (x horizontal, y vertical)."""
    density = marginal_xy_density(grid, p)
    if scale is None:
        scale = density_scale([density])
    intensity = visual_intensity(density, scale, gamma)
    image = ax.imshow(
        np.where(np.isfinite(intensity), intensity, 0.0).T,
        origin="lower",
        extent=(float(grid.lower[0]), float(grid.upper[0]), float(grid.lower[1]), float(grid.upper[1])),
        cmap=cmap,
        vmin=0.0,
        vmax=1.0,
        interpolation="nearest",
        zorder=1,
    )
    if layout is not None:
        if cell_size is None:
            raise ValueError("cell_size is required with layout.")
        draw_maze_walls(ax, layout, cell_size)
    if trajectory_xy is not None and len(trajectory_xy) > 1:
        path = np.asarray(trajectory_xy)
        ax.plot(path[:, 0], path[:, 1], color="white", lw=0.8, alpha=0.7, zorder=3)
    if agent_xy is not None:
        ax.scatter([agent_xy[0]], [agent_xy[1]], s=40, c="white", edgecolors="black", linewidths=0.8, zorder=4)
    if goal_xy is not None:
        ax.scatter(
            [goal_xy[0]], [goal_xy[1]], s=120, marker="*", c="cyan", edgecolors="black", linewidths=0.6, zorder=4
        )
    ax.set_xlim(float(grid.lower[0]), float(grid.upper[0]))
    ax.set_ylim(float(grid.lower[1]), float(grid.upper[1]))
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    if title:
        ax.set_title(title, fontsize=9)
    return image
