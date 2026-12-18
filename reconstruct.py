"""Decode a trained Kerl critic into the distribution of goals ahead and plot it.

python reconstruct.py --run-dir runs/<run> --goal 24,24 --out rho.png                 # state at step --t of a rollout
python reconstruct.py --run-dir runs/<run> --from-rollout --goal 24,24 --out rho.png  # keyframes from --t on
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402

from kerl_recon import (  # noqa: E402
    Decoder,
    SolverConfig,
    cell_features,
    decode,
    env_dims_from_env_id,
    find_checkpoint,
    grid_for_env,
    grid_from_bounds,
    load_checkpoint,
    maze_layout_for_env,
)
from kerl_recon.plotting import (  # noqa: E402
    DENSITY_GAMMA,
    DENSITY_PERCENTILE,
    density_scale,
    marginal_xy_density,
    plot_density,
)


def _floats(text: str) -> list[float]:
    try:
        return [float(v) for v in text.split(",") if v.strip()]
    except ValueError as error:
        raise argparse.ArgumentTypeError(f"expected comma-separated numbers, got {text!r}") from error


_VECTOR_FLAGS = ("--state", "--goal", "--bounds", "--z-range")


def _join_vector_flags(argv: list[str]) -> list[str]:
    """Turn ``--state -4,2`` into ``--state=-4,2`` (argparse reads ``-4,2`` as an option)."""
    out: list[str] = []
    i = 0
    while i < len(argv):
        if argv[i] in _VECTOR_FLAGS and i + 1 < len(argv):
            out.append(f"{argv[i]}={argv[i + 1]}")
            i += 2
        else:
            out.append(argv[i])
            i += 1
    return out


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Decode a Kerl critic into the distribution of goals ahead and plot it.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--run-dir", required=True, help="run directory (or a checkpoint file)")
    parser.add_argument(
        "--checkpoint",
        default="final",
        help="'final' (final.pkl), 'last' (most recent of final.pkl, last.pkl, checkpoint_epoch_<k>.pkl), "
        "or a file name inside --run-dir",
    )
    parser.add_argument(
        "--env",
        default=None,
        help="environment id for the state, rollout and goal grid (default: the run's env.env_id); "
        "must have the same dimensions, e.g. ant_u_maze_eval for a stitching run",
    )
    where = parser.add_mutually_exclusive_group()
    where.add_argument(
        "--state", type=_floats, default=None, help="agent position x,y (or x,y,z), at rest (default: rollout state)"
    )
    where.add_argument("--from-rollout", action="store_true", help="decode keyframes of a policy rollout")
    parser.add_argument(
        "--t",
        type=int,
        default=20,
        help="rollout step to decode (first keyframe with --from-rollout); the agent is at rest at t=0, "
        "so a step where it is already moving (t > 10) gives a more representative prediction",
    )
    parser.add_argument("--goal", type=_floats, default=None, help="commanded goal (default: the reset goal)")
    parser.add_argument("--seed", type=int, default=0, help="seed of env.reset")
    parser.add_argument("--rollout-steps", type=int, default=200, help="rollout length")
    parser.add_argument("--num-frames", type=int, default=4, help="keyframes decoded along the rollout")
    parser.add_argument("--no-blend", action="store_true", help="do not warm-start keyframes from the previous one")
    parser.add_argument("--grid-res", type=int, default=300, help="goal cells per horizontal axis")
    parser.add_argument("--z-res", type=int, default=10, help="cells along the third goal axis (3D goals)")
    parser.add_argument(
        "--z-range", type=_floats, default=[0.0, 2.0], help="height range of the humanoid maze grids (zmin,zmax)"
    )
    parser.add_argument(
        "--bounds",
        type=_floats,
        default=None,
        help="box lo1,hi1,lo2,hi2[,lo3,hi3] of the goal grid; required for non-maze envs, overrides the maze box",
    )
    parser.add_argument("--iterations", type=int, default=SolverConfig.num_iterations, help="solver iterations")
    parser.add_argument("--step", type=float, default=SolverConfig.step, help="EG step in units of 1/max||Z_j||^2")
    parser.add_argument(
        "--point-features",
        action="store_true",
        help="use point features of the cell centers instead of exact cell averages (needed for non-RFF banks)",
    )
    parser.add_argument("--max-z-gb", type=float, default=8.0, help="refuse grids whose Z exceeds this size")
    parser.add_argument("--percentile", type=float, default=DENSITY_PERCENTILE, help="display scale percentile")
    parser.add_argument("--gamma", type=float, default=DENSITY_GAMMA, help="display gamma")
    parser.add_argument("--cmap", default="magma", help="matplotlib colormap")
    parser.add_argument("--dpi", type=int, default=200)
    parser.add_argument("--save-npz", default=None, help="also save the decoded masses and grid to this .npz")
    parser.add_argument("--out", required=True, help="output figure (.png, .pdf, ...)")
    args = parser.parse_args(_join_vector_flags(sys.argv[1:] if argv is None else argv))
    if args.num_frames < 1 or args.rollout_steps < 1 or args.t < 0:
        parser.error("--num-frames and --rollout-steps must be positive and --t non-negative")
    if args.from_rollout and args.t >= args.rollout_steps:
        parser.error("--t must be smaller than --rollout-steps")
    if args.bounds is not None and len(args.bounds) % 2:
        parser.error("--bounds needs pairs lo,hi")
    return args


def resolve_checkpoint(run_dir: str, which: str) -> Path:
    if which in ("final", "last"):
        return find_checkpoint(run_dir, which)
    path = Path(run_dir) / which if Path(run_dir).is_dir() else Path(which)
    if not path.is_file():
        raise FileNotFoundError(f"No checkpoint file {path}.")
    return path


def build_grid(args: argparse.Namespace, env_id: str, goal_dim: int):
    try:
        layout, cell_size, maze_goal_dim = maze_layout_for_env(env_id)
    except ValueError:
        layout, cell_size, maze_goal_dim = None, None, None
    if maze_goal_dim is not None and maze_goal_dim != goal_dim:
        raise ValueError(f"{env_id}: maze grid has {maze_goal_dim} axes but the goal has {goal_dim}.")

    if args.bounds is None:
        if layout is None:
            raise SystemExit(
                f"{env_id} is not a maze environment: pass --bounds lo1,hi1,...,lo{goal_dim},hi{goal_dim} "
                "to decode on a box of goals."
            )
        return grid_for_env(env_id, args.grid_res, tuple(args.z_range), args.z_res), layout, cell_size

    if len(args.bounds) != 2 * goal_dim:
        raise SystemExit(f"--bounds needs {2 * goal_dim} values (lo,hi per goal coordinate) for {env_id}.")
    lower, upper = args.bounds[0::2], args.bounds[1::2]
    resolution = [args.grid_res, args.grid_res] + [args.z_res] * (goal_dim - 2)
    if layout is not None:
        from kerl_recon.grid import maze_free_fn

        return grid_from_bounds(lower, upper, resolution, free_fn=maze_free_fn(layout, cell_size)), layout, cell_size
    return grid_from_bounds(lower, upper, resolution), None, None


def check_points_free(args, layout, cell_size: float) -> None:
    from kerl_recon.grid import maze_free_fn

    free = maze_free_fn(layout, cell_size)
    for name, values in (("--state", args.state), ("--goal", args.goal)):
        if values is None or len(values) < 2:
            continue
        if not free(np.asarray([values[:2]], dtype=np.float64))[0]:
            raise SystemExit(
                f"{name} {values[0]:g},{values[1]:g} is inside a wall or outside the maze "
                f"(block (i, j) is centered at (i*{cell_size:g}, j*{cell_size:g})); pick a free cell."
            )


def _fill(values: list[float] | None, default: np.ndarray, name: str) -> np.ndarray:
    out = np.array(default, dtype=np.float32)
    if values is None:
        return out
    if not 1 <= len(values) <= out.shape[0]:
        raise SystemExit(f"{name} takes at most {out.shape[0]} coordinates, got {len(values)}.")
    out[: len(values)] = values
    return out


def collect_states(args, ckpt, env_id: str):
    """Return ``(states, actions, labels, steps, achieved, goal)``; ``steps`` is None without a rollout."""
    import jax
    import jax.numpy as jnp

    from utils.make_env import make_env

    env, state_dim, g0, g1 = make_env(env_id)
    reset_state = jax.jit(env.reset)(jax.random.PRNGKey(args.seed))
    obs = np.asarray(reset_state.obs, dtype=np.float32)
    goal = _fill(args.goal, obs[state_dim:], "--goal")

    if args.state is not None:
        state = obs[:state_dim].copy()
        state[g0:g1] = _fill(args.state, state[g0:g1], "--state")
        action = ckpt.act(np.concatenate([state, goal]))
        label = "s = (" + ", ".join(f"{v:g}" for v in args.state) + ")"
        return state[None], action[None], [label], None, state[None, g0:g1], goal

    goal_device = jnp.asarray(goal)

    @jax.jit
    def policy_step(env_state):
        policy_obs = jnp.concatenate([env_state.obs[:state_dim], goal_device])
        mean, _ = ckpt.actor.apply(ckpt.actor_params, policy_obs[None])
        action = jnp.tanh(mean[0])
        return env.step(env_state, action), action

    n_steps = args.rollout_steps if args.from_rollout else args.t
    env_state = reset_state
    states, actions = [], []
    for _ in range(n_steps + 1):
        next_state, action = policy_step(env_state)
        states.append(np.asarray(env_state.obs[:state_dim], dtype=np.float32))
        actions.append(np.asarray(action, dtype=np.float32))
        env_state = next_state
    states, actions = np.stack(states), np.stack(actions)
    if not np.all(np.isfinite(states)):
        raise SystemExit("The rollout diverged (non-finite states); try fewer --rollout-steps.")

    if args.from_rollout:
        steps = np.unique(np.round(np.linspace(args.t, args.rollout_steps, args.num_frames)).astype(int))
    else:
        steps = np.asarray([args.t])
    return states[steps], actions[steps], [f"t = {t}" for t in steps], steps, states[:, g0:g1], goal


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)

    try:
        path = resolve_checkpoint(args.run_dir, args.checkpoint)
        dims = env_dims_from_env_id(args.env) if args.env is not None else None
        ckpt = load_checkpoint(path, dims=dims)
    except (FileNotFoundError, ValueError) as error:
        raise SystemExit(f"error: {error}") from error
    env_id = args.env or ckpt.env_id
    print(f"checkpoint: {path} (env {ckpt.env_id}, epoch {ckpt.epoch}, {ckpt.env_steps} env steps)")
    if ckpt.actor is None:
        raise SystemExit(f"{path} has no actor parameters; the policy action is needed.")

    bank = ckpt.feature_bank
    exact = not args.point_features
    if exact and str(bank["type"]) != "rff":
        raise SystemExit(
            f"The feature bank is {bank['type']!r}: exact cell averages need RFF features. "
            "Pass --point-features (no decoding guarantee for non-RFF banks)."
        )

    grid, layout, cell_size = build_grid(args, env_id, ckpt.dims.goal_dim)
    feature_dim = int(bank["output_dim"])
    z_gb = feature_dim * grid.n_cells * 4 / 1e9
    print(f"goal grid: {grid.n_cells} cells (lattice {grid.shape}), m = {feature_dim}, Z = {z_gb:.2f} GB")
    if z_gb > args.max_z_gb:
        raise SystemExit(f"Z would take {z_gb:.1f} GB (> --max-z-gb {args.max_z_gb}); lower --grid-res/--z-res.")

    if layout is not None:
        check_points_free(args, layout, cell_size)

    import matplotlib  # fail early, before the (slow) decoding, if matplotlib is missing

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    states, actions, labels, steps, achieved, goal = collect_states(args, ckpt, env_id)

    t0 = time.time()
    config = SolverConfig(num_iterations=args.iterations, step=args.step)
    decoder = Decoder.create(cell_features(grid, bank, exact=exact), config)
    print(f"cell features and decoder: {time.time() - t0:.1f} s")

    masses, residuals = [], []
    previous = None
    for state, action, label in zip(states, actions, labels):
        t0 = time.time()
        mu = ckpt.embed(state, action)
        result = decode(decoder, grid, mu, previous_p=None if args.no_blend else previous)
        previous = result.p
        masses.append(result.p)
        residuals.append(result.residual)
        rel = result.residual / max(float(np.linalg.norm(mu)), 1e-12)
        print(f"{label}: residual {result.residual:.4g} (relative {rel:.3g}), {time.time() - t0:.1f} s")

    scale = density_scale([marginal_xy_density(grid, p) for p in masses], args.percentile)
    box = (grid.upper[:2] - grid.lower[:2]).astype(float)
    panel_w = 3.2
    panel_h = panel_w * box[1] / box[0]
    fig, axes = plt.subplots(1, len(masses), figsize=(panel_w * len(masses), panel_h + 0.4), squeeze=False)
    g0 = ckpt.dims.goal_start_idx
    for k, (ax, p, state, label) in enumerate(zip(axes[0], masses, states, labels)):
        trajectory = achieved[: steps[k] + 1, :2] if steps is not None else None
        plot_density(
            ax,
            grid,
            p,
            scale=scale,
            gamma=args.gamma,
            cmap=args.cmap,
            layout=layout,
            cell_size=cell_size,
            agent_xy=state[g0 : g0 + 2],
            goal_xy=goal[:2],
            trajectory_xy=trajectory,
            title=label,
        )
    fig.tight_layout()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=args.dpi, bbox_inches="tight")
    print(f"saved {out}")

    if args.save_npz:
        np.savez_compressed(
            args.save_npz,
            p=np.stack(masses),
            residual=np.asarray(residuals),
            states=states,
            actions=actions,
            goal=goal,
            centers=grid.centers,
            index=grid.index,
            widths=grid.widths,
            shape=np.asarray(grid.shape),
            lower=grid.lower,
            upper=grid.upper,
        )
        print(f"saved {args.save_npz}")


if __name__ == "__main__":
    main()
