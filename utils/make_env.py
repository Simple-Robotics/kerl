"""Environment registry: make_env(env_id) -> (env, state_dim, goal_start_idx, goal_end_idx).

The observation is [state (state_dim), goal]; the achieved goal is state[goal_start_idx:goal_end_idx].
ant_<layout>_gen_<k1>f<k2>f... restricts start-goal pairs to those k1, k2, ... cells apart (stitching).
"""

ENV_IDS = (
    "reacher",
    "pusher_easy",
    "pusher_hard",
    "ant",
    "ant_u_maze",
    "ant_u4_maze",
    "ant_u5_maze",
    "ant_big_maze",
    "ant_hardest_maze",
    "ant_u_maze_eval",
    "ant_u_maze_gen_1f2f3f",
    "arm_push_easy",
    "arm_push_hard",
    "arm_binpick_hard",
    "humanoid",
    "humanoid_u_maze",
    "humanoid_big_maze",
    "humanoid_hardest_maze",
)

_ANT_MAZES = ("u_maze", "u_maze_eval", "u4_maze", "u5_maze", "big_maze", "hardest_maze")
_ANT_GEN_MAZES = ("u_maze", "u4_maze", "u5_maze")
_HUMANOID_MAZES = ("u_maze", "big_maze", "hardest_maze")


def _unknown(env_id):
    return ValueError(
        f"Unknown env_id {env_id!r}. Supported env ids: {', '.join(ENV_IDS)} "
        f"(and ant_<{'|'.join(_ANT_GEN_MAZES)}>_gen_<k>f... for stitching)."
    )


def make_env(env_id):
    if env_id == "reacher":
        from envs.reacher import Reacher

        env = Reacher(
            backend="generalized",  # spring produces NaN in the Reacher env, so we use generalized
        )
        state_dim = 10
        goal_start_idx = 4
        goal_end_idx = 7

    elif env_id in ("pusher_easy", "pusher_hard"):
        from envs.pusher import Pusher

        env = Pusher(
            backend="generalized",  # spring fails to load the Pusher assets, so we use generalized
            kind=env_id[len("pusher_") :],
        )
        state_dim = 20
        goal_start_idx = 10
        goal_end_idx = 13

    elif env_id == "ant":
        from envs.ant import Ant

        env = Ant(backend="spring")
        state_dim = 29
        goal_start_idx = 0
        goal_end_idx = 2

    elif env_id.startswith("ant_") and "_gen_" in env_id:
        from envs.ant_maze_generalization import AntMazeGeneralization

        gen_idx = env_id.find("gen")
        maze_layout_name = env_id[4 : gen_idx - 1]
        generalization_config = env_id[gen_idx + 4 :]
        if maze_layout_name not in _ANT_GEN_MAZES or not generalization_config:
            raise _unknown(env_id)
        env = AntMazeGeneralization(
            backend="spring",
            maze_layout_name=maze_layout_name,
            generalization_config=generalization_config,
        )
        state_dim = 29
        goal_start_idx = 0
        goal_end_idx = 2

    elif env_id.startswith("ant_") and env_id[4:] in _ANT_MAZES:
        from envs.ant_maze import AntMaze

        env = AntMaze(
            backend="spring",
            maze_layout_name=env_id[4:],
        )
        state_dim = 29
        goal_start_idx = 0
        goal_end_idx = 2

    elif env_id == "humanoid":
        from envs.humanoid import Humanoid

        env = Humanoid(backend="spring")
        state_dim = 268
        goal_start_idx = 0
        goal_end_idx = 3

    elif env_id.startswith("humanoid_") and env_id[9:] in _HUMANOID_MAZES:
        from envs.humanoid_maze import HumanoidMaze

        env = HumanoidMaze(
            backend="spring",
            maze_layout_name=env_id[9:],
        )
        state_dim = 268
        goal_start_idx = 0
        goal_end_idx = 3

    elif env_id == "arm_push_easy":
        from envs.manipulation.arm_push_easy import ArmPushEasy

        env = ArmPushEasy(backend="mjx")
        state_dim = 17
        goal_start_idx = 0
        goal_end_idx = 3

    elif env_id == "arm_push_hard":
        from envs.manipulation.arm_push_hard import ArmPushHard

        env = ArmPushHard(backend="mjx")
        state_dim = 17
        goal_start_idx = 0
        goal_end_idx = 3

    elif env_id == "arm_binpick_hard":
        from envs.manipulation.arm_binpick_hard import ArmBinpickHard

        env = ArmBinpickHard(backend="mjx")
        state_dim = 17
        goal_start_idx = 0
        goal_end_idx = 3

    else:
        raise _unknown(env_id)

    return env, state_dim, goal_start_idx, goal_end_idx
