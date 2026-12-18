"""Base class of the Franka Panda manipulation tasks (MJX backend)."""

import os

import jax
from brax import base
from brax.envs.base import PipelineEnv, State
from brax.io import mjcf
from jax import numpy as jnp


class ArmEnvs(PipelineEnv):
    def __init__(self, backend="mjx", **kwargs):
        self._set_environment_attributes()
        xml_path = self._get_xml_path()
        if not os.path.isabs(xml_path):
            # Resolve relative to the repo root so the cwd does not matter.
            repo_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(__file__))))
            xml_path = os.path.join(repo_root, xml_path)
        sys = mjcf.load(xml_path)

        sys = sys.tree_replace(
            {
                "opt.timestep": 0.002,
                "opt.iterations": 6,
                "opt.ls_iterations": 12,
            }
        )
        self.n_frames = 25
        kwargs["n_frames"] = kwargs.get("n_frames", self.n_frames)

        if backend != "mjx":
            raise Exception("Use the mjx backend for stability/reasonable speed.")
        super().__init__(sys=sys, backend=backend, **kwargs)

    def reset(self, rng: jax.Array) -> State:
        rng, subkey = jax.random.split(rng)
        q, qd = self._get_initial_state(subkey)
        pipeline_state = self.pipeline_init(q, qd)
        timestep = 0.0

        rng, subkey1, subkey2 = jax.random.split(rng, 3)
        goal = self._get_initial_goal(pipeline_state, subkey1)
        pipeline_state = self._update_goal_visualization(pipeline_state, goal)
        info = {
            "seed": 0,
            "goal": goal,
            "timestep": 0.0,
            "postexplore_timestep": jax.random.uniform(subkey2),  # timestep is normalized to [0, 1]
        }

        obs = self._get_obs(pipeline_state, goal, timestep)
        reward, done, zero = jnp.zeros(3)
        metrics = {"success": zero, "success_easy": zero, "success_hard": zero}
        return State(pipeline_state, obs, reward, done, metrics, info)

    def step(self, state: State, action: jax.Array) -> State:
        pipeline_state0 = state.pipeline_state
        arm_angles = self._get_arm_angles(pipeline_state0)
        action = self._convert_action_to_actuator_input_joint_angle(action, arm_angles, delta_control=False)

        pipeline_state = self.pipeline_step(pipeline_state0, action)

        # Upstream bug fix: advance the seed when the episode resets
        if "steps" in state.info.keys():
            seed = state.info["seed"] + jnp.where(state.info["steps"], 0, 1)
        else:
            seed = state.info["seed"]

        timestep = state.info["timestep"] + 1 / self.episode_length
        obs = self._get_obs(pipeline_state, state.info["goal"], timestep)

        success, success_easy, success_hard = self._compute_goal_completion(obs, state.info["goal"])
        state.metrics.update(success=success, success_easy=success_easy, success_hard=success_hard)

        reward = success
        done = 0.0
        # Upstream bug fix: keep the updated seed in info
        info = {**state.info, "timestep": timestep, "seed": seed}

        new_state = state.replace(pipeline_state=pipeline_state, obs=obs, reward=reward, done=done, info=info)
        return new_state

    def update_goal(self, state: State, goal: jax.Array) -> State:
        """Set the goal (kept in state.info["goal"]; the q marker is only for visualization)."""
        info = {
            **state.info,
            "goal": goal,
        }
        pipeline_state = self._update_goal_visualization(state.pipeline_state, goal)
        return state.replace(pipeline_state=pipeline_state, info=info)

    def _convert_action_to_actuator_input_joint_angle(
        self, action: jax.Array, arm_angles: jax.Array, delta_control=False
    ) -> jax.Array:
        """Map 5 actions in [-1, 1] (joints 1, 2, 4, 6 + gripper) to 7 joint-angle targets (radians, XML limits) + 2 fingers."""
        arm_action = jnp.array(
            [action[0], action[1], 0, action[2], 0, action[3], 0]
        )  # 4 -> 7 dims; joints 3, 5, 7 are fixed
        min_value = jnp.array([0.3491, 0, 0, -3.0718, 0, 2.3562, 1.4487])
        max_value = jnp.array([2.7925, 1.48353, 0, -0.0698, 0, 3.7525, 1.4487])

        # f(x) = offset + x * multiplier maps [-1, 1] to [min_value, max_value].
        offset = (min_value + max_value) / 2
        multiplier = (max_value - min_value) / 2

        if delta_control:
            normalized_arm_angles = jnp.where(multiplier > 0, (arm_angles - offset) / multiplier, 0)
            delta_range = 0.5  # fraction of the joint range per unit action
            arm_action = normalized_arm_angles + arm_action * delta_range
            arm_action = jnp.clip(arm_action, -1, 1)

        arm_action = offset + arm_action * multiplier

        # Binary gripper: action > 0 -> actuator 0 (closed), else 255 (open).
        gripper_action = jnp.where(
            action[-1] > 0,
            jnp.array([0, 0], dtype=float),
            jnp.array([255, 255], dtype=float),
        )
        converted_action = jnp.concatenate([arm_action] + [gripper_action])

        return converted_action

    def _get_xml_path(self):
        raise NotImplementedError

    def _set_environment_attributes(self):
        """Set env_name, episode_length, goal_indices, completion_goal_indices, state_dim (obs without goal) and noise scales."""
        raise NotImplementedError

    def _get_initial_state(self, rng):
        raise NotImplementedError

    def _get_initial_goal(self, pipeline_state: base.State, rng):
        raise NotImplementedError

    def _compute_goal_completion(self, obs, goal):
        raise NotImplementedError

    def _update_goal_visualization(self, pipeline_state: base.State, goal: jax.Array) -> base.State:
        raise NotImplementedError

    def _get_obs(self, pipeline_state: base.State, goal: jax.Array, timestep) -> jax.Array:
        raise NotImplementedError

    def _get_arm_angles(self, pipeline_state: base.State) -> jax.Array:
        raise NotImplementedError
