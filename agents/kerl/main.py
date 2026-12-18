"""Kerl training loop: off-policy actor-critic with a kernel mean embedding critic."""

from __future__ import annotations

import json
import os
import random
import time
from datetime import datetime
from pathlib import Path

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
import optax
import wandb
import wandb_osh
from brax import envs
from brax.io import html
from flax.training.train_state import TrainState
from omegaconf import DictConfig, OmegaConf
from wandb_osh.hooks import TriggerWandbSyncHook

from agents.kerl.checkpointing import (
    LAST_CHECKPOINT,
    get_or_create_wandb_id,
    load_last_checkpoint,
    save_actor_snapshot,
    save_checkpoint,
    save_last_checkpoint,
)
from agents.kerl.feature_maps import (
    build_goal_feature_bank,
    goal_features,
)
from agents.kerl.losses import (
    regression_loss,
    sample_tanh_gaussian,
)
from agents.kerl.utils import (
    TrainingState,
    Transition,
    build_networks,
    relabel_future_goals,
    rf_actor_score,
)
from utils.buffer import TrajectoryUniformSamplingQueue
from utils.evaluator import Evaluator
from utils.make_env import make_env
from utils.training_metrics import (
    cosine_similarity_batch,
    embedding_norms,
    gradient_norm,
)
from utils.utils import (
    calculate_steps,
    make_run_name,
    print_config,
)

# "seed" identifies the trajectory: future goals are only drawn within one trajectory.
_EXTRA_FIELDS = ("truncation", "seed")

_FINAL_METRICS = (
    "final_episode_success",
    "final_episode_success_any",
    "final_episode_success_easy",
)


def _init_wandb(cfg: DictConfig, run_name: str, wandb_id: str | None):
    """In offline mode, return a wandb_osh hook that a separate wandb-osh process syncs."""
    if not cfg.train.track:
        return None
    os.makedirs(cfg.wandb.wandb_dir, exist_ok=True)
    wandb.init(
        project=cfg.wandb.wandb_project_name,
        entity=(cfg.wandb.wandb_entity if cfg.wandb.wandb_entity else None),
        mode=cfg.wandb.wandb_mode,
        group=cfg.wandb.wandb_group,
        dir=cfg.wandb.wandb_dir,
        config=OmegaConf.to_container(cfg, resolve=True, throw_on_missing=True),
        name=run_name,
        save_code=True,
        id=wandb_id,
        resume=("allow" if wandb_id else None),
    )
    if cfg.wandb.wandb_mode == "offline":
        wandb_osh.set_log_level("ERROR")
        return TriggerWandbSyncHook()
    return None


def _make_save_path(cfg: DictConfig, run_name: str) -> Path | None:
    if cfg.train.get("run_dir", None):
        return Path(cfg.train.run_dir)
    if cfg.train.checkpoint or cfg.train.capture_vis:
        short_run_name = f"runs/{run_name}_{datetime.now().strftime('%Y%m%d-%H%M%S')}"
        save_path = Path(cfg.wandb.wandb_dir) / Path(short_run_name)
        os.makedirs(save_path, exist_ok=True)
        return save_path
    return None


def _append_metrics(save_path: Path | None, log: dict, step: int) -> None:
    if save_path is None:
        return
    record = {
        "_step": step,
        **{
            k: float(v)
            for k, v in log.items()
            if np.ndim(v) == 0 and isinstance(v, (int, float, np.number, jnp.ndarray))
        },
    }
    with open(save_path / "metrics.jsonl", "a") as f:
        f.write(json.dumps(record) + "\n")


def _record_final_results(final_results: dict, log: dict) -> None:
    for metric_name in final_results:
        final_results[metric_name].append(log[metric_name.replace("final_", "eval/")])


def _render_policy(cfg, actor, actor_params, env_sys, save_path: Path) -> None:
    raw_env, _, _, _ = make_env(cfg.env.env_id)
    raw_reset = jax.jit(raw_env.reset)
    raw_step = jax.jit(raw_env.step)

    @jax.jit
    def policy_step(env_state, params):
        mean, _ = actor.apply(params, env_state.obs)
        next_state = raw_step(env_state, nn.tanh(mean))
        return next_state, env_state

    rollout_states = []
    for i in range(cfg.train.num_render):
        env_state = raw_reset(jax.random.PRNGKey(i + 1))
        for _ in range(cfg.train.vis_length):
            env_state, current = policy_step(env_state, actor_params)
            rollout_states.append(current.pipeline_state)

    html_string = html.render(env_sys, rollout_states)
    with open(str(save_path / "vis.html"), "w") as f:
        f.write(html_string)
    if cfg.train.track:
        wandb.log({"vis": wandb.Html(html_string)})


def main(cfg: DictConfig) -> None:
    process_start = time.time()
    cfg = calculate_steps(cfg)
    print_config(cfg)

    if cfg.seed is None:
        cfg.seed = np.random.randint(2**15)

    bandwidth = [float(value) for value in cfg.agent.bandwidth]
    kernel = str(cfg.agent.kernel).lower()

    run_name = make_run_name(cfg, kernel=kernel, bandwidth=bandwidth)
    if int(cfg.agent.get("num_critics", 1)) > 1:
        run_name += f"_critics:{int(cfg.agent.num_critics)}"

    # A fixed train.run_dir makes a run resumable (rolling last.pkl + W&B id shared by all segments).
    run_dir_cfg = cfg.train.get("run_dir", None)
    resume = bool(cfg.train.get("resume", False))
    keep_last_only = bool(cfg.train.get("keep_last_checkpoint_only", False))
    max_walltime_hours = float(cfg.train.get("max_walltime_hours", 0) or 0)
    wandb_id = get_or_create_wandb_id(run_dir_cfg) if (run_dir_cfg and cfg.train.track) else None

    trigger_sync = _init_wandb(cfg, run_name, wandb_id)
    save_path = _make_save_path(cfg, run_name)
    last_path = save_path / LAST_CHECKPOINT if save_path is not None else None
    if save_path is not None:
        os.makedirs(save_path, exist_ok=True)
        (save_path / "config.yaml").write_text(OmegaConf.to_yaml(cfg))
    checkpoint_interval = max(
        1,
        cfg.train.num_epochs // int(cfg.train.num_checkpoints),
    )

    random.seed(cfg.seed)
    np.random.seed(cfg.seed)

    key = jax.random.PRNGKey(cfg.seed)
    key, buffer_key, env_key, eval_env_key, actor_key, critic_key, feature_key = jax.random.split(key, 7)

    env, state_dim, goal_start_idx, goal_end_idx = make_env(cfg.env.env_id)
    obs_size = env.observation_size  # observation = [state, commanded goal]
    action_dim = env.action_size
    goal_dim = goal_end_idx - goal_start_idx

    feature_bank = build_goal_feature_bank(
        key=feature_key,
        goal_dim=goal_dim,
        embed_dim=int(cfg.agent.embed_dim),
        kernel=kernel,
        bandwidth=bandwidth,
        rff_embedding=str(cfg.agent.rff_embedding),
    )
    feature_dim = int(feature_bank["output_dim"])
    print(
        f"Feature map: type={feature_bank['type']}, "
        f"score={cfg.agent.score_type}, "
        f"kernel={kernel}, bandwidth={bandwidth}, "
        f"output_dim={feature_dim}",
        flush=True,
    )

    env = envs.training.wrap(env, episode_length=cfg.env.episode_length)
    env_keys = jax.random.split(env_key, cfg.env.num_envs)
    env_state = jax.jit(env.reset)(env_keys)

    # env.eval_env_id (optional) evaluates on another goal split, e.g. stitching.
    eval_env_id = cfg.env.get("eval_env_id", None) or cfg.env.env_id
    print(f"Train env: {cfg.env.env_id} | eval env: {eval_env_id}", flush=True)
    eval_env, _, _, _ = make_env(eval_env_id)
    eval_env = envs.training.wrap(eval_env, episode_length=cfg.env.episode_length)
    eval_env_keys = jax.random.split(eval_env_key, cfg.env.num_eval_envs)
    _ = jax.jit(eval_env.reset)(eval_env_keys)

    actor, critic = build_networks(cfg, action_dim=action_dim, embed_dim=feature_dim)
    actor_params = actor.init(actor_key, jnp.ones((1, obs_size)))
    total_params = sum(x.size for x in jax.tree_util.tree_leaves(actor_params))
    print(f"Total Actor Parameters: {total_params:,}")
    actor_state = TrainState.create(
        apply_fn=actor.apply,
        params=actor_params,
        tx=optax.adam(learning_rate=cfg.optimizer.actor_lr),
    )

    # num_critics > 1: independently initialised critics stacked on a leading axis; the actor uses their mean score.
    num_critics = int(cfg.agent.get("num_critics", 1))

    def init_critic(init_key):
        return critic.init(init_key, jnp.ones((1, state_dim)), jnp.ones((1, action_dim)))

    if num_critics == 1:
        critic_params = init_critic(critic_key)
    else:
        critic_params = jax.vmap(init_critic)(jax.random.split(critic_key, num_critics))
    total_params = sum(x.size for x in jax.tree_util.tree_leaves(critic_params))
    print(f"Total Critic Parameters: {total_params:,}")
    critic_state = TrainState.create(
        apply_fn=critic.apply,
        params=critic_params,
        tx=optax.adam(learning_rate=cfg.optimizer.critic_lr),
    )

    target_entropy = -cfg.agent.entropy_param * action_dim
    alpha_state = TrainState.create(
        apply_fn=None,
        params={"log_alpha": jnp.array(0.0, dtype=jnp.float32)},
        tx=optax.adam(learning_rate=cfg.optimizer.alpha_lr),
    )

    training_state = TrainingState(
        env_steps=jnp.zeros(()),
        gradient_steps=jnp.zeros(()),
        actor_state=actor_state,
        critic_state=critic_state,
        alpha_state=alpha_state,
    )

    start_epoch = 0
    resumed = None
    if resume and last_path is not None and last_path.exists():
        training_state, resumed = load_last_checkpoint(last_path, training_state)
        feature_bank = resumed["feature_bank"]
        key = resumed["key"]
        start_epoch = int(resumed["epoch"]) + 1
        print(
            f"Resumed from {last_path}: epoch {start_epoch}/{cfg.train.num_epochs}, "
            f"env_steps={int(resumed['env_steps'])}",
            flush=True,
        )

    dummy_transition = Transition(
        observation=jnp.zeros((obs_size,), dtype=jnp.float32),
        action=jnp.zeros((action_dim,), dtype=jnp.float32),
        reward=0.0,
        discount=0.0,
        extras={"state_extras": {"truncation": 0.0, "seed": 0.0}},
    )
    replay_buffer = TrajectoryUniformSamplingQueue(
        max_replay_size=cfg.train.max_replay_size,
        dummy_data_sample=dummy_transition,
        num_envs=cfg.env.num_envs,
        episode_length=cfg.env.episode_length,
    )
    buffer_state = jax.jit(replay_buffer.init)(buffer_key)

    def actor_step(training_state, environment, current_state, sample_key, extra_fields):
        mean, log_std = actor.apply(training_state.actor_state.params, current_state.obs)
        action, _ = sample_tanh_gaussian(mean, log_std, sample_key)
        next_state = environment.step(current_state, action)
        state_extras = {name: current_state.info[name] for name in extra_fields}
        transition = Transition(
            observation=current_state.obs,
            action=action,
            reward=next_state.reward,
            discount=1.0 - next_state.done,
            extras={"state_extras": state_extras},
        )
        return next_state, transition

    def deterministic_actor_step(training_state, environment, current_state, extra_fields):
        mean, _ = actor.apply(training_state.actor_state.params, current_state.obs)
        action = nn.tanh(mean)
        next_state = environment.step(current_state, action)
        state_extras = {name: current_state.info[name] for name in extra_fields}
        transition = Transition(
            observation=current_state.obs,
            action=action,
            reward=next_state.reward,
            discount=1.0 - next_state.done,
            extras={"state_extras": state_extras},
        )
        return next_state, transition

    def get_experience(training_state, current_env_state, current_buffer_state, sample_key):
        def scan_step(carry, _):
            env_state_, key_ = carry
            key_, action_key = jax.random.split(key_)
            if cfg.train.expl_actor:
                env_state_, transition = actor_step(training_state, env, env_state_, action_key, _EXTRA_FIELDS)
            else:
                env_state_, transition = deterministic_actor_step(training_state, env, env_state_, _EXTRA_FIELDS)
            return (env_state_, key_), transition

        (current_env_state, _), data = jax.lax.scan(
            scan_step,
            (current_env_state, sample_key),
            (),
            length=cfg.train.unroll_length,
        )
        current_buffer_state = replay_buffer.insert(current_buffer_state, data)
        return current_env_state, current_buffer_state

    def prefill_replay_buffer(training_state, current_env_state, current_buffer_state, sample_key, num_actor_steps):
        def scan_step(carry, _):
            training_state_, env_state_, buffer_state_, key_ = carry
            key_, experience_key = jax.random.split(key_)
            env_state_, buffer_state_ = get_experience(training_state_, env_state_, buffer_state_, experience_key)
            training_state_ = training_state_.replace(
                env_steps=training_state_.env_steps + cfg.train.env_steps_per_actor_step
            )
            return (training_state_, env_state_, buffer_state_, key_), ()

        (training_state, current_env_state, current_buffer_state, sample_key), _ = jax.lax.scan(
            scan_step,
            (training_state, current_env_state, current_buffer_state, sample_key),
            (),
            length=num_actor_steps,
        )
        return training_state, current_env_state, current_buffer_state, sample_key

    def apply_critics(critic_params, state, action):
        """Embeddings of every critic, shape (num_critics, B, m)."""
        if num_critics == 1:
            return critic.apply(critic_params, state, action)[None]
        return jax.vmap(critic.apply, in_axes=(0, None, None))(critic_params, state, action)

    def update_critic(transitions, training_state):
        transitions = jax.tree_util.tree_map(lambda value: value[: cfg.train.batch_size], transitions)
        state = transitions.observation[:, :state_dim]
        goal = transitions.observation[:, state_dim:]  # relabelled future goal g+
        action = transitions.action
        target_goal_feat = goal_features(goal, feature_bank)

        def critic_loss_fn(critic_params):
            predictions = apply_critics(critic_params, state, action)
            loss = sum(regression_loss(prediction, target_goal_feat) for prediction in predictions)
            predicted_embedding = predictions[0]

            pred_norm_mean, pred_norm_std = embedding_norms(predicted_embedding)
            target_norm_mean, target_norm_std = embedding_norms(target_goal_feat)
            metrics = {
                "critic_loss": loss,
                "mse_loss": loss,
                "pred_norm_mean": pred_norm_mean,
                "pred_norm_std": pred_norm_std,
                "target_norm_mean": target_norm_mean,
                "target_norm_std": target_norm_std,
                "cosine_similarity": cosine_similarity_batch(predicted_embedding, target_goal_feat),
            }
            return loss, metrics

        (_, critic_metrics), critic_gradients = jax.value_and_grad(critic_loss_fn, has_aux=True)(
            training_state.critic_state.params
        )
        critic_metrics["critic_grad_norm"] = gradient_norm(critic_gradients)
        critic_state = training_state.critic_state.apply_gradients(grads=critic_gradients)
        return training_state.replace(critic_state=critic_state), critic_metrics

    def update_actor_and_alpha(transitions, training_state, key):
        transitions = jax.tree_util.tree_map(lambda value: value[: cfg.train.batch_size], transitions)
        observation = transitions.observation
        state = observation[:, :state_dim]
        goal = observation[:, state_dim:]

        def actor_loss_fn(actor_params, critic_params, log_alpha):
            mean, log_std = actor.apply(actor_params, observation)
            action, log_probability = sample_tanh_gaussian(mean, log_std, key)
            goal_feat = goal_features(goal, feature_bank)

            def score(params):
                return rf_actor_score(critic.apply, params, state, action, goal_feat, score_type=cfg.agent.score_type)

            q_value = score(critic_params) if num_critics == 1 else jnp.mean(jax.vmap(score)(critic_params), axis=0)
            if cfg.agent.disable_entropy:
                loss = -jnp.mean(q_value)
            else:
                alpha = jnp.exp(log_alpha)
                loss = jnp.mean(alpha * log_probability - q_value)

            metrics = {
                "actor_loss": loss,
                "q_mean": jnp.mean(q_value),
                "q_min": jnp.min(q_value),
                "q_max": jnp.max(q_value),
                "sample_entropy": jnp.mean(-log_probability),
            }
            return loss, (log_probability, metrics)

        (_, (log_probability, actor_metrics)), actor_gradients = jax.value_and_grad(actor_loss_fn, has_aux=True)(
            training_state.actor_state.params,
            training_state.critic_state.params,
            training_state.alpha_state.params["log_alpha"],
        )
        actor_metrics["actor_grad_norm"] = gradient_norm(actor_gradients)
        actor_state = training_state.actor_state.apply_gradients(grads=actor_gradients)

        def alpha_loss_fn(alpha_params):
            return jnp.mean(
                jnp.exp(alpha_params["log_alpha"]) * jax.lax.stop_gradient(-log_probability - target_entropy)
            )

        alpha_loss, alpha_gradients = jax.value_and_grad(alpha_loss_fn)(training_state.alpha_state.params)
        alpha_state = training_state.alpha_state.apply_gradients(grads=alpha_gradients)
        actor_metrics.update({"alpha_loss": alpha_loss, "log_alpha": alpha_state.params["log_alpha"]})
        return (
            training_state.replace(actor_state=actor_state, alpha_state=alpha_state),
            actor_metrics,
        )

    def sgd_step(carry, batch):
        training_state_, key_ = carry
        # The middle key is unused (deterministic critic update); kept to preserve the PRNG stream.
        key_, _, actor_key_ = jax.random.split(key_, 3)
        training_state_, critic_metrics = update_critic(batch, training_state_)
        training_state_, actor_metrics = update_actor_and_alpha(batch, training_state_, actor_key_)
        training_state_ = training_state_.replace(gradient_steps=training_state_.gradient_steps + 1)
        metrics = {
            **{f"critic/{name}": value for name, value in critic_metrics.items()},
            **{f"actor/{name}": value for name, value in actor_metrics.items()},
        }
        return (training_state_, key_), metrics

    def training_step(training_state, current_env_state, current_buffer_state, key):
        (
            experience_key,
            permutation_key,
            sampling_key,
            training_key,
            batch_selection_key,
        ) = jax.random.split(key, 5)

        current_env_state, current_buffer_state = get_experience(
            training_state, current_env_state, current_buffer_state, experience_key
        )
        training_state = training_state.replace(env_steps=training_state.env_steps + cfg.train.env_steps_per_actor_step)

        # Leaves of shape (num_envs * num_episodes_per_env, T, ...).
        transition_batches = []
        for _ in range(cfg.train.num_episodes_per_env):
            current_buffer_state, sampled_transitions = replay_buffer.sample(current_buffer_state)
            transition_batches.append(sampled_transitions)
        transitions = jax.tree_util.tree_map(lambda *values: jnp.concatenate(values, axis=0), *transition_batches)

        # Relabel each (s, a) with g+ = phi(s_{t+k}), P(k) ∝ gamma^k, within the same trajectory.
        relabel_keys = jax.random.split(sampling_key, transitions.observation.shape[0])
        gcrl_config = (
            float(cfg.agent.discount),
            int(state_dim),
            int(goal_start_idx),
            int(goal_end_idx),
        )
        transitions = jax.vmap(relabel_future_goals, in_axes=(None, 0, 0))(gcrl_config, transitions, relabel_keys)

        # Flatten (batch, T) in F-order, shuffle, then split into minibatches.
        transitions = jax.tree_util.tree_map(
            lambda value: jnp.reshape(value, (-1,) + value.shape[2:], order="F"),
            transitions,
        )
        permutation = jax.random.permutation(permutation_key, transitions.observation.shape[0])
        transitions = jax.tree_util.tree_map(lambda value: value[permutation], transitions)

        num_full_batches = transitions.observation.shape[0] // cfg.train.batch_size
        num_samples = num_full_batches * cfg.train.batch_size
        transitions = jax.tree_util.tree_map(lambda value: value[:num_samples], transitions)
        transitions = jax.tree_util.tree_map(
            lambda value: jnp.reshape(value, (-1, cfg.train.batch_size) + value.shape[1:]),
            transitions,
        )

        if not cfg.train.use_all_batches:
            num_batches = transitions.observation.shape[0]
            selected_indices = jax.random.permutation(batch_selection_key, num_batches)[
                : cfg.train.num_sgd_batches_per_training_step
            ]
            transitions = jax.tree_util.tree_map(lambda value: value[selected_indices], transitions)

        (training_state, _), metrics = jax.lax.scan(sgd_step, (training_state, training_key), transitions)
        metrics["buffer_current_size"] = replay_buffer.size(current_buffer_state)
        return training_state, current_env_state, current_buffer_state, metrics

    @jax.jit
    def training_epoch(training_state, current_env_state, current_buffer_state, key):
        def scan_step(carry, _):
            training_state_, env_state_, buffer_state_, key_ = carry
            key_, training_step_key = jax.random.split(key_)
            training_state_, env_state_, buffer_state_, metrics_ = training_step(
                training_state_, env_state_, buffer_state_, training_step_key
            )
            return (training_state_, env_state_, buffer_state_, key_), metrics_

        num_steps = cfg.train.num_training_steps_per_epoch * cfg.train.training_steps_multiplier
        (training_state, current_env_state, current_buffer_state, key), metrics = jax.lax.scan(
            scan_step,
            (training_state, current_env_state, current_buffer_state, key),
            jnp.arange(num_steps),
        )
        return training_state, current_env_state, current_buffer_state, metrics, key

    if resumed is None:
        num_prefill_actor_steps = int(cfg.train.num_prefill_actor_steps)
    else:
        # The buffer is not checkpointed: on resume, refill it completely with the restored policy.
        num_prefill_actor_steps = -(-int(cfg.train.max_replay_size) // int(cfg.train.unroll_length))
    key, prefill_key = jax.random.split(key)
    training_state, env_state, buffer_state, key = prefill_replay_buffer(
        training_state, env_state, buffer_state, prefill_key, num_prefill_actor_steps
    )
    if resumed is not None:
        # The refill is not counted: keep env_steps aligned with an uninterrupted run.
        training_state = training_state.replace(env_steps=jnp.asarray(resumed["env_steps"], dtype=jnp.float32))
        print(
            f"Replay buffer refilled: {int(buffer_state.insert_count)}/"
            f"{cfg.train.max_replay_size} rows ({num_prefill_actor_steps} actor steps, "
            "not counted in env_steps)",
            flush=True,
        )

    if not cfg.train.eval_actor:
        eval_step_fn = deterministic_actor_step
    else:
        key, eval_actor_key = jax.random.split(key)

        def eval_step_fn(state_, env_, env_state_, fields_):
            return actor_step(state_, env_, env_state_, eval_actor_key, fields_)

    evaluator = Evaluator(
        eval_step_fn,
        eval_env,
        num_eval_envs=cfg.env.num_eval_envs,
        episode_length=cfg.env.episode_length,
        key=eval_env_key,
    )

    print("Start training...", flush=True)

    training_walltime = 0.0 if resumed is None else float(resumed["training_walltime"])
    start_time = time.time()
    log = {}
    final_results = {name: [] for name in _FINAL_METRICS}
    if resumed is not None:
        final_results = resumed["final_results"]

    print(
        f"Training {cfg.agent.agent_name} | feature_map=rff | "
        f"depth={cfg.architecture.critic_network_depth} | "
        f"residuals={cfg.architecture.use_residuals}",
        flush=True,
    )

    for epoch in range(start_epoch, cfg.train.num_epochs):
        epoch_start = time.time()
        key, epoch_key = jax.random.split(key)

        log = evaluator.run_evaluation(training_state, log)
        if epoch >= cfg.train.num_epochs - 5 and cfg.train.evaluate_last_five_epoch:
            _record_final_results(final_results, log)

        training_state, env_state, buffer_state, metrics, key = training_epoch(
            training_state, env_state, buffer_state, epoch_key
        )
        metrics = jax.tree_util.tree_map(jnp.mean, metrics)
        metrics = jax.tree_util.tree_map(lambda value: value.block_until_ready(), metrics)

        epoch_time = time.time() - epoch_start
        training_walltime += epoch_time
        steps_this_epoch = (
            cfg.train.env_steps_per_actor_step
            * cfg.train.num_training_steps_per_epoch
            * cfg.train.training_steps_multiplier
        )
        log.update(
            {
                "training/sps": steps_this_epoch / max(epoch_time, 1e-6),
                "training/walltime": training_walltime,
                "training/envsteps": int(training_state.env_steps),
                "training/gradsteps": int(training_state.gradient_steps),
                **{
                    f"training/{name}": (float(value) if np.ndim(value) == 0 else value)
                    for name, value in metrics.items()
                },
            }
        )
        print(
            f"epoch {epoch}/{cfg.train.num_epochs} - "
            f"envsteps={log['training/envsteps']} - "
            f"sps={log['training/sps']:.1f}",
            flush=True,
        )

        last_epoch = epoch == cfg.train.num_epochs - 1
        elapsed_h = (time.time() - process_start) / 3600
        # Stop before the time limit, leaving time for one more epoch + saving.
        must_exit = (
            keep_last_only
            and cfg.train.checkpoint
            and max_walltime_hours > 0
            and not last_epoch
            and elapsed_h + 1.5 * epoch_time / 3600 > max_walltime_hours
        )

        if cfg.train.checkpoint and save_path is not None and keep_last_only:
            every = max(1, int(cfg.train.get("last_checkpoint_every", 1)))
            if epoch % every == 0 or must_exit or last_epoch:
                save_last_checkpoint(
                    save_path,
                    training_state,
                    feature_bank,
                    epoch,
                    key,
                    final_results,
                    training_walltime,
                    cfg,
                )
            n_snap = int(cfg.train.get("num_actor_snapshots", 0))
            if n_snap > 0 and not last_epoch:
                snap_every = max(1, cfg.train.num_epochs // n_snap)
                if (epoch + 1) % snap_every == 0:
                    save_actor_snapshot(save_path / f"actor_epoch_{epoch}.pkl", training_state, epoch, cfg)
        elif cfg.train.checkpoint and save_path is not None and (epoch % checkpoint_interval == 0 or last_epoch):
            save_checkpoint(
                save_path / f"checkpoint_epoch_{epoch}.pkl",
                training_state,
                feature_bank,
                epoch,
                cfg,
            )

        _append_metrics(save_path, log, epoch)
        if cfg.train.track:
            wandb.log(log, step=epoch)
            if trigger_sync is not None:
                trigger_sync()

        print(f"walltime: {(time.time() - start_time) / 3600:.3f} hours", flush=True)

        if must_exit:
            print(
                f"Stopping at epoch {epoch} ({elapsed_h:.2f} h elapsed, limit "
                f"{max_walltime_hours} h). Resume with train.resume=true from {last_path}.",
                flush=True,
            )
            if cfg.train.track:
                wandb.finish()
            return

    log = evaluator.run_evaluation(training_state, log)
    if cfg.train.evaluate_last_five_epoch:
        _record_final_results(final_results, log)

    # final_* = mean of the last 6 evaluations (last five epochs + final eval).
    for metric_name, values in final_results.items():
        if values:
            log[metric_name] = np.mean(values)
    _append_metrics(save_path, log, cfg.train.num_epochs)
    if cfg.train.track:
        wandb.log(log, step=cfg.train.num_epochs)
        if trigger_sync is not None:
            trigger_sync()

    if cfg.train.checkpoint and save_path is not None:
        save_checkpoint(
            save_path / "final.pkl",
            training_state,
            feature_bank,
            cfg.train.num_epochs,
            cfg,
        )
        if keep_last_only and last_path is not None and last_path.exists():
            os.remove(last_path)  # final.pkl supersedes the rolling checkpoint

    if cfg.train.capture_vis and save_path is not None:
        try:
            _render_policy(cfg, actor, training_state.actor_state.params, env.sys, save_path)
        except Exception as e:
            print(f"Render failed: {e}", flush=True)
