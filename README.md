<div align="center">

# What Goals Are Ahead?<br>Kerl: Kernel Mean Embedding to Scale RL

<img src="figures/rff_waves.svg" width="100%" alt="Random Fourier features cos(w.g + b) drifting over time">

<p>
  <a href="https://nguimatsia.github.io/"><b>Franki Nguimatsia Tiofack</b></a> &nbsp;·&nbsp;
  <a href="https://theotimelh.github.io/"><b>Theotime Le Hellard</b></a> &nbsp;·&nbsp;
  <a href="https://fabinsch.github.io/"><b>Fabian Schramm</b></a> &nbsp;·&nbsp;
  <a href="https://jcarpent.github.io/"><b>Justin Carpentier</b></a>
  <br>
  <sub>Inria &amp; DI-ENS, PSL Research University, Paris, France</sub>
</p>

[![Project page](https://img.shields.io/badge/project-page-blue.svg)](https://simple-robotics.github.io/publications/kerl/)
[![License](https://img.shields.io/badge/license-Apache--2.0-lightgrey.svg)](LICENSE)

</div>

<p align="center">
  <img src="figures/goals_ahead_ant.webp" width="49%" alt="Ant Big Maze and Ant Hardest Maze: goals ahead predicted by a 4-layer critic (left) and a 64-layer critic (right)">
  <img src="figures/goals_ahead_humanoid.webp" width="49%" alt="Humanoid Big Maze, two episodes: goals ahead predicted by a 4-layer critic (left) and a 64-layer critic (right)">
</p>
<p align="center"><em>Goals ahead decoded from Kerl's critic in Ant Big Maze and Ant Hardest Maze (left) and in
Humanoid Big Maze (right). Both agents take the same action in the same state.</em></p>

## Installation

```bash
git clone https://github.com/Simple-Robotics/kerl.git && cd kerl
uv sync --extra cuda12 --extra analysis   # NVIDIA GPU (Linux); drop --extra cuda12 to run on CPU
```

A GPU is needed for the paper experiments (all runs used one H100).

No need to patch brax 0.10.1 by hand: its two known bugs (`mjx.ncon` in `contact.py`, the `rgba` check in
`io/json.py`) are fixed at import time by `utils/brax_compat.py`.

## Running experiments

Configuration is managed with [Hydra](https://hydra.cc/); every option can be overridden from the command line.

```bash
# Installation check on CPU (about a minute)
JAX_PLATFORMS=cpu uv run train.py +experiment=smoke

# A task of the paper, with its depth and budget (presets in config/experiment/)
uv run train.py +experiment=ant_big_maze train.checkpoint=true

# Override any option, e.g. the depth
uv run train.py +experiment=humanoid architecture.critic_network_depth=16 architecture.actor_network_depth=16

# Several seeds
uv run train.py -m +experiment=ant_big_maze seed=1000,27327,11664

# Log to W&B (off by default)
uv run train.py +experiment=ant_big_maze train.track=true wandb.wandb_entity=<your-entity>
```

`agent.num_critics=2` trains two independently initialised critics on the same targets, and the actor
maximises their mean score. This option was not used in the paper; in our tests it made training more stable.

## Decoding the goals ahead

Trained agents with 4 and 64 layers on Ant Big Maze, Ant U4-Maze and Humanoid Big Maze can be
downloaded from the [latest release](https://github.com/Simple-Robotics/kerl/releases/latest) into `checkpoints/`, together with the interactive 3D viewers of
the paper figures. Decode the goals ahead once the agent is moving (step `--t`,
default 20, of a rollout towards the goal):

```bash
uv run reconstruct.py --run-dir checkpoints/kerl_ant_big_maze_depth64.pkl --goal 24,24 --step 1.0 --out goals_ahead.png
```

`--from-rollout` decodes several keyframes from `--t` on, and `--run-dir` also takes the directory of your own run;
`uv run reconstruct.py --help` lists the options.

## Citing Kerl

```bibtex
@inproceedings{nguimatsiatiofack2027kerl,
  title     = {What Goals Are Ahead? {Kerl}: Kernel Mean Embedding to Scale {RL}},
  author    = {Nguimatsia Tiofack, Franki and Le Hellard, Theotime and Schramm, Fabian and Carpentier, Justin},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2027}
}
```

Kerl builds on [JaxGCRL](https://github.com/MichalBortkiewicz/JaxGCRL) and
[scaling-crl](https://github.com/wang-kevin3290/scaling-crl): the environments, replay buffer, networks and
evaluator are adapted from them (and from [Brax](https://github.com/google/brax) and
[D4RL](https://github.com/Farama-Foundation/D4RL) for the environments and maze layouts), with modifications.
Released under the Apache License 2.0.
