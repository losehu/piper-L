#!/bin/bash
# First launch of RL-Co stage 2, scaled down so a failure shows up in minutes: 8 envs, 2 s episodes, one epoch.
set -x
cd /data/nvme0/lingfang/rlco_x1w_20261206/RLinf
source .venv/bin/activate
export X1W_RUN_ROOT=/data/nvme0/lingfang/x1w_sim2real_pi05_20261203
export MUJOCO_GL=egl X1W_NO_NAV=1
bash examples/embodiment/run_embodiment.sh x1w_ppo_co_training_openpi_pi05 \
  runner.max_epochs=1 runner.val_check_interval=1000 runner.save_interval=1000 \
  env.train.total_num_envs=8 env.train.max_episode_steps=60 env.train.max_steps_per_rollout_epoch=60 \
  env.eval.total_num_envs=8 env.eval.max_episode_steps=60 env.eval.max_steps_per_rollout_epoch=60 \
  actor.micro_batch_size=1 actor.global_batch_size=48
