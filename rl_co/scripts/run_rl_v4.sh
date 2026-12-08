#!/bin/bash
# x1w_rlco_e2_6500, v4 -- the run that is meant to actually learn.
#
# v1 (sigma 0.16) and v2 (sigma 0.08) never placed the bag once in 320 rollout trajectories, so PPO only
# ever saw the grasp bonus and drifted to "grasps more, places less". v3 narrowed the exploration noise to
# noise_logvar_range [0.02, 0.04] and the very first rollout (global step 31) placed 3/32 -- the signal
# exists now.
#
# v4 adds the other half of the fix: actor.global_batch_size was 1440, i.e. the entire rollout, so each
# 9-minute iteration did exactly one optimizer step per update_epoch -- 60 updates over the first 30
# iterations of a 3.36B model at lr 4e-6. It is now 240 (6 minibatches x 2 epochs = 12 steps/iteration).
# The env also logs grasp_once / goal_once beside success_once, so a failure says which stage it reached.
#
# Resumed from global_step_30 (model + critic + Adam + lr schedule + rng).
set -e
R=/data/nvme0/lingfang/rlco_x1w_20261206
cd "$R/RLinf"
source .venv/bin/activate
export X1W_RUN_ROOT=/data/nvme0/lingfang/x1w_sim2real_pi05_20261203
export MUJOCO_GL=egl X1W_NO_NAV=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
exec bash examples/embodiment/run_embodiment.sh x1w_ppo_co_training_openpi_pi05 \
  actor.model.model_path="$R/e2_6500_20261207_204136_wspS/model" \
  runner.logger.experiment_name=x1w_rlco_e2_6500 \
  runner.logger.log_path="$R/e2_6500_20261207_204136_wspS/results" \
  runner.val_check_interval=5 \
  runner.save_interval=5 \
  runner.resume_dir="$R/e2_6500_20261207_204136_wspS/results/x1w_rlco_e2_6500/checkpoints/global_step_30"
