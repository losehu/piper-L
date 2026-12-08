#!/bin/bash
# RL-Co stage 2, full run. Resume with: RESUME=checkpoints/global_step_XX bash run_rl.sh
set -e
cd /data/nvme0/lingfang/rlco_x1w_20261206/RLinf
source .venv/bin/activate
export X1W_RUN_ROOT=/data/nvme0/lingfang/x1w_sim2real_pi05_20261203
export MUJOCO_GL=egl X1W_NO_NAV=1
# The MuJoCo renderers share each GPU with a training process. PyTorch's caching allocator never gives
# memory back, and the GL driver has no graceful out-of-memory path -- it aborts the process. Expandable
# segments keep the allocator from hoarding fragmented blocks.
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
EXTRA=()
[ -n "${RESUME:-}" ] && EXTRA+=("runner.resume_dir=${RESUME}")
bash examples/embodiment/run_embodiment.sh x1w_ppo_co_training_openpi_pi05 "${EXTRA[@]}" "$@"
