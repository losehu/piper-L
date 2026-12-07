"""How much GPU memory does one X1W MuJoCo render context cost, and does pinning move it?

usage: RLinf/.venv/bin/python egl_cost.py [n_sims]
"""
import os
import subprocess
import sys

sys.path.insert(0, "/data/nvme0/lingfang/rlco_x1w_20261206/RLinf")
from omegaconf import OmegaConf  # noqa: E402

from rlinf.envs.sim.x1w.x1w_env import X1wEnv  # noqa: E402

N = int(sys.argv[1]) if len(sys.argv) > 1 else 4


def used():
    out = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True).stdout
    return {int(a): int(b) for a, b in (l.split(", ") for l in out.strip().splitlines())}


before = used()
cfg = OmegaConf.create(dict(seed=0, bag="rigid", tasks=["forward", "reverse"], image_size=224, control_fps=30,
                            max_episode_steps=60, sim_path="/home/lingfang/x1w_collect",
                            prompts_path="/data/nvme0/lingfang/x1w_sim2real_pi05_20261203/code/prompts.py"))
env = X1wEnv(cfg, num_envs=N, seed_offset=0, total_num_processes=1, worker_info=None)
env.reset()
after = used()
print(f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')} "
      f"MUJOCO_EGL_DEVICE_ID={os.environ.get('MUJOCO_EGL_DEVICE_ID')}")
for g in sorted(after):
    d = after[g] - before.get(g, 0)
    if d:
        print(f"  GPU {g}: +{d} MiB for {N} contexts  ({d / N:.0f} MiB each)")
env.close()
