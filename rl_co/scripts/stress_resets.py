"""Reproduce the env-worker abort: many simulators in one process, cycling through episodes.

The RL run aborted inside MuJoCo's render() a few minutes in, after a number of auto-resets. Each reset builds a
new scene, hence a new renderer. This hammers that path with short episodes and reports GPU memory so a leak is
visible too.

usage: RLinf/.venv/bin/python stress_resets.py [n_sims] [chunks]
"""
import subprocess
import sys
import time

import numpy as np
import torch
from omegaconf import OmegaConf

sys.path.insert(0, "/data/nvme0/lingfang/rlco_x1w_20261206/RLinf")
from rlinf.envs.sim.x1w.x1w_env import X1wEnv  # noqa: E402

N = int(sys.argv[1]) if len(sys.argv) > 1 else 4
CHUNKS = int(sys.argv[2]) if len(sys.argv) > 2 else 200
CHUNK = 10


def gpu_mib():
    out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory",
                          "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
    import os
    me = str(os.getpid())
    return sum(int(b) for a, b in (l.split(", ") for l in out.strip().splitlines() if l) if a == me)


cfg = OmegaConf.create(dict(seed=0, bag="rigid", tasks=["forward", "reverse"], image_size=224, control_fps=30,
                            max_episode_steps=30, auto_reset=True, group_size=1,
                            sim_path="/home/lingfang/x1w_collect",
                            prompts_path="/data/nvme0/lingfang/x1w_sim2real_pi05_20261203/code/prompts.py"))
env = X1wEnv(cfg, num_envs=N, seed_offset=0, total_num_processes=1, worker_info=None)
env.reset()
# The env worker holds a second env (the evaluation one) in the same process; include it when asked, so the
# renderer count and the context switching match the real run.
other = None
if len(sys.argv) > 3 and sys.argv[3] == "+eval":
    other = X1wEnv(OmegaConf.create(dict(cfg, seed=1234, is_eval=True)), num_envs=max(1, N // 2),
                   seed_offset=0, total_num_processes=1, worker_info=None)
    other.reset()
    print(f"plus an evaluation env with {max(1, N // 2)} sims in the same process", flush=True)
print(f"{N} sims, episode = 30 steps, so every third chunk auto-resets. start GPU {gpu_mib()} MiB", flush=True)

t0 = time.time()
for k in range(CHUNKS):
    a = np.stack([env.sample_action_space() for _ in range(CHUNK)], axis=1)
    env.chunk_step(torch.from_numpy(a))
    if (k + 1) % 20 == 0:
        print(f"  chunk {k + 1:4d}  GPU {gpu_mib():6d} MiB  {(k + 1) * CHUNK * N / (time.time() - t0):.1f} env steps/s",
              flush=True)
env.close()
if other is not None:
    other.close()
print("survived", CHUNKS, "chunks")
