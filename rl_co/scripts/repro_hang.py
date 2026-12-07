"""Reproduce the EGL livelock outside the trainer.

One process per GPU, four simulators each, exactly as the run was configured: chunk_step with random actions,
auto-reset on episode end. A heartbeat file records progress so a hang is visible from outside. Optionally a
CUDA burner thread keeps the GPU busy the way the FSDP actor does, because that is the condition the real run
hung under.
"""
import os, sys, time, threading

GPU = sys.argv[1]
BURN = len(sys.argv) > 2 and sys.argv[2] == "burn"
OUT = f"/data/nvme0/lingfang/rlco_x1w_20261206/repro/hb_{GPU}.txt"

os.environ["CUDA_VISIBLE_DEVICES"] = GPU
os.environ["MUJOCO_GL"] = "egl"
os.environ["X1W_NO_NAV"] = "1"
os.environ["X1W_RUN_ROOT"] = "/data/nvme0/lingfang/x1w_sim2real_pi05_20261203"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import numpy as np, torch
from omegaconf import OmegaConf
from rlinf.envs.sim.x1w.x1w_env import X1wEnv

def burner():
    # ~11 GB resident plus a steady stream of matmuls: the FSDP actor's footprint on this card.
    d = torch.device("cuda:0")
    hold = [torch.empty(int(1.3e9), dtype=torch.uint8, device=d) for _ in range(8)]
    a = torch.randn(8192, 8192, device=d, dtype=torch.bfloat16)
    b = torch.randn(8192, 8192, device=d, dtype=torch.bfloat16)
    while True:
        for _ in range(50):
            a = (a @ b) * 0.001
        torch.cuda.synchronize()
        time.sleep(0.5)

cfg = OmegaConf.create(dict(
    seed=0, sim_path="/home/lingfang/x1w_collect",
    prompts_path="/data/nvme0/lingfang/x1w_sim2real_pi05_20261203/code/prompts.py",
    bag="rigid", tasks=["forward", "reverse"], image_size=224, control_fps=30,
    max_episode_steps=900, terminate_on_success=True, auto_reset=True,
    ignore_terminations=False, skip_intermediate_renders=True,
    seed_range=[7000000, 7999999]))

if BURN:
    threading.Thread(target=burner, daemon=True).start()
    time.sleep(20)

env = X1wEnv(cfg, num_envs=4, seed_offset=int(GPU), total_num_processes=8, worker_info=None)
env.reset()
rng = np.random.default_rng(int(GPU))
t0 = time.time()
chunks = 0
state = np.stack([np.r_[s.ep.sim.d.qpos[s.ep.sim.aq], s.ep.sim.grip_width()] for s in env.sims])
while time.time() - t0 < 3600:
    # a lazy random walk around the current joint targets: the point is the render load, not the policy
    act = np.repeat(state[:, None, :], 20, axis=1) + rng.normal(0, 0.02, (4, 20, 7))
    act[:, :, 6] = np.clip(act[:, :, 6], 0.0, 0.1)
    env.chunk_step(torch.from_numpy(act.astype(np.float32)))
    chunks += 1
    state = np.stack([np.r_[s.ep.sim.d.qpos[s.ep.sim.aq], s.ep.sim.grip_width()] for s in env.sims])
    with open(OUT, "w") as f:
        f.write(f"{time.time():.0f} chunks={chunks} steps={chunks*20} "
                f"resets={sum(1 for s in env.sims if s.steps < 20)} elapsed={time.time()-t0:.0f}\n")
print(f"gpu {GPU}: finished {chunks} chunks without hanging")
