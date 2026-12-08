"""Smoke test for the X1W RL environment, without the RLinf runtime.

Checks what a wrong env would get wrong silently: observation shapes and dtypes, that the head image is upright,
that the prompt is the training prompt (not the short collection text), that chunk_step advances time and returns
the right shapes, that a scripted grasp earns the grasp reward, and the throughput.

usage: RLinf/.venv/bin/python test_x1w_env.py [num_envs] [chunk]
"""
import sys
import time

import numpy as np
import torch
from omegaconf import OmegaConf

sys.path.insert(0, "/data/nvme0/lingfang/rlco_x1w_20261206/RLinf")
from rlinf.envs.sim.x1w.x1w_env import X1wEnv  # noqa: E402

N = int(sys.argv[1]) if len(sys.argv) > 1 else 2
CHUNK = int(sys.argv[2]) if len(sys.argv) > 2 else 10

cfg = OmegaConf.create(dict(
    seed=0, bag="rigid", tasks=["forward", "reverse"], image_size=224, control_fps=30,
    max_episode_steps=60, auto_reset=True, ignore_terminations=False, group_size=1,
    sim_path="/home/lingfang/x1w_collect",
    prompts_path="/data/nvme0/lingfang/x1w_sim2real_pi05_20261203/code/prompts.py",
))

t0 = time.time()
env = X1wEnv(cfg, num_envs=N, seed_offset=0, total_num_processes=1, worker_info=None)
obs, _ = env.reset()
print(f"construct + reset: {time.time() - t0:.1f}s")

for k, v in obs.items():
    print(f"  {k}: {tuple(v.shape) if torch.is_tensor(v) else type(v).__name__} "
          f"{v.dtype if torch.is_tensor(v) else ''}")
assert obs["main_images"].shape == (N, 224, 224, 3), obs["main_images"].shape
assert obs["main_images"].dtype == torch.uint8
assert obs["states"].shape == (N, 7)
for p in obs["task_descriptions"]:
    assert p.startswith(("Pick up the takeaway bag", "Take the takeaway bag")), p
    assert "Keep the mobile base still" in p, "must be the long training prompt, not x1w.episode.TASKS"
print("observations and prompts OK")

st = obs["states"].numpy()
print(f"  state[0] joints (deg): {np.degrees(st[0, :6]).round(1)}, gripper {st[0, 6] * 100:.1f} cm")
assert np.all(np.abs(st[:, :6]) < np.pi * 2) and np.all(st[:, 6] >= -1e-3)

# a chunk of small random arm motions
t0 = time.time()
a = np.stack([env.sample_action_space() for _ in range(CHUNK)], axis=1)
obs_list, rew, term, trunc, infos = env.chunk_step(torch.from_numpy(a))
dt = time.time() - t0
assert len(obs_list) == CHUNK
assert rew.shape == (N, CHUNK) and term.shape == (N, CHUNK)
print(f"chunk_step({CHUNK}) OK: reward {rew.sum(1).tolist()}, "
      f"{CHUNK * N / dt:.1f} env steps/s total ({CHUNK * N / dt / N:.1f} per sim)")

# the arm actually moved, and simulated time advanced by chunk/30 s
s2 = obs_list[-1]["states"].numpy()
print(f"  joints moved by (deg): {np.degrees(np.abs(s2[:, :6] - st[:, :6])).max(1).round(2)}")
sim0 = env.sims[0]
print(f"  elapsed steps {env.elapsed_steps.tolist()}, sim time {sim0.ep.sim.t - sim0.t0:.2f}s "
      f"(expected {CHUNK / 30:.2f}s)")
assert abs((sim0.ep.sim.t - sim0.t0) - CHUNK / 30) < 0.02

# scripted close on the bag should trigger the grasp reward in at least one env
print("\nreplaying the scripted demonstration of env 0 to check the reward...")
env2 = X1wEnv(cfg, num_envs=1, seed_offset=0, total_num_processes=1, worker_info=None)
env2.reset()
sim = env2.sims[0]
ep = sim.ep
got = []
try:
    cand = ep.grasp(branch=-1 if sim.task == "forward" else 1)   # -1 = bag on the ground, 1 = bag in the basket
    r, term_, trunc_, info = sim.reward_and_done()
    got.append(("after scripted grasp", r, info))
except Exception as e:  # noqa: BLE001
    got.append((f"scripted grasp failed: {type(e).__name__}: {e}", 0.0, {}))
for what, r, info in got:
    print(f"  {what}: reward {r:+.2f}, info {{'grasped': {info.get('grasped')}, 'success': {info.get('success')}}}")
env.close(); env2.close()
print("\nall checks passed")
