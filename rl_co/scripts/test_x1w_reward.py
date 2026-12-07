"""Does the sparse reward fire only when it should?

Two checks, both of which a wrong reward passes silently in training and only shows up as a policy that learned
nothing useful:
  idle     -- hold the arm where it starts for 3 s, in both tasks: nothing may be earned.
  scripted -- replay the collection script: +0.2 on the grasp, +1.0 on the place, and success at the end.

usage: RLinf/.venv/bin/python test_x1w_reward.py [episodes_per_task]
"""
import sys

import numpy as np
from omegaconf import OmegaConf

sys.path.insert(0, "/data/nvme0/lingfang/rlco_x1w_20261206/RLinf")
from rlinf.envs.sim.x1w.x1w_env import X1wEnv  # noqa: E402

N = int(sys.argv[1]) if len(sys.argv) > 1 else 4
BASE = dict(seed=0, bag="rigid", image_size=224, control_fps=30, max_episode_steps=4000,
            auto_reset=False, group_size=1, sim_path="/home/lingfang/x1w_collect",
            prompts_path="/data/nvme0/lingfang/x1w_sim2real_pi05_20261203/code/prompts.py")

bad = 0
for task in ("forward", "reverse"):
    env = X1wEnv(OmegaConf.create(dict(BASE, tasks=[task])), num_envs=1, seed_offset=0,
                 total_num_processes=1, worker_info=None)
    sim = env.sims[0]
    for ep_i in range(N):
        # ---- idle: command the pose the episode starts in, for 90 steps (3 s) ----
        env.reset()
        hold = np.r_[sim.ep.sim.arm_ref, sim.ep.sim.grip_target].astype(np.float32)
        total = 0.0
        for _ in range(90):
            sim.apply(hold)
            total += sim.reward_and_done()[0]
        print(f"{task} #{ep_i} seed {sim.seed_used}: idle reward {total:+.2f}", end="")
        if abs(total) > 1e-9:
            print("   <-- an idle arm must earn nothing")
            bad += 1
        else:
            print()

        # ---- scripted grasp, on its own episode ----
        # Episode.run() calls start() again, so it needs a fresh episode: grasping first and then running would
        # re-randomize on top of the grasped state.
        env.reset()
        try:
            sim.ep.grasp(branch=-1 if task == "forward" else 1)
            r_grasp, _, _, info_g = sim.reward_and_done()
        except Exception as e:  # noqa: BLE001
            r_grasp, info_g, e_g = 0.0, {"grasped": False}, e
            print(f"  scripted grasp failed: {type(e).__name__}: {e}")
        ok_g = r_grasp == 0.2 and info_g["grasped"]
        print(f"  scripted grasp:   {r_grasp:+.2f} grasped={info_g['grasped']}"
              f"{'' if ok_g else '   <-- expected +0.20'}")

        # ---- the whole scripted episode, which does succeed ----
        env.reset()
        try:
            sim.ep.run()
            r_end, _, _, info_r = sim.reward_and_done()
        except Exception as e:  # noqa: BLE001
            print(f"  scripted episode failed: {type(e).__name__}: {e}")
            bad += 1 + (0 if ok_g else 1)
            continue
        ok_r = r_end == 1.0 and info_r["success"]
        print(f"  scripted episode: {r_end:+.2f} success={info_r['success']}"
              f"{'' if ok_r else '   <-- expected +1.00 and success'}")
        bad += (0 if ok_g else 1) + (0 if ok_r else 1)
    env.close()

print(f"\n{'FAILED: ' + str(bad) + ' checks' if bad else 'all reward checks passed'}")
sys.exit(1 if bad else 0)
