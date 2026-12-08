"""How much does the policy change if RL samples with fewer flow steps?

Rollout time is dominated by the denoise loop, so 10 -> 5 steps nearly halves it. This compares the actions at
each setting against the 10-step reference on the same observations and noise, in physical units.

usage: RLinf/.venv/bin/python denoise_steps.py <pytorch model dir> <valbatch npz>
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, "/data/nvme0/lingfang/rlco_x1w_20261206/RLinf")
from rlinf.models.embodiment.openpi.checkpoint import load_base_safetensors, resolve_model_safetensors  # noqa: E402
from rlinf.models.embodiment.openpi.modules import model as rl_model  # noqa: E402
from rlinf.models.embodiment.openpi.pi0 import Pi0  # noqa: E402
from rlinf.models.embodiment.openpi.pi0_config import Pi0Config  # noqa: E402

MODEL, BATCH = Path(sys.argv[1]), Path(sys.argv[2])
dev = "cuda"
z = np.load(BATCH)
obs = rl_model.Observation.from_dict({
    "image": {k.split("/")[-1]: torch.from_numpy(z[k]).to(dev) for k in z if k.startswith("obs/image/")},
    "image_mask": {k.split("/")[-1]: torch.from_numpy(z[k]).to(dev) for k in z if k.startswith("obs/image_mask/")},
    "state": torch.from_numpy(z["obs/state"]).to(dev),
    "tokenized_prompt": torch.from_numpy(z["obs/tokenized_prompt"]).to(dev),
    "tokenized_prompt_mask": torch.from_numpy(z["obs/tokenized_prompt_mask"]).to(dev),
})
cfg = Pi0Config(pi05=True, action_horizon=z["noise"].shape[1], dtype="float32")
model = Pi0(cfg).to(dev).eval()
load_base_safetensors(model, resolve_model_safetensors(MODEL))
noise = torch.from_numpy(z["noise"]).to(dev)

# normalized -> physical: the quantile normalizer is affine, so a difference scales by (q99 - q01) / 2
st = json.loads((MODEL / "assets" / "shared_sim_real" / "norm_stats.json").read_text())["norm_stats"]["actions"]
sc = (np.asarray(st["q99"]) - np.asarray(st["q01"])) / 2

ref = None
for steps in (10, 5, 4, 3):
    with torch.no_grad():
        a = model.sample_actions(obs, num_steps=steps, noise=noise).float().cpu().numpy()[..., :7]
    if ref is None:
        ref = a
        print(f"{steps:2d} steps: reference")
        continue
    d = np.abs(a - ref) * sc                       # physical units: rad for joints, m for the gripper
    joints = np.degrees(d[..., :6])
    print(f"{steps:2d} steps: vs 10 steps  joints mean {joints.mean():.3f} deg, p95 {np.percentile(joints, 95):.3f}, "
          f"max {joints.max():.3f} | gripper mean {d[..., 6].mean() * 1000:.2f} mm")
