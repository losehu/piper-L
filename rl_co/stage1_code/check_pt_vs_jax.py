"""Does the converted PyTorch checkpoint reproduce the JAX policy? Run RLinf's pi0 on exactly the inputs JAX saw.

RLinf trains its own pi0 implementation (rlinf/models/embodiment/openpi/pi0.py), not openpi's models_pytorch, so
that is the model this checks. Inputs, weights and the initial noise are identical to the JAX run in
dump_val_batch.py, so only kernel/precision differences should remain.

usage: RLinf/.venv/bin/python check_pt_vs_jax.py <pytorch model dir> <valbatch npz> [dtype] [--pytorch-numerics]
"""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, '/data/nvme0/lingfang/rlco_x1w_20261206/RLinf')
from rlinf.models.embodiment.openpi.checkpoint import load_base_safetensors, resolve_model_safetensors  # noqa: E402
from rlinf.models.embodiment.openpi.modules import model as rl_model  # noqa: E402
from rlinf.models.embodiment.openpi.pi0 import Pi0  # noqa: E402
from rlinf.models.embodiment.openpi.pi0_config import Pi0Config  # noqa: E402

MODEL, BATCH = Path(sys.argv[1]), Path(sys.argv[2])
DTYPE = sys.argv[3] if len(sys.argv) > 3 else 'float32'
NUMERICS = '--pytorch-numerics' in sys.argv
ACTION_DIM = 7
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
td = dict(float32=torch.float32, bfloat16=torch.bfloat16)[DTYPE]

z = np.load(BATCH)
obs = rl_model.Observation.from_dict({
    'image': {k.split('/')[-1]: torch.from_numpy(z[k]).to(dev) for k in z if k.startswith('obs/image/')},
    'image_mask': {k.split('/')[-1]: torch.from_numpy(z[k]).to(dev) for k in z if k.startswith('obs/image_mask/')},
    'state': torch.from_numpy(z['obs/state']).to(dev),
    'tokenized_prompt': torch.from_numpy(z['obs/tokenized_prompt']).to(dev),
    'tokenized_prompt_mask': torch.from_numpy(z['obs/tokenized_prompt_mask']).to(dev),
})
cfg = Pi0Config(pi05=True, action_horizon=z['noise'].shape[1], dtype=DTYPE, pytorch_numerics=NUMERICS)
model = Pi0(cfg).to(dev).eval()
load_base_safetensors(model, resolve_model_safetensors(MODEL))
model = model.to(td)
print(f'{MODEL.name}  dtype={DTYPE}  pytorch_numerics={NUMERICS}  device={dev}')

if td is not torch.float32:      # the model casts its own inputs; images/state must match its dtype
    obs = rl_model.Observation(
        images={k: v.to(td) for k, v in obs.images.items()}, image_masks=obs.image_masks,
        state=obs.state.to(td), tokenized_prompt=obs.tokenized_prompt,
        tokenized_prompt_mask=obs.tokenized_prompt_mask)
with torch.no_grad():
    pred = model.sample_actions(obs, num_steps=10, noise=torch.from_numpy(z['noise']).to(dev).to(td))
pred = pred.float().cpu().numpy()[..., :ACTION_DIM]
ref = z['jax_actions'][..., :ACTION_DIM]
tgt = z['target'][..., :ACTION_DIM]

d = np.abs(pred - ref)
print(f'\n|torch - jax| in normalized action space: mean {d.mean():.5f}, p95 {np.percentile(d, 95):.5f}, max {d.max():.5f}')
print(f'for scale, |jax - demonstration|:          mean {np.abs(ref - tgt).mean():.5f}')
print(f'ratio (conversion error / model error):    {d.mean() / np.abs(ref - tgt).mean():.3%}')
for i in range(len(pred)):
    print(f'  frame {i}: mean {d[i].mean():.5f}  max {d[i].max():.5f}  | first action max {np.abs(pred[i, 0] - ref[i, 0]).max():.5f}')
