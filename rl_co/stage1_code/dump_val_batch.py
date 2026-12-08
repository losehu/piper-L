"""Dump a fixed validation batch, its fixed noise and the JAX-sampled actions, so the converted PyTorch model can be
compared against JAX on exactly the same model inputs (RLinf's Observation.from_dict takes openpi's to_dict keys).

usage: X1W_EXP=... JAX_PLATFORMS=cpu python dump_val_batch.py <step> <out npz> [n frames]
"""
import sys

import flax.nnx as nnx
import jax
import numpy as np
from openpi.models import model as model_lib
from openpi.training import data_loader, sharding

import x1w_config
import x1w_data
from common import ROOT, ACTION_DIM

step, out = sys.argv[1], sys.argv[2]
N = int(sys.argv[3]) if len(sys.argv) > 3 else 8

cfg = x1w_config.get_config()
vc = x1w_config.get_config('val'); dc = vc.data.create(vc.assets_dirs, vc.model)
ds = x1w_data.X1wDataset('val', cfg.model.action_horizon)
tds = data_loader.transform_dataset(ds, dc)
# one frame from each of the first N val episodes, mid-episode
idx, offset = [], 0
for r in ds.records:
    idx.append(offset + r['length'] // 2)
    offset += r['length']
rng_pick = np.random.default_rng(7)
idx = sorted(rng_pick.choice(idx, size=N, replace=False).tolist())
rows = [tds[i] for i in idx]
b = jax.tree.map(lambda *x: np.stack(x), *rows)
obs = model_lib.Observation.from_dict(b)
noise = np.asarray(jax.random.normal(jax.random.key(11), (N, cfg.model.action_horizon, cfg.model.action_dim)), np.float32)

ckpt = f'{cfg.checkpoint_dir}/{step}/params'
model_def, params = nnx.split(cfg.model.load(model_lib.restore_params(ckpt)))


@jax.jit
def sample(params, obs, noise):
    m = nnx.merge(model_def, params); m.eval()
    return m.sample_actions(jax.random.key(0), obs, num_steps=10, noise=noise)


with sharding.set_mesh(sharding.make_mesh(cfg.fsdp_devices)):
    actions = np.asarray(sample(params, obs, noise))

save = {f'obs/{k}': np.asarray(v) for k, v in obs.to_dict().items() if v is not None and not isinstance(v, dict)}
for k, v in obs.to_dict().items():
    if isinstance(v, dict):
        for kk, vv in v.items():
            save[f'obs/{k}/{kk}'] = np.asarray(vv)
save.update(noise=noise, jax_actions=actions, target=np.asarray(b['actions']), index=np.array(idx))
np.savez_compressed(out, **save)
print('keys:', sorted(save))
print(f'saved {out}: {N} frames, jax actions {actions.shape}, '
      f'mean |a| {np.abs(actions[..., :ACTION_DIM]).mean():.4f}')
