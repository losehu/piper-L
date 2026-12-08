"""Check the DEPLOY.md loading recipe for an exported checkpoint and save reference samples.

Loads <ckpt> exactly like a robot-side deployment (x1w_config + openpi create_trained_policy), runs it on real val frames,
reports the error against the demonstration and writes <out>.npz with the inputs, the fixed noise and the outputs, so a
local deployment can be compared bit-for-bit-ish (same noise -> same actions up to float differences).

usage: X1W_EXP=e1_sim_only JAX_PLATFORMS=cpu python deploy_check.py <ckpt dir> <out.npz>
"""
import inspect, os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import x1w_config, x1w_data
from openpi.policies import policy_config

ckpt, out = sys.argv[1], sys.argv[2]
t0 = time.time()
policy = policy_config.create_trained_policy(x1w_config.get_config(), ckpt)
print(f'loaded in {time.time() - t0:.0f}s; infer accepts noise: {"noise" in inspect.signature(policy.infer).parameters}', flush=True)
ds = x1w_data.X1wDataset('val_real', 50)
pick = []
for task in ('forward', 'reverse'):
    r = next(r for r in ds.records if r['task_name'] == task)
    off = ds.ends[ds.records.index(r) - 1] if ds.records.index(r) else 0
    pick += [off + int(r['length'] * f) for f in (0.15, 0.5)]
rng = np.random.default_rng(0)
keep = {k: [] for k in ('head', 'lower', 'wrist', 'state', 'prompt', 'noise', 'actions', 'demo')}
for idx in pick:
    x = ds[idx]
    obs = {k: x[k] for k in ('head', 'lower', 'wrist', 'state', 'prompt', 'head_is_upright')}
    noise = rng.standard_normal((50, 32)).astype(np.float32)
    t = time.time(); a = np.asarray(policy.infer(obs, noise=noise)['actions'])
    err = np.abs(a - x['actions'])
    print(f"frame {idx} {x['prompt'][:20]}... actions {a.shape}, {time.time() - t:.0f}s, "
          f"joint MAE {np.degrees(err[:, :6].mean()):.1f} deg, gripper MAE {1000 * err[:, 6].mean():.1f} mm, "
          f"first action {np.round(a[0], 3).tolist()} vs demo {np.round(x['actions'][0], 3).tolist()}", flush=True)
    for k, v in (('head', x['head']), ('lower', x['lower']), ('wrist', x['wrist']), ('state', x['state']),
                 ('prompt', x['prompt']), ('noise', noise), ('actions', a), ('demo', x['actions'])):
        keep[k].append(v)
np.savez_compressed(out, **{k: np.array(v) for k, v in keep.items()})
print('saved', out)
