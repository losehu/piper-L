"""Re-evaluate a params checkpoint on the shared validation set with the current metrics (incl. physical units).

usage: X1W_EXP=<any exp> X1W_FSDP=1 python reeval.py <label> <params dir>   -> appends to results/physical_eval.jsonl
"""
import json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import flax.nnx as nnx
import x1w_config, validation
from openpi.models import model as model_lib
from common import ROOT

label, path = sys.argv[1], sys.argv[2]
cfg = x1w_config.get_config()
ds, batches, scale = validation.build_batches(cfg)
evaluate = validation.make_evaluator(cfg, batches, scale)
t0 = time.time()
graphdef, params = nnx.split(cfg.model.load(model_lib.restore_params(path)))
rec = dict(label=label, params=path, action_scale=scale.tolist(), val_frames=sum(b[3] for b in batches))
rec.update(evaluate(graphdef, params)); rec['eval_s'] = round(time.time() - t0, 1)
with (ROOT / 'results' / 'physical_eval.jsonl').open('a') as f:
    f.write(json.dumps(rec) + '\n')
print(label, json.dumps({k: round(v, 4) for k, v in rec.items() if k.startswith(('sim/', 'real/', 'combined/'))
                         and k.endswith(('action_mae', 'joint_mae_deg', 'joint_mae_deg_first10', 'gripper_mae_mm'))}), flush=True)
