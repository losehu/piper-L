"""One-off (2026-12-04): rename the metrics that were labelled deg / mm but computed on normalized actions.
'joint_mae_deg' -> 'joint_err_norm_x57' (= degrees(normalized error)), 'gripper_mae_mm' -> 'gripper_err_norm_x1000'.
Originals are kept as <file>.orig. Physical-unit numbers: results/physical_eval.jsonl (reeval.py)."""
import json, shutil, sys
from pathlib import Path
ROOT = Path(sys.argv[1])
REN = {'joint_mae_deg': 'joint_err_norm_x57', 'gripper_mae_mm': 'gripper_err_norm_x1000'}

def fix(d):
    if isinstance(d, dict):
        out = {}
        for k, v in d.items():
            for a, b in REN.items():
                if k == a or k.endswith('/' + a):
                    k = k[:-len(a)] + b
            out[k] = fix(v)
        return out
    return d

files = sorted(ROOT.glob('logs/*_validation.jsonl')) + sorted(ROOT.glob('results/*_best.json')) + sorted(ROOT.glob('results/*_STOPPED.json'))
for p in files:
    if Path(str(p) + '.orig').exists():
        print('already migrated', p); continue
    shutil.copy2(p, str(p) + '.orig')
    if p.suffix == '.jsonl':
        p.write_text(''.join(json.dumps(fix(json.loads(l))) + '\n' for l in p.read_text().splitlines() if l.strip()))
    else:
        p.write_text(json.dumps(fix(json.loads(p.read_text())), indent=1) + '\n')
    print('migrated', p)
