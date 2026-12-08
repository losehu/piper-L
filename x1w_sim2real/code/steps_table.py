"""All validation steps of E1-E4b in one table (results/all_steps.md): normalized action MAE for every eval (the only
metric logged for every step of every run), plus exact physical joint error where it exists (E4 and E4b log it every eval;
E1-E3 only at their kept checkpoints, results/physical_eval.jsonl)."""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from common import ROOT
EXPS = [('e1_sim_only', 'E1'), ('e2_sim_then_real', 'E2'), ('e3_real_only', 'E3'), ('e4_cotrain', 'E4'),
        ('e4b_cotrain_prop', 'E4b')]
runs = {}
for e, _ in EXPS:
    p = ROOT / 'logs' / f'{e}_validation.jsonl'
    runs[e] = {r['step']: r for r in map(json.loads, p.read_text().splitlines())} if p.exists() else {}
phys = {r['label']: r for r in map(json.loads, (ROOT / 'results/physical_eval.jsonl').read_text().splitlines())}
best = {e: json.loads((ROOT / 'results' / f'{e}_best.json').read_text())['step'] for e, _ in EXPS
        if (ROOT / 'results' / f'{e}_best.json').exists()}
steps = sorted({s for r in runs.values() for s in r})
L = ['## Normalized action MAE (sim / real), every evaluation', '',
     '| step | ' + ' | '.join(f'{l} sim | {l} real' for _, l in EXPS) + ' |', '|---:|' + '---:|' * (2 * len(EXPS))]
for s in steps:
    cells = []
    for e, _ in EXPS:
        r = runs[e].get(s)
        mark = ' *' if best.get(e) == s else ''
        cells += [f"{r['sim/action_mae']:.4f}" if r else '', f"{r['real/action_mae']:.4f}{mark}" if r else '']
    L.append(f'| {s} | ' + ' | '.join(cells) + ' |')
L += ['', '\\* = checkpoint kept (best stop metric).', '',
      '## Physical joint error (deg, j1..j6, 50-step chunk / first 10 steps), where measured exactly', '',
      '| run | step | sim 50 | sim first10 | real 50 | real first10 | real gripper mm |', '|---|---:|---:|---:|---:|---:|---:|']
rows = [('pi05_base', 0, phys.get('pi05_base'))]
for e, l in EXPS[:3]:
    if e in best:
        rows.append((l, best[e], phys.get(f'{e}@{best[e]}')))
for e, l in EXPS[3:]:                      # co-training runs log physical units at every eval
    for s in sorted(runs[e]):
        r = runs[e][s]
        if 'real/joint_mae_deg' in r:
            rows.append((l, s, r))
for l, s, r in rows:
    if r:
        L.append(f"| {l} | {s} | {r['sim/joint_mae_deg']:.2f} | {r['sim/joint_mae_deg_first10']:.2f} | "
                 f"{r['real/joint_mae_deg']:.2f} | {r['real/joint_mae_deg_first10']:.2f} | {r['real/gripper_mae_mm']:.1f} |")
out = '\n'.join(L) + '\n'
(ROOT / 'results' / 'all_steps.md').write_text(out); print(out)
