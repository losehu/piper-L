import json, sys, pathlib
R = pathlib.Path('/data/nvme0/lingfang/x1w_sim2real_pi05_20261203')
def load(e):
    p = R/'logs'/f'{e}_validation.jsonl'
    return {r['step']: r for r in map(json.loads, p.read_text().splitlines())} if p.exists() else {}
a, b = load('e4_cotrain'), load('e4b_cotrain_prop')
print(f"{'step':>6} | {'E4 50/50 real mae':>17} {'E4b prop real mae':>17} | {'E4 real loss':>12} {'E4b real loss':>13} | {'E4 real deg':>11} {'E4b real deg':>12} | {'E4 sim deg':>10} {'E4b sim deg':>11}")
for s in sorted(set(a) | set(b)):
    if s not in b: continue
    ra, rb = a.get(s), b[s]
    f = lambda r, k, d=4: f"{r[k]:.{d}f}" if r and k in r else "-"
    print(f"{s:>6} | {f(ra,'real/action_mae'):>17} {f(rb,'real/action_mae'):>17} | {f(ra,'real/flow_loss',5):>12} {f(rb,'real/flow_loss',5):>13} | {f(ra,'real/joint_mae_deg',2):>11} {f(rb,'real/joint_mae_deg',2):>12} | {f(ra,'sim/joint_mae_deg',2):>10} {f(rb,'sim/joint_mae_deg',2):>11}")
