"""Comparison table + validation curves for the three experiments (results/summary.md, results/curves.png).

Two kinds of numbers:
  * normalized action MAE (logs/<exp>_validation.jsonl, every eval): error in the model's quantile-normalized action space
    (joints as deltas). Shared normalization -> fair between runs; used for the curves and the early stop.
  * physical units (results/physical_eval.jsonl, reeval.py on the kept checkpoints): joint error in degrees, gripper
    error in mm, over the 50-step chunk and over its first 10 steps (what a robot typically executes before re-planning).
"""
import json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from common import ROOT  # noqa: E402

EXPS = [('e1_sim_only', 'E1 sim only'), ('e2_sim_then_real', 'E2 sim -> real FT'), ('e3_real_only', 'E3 real only'),
        ('e4_cotrain', 'E4 sim+real co-train 50/50'), ('e4b_cotrain_prop', 'E4b sim+real co-train, data ratio')]
COLOR = {'e1_sim_only': '#257de0', 'e2_sim_then_real': '#f47230', 'e3_real_only': '#00b894', 'e4_cotrain': '#8e5fd4',
         'e4b_cotrain_prop': '#d4306a'}
PHYS = [('real/joint_mae_deg', 'real joint deg'), ('real/joint_mae_deg_first10', 'real joint deg, first 10 steps'),
        ('real/gripper_mae_mm', 'real gripper mm'), ('sim/joint_mae_deg', 'sim joint deg'),
        ('sim/joint_mae_deg_first10', 'sim joint deg, first 10'), ('sim/gripper_mae_mm', 'sim gripper mm'),
        ('combined/joint_mae_deg', 'combined joint deg')]
NORM = [('real/action_mae', 'real'), ('sim/action_mae', 'sim'), ('combined/action_mae', 'combined')]


def load(exp):
    p = ROOT / 'logs' / f'{exp}_validation.jsonl'
    if not p.exists():
        return []
    return sorted({r['step']: r for r in map(json.loads, p.read_text().splitlines())}.values(), key=lambda r: r['step'])


def fmt(v, d=4):
    return '-' if v is None else f'{v:.{d}f}'


def main():
    plan = json.loads((ROOT / 'EXPERIMENTS.json').read_text())
    runs = {e: load(e) for e, _ in EXPS}
    pp = ROOT / 'results' / 'physical_eval.jsonl'
    phys = {r['label']: r for r in map(json.loads, pp.read_text().splitlines())} if pp.exists() else {}
    sel = {}
    for e, _ in EXPS:
        rs = [r for r in runs[e] if r['step'] > 0]
        if rs:
            sel[e] = min(rs, key=lambda r: r[plan[e]['stop_metric']])
    rows = [('pi05_base, no training', None, phys.get('pi05_base'), next((r[0] for r in runs.values() if r and r[0]['step'] == 0
                                                                        and plan[_exp_of(runs, r)]['init'] == 'pi05_base'), None))]
    for e, label in EXPS:
        if e in sel:
            rows.append((label, sel[e]['step'], phys.get(f"{e}@{sel[e]['step']}"), sel[e]))
    L = ['# X1W sim->real comparison (pi05)', '',
         '- Shared validation set: sim val 160 episodes x 4 frames (12 scenes, rigid + flex bag) and real val 60 episodes x 10 frames.',
         '- combined = mean of the sim and real means. EMA weights, fixed frames and fixed noise for every evaluation.',
         '- Each run is shown at its selected checkpoint: the best stop_metric (E1 by sim, E2/E3/E4/E4b by real normalized action MAE).',
         '- E4: pi05_base trained on sim + real at 50/50 per batch (batch 128 on 8 GPUs = 64 real frames per step, as in E3).',
         '- E4b: same, but sim and real are pooled and sampled uniformly, so each batch holds them at their frame ratio',
         '  (93.2% sim / 6.8% real, about 8.7 real frames per step of 128). E4 upsampled real ~13.6x to reach 50/50.', '',
         '## Physical units (re-evaluated kept checkpoints, results/physical_eval.jsonl)', '',
         'Mean absolute error of the sampled 50-step action chunk vs. the demonstration: joints j1..j6 in degrees, gripper',
         'width in mm. "first 10 steps" = the part a robot usually executes before it re-plans.', '',
         '| run | step | ' + ' | '.join(c[1] for c in PHYS) + ' |', '|' + '---|' * (len(PHYS) + 2)]
    for label, step, ph, _ in rows:
        L.append(f'| {label} | {step if step is not None else 0} | ' +
                 ' | '.join(fmt(ph.get(k) if ph else None, 2) for k, _ in PHYS) + ' |')
    L += ['', '## Normalized action MAE (same space for all runs; used for the curves and early stopping)', '',
          '| run | step | real | sim | combined | real, first 10 steps | real flow loss | sim flow loss |', '|---|---|---|---|---|---|---|---|']
    for label, step, _, r in rows:
        if r:
            L.append(f'| {label} | {step if step is not None else 0} | ' + ' | '.join(fmt(r.get(k)) for k in (
                'real/action_mae', 'sim/action_mae', 'combined/action_mae', 'real/action_mae_first10', 'real/flow_loss', 'sim/flow_loss')) + ' |')
    L += ['', '## Training on real data: how fast E2 and E3 get there', '']
    for e, label in EXPS[1:]:
        rs = [r for r in runs[e] if r['step'] > 0]
        if rs:
            hit = {t: next((r['step'] for r in rs if r['real/action_mae'] <= t), None) for t in (0.15, 0.10, 0.09)}
            L.append(f'- {label}: first eval with real normalized MAE <= 0.15 / 0.10 / 0.09 at step '
                     + ' / '.join(str(v) if v is not None else 'never' for v in hit.values())
                     + f"; best {min(r['real/action_mae'] for r in rs):.4f}")
    for e, label in EXPS:
        st = ROOT / 'results' / f'{e}_STOPPED.json'
        if st.exists():
            s = json.loads(st.read_text())
            L.append(f'- {label} stopped early at step {s["stopped_at_step"]}: {s["reason"]}')
    groups = sorted({k for ph in phys.values() for k in ph if k.startswith('group/') and k.endswith('/joint_mae_deg')})
    if groups:
        L += ['', '## Joint error (deg, 50-step chunk) by validation group', '',
              '| run | ' + ' | '.join(g[6:-len('/joint_mae_deg')] for g in groups) + ' |', '|' + '---|' * (len(groups) + 1)]
        for label, _, ph, _ in rows:
            if ph:
                L.append(f'| {label} | ' + ' | '.join(fmt(ph.get(g), 2) for g in groups) + ' |')
    (ROOT / 'results' / 'summary.md').write_text('\n'.join(L) + '\n')
    print('\n'.join(L))
    try:
        plot(runs)
    except Exception as e:  # noqa: BLE001
        print('plot failed:', type(e).__name__, e)


def _exp_of(runs, rs):
    return next(e for e, v in runs.items() if v is rs)


def plot(runs):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import matplotlib.ticker  # noqa: F401
    panels = [('real/action_mae', 'Real validation (60 episodes)'), ('sim/action_mae', 'Sim validation (160 episodes)'),
              ('combined/action_mae', 'Combined (mean of sim and real)')]
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), dpi=130)
    for ax, (key, title) in zip(axes, panels):
        for e, label in EXPS:
            rs = runs[e]
            if not rs:
                continue
            x = [r['step'] for r in rs]; y = [r[key] for r in rs]
            ax.plot(x, y, color=COLOR[e], lw=2, marker='o', ms=4, label=label)
            ax.annotate(label.split(' ')[0], (x[-1], y[-1]), xytext=(5, 0), textcoords='offset points',
                        fontsize=9, color='#191919', va='center')
        ax.set_title(title, fontsize=11, loc='left', color='#191919')
        ax.set_xlabel('training steps of this run', color='#666666')
        ax.set_ylabel('normalized action MAE (lower is better)', color='#666666')
        ax.set_yscale('log')
        ax.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter('%.2f'))
        ax.yaxis.set_minor_formatter(matplotlib.ticker.FormatStrFormatter('%.2f'))
        ax.tick_params(axis='y', which='minor', labelsize=8)
        ax.grid(color='#e6e6e6', lw=0.8, which='both'); ax.set_axisbelow(True)
        for s in ('top', 'right'):
            ax.spines[s].set_visible(False)
        for s in ('left', 'bottom'):
            ax.spines[s].set_color('#bbbbbb')
        ax.tick_params(colors='#666666')
    axes[0].legend(frameon=False, fontsize=9)
    fig.suptitle('X1W pi05: does large-scale sim pretraining help on real-robot data?   '
                 '(E1: sim data; E2: from E1 on real data; E3: pi05_base on real data; '
                 'E4: pi05_base on 50/50 sim+real; E4b: same but at the natural 93/7 data ratio)',
                 fontsize=10, x=0.01, ha='left')
    fig.tight_layout()
    fig.savefig(ROOT / 'results' / 'curves.png')


if __name__ == '__main__':
    main()
