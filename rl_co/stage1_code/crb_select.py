"""Offline coverage-reliability checkpoint selection (arXiv 2611.01565, "Beyond Validation Loss"), for picking the
stage-1 initialization of RL post-training.

Why not the best validation loss: over supervised pretraining, reliability (pass@1 / mean action error) keeps improving
while coverage (large-k pass@k, i.e. "can the policy produce a good action at all within k tries") peaks earlier and
then declines. RL post-training needs coverage: an action that is never sampled cannot be reinforced. The paper's
offline criterion reproduces their closed-loop oracle without any rollouts.

Procedure, following the paper and their code (scripts/crb/{build_eval_bank,cache_errors,analyze}.py):
  bank   N held-out states (val episodes, never trained on) and K noises per state, drawn ONCE and shared by every
         checkpoint, so checkpoints are compared under matched noise.
  errors for each checkpoint (EMA params, deployment sampler = 10 flow steps): sample K action chunks per state and
         record e[i,m] = mean over all 50 x 7 chunk elements of (a - a*)^2, in RAW units (rad / m), not normalized.
  Q      Qbar[t,u] = mean_i quantile_m(e[i,:], u)   for u = 0.05 .. 0.95 step 0.05        (Eq. 4.2)
  r      r[t,u] = (log Qbar[t,u] - min_t log Qbar[t,u]) / (max_t log Qbar[t,u] - min_t log Qbar[t,u])   (Eq. 4.3)
  R      R_cov[t] = mean of r[t, u<0.5]   (coverage: the good tail)                       (Eq. 4.4)
         R_rel[t] = mean of r[t, u>=0.5]  (reliability: the bad tail)
  pick   argmin_t max(R_cov[t], R_rel[t]), earliest on ties                               (Eq. 4.5)
No tunable weight: the minimax is what keeps it from picking a checkpoint that is good at only one of the two.

Banks are built per domain so the selection can be read for the domain RL actually runs in (sim rigid) as well as for
the real anchor data.

usage:
  X1W_EXP=e4_cotrain_ckpts python crb_select.py bank                 build banks (fixed states + noises)
  X1W_EXP=e4_cotrain_ckpts python crb_select.py errors <step> [...]  one checkpoint (writes results/crb/err_<step>.npz)
  X1W_EXP=e4_cotrain_ckpts python crb_select.py select               tables + results/crb/selection.json + crb.png
"""
import json
import os
import sys
import time
from pathlib import Path

import flax.nnx as nnx
import jax
import jax.numpy as jnp
import numpy as np
from openpi.models import model as model_lib
from openpi.training import data_loader, sharding

import x1w_config
import x1w_data
from common import ROOT, ACTION_DIM

K_DRAWS = int(os.environ.get('X1W_CRB_K', 64))
FRAMES_PER_EPISODE = int(os.environ.get("X1W_CRB_FRAMES", 4))     # evenly spaced per val episode
NOISE_SEED = 20261206
U_GRID = np.round(np.arange(0.05, 0.951, 0.05), 2)
OUT = ROOT / 'results' / 'crb'
BANKS = ('sim_rigid', 'sim_flex', 'real')


def bank_of(r):
    return f"sim_{r['bag']}" if r['domain'] == 'sim' else 'real'


def build_bank():
    """Fixed held-out states and noises, shared by every checkpoint. Writes results/crb/bank.npz."""
    cfg = x1w_config.get_config()
    vc = x1w_config.get_config('val'); dc = vc.data.create(vc.assets_dirs, vc.model)
    ds = x1w_data.X1wDataset('val', cfg.model.action_horizon)
    idx, names = [], []
    offset = 0
    for r in ds.records:
        for i in np.linspace(0, r['length'] - 1, FRAMES_PER_EPISODE).astype(int):
            idx.append(offset + int(i)); names.append(bank_of(r))
        offset += r['length']
    rng = np.random.default_rng(NOISE_SEED)
    noise = rng.standard_normal((len(idx), K_DRAWS, cfg.model.action_horizon, cfg.model.action_dim), dtype=np.float32)
    st = dc.norm_stats['actions']
    assert dc.use_quantile_norm
    scale = ((np.asarray(st.q99) - np.asarray(st.q01) + 1e-6) / 2.0)[:ACTION_DIM].astype(np.float32)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(OUT / 'bank.npz', index=np.array(idx), bank=np.array(names), noise=noise, scale=scale,
             k_draws=K_DRAWS, frames_per_episode=FRAMES_PER_EPISODE, noise_seed=NOISE_SEED)
    print(f'bank: {len(idx)} states ({ {b: names.count(b) for b in BANKS} }), K={K_DRAWS}, '
          f'{noise.nbytes / 1e9:.1f} GB noise -> {OUT / "bank.npz"}')


def _rows(cfg, index):
    vc = x1w_config.get_config('val'); dc = vc.data.create(vc.assets_dirs, vc.model)
    tds = data_loader.transform_dataset(x1w_data.X1wDataset('val', cfg.model.action_horizon), dc)
    return [tds[int(i)] for i in index]


def compute_errors(step):
    """Per-element raw-unit MSE of K sampled chunks for every bank state, for one checkpoint.

    States and draws are flattened into one batch axis, so a batch mixes draws of the same state; the noise of
    (state, draw) is whatever the bank fixed, independent of the batching.
    """
    cfg = x1w_config.get_config()
    z = np.load(OUT / 'bank.npz', allow_pickle=True)
    index, scale, noise_all = z['index'], z['scale'], z['noise']
    n_states = len(index)
    ckpt = Path(cfg.checkpoint_dir) / str(step) / 'params'
    assert ckpt.exists(), ckpt
    model_def, params = nnx.split(cfg.model.load(model_lib.restore_params(ckpt)))
    rows = _rows(cfg, index)

    @jax.jit
    def sample(params, obs, noise, tgt):
        m = nnx.merge(model_def, params); m.eval()
        pred = m.sample_actions(jax.random.key(0), obs, num_steps=10, noise=noise)[..., :ACTION_DIM]
        return jnp.mean((pred - tgt) ** 2, axis=(1, 2))

    bs = int(os.environ.get('X1W_CRB_BS', 64))
    sc = jnp.asarray(scale)
    pairs = [(i, m) for i in range(n_states) for m in range(K_DRAWS)]       # (state, draw)
    errs = np.zeros((n_states, K_DRAWS), np.float32)
    t0 = time.time()
    with sharding.set_mesh(sharding.make_mesh(cfg.fsdp_devices)):
        for s0 in range(0, len(pairs), bs):
            part = pairs[s0:s0 + bs]
            n = len(part)
            part = part + [part[-1]] * (bs - n)
            b = jax.tree.map(lambda *x: np.stack(x), *[rows[i] for i, _ in part])
            nz = np.stack([noise_all[i, m] for i, m in part])
            obs = model_lib.Observation.from_dict(b)
            tgt = jnp.asarray(b['actions'])[..., :ACTION_DIM] * sc          # raw units (rad, m)
            e = np.asarray(sample(params, obs, jnp.asarray(nz), tgt))
            for j, (i, m) in enumerate(part[:n]):
                errs[i, m] = e[j]
            if s0 % (bs * 100) == 0:
                done = s0 + n
                print(f'  step {step}: {done}/{len(pairs)} samples, {time.time() - t0:.0f}s elapsed', flush=True)
    np.savez_compressed(OUT / f'err_{int(step):06d}.npz', errors=errs, bank=z['bank'], step=int(step))
    print(f'step {step}: mean raw MSE {errs.mean():.6g}, best-of-{K_DRAWS} {errs.min(1).mean():.6g}, '
          f'{time.time() - t0:.0f}s', flush=True)


def crb_select(Qbar, u=U_GRID):
    """Qbar (T, len(u)) -> R_cov, R_rel, R_max and the selected index (argmin R_max, earliest on ties)."""
    logQ = np.log(Qbar)
    span = logQ.max(0) - logQ.min(0)
    assert np.all(span > 0), 'a percentile is constant across checkpoints'
    r = (logQ - logQ.min(0)) / span
    R_cov, R_rel = r[:, u < 0.5].mean(1), r[:, u >= 0.5].mean(1)
    R_max = np.maximum(R_cov, R_rel)
    return dict(R_cov=R_cov, R_rel=R_rel, R_max=R_max, i_sel=int(np.argmin(R_max)))


def select():
    files = sorted(OUT.glob('err_*.npz'))
    assert len(files) >= 2, 'need at least two checkpoints'
    steps = [int(np.load(f)['step']) for f in files]
    E = [np.load(f)['errors'] for f in files]
    bank = np.load(files[0])['bank']
    out = dict(steps=steps, k_draws=K_DRAWS, frames_per_episode=FRAMES_PER_EPISODE, banks={})
    for name in list(BANKS) + ['all']:
        m = np.ones(len(bank), bool) if name == 'all' else (bank == name)
        if m.sum() == 0:
            continue
        Qbar = np.stack([np.quantile(e[m], U_GRID, axis=1).mean(1) for e in E])     # (T, 19)
        sel = crb_select(Qbar)
        bok = np.stack([[e[m].min(1).mean(), e[m].mean()] for e in E])              # best-of-K, mean
        out['banks'][name] = dict(n_states=int(m.sum()), selected_step=steps[sel['i_sel']],
                                  R_cov=sel['R_cov'].tolist(), R_rel=sel['R_rel'].tolist(), R_max=sel['R_max'].tolist(),
                                  best_of_k=bok[:, 0].tolist(), mean_mse=bok[:, 1].tolist(), Qbar=Qbar.tolist())
        print(f'\n== bank {name} ({m.sum()} states) ==')
        print('  step | R_cov  R_rel  R_max | best-of-%d   mean MSE' % K_DRAWS)
        for j, s in enumerate(steps):
            mark = ' <= selected' if j == sel['i_sel'] else ''
            print(f'  {s:5d} | {sel["R_cov"][j]:.3f}  {sel["R_rel"][j]:.3f}  {sel["R_max"][j]:.3f} | '
                  f'{bok[j, 0]:.3e}  {bok[j, 1]:.3e}{mark}')
        print(f'  selected: step {steps[sel["i_sel"]]}; lowest mean MSE at step {steps[int(np.argmin(bok[:, 1]))]}; '
              f'lowest best-of-{K_DRAWS} at step {steps[int(np.argmin(bok[:, 0]))]}')
    (OUT / 'selection.json').write_text(json.dumps(out, indent=1) + '\n')
    print(f'\nwrote {OUT / "selection.json"}')


if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd == 'bank':
        build_bank()
    elif cmd == 'errors':
        for s in sys.argv[2:]:
            compute_errors(int(s))
    elif cmd == 'select':
        select()
    else:
        raise SystemExit(__doc__)
