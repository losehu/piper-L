"""Shared validation (identical for all experiments), checkpoint pruning and early stopping.

Validation set: every val episode of both domains, fixed frames (sim 4 / real 10 per episode, evenly spaced), fixed
noise per batch, EMA weights. Metrics per frame, all from a sampled 50-step chunk (10 flow steps):
  flow_loss, action_mae, action_mae_first10, joint_err_norm, gripper_err_norm  -- in the model's NORMALIZED action space
      (quantile-normalized, joints as deltas). The normalization is shared by all runs, so these compare runs fairly,
      but they are not physical units.
  joint_mae_deg, joint_mae_deg_first10, gripper_mae_mm  -- PHYSICAL units. Quantile normalization is affine per
      dimension (no clipping), so the physical error of dim d is the normalized error x (q99_d - q01_d) / 2.
Logs written before 2026-12-04 13:30 had 'joint_mae_deg' / 'gripper_mae_mm' computed on normalized values (degrees(norm
error), 1000 x norm error); those keys were renamed to joint_err_norm_x57 / gripper_err_norm_x1000 (backup *.orig).
Reported per domain (sim, real), as combined = mean of the two domain means, and per group.

Pruning: only the best checkpoint (by the experiment's stop_metric) and the latest are kept on disk.
Early stop: once step >= min_step and the best stop_metric of the last `window` evaluations is not better than
(1 - rel) x the best before them -> wait for the checkpoint, keep only the best one, write results/<exp>_STOPPED.json
and exit 0 (the supervisor treats that as finished). An experiment may list several metrics in `stop_metrics`
(e.g. the real action MAE and the real validation flow loss); then all of them have to have plateaued before the run
stops, while the best checkpoint is still the best `stop_metric`.
"""
import json, math, os, shutil, time
import flax.nnx as nnx
import jax, jax.numpy as jnp, numpy as np
from openpi.models import model as model_lib
from openpi.training import data_loader, sharding
import x1w_config, x1w_data
from common import ROOT, ACTION_DIM

FRAMES_PER_EPISODE = {'sim': 4, 'real': 10}
METRICS = ('flow_loss', 'action_mae', 'action_mae_first10', 'joint_err_norm', 'gripper_err_norm',
           'joint_mae_deg', 'joint_mae_deg_first10', 'gripper_mae_mm')


def group(r):
    return f"{r['domain']}/{r['task_name']}/{r.get('bag') or r.get('source')}"


def build_batches(cfg):
    vc = x1w_config.get_config('val'); dc = vc.data.create(vc.assets_dirs, vc.model)
    ds = x1w_data.X1wDataset('val', cfg.model.action_horizon); tds = data_loader.transform_dataset(ds, dc)
    samples = []; offset = 0
    for r in ds.records:
        for i in np.linspace(0, r['length'] - 1, FRAMES_PER_EPISODE[r['domain']]).astype(int):
            samples.append((tds[offset + int(i)], group(r)))
        offset += r['length']
    bs = 64 if 64 % jax.device_count() == 0 else jax.device_count()
    batches = []
    for k in range(0, len(samples), bs):
        rows = samples[k:k + bs]; n = len(rows); rows = rows + [rows[-1]] * (bs - n)
        b = jax.tree.map(lambda *x: np.stack(x), *[x[0] for x in rows])
        batches.append((model_lib.Observation.from_dict(b), b['actions'], [x[1] for x in rows], n))
    st = dc.norm_stats['actions']
    assert dc.use_quantile_norm
    scale = ((np.asarray(st.q99) - np.asarray(st.q01) + 1e-6) / 2.0)[:ACTION_DIM].astype(np.float32)
    return ds, batches, scale


def aggregate(vals):
    """vals: metric -> group -> [per-frame values]  ->  flat dict of domain / combined / per-group means."""
    out = {}
    for m, per in vals.items():
        dom = {}
        for g, v in per.items():
            out[f'group/{g}/{m}'] = float(np.mean(v))
            dom.setdefault(g.split('/')[0], []).extend(v)
        for d, v in dom.items():
            out[f'{d}/{m}'] = float(np.mean(v))
        out[f'combined/{m}'] = float(np.mean([np.mean(v) for v in dom.values()]))
    return out


def make_evaluator(cfg, batches, scale):
    compiled = {}

    def evaluate(model_def, params):
        if not compiled:
            @jax.jit
            def loss_fn(params, obs, actions, rng):
                m = nnx.merge(model_def, params); m.eval()
                l = m.compute_loss(rng, obs, actions, train=False)
                return jnp.mean(l, axis=tuple(range(1, l.ndim)))

            @jax.jit
            def sample_fn(params, obs, actions, rng):
                m = nnx.merge(model_def, params); m.eval()
                pred = m.sample_actions(rng, obs, num_steps=10)
                err = jnp.abs(pred[..., :ACTION_DIM] - actions[..., :ACTION_DIM])
                phys = err * jnp.asarray(scale)            # rad (joints 0-5), m (gripper)
                return (jnp.mean(err, axis=(1, 2)), jnp.mean(err[:, :10], axis=(1, 2)),
                        jnp.mean(err[..., :6], axis=(1, 2)), jnp.mean(err[..., 6], axis=1),
                        jnp.degrees(jnp.mean(phys[..., :6], axis=(1, 2))), jnp.degrees(jnp.mean(phys[:, :10, :6], axis=(1, 2))),
                        1000 * jnp.mean(phys[..., 6], axis=1))
            compiled.update(loss=loss_fn, sample=sample_fn)
        vals = {}
        with sharding.set_mesh(sharding.make_mesh(cfg.fsdp_devices)):
            for j, (obs, actions, groups, n) in enumerate(batches):
                rng = jax.random.key(20261204 + j)
                cols = [np.asarray(compiled['loss'](params, obs, actions, rng))[:n]]
                cols += [np.asarray(x)[:n] for x in compiled['sample'](params, obs, actions, rng)]
                for k, g in enumerate(groups[:n]):
                    for m, c in zip(METRICS, cols):
                        vals.setdefault(m, {}).setdefault(g, []).append(float(c[k]))
        return aggregate(vals)
    return evaluate


def install(train, cfg):
    p = x1w_config.plan()
    metric, exp = p['stop_metric'], cfg.exp_name
    ds, batches, scale = build_batches(cfg)
    evaluate = make_evaluator(cfg, batches, scale)
    (ROOT / 'results').mkdir(exist_ok=True); (ROOT / 'logs').mkdir(exist_ok=True)
    log = ROOT / 'logs' / f'{exp}_validation.jsonl'
    hist = []
    if log.exists():     # resume: keep the history for best / plateau decisions
        hist = sorted({r['step']: r for r in map(json.loads, log.read_text().splitlines()) if r['step'] > 0}.values(),
                      key=lambda r: r['step'])
    n_val = {d: sum(1 for r in ds.records if r['domain'] == d) for d in ('sim', 'real')}

    def run_eval(state, step):
        t0 = time.time()
        params = state.ema_params if state.ema_params is not None else state.params
        rec = dict(exp=exp, step=int(step), val_frames=sum(b[3] for b in batches), val_episodes=n_val,
                   uses_ema=state.ema_params is not None, time=time.time())
        rec.update(evaluate(state.model_def, params)); rec['eval_s'] = round(time.time() - t0, 1)
        with log.open('a') as f:
            f.write(json.dumps(rec) + '\n')
        short = {k: round(v, 4) for k, v in rec.items() if k.startswith(('sim/', 'real/', 'combined/')) and
                 k.endswith(('action_mae', 'flow_loss', 'joint_mae_deg'))}
        print(f'VALIDATION {exp} step {step} ' + json.dumps(short), flush=True)
        if not math.isfinite(rec[metric]):
            raise RuntimeError('non-finite validation metric')
        return rec

    def prune(keep):
        for d in cfg.checkpoint_dir.iterdir():
            if d.name.isdigit() and int(d.name) not in keep:
                shutil.rmtree(d, ignore_errors=True)

    original = train._checkpoints.save_state

    def save_and_validate(manager, state, loader, step):
        original(manager, state, loader, step)
        rec = run_eval(state, step)
        hist.append(rec)
        best = min(hist, key=lambda r: r[metric])
        if best is rec:
            (ROOT / 'results' / f'{exp}_best.json').write_text(
                json.dumps(dict(rec, stop_metric=metric, checkpoint=str(cfg.checkpoint_dir / str(step))), indent=1) + '\n')
        w = p['window']
        metrics = p.get('stop_metrics') or [metric]     # plateau needs ALL of them to stall; best is still by stop_metric
        stop, pairs = False, {}
        if step >= p['min_step'] and len(hist) > w:
            pairs = {m: (min(r[m] for r in hist[:-w]), min(r[m] for r in hist[-w:])) for m in metrics}
            stop = all(rec_recent > rec_before * (1 - p['rel']) for rec_before, rec_recent in pairs.values())
            before, recent = pairs[metric]
        if p.get('max_step') and step >= p['max_step']:     # fixed horizon (keep_all runs): stop without the plateau rule
            stop, recent, before = True, rec[metric], best[metric]
        if stop or step >= cfg.num_train_steps - 1:
            manager.wait_until_finished()
        if p.get('keep_all'):      # keep EMA params of every checkpoint (checkpoint selection); optimizer state only for the newest
            for d in cfg.checkpoint_dir.iterdir():
                if d.name.isdigit() and int(d.name) != int(step) and (d / 'train_state').exists():
                    shutil.rmtree(d / 'train_state', ignore_errors=True)
        else:
            prune({best['step']} if stop else {best['step'], int(step)})
        if stop:
            reason = (f'fixed horizon max_step={p["max_step"]}' if p.get('max_step') and step >= p['max_step'] else
                      '; '.join(f'{m}: best of last {w} evals {b_r[1]:.5f} vs earlier best {b_r[0]:.5f}'
                                for m, b_r in pairs.items()) + f' (all < {p["rel"]:.0%} gain)'
                      if pairs else
                      f'{metric}: best of last {w} evals {recent:.5f} vs earlier best {before:.5f} (< {p["rel"]:.0%} gain)')
            out = dict(exp=exp, stopped_at_step=int(step), stop_metric=metric, reason=reason,
                       best_step=best['step'], best_checkpoint=str(cfg.checkpoint_dir / str(best['step'])),
                       best_eval=best, time=time.time())
            (ROOT / 'results' / f'{exp}_STOPPED.json').write_text(json.dumps(out, indent=1) + '\n')
            print('EARLY STOP ' + out['reason'], flush=True)
            os._exit(0)

    train._checkpoints.save_state = save_and_validate
    original_init = train.init_train_state

    def init_and_validate(*args, **kwargs):
        result = original_init(*args, **kwargs)
        if not kwargs.get('resume', False):
            run_eval(result[0], 0)
        return result
    train.init_train_state = init_and_validate
