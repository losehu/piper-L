"""Stages (X1W_EXP selects the experiment):
  stats   shared normalization stats: all real train frames + the same number of random sim train frames
  check   pipeline assertions for the experiment's train split and the shared val split
  smoke   a few training steps + one validation, nothing saved
  train   [--resume]
"""
import argparse, dataclasses, json, sys
from pathlib import Path
OPENPI = Path('/data/nvme0/lingfang/piper_grasp_20261111/openpi')
sys.path.append(str(OPENPI / 'scripts'))
import numpy as np
import x1w_config, x1w_data
from common import ROOT, ACTION_DIM
from openpi import transforms
from openpi.shared import normalize
from openpi.training import data_loader
x1w_data.install()


def stats():
    H = 50
    rs = {'state': normalize.RunningStats(), 'actions': normalize.RunningStats()}
    rng = np.random.default_rng(0)
    real = x1w_data.X1wDataset('train_real')
    try:
        sim = x1w_data.X1wDataset('train_sim')
    except AssertionError:
        sim = None
    picks = []
    for ds in (real, sim):
        if ds is None:
            continue
        g = np.concatenate([np.arange(r['start'], r['start'] + r['length']) for r in ds.records])
        e = np.concatenate([np.full(r['length'], r['start'] + r['length'] - 1) for r in ds.records])
        picks.append((g, e))
    n = len(picks[0][0])                     # real frame count; sim subsampled to the same number
    if len(picks) == 2:
        sel = rng.choice(len(picks[1][0]), n, replace=False); picks[1] = (picks[1][0][sel], picks[1][1][sel])
    g = np.concatenate([x[0] for x in picks]); e = np.concatenate([x[1] for x in picks])
    order = rng.permutation(len(g))
    for k in range(0, len(order), 8192):
        sel = order[k:k + 8192]; gi = g[sel]
        ids = np.minimum(gi[:, None] + np.arange(H), e[sel][:, None])
        chunk = real.action[ids].copy()
        chunk[..., :6] -= real.state[gi][:, None, :6]
        rs['state'].update(real.state[gi]); rs['actions'].update(chunk)
    cfg = x1w_config.get_config()
    dest = cfg.assets_dirs / cfg.data.assets.asset_id
    normalize.save(dest, {k: v.get_statistics() for k, v in rs.items()})
    print(json.dumps(dict(frames=len(g), real=n, sim=len(g) - n, path=str(dest))), flush=True)
    for k, v in normalize.load(dest).items():
        print(k, 'q01', np.round(v.q01, 3).tolist(), '\n  q99', np.round(v.q99, 3).tolist())


def check():
    meta = json.loads((x1w_data.DATA / 'episodes.json').read_text())
    keys = [(r['domain'], r['episode_index']) for r in meta['episodes']]
    assert len(set(keys)) == len(keys)
    ids = [r['episode_index'] for r in meta['episodes']]
    assert len(set(ids)) == len(ids), 'duplicate frame file ids'
    p = x1w_config.plan(); out = {}
    if p['train'] == 'train_mix':            # the mix is built from the two train splits; check them and the mapping
        mix = x1w_data.MixDataset()
        assert len(mix) == mix.n_sim + mix.n_real_slots and abs(mix.n_real_slots / len(mix) - mix.real_frac) < 1e-3
        for ix in (0, mix.n_sim - 1):
            assert np.array_equal(mix[ix]['state'], mix.sim[ix]['state'])
        for k in (0, 1, len(mix.real), mix.n_real_slots - 1):
            ix = mix.n_sim + k
            assert np.array_equal(mix[ix]['state'], mix.real[k % len(mix.real)]['state'])
            assert mix[ix]['prompt'] == mix.real.locate(k % len(mix.real))[0]['prompt']
        rng = np.random.default_rng(2); dom = rng.integers(0, len(mix), 100000) >= mix.n_sim
        out['train_mix'] = dict(len=len(mix), sim_frames=mix.n_sim, real_frames=len(mix.real), real_slots=mix.n_real_slots,
                                real_share_of_100k_draws=float(dom.mean()))
        splits = ['train_sim', 'train_real', 'val']
    else:
        splits = [p['train'], 'val']
    if p['train'] == 'train_all':         # pooled co-training: a uniform draw must hit each domain at its frame share
        all_ds = x1w_data.X1wDataset('train_all')
        n_sim = sum(r['length'] for r in all_ds.records if r['domain'] == 'sim')
        n_real = sum(r['length'] for r in all_ds.records if r['domain'] == 'real')
        assert n_sim + n_real == len(all_ds)
        rng = np.random.default_rng(2)
        drawn = [all_ds.locate(i)[0]['domain'] for i in rng.integers(0, len(all_ds), 20000)]
        share = sum(d == 'real' for d in drawn) / len(drawn)
        assert abs(share - n_real / len(all_ds)) < 0.01, (share, n_real / len(all_ds))
        out['train_all_sampling'] = dict(len=len(all_ds), sim_frames=n_sim, real_frames=n_real,
                                         real_frame_share=n_real / len(all_ds), real_share_of_20k_draws=share)
    for split in splits:
        cfg = x1w_config.get_config(split); dc = cfg.data.create(cfg.assets_dirs, cfg.model)
        ds = x1w_data.X1wDataset(split); tds = data_loader.transform_dataset(ds, dc)
        rng = np.random.default_rng(1)
        picks = list(rng.integers(0, len(ds), 40)) + [ds.ends[0] - 1, ds.ends[0] - 10, len(ds) - 1]
        for ix in picks:
            raw = ds[ix]; x = tds[ix]; r, i = ds.locate(ix)
            assert x['state'].shape == (32,) and x['actions'].shape == (50, 32)
            assert np.isfinite(x['actions']).all() and np.isfinite(x['state']).all()
            for c in ['base_0_rgb', 'left_wrist_0_rgb', 'right_wrist_0_rgb']:
                assert x['image'][c].shape == (224, 224, 3), x['image'][c].shape
            assert x['tokenized_prompt_mask'].sum() < cfg.model.max_token_len, 'prompt truncated'
            assert np.allclose(raw['actions'][-1], ds.action[r['start'] + min(i + 49, r['length'] - 1)])
            d = transforms.DeltaActions(x1w_config.DELTA_MASK)({'state': raw['state'], 'actions': raw['actions'].copy()})
            assert np.allclose(transforms.AbsoluteActions(x1w_config.DELTA_MASK)(d)['actions'], raw['actions'], atol=1e-6)
        dom = {}
        for r in ds.records:
            dom.setdefault(r['domain'], [0, 0]); dom[r['domain']][0] += 1; dom[r['domain']][1] += r['length']
        out[split] = {d: dict(episodes=v[0], frames=v[1]) for d, v in dom.items()}
    tr = {r['episode_index'] for r in meta['episodes'] if r['split'] == 'train'}
    va = {r['episode_index'] for r in meta['episodes'] if r['split'] == 'val'}
    assert not tr & va
    res = dict(passed=True, exp=p['exp_name'], split_disjoint=True, counts=out)
    (ROOT / 'results').mkdir(exist_ok=True)
    (ROOT / 'results' / f"{p['exp_name']}_PIPELINE_VERIFIED.json").write_text(json.dumps(res, indent=1) + '\n')
    print(json.dumps(res), flush=True)


if __name__ == '__main__':
    a = argparse.ArgumentParser(); a.add_argument('stage', choices=['stats', 'check', 'smoke', 'train'])
    a.add_argument('--resume', action='store_true'); a.add_argument('--steps', type=int, default=20)
    a = a.parse_args()
    if a.stage == 'stats':
        stats()
    elif a.stage == 'check':
        check()
    else:
        import train
        import validation
        cfg = x1w_config.get_config()
        if a.stage == 'smoke':
            cfg = dataclasses.replace(cfg, exp_name='smoke_' + cfg.exp_name, num_train_steps=a.steps, log_interval=5,
                                      save_interval=10**9, keep_period=None, overwrite=True)
            validation.install(train, cfg)
            train._checkpoints.save_state = lambda *x, **k: None
        else:
            validation.install(train, cfg)
        if a.resume:
            cfg = dataclasses.replace(cfg, resume=True)
        train.main(cfg)
