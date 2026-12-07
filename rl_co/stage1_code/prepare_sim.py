"""Sim part of the sim->real comparison: X1W no-nav LeRobot datasets (rigid + flex bag, 12 indoor/outdoor scenes).

frames  dataset/frames/<cam>/episode_<gid>.{bin,idx.npy}: head rotated 90 deg CCW (np.rot90 k=1) to upright, then every
        camera resize_with_pad 224 with openpi_client (the function the real data and the deployment use), JPEG q95.
lowdim  dataset/sim_lowdim.npz + sim_episodes.json: 7-d state/action (link1..6, gripper width); the base columns are
        dropped (no-nav episodes: the base only gets small position-hold corrections, < 0.15 m/s, against arm reaction). Validation split: 40 episodes per (task, bag) group.

usage:  prepare_sim.py frames [--workers N] [--watch]     (--watch: keep encoding new episodes until collection ends)
        prepare_sim.py lowdim
"""
import argparse, json, os, sys, time
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from common import DATA, CAMS, SIM_SRCS, SIM_GID_BASE, ACTION_DIM  # noqa: E402
from prompts import PROMPTS  # noqa: E402

SPLIT_SEED = 20261204
VAL_PER_GROUP = 40


def _jsonl(p):
    out = []
    if p.exists():
        for line in p.read_text().splitlines():
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:      # last line may be mid-write
                pass
    return out


def episodes(bag):
    """Episodes fully written by the collector (episodes_extra.jsonl is appended last)."""
    src = SIM_SRCS[bag]
    length = {e['episode_index']: e['length'] for e in _jsonl(src / 'meta/episodes.jsonl')}
    return [(bag, x['episode_index'], length[x['episode_index']], x) for x in _jsonl(src / 'meta/episodes_extra.jsonl')
            if x['episode_index'] in length]


def frame_file(gid, cam):
    return DATA / 'frames' / cam / f'episode_{gid:06d}.bin'


def done(gid):
    return all(frame_file(gid, c).exists() and frame_file(gid, c).with_suffix('.idx.npy').exists() for c in CAMS)


def _encode(job):
    bag, i, n = job
    import av, cv2
    cv2.setNumThreads(1)
    from openpi_client.image_tools import resize_with_pad
    src = SIM_SRCS[bag]; gid = SIM_GID_BASE[bag] + i
    for cam in CAMS:
        dst = frame_file(gid, cam)
        if dst.exists() and dst.with_suffix('.idx.npy').exists():
            continue
        path = src / f'videos/chunk-{i // 1000:03d}/observation.images.{cam}/episode_{i:06d}.mp4'
        with av.open(str(path)) as f:
            frames = [fr.to_ndarray(format='rgb24') for fr in f.decode(video=0)]
        if len(frames) != n:
            raise ValueError(f'{bag} episode {i} {cam}: {len(frames)} video frames vs {n} rows')
        blobs = []
        for k in range(0, n, 64):
            chunk = np.stack(frames[k:k + 64])
            if cam == 'head':
                chunk = np.ascontiguousarray(np.rot90(chunk, k=1, axes=(1, 2)))
            for im in resize_with_pad(chunk, 224, 224):
                blobs.append(cv2.imencode('.jpg', cv2.cvtColor(im, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tobytes())
        off = np.cumsum([0] + [len(b) for b in blobs]).astype(np.int64)
        tmp = dst.with_suffix('.tmp')
        tmp.write_bytes(b''.join(blobs)); np.save(dst.with_suffix('.idx.npy'), off); tmp.rename(dst)
    return gid


def collecting():
    for p in Path('/proc').iterdir():
        if p.name.isdigit():
            try:
                cmd = (p / 'cmdline').read_bytes().replace(b'\0', b' ').decode()
            except OSError:
                continue
            if 'collect.py' in cmd and any(s.name in cmd for s in SIM_SRCS.values()):
                return True
    return False


def frames(workers, watch):
    from multiprocessing import get_context
    for c in CAMS:
        (DATA / 'frames' / c).mkdir(parents=True, exist_ok=True)
    t0 = time.time(); total = 0
    with get_context('spawn').Pool(workers) as pool:
        while True:
            running = collecting()           # sample before listing, so a final pass sees every episode
            jobs = [(b, i, n) for bag in SIM_SRCS for b, i, n, _ in episodes(bag) if not done(SIM_GID_BASE[b] + i)]
            for k, _ in enumerate(pool.imap_unordered(_encode, jobs)):
                total += 1
                if total % 100 == 0:
                    print(f'frames {total} encoded, {time.time() - t0:.0f}s', flush=True)
            if not (watch and running):
                break
            time.sleep(120)
    have = sum(done(SIM_GID_BASE[b] + i) for bag in SIM_SRCS for b, i, n, _ in episodes(bag))
    print(f'frames finished: {total} encoded this run, {have} episodes ready, {time.time() - t0:.0f}s', flush=True)


def lowdim():
    import pandas as pd
    states, actions, records, offset = [], [], [], 0
    for bag in SIM_SRCS:
        for b, i, n, x in sorted(episodes(bag), key=lambda e: e[1]):
            gid = SIM_GID_BASE[bag] + i
            df = pd.read_parquet(SIM_SRCS[bag] / f'data/chunk-{i // 1000:03d}/episode_{i:06d}.parquet')
            s = np.stack(df['observation.state'].values).astype(np.float32)
            a = np.stack(df['action'].values).astype(np.float32)
            assert len(s) == n and (df.frame_index.values == np.arange(n)).all(), (bag, i)
            assert np.isfinite(s).all() and np.isfinite(a).all(), (bag, i)
            assert x['info']['result']['success'] and x['task_name'] in PROMPTS, (bag, i)
            base_max = float(np.abs(a[:, ACTION_DIM:]).max())    # position-hold corrections only (no walking)
            assert base_max < 0.15, f'{bag} {i}: base command {base_max:.3f} in a no-nav episode'
            assert done(gid), f'frames missing for {bag} {i}'
            info = x['info']
            records.append(dict(episode_index=gid, domain='sim', source=f'sim_{bag}', bag=bag, lerobot_index=i,
                                seed=x['seed'], task_name=x['task_name'], prompt=PROMPTS[x['task_name']],
                                scene=(info.get('scene') or {}).get('scene'), bag_colour=info.get('bag_colour'), base_hold_cmd_max=round(base_max, 4),
                                length=n, start=offset))
            states.append(s[:, :ACTION_DIM]); actions.append(a[:, :ACTION_DIM]); offset += n
    rng = np.random.default_rng(SPLIT_SEED)
    for g in sorted({(r['task_name'], r['bag']) for r in records}):
        ids = [r['episode_index'] for r in records if (r['task_name'], r['bag']) == g]
        val = set(rng.choice(ids, VAL_PER_GROUP, replace=False).tolist())
        for r in records:
            if (r['task_name'], r['bag']) == g:
                r['split'] = 'val' if r['episode_index'] in val else 'train'
    np.savez(DATA / 'sim_lowdim.npz', state=np.concatenate(states), action=np.concatenate(actions))
    (DATA / 'sim_episodes.json').write_text(json.dumps(dict(sources={k: str(v) for k, v in SIM_SRCS.items()},
                                                            split_seed=SPLIT_SEED, val_per_group=VAL_PER_GROUP,
                                                            episodes=records), indent=1))
    by = {}
    for r in records:
        k = f"{r['task_name']}_{r['bag']}/{r['split']}"; by.setdefault(k, [0, 0]); by[k][0] += 1; by[k][1] += r['length']
    print(json.dumps({k: dict(episodes=v[0], frames=v[1]) for k, v in sorted(by.items())}, indent=1), flush=True)
    sc = {}
    for r in records:
        sc[r['scene']] = sc.get(r['scene'], 0) + 1
    print('scenes', json.dumps(dict(sorted(sc.items()))), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('stage', choices=['frames', 'lowdim'])
    p.add_argument('--workers', type=int, default=48); p.add_argument('--watch', action='store_true')
    a = p.parse_args()
    frames(a.workers, a.watch) if a.stage == 'frames' else lowdim()
