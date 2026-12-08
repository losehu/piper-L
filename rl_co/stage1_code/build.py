"""Merge the prepared real data and the prepared sim data into one dataset (real rows first, then sim).

dataset/lowdim.npz      state/action (N, 7)
dataset/episodes.json   one record per episode: episode_index (= frame file id), domain sim|real, split train|val,
                        task_name, prompt, start (row offset), length, source ...
Real frames are symlinked from the real fine-tune run (same preprocessing: head = cam2 rotated 90 deg clockwise,
lower = cam1, wrist = cam0, resize_with_pad 224, JPEG q95); real split is that run's split (60 val episodes).
"""
import json, os, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from common import DATA, CAMS, REAL_ROOT, REAL_GID_BASE, ACTION_DIM  # noqa: E402
from prompts import PROMPTS  # noqa: E402


def main():
    real = json.loads((REAL_ROOT / 'episodes.json').read_text())
    z = np.load(REAL_ROOT / 'lowdim.npz')
    states, actions, records = [z['state'].astype(np.float32)], [z['action'].astype(np.float32)], []
    assert states[0].shape[1] == ACTION_DIM
    for c in CAMS:
        (DATA / 'frames' / c).mkdir(parents=True, exist_ok=True)
    for r in real['episodes']:
        gid = REAL_GID_BASE + r['episode_index']
        assert r['prompt'] == PROMPTS[r['task_name']], 'real prompt differs from the shared prompt'
        for c in CAMS:
            for suf in ('.bin', '.idx.npy'):
                src = REAL_ROOT / 'frames' / c / f"episode_{r['episode_index']:06d}{suf}"
                dst = DATA / 'frames' / c / f'episode_{gid:06d}{suf}'
                assert src.exists(), src
                if not dst.is_symlink():
                    os.symlink(src, dst)
        records.append(dict(episode_index=gid, domain='real', source=r['source'], source_id=r['source_id'],
                            task_name=r['task_name'], prompt=r['prompt'], split=r['split'],
                            start=r['start'], length=r['length']))
    offset = len(states[0])
    sim_meta = DATA / 'sim_episodes.json'
    if sim_meta.exists():
        sm = json.loads(sim_meta.read_text()); sz = np.load(DATA / 'sim_lowdim.npz')
        states.append(sz['state']); actions.append(sz['action'])
        for r in sm['episodes']:
            records.append(dict(r, start=r['start'] + offset))
    else:
        print('WARNING: no sim data yet, real only', flush=True)
    state, action = np.concatenate(states), np.concatenate(actions)
    for r in records:
        assert r['start'] + r['length'] <= len(state)
    np.savez(DATA / 'lowdim.npz', state=state, action=action)
    meta = dict(real_source=str(REAL_ROOT), sim_source=str(sim_meta) if sim_meta.exists() else None,
                cameras={'head': 'sim head rot90 k=1 | real cam2 rot90 k=-1 (both upright)',
                         'lower': 'sim lower | real cam1 top_left', 'wrist': 'sim wrist | real cam0'},
                image_preprocess='resize_with_pad 224 (openpi_client), JPEG q95',
                state_names=['j1', 'j2', 'j3', 'j4', 'j5', 'j6', 'gripper_width'],
                action_names=['j1', 'j2', 'j3', 'j4', 'j5', 'j6', 'gripper_width'],
                prompts=PROMPTS, episodes=records)
    (DATA / 'episodes.json').write_text(json.dumps(meta, indent=1, ensure_ascii=False))
    by = {}
    for r in records:
        k = f"{r['domain']}/{r['split']}"; by.setdefault(k, [0, 0]); by[k][0] += 1; by[k][1] += r['length']
    print(json.dumps({k: dict(episodes=v[0], frames=v[1]) for k, v in sorted(by.items())}), flush=True)


if __name__ == '__main__':
    main()
