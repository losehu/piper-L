"""Frame-level dataset over the merged sim+real data; action chunks never cross episode ends (padded with the last action)."""
import bisect, json
import cv2
import numpy as np

from common import DATA, CAMS

# 'train_mix' (sim + real, 50/50 per batch) is MixDataset below. 'train_all' pools the two domains into one index
# space, so uniform sampling draws them at their natural frame ratio (co-training without re-weighting).
SPLITS = {'train_sim': ('train', {'sim'}), 'train_real': ('train', {'real'}), 'train_all': ('train', {'sim', 'real'}),
          'val': ('val', {'sim', 'real'}), 'val_sim': ('val', {'sim'}), 'val_real': ('val', {'real'})}


class X1wDataset:
    def __init__(self, split, horizon=50):
        part, domains = SPLITS[split]
        meta = json.loads((DATA / 'episodes.json').read_text())
        self.records = [r for r in meta['episodes'] if r['split'] == part and r['domain'] in domains]
        assert self.records, split
        z = np.load(DATA / 'lowdim.npz')
        self.state, self.action = z['state'], z['action']
        self.ends = np.cumsum([r['length'] for r in self.records]).tolist()
        self.horizon = horizon
        self._idx = {}

    def __len__(self):
        return self.ends[-1]

    def locate(self, index):
        k = bisect.bisect_right(self.ends, int(index))
        return self.records[k], int(index) - (self.ends[k - 1] if k else 0)

    def frame(self, r, i, cam):
        key = (r['episode_index'], cam)
        if key not in self._idx:
            if len(self._idx) > 4096:
                self._idx.clear()
            self._idx[key] = np.load(DATA / 'frames' / cam / f"episode_{r['episode_index']:06d}.idx.npy")
        off = self._idx[key]
        with open(DATA / 'frames' / cam / f"episode_{r['episode_index']:06d}.bin", 'rb') as f:
            f.seek(int(off[i])); buf = f.read(int(off[i + 1] - off[i]))
        bgr = cv2.imdecode(np.frombuffer(buf, np.uint8), cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError(f"corrupt jpeg ep{r['episode_index']} {cam} {i}")
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    def __getitem__(self, index):
        r, i = self.locate(index)
        g = r['start'] + i
        ids = r['start'] + np.minimum(np.arange(i, i + self.horizon), r['length'] - 1)
        out = {'state': self.state[g].copy(), 'actions': self.action[ids].copy(), 'prompt': r['prompt'],
               'head_is_upright': np.True_}
        for c in CAMS:
            out[c] = self.frame(r, i, c)
        return out


class MixDataset:
    """Sim + real co-training with a fixed share of real samples (default 50/50), independent of the frame counts.

    Index i < len(sim) -> sim frame i; the remaining n_real_slots indices -> real frame (i - len(sim)) % len(real),
    i.e. every real frame is repeated ~len(sim) / len(real) times. A uniform shuffle over this index space therefore
    gives each batch real_frac real samples on average, each domain sampled uniformly over its frames.
    """
    def __init__(self, horizon=50, real_frac=0.5):
        self.sim = X1wDataset('train_sim', horizon); self.real = X1wDataset('train_real', horizon)
        self.n_sim = len(self.sim); self.real_frac = real_frac
        self.n_real_slots = int(round(self.n_sim * real_frac / (1 - real_frac)))
        self.records = self.sim.records + self.real.records

    def __len__(self):
        return self.n_sim + self.n_real_slots

    def __getitem__(self, index):
        index = int(index)
        if index < self.n_sim:
            return self.sim[index]
        return self.real[(index - self.n_sim) % len(self.real)]


def make_dataset(name, horizon=50):
    return MixDataset(horizon) if name == 'train_mix' else X1wDataset(name, horizon)


def install():
    from openpi.training import data_loader
    original = data_loader.create_torch_dataset

    def create(data_config, action_horizon, model_config):
        prefix = 'local/x1w_'
        if (data_config.repo_id or '').startswith(prefix):
            return make_dataset(data_config.repo_id[len(prefix):], action_horizon)
        return original(data_config, action_horizon, model_config)
    data_loader.create_torch_dataset = create
