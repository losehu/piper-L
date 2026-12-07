import json, numpy as np
R = '/data/nvme0/lingfang/x1w_sim2real_pi05_20261203/dataset/'
d = np.load(R + 'lowdim.npz'); m = json.load(open(R + 'episodes.json'))
s = d['state']; eps = m['episodes']
for dom in ('sim', 'real'):
    rows = np.concatenate([np.arange(e['start'], e['start'] + e['length']) for e in eps if e['domain'] == dom])
    first = np.array([e['start'] for e in eps if e['domain'] == dom])
    x = s[rows]
    print(dom, 'p05', np.round(np.percentile(x, 5, 0), 2).tolist())
    print(dom, 'p50', np.round(np.percentile(x, 50, 0), 2).tolist())
    print(dom, 'p95', np.round(np.percentile(x, 95, 0), 2).tolist())
    print(dom, 'start pose mean', np.round(s[first].mean(0), 3).tolist(), ' (deg j1..j6:', np.round(np.degrees(s[first].mean(0)[:6]), 1).tolist(), ')')
