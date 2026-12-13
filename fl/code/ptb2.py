import sys, json, time, numpy as np, pandas as pd
sys.path.insert(0, sys.argv[1]); from c24lib import *
S = sys.argv[2]; X = np.load(S + '/out/ptb_X.npy'); m = pd.read_csv(S + '/out/ptb_meta.csv'); LR = 0.05
class U:
    def __init__(self, key, idx):
        self.pid = key; f = m.strat_fold.values[idx]; y = m.y.values[idx].astype(np.int64)
        self.raw = {'tr': (X[idx][f <= 6], y[f <= 6]), 'va': (X[idx][f <= 6][:1], y[f <= 6][:1]), 'te': (X[idx][f >= 7], y[f >= 7])}
        self.device = key[0]
    norm = Site.norm
units = [U(k, np.array(v)) for k, v in m.groupby(['device', 'year']).indices.items() if len(v) >= 150]
NEW = ('CS100    3', 'AT-60    3')
print('units', len(units), 'median test n', int(np.median([len(u.raw['te'][1]) for u in units])), flush=True)
def splits(seed):
    perm = np.random.default_rng(seed).permutation(len(units)); h = len(units) // 2
    return {'two_new_devices_join': ([u for u in units if u.device not in NEW], [u for u in units if u.device in NEW]),
            'random_half': ([units[i] for i in perm[:h]], [units[i] for i in perm[h:]])}
def st(d): return dict(mean=float(d.mean()), h2=float((d > .02).mean()), h5=float((d > .05).mean()), i2=float((d < -.02).mean()), worst=float(d.max()))
res = []
for seed in range(3):
    for name, (I, G) in splits(seed).items():
        normalise(units, I); p0 = init(np.random.default_rng(seed)); ratio = (len(I) + len(G)) / len(I); t = time.time()
        M1 = fed(p0, I, 600, 10 + seed, LR, m=10); nojA = fed(M1, I, 300, 20 + seed, LR / 2.5, m=10); nojB = fed(M1, I, 300, 21 + seed, LR / 2.5, m=10)
        joinA = fed(M1, I + G, int(300 * ratio), 30 + seed, LR / 2.5, m=10); joinB = fed(M1, I + G, int(300 * ratio), 31 + seed, LR / 2.5, m=10)
        e = {k: errs(v, I) for k, v in dict(M1=M1, nojA=nojA, nojB=nojB, joinA=joinA, joinB=joinB).items()}
        n = np.array([len(u.yte) for u in I]); dev = np.array([u.device for u in I])
        a = e['joinA'] - e['nojA']; b = e['joinB'] - e['nojA']; nz = e['nojB'] - e['nojA']
        bydev = {d: (float(np.average(a[dev == d], weights=n[dev == d])), float(np.average(nz[dev == d], weights=n[dev == d])), int(n[dev == d].sum())) for d in sorted(set(dev))}
        row = dict(seed=seed, split=name, nI=len(I), nG=len(G), inc={k: float(np.average(v, weights=n)) for k, v in e.items()},
                   new=dict(M1=float(errs(M1, G).mean()), join=float(errs(joinA, G).mean())), noise=st(nz), joinA=st(a), joinB=st(b), corr=float(np.corrcoef(a, b)[0, 1]), bydev=bydev, per_site={k: v.tolist() for k, v in e.items()})
        res.append(row); json.dump(res, open(S + '/out/ptb2.json', 'w'))
        print(f"seed {seed} {name} nI {len(I)} nG {len(G)} sec {time.time()-t:.0f}  corr between join runs {row['corr']:.2f}", flush=True)
        for k in ('noise', 'joinA', 'joinB'):
            s = row[k]; print(f"   {k:6s} mean {s['mean']*100:+.2f}pt  worse>2pt {s['h2']:.3f}  >5pt {s['h5']:.3f}  better>2pt {s['i2']:.3f}  worst {s['worst']*100:+.1f}pt", flush=True)
        print('   incumbent err', {k: round(v, 4) for k, v in row['inc'].items()}, '| newcomer err', {k: round(v, 4) for k, v in row['new'].items()}, flush=True)
        if name.startswith('two'): print('   by device (join change pt, noise pt, test n):', {d.strip(): (round(v[0] * 100, 2), round(v[1] * 100, 2), v[2]) for d, v in bydev.items()}, flush=True)
