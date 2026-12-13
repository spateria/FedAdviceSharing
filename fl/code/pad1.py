import sys, json, time, glob, numpy as np
sys.path.insert(0, sys.argv[1]); from c24lib import *
S = sys.argv[2]; LR = 0.05
B = {}
for f in sorted(glob.glob(S + '/out/pad/*.npz')):
    d = np.load(f); B[f.split('/')[-1][:-4]] = {k: d[k] for k in d.files}
cls = lambda b: 0 if b.startswith('K0') else 1 if b.startswith('KA') else 2           # healthy, outer ring, inner ring; combined-damage bearings (KB) left out
H = sorted(b for b in B if b.startswith('K0')); A = sorted(b for b in B if b.startswith('KA')); I_ = sorted(b for b in B if b.startswith('KI'))
groups = [[H[g]] + A[g::6] + I_[g::6] for g in range(6)]                               # six machines, each with its own bearings
conds = sorted(set(B[H[0]]['cond'])); print('conditions', conds, 'mean speed', {c: round(float(B[H[0]]['speed'][B[H[0]]['cond'] == c].mean())) for c in conds}); print('groups', groups)
class U:
    norm = Site.norm
    def __init__(self, g, c):
        X = []; y = []; ms = []
        for b in groups[g]:
            k = B[b]['cond'] == c; X.append(B[b]['X'][k]); y += [cls(b)] * int(k.sum()); ms.append(B[b]['meas'][k])
        X = np.concatenate(X); y = np.array(y, np.int64); ms = np.concatenate(ms); tr = ms <= 14; te = ms >= 17
        self.raw = {'tr': (X[tr], y[tr]), 'va': (X[~tr & ~te], y[~tr & ~te]), 'te': (X[te], y[te])}; self.pid = (g, c); self.cond = c; self.g = g
units = [U(g, c) for g in range(6) for c in conds]
print('sites', len(units), 'features', units[0].raw['tr'][0].shape[1], 'median test n', int(np.median([len(u.raw['te'][1]) for u in units])), flush=True)
def splits(seed):
    perm = np.random.default_rng(seed).permutation(len(units)); h = len(units) // 2; out = {'random_half': ([units[i] for i in perm[:h]], [units[i] for i in perm[h:]])}
    for c in conds: out['condition_joins:' + c] = ([u for u in units if u.cond != c], [u for u in units if u.cond == c])
    out['machines_join'] = ([u for u in units if u.g < 3], [u for u in units if u.g >= 3])
    return out
def st(d): return dict(mean=float(d.mean()), h1=float((d > .01).mean()), h2=float((d > .02).mean()), i1=float((d < -.01).mean()), worst=float(d.max()))
res = []
for seed in range(3):
    for name, (I, G) in splits(seed).items():
        normalise(units, I); p0 = init(np.random.default_rng(seed)); ratio = (len(I) + len(G)) / len(I); t = time.time(); m = min(8, len(I))
        M1 = fed(p0, I, 600, 10 + seed, LR, m=m); nojA = fed(M1, I, 300, 20 + seed, LR / 2.5, m=m); nojB = fed(M1, I, 300, 21 + seed, LR / 2.5, m=m)
        joinA = fed(M1, I + G, int(300 * ratio), 30 + seed, LR / 2.5, m=m); joinB = fed(M1, I + G, int(300 * ratio), 31 + seed, LR / 2.5, m=m)
        e = {k: errs(v, I) for k, v in dict(M1=M1, nojA=nojA, nojB=nojB, joinA=joinA, joinB=joinB).items()}
        a = e['joinA'] - e['nojA']; b = e['joinB'] - e['nojA']; nz = e['nojB'] - e['nojA']
        row = dict(seed=seed, split=name, nI=len(I), nG=len(G), inc={k: float(v.mean()) for k, v in e.items()}, new=dict(M1=float(errs(M1, G).mean()), join=float(errs(joinA, G).mean())),
                   noise=st(nz), joinA=st(a), joinB=st(b), corr=float(np.corrcoef(a, b)[0, 1]), per_site=dict(a=a.tolist(), cond=[u.cond for u in I]))
        res.append(row); json.dump(res, open(S + '/out/pad1.json', 'w'))
        print(f"seed {seed} {name} nI {len(I)} nG {len(G)} sec {time.time()-t:.0f} corr {row['corr']:.2f} | noise >1pt {row['noise']['h1']:.3f} | join mean {row['joinA']['mean']*100:+.2f}pt >1pt {row['joinA']['h1']:.3f}/{row['joinB']['h1']:.3f} >2pt {row['joinA']['h2']:.3f} better>1pt {row['joinA']['i1']:.3f} worst {row['joinA']['worst']*100:+.1f}pt | inc err M1 {row['inc']['M1']:.4f} noj {row['inc']['nojA']:.4f} join {row['inc']['joinA']:.4f} | new err M1 {row['new']['M1']:.4f} join {row['new']['join']:.4f}", flush=True)
