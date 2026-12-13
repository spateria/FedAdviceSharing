# Can a site's loss from a join be predicted BEFORE the join is trained? Predictors use only the deployed model M1.
import sys, json, time, glob, numpy as np
from scipy.stats import spearmanr
sys.path.insert(0, sys.argv[1]); from c24lib import *
S, DS = sys.argv[2], sys.argv[3]; LR = 0.05
if DS == 'c24':
    units = load(S); TH = .01
    def splits(seed):
        bd = sorted(units, key=lambda s: s.meta['date']); perm = np.random.default_rng(seed).permutation(len(units)); h = len(units) // 2
        return {'recording_date': (bd[:h], bd[h:]), 'random': ([units[i] for i in perm[:h]], [units[i] for i in perm[h:]]),
                'younger_join_older': ([s for s in units if s.meta['age'] in ('38-52', '53+')], [s for s in units if s.meta['age'] in ('18-29', '30-37')])}
else:
    B = {}
    for f in sorted(glob.glob(S + '/out/pad/*.npz')):
        d = np.load(f); B[f.split('/')[-1][:-4]] = {k: d[k] for k in d.files}
    cls = lambda b: 0 if b.startswith('K0') else 1 if b.startswith('KA') else 2
    H = sorted(b for b in B if b.startswith('K0')); A = sorted(b for b in B if b.startswith('KA')); I_ = sorted(b for b in B if b.startswith('KI'))
    groups = [[H[g]] + A[g::6] + I_[g::6] for g in range(6)]; conds = sorted(set(B[H[0]]['cond'])); TH = .01
    class U:
        norm = Site.norm
        def __init__(self, g, c):
            X = []; y = []; ms = []
            for b in groups[g]:
                k = B[b]['cond'] == c; X.append(B[b]['X'][k]); y += [cls(b)] * int(k.sum()); ms.append(B[b]['meas'][k])
            X = np.concatenate(X); y = np.array(y, np.int64); ms = np.concatenate(ms); tr = ms <= 14; te = ms >= 17
            self.raw = {'tr': (X[tr], y[tr]), 'va': (X[~tr & ~te], y[~tr & ~te]), 'te': (X[te], y[te])}; self.cond = c; self.g = g
    units = [U(g, c) for g in range(6) for c in conds]
    def splits(seed):
        perm = np.random.default_rng(seed).permutation(len(units)); h = len(units) // 2
        return {'random_half': ([units[i] for i in perm[:h]], [units[i] for i in perm[h:]]),
                '900rpm_joins': ([u for u in units if u.cond != 'N09_M07_F10'], [u for u in units if u.cond == 'N09_M07_F10']),
                'machines_join': ([u for u in units if u.g < 3], [u for u in units if u.g >= 3])}

ALPHAS = (0.0, 0.25, 0.5, 0.75)
def run(I, G, seed, m, R1, R2, name):
    p0 = init(np.random.default_rng(seed)); ratio = (len(I) + len(G)) / len(I)
    M1 = fed(p0, I, R1, 10 + seed, LR, m=m); nojA = fed(M1, I, R2, 20 + seed, LR / 2.5, m=m); nojB = fed(M1, I, R2, 21 + seed, LR / 2.5, m=m); join = fed(M1, I + G, int(R2 * ratio), 30 + seed, LR / 2.5, m=m)
    eA = errs(nojA, I); sig = max(float(np.sqrt(((errs(nojB, I) - eA) ** 2).mean())), 1e-9); gA = errs(nojA, G).mean(); gJ = errs(join, G).mean(); out = {}
    for a in ALPHAS:
        p = a * nojA + (1 - a) * join; d = errs(p, I) - eA
        out[a] = dict(rr=float((d > 2 * sig).mean()), gr=float((d < -2 * sig).mean()), mean=float(d.mean()), worst=float(d.max()), kept=float((gA - errs(p, G).mean()) / (gA - gJ + 1e-12)))
    print(DSN, seed, name, ' | '.join(f"a={a}: RR {o['rr']:.2f} GR {o['gr']:.2f} mean {o['mean']*100:+.2f}pt worst {o['worst']*100:+.1f}pt newcomer gain kept {o['kept']:.2f}" for a, o in out.items()), flush=True)
    return dict(seed=seed, split=name, res={str(a): o for a, o in out.items()})

DSN = DS; res = []
for seed in range(3):
    for name, (I, G) in splits(seed).items():
        normalise(units, I); res.append(run(I, G, seed, min(20 if DS == 'c24' else 8, len(I)), 600, 300, name)); json.dump(res, open(f'{S}/out/interp_{DS}.json', 'w'))
