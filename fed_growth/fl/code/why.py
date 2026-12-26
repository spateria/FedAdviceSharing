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

from scipy.stats import spearmanr
def fullgrad(p, s, rng, n=3000):
    i = rng.choice(len(s.ytr), min(n, len(s.ytr)), replace=False); return grad(p, s.Xtr[i], s.ytr[i])
def labdist(ss):
    c = np.zeros(C)
    for s in ss: c += np.bincount(s.ytr, minlength=C)
    return c / c.sum()
def bias_refit(p, s, steps=200, lr=0.5):
    p = p.copy(); a, b, _ = OFF['b2']; X, y = s.Xva, s.yva
    if len(y) < 5: return p
    for _ in range(steps):
        Z, _h = logits(p, X); Z = Z - Z.max(1, keepdims=True); P = np.exp(Z); P /= P.sum(1, keepdims=True); P[np.arange(len(y)), y] -= 1
        p[a:b] -= lr * P.mean(0)
    return p
res = []
for seed in range(3):
    for name, (I, G) in splits(seed).items():
        normalise(units, I); p0 = init(np.random.default_rng(seed)); ratio = (len(I) + len(G)) / len(I); m = min(20 if DS == 'c24' else 8, len(I)); rng = np.random.default_rng(900 + seed)
        M1 = fed(p0, I, 600, 10 + seed, LR, m=m); noj = fed(M1, I, 300, 20 + seed, LR / 2.5, m=m); nojB = fed(M1, I, 300, 21 + seed, LR / 2.5, m=m); join = fed(M1, I + G, int(300 * ratio), 30 + seed, LR / 2.5, m=m)
        d = errs(join, I) - errs(noj, I); dn = errs(nojB, I) - errs(noj, I)
        dbias = np.array([err(bias_refit(join, s), s) - err(bias_refit(noj, s), s) for s in I]); dnb = np.array([err(bias_refit(nojB, s), s) - err(bias_refit(noj, s), s) for s in I])
        gi = np.array([fullgrad(M1, s, rng) for s in I]); gn = np.mean([fullgrad(M1, s, rng) for s in G], axis=0)
        ln, li = labdist(G), labdist(I); mu_i = np.mean([s.Xtr.mean(0) for s in I], axis=0); mu_n = np.mean([s.Xtr.mean(0) for s in G], axis=0)
        P = {'label_mix_vs_newcomers': np.array([0.5 * np.abs(labdist([s]) - ln).sum() for s in I]),
             'label_mix_vs_incumbents': np.array([0.5 * np.abs(labdist([s]) - li).sum() for s in I]),
             'features_vs_incumbents': np.array([np.linalg.norm(s.Xtr.mean(0) - mu_i) for s in I]),
             'features_vs_newcomers': np.array([np.linalg.norm(s.Xtr.mean(0) - mu_n) for s in I]),
             'tension_with_federation': np.linalg.norm(gi, axis=1),
             'gain_from_own_model': np.array([err(M1, s, 'va') - err(local_train(M1, s, 100, LR / 5, np.random.default_rng(1)), s, 'va') for s in I]),
             'gradient_conflict': -(gi @ gn) / (np.linalg.norm(gi, axis=1) * np.linalg.norm(gn) + 1e-12),
             'error_before_join': errs(M1, I),
             'predictions_changed_by_join': np.array([(logits(join, s.Xte)[0].argmax(1) != logits(noj, s.Xte)[0].argmax(1)).mean() for s in I])}
        row = dict(seed=seed, split=name, nI=len(I), harmed=float((d > TH).mean()), noise=float((dn > TH).mean()), harmed_after_bias=float((dbias > TH).mean()), noise_after_bias=float((dnb > TH).mean()),
                   mean=float(d.mean()), mean_after_bias=float(dbias.mean()), improved=float((d < -TH).mean()), improved_after_bias=float((dbias < -TH).mean()),
                   label_shift=float(0.5 * np.abs(ln - li).sum()), rho={k: float(spearmanr(v, d)[0]) for k, v in P.items()}, corr_d_dbias=float(np.corrcoef(d, dbias)[0, 1]))
        res.append(row); json.dump(res, open(f'{S}/out/why_{DS}.json', 'w'))
        print(DS, seed, name, 'harmed %.3f (noise %.3f) -> after per-site bias refit %.3f (noise %.3f) | label shift of group %.3f |' % (row['harmed'], row['noise'], row['harmed_after_bias'], row['noise_after_bias'], row['label_shift']), ' '.join(f"{k}:{v:+.2f}" for k, v in row['rho'].items()), flush=True)
print('MEAN rho'); [print('  %-30s %+.2f' % (k, np.mean([r['rho'][k] for r in res]))) for k in res[0]['rho']]
print('harmed %.3f noise %.3f | after bias refit %.3f noise %.3f' % tuple(np.mean([r[k] for r in res]) for k in ('harmed', 'noise', 'harmed_after_bias', 'noise_after_bias')))
