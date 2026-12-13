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
def gtest(p, s): return grad(p, s.Xte, s.yte)
def loss(p, s):
    Z, _ = logits(p, s.Xte); Z = Z - Z.max(1, keepdims=True); return float(-(Z[np.arange(len(s.yte)), s.yte] - np.log(np.exp(Z).sum(1))).mean())
a1, b1_, _ = OFF['W1']; a2, b2_, _ = OFF['b1']; rep = np.zeros(NP, bool); rep[a1:b1_] = True; rep[a2:b2_] = True
res = []
for seed in range(2):
    for name, (I, G) in splits(seed).items():
        normalise(units, I); p0 = init(np.random.default_rng(seed)); ratio = (len(I) + len(G)) / len(I); m = min(20 if DS == 'c24' else 8, len(I))
        M1 = fed(p0, I, 600, 10 + seed, LR, m=m); noj = fed(M1, I, 300, 20 + seed, LR / 2.5, m=m); join = fed(M1, I + G, int(300 * ratio), 30 + seed, LR / 2.5, m=m)
        dth = join - noj; derr = errs(join, I) - errs(noj, I); dloss = np.array([loss(join, s) - loss(noj, s) for s in I])
        g = np.array([gtest(noj, s) for s in I]); lin = g @ dth; lin_rep = g[:, rep] @ dth[rep]; lin_head = g[:, ~rep] @ dth[~rep]
        row = dict(seed=seed, split=name, move=float(np.linalg.norm(dth) / np.linalg.norm(noj)), rep_share_of_move=float((dth[rep] ** 2).sum() / (dth ** 2).sum()),
                   rho_lin_loss=float(spearmanr(lin, dloss)[0]), rho_lin_err=float(spearmanr(lin, derr)[0]), rho_rep_err=float(spearmanr(lin_rep, derr)[0]), rho_head_err=float(spearmanr(lin_head, derr)[0]),
                   mean_lin_rep=float(lin_rep.mean()), mean_lin_head=float(lin_head.mean()), harmed=float((derr > TH).mean()))
        res.append(row); json.dump(res, open(f'{S}/out/why2_{DS}.json', 'w'))
        print(DS, seed, name, ' '.join(f"{k}:{v:+.3f}" for k, v in row.items() if k not in ('seed', 'split')), flush=True)
print('MEAN', {k: round(float(np.mean([r[k] for r in res])), 3) for k in res[0] if k not in ('seed', 'split')})
