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
def fullgrad(p, s, rng, n=3000):
    i = rng.choice(len(s.ytr), min(n, len(s.ytr)), replace=False); return grad(p, s.Xtr[i], s.ytr[i])
def auc(score, lab):
    if lab.sum() == 0 or lab.sum() == len(lab): return float('nan')
    r = np.argsort(np.argsort(score)) + 1; return float((r[lab].sum() - lab.sum() * (lab.sum() + 1) / 2) / (lab.sum() * (~lab).sum()))
res = []
for seed in range(3):
    for name, (I, G) in splits(seed).items():
        normalise(units, I); p0 = init(np.random.default_rng(seed)); ratio = (len(I) + len(G)) / len(I); m = min(20 if DS == 'c24' else 8, len(I)); rng = np.random.default_rng(900 + seed)
        M1 = fed(p0, I, 600, 10 + seed, LR, m=m); noj = fed(M1, I, 300, 20 + seed, LR / 2.5, m=m); join = fed(M1, I + G, int(300 * ratio), 30 + seed, LR / 2.5, m=m)
        d = errs(join, I) - errs(noj, I)                                       # truth: change on test data caused by the join
        gi = np.array([fullgrad(M1, s, rng) for s in I]); gn = np.mean([fullgrad(M1, s, rng) for s in G], axis=0)
        P = {}
        P['gradient_conflict'] = -(gi @ gn) / (np.linalg.norm(gi, axis=1) * np.linalg.norm(gn) + 1e-12)   # label-using, no training
        probe = fed(M1, G, 30, 70 + seed, LR / 2.5, m=min(m, len(G)))                                    # 30 rounds on newcomers only
        P['probe_val_change'] = np.array([err(probe, s, 'va') - err(M1, s, 'va') for s in I])              # uses each site's small validation split
        mu_n = np.mean([s.Xtr.mean(0) for s in G], axis=0); P['feature_distance'] = np.array([np.linalg.norm(s.Xtr.mean(0) - mu_n) for s in I])   # label-free
        P['error_before_join'] = np.array([err(M1, s, 'va') for s in I])
        P['disagreement_after_probe'] = np.array([(logits(probe, s.Xva)[0].argmax(1) != logits(M1, s.Xva)[0].argmax(1)).mean() for s in I])   # label-free
        row = dict(seed=seed, split=name, nI=len(I), harmed=float((d > TH).mean()), pred={k: dict(spearman=float(spearmanr(v, d)[0]), auc=auc(v, d > TH)) for k, v in P.items()})
        res.append(row); json.dump(res, open(f'{S}/out/pred_{DS}.json', 'w'))
        print(DS, seed, name, 'nI', len(I), 'harmed share %.3f' % row['harmed'], ' | '.join(f"{k}: rho {v['spearman']:+.2f} auc {v['auc']:.2f}" for k, v in row['pred'].items()), flush=True)
print('MEAN over runs')
for k in res[0]['pred']: print('  %-26s spearman %+.2f  auc %.2f' % (k, np.mean([r['pred'][k]['spearman'] for r in res]), np.nanmean([r['pred'][k]['auc'] for r in res])))
