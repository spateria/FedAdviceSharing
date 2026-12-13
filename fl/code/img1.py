# Fashion-MNIST: does the joining effect appear on images, with the standard Dirichlet label-skew clients?
import sys, json, time, gzip, numpy as np
from scipy.stats import spearmanr
sys.path.insert(0, sys.argv[1]); from c24lib import *
S = sys.argv[2]; D = S + '/data/fmnist/'; LR = 0.05; TH = .02
rd = lambda f, o: np.frombuffer(gzip.open(D + f).read(), np.uint8, offset=o)
X = np.concatenate([rd('train-images-idx3-ubyte.gz', 16), rd('t10k-images-idx3-ubyte.gz', 16)]).reshape(-1, 28, 28).astype(np.float32) / 255
Y = np.concatenate([rd('train-labels-idx1-ubyte.gz', 8), rd('t10k-labels-idx1-ubyte.gz', 8)]).astype(np.int64)
class U:
    norm = Site.norm
    def __init__(self, x, y):
        n = len(y); a = int(n * .7); b = int(n * .8); x = x.reshape(n, -1)
        self.raw = {'tr': (x[:a], y[:a]), 'va': (x[a:b], y[a:b]), 'te': (x[b:], y[b:])}
def make(rng, K, n, prior, alpha, rot=0):
    pools = [list(rng.permutation(np.where(Y == c)[0])) for c in range(10)]; out = []
    for k in range(K):
        p = rng.dirichlet(alpha * 10 * prior); cnt = rng.multinomial(n, p); idx = []
        for c in range(10):
            take = min(cnt[c], len(pools[c])); idx += [pools[c].pop() for _ in range(take)]
        idx = rng.permutation(idx); x = X[idx]
        if rot: x = np.rot90(x, rot, axes=(1, 2)).copy()
        out.append(U(x, Y[idx]))
    return out
uni = np.ones(10) / 10; lo = np.array([.18] * 5 + [.02] * 5); hi = lo[::-1].copy()
def scen(seed):
    r = np.random.default_rng(seed)
    a = make(r, 50, 600, uni, 0.5); out = {'same_kind_join': (a[:25], a[25:])}
    r = np.random.default_rng(seed); out['different_classes_join'] = (make(r, 25, 600, lo, 0.5), make(r, 25, 600, hi, 0.5))
    r = np.random.default_rng(seed); out['rotated_images_join'] = (make(r, 25, 600, uni, 0.5), make(r, 25, 600, uni, 0.5, rot=1))
    return out
def loss(p, s):
    Z, _ = logits(p, s.Xte); Z = Z - Z.max(1, keepdims=True); return float(-(Z[np.arange(len(s.yte)), s.yte] - np.log(np.exp(Z).sum(1))).mean())
def auc(score, lab):
    if lab.sum() == 0 or lab.sum() == len(lab): return float('nan')
    r = np.argsort(np.argsort(score)) + 1; return float((r[lab].sum() - lab.sum() * (lab.sum() + 1) / 2) / (lab.sum() * (~lab).sum()))
res = []
for seed in range(3):
    for name, (I, G) in scen(seed).items():
        normalise(I + G, I); p0 = init(np.random.default_rng(seed)); t = time.time(); m = 10
        M1 = fed(p0, I, 400, 10 + seed, LR, m=m); nojA = fed(M1, I, 200, 20 + seed, LR / 2.5, m=m); nojB = fed(M1, I, 200, 21 + seed, LR / 2.5, m=m)
        joinA = fed(M1, I + G, 400, 30 + seed, LR / 2.5, m=m); joinB = fed(M1, I + G, 400, 31 + seed, LR / 2.5, m=m)
        e = {k: errs(v, I) for k, v in dict(M1=M1, nojA=nojA, nojB=nojB, joinA=joinA, joinB=joinB).items()}
        a = e['joinA'] - e['nojA']; b = e['joinB'] - e['nojA']; nz = e['nojB'] - e['nojA']
        g = np.array([grad(nojA, s.Xte, s.yte) for s in I]); lin = g @ (joinA - nojA); dl = np.array([loss(joinA, s) - loss(nojA, s) for s in I])
        probe = fed(M1, G, 30, 70 + seed, LR / 2.5, m=m); pv = np.array([err(probe, s, 'va') - err(M1, s, 'va') for s in I])
        nM1 = float(errs(M1, G).mean()); nJ = float(errs(joinA, G).mean())
        row = dict(seed=seed, split=name, harmed=float(((a > TH).mean() + (b > TH).mean()) / 2), noise=float((nz > TH).mean()), mean=float((a.mean() + b.mean()) / 2), worst=float(max(a.max(), b.max())),
                   improved=float((a < -TH).mean()), corr=float(np.corrcoef(a, b)[0, 1]), inc_M1=float(e['M1'].mean()), new_M1=nM1, new_join=nJ, gain=(nM1 - nJ) / nM1,
                   rho_formula_loss=float(spearmanr(lin, dl)[0]), rho_formula_err=float(spearmanr(lin, a)[0]), preview_auc=auc(pv, a > TH), preview_rho=float(spearmanr(pv, a)[0]))
        res.append(row); json.dump(res, open(S + '/out/img1.json', 'w'))
        print(seed, name, 'sec %.0f' % (time.time() - t), ' '.join(f"{k}:{v:+.3f}" for k, v in row.items() if k not in ('seed', 'split')), flush=True)
print('MEAN')
for sp in dict.fromkeys(r['split'] for r in res):
    R = [r for r in res if r['split'] == sp]; print(' ', sp, {k: round(float(np.nanmean([r[k] for r in R])), 3) for k in R[0] if k not in ('seed', 'split')})
