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

DSN = 'img'; res = []
for seed in range(2):
    for name, (I, G) in scen(seed).items():
        if name == 'same_kind_join': continue
        normalise(I + G, I); res.append(run(I, G, seed, 10, 400, 200, name)); json.dump(res, open(S + '/out/interp_img.json', 'w'))
