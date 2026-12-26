import glob, numpy as np, pandas as pd
import os
F, HID, C = int(os.environ.get("NF", "24")), 128, int(os.environ.get("NC", "4"))
SIZES = [('W1', (F, HID)), ('b1', (HID,)), ('W2', (HID, C)), ('b2', (C,))]
OFF = {}; o = 0
for n, s in SIZES:
    k = int(np.prod(s)); OFF[n] = (o, o + k, s); o += k
NP = o
def view(p, n):
    a, b, s = OFF[n]; return p[a:b].reshape(s)
def init(rng):
    p = np.zeros(NP, np.float32)
    for n in ('W1', 'W2'):
        a, b, s = OFF[n]; p[a:b] = (rng.standard_normal(b - a) * np.sqrt(2.0 / s[0])).astype(np.float32)
    return p
class Site:
    def __init__(self, pid, X, y, t, meta, rng):
        blk = t // 30; ub = np.unique(blk); r = rng.random(len(ub))
        part = dict(zip(ub, np.where(r < .7, 0, np.where(r < .8, 1, 2)))); s = np.array([part[b] for b in blk])
        self.pid = pid; self.meta = meta
        self.raw = {k: (X[s == i], y[s == i].astype(np.int64)) for i, k in enumerate(('tr', 'va', 'te'))}
    def norm(self, mu, sd):
        for k, (X, y) in self.raw.items(): setattr(self, 'X' + k, ((X - mu) / sd).astype(np.float32)); setattr(self, 'y' + k, y)
def load(S):
    info = pd.read_csv(S + '/out/c24_sites.csv').set_index('pid'); sites = []
    for f in sorted(glob.glob(S + '/out/c24/*.npz')):
        d = np.load(f); pid = f[-8:-4]
        sites.append(Site(pid, d['X'], d['y'], d['t'], info.loc[pid].to_dict(), np.random.default_rng(int(pid[1:]))))
    return sites
def normalise(sites, ref):
    X = np.concatenate([s.raw['tr'][0] for s in ref]); mu = X.mean(0); sd = X.std(0) + 1e-6
    for s in sites: s.norm(mu, sd)
def logits(p, X):
    Hd = np.maximum(X @ view(p, 'W1') + view(p, 'b1'), 0); return Hd @ view(p, 'W2') + view(p, 'b2'), Hd
def grad(p, X, y):
    Z, Hd = logits(p, X); Z = Z - Z.max(1, keepdims=True); P = np.exp(Z); P /= P.sum(1, keepdims=True)
    P[np.arange(len(y)), y] -= 1; G = P / len(y); g = np.empty(NP, np.float32)
    a, b, _ = OFF['W2']; g[a:b] = (Hd.T @ G).ravel(); a, b, _ = OFF['b2']; g[a:b] = G.sum(0)
    dH = (G @ view(p, 'W2').T) * (Hd > 0)
    a, b, _ = OFF['W1']; g[a:b] = (X.T @ dH).ravel(); a, b, _ = OFF['b1']; g[a:b] = dH.sum(0)
    n = np.linalg.norm(g)
    if n > 5: g *= 5 / n
    return g
def local_train(p, s, steps, lr, rng, bs=64):
    p = p.copy(); n = len(s.ytr)
    for _ in range(steps):
        i = rng.integers(0, n, bs); p -= lr * grad(p, s.Xtr[i], s.ytr[i])
    return p
def fed(p, sites, rounds, seed, lr0, m=20, E=10):
    rng = np.random.default_rng(seed)
    for r in range(rounds):
        lr = lr0 * 0.5 * (1 + np.cos(np.pi * r / rounds))
        p = np.mean([local_train(p, sites[i], E, lr, rng) for i in rng.choice(len(sites), min(m, len(sites)), replace=False)], axis=0)
    return p
def pooled(p, sites, steps, seed, lr0, nc=8, per=64):
    rng = np.random.default_rng(seed); p = p.copy()
    for t in range(steps):
        lr = lr0 * 0.5 * (1 + np.cos(np.pi * t / steps)); X = []; Y = []
        for i in rng.choice(len(sites), nc, replace=False):
            j = rng.integers(0, len(sites[i].ytr), per); X.append(sites[i].Xtr[j]); Y.append(sites[i].ytr[j])
        p -= lr * grad(p, np.concatenate(X), np.concatenate(Y))
    return p
def err(p, s, which='te'):
    return float((logits(p, getattr(s, 'X' + which))[0].argmax(1) != getattr(s, 'y' + which)).mean())
def mf1(p, s):
    yh = logits(p, s.Xte)[0].argmax(1); y = s.yte; f = []
    for c in range(C):
        if (y == c).sum() == 0: continue
        tp = ((yh == c) & (y == c)).sum(); f.append(2 * tp / max((yh == c).sum() + (y == c).sum(), 1))
    return float(np.mean(f))
def errs(p, sites): return np.array([err(p, s) for s in sites])
def f1s(p, sites): return np.array([mf1(p, s) for s in sites])
