# Labelled joining: does a per-site gradient guard beat the trade-off between newcomer gain and harm to existing sites?
# Arms: no join (x2), plain join, blend 0.5, stay-near-old-model penalty (two strengths, in the style of Gains),
# importance-mask freezing (a stand-in for mask-based protection), and the guard.
import sys, json, time, gzip, numpy as np, pandas as pd
S = sys.argv[1]; DS = sys.argv[2]; NSEED = int(sys.argv[3]); ONLY = sys.argv[4].split(',') if len(sys.argv) > 4 else None
full = open(S + '/code/u1.py').read(); head = full.split("if DS == 'c24':")[0]
if DS in ('c24', 'pad'):
    sys.argv = [sys.argv[0], S, DS]; exec(full.split("m = M(F, C); res = []")[0])
else:
    sys.argv = [sys.argv[0], S, DS]; exec(head)
    class U:
        def __init__(self, tr, te): self.raw = {'tr': tr, 'te': te}
    if DS == 'img':
        D = S + '/data/fmnist/'; rd = lambda f, o: np.frombuffer(gzip.open(D + f).read(), np.uint8, offset=o)
        X = np.concatenate([rd('train-images-idx3-ubyte.gz', 16), rd('t10k-images-idx3-ubyte.gz', 16)]).reshape(-1, 28, 28).astype(np.float32) / 255
        Y = np.concatenate([rd('train-labels-idx1-ubyte.gz', 8), rd('t10k-labels-idx1-ubyte.gz', 8)]).astype(np.int64)
        def make(rng, K, n, prior, alpha, rot=0):
            pools = [list(rng.permutation(np.where(Y == c)[0])) for c in range(10)]; out = []
            for k in range(K):
                cnt = rng.multinomial(n, rng.dirichlet(alpha * 10 * prior)); idx = []
                for c in range(10): idx += [pools[c].pop() for _ in range(min(cnt[c], len(pools[c])))]
                idx = rng.permutation(idx); x = X[idx]
                if rot: x = np.rot90(x, rot, axes=(1, 2)).copy()
                x = x.reshape(len(idx), -1); a = int(len(idx) * .75); out.append(U((x[:a], Y[idx][:a]), (x[a:], Y[idx][a:])))
            return out
        uni = np.ones(10) / 10; lo = np.array([.18] * 5 + [.02] * 5); hi = lo[::-1].copy()
        def splits(seed):
            r = np.random.default_rng(seed); o = {'different_classes_join': (make(r, 25, 600, lo, 0.5), make(r, 25, 600, hi, 0.5))}
            r = np.random.default_rng(seed); o['rotated_images_join'] = (make(r, 25, 600, uni, 0.5), make(r, 25, 600, uni, 0.5, rot=1)); return o
        F, C, THR, mm = 784, 10, .02, 10
    else:
        X = np.load(S + '/out/ptb_X.npy'); mt = pd.read_csv(S + '/out/ptb_meta.csv'); units = []
        for k, v in mt.groupby(['device', 'year']).indices.items():
            if len(v) >= 150:
                v = np.array(v); f = mt.strat_fold.values[v]; y = mt.y.values[v].astype(np.int64); u = U((X[v][f <= 6], y[f <= 6]), (X[v][f >= 7], y[f >= 7])); u.device = k[0]; units.append(u)
        NEW = ('CS100    3', 'AT-60    3')
        def splits(seed):
            perm = np.random.default_rng(seed).permutation(len(units)); h = len(units) // 2
            return {'two_new_devices_join': ([u for u in units if u.device not in NEW], [u for u in units if u.device in NEW]), 'random_half': ([units[i] for i in perm[:h]], [units[i] for i in perm[h:]])}
        F, C, THR, mm = X.shape[1], 2, .02, 10
m = M(F, C); res = []
def gsup(p, u, rng):
    n = len(u.ytr); i = rng.choice(n, min(n, 512), replace=False); Xb = u.Xtr[i]; P, Hd = m.probs(p, Xb); Gz = P.copy(); Gz[np.arange(len(i)), u.ytr[i]] -= 1; Gz /= len(i)
    g = np.zeros(m.NP, np.float32); a, b, _ = m.OFF['W2']; g[a:b] = (Hd.T @ Gz).ravel(); a, b, _ = m.OFF['b2']; g[a:b] = Gz.sum(0)
    dH = (Gz @ m.v(p, 'W2').T) * (Hd > 0); a, b, _ = m.OFF['W1']; g[a:b] = (Xb.T @ dH).ravel(); a, b, _ = m.OFF['b1']; g[a:b] = dH.sum(0); return g
def lsup(p, u, lr, rng, anchor=None, mu=0.0):
    p = p.copy(); n = len(u.Xtr)
    for _ in range(10):
        i = rng.integers(0, n, 64); Xb = u.Xtr[i]; P, Hd = m.probs(p, Xb); Gz = P.copy(); Gz[np.arange(64), u.ytr[i]] -= 1; Gz /= 64
        g = m.grad(p, Xb, Gz.astype(np.float32), Hd)
        if anchor is not None: g = g + mu * (p - anchor)
        p -= lr * g
    return p
def fedX(p, I, G, rounds, seed, lr0, k, variant='plain', M1=None, mu=0.0, keep=None):
    rng = np.random.default_rng(seed); allc = [(u, 0) for u in I] + [(u, 1) for u in G]; kept = []
    for r in range(rounds):
        lr = lr0 * 0.5 * (1 + np.cos(np.pi * r / rounds)); pI = []; pG = []
        for j in rng.choice(len(allc), min(k, len(allc)), replace=False):
            u, isg = allc[j]; q = lsup(p, u, lr, rng, M1 if (variant == 'anchor' and not isg) else None, mu); (pG if isg else pI).append(q)
        d = np.zeros_like(p)
        if pI: d += len(pI) * (np.mean(pI, 0) - p)
        if pG:
            dG = np.mean(pG, 0) - p
            if variant == 'mask': dG = dG * keep
            if variant == 'guard':
                Gm = np.stack([gsup(p, u, rng) for u in I]).astype(np.float64); A = Gm @ Gm.T; A += 1e-6 * np.trace(A) / len(A) * np.eye(len(A))
                n0 = np.linalg.norm(dG); dG = dG - (Gm.T @ np.linalg.solve(A, Gm @ dG)).astype(np.float32); kept.append(float(np.linalg.norm(dG) / (n0 + 1e-12)))
            d += len(pG) * dG
        p = p + d / (len(pI) + len(pG))
    return p, (float(np.mean(kept)) if kept else 1.0)
for seed in range(NSEED):
    for name, (I, G) in splits(seed).items():
        if ONLY and name not in ONLY: continue
        t0 = time.time(); normalise(I + G, I); p0 = m.init(np.random.default_rng(seed)); k = min(mm, len(I)); R = int(300 * (len(I) + len(G)) / len(I)); lr = 0.02
        M1, _ = fedX(p0, I, [], 600, 10 + seed, 0.05, k); rg = np.random.default_rng(seed)
        fis = np.mean([gsup(M1, u, rg) ** 2 for u in I], 0); keep = (fis <= np.median(fis)).astype(np.float32)
        A = {}
        A['nojA'], _ = fedX(M1, I, [], 300, 20 + seed, lr, k); A['nojB'], _ = fedX(M1, I, [], 300, 21 + seed, lr, k)
        A['plain'], _ = fedX(M1, I, G, R, 30 + seed, lr, k); A['blend'] = 0.5 * A['nojA'] + 0.5 * A['plain']
        A['penalty_weak'], _ = fedX(M1, I, G, R, 30 + seed, lr, k, 'anchor', M1, 0.1); A['penalty_strong'], _ = fedX(M1, I, G, R, 30 + seed, lr, k, 'anchor', M1, 1.0)
        A['mask'], _ = fedX(M1, I, G, R, 30 + seed, lr, k, 'mask', keep=keep); A['guard'], kp = fedX(M1, I, G, R, 30 + seed, lr, k, 'guard')
        e = {a: m.errs(p, I) for a, p in A.items()}; g0 = float(m.errs(M1, G).mean()); gn = {a: float(m.errs(p, G).mean()) for a, p in A.items()}
        row = dict(ds=DS, seed=seed, split=name, nI=len(I), nG=len(G), newc_before=g0, newc=gn, kept=kp,
                   worse={a: float(((e[a] - e['nojA']) > THR).mean()) for a in e if a != 'nojA'}, mean={a: float((e[a] - e['nojA']).mean()) for a in e if a != 'nojA'},
                   worst={a: float((e[a] - e['nojA']).max()) for a in e if a != 'nojA'})
        res.append(row); json.dump(res, open(S + f'/out/u3_{DS}.json', 'w'))
        print(f"seed {seed} {name} nI {len(I)} nG {len(G)} {time.time()-t0:.0f}s | newcomer err before {g0:.3f} | guard keeps {kp:.2f} of update", flush=True)
        den = g0 - gn['plain']
        for a in ['nojB', 'plain', 'blend', 'penalty_weak', 'penalty_strong', 'mask', 'guard']:
            print(f"   {a:15s} existing worse {row['worse'][a]:.2f} mean {row['mean'][a]*100:+.2f}pt worst {row['worst'][a]*100:+.1f}pt | newcomer err {gn[a]:.3f} gain kept {(g0-gn[a])/den if abs(den)>1e-6 else float('nan'):.2f}", flush=True)
