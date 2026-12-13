# Stage A (private alignment by own normalisation) and Stage B (projection guard) tests.
import sys, json, time, numpy as np
S = sys.argv[1]; DS = sys.argv[2]; NSEED = int(sys.argv[3]); ONLY = sys.argv[4].split(',') if len(sys.argv) > 4 else None
src = open(S + '/code/u1.py').read().split("m = M(F, C); res = []")[0]
sys.argv = [sys.argv[0], S, DS]; exec(src)
m = M(F, C); res = []
def normalise_ps(us):
    for u in us:
        X = u.raw['tr'][0]; mu = X.mean(0); sd = X.std(0) + 1e-6
        for k, (Xk, yk) in u.raw.items(): setattr(u, 'X' + k, ((Xk - mu) / sd).astype(np.float32)); setattr(u, 'y' + k, yk)
def gsup(p, u, rng):
    n = len(u.yva); i = rng.choice(n, min(n, 512), replace=False); X = u.Xva[i]; P, Hd = m.probs(p, X); Gz = P.copy(); Gz[np.arange(len(i)), u.yva[i]] -= 1; Gz /= len(i)
    g = np.zeros(m.NP, np.float32); a, b, _ = m.OFF['W2']; g[a:b] = (Hd.T @ Gz).ravel(); a, b, _ = m.OFF['b2']; g[a:b] = Gz.sum(0)
    dH = (Gz @ m.v(p, 'W2').T) * (Hd > 0); a, b, _ = m.OFF['W1']; g[a:b] = (X.T @ dH).ravel(); a, b, _ = m.OFF['b1']; g[a:b] = dH.sum(0); return g
def fedP(p, I, G, rounds, seed, lr0, gmode, lam=0.0, mm=20, proj=True):
    rng = np.random.default_rng(seed); allc = [(u, 'sup', 0) for u in I] + [(u, gmode, 1) for u in G]; k = min(mm, len(allc)); kept = []
    for r in range(rounds):
        lr = lr0 * 0.5 * (1 + np.cos(np.pi * r / rounds)); pI = []; pG = []
        for j in rng.choice(len(allc), k, replace=False):
            u, md, isg = allc[j]; q, w = local(m, p, u, 10, lr, rng, md, p, lam); (pG if isg else pI).append(q)
        d = np.zeros_like(p)
        if pI: d += len(pI) * (np.mean(pI, 0) - p)
        if pG:
            dG = np.mean(pG, 0) - p
            if proj:
                Gm = np.stack([gsup(p, u, rng) for u in I]).astype(np.float64); A = Gm @ Gm.T; A += 1e-6 * np.trace(A) / len(A) * np.eye(len(A))
                n0 = np.linalg.norm(dG); dG = dG - (Gm.T @ np.linalg.solve(A, Gm @ dG)).astype(np.float32); kept.append(float(np.linalg.norm(dG) / (n0 + 1e-12)))
            d += len(pG) * dG
        p = p + d / (len(pI) + len(pG))
    return p, (float(np.mean(kept)) if kept else 1.0)
def st(d): return dict(mean=float(d.mean()), worse=float((d > THR).mean()), better=float((d < -THR).mean()), worst=float(d.max()))
for seed in range(NSEED):
    for name, (I, G) in splits(seed).items():
        if ONLY and name not in ONLY: continue
        t0 = time.time(); p0 = m.init(np.random.default_rng(seed)); ratio = (len(I) + len(G)) / len(I); k = min(mm, len(I)); R = int(300 * ratio)
        # ---- world 1: one normalisation for all (from existing sites)
        normalise(units, I); M1 = fed(m, p0, I, [], 600, 10 + seed, LR, 'sup', mm=k)
        newc_global = float(m.errs(M1, G).mean()); inc_global = float(m.errs(M1, I).mean())
        normalise_ps(G); newc_A1 = float(m.errs(M1, G).mean()); normalise(units, I)                  # Stage A, simplest: newcomer uses its own normalisation
        arms = dict(nojA=fed(m, M1, I, [], 300, 20 + seed, LR / 2.5, 'sup', mm=k), nojB=fed(m, M1, I, [], 300, 21 + seed, LR / 2.5, 'sup', mm=k),
                    entropy=fed(m, M1, I, G, R, 30 + seed, LR / 2.5, 'ent', mm=k))
        keep = {}
        arms['entropy_guard'], keep['entropy_guard'] = fedP(M1, I, G, R, 30 + seed, LR / 2.5, 'ent', mm=k)
        arms['pseudo_guard'], keep['pseudo_guard'] = fedP(M1, I, G, R, 30 + seed, LR / 2.5, 'pseudo', mm=k)
        e = {a: m.errs(p, I) for a, p in arms.items()}; gn = {a: float(m.errs(p, G).mean()) for a, p in arms.items()}
        row = dict(ds=DS, seed=seed, split=name, nI=len(I), nG=len(G), newc=dict(before=newc_global, own_norm=newc_A1, **gn), inc_global=inc_global,
                   stats={a: st(e[a] - e['nojA']) for a in e if a != 'nojA'}, kept=keep)
        # ---- world 2: every site uses its own normalisation (existing sites too)
        normalise_ps(units); M1p = fed(m, p0, I, [], 600, 10 + seed, LR, 'sup', mm=k)
        a2 = dict(nojA=fed(m, M1p, I, [], 300, 20 + seed, LR / 2.5, 'sup', mm=k), nojB=fed(m, M1p, I, [], 300, 21 + seed, LR / 2.5, 'sup', mm=k),
                  labelled=fed(m, M1p, I, G, R, 30 + seed, LR / 2.5, 'sup', mm=k))
        a2['entropy_guard'], kp = fedP(M1p, I, G, R, 30 + seed, LR / 2.5, 'ent', mm=k)
        e2 = {a: m.errs(p, I) for a, p in a2.items()}
        row['ps'] = dict(inc_M1=float(m.errs(M1p, I).mean()), newc=dict(before=float(m.errs(M1p, G).mean()), **{a: float(m.errs(p, G).mean()) for a, p in a2.items()}),
                         stats={a: st(e2[a] - e2['nojA']) for a in e2 if a != 'nojA'}, kept=kp)
        res.append(row); json.dump(res, open(S + f'/out/u2_{DS}.json', 'w'))
        print(f"seed {seed} {name} nI {len(I)} nG {len(G)} {time.time()-t0:.0f}s", flush=True)
        print(f"   STAGE A  newcomer err: shared norm {newc_global:.3f} | own norm, same model {newc_A1:.3f} | own norm everywhere {row['ps']['newc']['before']:.3f}   (existing sites err: shared norm {inc_global:.3f}, own norm {row['ps']['inc_M1']:.3f})", flush=True)
        for a, sx in row['stats'].items(): print(f"   {a:14s} existing: mean {sx['mean']*100:+.2f}pt worse {sx['worse']:.2f} worst {sx['worst']*100:+.1f}pt | newcomer err {gn[a]:.3f} | update kept {keep.get(a, 1.0):.2f}", flush=True)
        for a, sx in row['ps']['stats'].items(): print(f"   own-norm {a:13s} existing: mean {sx['mean']*100:+.2f}pt worse {sx['worse']:.2f} worst {sx['worst']*100:+.1f}pt | newcomer err {row['ps']['newc'][a]:.3f}", flush=True)
