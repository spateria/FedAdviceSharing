# Adversarial newcomers. Attacks: flipped labels; reversed and scaled updates; large random updates.
# Defences: none, blend, stay-near-old penalty, coordinate median, guard, guard with a size limit.
import sys, json, time, numpy as np
S = sys.argv[1]; DS = sys.argv[2]; NSEED = int(sys.argv[3])
exec(open(S + '/code/u3.py').read().split("for seed in range(NSEED):")[0])
def lflip(p, u, lr, rng):
    p = p.copy(); n = len(u.Xtr)
    for _ in range(10):
        i = rng.integers(0, n, 64); Xb = u.Xtr[i]; P, Hd = m.probs(p, Xb); Gz = P.copy(); Gz[np.arange(64), (u.ytr[i] + 1) % m.C] -= 1; Gz /= 64
        p -= lr * m.grad(p, Xb, Gz.astype(np.float32), Hd)
    return p
def fedA(p, I, G, rounds, seed, lr0, k, attack, defence, M1=None):
    rng = np.random.default_rng(seed); allc = [(u, 0) for u in I] + [(u, 1) for u in G]; Gm = None
    for r in range(rounds):
        lr = lr0 * 0.5 * (1 + np.cos(np.pi * r / rounds)); pI = []; pG = []
        for j in rng.choice(len(allc), min(k, len(allc)), replace=False):
            u, isg = allc[j]
            if not isg: pI.append(lsup(p, u, lr, rng, M1 if defence == 'penalty' else None, 0.1))
            else:
                if attack == 'flip': q = lflip(p, u, lr, rng)
                else:
                    q = lsup(p, u, lr, rng); d = q - p
                    if attack == 'reverse': q = p - 3 * d
                    else:
                        z = rng.standard_normal(len(p)).astype(np.float32); q = p + 10 * np.linalg.norm(d) * z / np.linalg.norm(z)
                pG.append(q)
        if defence == 'median' and (pI or pG): p = np.median(np.array(pI + pG), 0); continue
        d = np.zeros_like(p)
        if pI: d += len(pI) * (np.mean(pI, 0) - p)
        if pG:
            if defence == 'guard_clip' and pI:
                lim = np.median([np.linalg.norm(q - p) for q in pI]); pG = [p + (q - p) * min(1.0, lim / (np.linalg.norm(q - p) + 1e-12)) for q in pG]
            dG = np.mean(pG, 0) - p
            if defence in ('guard', 'guard_clip'):
                if Gm is None or r % 5 == 0:
                    Gm = np.stack([gsup(p, u, rng) for u in I]).astype(np.float64); A = Gm @ Gm.T; A += 1e-6 * np.trace(A) / len(A) * np.eye(len(A)); Ai = np.linalg.inv(A)
                dG = dG - (Gm.T @ (Ai @ (Gm @ dG))).astype(np.float32)
            d += len(pG) * dG
        p = p + d / (len(pI) + len(pG))
    return p
res = []
for seed in range(NSEED):
    sp = splits(seed); name = 'random_half' if DS == 'pad' else 'random'; I, G = sp[name]; G = G[:max(2, len(I) // 4)]
    t0 = time.time(); normalise(I + G, I); p0 = m.init(np.random.default_rng(seed)); k = min(mm, len(I)); R = int(300 * (len(I) + len(G)) / len(I)); lr = 0.02
    M1, _ = fedX(p0, I, [], 600, 10 + seed, 0.05, k); nojA, _ = fedX(M1, I, [], 300, 20 + seed, lr, k); nojB, _ = fedX(M1, I, [], 300, 21 + seed, lr, k)
    eA = m.errs(nojA, I); row = dict(ds=DS, seed=seed, nI=len(I), nG=len(G), noise=float(((m.errs(nojB, I) - eA) > THR).mean()), arms={})
    print(f"seed {seed} existing {len(I)} adversarial newcomers {len(G)} | noise {row['noise']:.2f} | existing err {eA.mean():.3f}", flush=True)
    for attack in ['flip', 'reverse', 'noise']:
        plain = fedA(M1, I, G, R, 30 + seed, lr, k, attack, 'none'); arms = {'none': plain, 'blend': 0.5 * nojA + 0.5 * plain}
        for df in ['penalty', 'median', 'guard', 'guard_clip']: arms[df] = fedA(M1, I, G, R, 30 + seed, lr, k, attack, df, M1)
        for a, p in arms.items():
            d = m.errs(p, I) - eA; row['arms'][f'{attack}|{a}'] = dict(worse=float((d > THR).mean()), mean=float(d.mean()), worst=float(d.max()))
        print(f"  attack {attack:8s} " + ' | '.join(f"{a} {row['arms'][attack+'|'+a]['worse']:.2f} ({row['arms'][attack+'|'+a]['mean']*100:+.1f}pt)" for a in arms) + f" [{time.time()-t0:.0f}s]", flush=True)
    res.append(row); json.dump(res, open(S + f'/out/u4_{DS}.json', 'w'))
