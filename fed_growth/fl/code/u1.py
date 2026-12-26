# Unlabelled clients join a labelled federation. Arms: no-join (twice), labelled join, pseudo-label join (twice),
# entropy-minimisation join, entropy + confidence gate + proximal pull, and (wearables) self-prediction join.
import sys, json, time, glob, numpy as np, pandas as pd
S = sys.argv[1]; DS = sys.argv[2]; HID = 128; LR = 0.05; LAM = 0.5
class M:
    def __init__(s, F, C):
        s.F, s.C = F, C; s.OFF = {}; o = 0
        for n, sh in [('W1', (F, HID)), ('b1', (HID,)), ('W2', (HID, C)), ('b2', (C,)), ('W3', (HID, F)), ('b3', (F,))]:
            k = int(np.prod(sh)); s.OFF[n] = (o, o + k, sh); o += k
        s.NP = o
    def v(s, p, n): a, b, sh = s.OFF[n]; return p[a:b].reshape(sh)
    def init(s, rng):
        p = np.zeros(s.NP, np.float32)
        for n in ('W1', 'W2', 'W3'):
            a, b, sh = s.OFF[n]; p[a:b] = (rng.standard_normal(b - a) * np.sqrt(2.0 / sh[0])).astype(np.float32)
        return p
    def fwd(s, p, X):
        Hd = np.maximum(X @ s.v(p, 'W1') + s.v(p, 'b1'), 0); return Hd @ s.v(p, 'W2') + s.v(p, 'b2'), Hd
    def probs(s, p, X):
        Z, Hd = s.fwd(p, X); Z = Z - Z.max(1, keepdims=True); P = np.exp(Z); P /= P.sum(1, keepdims=True); return P, Hd
    def grad(s, p, X, Gz, Hd, Xn=None, mk=None, lam=0.0):
        g = np.zeros(s.NP, np.float32)
        a, b, _ = s.OFF['W2']; g[a:b] = (Hd.T @ Gz).ravel(); a, b, _ = s.OFF['b2']; g[a:b] = Gz.sum(0)
        dH = Gz @ s.v(p, 'W2').T
        if lam > 0:
            R = (Hd @ s.v(p, 'W3') + s.v(p, 'b3') - Xn) * mk[:, None]; Gr = (lam * 2 * R / (len(X) * s.F)).astype(np.float32)
            a, b, _ = s.OFF['W3']; g[a:b] = (Hd.T @ Gr).ravel(); a, b, _ = s.OFF['b3']; g[a:b] = Gr.sum(0); dH = dH + Gr @ s.v(p, 'W3').T
        dH = dH * (Hd > 0); a, b, _ = s.OFF['W1']; g[a:b] = (X.T @ dH).ravel(); a, b, _ = s.OFF['b1']; g[a:b] = dH.sum(0)
        n = np.linalg.norm(g)
        if n > 5: g *= 5 / n
        return g
    def err(s, p, u): return float((s.fwd(p, u.Xte)[0].argmax(1) != u.yte).mean())
    def errs(s, p, us): return np.array([s.err(p, u) for u in us])
def local(m, p, u, steps, lr, rng, mode, pg, lam, bs=64):
    """mode: sup | pseudo | ent | entprox | sp (self-prediction only). Returns new params and mean confidence weight."""
    p = p.copy(); n = len(u.Xtr); w = 1.0; ents = []
    for _ in range(steps):
        i = rng.integers(0, n, bs); X = u.Xtr[i]; P, Hd = m.probs(p, X); Gz = np.zeros_like(P)
        if mode == 'sup':
            Gz = P.copy(); Gz[np.arange(bs), u.ytr[i]] -= 1; Gz /= bs
        elif mode == 'pseudo':
            Pt, _ = m.probs(pg, X); yh = Pt.argmax(1); keep = (Pt.max(1) > 0.7).astype(np.float32)
            Gz = P.copy(); Gz[np.arange(bs), yh] -= 1; Gz = Gz * keep[:, None] / bs
        elif mode in ('ent', 'entprox'):
            lp = np.log(P + 1e-8); Hh = -(P * lp).sum(1, keepdims=True); Gz = -P * (lp + Hh) / bs; ents.append(float(Hh.mean()))
        use_sp = lam > 0 and hasattr(u, 'nx')
        g = m.grad(p, X, Gz.astype(np.float32), Hd, u.Xtr[u.nx[i]] if use_sp else None, u.mk[i] if use_sp else None, lam if use_sp else 0.0)
        if mode == 'entprox': g = g + 0.1 * (p - pg)
        p -= lr * g
    if mode == 'entprox': w = max(0.0, 1 - np.mean(ents) / np.log(m.C))
    return p, w
def fed(m, p, I, G, rounds, seed, lr0, gmode, lam=0.0, mm=20):
    rng = np.random.default_rng(seed); allc = [(u, 'sup') for u in I] + [(u, gmode) for u in G]; k = min(mm, len(allc))
    for r in range(rounds):
        lr = lr0 * 0.5 * (1 + np.cos(np.pi * r / rounds)); ps = []; ws = []
        for j in rng.choice(len(allc), k, replace=False):
            u, md = allc[j]; q, w = local(m, p, u, 10, lr, rng, md, p, lam); ps.append(q); ws.append(w)
        ws = np.array(ws, np.float32)
        if ws.sum() > 0: p = (np.array(ps) * ws[:, None]).sum(0) / ws.sum()
    return p
def normalise(us, ref):
    X = np.concatenate([u.raw['tr'][0] for u in ref]); mu = X.mean(0); sd = X.std(0) + 1e-6
    for u in us:
        for k, (Xk, yk) in u.raw.items(): setattr(u, 'X' + k, ((Xk - mu) / sd).astype(np.float32)); setattr(u, 'y' + k, yk)
if DS == 'c24':
    info = pd.read_csv(S + '/out/c24_sites.csv').set_index('pid'); units = []
    class Site: pass
    for f in sorted(glob.glob(S + '/out/c24/*.npz')):
        d = np.load(f); pid = f[-8:-4]; rng = np.random.default_rng(int(pid[1:])); X, y, t = d['X'], d['y'], d['t']
        blk = t // 30; ub = np.unique(blk); r = rng.random(len(ub)); part = dict(zip(ub, np.where(r < .7, 0, np.where(r < .8, 1, 2)))); s = np.array([part[b] for b in blk])
        u = Site(); u.pid = pid; u.meta = info.loc[pid].to_dict(); u.raw = {k: (X[s == i], y[s == i].astype(np.int64)) for i, k in enumerate(('tr', 'va', 'te'))}
        tt = t[s == 0]; n = len(tt); nx = np.arange(n); ok = np.zeros(n, np.float32); c = np.flatnonzero(tt[1:] == tt[:-1] + 1); nx[c] = c + 1; ok[c] = 1; u.nx = nx; u.mk = ok
        units.append(u)
    F, C, THR, mm = 24, 4, .01, 20
    def splits(seed):
        by = sorted(units, key=lambda s: s.meta['date']); perm = np.random.default_rng(seed).permutation(len(units)); h = len(units) // 2
        return {'random': ([units[i] for i in perm[:h]], [units[i] for i in perm[h:]]), 'later_recordings': (by[:h], by[h:]),
                'older_join_younger': ([s for s in units if s.meta['age'] in ('18-29', '30-37')], [s for s in units if s.meta['age'] in ('38-52', '53+')])}
    SP = True
else:
    B = {}
    for f in sorted(glob.glob(S + '/out/pad/*.npz')):
        d = np.load(f); B[f.split('/')[-1][:-4]] = {k: d[k] for k in d.files}
    cls = lambda b: 0 if b.startswith('K0') else 1 if b.startswith('KA') else 2
    Hh = sorted(b for b in B if b.startswith('K0')); A = sorted(b for b in B if b.startswith('KA')); I_ = sorted(b for b in B if b.startswith('KI'))
    groups = [[Hh[g]] + A[g::6] + I_[g::6] for g in range(6)]; conds = sorted(set(B[Hh[0]]['cond']))
    class U:
        def __init__(self, g, c):
            X = []; y = []; ms = []
            for b in groups[g]:
                k = B[b]['cond'] == c; X.append(B[b]['X'][k]); y += [cls(b)] * int(k.sum()); ms.append(B[b]['meas'][k])
            X = np.concatenate(X); y = np.array(y, np.int64); ms = np.concatenate(ms); tr = ms <= 14; te = ms >= 17
            self.raw = {'tr': (X[tr], y[tr]), 'va': (X[~tr & ~te], y[~tr & ~te]), 'te': (X[te], y[te])}; self.cond = c; self.g = g
    units = [U(g, c) for g in range(6) for c in conds]; F, C, THR, mm = units[0].raw['tr'][0].shape[1], 3, .01, 8
    slow = [c for c in conds if c.startswith('N09')][0]
    def splits(seed):
        perm = np.random.default_rng(seed).permutation(len(units)); h = len(units) // 2
        return {'random_half': ([units[i] for i in perm[:h]], [units[i] for i in perm[h:]]), 'new_machines': ([u for u in units if u.g < 3], [u for u in units if u.g >= 3]),
                'slow_speed_joins': ([u for u in units if u.cond != slow], [u for u in units if u.cond == slow])}
    SP = False
m = M(F, C); res = []
def st(d): return dict(mean=float(d.mean()), worse=float((d > THR).mean()), better=float((d < -THR).mean()), worst=float(d.max()))
for seed in range(3):
    for name, (I, G) in splits(seed).items():
        normalise(units, I); p0 = m.init(np.random.default_rng(seed)); ratio = (len(I) + len(G)) / len(I); t0 = time.time(); k = min(mm, len(I)); R = int(300 * ratio)
        M1 = fed(m, p0, I, [], 600, 10 + seed, LR, 'sup', mm=k)
        arms = dict(nojA=fed(m, M1, I, [], 300, 20 + seed, LR / 2.5, 'sup', mm=k), nojB=fed(m, M1, I, [], 300, 21 + seed, LR / 2.5, 'sup', mm=k),
                    labelled=fed(m, M1, I, G, R, 30 + seed, LR / 2.5, 'sup', mm=k), pseudoA=fed(m, M1, I, G, R, 30 + seed, LR / 2.5, 'pseudo', mm=k),
                    pseudoB=fed(m, M1, I, G, R, 31 + seed, LR / 2.5, 'pseudo', mm=k), entropy=fed(m, M1, I, G, R, 30 + seed, LR / 2.5, 'ent', mm=k),
                    gated=fed(m, M1, I, G, R, 30 + seed, LR / 2.5, 'entprox', mm=k))
        e = {a: m.errs(p, I) for a, p in arms.items()}; gn = {a: float(m.errs(p, G).mean()) for a, p in arms.items()}; gn['M1'] = float(m.errs(M1, G).mean())
        row = dict(ds=DS, seed=seed, split=name, nI=len(I), nG=len(G), inc={a: float(v.mean()) for a, v in e.items()}, new=gn,
                   stats={a: st(e[a] - e['nojA']) for a in e if a != 'nojA'}, corr_pseudo=float(np.corrcoef(e['pseudoA'] - e['nojA'], e['pseudoB'] - e['nojA'])[0, 1]),
                   per_site={a: v.tolist() for a, v in e.items()})
        if SP:
            M1s = fed(m, p0, I, [], 600, 10 + seed, LR, 'sup', lam=LAM, mm=k)
            sa = dict(nojA=fed(m, M1s, I, [], 300, 20 + seed, LR / 2.5, 'sup', lam=LAM, mm=k), nojB=fed(m, M1s, I, [], 300, 21 + seed, LR / 2.5, 'sup', lam=LAM, mm=k),
                      selfpred=fed(m, M1s, I, G, R, 30 + seed, LR / 2.5, 'sp', lam=LAM, mm=k))
            es = {a: m.errs(p, I) for a, p in sa.items()}
            row['sp'] = dict(inc={a: float(v.mean()) for a, v in es.items()}, new={**{a: float(m.errs(p, G).mean()) for a, p in sa.items()}, 'M1': float(m.errs(M1s, G).mean())},
                             stats={a: st(es[a] - es['nojA']) for a in es if a != 'nojA'}, per_site={a: v.tolist() for a, v in es.items()})
        res.append(row); json.dump(res, open(S + f'/out/u1_{DS}.json', 'w'))
        print(f"seed {seed} {name} nI {len(I)} nG {len(G)} {time.time()-t0:.0f}s | newcomer err before {gn['M1']:.3f}", flush=True)
        for a, sx in row['stats'].items(): print(f"   {a:9s} existing: mean {sx['mean']*100:+.2f}pt worse {sx['worse']:.2f} better {sx['better']:.2f} worst {sx['worst']*100:+.1f}pt | newcomer err {gn[a]:.3f}", flush=True)
        print(f"   pseudo-label rerun correlation {row['corr_pseudo']:.2f}", flush=True)
        if SP:
            for a, sx in row['sp']['stats'].items(): print(f"   sp:{a:8s} existing: mean {sx['mean']*100:+.2f}pt worse {sx['worse']:.2f} better {sx['better']:.2f} worst {sx['worst']*100:+.1f}pt | newcomer err {row['sp']['new'][a]:.3f} (before {row['sp']['new']['M1']:.3f})", flush=True)
