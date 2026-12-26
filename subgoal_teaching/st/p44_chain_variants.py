"""Offline chaining variants on the per-holder one-hop tables (puzzle-4x4, seed 0).
usage: p44_chain_variants.py <holders.npz> [nb_sub] [variant filter]
Truth = lights-out press count (BFS over the 16 press patterns). Evaluation: reachable cross-band pairs of Z."""
import numpy as np, sys, time, itertools
from scipy.stats import spearmanr
d = np.load(sys.argv[1], allow_pickle=True); nb_sub = int(sys.argv[2]) if len(sys.argv) > 2 else 0; filt = sys.argv[3] if len(sys.argv) > 3 else ''
Z, B = d['Z'], d['B']; NB = 16; side = 4; NC = 1 << NB
rng = np.random.default_rng(0)
if nb_sub and nb_sub < len(B):
    sel = np.sort(rng.choice(len(B), nb_sub, replace=False)); B = B[sel]
else: sel = np.arange(len(B))
ZZ = d['ZZ'].astype(np.float32); BB = d['BB'][:, sel][:, :, sel].astype(np.float32); ZB = d['ZB'][:, :, sel].astype(np.float32); BZ = d['BZ'][:, sel].astype(np.float32)
PRESS = []
for i in range(NB):
    m = 1 << i; r, c = divmod(i, side)
    for dr, dc in ((0, 1), (1, 0), (0, -1), (-1, 0)):
        if 0 <= r + dr < side and 0 <= c + dc < side: m |= 1 << ((r + dr) * side + c + dc)
    PRESS.append(m)
PRESS = np.array(PRESS); dist = np.full(NC, -1, np.int64); dist[0] = 0; fr = np.array([0]); k = 0
while len(fr):
    k += 1; nb = np.unique((fr[:, None] ^ PRESS[None]).ravel()); nb = nb[dist[nb] < 0]; dist[nb] = k; fr = nb
BASIS = []
for v in map(int, PRESS):
    for p_, b_ in BASIS:
        if (v >> p_) & 1: v ^= b_
    if v:
        p_ = v.bit_length() - 1; BASIS = [(q_, b_ ^ v if (b_ >> p_) & 1 else b_) for q_, b_ in BASIS] + [(p_, v)]
def syn(c):
    c = np.array(c, np.int64, copy=True)
    for p_, b_ in BASIS: c = np.where((c >> p_) & 1, c ^ b_, c)
    return c
bits = lambda c: ((np.asarray(c)[:, None] >> np.arange(NB)) & 1).sum(1); band = np.digitize(bits(Z), [7, 8, 9]); T = dist[Z[:, None] ^ Z[None, :]]
cross = (band[:, None] != band[None, :]) & (T >= 0) & ~np.eye(len(Z), dtype=bool)
cz, cb = syn(Z), syn(B); same_zz = cz[:, None] == cz[None, :]; same_bb = cb[:, None] == cb[None, :]; same_zb = cz[:, None] == cb[None, :]
print(f'Z {len(Z)} B {len(B)}; cross reachable pairs {cross.sum()}; bridges per class {np.bincount(np.unique(cb, return_inverse=True)[1]).tolist()}', flush=True)
def agg(TT, how, fed=True):
    H = TT[:4] if fed else TT[4:5]
    if how == 'min': return np.min(H, 0)
    f = np.isfinite(H)
    if how == 'mean': return np.where(f.any(0), np.where(f, H, 0).sum(0) / np.maximum(f.sum(0), 1), np.inf).astype(np.float32)
    if how == 'max': return np.where(f.any(0), np.where(f, H, -np.inf).max(0), np.inf).astype(np.float32)
def minplus(P, Q, ch=24):
    out = np.empty((P.shape[0], Q.shape[1]), np.float32)
    for i in range(0, len(P), ch): out[i:i + ch] = np.min(P[i:i + ch, :, None] + Q[None, :, :], axis=1)
    return out
def chain(how, fed, classes, cap, lam, hops_max=60):
    D0, DBB, DZB, DB = agg(ZZ, how, fed), agg(BB, how, fed), agg(ZB, how, fed), agg(BZ, how, fed)
    if classes: D0 = np.where(same_zz, D0, np.inf); DBB = np.where(same_bb, DBB, np.inf); DZB = np.where(same_zb, DZB, np.inf); DB = np.where(same_zb.T, DB, np.inf)
    if cap: DBB = np.where(DBB > cap, np.inf, DBB); DZB = np.where(DZB > cap, np.inf, DZB); DB = np.where(DB > cap, np.inf, DB)
    DBBl = (DBB + lam).astype(np.float32); np.fill_diagonal(DBBl, 0)
    for it in range(hops_max):
        new = np.minimum(DB, minplus(DBBl, DB))
        if np.allclose(new, DB, equal_nan=True, rtol=0, atol=0.5): break
        DB = new
    Dst = np.minimum(D0, minplus((DZB + lam).astype(np.float32), DB))
    return D0, Dst, it + 1
def report(name, D0, Dst):
    f0 = np.isfinite(D0) & cross; i0 = ~np.isfinite(D0) & cross; fs = np.isfinite(Dst)
    r_all = spearmanr(Dst[cross & fs], T[cross & fs])[0]; r_f0 = spearmanr(Dst[f0 & fs], T[f0 & fs])[0]; r_i0 = spearmanr(Dst[i0 & fs], T[i0 & fs])[0] if (i0 & fs).sum() > 10 else float('nan')
    med = [float(np.median(Dst[cross & fs & (T == k)])) if (cross & fs & (T == k)).sum() else float('nan') for k in range(1, 8)]
    print(f'{name:48s} finite {fs[cross].mean():.2f} rho all {r_all:.3f} | with one-hop {r_f0:.3f} | without {r_i0:.3f} | median by presses ' + ' '.join(f'{m:.0f}' for m in med), flush=True)
t0 = time.time()
runs = []
for fed in (True, False):
    tag = 'fed' if fed else 'pooled'
    runs.append((f'{tag} min no-class no-cap lam0', fed, 'min', False, 0, 0))
    runs.append((f'{tag} min class no-cap lam0', fed, 'min', True, 0, 0))
    if fed:
        for how in ('min', 'mean', 'max'):
            for cap in (0, 70, 100, 130):
                for lam in (0, 15, 30, 60):
                    if (how, cap, lam) == ('min', 0, 0): continue
                    runs.append((f'{tag} {how} class cap{cap} lam{lam}', fed, how, True, cap, lam))
    else:
        for cap, lam in ((70, 0), (100, 0), (100, 15)): runs.append((f'{tag} min class cap{cap} lam{lam}', fed, 'min', True, cap, lam))
for name, fed, how, classes, cap, lam in runs:
    if filt and filt not in name: continue
    D0, Dst, its = chain(how, fed, classes, cap, lam); report(f'{name} ({its} it, {time.time()-t0:.0f}s)', D0, Dst)
