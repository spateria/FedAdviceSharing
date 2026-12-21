"""Fit the global network to federated tables from the holder dump; features = pair bits or XOR bits. Rank on cross-band reachable pairs."""
import numpy as np, sys, time, jax, jax.numpy as jnp, flax.linen as nn, optax
from scipy.stats import spearmanr
d = np.load(sys.argv[1], allow_pickle=True); nb_sub = int(sys.argv[2]) if len(sys.argv) > 2 else 1000; fit_steps = int(sys.argv[3]) if len(sys.argv) > 3 else 30000
Z, B = d['Z'], d['B']; NB = 16; side = 4; NC = 1 << NB; rng = np.random.default_rng(0)
sel = np.sort(rng.choice(len(B), min(nb_sub, len(B)), replace=False)); B = B[sel]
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
    if v: p_ = v.bit_length() - 1; BASIS = [(q_, b_ ^ v if (b_ >> p_) & 1 else b_) for q_, b_ in BASIS] + [(p_, v)]
def syn(c):
    c = np.array(c, np.int64, copy=True)
    for p_, b_ in BASIS: c = np.where((c >> p_) & 1, c ^ b_, c)
    return c
nbits = lambda c: ((np.asarray(c)[:, None] >> np.arange(NB)) & 1).sum(1); band = np.digitize(nbits(Z), [7, 8, 9]); T = dist[Z[:, None] ^ Z[None, :]]
cross = (band[:, None] != band[None, :]) & (T >= 0) & ~np.eye(len(Z), dtype=bool)
cz, cb = syn(Z), syn(B); same_zz = cz[:, None] == cz[None, :]; same_bb = cb[:, None] == cb[None, :]; same_zb = cz[:, None] == cb[None, :]
def agg(TT, fed): return np.min(TT[:4] if fed else TT[4:5], 0)
def minplus(P, Q, ch=24):
    out = np.empty((P.shape[0], Q.shape[1]), np.float32)
    for i in range(0, len(P), ch): out[i:i + ch] = np.min(P[i:i + ch, :, None] + Q[None, :, :], axis=1)
    return out
def tables(fed, cap=0):
    D0, DBB, DZB, DB = agg(ZZ, fed), agg(BB, fed), agg(ZB, fed), agg(BZ, fed)
    D0 = np.where(same_zz, D0, np.inf); DBB = np.where(same_bb, DBB, np.inf); DZB = np.where(same_zb, DZB, np.inf); DB = np.where(same_zb.T, DB, np.inf)
    if cap: DBB = np.where(DBB > cap, np.inf, DBB); DZB = np.where(DZB > cap, np.inf, DZB); DB = np.where(DB > cap, np.inf, DB)
    np.fill_diagonal(DBB, 0)
    for it in range(60):
        new = np.minimum(DB, minplus(DBB, DB))
        if np.allclose(new, DB, equal_nan=True, rtol=0, atol=0.5): break
        DB = new
    return D0, np.minimum(D0, minplus(DZB, DB))
t0 = time.time(); D0f, Dstf = tables(True); D0c, _ = tables(False); print(f'tables {time.time()-t0:.0f}s', flush=True)
bits = lambda c: ((np.asarray(c)[..., None] >> np.arange(NB)) & 1).astype(np.float32)
def feats(kind, cx, cy):
    if kind == 'pair': return np.concatenate([bits(cx) * 2 - 1, bits(cy) * 2 - 1], -1)
    if kind == 'xor': return bits(cx ^ cy) * 2 - 1
    if kind == 'xor+c': return np.concatenate([bits(cx ^ cy) * 2 - 1, bits(cx) * 2 - 1], -1)
class Glob(nn.Module):
    @nn.compact
    def __call__(self, x):
        for h in (256, 256, 256): x = jax.nn.gelu(nn.Dense(h)(x))
        return nn.Dense(1)(x)[..., 0]
gnet = Glob(); gopt = optax.adam(1e-3)
@jax.jit
def gupd(p, st, X, y):
    l, g = jax.value_and_grad(lambda p: ((gnet.apply(p, X) - y) ** 2).mean())(p); u, st = gopt.update(g, st); return optax.apply_updates(p, u), st, l
def fit(Tb, kind):
    tr = np.argwhere(np.isfinite(Tb)); gp = gnet.init(jax.random.PRNGKey(0), jnp.zeros((1, feats(kind, Z[:1], Z[:1]).shape[-1]))); gst = gopt.init(gp); r_ = np.random.default_rng(1)
    for k in range(fit_steps):
        I = tr[r_.integers(0, len(tr), 1024)]; gp, gst, l = gupd(gp, gst, feats(kind, Z[I[:, 0]], Z[I[:, 1]]), (Tb[I[:, 0], I[:, 1]] / 100).astype(np.float32))
    return gp
netf = jax.jit(lambda p, X: gnet.apply(p, X) * 100)
ii, jj = np.nonzero(cross); f0 = np.isfinite(D0f)[ii, jj]
def rank(name, E):
    print(f'{name:40s} rho all {spearmanr(E, T[ii, jj])[0]:.3f} | with one-hop {spearmanr(E[f0], T[ii, jj][f0])[0]:.3f} | without {spearmanr(E[~f0], T[ii, jj][~f0])[0]:.3f} ({time.time()-t0:.0f}s)', flush=True)
rank('table fed one-hop (finite only)', np.where(f0, D0f[ii, jj], np.nan)) if False else None
rank('table fed chained', Dstf[ii, jj]); rank('table pooled one-hop', D0c[ii, jj])
for src, Tb in (('fed one-hop', D0f), ('fed chained', Dstf), ('pooled one-hop', D0c)):
    for kind in ('pair', 'xor', 'xor+c'):
        if src == 'pooled one-hop' and kind != 'pair': continue
        gp = fit(Tb, kind); E = np.concatenate([np.asarray(netf(gp, feats(kind, Z[ii[a:a+200000]], Z[jj[a:a+200000]]))) for a in range(0, len(ii), 200000)])
        rank(f'net[{kind}] on {src}', E)
