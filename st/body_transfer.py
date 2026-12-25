# Whose lessons apply to me? Offline test (2026-12-25). Medium maze, trained quadrant agents of three bodies (point, ant, humanoid). A target agent knows its own hop costs in region A,
# where agents of the other bodies also worked. Predict its costs in region B, where only the other bodies worked. Truth: the agent of the target's body and seed trained in region B
# (the prediction never sees it). Ceiling: the same body's agent of another seed in region B.
# Methods: min = cheapest other cost (what the server does now); rate = mean other cost times one body ratio from A; length = target's cost per unit from A, no lessons;
# complete = linear completion from the other bodies' costs and length, fitted in A; affine = straight line in length, no lessons; shuffled = complete with the other bodies' costs swapped between hops of similar length (noise control).
# `beyond` = rank correlation with the truth of what length does not explain (0 for any method that uses length only).
# Usage: body_transfer.py <seed> <out.json>
import sys, os, json, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.environ.get('OGFLEET_ROOT') or os.path.dirname(HERE); sys.path.insert(0, os.path.join(ROOT, 'ext/ogbench/impls')); sys.path.insert(0, HERE)
import jax, flax
from utils.env_utils import make_env_and_datasets
from hiql_xy import HIQLXY, get_config
from regions import traj_bounds, region_runs, maze_centre
from scipy.spatial import cKDTree
from scipy.stats import spearmanr
seed, out = int(sys.argv[1]), sys.argv[2]; other = (seed + 1) % 3; G = 0.99; vf = jax.jit(lambda ag, s, g: ag.V(s, g)); rng = np.random.default_rng(seed)
BODY = dict(point=('region_rel', 'pointmaze-medium-navigate-v0', 100000), ant=('region_rel_ant', 'antmaze-medium-navigate-v0', 300000), humanoid=('region_rel_humanoid', 'humanoidmaze-medium-navigate-v0', 500000)); D, AG = {}, {}
for b, (d, e, st) in BODY.items():
    _, tr, _ = make_env_and_datasets(e); O = np.asarray(tr['observations']); s0, e0 = traj_bounds(tr); cfg = get_config(); cfg.rel_low = True; tm = HIQLXY.create(0, O[:1], np.asarray(tr['actions'][:1]), cfg)
    for sd in (seed, other):
        src = np.random.default_rng(sd).permutation(len(e0))[:400]
        for q in range(4):
            O_ = O[np.concatenate(region_runs(tr, s0, e0, src, q, 2.0, 20, maze_centre(e)))]; D[b, sd, q] = (O_, cKDTree(O_[:, :2]))
            p = flax.serialization.from_bytes(tm.network.params, open(f'{ROOT}/results/{d}/alone_s{sd}_a{q}_step{st}.msgpack', 'rb').read()); AG[b, sd, q] = tm.replace(network=tm.network.replace(params=p))
    del tr, O
def cost(b, sd, q, X, Y):
    O_, t = D[b, sd, q]; k = 1 if b == 'point' else 4; tot = 0
    for r in range(k):
        def lift(Z):
            if b == 'point': return Z.astype(np.float32)
            S = O_[t.query(Z, k=r + 1)[1].reshape(len(Z), -1)[:, r]].copy(); S[:, :2] = Z; return S.astype(np.float32)
        v = np.clip(np.asarray(vf(AG[b, sd, q], lift(X), lift(Y)), np.float64), -99.9, 0); tot = tot + np.log(1 + (1 - G) * v) / np.log(G)
    return tot / k
H = {}
for q in range(4):  # hops of 0.5 to 4 units between points every body's agent (both seeds) has data near
    P = D['point', seed, q][0][:, :2]; P = P[rng.permutation(len(P))[:6000]]; ok = np.all([D[k][1].query(P)[0] < 0.5 for k in D if k[2] == q], 0); P = P[ok][:700]
    I, J = np.nonzero(np.linalg.norm(P[:, None] - P[None], axis=-1) < 4.0); L = np.linalg.norm(P[I] - P[J], axis=1); k = rng.permutation(np.flatnonzero(L > 0.5))[:4096]; X, Y, L = P[I[k]], P[J[k]], L[k]
    H[q] = dict(L=L, n=len(P), c={(b, sd): cost(b, sd, q, X, Y) for b in BODY for sd in (seed, other)})
    print('region', q, 'points', len(P), 'hops', len(L), {b: round(float(np.median(H[q]['c'][b, seed] / L)), 2) for b in BODY}, flush=True)
def shuffle(c, L):  # swap ratios cost / length between hops of similar length
    o = np.argsort(L); r = (c / L)[o].copy()
    for i in range(0, len(r), 64): r[i:i + 64] = rng.permutation(r[i:i + 64])
    z = np.empty_like(c); z[o] = r; return z * L
R = []
for T in BODY:
    oth = [b for b in BODY if b != T]
    for A in range(4):
        for B in range(4):
            if A == B: continue
            ca, cb, La, Lb = H[A]['c'], H[B]['c'], H[A]['L'], H[B]['L']; y, z = ca[T, seed], cb[T, seed]; Oa, Ob = np.stack([ca[o, seed] for o in oth], 1), np.stack([cb[o, seed] for o in oth], 1)
            f = lambda O_, L_: np.concatenate([O_, L_[:, None], np.ones((len(L_), 1))], 1); wls = lambda F, y_: np.linalg.lstsq(F / La[:, None], y_ / La, rcond=None)[0]
            Sa, Sb = np.stack([shuffle(o, La) for o in Oa.T], 1), np.stack([shuffle(o, Lb) for o in Ob.T], 1)
            pr = dict(min=Ob.min(1), rate=np.median(y / Oa.mean(1)) * Ob.mean(1), length=np.median(y / La) * Lb, affine=f(Ob[:, :0], Lb) @ wls(f(Oa[:, :0], La), y), complete=f(Ob, Lb) @ wls(f(Oa, La), y), shuffled=f(Sb, Lb) @ wls(f(Sa, La), y), ceiling=cb[T, other])
            zr = z / Lb - np.poly1d(np.polyfit(1 / Lb, z / Lb, 3))(1 / Lb)  # what length does not explain, per unit
            resid = lambda p: 0.0 if np.std(p / Lb - np.poly1d(np.polyfit(1 / Lb, p / Lb, 3))(1 / Lb)) < 1e-6 else float(spearmanr(p / Lb - np.poly1d(np.polyfit(1 / Lb, p / Lb, 3))(1 / Lb), zr)[0])
            hard = (z / Lb) >= np.quantile(z / Lb, 0.9)
            def auc(p): r_ = np.argsort(np.argsort(p / Lb)); n1, n0 = hard.sum(), (~hard).sum(); return float((r_[hard].sum() - n1 * (n1 - 1) / 2) / (n1 * n0))
            R.append(dict(target=T, A=A, B=B, **{m: dict(err=float(np.median(np.abs(p - z) / np.maximum(z, 1))), rank=float(spearmanr(p / Lb, z / Lb)[0]), beyond=resid(p), auc=auc(p)) for m, p in pr.items()}))
S = {T: {m: {k: round(float(np.mean([r[m][k] for r in R if r['target'] == T])), 3) for k in ('err', 'beyond')} for m in ('min', 'rate', 'length', 'affine', 'complete', 'shuffled', 'ceiling')} for T in BODY}
for T in S:
    print(T)
    for m, v in S[T].items(): print('   ', m, v)
json.dump(dict(cmd=' '.join(sys.argv), seed=seed, summary=S, rows=R), open(out, 'w'), indent=1); print('DONE')
