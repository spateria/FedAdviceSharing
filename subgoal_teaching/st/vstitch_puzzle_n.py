# Federated value stitching on puzzle-NxN (2026-12-21), the scalable version of st/vstitch_puzzle.py for puzzle-4x4 (16 lights, 65536 configurations,
# of which the data visits about 23400; 4 of the 5 evaluation goals are never visited, so a map whose nodes are visited configurations cannot hold them).
# Agent side: V_j(s, g) and coverage = the configurations its band data visits (>= --min_visits states); lift = one of its own states with that configuration.
# Server side, no data: Z (--nz covered configurations, sampled), B (--nb configurations covered by >= 2 agents, sampled); one-hop table D0 (min over
# agents covering both), Bellman-Ford over B, chained table Dst, and a network D_theta(config, goal config) fitted to Dst: the learned global value.
# Readout (identical for all arms): candidates = configurations within --ham light flips of the current one; hop(current, candidate) = the arm's one-hop
# estimate (federated: an agent covering both, else the arm's own global estimate; centralised: the pooled value on the current state with the lights set);
# among candidates with hop <= reach whose score beats the current one by --progress x the median light-change time, the nearest; else the lowest score.
# The agent's private low actor gets the pick; re-pick when the lights change or after --hold steps. No press rule and no transition graph are used by any arm.
# Arms: vstitch (federated network), vtable (federated chained table; cannot score a goal no agent visited), vcentral (pooled agent's value on real-state
# lifts, any configuration), vcstitch (same chaining and fit on the pooled value), direct. Truth for diagnostics only: lights-out press count (BFS).
import sys, os, json, time, argparse, itertools, collections, functools, numpy as np
IMPLS = os.path.expanduser('~/next_work/subgoal_teaching/ext/ogbench/impls'); sys.path.insert(0, IMPLS); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import jax, jax.numpy as jnp, flax, optax
from utils.env_utils import make_env_and_datasets
from hiql_xy import HIQLXY, get_config
from regions import traj_bounds, action_map
import puzzle_regions as PR
from scipy.stats import spearmanr
ap = argparse.ArgumentParser(); ap.add_argument('seed', type=int); ap.add_argument('--env', default='puzzle-4x4-play-v0')
ap.add_argument('--dir', default=os.path.expanduser('~/next_work/subgoal_teaching/results/puzzle44_rel_ev_ol')); ap.add_argument('--step', type=int, default=200000)
ap.add_argument('--n_traj', type=int, default=1000); ap.add_argument('--margin', type=int, default=1); ap.add_argument('--min_visits', type=int, default=5)
ap.add_argument('--nz', type=int, default=1500); ap.add_argument('--nb', type=int, default=400); ap.add_argument('--lift_k', type=int, default=4); ap.add_argument('--fit_steps', type=int, default=30000)
ap.add_argument('--ham', type=int, default=5); ap.add_argument('--reach_mult', type=float, default=2.0); ap.add_argument('--progress', type=float, default=0.5); ap.add_argument('--hold', type=int, default=50)
ap.add_argument('--fit', default='server', choices=['server', 'fedavg'], help='one-hop network: server = fitted on the server to the fleet one-hop table (min over holders); fedavg = each agent fits its own one-hop table locally and the server averages weights (FedAvg, no table crosses)'); ap.add_argument('--fed_rounds', type=int, default=300); ap.add_argument('--fed_local', type=int, default=100, help='local steps per round; fed_rounds x fed_local total steps per agent'); ap.add_argument('--fed_weight', default='n', choices=['n', 'uniform'])
ap.add_argument('--vm_ham', type=int, default=1, help='value map: an edge is one controller call = a combination of at most this many observed press patterns (1 = one press)'); ap.add_argument('--tasks', default='1,2,3,4,5')
ap.add_argument('--est', default='value', choices=['value', 'data', 'both'], help='vmap edge estimator: value = one-hop table / one-hop network, data = observed board transitions at one press time, both = min of the two')
ap.add_argument('--classes', action='store_true', help='one-hop entries between configurations in different reachability classes (under the observed press effects) are dropped, for federated and pooled tables alike'); ap.add_argument('--dump', action='store_true', help='save the tables to results/vstitch/p44_tables<tag>_s<seed>.npz and stop'); ap.add_argument('--edge_max', type=float, default=0, help='chaining edges (bridge-bridge, query-bridge) longer than this many steps are dropped (SoRB-style max distance); 0 = keep all'); ap.add_argument('--cands', default='hamming', help='hamming = flip any 1..ham lights; flips = XOR of 1..ham distinct light-flip patterns observed at single light-change events in the agents\' data (each agent shares its set)'); ap.add_argument('--gfeat', default='pair', choices=['pair', 'xor'], help='global network input: pair = bits of both configurations; xor = bits of their difference only (the light channel is translation-invariant under XOR: a press flips the same pattern everywhere; a structural prior, declared)'); ap.add_argument('--fit_on', default='chained', choices=['chained', 'onehop'], help='table the global networks are fitted to: the chained table (default) or the one-hop table'); ap.add_argument('--dump_holders', action='store_true', help='save the per-holder one-hop tables (each agent and the pooled agent; Z x Z, B x B, Z x B, B x Z) to results/vstitch/p44_holders<tag>_s<seed>.npz and stop: offline chaining experiments'); ap.add_argument('--episodes', type=int, default=0); ap.add_argument('--hop_cap', type=int, default=0, help='value map (2026-12-24 test): >0 limits the server distance to routes of at most this many edges (1 = the direct one-hop edge to the goal only, no composition)'); ap.add_argument('--curve', type=int, default=0, help='>0: error-against-hops dump (2026-12-24). For the task goals and this many random covered boards: every node\'s composed cost, its hop count on the value map route, the true press count, the pooled value and the stitched network, saved to res["curve"]; then exit (no readout, no episodes)'); ap.add_argument('--arms', default='vstitch,vcentral,vcstitch,vtable'); ap.add_argument('--tag', default='')
A = ap.parse_args(); t0 = time.time(); ENV = A.env; GAMMA = 0.99
NB = PR.set_size(ENV); NC = 1 << NB; ON, OFF = list(PR.ON), list(PR.OFF); _m = __import__('re').search(r'(\d)x(\d)', ENV); ROWS, COLS = (int(_m.group(1)), int(_m.group(2))) if _m else (3, 3)
env, train, _ = make_env_and_datasets(ENV); starts, ends = traj_bounds(train); O = np.asarray(train['observations'])
cfg = get_config(); PR.configure(cfg, 'lights', 'all'); cfg.rel_low = True; tmpl = HIQLXY.create(0, O[:1], np.asarray(train['actions'][:1]), cfg)
src = np.random.default_rng(A.seed).permutation(len(ends))[:A.n_traj]
BITS = 1 << np.arange(NB)
def code(X): return (np.rint(np.asarray(X)[..., ON]).astype(np.int64) * BITS).sum(-1)
def bits(c): return ((np.asarray(c)[..., None] >> np.arange(NB)) & 1).astype(np.float32)
def with_lights(S, c):
    S = np.array(S, np.float32, copy=True); b = bits(c); S[..., ON] = b; S[..., OFF] = 1 - b; return S
CODE = code(O)
vf = jax.jit(lambda ag, s, g: ag.V(s, g))
def steps(ag, S, G):
    out = []
    for i in range(0, len(S), 65536):
        s_, g_ = S[i:i + 65536], G[i:i + 65536]; n = len(s_); P = max(1024, 1 << (n - 1).bit_length())  # pad to a power of two: few jit shapes
        if P > n: s_, g_ = np.concatenate([s_, np.repeat(s_[-1:], P - n, 0)]), np.concatenate([g_, np.repeat(g_[-1:], P - n, 0)])
        v = np.clip(np.asarray(vf(ag, s_, g_), np.float64)[:n], -1 / (1 - GAMMA) * 0.999, 0.0); out.append(np.log(1 + (1 - GAMMA) * v) / np.log(GAMMA))
    return np.concatenate(out) if out else np.zeros(0)
def load(f): p = flax.serialization.from_bytes(tmpl.network.params, open(f, 'rb').read()); return tmpl.replace(network=tmpl.network.replace(params=p))
def holder(idx, seed):
    """coverage (bool over all configurations) and lift exemplars: EX[c] = lift_k of the holder's own states with configuration c."""
    c_ = CODE[idx]; o = np.argsort(c_, kind='stable'); cs, st, n = np.unique(c_[o], return_index=True, return_counts=True); keep = n >= A.min_visits
    cov = np.zeros(NC, bool); cov[cs[keep]] = True; r = np.random.default_rng(seed); EXI = np.full((NC, A.lift_k), -1, np.int64)
    for c, s_, n_ in zip(cs[keep], st[keep], n[keep]): EXI[c] = idx[o[s_ + r.integers(0, n_, A.lift_k)]]
    return cov, EXI
AG, COVJ, EXJ, GAP = [], [], [], []; FL = collections.Counter(); MAPE = set()  # merged map: observed board transitions (directed, as observed), union over agents
for q in range(4):
    runs = PR.puzzle_region_runs(O, starts, ends, src, q, A.margin, 20); idx = np.concatenate(runs); cov, exi = holder(idx, A.seed * 10 + q)
    AG.append(load(f'{A.dir}/alone_s{A.seed}_a{q}_step{A.step}.msgpack')); COVJ.append(cov); EXJ.append(exi)
    for r_ in runs:
        ch = np.flatnonzero(np.diff(CODE[r_]) != 0)
        if len(ch) > 1: GAP += np.diff(ch).tolist()
        FL.update((CODE[r_][ch] ^ CODE[r_][ch + 1]).tolist()); MAPE.update(zip(CODE[r_][ch].tolist(), CODE[r_][ch + 1].tolist()))
COV = np.stack(COVJ, 1)
CEN = load(f'{A.dir}/pooled_s{A.seed}_a0_step{A.step}.msgpack'); COVC, EXC = holder(np.concatenate([np.arange(starts[t], ends[t] + 1) for t in src]), A.seed * 10 + 9)
GAPM = float(np.median(GAP)); REACH = A.reach_mult * GAPM
print(f'agents ready ({time.time()-t0:.0f}s): covered per agent {COV.sum(0).tolist()}, union {COV.any(1).sum()} of {NC}, >=2 agents {(COV.sum(1) >= 2).sum()}; median light-change gap {GAPM:.0f}, reach {REACH:.0f}', flush=True)
FLIPS = sorted(int(m) for m, n in FL.items() if n >= 3)
BASIS = []  # GF(2) echelon basis of the observed flip patterns: (pivot bit, vector), fully reduced
for v in FLIPS:
    for p_, b_ in BASIS:
        if (v >> p_) & 1: v ^= b_
    if v:
        p_ = v.bit_length() - 1; BASIS = [(q_, b_ ^ v if (b_ >> p_) & 1 else b_) for q_, b_ in BASIS] + [(p_, v)]
def syn(c):
    """reachability class under the observed press effects: c reduced by the flip basis (equal iff c1 ^ c2 is a sum of observed flips)"""
    c = np.array(c, np.int64, copy=True)
    for p_, b_ in BASIS: c = np.where((c >> p_) & 1, c ^ b_, c)
    return c
print('flip basis rank', len(BASIS), 'classes', 1 << (NB - len(BASIS)), flush=True)
def local(X, Y, central=False):
    """with --classes: only same-class blocks are evaluated (other entries inf)"""
    X, Y = np.asarray(X), np.asarray(Y)
    if not A.classes: return local_raw(X, Y, central)
    D = np.full((len(X), len(Y)), np.inf); sx, sy = syn(X), syn(Y)
    for k in np.intersect1d(sx, sy):
        ix, iy = np.flatnonzero(sx == k), np.flatnonzero(sy == k); D[np.ix_(ix, iy)] = local_raw(X[ix], Y[iy], central)
    return D
def local_raw(X, Y, central=False):
    """offline one-hop table on exemplar lifts: min over holders covering both configurations (central: the pooled agent on its own visited configurations)."""
    X, Y = np.asarray(X), np.asarray(Y); D = np.full((len(X), len(Y)), np.inf)
    hold = [('c', COVC)] if central else [(j, COV[:, j]) for j in range(4)]
    for j, cv in hold:
        ix, iy = np.flatnonzero(cv[X]), np.flatnonzero(cv[Y])
        if len(ix) == 0 or len(iy) == 0: continue
        ag, exi = (CEN, EXC) if j == 'c' else (AG[j], EXJ[j]); d = 0
        for k in range(A.lift_k):
            SX, SY = O[exi[X[ix], k]], O[exi[Y[iy], k]]
            d = d + np.concatenate([steps(ag, np.repeat(SX[a:a + 256], len(iy), 0), np.tile(SY, (len(SX[a:a + 256]), 1))) for a in range(0, len(ix), 256)]).reshape(len(ix), len(iy))
        D[np.ix_(ix, iy)] = np.minimum(D[np.ix_(ix, iy)], d / A.lift_k)
    return D
rng = np.random.default_rng(1000 + A.seed)
Zall = np.flatnonzero(COV.any(1)); Ball = np.flatnonzero(COV.sum(1) >= 2)
Z = rng.choice(Zall, min(A.nz, len(Zall)), replace=False); Bp = rng.choice(Ball, min(A.nb, len(Ball)), replace=False)
def minplus_dense(P, Q, ch=32):
    """(P min-plus Q)[i, j] = min_k P[i, k] + Q[k, j], in row chunks"""
    return np.concatenate([np.min(P[i:i + ch, :, None] + Q[None, :, :], axis=1) for i in range(0, len(P), ch)]) if len(P) and len(Q) else np.full((len(P), Q.shape[1]), np.inf)
def minplus(P, Q, rs=None, ms=None, cs=None):
    """with class labels of rows, middles and columns: block-diagonal min-plus (cross-class entries are inf)"""
    if rs is None: return minplus_dense(P, Q)
    out = np.full((P.shape[0], Q.shape[1]), np.inf)
    for k in np.unique(rs):
        r, m, c = np.flatnonzero(rs == k), np.flatnonzero(ms == k), np.flatnonzero(cs == k)
        if len(m) and len(c): out[np.ix_(r, c)] = minplus_dense(P[np.ix_(r, m)], Q[np.ix_(m, c)])
    return out
LAB = (syn(Z), syn(Bp), syn(Bp), syn(Z)) if A.classes else (None, None, None, None)  # rows / middles / columns for the two min-plus products
def chain(central=False):
    D0 = local(Z, Z, central); DBB = local(Bp, Bp, central); DZB = local(Z, Bp, central); DB = local(Bp, Z, central)
    if A.edge_max > 0:
        for M in (DBB, DZB, DB): M[M > A.edge_max] = np.inf
    for it in range(100):
        new = np.minimum(DB, minplus(DBB, DB, *LAB[1:]))
        if np.allclose(new, DB, equal_nan=True): break
        DB = new
    return D0, np.minimum(D0, minplus(DZB, DB, LAB[0], LAB[1], LAB[3])), DBB
if A.dump_holders:
    def per_holder(X, Y):
        """one table per holder (agents 0-3, then the pooled agent); inf where the holder does not cover both configurations"""
        X, Y = np.asarray(X), np.asarray(Y); out = np.full((5, len(X), len(Y)), np.inf, np.float32)
        for h in range(5):
            cv = COVC if h == 4 else COV[:, h]; ix, iy = np.flatnonzero(cv[X]), np.flatnonzero(cv[Y])
            if len(ix) == 0 or len(iy) == 0: continue
            ag, exi = (CEN, EXC) if h == 4 else (AG[h], EXJ[h]); d = 0
            for k in range(A.lift_k):
                SX, SY = O[exi[X[ix], k]], O[exi[Y[iy], k]]
                d = d + np.concatenate([steps(ag, np.repeat(SX[a:a + 256], len(iy), 0), np.tile(SY, (len(SX[a:a + 256]), 1))) for a in range(0, len(ix), 256)]).reshape(len(ix), len(iy))
            out[h][np.ix_(ix, iy)] = d / A.lift_k
        return out
    T_ = dict(ZZ=per_holder(Z, Z), BB=per_holder(Bp, Bp), ZB=per_holder(Z, Bp), BZ=per_holder(Bp, Z))
    np.savez_compressed(os.path.expanduser(f'~/next_work/subgoal_teaching/results/vstitch/p44_holders{A.tag}_s{A.seed}.npz'), Z=Z, B=Bp, COV=COV, COVC=COVC, FLIPS=np.array(FLIPS), gap=GAPM, **T_)
    print(f'holder tables saved ({time.time()-t0:.0f}s)', flush=True); sys.exit(0)
D0, Dst, DBBF = chain(); Dc0, Dcst, DBBC = chain(True)
if A.dump: np.savez_compressed(os.path.expanduser(f'~/next_work/subgoal_teaching/results/vstitch/p44_tables{A.tag}_s{A.seed}.npz'), Z=Z, B=Bp, D0=D0, Dst=Dst, Dc0=Dc0, Dcst=Dcst, DBB=DBBF, DBBC=DBBC, COV=COV, COVC=COVC); sys.exit(0)
print(f'tables ready ({time.time()-t0:.0f}s): Z {len(Z)} B {len(Bp)}, finite D0 {np.isfinite(D0).mean():.2f} Dst {np.isfinite(Dst).mean():.2f}; centralised Dc0 {np.isfinite(Dc0).mean():.2f}', flush=True)
class Glob(flax.linen.Module):
    @flax.linen.compact
    def __call__(self, x):
        for h in (256, 256, 256): x = jax.nn.gelu(flax.linen.Dense(h)(x))
        return flax.linen.Dense(1)(x)[..., 0]
gnet = Glob(); gopt = optax.adam(1e-3)
def gin(cx, cy): return (bits(np.asarray(cx) ^ np.asarray(cy)) * 2 - 1).astype(np.float32) if A.gfeat == 'xor' else np.concatenate([bits(cx) * 2 - 1, bits(cy) * 2 - 1], -1).astype(np.float32)
@jax.jit
def gupd(p, st, X, y):
    l, g = jax.value_and_grad(lambda p: ((gnet.apply(p, X) - y) ** 2).mean())(p); u, st = gopt.update(g, st); return optax.apply_updates(p, u), st, l
def fit(T):
    tr = np.argwhere(np.isfinite(T)); gp = gnet.init(jax.random.PRNGKey(A.seed), jnp.zeros((1, NB if A.gfeat == 'xor' else 2 * NB))); gst = gopt.init(gp); r_ = np.random.default_rng(2000 + A.seed)
    for k in range(A.fit_steps):
        I = tr[r_.integers(0, len(tr), 1024)]; gp, gst, l = gupd(gp, gst, gin(Z[I[:, 0]], Z[I[:, 1]]), (T[I[:, 0], I[:, 1]] / 100).astype(np.float32))
    return gp
def holder_tables():
    """one one-hop table per agent on Z (its own value on the pairs it covers, class-masked like local()); nothing is pooled"""
    out = np.full((4, len(Z), len(Z)), np.inf, np.float32); same = (syn(Z)[:, None] == syn(Z)[None, :]) if A.classes else np.ones((len(Z), len(Z)), bool)
    for j in range(4):
        ix = np.flatnonzero(COV[Z, j])
        if len(ix) == 0: continue
        d = 0
        for k in range(A.lift_k):
            SX = O[EXJ[j][Z[ix], k]]
            d = d + np.concatenate([steps(AG[j], np.repeat(SX[a:a + 256], len(ix), 0), np.tile(SX, (len(SX[a:a + 256]), 1))) for a in range(0, len(ix), 256)]).reshape(len(ix), len(ix))
        blk = np.where(same[np.ix_(ix, ix)], d / A.lift_k, np.inf); out[j][np.ix_(ix, ix)] = blk
    return out
def fit_fed(PH):
    """FedAvg of the one-hop network: every round each agent runs --fed_local Adam steps on its own one-hop pairs from the global weights; the server averages the weights (by pair count or uniformly). Only weights cross."""
    trs = [np.argwhere(np.isfinite(T)) for T in PH]; act = [j for j in range(4) if len(trs[j])]; n = np.array([len(trs[j]) for j in act], np.float64)
    w = n / n.sum() if A.fed_weight == 'n' else np.full(len(act), 1 / len(act))
    gp = gnet.init(jax.random.PRNGKey(A.seed), jnp.zeros((1, NB if A.gfeat == 'xor' else 2 * NB))); sts = {j: gopt.init(gp) for j in act}; r_ = np.random.default_rng(2000 + A.seed)
    for rd in range(A.fed_rounds):
        ps, ls = [], []
        for j in act:
            pj, stj = gp, sts[j]
            for k in range(A.fed_local):
                I = trs[j][r_.integers(0, len(trs[j]), 1024)]; pj, stj, l = gupd(pj, stj, gin(Z[I[:, 0]], Z[I[:, 1]]), (PH[j][I[:, 0], I[:, 1]] / 100).astype(np.float32))
            ps.append(pj); sts[j] = stj; ls.append(float(l))
        gp = jax.tree_util.tree_map(lambda *xs: sum(wi * x for wi, x in zip(w, xs)), *ps)
        if rd % 50 == 0 or rd == A.fed_rounds - 1: print(f'  fedavg round {rd}: local losses {np.round(ls, 4).tolist()} ({time.time()-t0:.0f}s)', flush=True)
    return gp
if A.fit == 'fedavg':
    PH = holder_tables(); print(f'holder one-hop tables ({time.time()-t0:.0f}s): finite pairs per agent {[int(np.isfinite(T).sum()) for T in PH]}, union table finite {int(np.isfinite(D0).sum())}', flush=True)
    NETS = {'vstitch': fit_fed(PH), 'vcstitch': fit(Dcst if A.fit_on == 'chained' else Dc0)}
else:
    NETS = {'vstitch': fit(Dst if A.fit_on == 'chained' else D0), 'vcstitch': fit(Dcst if A.fit_on == 'chained' else Dc0)}
netf = jax.jit(lambda p, X: gnet.apply(p, X) * 100)
def fit_rmse(p, T):
    """rmse of a network against the finite entries of a table on Z (diagnostic; the fleet table is the min over holders)"""
    tr = np.argwhere(np.isfinite(T)); tr = tr[np.random.default_rng(0).choice(len(tr), min(len(tr), 200000), replace=False)] if len(tr) else tr
    if len(tr) == 0: return float('nan')
    pr = np.concatenate([np.asarray(netf(p, gin(Z[tr[i:i + 65536, 0]], Z[tr[i:i + 65536, 1]]))) for i in range(0, len(tr), 65536)]); return float(np.sqrt(np.mean((pr - T[tr[:, 0], tr[:, 1]]) ** 2)))
FITQ = dict(fit=A.fit, rmse_fleet_table=fit_rmse(NETS['vstitch'], D0), rmse_central_table=fit_rmse(NETS['vstitch'], Dc0)); print('one-hop fit', FITQ, flush=True)
def net(arm, cx, cy): return np.asarray(netf(NETS[arm], gin(cx, cy)))
print(f'networks fitted ({time.time()-t0:.0f}s)', flush=True)
# ---- truth (diagnostics only): lights-out press count on the side x side grid, BFS from a goal over all configurations
PRESS = []
for i in range(NB):
    m = 1 << i; r, c = divmod(i, COLS)
    for dr, dc in ((0, 1), (1, 0), (0, -1), (-1, 0)):
        if 0 <= r + dr < ROWS and 0 <= c + dc < COLS: m |= 1 << ((r + dr) * COLS + c + dc)
    PRESS.append(m)
TRUEC = {}
def true_to(g):
    if g not in TRUEC:
        d = np.full(NC, -1, np.int64); d[g] = 0; fr = np.array([g]); k = 0
        while len(fr):
            k += 1; nb = np.unique((fr[:, None] ^ np.array(PRESS)[None]).ravel()); nb = nb[d[nb] < 0]; d[nb] = k; fr = nb
        TRUEC[g] = d
    return TRUEC[g]
res = dict(cmd=' '.join(sys.argv), seed=A.seed, env=ENV, nz=len(Z), nb=len(Bp), covered=COV.sum(0).tolist(), union=int(COV.any(1).sum()), reach=REACH, gap=GAPM)
band = lambda c: np.digitize(bits(c).sum(-1), [b[0] for b in PR.BANDS[1:]])
gi = rng.choice(len(Z), 60, replace=False); ii = np.repeat(np.arange(len(Z)), len(gi)); jj = np.tile(gi, len(Z)); keep = (ii != jj) & (band(Z[ii]) != band(Z[jj])); ii, jj = ii[keep], jj[keep]
t = np.array([true_to(int(Z[j]))[Z[i]] for i, j in zip(ii, jj)], float); keep = t >= 0; ii, jj = ii[keep], jj[keep]; res["reachable_pair_share"] = float(keep.mean())  # 4x4: lights-out splits configurations into 16 classes; unreachable pairs have no truth
t = np.array([true_to(int(Z[j]))[Z[i]] for i, j in zip(ii, jj)], float)
ests = dict(one_hop_D0=D0[ii, jj], chained_table=Dst[ii, jj], centralised_one_hop=Dc0[ii, jj], centralised_chained_table=Dcst[ii, jj], vstitch_network=net('vstitch', Z[ii], Z[jj]), vcstitch_network=net('vcstitch', Z[ii], Z[jj]))
for k, e in ests.items():
    f = np.isfinite(e); res[k] = dict(finite_share=float(f.mean()), spearman_cross_band=float(spearmanr(e[f], t[f])[0]) if f.sum() > 10 else None); print(k, res[k], flush=True)
# unseen goals: the evaluation goals, scored from covered configurations by the network and by the pooled value (real-state lifts), against the truth
EG = []
for task in range(1, 6):
    ob, info = env.reset(options=dict(task_id=task)); EG.append((task, int(code(ob)), int(code(info['goal'])), np.asarray(info['goal'], np.float32)))
res['goals'] = [dict(task=t_, start=s_, goal=g_, goal_visited=bool(COV.any(1)[g_]), true_presses=int(true_to(g_)[s_])) for t_, s_, g_, _ in EG]
for t_, s_, g_, gob in EG:
    zz = Z[true_to(g_)[Z] >= 0][:600]; tt = true_to(g_)[zz].astype(float); e1 = net('vstitch', zz, np.full(len(zz), g_)); e2 = steps(CEN, O[EXC[zz, 0]], np.repeat(gob[None], len(zz), 0))
    res.setdefault('goal_rank', []).append(dict(task=t_, vstitch=float(spearmanr(e1, tt)[0]), vcentral=float(spearmanr(e2, tt)[0])))
print('goals', res['goals'], '\ngoal rank', res['goal_rank'], flush=True)
# ---- readout
res['flips'] = FLIPS; print('observed light-flip patterns (>=3 events):', len(FLIPS), 'singles', sum(bin(m).count('1') == 1 for m in FLIPS), flush=True)
if A.cands == 'flips':
    MASKS = np.unique([functools.reduce(lambda a, b: a ^ b, comb) for k in range(1, A.ham + 1) for comb in itertools.combinations(FLIPS, k)]); MASKS = MASKS[MASKS != 0].astype(np.int64)
else:
    MASKS = np.array([sum(1 << i for i in comb) for k in range(1, A.ham + 1) for comb in itertools.combinations(range(NB), k)], np.int64)
print('candidate masks', len(MASKS), flush=True)
DBG = {}
def cap(M): return np.where(M > A.edge_max, np.inf, M) if A.edge_max > 0 else M
def chained_to(cands, g):
    if g not in DBG:
        db = cap(local(Bp, [g])[:, 0])
        for it in range(100):
            new = np.minimum(db, np.min(DBBF + db[None, :], 1))
            if np.allclose(new, db, equal_nan=True): break
            db = new
        DBG[g] = db
    return np.minimum(local(cands, [g])[:, 0], np.min(cap(local(cands, Bp)) + DBG[g][None, :], 1))
MAPADJ, MAPREV = collections.defaultdict(set), collections.defaultdict(set)
for a_, b_ in MAPE: MAPADJ[a_].add(b_); MAPREV[b_].add(a_)
print(f'merged map: {len(set(MAPADJ) | set(MAPREV))} boards, {len(MAPE)} observed transitions', flush=True)
MAPD = {}; HYB = collections.Counter()
def map_step(cur, g):
    """hybrid arm: next board on the merged map's shortest path to g, or None when cur or g is off the map or not connected"""
    if g not in MAPD:
        d = {g: 0}; fr = [g]
        while fr:
            nf = []
            for b_ in fr:
                for a_ in MAPREV[b_]:
                    if a_ not in d: d[a_] = d[b_] + 1; nf.append(a_)
            fr = nf
        MAPD[g] = d
    d = MAPD[g]
    if cur not in d: return None
    nx = [s_ for s_ in MAPADJ[cur] if s_ in d]
    return int(min(nx, key=lambda s_: d[s_])) if nx else None
# ---- value map (vmap, 2026-12-23): the composition operator with the planner readout, one object in place of map + stitched value + hybrid gate.
#      Nodes: the named boards N = Z u B (--est data/both: also every board on the merged map). Edge cost = one-hop estimate: the fleet's table where an
#      agent covers both ends, else the one-hop network (fit on one-hop pairs only), kept only if <= REACH (one controller call) and inside one reachability
#      class; --est data: observed transitions at one press time GAPM; both: the min of the two where both exist. Server: Dijkstra to the goal over the nodes
#      (the min-plus closure). Agent: among its candidates within reach, the one minimising hop(cur, w) + D*(w), where D*(w) is the node's distance, or for a
#      board off the node set the cheapest network edge w -> n <= REACH plus D*(n), or the direct one-hop w -> g. No chained table, no global fit to far pairs.
VM = collections.Counter(); VMD = {}
def net_b(cx, cy, arm='vstitch'):
    """network on long pair lists in power-of-two batches (few jit shapes)"""
    cx, cy = np.asarray(cx), np.asarray(cy); out = []
    for i in range(0, len(cx), 65536):
        x_, y_ = cx[i:i + 65536], cy[i:i + 65536]; n = len(x_); P = max(1024, 1 << (n - 1).bit_length())
        if P > n: x_, y_ = np.concatenate([x_, np.repeat(x_[-1:], P - n)]), np.concatenate([y_, np.repeat(y_[-1:], P - n)])
        out.append(net(arm, x_, y_)[:n])
    return np.concatenate(out) if out else np.zeros(0)
def onehop_net(X, Y):
    """one-hop network estimate X x Y, inf beyond REACH and across reachability classes"""
    X, Y = np.asarray(X), np.asarray(Y); E = net_b(np.repeat(X, len(Y)), np.tile(Y, len(X))).reshape(len(X), len(Y)).astype(np.float64)
    if A.classes: E[syn(X)[:, None] != syn(Y)[None, :]] = np.inf
    E[E > REACH] = np.inf; return E
def sparse_min(rows, cols, vals, n):
    rows, cols, vals = np.concatenate(rows), np.concatenate(cols), np.concatenate(vals); k = np.isfinite(vals); rows, cols, vals = rows[k], cols[k], vals[k]
    o = np.lexsort((vals, cols, rows)); rows, cols, vals = rows[o], cols[o], vals[o]; first = np.ones(len(rows), bool); first[1:] = (rows[1:] != rows[:-1]) | (cols[1:] != cols[:-1])
    from scipy.sparse import csr_matrix
    return csr_matrix((vals[first], (rows[first], cols[first])), shape=(n, n))
if any(a_.startswith('vmap') for a_ in A.arms.split(',')):
    from scipy.sparse import csr_matrix, hstack as sp_hstack, vstack as sp_vstack
    from scipy.sparse.csgraph import dijkstra as sp_dijkstra
    # nodes: every board some agent covers (>= min_visits); --est data/both: also every board on the merged map. Edges follow the candidate structure:
    # n -> n ^ m for the observed flip combinations m (1 to --ham patterns), cost = the one-hop network, kept if <= REACH (one controller call).
    MASKS1 = np.unique([functools.reduce(lambda a, b: a ^ b, comb) for k in range(1, A.vm_ham + 1) for comb in itertools.combinations(FLIPS, k)]); MASKS1 = MASKS1[MASKS1 != 0].astype(np.int64)
    NPT = np.flatnonzero(COV.any(1))
    if A.est != 'value': NPT = np.unique(np.concatenate([NPT, np.fromiter(set(MAPADJ) | set(MAPREV), np.int64)]))
    nN = len(NPT); NIX = np.full(NC, -1, np.int64); NIX[NPT] = np.arange(nN); rows, cols, vals = [], [], []
    if A.est != 'data':
        for i in range(0, nN, 512):
            X_ = NPT[i:i + 512]; NBR = X_[:, None] ^ MASKS1[None, :]; r_, c_ = np.nonzero(NIX[NBR] >= 0)
            if len(r_) == 0: continue
            e = net_b(X_[r_], NBR[r_, c_]); k = e <= REACH; rows.append(NIX[X_[r_[k]]]); cols.append(NIX[NBR[r_[k], c_[k]]]); vals.append(e[k].astype(np.float64))
        VM['value_edges'] = int(sum(len(v) for v in vals))
    if A.est != 'value':
        ab = np.array(sorted(MAPE), np.int64); rows.append(NIX[ab[:, 0]]); cols.append(NIX[ab[:, 1]]); vals.append(np.full(len(ab), GAPM)); VM['data_edges'] = int(len(ab))
    GRAPH = sparse_min(rows, cols, vals, nN); VM['nodes'] = nN; VM['edges'] = int(GRAPH.nnz)
    print(f'value map ({time.time()-t0:.0f}s): est {A.est}, edge masks {len(MASKS1)} (ham {A.vm_ham}), nodes {nN}, edges {GRAPH.nnz} (value {VM.get("value_edges", 0)}, data {VM.get("data_edges", 0)}), reach {REACH:.0f}', flush=True)
    if A.curve:  # error against hops (2026-12-24): composed cost and route length per node, against the true press count, the pooled value and the stitched network
        rc_ = np.random.default_rng(777 + A.seed); goals_ = [(t_, g_) for t_, _, g_, _ in EG] + [(0, int(x_)) for x_ in rc_.choice(NPT, A.curve, replace=False)]; CURVE = []
        for t_, g in goals_:
            eg = onehop_net(NPT, np.array([g]))[:, 0]
            if NIX[g] >= 0: eg[NIX[g]] = 1e-6
            k = np.isfinite(eg); col = csr_matrix((eg[k], (np.flatnonzero(k), np.zeros(int(k.sum()), int))), shape=(nN, 1))
            Gg = sp_vstack([sp_hstack([GRAPH, col]), csr_matrix((1, nN + 1))]).tocsr()
            D_, pred_ = sp_dijkstra(Gg.T.tocsr(), directed=True, indices=nN, return_predecessors=True); D_, pred_ = D_[:nN], pred_[:nN]
            fin_ = np.flatnonzero(np.isfinite(D_)); hops_ = np.full(nN, -1, np.int64)
            for n_ in fin_[np.argsort(D_[fin_])]: hops_[n_] = 1 if pred_[n_] == nN else hops_[pred_[n_]] + 1
            sub_ = fin_ if len(fin_) <= 3000 else rc_.choice(fin_, 3000, replace=False); sub_ = sub_[hops_[sub_] > 0]; bd_ = NPT[sub_]
            ex_ = EXC[bd_, 0].copy()
            for j_ in range(4): ex_[(ex_ < 0) & COV[bd_, j_]] = EXJ[j_][bd_[(ex_ < 0) & COV[bd_, j_]], 0]
            ok_ = ex_ >= 0; sub_, bd_, ex_ = sub_[ok_], bd_[ok_], ex_[ok_]
            pooled_ = steps(CEN, O[ex_], with_lights(O[ex_], g)); far_ = net('vstitch', bd_, np.full(len(bd_), g)); tru_ = true_to(g)[bd_]
            CURVE.append(dict(task=int(t_), goal=int(g), goal_is_node=bool(NIX[g] >= 0), n=int(len(sub_)), reachable=int(len(fin_)), hops=hops_[sub_].tolist(), composed=np.round(D_[sub_], 1).tolist(), true_presses=tru_.astype(int).tolist(), pooled=np.round(pooled_, 1).tolist(), netfar=np.round(far_, 1).tolist()))
            print(f'  curve goal {g} (task {t_}): {len(fin_)} reachable nodes, hops 1..{int(hops_[fin_].max()) if len(fin_) else 0}', flush=True)
        res['curve'] = CURVE; res['gap'] = GAPM; res['vmap'] = dict(VM); res['seconds'] = round(time.time() - t0); os.makedirs(os.path.expanduser('~/next_work/subgoal_teaching/results/vstitch'), exist_ok=True)
        json.dump(res, open(os.path.expanduser(f'~/next_work/subgoal_teaching/results/vstitch/vstitch_puzzlen{A.tag}_s{A.seed}.json'), 'w'), indent=1); print('CURVE DONE', flush=True); sys.exit(0)
    def vmap_dist(g):
        """D*(n) for every node: Dijkstra on the reversed graph from a virtual goal node; edge n -> goal = one-hop network(n, g) <= REACH in the goal's class, 1e-6 if g is a node"""
        if g not in VMD:
            eg = onehop_net(NPT, np.array([g]))[:, 0]
            if NIX[g] >= 0: eg[NIX[g]] = 1e-6
            k = np.isfinite(eg); col = csr_matrix((eg[k], (np.flatnonzero(k), np.zeros(int(k.sum()), int))), shape=(nN, 1))
            Gg = sp_vstack([sp_hstack([GRAPH, col]), csr_matrix((1, nN + 1))]).tocsr()
            if A.hop_cap > 0:  # hop-capped closure: D*(n) over routes of at most --hop_cap edges (Bellman-Ford from the goal, --hop_cap rounds)
                D_ = eg.astype(np.float64).copy(); co_ = GRAPH.tocoo(); r_, c_, v_ = co_.row, co_.col, co_.data
                for _ in range(A.hop_cap - 1):
                    Dn_ = D_.copy(); np.minimum.at(Dn_, r_, v_ + D_[c_]); D_ = Dn_
                VMD[g] = D_
            else: VMD[g] = sp_dijkstra(Gg.T.tocsr(), directed=True, indices=nN)[:nN]
            VM[f'goal_{g}_reachable_nodes'] = int(np.isfinite(VMD[g]).sum()); VM[f'goal_{g}_direct_edges'] = int(k.sum())
        return VMD[g]
    def vmap_pick(cur, g, W, H):
        """argmin over candidates w of hop(cur, w) + D*(w); for a board off the node set, D*(w) = min over its node neighbours of edge + D*, or the direct one-hop to g"""
        D = vmap_dist(g); one = np.isin(W, cur ^ MASKS1); W, H = W[one], H[one]  # one edge = one controller call
        if len(W) == 0: return None
        tot = np.full(len(W), np.inf); isn = NIX[W] >= 0
        if isn.any(): tot[isn] = D[NIX[W[isn]]]
        oth = ~isn
        if oth.any():
            Wo = W[oth]; NBR = Wo[:, None] ^ MASKS1[None, :]; r_, c_ = np.nonzero(NIX[NBR] >= 0); to = np.full(len(Wo), np.inf)
            if len(r_):
                e = net_b(Wo[r_], NBR[r_, c_]).astype(np.float64); e[e > REACH] = np.inf; np.minimum.at(to, r_, e + D[NIX[NBR[r_, c_]]])
            to = np.minimum(to, onehop_net(Wo, np.array([g]))[:, 0]); tot[oth] = to
        sc_ = H + tot
        return int(W[int(np.argmin(sc_))]) if np.isfinite(sc_).any() else None
def pick(arm, ob, cur, g, gob):
    if cur == g: return g
    if arm == 'vhybrid':
        # follow the map only where its path is no longer than the stitched value's own estimate (plus one press): a map path through sparse random-play data can be a long detour
        nx = map_step(cur, g)
        if nx is not None and MAPD[g][cur] * GAPM <= float(net('vstitch', np.array([cur]), np.array([g]))[0]) + GAPM: HYB['map'] += 1; return nx
        HYB['value'] += 1; arm = 'vstitch'
    W = cur ^ MASKS
    if arm in ('vcentral', 'vcstitch'):
        hop = steps(CEN, np.repeat(with_lights(ob, cur)[None], len(W), 0), with_lights(np.repeat(ob[None], len(W), 0), W))
    else:
        hop = local([cur], W)[0]; gap = ~np.isfinite(hop)
        if gap.any(): hop[gap] = net('vstitch', np.full(gap.sum(), cur), W[gap])
    ok = hop <= REACH
    if (W[ok] == g).any(): return g
    if not ok.any(): ok = hop <= np.min(hop) + 1e-6
    W, H = W[ok], hop[ok]
    if arm.startswith('vmap'):
        r_ = vmap_pick(cur, g, W, H)
        if r_ is not None: VM['plan'] += 1; return r_
        VM['fallback'] += 1; arm = 'vstitch'
    if arm in NETS: sc_ = net(arm, W, np.full(len(W), g)); here = float(net(arm, np.array([cur]), np.array([g]))[0])
    elif arm == 'vtable': sc_ = chained_to(W, g); here = float(chained_to([cur], g)[0])
    else: sc_ = steps(CEN, with_lights(np.repeat(ob[None], len(W), 0), W), np.repeat(gob[None], len(W), 0)); here = float(steps(CEN, ob[None], gob[None])[0])
    sc_ = np.where(np.isfinite(sc_), sc_, 1e6); prog = sc_ < here - A.progress * GAPM
    if prog.any(): return int(W[prog][int(np.argmin(H[prog]))])
    return int(W[int(np.argmin(sc_))])
# offline pick check: from the evaluation starts (real states) and from random covered configurations (exemplar states), one-press share and closer share
PK = {}
for t_, s_, g_, gob in EG:
    ob, _ = env.reset(options=dict(task_id=t_)); ob = np.asarray(ob, np.float32)
    for arm in ('vstitch', 'vcentral', 'vtable') + (('vhybrid',) if 'vhybrid' in A.arms else ()) + (('vmap',) if 'vmap' in A.arms else ()):
        cur = s_; path = [cur]
        for _ in range(16):
            if cur == g_: break
            cur = pick(arm, with_lights(ob, cur), cur, g_, gob); path.append(cur)
        tr_ = [int(true_to(g_)[c]) for c in path]; PK[f'{t_}_{arm}'] = tr_; print('trace task', t_, arm, 'presses to goal', tr_, flush=True)
res['trace'] = PK
lowf = jax.jit(lambda ag, ob, w: jnp.clip(ag.network.select('low_actor')(*ag.low_in(ob, w), temperature=0.0).mode(), -1, 1))
res['control'] = {}
for arm in [a_ for a_ in A.arms.split(',') if a_ and A.episodes]:
    per = []; eps = []
    for q in range(4):
        M = action_map(q, np.asarray(train['actions']).shape[-1]); sr = []
        for task in [int(t_) for t_ in A.tasks.split(',')]:
            for e in range(A.episodes):
                ob, info = env.reset(options=dict(task_id=task)); gob = np.asarray(info['goal'], np.float32); g = int(code(gob)); ob = np.asarray(ob, np.float32); cur = int(code(ob)); c0 = cur
                w = g if arm == 'direct' else pick(arm, ob, cur, g, gob); since = 0; npk = 1; done = False; n = 0
                while not done:
                    c_now = int(code(ob))
                    if arm != 'direct' and (c_now != cur or since >= A.hold): cur = c_now; w = pick(arm, ob, cur, g, gob); since = 0; npk += 1
                    a = np.asarray(lowf(AG[q], ob, bits(w))); ob, _, term, trunc, info = env.step(np.clip(M.T @ a, -1, 1)); ob = np.asarray(ob, np.float32); done = term or trunc; n += 1; since += 1
                sr.append(float(info['success'])); eps.append(dict(agent=q, task=task, success=int(info['success']), steps=n, picks=npk, start_presses=int(true_to(g)[c0]), end_presses=int(true_to(g)[int(code(ob))])))
        per.append(float(np.mean(sr)))
    res['control'][arm] = dict(per_agent=per, mean=float(np.mean(per)), worst=float(np.min(per)), per_task=[[float(np.mean([e_['success'] for e_ in eps if e_['agent'] == q and e_['task'] == t_])) for t_ in [int(x_) for x_ in A.tasks.split(',')]] for q in range(4)], episodes=eps)
    print('control', arm, {k: v for k, v in res['control'][arm].items() if k != 'episodes'}, f'({time.time()-t0:.0f}s)', flush=True)
res['hybrid_picks'] = dict(HYB); res['vmap'] = dict(VM); res['est'] = A.est; res['fit'] = FITQ; res['map_size'] = dict(boards=len(set(MAPADJ) | set(MAPREV)), transitions=len(MAPE)); res['seconds'] = round(time.time() - t0); os.makedirs(os.path.expanduser('~/next_work/subgoal_teaching/results/vstitch'), exist_ok=True)
json.dump(res, open(os.path.expanduser(f'~/next_work/subgoal_teaching/results/vstitch/vstitch_puzzlen{A.tag}_s{A.seed}.json'), 'w'), indent=1); print('DONE', flush=True)
