# Federated value stitching, first test (2026-12-20). Point medium maze, the 4 quadrant agents of the paper (results/region_rel, alone_*).
# Each agent's learned value V_j(s, g) is trusted only where the agent has data. Agent side: V_j and a coverage classifier c_j (own channel points
# vs uniform points in the maze box). Server side, no data: query points Z (uniform, covered by some agent) and bridge points B (covered by >= 2 agents);
#   D0(x, y)  = min over agents j covering both x and y of d_j(x, y)          (no chaining: best single agent)
#   D(b, g)   = Bellman-Ford over bridges: min(D0(b, g), min_b' d(b, b') + D(b', g))
#   Dst(z, g) = min(D0(z, g), min_b d(z, b) + D(b, g))                          (chained through overlaps)
# then a network D_theta(z, g) is fitted to Dst (the learned global value). Arms: vlocal (own value), vgraph (Dijkstra on the local values), vstitch (global net), vcentral (pooled agent's value, the centralised reference). Diagnostic: Spearman correlation with the true maze geodesic for pairs
# in different quadrants, and the share of pairs with a finite estimate. Usage: vstitch.py <seed> [--nz 2000 --nb 400]. Output results/vstitch/vstitch_s<seed>.json
import sys, os, json, time, argparse, numpy as np
ROOT = os.environ.get('OGFLEET_ROOT') or os.path.dirname(os.path.dirname(os.path.abspath(__file__))); IMPLS = os.path.join(ROOT, 'ext/ogbench/impls'); sys.path.insert(0, IMPLS); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import jax, jax.numpy as jnp, flax, optax
from utils.env_utils import make_env_and_datasets
from hiql_xy import HIQLXY, get_config
from regions import traj_bounds, region_runs, maze_centre, action_map, maze_cells_key
from scipy.stats import spearmanr
ap = argparse.ArgumentParser(); ap.add_argument('seed', type=int); ap.add_argument('--nz', type=int, default=2000); ap.add_argument('--nb', type=int, default=400)
ap.add_argument('--dir', default=os.path.join(ROOT, 'results/region_rel')); ap.add_argument('--step', type=int, default=100000)
ap.add_argument('--margin', type=float, default=2.0); ap.add_argument('--n_traj', type=int, default=400); ap.add_argument('--net_max', default='table', choices=['table', 'reach'], help='value map: longest edge the gap-filling network may add. table = the longest one-hop table edge (every result up to 2026-12-25); reach = one controller call, the mean reach of the fleet'); ap.add_argument('--trust', type=float, default=0.5); ap.add_argument('--arms', default='vlocal,vgraph,vstitch'); ap.add_argument('--vm_rad_mult', type=float, default=3.0, help='value map: only nodes within this many reach radii of the agent are candidates for the edge out of a candidate point (an edge of <= cutoff steps cannot reach farther)'); ap.add_argument('--cutoff', type=float, default=50.0, help='vgraph: edges only between points whose local step estimate is at most this'); ap.add_argument('--episodes', type=int, default=0, help='>0: control test, episodes per task per agent'); ap.add_argument('--tag', default='', help='suffix of the output file'); ap.add_argument('--fourier', type=int, default=0, help='global network: random Fourier input features (count; 0 = raw coordinates)'); ap.add_argument('--fsig', type=float, default=3.0, help='Fourier feature scale (per normalised unit)'); ap.add_argument('--fit_steps', type=int, default=20000); ap.add_argument('--lift_k', type=int, default=1, help='tables: average the step estimate over the k nearest body poses of the holder\'s data (ant; 1 = nearest only)'); ap.add_argument('--hop_max', type=float, default=0.0, help='readout: >0 keeps only candidates whose one-hop step estimate from the current point (covering agents\' values; the pooled value for the centralised arms) is at most this many steps (drops points across a thin wall)'); ap.add_argument('--tasks', default='1,2,3,4,5'); ap.add_argument('--reach_mult', type=float, default=1.0, help='control: candidate disc radius = this x the median 25-step displacement'); ap.add_argument('--skip_diag', action='store_true', help='skip the offline local-step and dead-end checks'); ap.add_argument('--env', default='pointmaze-medium-navigate-v0', help='pointmaze-medium-navigate-v0 or antmaze-medium-navigate-v0 (same layout)')
ap.add_argument('--agents', default='', help='mixed fleet (2026-12-24): dir:env:index:step per agent, comma separated (index = checkpoint alone_s<seed>_a<index> and quadrant); default: --dir/--env/--step for agents 0..3. With --agents there is no pooled reference'); ap.add_argument('--body_scale', action='store_true', help='mixed fleet: divide each agent\'s step estimates by its steps per channel unit (25 / median 25-step displacement of its own data) over the fleet mean of that ratio, so costs add in the unit of an average body'); ap.add_argument('--reach_per_agent', default='', help='comma list overriding --reach_mult per agent'); ap.add_argument('--hop_max_per_agent', default='', help='comma list overriding --hop_max per agent'); ap.add_argument('--curve', type=int, default=0, help='>0: error-against-hops dump (2026-12-24). Needs --episodes 1 (the value map is built in the control block). For the task goals and this many random named points: every node\'s composed cost, its hop count on the value map route, the true geodesic (maze cells), the pooled value and the stitched network, plus one-hop pairs with their geodesic for the step scale; saved to the JSON, then exit'); ap.add_argument('--fit', default='server', choices=['server', 'fedavg'], help='value map one-hop network: server = fitted on the server to the fleet one-hop table; fedavg = each agent fits its own one-hop table locally and the server averages weights (only weights cross)'); ap.add_argument('--fed_rounds', type=int, default=300); ap.add_argument('--fed_local', type=int, default=100); ap.add_argument('--fed_weight', default='n', choices=['n', 'uniform'])
ap.add_argument('--ask_q', type=float, default=0.1, help='vmap_ask: quantile of cost per channel unit used as the optimistic guess for a hop not asked yet'); ap.add_argument('--ask_fit', type=int, default=2000, help='vmap_ask, vmap_node: hops each agent sends up front, to fit the gap-filling network')
ap.add_argument('--promise', type=int, default=0, help='>0: rounds of the broken-promise test on the value map graph (needs vmap in --arms); one trip per agent and task per round')
ap.add_argument('--n_traj_for', default='', help='source trajectories per body where they differ from --n_traj: name=N,... matched against the env name (two-door world: the ball has shorter recordings)')
ap.add_argument('--withhold', type=float, default=0.0, help='each agent declines to answer about this share of the area it covers (2026-12-25). zone: one disc around a random covered point; scatter (control): random 1-unit cells')
ap.add_argument('--withhold_kind', default='zone', choices=['zone', 'scatter'])
ap.add_argument('--promise_modes', default='none,own,fleet,random', help='broken-promise arms, in order; body = failures are shared only between agents of the same body (two-door world)')
ap.add_argument('--fedv', default='', help='averaged channel-only value (st/fed_channel_value.py): directory holding <variant>_s<seed>.msgpack; arms fedv_<variant> and fedv_<variant>_hop')
A = ap.parse_args(); t0 = time.time(); GAMMA = 0.99
SPEC = [(d_, e_, int(i_), int(s_)) for d_, e_, i_, s_ in (x.split(':') for x in A.agents.split(','))] if A.agents else [(A.dir, A.env, q, A.step) for q in range(4)]
NA = len(SPEC)  # fleet size (2026-12-25: any number of agents; every earlier result has 4)
if 'doors' in A.agents + A.env: import bodyworld; bodyworld.install()
ENVS, TRS, OS, TMPLS, SRCS, BOUNDS = {}, {}, {}, {}, {}, {}
for d_, e_, i_, s_ in SPEC:  # one env, dataset and network template per body; the same layout for every body of a fleet
    if e_ in ENVS: continue
    env_, train_, _ = make_env_and_datasets(e_); ENVS[e_] = env_; TRS[e_] = train_; OS[e_] = np.asarray(train_['observations']); BOUNDS[e_] = traj_bounds(train_)
    cfg_ = get_config(); cfg_.rel_low = True; TMPLS[e_] = HIQLXY.create(0, OS[e_][:1], np.asarray(train_['actions'][:1]), cfg_); SRCS[e_] = np.random.default_rng(A.seed).permutation(len(BOUNDS[e_][1]))[:next((int(x.split('=')[1]) for x in A.n_traj_for.split(',') if x and x.split('=')[0] in e_), A.n_traj)]
ENV = SPEC[0][1]; env, train = ENVS[ENV], TRS[ENV]; starts, ends = BOUNDS[ENV]; O = OS[ENV]; XY = O[:, :2]; src = SRCS[ENV]; tmpl = TMPLS[ENV]
RM = [float(x) for x in A.reach_per_agent.split(',')] if A.reach_per_agent else [A.reach_mult] * len(SPEC); HM = [float(x) for x in A.hop_max_per_agent.split(',')] if A.hop_max_per_agent else [A.hop_max] * len(SPEC)
lo, hi = XY.min(0) - 0.5, XY.max(0) + 0.5
vf = jax.jit(lambda ag, s, g: ag.V(s, g))
from scipy.spatial import cKDTree
def make_lift(P):
    """Channel point (x-y) -> full state for the value: the nearest state of the holder's own data (rank-th nearest), x-y set to the point. Identity on point."""
    if P.shape[1] == 2: return lambda X, rank=0: np.asarray(X, np.float32)
    tree = cKDTree(P[:, :2])
    def lift(X, rank=0):
        X = np.asarray(X, np.float32); S_ = P[tree.query(X, k=rank + 1)[1].reshape(len(X), -1)[:, rank]].copy(); S_[:, :2] = X; return S_.astype(np.float32)
    return lift
def val(k, X, Y):
    """Step estimate of holder k (0..3 an agent, 'c' the pooled agent) from channel points X to Y (paired rows)."""
    ag, lf = (CEN, LIFTC) if k == 'c' else (AG[k], LIFT[k]); return steps(ag, lf(X), lf(Y)) / SCALE.get(k, 1.0)
def steps(ag, S, G):
    out = []
    for i in range(0, len(S), 65536):
        s_, g_ = S[i:i + 65536], G[i:i + 65536]; k_ = len(s_); P_ = max(256, 1 << (k_ - 1).bit_length())  # pad to a power of two: one jit compile per bucket, not per shape (the value map's variable-size node sets recompiled for hours and leaked memory, 2026-12-23)
        if P_ > k_: s_, g_ = np.concatenate([s_, np.repeat(s_[-1:], P_ - k_, 0)]), np.concatenate([g_, np.repeat(g_[-1:], P_ - k_, 0)])
        v = np.clip(np.asarray(vf(ag, s_, g_), np.float64)[:k_], -1 / (1 - GAMMA) * 0.999, 0.0); out.append(np.log(1 + (1 - GAMMA) * v) / np.log(GAMMA))
    return np.concatenate(out)
FEDV = {}
def fval(k, X, Y):
    """Step estimate of the averaged channel-only value (baseline 2026-12-25), same inversion as steps()."""
    if k not in FEDV:
        from utils.networks import GCValue
        net_ = GCValue(hidden_dims=(512, 512, 512), layer_norm=True, ensemble=True); p_ = flax.serialization.from_bytes(net_.init(jax.random.PRNGKey(0), jnp.zeros((1, 2)), jnp.zeros((1, 2))), open(f'{A.fedv}/{k}_s{A.seed}.msgpack', 'rb').read())
        FEDV[k] = jax.jit(lambda s, g: net_.apply(p_, s, g).mean(0))
    v = np.clip(np.asarray(FEDV[k](np.asarray(X, np.float32), np.asarray(Y, np.float32)), np.float64), -1 / (1 - GAMMA) * 0.999, 0.0); return np.log(1 + (1 - GAMMA) * v) / np.log(GAMMA)
# ---- agent side: value and coverage classifier
class MLP(flax.linen.Module):
    @flax.linen.compact
    def __call__(self, x):
        for h in (64, 64): x = jnp.tanh(flax.linen.Dense(h)(x))
        return flax.linen.Dense(1)(x)[..., 0]
def coverage(P, seed):
    rng = np.random.default_rng(seed); net = MLP(); p = net.init(jax.random.PRNGKey(seed), jnp.zeros((1, 2))); opt = optax.adam(3e-3); st = opt.init(p)
    sc = lambda X: (X - (lo + hi) / 2) / ((hi - lo) / 2)
    def loss(p, X, y): return optax.sigmoid_binary_cross_entropy(net.apply(p, sc(X)), y).mean()
    @jax.jit
    def upd(p, st, X, y): l, g = jax.value_and_grad(loss)(p, X, y); u, st = opt.update(g, st); return optax.apply_updates(p, u), st, l
    for _ in range(3000):
        Xp = P[rng.integers(0, len(P), 256)]; Xn = rng.uniform(lo, hi, (256, 2)); X = np.concatenate([Xp, Xn]).astype(np.float32); y = np.r_[np.ones(256), np.zeros(256)].astype(np.float32)
        p, st, l = upd(p, st, X, y)
    return lambda X: np.asarray(jax.nn.sigmoid(net.apply(p, sc(np.asarray(X, np.float32)))))
AG, COV, LIFT, AENV, LK, SPU = [], [], [], [], [], []
for q, (d_, e_, i_, s_) in enumerate(SPEC):
    tm_ = TMPLS[e_]; p = flax.serialization.from_bytes(tm_.network.params, open(f'{d_}/alone_s{A.seed}_a{i_}_step{s_}.msgpack', 'rb').read()); AG.append(tm_.replace(network=tm_.network.replace(params=p)))
    tr_ = TRS[e_]; st_, en_ = BOUNDS[e_]; O_ = OS[e_]; runs_ = region_runs(tr_, st_, en_, SRCS[e_], i_, A.margin, 20, maze_centre(e_)); idx = np.concatenate(runs_)
    COV.append(coverage(O_[idx, :2], A.seed * 10 + q)); LIFT.append(make_lift(O_[idx])); AENV.append(e_); LK.append(1 if e_.startswith(('pointmaze', 'balldoors')) else A.lift_k)
    SPU.append(25.0 / float(np.median(np.concatenate([np.linalg.norm(O_[r[25:], :2] - O_[r[:-25], :2], axis=1) for r in runs_ if len(r) > 25]))))  # steps per channel unit of this body
WITH = []
if A.withhold > 0:  # the withheld area leaves the agent's coverage, so the agent reports no hop that starts or ends there. Conservative: the shared readout denies it to the owner too.
    for q in range(NA):
        rw = np.random.default_rng(9000 + 10 * A.seed + q); Uw = rw.uniform(lo, hi, (40000, 2)).astype(np.float32); c0 = COV[q]; Pw = Uw[c0(Uw) > A.trust]
        if A.withhold_kind == 'zone':
            ce = Pw[rw.integers(len(Pw))]; rad = float(np.quantile(np.linalg.norm(Pw - ce, axis=1), A.withhold)); COV[q] = (lambda X, c0=c0, ce=ce, rad=rad: c0(X) * (np.linalg.norm(np.asarray(X, np.float32) - ce, axis=1) > rad)); WITH.append(dict(agent=q, centre=ce.astype(float).round(2).tolist(), radius=rad))
        else:
            H = rw.uniform(size=(64, 64)) < A.withhold; COV[q] = (lambda X, c0=c0, H=H: c0(X) * (~H[np.clip(np.floor(np.asarray(X)[:, 0] - lo[0]).astype(int), 0, 63), np.clip(np.floor(np.asarray(X)[:, 1] - lo[1]).astype(int), 0, 63)])); WITH.append(dict(agent=q, cells=int(H.sum())))
        WITH[-1]['share_withheld'] = float(1 - (COV[q](Pw) > A.trust).mean())
    print('withheld', WITH, flush=True)
SCALE = {q: SPU[q] / float(np.mean(SPU)) for q in range(len(SPEC))} if A.body_scale else {}
print(f'bodies: {[e_.split("-")[0] for e_ in AENV]}, steps per channel unit {np.round(SPU, 2).tolist()}, cost scale {SCALE if SCALE else "none"}', flush=True)
LIFTC = make_lift(O); CEN = None  # centralised reference (rule 3): the pooled agent, trained on every region's data, read out the same way (none for a mixed fleet)
if not A.agents and os.path.exists(f'{A.dir}/pooled_s{A.seed}_a0_step{A.step}.msgpack'):
    p = flax.serialization.from_bytes(tmpl.network.params, open(f'{A.dir}/pooled_s{A.seed}_a0_step{A.step}.msgpack', 'rb').read()); CEN = tmpl.replace(network=tmpl.network.replace(params=p))
print(f'agents and coverage ready ({time.time()-t0:.0f}s), centralised reference {"found" if CEN is not None else "missing"}', flush=True)
# ---- server side: query and bridge points, no agent data
rng = np.random.default_rng(1000 + A.seed); U = rng.uniform(lo, hi, (200000, 2)).astype(np.float32); C = np.stack([c(U) for c in COV], 1) > A.trust
Z = U[C.any(1)][:A.nz]; Bp = U[C.sum(1) >= 2][:A.nb]; CZ = np.stack([c(Z) for c in COV], 1) > A.trust; CB = np.stack([c(Bp) for c in COV], 1) > A.trust
def local(X, Y, CX, CY, central=False):
    """min over agents covering both endpoints of that agent's step estimate; inf where no agent covers both.
    central=True: the pooled agent is the only holder and covers every point some agent covers (the centralised reference of the same operator)."""
    D = np.full((len(X), len(Y)), np.inf)
    hold = [('c', CX.any(1), CY.any(1))] if central else [(j, CX[:, j], CY[:, j]) for j in range(NA)]
    for j, cx, cy in hold:
        ix, iy = np.flatnonzero(cx), np.flatnonzero(cy)
        if len(ix) == 0 or len(iy) == 0: continue
        ag, lf = (CEN, LIFTC) if j == 'c' else (AG[j], LIFT[j]); d = 0
        nk = (A.lift_k if O.shape[1] != 2 else 1) if j == 'c' else LK[j]
        for rk in range(nk):  # ant: mean over the k nearest body poses (paired ranks), less pose noise in the targets
            LX, LY = lf(X[ix], rk), lf(Y[iy], rk)
            d = d + np.concatenate([steps(ag, np.repeat(LX[a:a + 64], len(iy), 0), np.tile(LY, (len(LX[a:a + 64]), 1))) for a in range(0, len(ix), 64)]).reshape(len(ix), len(iy))
        d = d / nk / SCALE.get(j, 1.0)
        D[np.ix_(ix, iy)] = np.minimum(D[np.ix_(ix, iy)], d)
    return D
def chain(central=False):
    D0 = local(Z, Z, CZ, CZ, central); DZB = local(Z, Bp, CZ, CB, central); DBB = local(Bp, Bp, CB, CB, central); DBZ = local(Bp, Z, CB, CZ, central); DBBS[central] = DBB
    DB = DBZ.copy()
    for it in range(30):  # Bellman-Ford over bridges, goal set Z
        new = np.minimum(DB, np.min(DBB[:, :, None] + DB[None, :, :], axis=1))
        if np.allclose(new, DB, equal_nan=True): break
        DB = new
    return D0, np.minimum(D0, np.concatenate([np.min(DZB[i:i + 100, :, None] + DB[None, :, :], axis=1) for i in range(0, len(Z), 100)]))  # chunked: memory
DBBS = {}; DBG = {}
def chained_to(X, g, central=False):
    """The chained table evaluated online for one goal g (no network): min(one-hop(x, g), min_b one-hop(x, b) + D(b, g)), D(b, g) by Bellman-Ford over the bridges."""
    X = np.asarray(X, np.float32); g2 = np.asarray(g, np.float32)[None]; cg = np.stack([c(g2) for c in COV], 1) > A.trust; CX_ = np.stack([c(X) for c in COV], 1) > A.trust
    key = (central, tuple(np.round(g2[0], 3)))
    if key not in DBG:
        db = local(Bp, g2, CB, cg, central)[:, 0]
        for it in range(100):
            new = np.minimum(db, np.min(DBBS[central] + db[None, :], 1))
            if np.allclose(new, db, equal_nan=True): break
            db = new
        DBG[key] = db
    return np.minimum(local(X, g2, CX_, cg, central)[:, 0], np.min(local(X, Bp, CX_, CB, central) + DBG[key][None, :], 1))
D0, Dst = chain()
if CEN is not None: Dc0, Dcst = chain(True); print(f'centralised tables: finite Dc0 {np.isfinite(Dc0).mean():.2f}, chaining shortens {(Dcst < Dc0 - 1e-6).mean():.2f} of pairs', flush=True)
print(f'tables ready ({time.time()-t0:.0f}s): Z {len(Z)} B {len(Bp)}, finite D0 {np.isfinite(D0).mean():.2f} Dst {np.isfinite(Dst).mean():.2f}', flush=True)
# ---- learned global value D_theta(z, g) fitted to the chained targets
FB = np.random.default_rng(77).normal(0, A.fsig, (2, A.fourier)).astype(np.float32) if A.fourier else None  # shared by state and goal coordinates
class Glob(flax.linen.Module):
    @flax.linen.compact
    def __call__(self, x):
        if FB is not None:
            ps = [x[..., :2] @ FB, x[..., 2:] @ FB]; x = jnp.concatenate([x] + [f(p_) for p_ in ps for f in (jnp.sin, jnp.cos)], -1)
        for h in (256, 256, 256): x = jax.nn.gelu(flax.linen.Dense(h)(x))
        return flax.linen.Dense(1)(x)[..., 0]
sc = lambda X: (X - (lo + hi) / 2) / ((hi - lo) / 2)
gnet = Glob(); gopt = optax.adam(1e-3)
def gin(I): return np.concatenate([sc(Z[I[:, 0]]), sc(Z[I[:, 1]])], 1).astype(np.float32)
@jax.jit
def gupd(p, st, X, y):
    l, g = jax.value_and_grad(lambda p: ((gnet.apply(p, X) - y) ** 2).mean())(p); u, st = gopt.update(g, st); return optax.apply_updates(p, u), st, l
def fit(T, tr):
    gp = gnet.init(jax.random.PRNGKey(A.seed), jnp.zeros((1, 4))); gst = gopt.init(gp); r_ = np.random.default_rng(2000 + A.seed)
    for k in range(A.fit_steps):
        I = tr[r_.integers(0, len(tr), 1024)]; gp, gst, l = gupd(gp, gst, gin(I), (T[I[:, 0], I[:, 1]] / 100).astype(np.float32))
    return gp
fin = np.argwhere(np.isfinite(Dst)); tr = fin[rng.permutation(len(fin))]; ntr = int(0.9 * len(tr)); te = tr[ntr:]; tr = tr[:ntr]
gp = fit(Dst, tr); Dth = lambda I: np.asarray(gnet.apply(gp, gin(I))) * 100
NETS = {'vstitch': gp}
def holder_tables():
    """one one-hop table per agent on Z: its own step estimate on the pairs it covers both ends of (nothing pooled)"""
    out = np.full((NA, len(Z), len(Z)), np.inf)
    for j in range(NA):
        ix = np.flatnonzero(CZ[:, j])
        if len(ix) == 0: continue
        cj = np.zeros((len(ix), NA), bool); cj[:, j] = True; out[j][np.ix_(ix, ix)] = local(Z[ix], Z[ix], cj, cj)
    return out
def fit_fed(PH, lim):
    """FedAvg of the one-hop network: each round every agent runs --fed_local Adam steps on its own one-hop pairs (<= lim steps) from the global weights; the server averages the weights by pair count or uniformly."""
    trs = [np.argwhere(np.isfinite(T) & (T <= lim)) for T in PH]; act = [j for j in range(NA) if len(trs[j])]; n = np.array([len(trs[j]) for j in act], np.float64)
    w = n / n.sum() if A.fed_weight == 'n' else np.full(len(act), 1 / len(act))
    gp_ = gnet.init(jax.random.PRNGKey(A.seed), jnp.zeros((1, 4))); sts = {j: gopt.init(gp_) for j in act}; r_ = np.random.default_rng(2000 + A.seed)
    for rd in range(A.fed_rounds):
        ps, ls = [], []
        for j in act:
            pj, stj = gp_, sts[j]
            for k in range(A.fed_local):
                I = trs[j][r_.integers(0, len(trs[j]), 1024)]; pj, stj, l = gupd(pj, stj, gin(I), (PH[j][I[:, 0], I[:, 1]] / 100).astype(np.float32))
            ps.append(pj); sts[j] = stj; ls.append(float(l))
        gp_ = jax.tree_util.tree_map(lambda *xs: sum(wi * x for wi, x in zip(w, xs)), *ps)
        if rd % 50 == 0 or rd == A.fed_rounds - 1: print(f'  fedavg round {rd}: local losses {np.round(ls, 4).tolist()} ({time.time()-t0:.0f}s)', flush=True)
    print(f'fedavg one-hop network: pairs per agent {n.astype(int).tolist()}', flush=True); return gp_
if 'vmap' in A.arms:  # value map: a one-hop network fitted to the one-hop table D0 (pairs some agent covers both ends of), never to chained or far targets
    f0 = np.argwhere(np.isfinite(D0) & (D0 <= A.cutoff * 3))
    NETS['onehop'] = fit_fed(holder_tables(), A.cutoff * 3) if A.fit == 'fedavg' else fit(D0, f0[rng.permutation(len(f0))]); print(f'one-hop network ({A.fit}) fitted; fleet table has {len(f0)} pairs <= {A.cutoff * 3:.0f} steps', flush=True)
    pr_ = np.concatenate([np.asarray(gnet.apply(NETS['onehop'], gin(f0[i:i + 65536]))) * 100 for i in range(0, len(f0), 65536)]) if len(f0) else np.zeros(0)
    FITQ = dict(fit=A.fit, rmse_fleet_table=float(np.sqrt(np.mean((pr_ - D0[f0[:, 0], f0[:, 1]]) ** 2))) if len(f0) else None); print('one-hop fit', FITQ, flush=True)
if CEN is not None:  # centralised chaining check: the same chaining and fit applied to the pooled agent's value (vcstitch), and the fit alone without chaining (vcfit)
    allz = np.argwhere(np.isfinite(Dc0)); allz = allz[rng.permutation(len(allz))]
    NETS['vcfit'] = fit(Dc0, allz); NETS['vcstitch'] = fit(Dcst, allz)
print(f'networks fitted ({time.time()-t0:.0f}s)', flush=True)
# ---- diagnostic: true geodesic (maze cells, BFS) for pairs in different quadrants
cells = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'maze_cells.json'))); cells = cells[maze_cells_key(ENV, cells)]; u = cells['unit']  # one layout per maze size (medium: point, ant, humanoid; navigate and stitch); large and giant ant have their own entries
free = {(i, j): np.array(xy) for i, j, w, xy in cells['cells'] if not w}; keys = list(free); P = np.array([free[k] for k in keys])
import collections
def bfs(s):
    dist = {s: 0}; dq = collections.deque([s])
    while dq:
        c = dq.popleft()
        for di, dj in ((0, 1), (1, 0), (0, -1), (-1, 0)):
            n = (c[0] + di, c[1] + dj)
            if n in free and n not in dist: dist[n] = dist[c] + 1; dq.append(n)
    return dist
BF = {k: bfs(k) for k in keys}
cell = lambda X: [keys[i] for i in np.argmin(((X[:, None] - P[None]) ** 2).sum(-1), 1)]
cz = cell(Z); cen = np.array(maze_centre(ENV)); quad = ((Z[:, 0] > cen[0]).astype(int) + 2 * (Z[:, 1] > cen[1]).astype(int))
pairs = te[quad[te[:, 0]] != quad[te[:, 1]]]
allp = np.array([(i, j) for i in range(0, len(Z), 7) for j in range(3, len(Z), 11) if quad[i] != quad[j]])
truth = lambda I: np.array([BF[cz[i]].get(cz[j], np.nan) * u for i, j in I])
res = dict(cmd=' '.join(sys.argv), seed=A.seed, nz=len(Z), nb=len(Bp), trust=A.trust)
ests = [('one_hop_D0', lambda I: D0[I[:, 0], I[:, 1]]), ('chained_table', lambda I: Dst[I[:, 0], I[:, 1]]), ('chained_network', Dth)]
if CEN is not None:
    ests.append(('centralised_value', lambda I: val('c', Z[I[:, 0]], Z[I[:, 1]]))); ests.append(('centralised_chained_table', lambda I: Dcst[I[:, 0], I[:, 1]]))
    for k_ in ('vcfit', 'vcstitch'): ests.append((f'centralised_{k_}_network', lambda I, k_=k_: np.asarray(gnet.apply(NETS[k_], gin(I))) * 100))
for name, est in ests:
    e = est(allp); t = truth(allp); f = np.isfinite(e) & np.isfinite(t)
    res[name] = dict(finite_share=float(f.mean()), spearman=float(spearmanr(e[f], t[f])[0]) if f.sum() > 10 else None)
    res[name]['by_goal_quadrant'] = [float(spearmanr(e[f & (quad[allp[:, 1]] == q)], t[f & (quad[allp[:, 1]] == q)])[0]) if (f & (quad[allp[:, 1]] == q)).sum() > 10 else None for q in range(4)]
    print(name, res[name], flush=True)
# ---- local step quality (offline): from z toward g, the candidate each estimate picks within the mean reach, scored by the pooled agent's value
# (progress = Vc(z, g) - Vc(pick, g) in steps; higher is better) and by the true geodesic of the pick's cell (cells closer to g).
if CEN is not None and not A.skip_diag:
    disc0 = np.random.default_rng(5).normal(size=(96, 2)); disc0 = disc0 / np.linalg.norm(disc0, axis=1, keepdims=True) * np.sqrt(np.random.default_rng(6).uniform(0.05, 1, (96, 1)))
    rch = float(np.median(np.concatenate([np.linalg.norm(XY[r[25:]] - XY[r[:-25]], axis=1) for q in range(4) for r in region_runs(train, starts, ends, src, q, A.margin, 20, maze_centre(ENV)) if len(r) > 25])))
    rr = np.random.default_rng(9); LP = {}; far = [(i, j) for i, j in zip(rr.integers(0, len(Z), 4000), rr.integers(0, len(Z), 4000)) if BF[cz[i]].get(cz[j], 0) >= 2][:400]
    picks = {k: [] for k in ['vcentral'] + list(NETS) + (['vstitch_h', 'vcstitch_h'] if 'vcstitch' in NETS else [])}
    for i, j in far:
        z, g = Z[i], Z[j]; W = (z + rch * disc0).astype(np.float32); W = W[(np.stack([c(W) for c in COV], 1) > A.trust).any(1)]
        if len(W) == 0: continue
        G = np.repeat(g[None], len(W), 0).astype(np.float32); vc = val('c', W, G); base = float(val('c', z[None], g[None])[0]); gc = cell(g[None])[0]
        for k in picks:
            if k == 'vcentral': sc_ = vc
            elif k.endswith('_h'):
                hop = local(z[None].astype(np.float32), W, np.stack([c(z[None]) for c in COV], 1) > A.trust, np.stack([c(W) for c in COV], 1) > A.trust)[0] if k == 'vstitch_h' else val('c', np.repeat(z[None], len(W), 0).astype(np.float32), W)
                sc_ = np.where(np.isfinite(hop), hop, 1e4) + np.asarray(gnet.apply(NETS[k[:-2]], np.concatenate([sc(W), sc(G)], 1)))
            else: sc_ = np.asarray(gnet.apply(NETS[k], np.concatenate([sc(W), sc(G)], 1)))
            w = int(np.argmin(sc_)); picks[k].append((base - vc[w], BF[cell(W[w:w + 1])[0]].get(gc, np.nan) - BF[cz[i]].get(gc, np.nan)))
    for k, v in picks.items():
        v = np.array(v, float); LP[k] = dict(progress_steps=float(np.nanmean(v[:, 0])), cells_closer=float(np.nanmean(v[:, 1] < 0)), cells_farther=float(np.nanmean(v[:, 1] > 0)), n=len(v))
        print('local step', k, LP[k], flush=True)
    res['local_step'] = LP; res['local_reach'] = rch
# ---- dead ends: for each task goal, maze cells (covered by some agent, not the goal cell) where the estimate is a local minimum over the 4 neighbour cells.
# A dead end traps the greedy readout. Estimates: the fitted networks, the chained tables evaluated online (no network), the one-hop table, the pooled value.
if CEN is not None and not A.skip_diag:
    cov_cell = (np.stack([c(P.astype(np.float32)) for c in COV], 1) > A.trust).any(1); DE = {}
    for task in range(1, 6):
        _, info = env.reset(options=dict(task_id=task), seed=0); g = np.asarray(info['goal'], np.float32)[:2]; gc = cell(g[None])[0]; G = np.repeat(g[None], len(P), 0).astype(np.float32)
        Pf = P.astype(np.float32); cg = np.stack([c(g[None]) for c in COV], 1) > A.trust; CP = np.stack([c(Pf) for c in COV], 1) > A.trust
        E = {k: np.asarray(gnet.apply(NETS[k], np.concatenate([sc(Pf), sc(G)], 1))) * 100 for k in NETS}
        E['chained_table'] = chained_to(Pf, g); E['centralised_chained_table'] = chained_to(Pf, g, True); E['one_hop'] = local(Pf, g[None], CP, cg)[:, 0]; E['vcentral'] = val('c', Pf, G)
        for k, v in E.items():
            v = np.where(cov_cell, v, np.inf); kidx = {kk: i for i, kk in enumerate(keys)}; mins = []
            for i, kk in enumerate(keys):
                if kk == gc or not np.isfinite(v[i]): continue
                nb = [kidx[(kk[0] + a, kk[1] + b)] for a, b in ((0, 1), (1, 0), (0, -1), (-1, 0)) if (kk[0] + a, kk[1] + b) in kidx]
                if all(v[n] >= v[i] for n in nb): mins.append(P[i].round(1).tolist())
            DE.setdefault(k, []).append(dict(task=task, n_minima=len(mins), cells=mins, finite=int(np.isfinite(v).sum())))
    res['dead_ends'] = DE
    for k, v in DE.items(): print('dead ends', k, [d['n_minima'] for d in v], v[0]['cells'], flush=True)
# ---- control: the agent's private low-level controller is handed the candidate within reach that minimises the value estimate to the goal
if A.episodes:
    lowf = jax.jit(lambda ag, ob, w: jnp.clip(ag.network.select('low_actor')(*ag.low_in(ob, w), temperature=0.0).mode(), -1, 1))
    globn = jax.jit(lambda p, X: gnet.apply(p, X) * 100)
    disc = np.random.default_rng(5).normal(size=(96, 2)); disc = disc / np.linalg.norm(disc, axis=1, keepdims=True) * np.sqrt(np.random.default_rng(6).uniform(0.05, 1, (96, 1)))
    REACH = []
    for q, (d_, e_, i_, s_) in enumerate(SPEC):
        tr_ = TRS[e_]; st_, en_ = BOUNDS[e_]; XY_ = OS[e_][:, :2]
        idx = region_runs(tr_, st_, en_, SRCS[e_], i_, A.margin, 20, maze_centre(e_)); dd = [np.linalg.norm(XY_[r[25:]] - XY_[r[:-25]], axis=1) for r in idx if len(r) > 25]
        REACH.append(RM[q] * float(np.median(np.concatenate(dd))))
    def pick(arm, q, z, g):
        if np.linalg.norm(g - z) <= REACH[q]: return g
        W = (z + REACH[q] * disc).astype(np.float32); ok = (np.stack([c(W) for c in COV], 1) > A.trust).any(1)  # every arm, the centralised one included, picks only candidates some agent's data covers (keeps wall points out)
        if not ok.any(): return g
        W = W[ok]; G = np.repeat(g[None], len(W), 0).astype(np.float32)
        if arm in ('vmap_ask', 'vmap_node'): return ask_pick(arm, q, z, g)
        if HM[q] > 0 and arm not in ('vgraph', 'vlocal'):
            hp = fval(arm[5:].replace('_hop', ''), np.repeat(z[None], len(W), 0), W) if arm.startswith('fedv_') else val('c', np.repeat(z[None], len(W), 0).astype(np.float32), W) if arm in ('vcentral', 'vcentral_hop', 'vcfit', 'vcstitch', 'vctable') else local(z[None].astype(np.float32), W, np.stack([c(z[None]) for c in COV], 1) > A.trust, np.stack([c(W) for c in COV], 1) > A.trust)[0]
            keep = hp <= HM[q]
            if keep.any(): W, G = W[keep], G[keep]
        if arm == 'vmap':
            CW = np.stack([c(W) for c in COV], 1) > A.trust; hp_ = local(z[None].astype(np.float32), W, np.stack([c(z[None]) for c in COV], 1) > A.trust, CW)[0]; gp_ = ~np.isfinite(hp_)
            if gp_.any(): hp_[gp_] = net_ok(onehop_net(z[None], W), z[None], W)[0][gp_]
            r_ = vmap_pick(z, g, W, hp_, A.vm_rad_mult * REACH[q])
            if r_ is not None: VM['plan'] += 1; return r_.astype(np.float32)
            VM['fallback'] += 1; return W[int(np.argmin(np.asarray(globn(NETS['vstitch'], np.concatenate([sc(W), sc(G)], 1)))))]
        if arm == 'vgraph':
            dist = graph_dist(g); near = np.linalg.norm(NP - z, axis=1) <= REACH[q]; near &= np.isfinite(dist)
            return NP[near][int(np.argmin(dist[near]))].astype(np.float32) if near.any() else g
        if arm in ('vstitch_h', 'vcstitch_h'):  # one-step lookahead: hop cost from z to w (covering agents' values, or the pooled value) + the global network from w to g
            dg = np.asarray(globn(NETS[arm[:-2]], np.concatenate([sc(W), sc(G)], 1)))
            if arm == 'vstitch_h': hop = local(z[None].astype(np.float32), W, np.stack([c(z[None]) for c in COV], 1) > A.trust, np.stack([c(W) for c in COV], 1) > A.trust)[0]
            else: hop = val('c', np.repeat(z[None], len(W), 0).astype(np.float32), W)
            sc_ = np.where(np.isfinite(hop), hop, 1e4) + dg
        elif arm in NETS: sc_ = np.asarray(globn(NETS[arm], np.concatenate([sc(W), sc(G)], 1)))  # vstitch, vcfit, vcstitch: a fitted global network
        elif arm == 'vcentral': sc_ = val('c', W, G)  # the pooled agent's value
        elif arm == 'vcentral_hop': sc_ = val('c', np.repeat(z[None], len(W), 0).astype(np.float32), W) + val('c', W, G)  # control (2026-12-25): the pooled value with the same hop term the value map's readout has
        elif arm.startswith('fedv_'):  # averaged channel-only value, read like vcentral, or with the hop term (_hop)
            k_ = arm[5:].replace('_hop', ''); sc_ = fval(k_, W, G) + (fval(k_, np.repeat(z[None], len(W), 0), W) if arm.endswith('_hop') else 0)
        elif arm in ('vtable', 'vctable'): sc_ = chained_to(W, g, arm == 'vctable')  # the chained table itself, no network (federated, or on the pooled value)
        else: sc_ = val(q, W, G)  # vlocal: the agent's own value only
        return W[int(np.argmin(sc_))]
    from scipy.sparse.csgraph import dijkstra
    NP = np.concatenate([Z, Bp]); CN = np.concatenate([CZ, CB]); WNN = local(NP, NP, CN, CN); WNN[WNN > A.cutoff] = np.inf; np.fill_diagonal(WNN, np.inf)
    GRAPH = {}
    def graph_dist(g):
        key = tuple(np.round(g, 3))
        if key not in GRAPH:  # graph on the same local values (SoRB-style): Dijkstra from every node to the goal
            cg = np.stack([c(g[None]) for c in COV], 1) > A.trust; dg = local(NP, g[None].astype(np.float32), CN, cg)[:, 0]; dg[dg > A.cutoff] = np.inf
            M_ = np.full((len(NP) + 1, len(NP) + 1), np.inf); M_[:len(NP), :len(NP)] = WNN; M_[:len(NP), -1] = dg
            M_[~np.isfinite(M_)] = 0; GRAPH[key] = dijkstra(M_.T, directed=True, indices=len(NP))[:len(NP)]
        return GRAPH[key]
    # ---- value map (vmap, 2026-12-23): the composition operator with the value estimator and the planner readout. Nodes: the named points Z u B. Edge cost:
    #      the fleet's one-hop table where an agent covers both ends, else the one-hop network; kept if <= --cutoff steps. Server: Dijkstra to the goal (goal edges
    #      by the same rule). Agent: among its candidates w within reach, argmin hop(z, w) + D*(w), D*(w) through the cheapest network edge w -> n <= cutoff or directly w -> g.
    VM = {}; VMD = {}
    if 'vmap' in A.arms:
        def onehop_net(X, Y):
            X, Y = np.asarray(X, np.float32), np.asarray(Y, np.float32); n_, m_ = len(X), len(Y)
            I = np.concatenate([sc(np.repeat(X, m_, 0)), sc(np.tile(Y, (n_, 1)))], 1).astype(np.float32); out = []
            for i in range(0, len(I), 65536):
                x_ = I[i:i + 65536]; k_ = len(x_); P_ = max(1024, 1 << (k_ - 1).bit_length())
                if P_ > k_: x_ = np.concatenate([x_, np.repeat(x_[-1:], P_ - k_, 0)])
                out.append(np.asarray(globn(NETS['onehop'], x_))[:k_])
            E = np.concatenate(out).reshape(n_, m_).astype(np.float64); E[E > A.cutoff] = np.inf; return E
        # network-edge rule (2026-12-24, after seed 2 of the point maze): the one-hop network is trusted only inside the fleet table's own support. A network edge
        # needs a cost of at least one step and a channel displacement no larger than any pair the fleet's table joins within the cutoff. Without it the network,
        # fitted on pairs <= cutoff steps, extrapolated to negative costs for pairs 20 units apart (seed 2: -11 steps through three walls) and Dijkstra routed through walls.
        _Dnn = np.linalg.norm(NP[:, None] - NP[None], axis=-1); NET_DMAX = float(np.mean(REACH)) if A.net_max == 'reach' else float(_Dnn[np.isfinite(WNN)].max()); del _Dnn
        def net_ok(E, X, Y):
            E = np.asarray(E, np.float64).copy(); d_ = np.linalg.norm(np.asarray(X, np.float64)[:, None] - np.asarray(Y, np.float64)[None], axis=-1); E[(E < 1.0) | (d_ > NET_DMAX)] = np.inf; return E
        WVM = WNN.copy(); gap = ~np.isfinite(WVM); En = net_ok(onehop_net(NP, NP), NP, NP); WVM[gap] = En[gap]; WVM[WVM > A.cutoff] = np.inf; np.fill_diagonal(WVM, np.inf)
        if os.environ.get('VMAP_DUMP'):  # diagnostic (2026-12-24): save the value-map graph and the task endpoints for an offline wall check; no effect on runs without the variable
            _T = {}
            for _t in [int(t_) for t_ in A.tasks.split(',')]:
                _ob, _info = env.reset(options=dict(task_id=_t), seed=0); _g = np.asarray(_info['goal'], np.float32)[:2]
                _cg = np.stack([c(_g[None]) for c in COV], 1) > A.trust; _dg = local(NP, _g[None].astype(np.float32), CN, _cg)[:, 0]; _gp = ~np.isfinite(_dg); _dgn = onehop_net(NP, _g[None])[:, 0]
                _T[f'start_{_t}'] = np.asarray(_ob[:2], float); _T[f'goal_{_t}'] = _g; _T[f'dg_table_{_t}'] = _dg; _T[f'dg_net_{_t}'] = _dgn
            np.savez(os.environ['VMAP_DUMP'], NP=NP, WNN=WNN, WVM=WVM, nZ=len(Z), CN=CN, reach=np.asarray(REACH), cutoff=A.cutoff, **_T); print('VMAP_DUMP written', os.environ['VMAP_DUMP'], flush=True)
            if os.environ.get('VMAP_DUMP_EXIT'): sys.exit(0)
        VM = dict(nodes=int(len(NP)), table_edges=int(np.isfinite(WNN).sum()), edges=int(np.isfinite(WVM).sum()), cutoff=A.cutoff, net_dmax=NET_DMAX, net_rule='cost >= 1 step and displacement <= table max', plan=0, fallback=0)
        print(f"value map: {VM['nodes']} nodes, {VM['table_edges']} table edges, {VM['edges']} edges with the one-hop network, cutoff {A.cutoff}, network edges within {NET_DMAX:.2f} channel units", flush=True)
        if A.curve:  # error against hops (2026-12-24): composed cost and route length per node, against the true geodesic, the pooled value and the stitched network
            rc_ = np.random.default_rng(777 + A.seed); goals_ = []
            for _t in [int(t_) for t_ in A.tasks.split(',')]:
                _ob, _info = env.reset(options=dict(task_id=_t), seed=0); goals_.append((_t, np.asarray(_info['goal'], np.float32)[:2]))
            goals_ += [(0, Z[i_]) for i_ in rc_.choice(len(Z), A.curve, replace=False)]; cnp_ = cell(NP); CURVE = []
            for t_, g in goals_:
                cg = np.stack([c(g[None]) for c in COV], 1) > A.trust; dg = local(NP, g[None].astype(np.float32), CN, cg)[:, 0]; gp_ = ~np.isfinite(dg); dg[gp_] = net_ok(onehop_net(NP, g[None]), NP, g[None])[:, 0][gp_]; dg[dg > A.cutoff] = np.inf
                M_ = np.full((len(NP) + 1, len(NP) + 1), np.inf); M_[:len(NP), :len(NP)] = WVM; M_[:len(NP), -1] = dg; M_[~np.isfinite(M_)] = 0
                D_, pred_ = dijkstra(M_.T, directed=True, indices=len(NP), return_predecessors=True); D_, pred_ = D_[:len(NP)], pred_[:len(NP)]
                fin_ = np.flatnonzero(np.isfinite(D_)); hops_ = np.full(len(NP), -1, np.int64)
                for n_ in fin_[np.argsort(D_[fin_])]: hops_[n_] = 1 if pred_[n_] == len(NP) else hops_[pred_[n_]] + 1
                gc_ = cell(g[None])[0]; tru_ = np.array([BF[c_].get(gc_, np.nan) for c_ in cnp_], float) * u; sub_ = fin_[(hops_[fin_] > 0) & np.isfinite(tru_[fin_])]
                if len(sub_) == 0: print(f'  curve goal {np.round(g, 1).tolist()} (task {t_}): no reachable node with a finite geodesic, skipped', flush=True); continue
                G_ = np.repeat(g[None], len(sub_), 0).astype(np.float32); pooled_ = val('c', NP[sub_], G_) if CEN is not None else np.full(len(sub_), np.nan); far_ = np.asarray(gnet.apply(NETS['vstitch'], np.concatenate([sc(NP[sub_]), sc(G_)], 1))) * 100
                CURVE.append(dict(task=int(t_), goal=g.astype(float).round(2).tolist(), n=int(len(sub_)), reachable=int(len(fin_)), hops=hops_[sub_].tolist(), composed=np.round(D_[sub_], 1).tolist(), true_geo=np.round(tru_[sub_], 2).tolist(), pooled=np.round(pooled_, 1).tolist(), netfar=np.round(far_, 1).tolist()))
                print(f'  curve goal {np.round(g, 1).tolist()} (task {t_}): {len(fin_)} reachable nodes, hops 1..{int(hops_[fin_].max()) if len(fin_) else 0}', flush=True)
            f1_ = np.argwhere(np.isfinite(WNN)); f1_ = f1_[rc_.choice(len(f1_), min(5000, len(f1_)), replace=False)]
            res['curve'] = CURVE; res['onehop_scale'] = dict(table=np.round(WNN[f1_[:, 0], f1_[:, 1]], 1).tolist(), geo=[round(BF[cnp_[i_]].get(cnp_[j_], np.nan) * u, 2) if cnp_[j_] in BF[cnp_[i_]] else None for i_, j_ in f1_], unit=u); res['vmap'] = dict(VM); res['reach'] = REACH; res['seconds'] = round(time.time() - t0)
            os.makedirs(os.path.join(ROOT, 'results/vstitch'), exist_ok=True); json.dump(res, open(os.path.join(ROOT, f'results/vstitch/vstitch{A.tag}_s{A.seed}.json'), 'w'), indent=1); print('CURVE DONE', flush=True); sys.exit(0)
        def vmap_dist(g):
            key = tuple(np.round(g, 3))
            if key not in VMD:
                cg = np.stack([c(g[None]) for c in COV], 1) > A.trust; dg = local(NP, g[None].astype(np.float32), CN, cg)[:, 0]; gp_ = ~np.isfinite(dg); dg[gp_] = net_ok(onehop_net(NP, g[None]), NP, g[None])[:, 0][gp_]; dg[dg > A.cutoff] = np.inf
                M_ = np.full((len(NP) + 1, len(NP) + 1), np.inf); M_[:len(NP), :len(NP)] = WVM; M_[:len(NP), -1] = dg; M_[~np.isfinite(M_)] = 0
                VMD[key] = dijkstra(M_.T, directed=True, indices=len(NP))[:len(NP)]; VM[f'goal_{key}_reachable_nodes'] = int(np.isfinite(VMD[key]).sum())
            return VMD[key]
        def vmap_pick(z, g, W, H, rad):
            """edges w -> n and w -> g: the fleet's table where an agent covers both ends (the agents' own value estimates, which see walls), the one-hop network only where no agent does; nodes farther than rad from z are not evaluated"""
            D = vmap_dist(g); near = np.flatnonzero((np.linalg.norm(NP - z, axis=1) <= rad) & np.isfinite(D))
            if len(near) == 0: return None
            CW = np.stack([c(W) for c in COV], 1) > A.trust; E = local(W, NP[near], CW, CN[near]); gp_ = ~np.isfinite(E)
            if gp_.any(): E[gp_] = net_ok(onehop_net(W, NP[near]), W, NP[near])[gp_]
            E[E > A.cutoff] = np.inf; tot = np.min(E + D[near][None, :], 1)
            cg = np.stack([c(g[None]) for c in COV], 1) > A.trust; eg = local(W, g[None].astype(np.float32), CW, cg)[:, 0]; gp_ = ~np.isfinite(eg)
            if gp_.any(): eg[gp_] = net_ok(onehop_net(W, g[None]), W, g[None])[:, 0][gp_]
            eg[eg > A.cutoff] = np.inf; tot = np.minimum(tot, eg); sc_ = H + tot
            return W[int(np.argmin(sc_))] if np.isfinite(sc_).any() else None
    if 'vmap_ask' in A.arms or 'vmap_node' in A.arms:
        # ---- request version (2026-12-25, owner: the server mediates what agents ask and publish). The server holds the named points, one coverage bit per agent and point, the
        #      cost per unit (--ask_q quantile) and --ask_fit sampled hops per agent. A hop some agent covers at both ends is guessed at rate * length until asked; it is asked only when
        #      it lies on the best route from where the agent stands (lazy shortest paths, Dellin and Srinivasa 2016). A hop nobody covers comes from the network, up to one mean controller
        #      reach. Subgoal = first named point of the route, within reach. vmap_node: control, same graph and readout with every hop known from the start.
        from scipy.sparse import csr_matrix
        nN = len(NP); BIG = 1e9; Dn_ = np.linalg.norm(NP[:, None].astype(np.float64) - NP[None], axis=-1); RM_ = float(np.mean(REACH)); cov2_ = (CN.astype(int) @ CN.T.astype(int)) > 0; both_ = cov2_ & (Dn_ <= RM_); np.fill_diagonal(both_, False); f_ = np.isfinite(WNN) & both_  # hops no longer than one mean controller call, so the next point of a route is always within reach (the first version allowed hops up to --cutoff steps, and the agent stopped at points whose next hop was out of reach)
        RATE = float(np.quantile(WNN[f_] / np.maximum(Dn_[f_], 1e-6), A.ask_q)); rs_ = np.random.default_rng(4000 + A.seed); pk_ = []
        for j_ in range(NA):
            p_ = np.argwhere(CZ[:, j_][:, None] & CZ[:, j_][None] & np.isfinite(D0) & (D0 <= A.cutoff * 3)); pk_.append(p_[rs_.permutation(len(p_))[:A.ask_fit]])
        NETS['ask'] = fit(D0, np.concatenate(pk_))
        def fill(X, Y):
            X, Y = np.asarray(X, np.float32), np.asarray(Y, np.float32); d_ = np.linalg.norm(X[:, None] - Y[None], axis=-1); E = np.full(d_.shape, np.inf); I = np.argwhere(d_ <= RM_)
            for i in range(0, len(I), 65536):
                k_ = I[i:i + 65536]; x_ = np.concatenate([sc(X[k_[:, 0]]), sc(Y[k_[:, 1]])], 1).astype(np.float32); P_ = max(1024, 1 << (len(k_) - 1).bit_length()); x_ = np.concatenate([x_, np.repeat(x_[-1:], P_ - len(k_), 0)]); E[k_[:, 0], k_[:, 1]] = np.asarray(globn(NETS['ask'], x_))[:len(k_)]
            E[(E < 1.0) | (E > A.cutoff)] = np.inf; return E
        TRUE = np.where(both_, WNN, np.where(cov2_, np.inf, fill(NP, NP))); np.fill_diagonal(TRUE, np.inf); EST = np.where(both_, np.maximum(RATE * Dn_, 1e-3), TRUE); EST[EST > A.cutoff] = np.inf; ASKED = set(); LG = {}
        ASK = {k_: dict(asked_hops=0, asked_goal=0, asked_first=0, picks=0, rounds=0, capped=0, noroute=0) for k_ in ('vmap_ask', 'vmap_node')}; res['ask'] = dict(rate=RATE, up_front_hops=int(sum(map(len, pk_))), coverage_bits=int(NA * nN), all_pairs=int(both_.sum()), stats=ASK)
        print(f"request map: {nN} points, rate {RATE:.2f}, {int(both_.sum())} askable hops, {res['ask']['up_front_hops']} sent up front", flush=True)
        class Lazy:  # one per arm and goal; edges reversed so that one Dijkstra from the goal gives every point's cost to go
            def __init__(self, arm, g):
                self.arm, self.v = arm, None; g2 = np.asarray(g, np.float32)[None]; cg = (np.stack([c(g2) for c in COV], 1) > A.trust); self.dgT = local(NP, g2, CN, cg)[:, 0]; self.dgT[self.dgT > A.cutoff] = np.inf; ng_ = np.linalg.norm(NP - g2, axis=1) <= RM_; bg = (CN & cg).any(1); fg = np.where(bg, np.inf, fill(NP, g2)[:, 0]); bg &= ng_; self.dgT[~ng_] = np.inf
                self.dgT = np.where(bg, self.dgT, fg); est = self.dgT if arm == 'vmap_node' else np.where(bg, np.maximum(RATE * np.linalg.norm(NP - g2, axis=1), 1e-3), fg); est = np.where(est > A.cutoff, np.inf, est); self.bg = bg; self.gask = set()
                M = np.full((nN + 1, nN + 1), np.inf); M[:nN, :nN] = (TRUE if arm == 'vmap_node' else EST).T; M[nN, :nN] = est; I, J = np.nonzero(np.isfinite(M)); self.m = csr_matrix((M[I, J], (I, J)), shape=(nN + 1, nN + 1)); self.m.sort_indices()
            def set(self, a, b, val_):  # cost of hop a -> b
                lo_, hi_ = self.m.indptr[b], self.m.indptr[b + 1]; k_ = lo_ + np.searchsorted(self.m.indices[lo_:hi_], a)
                if k_ < hi_ and self.m.indices[k_] == a: self.m.data[k_] = val_ if np.isfinite(val_) else BIG; self.v = None
            def solve(self):
                if self.v is None: self.v = dijkstra(self.m, directed=True, indices=nN, return_predecessors=True)
                return self.v
        def ask_pick(arm, q, z, g):
            key = (arm, tuple(np.round(g, 3))); S_ = ASK[arm]; S_['picks'] += 1
            if key not in LG: LG[key] = Lazy(arm, g)
            L_ = LG[key]; near = np.flatnonzero(np.linalg.norm(NP - z, axis=1) <= REACH[q])
            if len(near) == 0: S_['noroute'] += 1; return g
            cz_ = np.stack([c(z[None]) for c in COV], 1) > A.trust; true1 = local(z[None].astype(np.float32), NP[near], cz_, CN[near])[0]; h_ = (CN[near] & cz_).any(1); true1 = np.where(h_, true1, fill(z[None], NP[near])[0]); true1[true1 > (HM[q] if HM[q] > 0 else A.cutoff)] = np.inf
            hop = true1.copy() if arm == 'vmap_node' else np.where(h_, np.maximum(RATE * np.linalg.norm(NP[near] - z, axis=1), 1e-3), true1); known = ~h_
            def step(i, p_):  # the first point of the route that is a real step away (more than 0.3 of the reach)
                a = int(near[i])
                while a != nN and np.linalg.norm(NP[a] - z) <= 0.3 * REACH[q]: a = int(p_[a])
                return np.asarray(g, np.float32) if a == nN else NP[a].astype(np.float32)
            for it in range(300):
                d_, p_ = L_.solve(); tot = hop + d_[near]; i = int(np.argmin(tot))
                if not tot[i] < BIG: S_['noroute'] += 1; return g
                if arm == 'vmap_node': return step(i, p_)
                new = False; S_['rounds'] += 1
                if not known[i]: hop[i] = true1[i]; known[i] = True; new = True; S_['asked_first'] += int(not CN[near[i], q] or not cz_[0, q])  # free when the agent's own value answers
                a = int(near[i])
                while a != nN:
                    b = int(p_[a])
                    if b == nN:
                        if L_.bg[a] and a not in L_.gask: L_.gask.add(a); S_['asked_goal'] += 1; L_.set(a, nN, L_.dgT[a]); new = True
                    elif both_[a, b] and (a, b) not in ASKED:
                        ASKED.add((a, b)); S_['asked_hops'] += 1; EST[a, b] = TRUE[a, b]; new = True
                        for k_, l_ in LG.items():
                            if k_[0] == 'vmap_ask': l_.set(a, b, TRUE[a, b])
                    a = b
                if not new: return step(i, p_)
            S_['capped'] += 1; return step(i, p_)
    if A.promise:
        # ---- broken promises (2026-12-25, owner: "Yes both"). The unchanged value map graph (table hops plus network hops up to the longest table hop). An agent follows the route point to point,
        #      heading straight for the next point, at most one reach at a time. If it moved less than 0.3 of its reach in 100 steps, the promise "from here to that point" is broken: every hop
        #      that starts within half a mean reach of here and ends within half a mean reach of that point is withdrawn, and the agent plans again within the trip.
        #      none = never withdraw; own = each agent withdraws only what it broke itself; fleet = everyone withdraws it; random = fleet, but the withdrawn hop is a random table or network hop
        #      of similar length (noise control). Same starts in every arm.
        from scipy.sparse import csr_matrix
        nN = len(NP); BIG = 1e9; RAD = 0.5 * float(np.mean(REACH)); BI, BJ = np.nonzero(np.isfinite(WVM)); BL = np.linalg.norm(NP[BI] - NP[BJ], axis=1); PR = {}; goals_p = {}
        class Pmap:
            def __init__(self, g):
                g2 = np.asarray(g, np.float32)[None]; cg = np.stack([c(g2) for c in COV], 1) > A.trust; dg = local(NP, g2, CN, cg)[:, 0]; gp_ = ~np.isfinite(dg); dg[gp_] = net_ok(onehop_net(NP, g2), NP, g2)[:, 0][gp_]; dg[dg > A.cutoff] = np.inf
                M = np.full((nN + 1, nN + 1), np.inf); M[:nN, :nN] = WVM.T; M[nN, :nN] = dg; I, J = np.nonzero(np.isfinite(M)); self.m = csr_matrix((M[I, J], (I, J)), shape=(nN + 1, nN + 1)); self.I, self.J = I, J; self.P = np.concatenate([NP, g2]); self.v = None; self.n = 0
            def drop(self, z, t):
                k = (np.linalg.norm(self.P[self.J] - z, axis=1) <= RAD) & (np.linalg.norm(self.P[self.I] - t, axis=1) <= RAD); self.m.data[k] = BIG; self.n += int(k.sum()); self.v = None
            def solve(self):
                if self.v is None: self.v = dijkstra(self.m, directed=True, indices=nN, return_predecessors=True)
                return self.v
        BODY = [AENV.index(e_) for e_ in AENV]  # first agent of the same body holds that body's shared failures
        OWNER = lambda mode, q: q if mode == 'own' else BODY[q] if mode == 'body' else 0
        for mode in A.promise_modes.split(','):
            hold = {}; drops = {j: [] for j in range(NA)}; trips = []; rr_ = np.random.default_rng(6000 + A.seed)
            def pmap(q, g):
                k_ = (OWNER(mode, q), tuple(np.round(g, 1)))
                if k_ not in hold:
                    hold[k_] = Pmap(g)
                    for z_, t_ in drops[k_[0]]: hold[k_].drop(z_, t_)
                return hold[k_]
            for r in range(A.promise):
                for task in [int(t_) for t_ in A.tasks.split(',')]:
                    for q in np.random.default_rng(100 * r + task).permutation(NA):  # who goes first changes every round, the same in every arm
                        q = int(q); M = action_map(SPEC[q][2], np.asarray(TRS[AENV[q]]['actions']).shape[-1]); env_ = ENVS[AENV[q]]; np.random.seed(10000 + 1000 * r + 10 * task + q); ob, info = env_.reset(seed=10000 + 1000 * r + 10 * task + q, options=dict(task_id=task)); g = np.asarray(info['goal'], np.float32)[:2]
                        done = False; n = 0; hist = []; own = OWNER(mode, q); known_before = len(drops[own]); broke = 0; w = g; t = g; since = 0
                        while not done:
                            z = np.asarray(ob, np.float32)[:2]; hist.append(z); since += 1
                            if since > 100 and max(np.linalg.norm(h - z) for h in hist[-100::10]) < 0.3 * REACH[q]:
                                broke += 1; since = 0
                                if mode != 'none':
                                    d_ = (z.copy(), np.asarray(t, np.float32).copy())
                                    if mode == 'random': L_ = np.linalg.norm(t - z); c_ = np.flatnonzero(np.abs(BL - L_) <= 1.0); i_ = int(rr_.choice(c_ if len(c_) else np.arange(len(BI)))); d_ = (NP[BI[i_]], NP[BJ[i_]])
                                    drops[own].append(d_)
                                    for k_, h_ in hold.items():
                                        if k_[0] == own: h_.drop(*d_)
                            if n % 5 == 0:
                                if np.linalg.norm(g - z) <= REACH[q] and not any(np.linalg.norm(a_ - z) <= RAD and np.linalg.norm(b_ - g) <= RAD for a_, b_ in drops[own]): t = w = g
                                else:
                                    H_ = pmap(q, g); D_, p_ = H_.solve(); near = np.flatnonzero(np.linalg.norm(NP - z, axis=1) <= REACH[q]); t = g
                                    if len(near):
                                        cz_ = np.stack([c(z[None]) for c in COV], 1) > A.trust; h1 = local(z[None], NP[near], cz_, CN[near])[0]; gp_ = ~np.isfinite(h1); h1[gp_] = net_ok(onehop_net(z[None], NP[near]), z[None], NP[near])[0][gp_]
                                        for a_, b_ in drops[own]:
                                            if np.linalg.norm(a_ - z) <= RAD: h1[np.linalg.norm(NP[near] - b_, axis=1) <= RAD] = np.inf
                                        tot = h1 + D_[near]; i_ = int(np.argmin(tot))
                                        if tot[i_] < BIG:
                                            a_ = int(near[i_])
                                            while a_ != nN and np.linalg.norm(NP[a_] - z) <= 0.3 * REACH[q]: a_ = int(p_[a_])
                                            t = g if a_ == nN else NP[a_]
                                    L_ = np.linalg.norm(t - z); w = (z + (t - z) * min(1.0, REACH[q] / max(L_, 1e-6))).astype(np.float32)
                            a = np.asarray(lowf(AG[q], np.asarray(ob, np.float32), w)); ob, _, term, trunc, info = env_.step(np.clip(M.T @ a, -1, 1)); done = term or trunc; n += 1
                        trips.append(dict(round=r, task=task, agent=q, success=int(info['success']), steps=n, known_before=known_before, broke=broke, end=np.asarray(ob[:2], float).round(2).tolist()))
                print(f"  promise {mode} round {r}: success {np.mean([x['success'] for x in trips if x['round'] == r]):.2f}, broken so far {sum(map(len, drops.values()))} ({time.time()-t0:.0f}s)", flush=True)
            PR[mode] = dict(trips=trips, drops={str(j): [[np.asarray(a_, float).round(2).tolist(), np.asarray(b_, float).round(2).tolist()] for a_, b_ in v] for j, v in drops.items()})
            res['promise'] = PR; res['reach'] = REACH; json.dump(res, open(os.path.join(ROOT, f'results/vstitch/vstitch{A.tag}_s{A.seed}.json'), 'w'), indent=1)
        print('DONE', flush=True); sys.exit(0)
    res['control'] = {}; res['reach'] = REACH
    for arm in A.arms.split(','):
        if arm in ('vcentral', 'vcentral_hop', 'vcfit', 'vcstitch', 'vcstitch_h', 'vctable') and CEN is None: print('vcentral skipped: no pooled agent', flush=True); continue
        per = []; eps = []
        for q in range(NA):
            M = action_map(SPEC[q][2], np.asarray(TRS[AENV[q]]['actions']).shape[-1]); env_ = ENVS[AENV[q]]; sr = []
            for task in [int(t_) for t_ in A.tasks.split(',')]:
                for e in range(A.episodes):
                    ob, info = env_.reset(options=dict(task_id=task)); g = np.asarray(info['goal'], np.float32)[:2]; done = False; n = 0; w = g; s0 = np.asarray(ob[:2], float)
                    while not done:
                        if n % 5 == 0: w = pick(arm, q, np.asarray(ob, np.float32)[:2], g)
                        if os.environ.get('PICK_TRACE') and n % 25 == 0: print(f'    trace {arm} a{q} t{task} n{n} at {np.asarray(ob[:2]).round(1).tolist()} -> {np.asarray(w).round(1).tolist()} goal {g.round(1).tolist()}', flush=True)
                        a = np.asarray(lowf(AG[q], np.asarray(ob, np.float32), w)); ob, _, term, trunc, info = env_.step(np.clip(M.T @ a, -1, 1)); done = term or trunc; n += 1
                    sr.append(float(info['success'])); eps.append(dict(agent=q, task=task, success=int(info['success']), steps=n, start=s0.round(2).tolist(), end=np.asarray(ob[:2], float).round(2).tolist(), goal=g.astype(float).round(2).tolist()))
                print(f'  {arm} agent {q} task {task} {np.mean(sr[-A.episodes:]):.2f} ({time.time()-t0:.0f}s)', flush=True)
            if arm in ('vmap_ask', 'vmap_node'): print('   ', arm, ASK[arm], flush=True)
            per.append(float(np.mean(sr))); print(f'  {arm} agent {q} done {per[-1]:.2f} ({time.time()-t0:.0f}s)', flush=True)
        res['control'][arm] = dict(per_agent=per, mean=float(np.mean(per)), worst=float(np.min(per)), per_task=[[float(np.mean([e_['success'] for e_ in eps if e_['agent'] == q and e_['task'] == t])) for t in [int(t_) for t_ in A.tasks.split(',')]] for q in range(NA)], episodes=eps); print('control', arm, res['control'][arm], f'({time.time()-t0:.0f}s)', flush=True)
res['withhold'] = dict(share=A.withhold, kind=A.withhold_kind, zones=WITH); res['agents'] = A.agents; res['bodies'] = AENV; res['steps_per_unit'] = SPU; res['cost_scale'] = SCALE; res['seconds'] = round(time.time() - t0); res['vmap'] = {k: v for k, v in (VM.items() if A.episodes else [])}; res['fit'] = FITQ if 'vmap' in A.arms else None; os.makedirs(os.path.join(ROOT, 'results/vstitch'), exist_ok=True)
json.dump(res, open(os.path.join(ROOT, f'results/vstitch/vstitch{A.tag}_s{A.seed}.json'), 'w'), indent=1); print('DONE', flush=True)
