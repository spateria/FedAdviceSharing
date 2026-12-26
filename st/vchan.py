# Value map in a LEARNED channel (2026-12-26). The composition operator of vstitch.py (named points, one-hop costs from each agent's own value where it
# has data, shortest paths at the server, a planner readout) with the channel z = psi_j(o) supplied by st/learn_channel.py instead of the given x-y.
# Everything the server sees lives in Z: each agent publishes named points (a greedy cover of its own z's, centres only), a coverage bit per named
# point, and one-hop costs between named points it covers. The controller is handed a raw state of the agent's own data nearest the chosen point
# in Z (the lift); controllers and values are the trained HIQL agents, untouched. --chan xy runs the same code in the given channel (the control
# that ties this script to vstitch.py's known-hop map, vmap_node). Arms: map (known hops), mapnet (gaps filled by a one-hop network fitted to the
# table, the value map proper), vlocal (own value, noise control), vcentral (pooled value on the same candidates, the centralised reference).
# Usage: python3 -I st/vchan.py <seed> --chan results/chan/chan_point_s0.msgpack [--env ... --dir ... --step ...] --arms map,vlocal,vcentral
import sys, os, json, time, argparse, numpy as np
ROOT = os.environ.get('OGFLEET_ROOT') or os.path.dirname(os.path.dirname(os.path.abspath(__file__))); IMPLS = os.path.join(ROOT, 'ext/ogbench/impls'); sys.path.insert(0, IMPLS); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import jax, jax.numpy as jnp, flax, optax
from utils.env_utils import make_env_and_datasets
from hiql_xy import HIQLXY, get_config
from regions import traj_bounds, region_runs, maze_centre, action_map
from learn_channel import load_channel, steps_from_value, MLP
from scipy.spatial import cKDTree
from scipy.sparse.csgraph import dijkstra
ap = argparse.ArgumentParser(); ap.add_argument('seed', type=int); ap.add_argument('--chan', default='xy', help='xy: the given channel; else path of a learn_channel.py .msgpack')
ap.add_argument('--env', default='pointmaze-medium-navigate-v0'); ap.add_argument('--dir', default=os.path.join(ROOT, 'results/region_rel')); ap.add_argument('--step', type=int, default=100000)
ap.add_argument('--agents', default='', help='mixed fleet: dir:env:index:step per agent, comma separated (as vstitch.py); no pooled reference then')
ap.add_argument('--n_traj', type=int, default=400); ap.add_argument('--margin', type=float, default=2.0); ap.add_argument('--cutoff', type=float, default=50.0)
ap.add_argument('--nz', type=int, default=1500, help='most named points in the fleet (subsampled per agent in proportion when the covers give more)')
ap.add_argument('--node_frac', type=float, default=0.1, help='cover radius of the named points, as a fraction of the agent\'s median 25-step displacement in Z')
ap.add_argument('--cov_frac', type=float, default=0.3, help='an agent covers a named point within this fraction of its 25-step displacement of its own z\'s')
ap.add_argument('--reach_mult', type=float, default=0.7); ap.add_argument('--reach_per_agent', default=''); ap.add_argument('--hop_max', type=float, default=30.0, help='first-hop filter in steps (0 = none), as the point protocol'); ap.add_argument('--hop_max_per_agent', default='')
ap.add_argument('--lift_k', type=int, default=1, help='nearest own states averaged in the value (ant: 4)'); ap.add_argument('--net_steps', type=int, default=20000); ap.add_argument('--episodes', type=int, default=10); ap.add_argument('--tasks', default='1,2,3,4,5')
ap.add_argument('--arms', default='map,vlocal,vcentral'); ap.add_argument('--tag', default=''); ap.add_argument('--out', default=os.path.join(ROOT, 'results/vchan'))
A = ap.parse_args(); t0 = time.time()
SPEC = [(d_, e_, int(i_), int(s_)) for d_, e_, i_, s_ in (x.split(':') for x in A.agents.split(','))] if A.agents else [(A.dir, A.env, q, A.step) for q in range(4)]; NA = len(SPEC)
ENVS, TRS, OS, TMPLS, SRCS, BOUNDS = {}, {}, {}, {}, {}, {}
for d_, e_, i_, s_ in SPEC:
    if e_ in ENVS: continue
    env_, train_, _ = make_env_and_datasets(e_); ENVS[e_] = env_; TRS[e_] = train_; OS[e_] = np.asarray(train_['observations'], np.float32); BOUNDS[e_] = traj_bounds(train_)
    cfg_ = get_config(); cfg_.rel_low = True; TMPLS[e_] = HIQLXY.create(0, OS[e_][:1], np.asarray(train_['actions'][:1]), cfg_); SRCS[e_] = np.random.default_rng(A.seed).permutation(len(BOUNDS[e_][1]))[:A.n_traj]
vf = jax.jit(lambda ag, s, g: ag.V(s, g)); lowf = jax.jit(lambda ag, ob, w: jnp.clip(ag.network.select('low_actor')(*ag.low_in(ob, w), temperature=0.0).mode(), -1, 1))
def steps(ag, S, G):
    out = []
    for i in range(0, len(S), 65536):
        s_, g_ = S[i:i + 65536], G[i:i + 65536]; k_ = len(s_); P_ = max(256, 1 << (k_ - 1).bit_length())
        if P_ > k_: s_, g_ = np.concatenate([s_, np.repeat(s_[-1:], P_ - k_, 0)]), np.concatenate([g_, np.repeat(g_[-1:], P_ - k_, 0)])
        out.append(steps_from_value(np.asarray(vf(ag, s_, g_))[:k_]))
    return np.concatenate(out)
# ---- channel
if A.chan == 'xy': CH = [lambda X: np.asarray(X, np.float32)[:, :2] for _ in SPEC]; DEC = [lambda Z: np.asarray(Z, np.float32) for _ in SPEC]; CHMETA = dict(given='xy')
else: ch_ = load_channel(A.chan); assert ch_['meta']['n_agents'] == NA, 'channel file was learned for another fleet'; CH = ch_['psi']; DEC = ch_['dec']; CHMETA = {k: ch_['meta'][k] for k in ('cmd', 'd', 'align', 'noise', 'beta', 'probe', 'alignment', 'reach_z')}
# ---- agent side: own data in Z, lift (Z -> own raw state), coverage, reach, named points (greedy cover of own z's, centres only)
AG, ZD, OD, TREE, M25, NPTS = [], [], [], [], [], []
rng = np.random.default_rng(1000 + A.seed)
for q, (d_, e_, i_, s_) in enumerate(SPEC):
    tm_ = TMPLS[e_]; p = flax.serialization.from_bytes(tm_.network.params, open(f'{d_}/alone_s{A.seed}_a{i_}_step{s_}.msgpack', 'rb').read()); AG.append(tm_.replace(network=tm_.network.replace(params=p)))
    st_, en_ = BOUNDS[e_]; runs = region_runs(TRS[e_], st_, en_, SRCS[e_], i_, A.margin, 20, maze_centre(e_)); idx = np.concatenate(runs); O_ = OS[e_][idx]; Z_ = CH[q](O_)
    ia = np.concatenate([r[25:] for r in runs if len(r) > 25]); ib = np.concatenate([r[:-25] for r in runs if len(r) > 25])  # one encoder call per agent (a call per run recompiles the jitted encoder for every run length)
    ZD.append(Z_); OD.append(O_); TREE.append(cKDTree(Z_)); M25.append(float(np.median(np.linalg.norm(CH[q](OS[e_][ia]) - CH[q](OS[e_][ib]), axis=1))))
    r_ = A.node_frac * M25[q]; cand = Z_[rng.permutation(len(Z_))[:A.nz * 2]]; cen = []  # candidate pool: twice the fleet cap (the greedy loop is quadratic)
    for z in cand:  # greedy cover: a point becomes a centre if no centre is within r_
        if not cen or np.min(np.linalg.norm(np.asarray(cen) - z, axis=1)) > r_: cen.append(z)
    NPTS.append(np.asarray(cen, np.float32))
RM = [float(x) for x in A.reach_per_agent.split(',')] if A.reach_per_agent else [A.reach_mult] * NA; HM = [float(x) for x in A.hop_max_per_agent.split(',')] if A.hop_max_per_agent else [A.hop_max] * NA
REACH = [RM[q] * M25[q] for q in range(NA)]; COVR = [A.cov_frac * M25[q] for q in range(NA)]
tot = sum(len(n) for n in NPTS)
if tot > A.nz: NPTS = [n[rng.permutation(len(n))[:max(1, int(A.nz * len(n) / tot))]] for n in NPTS]
NP = np.concatenate(NPTS); OWNER = np.concatenate([np.full(len(n), q) for q, n in enumerate(NPTS)])
def covers(q, Zq): return TREE[q].query(np.asarray(Zq, np.float32))[0] <= COVR[q]
def lift(q, Zq, rank=0):
    """Z -> a raw state for agent q's value and controller: its own state nearest in Z (rank-th), with the goal interface (x-y) set by its private decoder."""
    Zq = np.asarray(Zq, np.float32); k_ = TREE[q].query(Zq, k=rank + 1)[1]; k_ = k_.reshape(len(Zq), -1)[:, rank]; S_ = OD[q][k_].copy(); S_[:, :2] = DEC[q](Zq); return S_
CN = np.stack([covers(q, NP) for q in range(NA)], 1)
print(f'channel {A.chan}: named points {len(NP)} ({[len(n) for n in NPTS]} per agent), 25-step displacement in Z {np.round(M25, 3).tolist()}, covered by >= 2 agents {int((CN.sum(1) >= 2).sum())} ({time.time()-t0:.0f}s)', flush=True)
CEN = None
if not A.agents and os.path.exists(f'{A.dir}/pooled_s{A.seed}_a0_step{A.step}.msgpack'):
    p = flax.serialization.from_bytes(TMPLS[A.env].network.params, open(f'{A.dir}/pooled_s{A.seed}_a0_step{A.step}.msgpack', 'rb').read()); CEN = TMPLS[A.env].replace(network=TMPLS[A.env].network.replace(params=p))
def hop_table(X, Y, CX, CY, SX=None):
    """min over agents covering both ends of that agent's step estimate between the lifted states; inf where none. SX: raw states for the rows (the agent's actual state) when given per agent q as {q: S}."""
    D = np.full((len(X), len(Y)), np.inf)
    for j in range(NA):
        ix, iy = np.flatnonzero(CX[:, j]), np.flatnonzero(CY[:, j])
        if len(ix) == 0 or len(iy) == 0: continue
        d = 0
        for rk in range(A.lift_k):
            LX = SX[j][ix] if SX is not None and j in SX else lift(j, X[ix], rk); LY = lift(j, Y[iy], rk)
            d = d + np.concatenate([steps(AG[j], np.repeat(LX[a:a + 64], len(iy), 0), np.tile(LY, (len(LX[a:a + 64]), 1))) for a in range(0, len(ix), 64)]).reshape(len(ix), len(iy))
        D[np.ix_(ix, iy)] = np.minimum(D[np.ix_(ix, iy)], d / A.lift_k)
    return D
WNN = hop_table(NP, NP, CN, CN); WNN[WNN > A.cutoff] = np.inf; np.fill_diagonal(WNN, np.inf)
print(f'one-hop table: {int(np.isfinite(WNN).sum())} edges of {len(NP)}^2 ({time.time()-t0:.0f}s)', flush=True)
# ---- gap-filling network on the table (mapnet): fitted to the finite one-hop costs, trusted only inside the table's support (cost >= 1, Z-displacement <= the longest table edge)
NET = None
if 'mapnet' in A.arms:
    I_, J_ = np.nonzero(np.isfinite(WNN)); Xf = np.concatenate([NP[I_], NP[J_]], 1).astype(np.float32); yf = (WNN[I_, J_] / 100).astype(np.float32); net = MLP((256, 256, 1))
    sc_m, sc_s = Xf.mean(0), Xf.std(0) + 1e-6; pn = net.init(jax.random.PRNGKey(A.seed), jnp.zeros((1, Xf.shape[1])))['params']; opt = optax.adam(1e-3); os_ = opt.init(pn)
    @jax.jit
    def nupd(p, s, X, y):
        l, g = jax.value_and_grad(lambda p: jnp.mean((net.apply({'params': p}, X)[:, 0] - y) ** 2))(p); u, s = opt.update(g, s); return optax.apply_updates(p, u), s, l
    rn = np.random.default_rng(A.seed)
    for it in range(A.net_steps):
        b = rn.integers(0, len(Xf), 1024); pn, os_, l = nupd(pn, os_, (Xf[b] - sc_m) / sc_s, yf[b])
    NET_DMAX = float(np.linalg.norm(NP[I_] - NP[J_], axis=1).max()); napply = jax.jit(lambda X: net.apply({'params': pn}, X)[:, 0] * 100)
    def net_fill(E, X, Y):
        gp = ~np.isfinite(E)
        if not gp.any(): return E
        n_, m_ = len(X), len(Y); I = np.concatenate([np.repeat(X, m_, 0), np.tile(Y, (n_, 1))], 1).astype(np.float32); En = np.asarray(napply((I - sc_m) / sc_s)).reshape(n_, m_).astype(np.float64)
        d_ = np.linalg.norm(X[:, None] - Y[None], axis=-1); En[(En < 1.0) | (d_ > NET_DMAX) | (En > A.cutoff)] = np.inf; E = E.copy(); E[gp] = En[gp]; return E
    WVM = net_fill(WNN, NP, NP); np.fill_diagonal(WVM, np.inf); print(f'gap network: fit mse {float(l):.5f}, edges {int(np.isfinite(WVM).sum())}, longest table edge {NET_DMAX:.3f} ({time.time()-t0:.0f}s)', flush=True)
# ---- readout
DIST = {}
def goal_dist(arm, q, gobs):
    """server: shortest path from every named point to the goal; goal edges by the hop rule (agents covering both the point and the goal, in their own Z)"""
    key = (arm, q, tuple(np.round(np.asarray(gobs[:2]), 3)))
    if key not in DIST:
        CG = np.stack([covers(j, CH[j](gobs[None])) for j in range(NA)], 1); dg = np.full(len(NP), np.inf)
        for j in range(NA):
            if not CG[0, j]: continue
            ix = np.flatnonzero(CN[:, j])
            if len(ix): dg[ix] = np.minimum(dg[ix], np.mean([steps(AG[j], lift(j, NP[ix], rk), np.repeat(gobs[None], len(ix), 0)) for rk in range(A.lift_k)], 0))
        W_ = WVM if arm == 'mapnet' else WNN
        if arm == 'mapnet': dg = net_fill(dg[:, None], NP, CH[q](gobs[None]))[:, 0]
        dg[dg > A.cutoff] = np.inf; M_ = np.full((len(NP) + 1, len(NP) + 1), np.inf); M_[:len(NP), :len(NP)] = W_; M_[:len(NP), -1] = dg; M_[~np.isfinite(M_)] = 0
        D_, P_ = dijkstra(M_.T, directed=True, indices=len(NP), return_predecessors=True); DIST[key] = (D_[:len(NP)], P_[:len(NP)])
    return DIST[key]
def pick(arm, q, ob, gobs):
    z = CH[q](ob[None])[0]; zg = CH[q](gobs[None])[0]
    if np.linalg.norm(zg - z) <= REACH[q]: return gobs
    near = np.flatnonzero(np.linalg.norm(NP - z, axis=1) <= REACH[q])
    if len(near) == 0: return gobs
    if arm in ('map', 'mapnet'):
        D, P = goal_dist(arm, q, gobs); near = near[np.isfinite(D[near])]
        if len(near) == 0: return gobs
        cz = np.stack([covers(j, z[None]) for j in range(NA)], 1); cz[0, q] = True  # the agent is where it is: its own value reads from its actual state
        h1 = hop_table(z[None], NP[near], cz, CN[near], SX={q: ob[None]})[0]
        if arm == 'mapnet': h1 = net_fill(h1[None], z[None], NP[near])[0]
        if HM[q] > 0: h1 = np.where(h1 <= HM[q], h1, np.inf)
        tot = h1 + D[near]
        if not np.isfinite(tot).any(): return gobs
        a_ = int(near[int(np.argmin(tot))])
        while a_ != len(NP) and np.linalg.norm(NP[a_] - z) <= 0.3 * REACH[q]: a_ = int(P[a_])  # walk the route past points under the agent's feet (the known-hop readout of vstitch.py)
        if a_ == len(NP): return gobs
        t_ = NP[a_]; L_ = np.linalg.norm(t_ - z); return lift(q, (z + (t_ - z) * min(1.0, REACH[q] / max(L_, 1e-6)))[None])[0]  # the subgoal is clipped to the reach along the way, as in vstitch.py
    W = lift(q, NP[near]); G = np.repeat(gobs[None], len(W), 0)
    if arm == 'vcentral': sc_ = steps(CEN, W, G)
    else: sc_ = steps(AG[q], W, G)  # vlocal: the agent's own value only
    return W[int(np.argmin(sc_))]
res = dict(cmd=' '.join(sys.argv), seed=A.seed, chan=A.chan, chan_meta=CHMETA, named_points=int(len(NP)), per_agent_points=[int(len(n)) for n in NPTS], table_edges=int(np.isfinite(WNN).sum()), m25=M25, reach=REACH, control={})
TASKS = [int(t_) for t_ in A.tasks.split(',')]
for arm in A.arms.split(','):
    if arm == 'vcentral' and CEN is None: print('vcentral skipped: no pooled agent', flush=True); continue
    per, eps = [], []
    for q in range(NA):
        M = action_map(q, np.asarray(TRS[SPEC[q][1]]['actions']).shape[-1]); env_ = ENVS[SPEC[q][1]]; sr = []
        for task in TASKS:
            for e in range(A.episodes):
                ob, info = env_.reset(options=dict(task_id=task)); gobs = np.asarray(info['goal'], np.float32); done = False; n = 0; w = gobs; s0 = np.asarray(ob[:2], float)
                while not done:
                    if n % 5 == 0: w = pick(arm, q, np.asarray(ob, np.float32), gobs)
                    if os.environ.get('PICK_TRACE') and n % 25 == 0: print(f'    trace {arm} a{q} t{task} n{n} at {np.asarray(ob[:2]).round(1).tolist()} -> {np.asarray(w[:2]).round(1).tolist()} goal {gobs[:2].round(1).tolist()}', flush=True)
                    a = np.asarray(lowf(AG[q], np.asarray(ob, np.float32), w)); ob, _, term, trunc, info = env_.step(np.clip(M.T @ a, -1, 1)); done = term or trunc; n += 1
                sr.append(float(info['success'])); eps.append(dict(agent=q, task=task, success=int(info['success']), steps=n, start=s0.round(2).tolist(), end=np.asarray(ob[:2], float).round(2).tolist(), goal=np.asarray(gobs[:2], float).round(2).tolist()))
            print(f'  {arm} agent {q} task {task} {np.mean(sr[-A.episodes:]):.2f} ({time.time()-t0:.0f}s)', flush=True)
        per.append(float(np.mean(sr))); print(f'  {arm} agent {q} done {per[-1]:.2f} ({time.time()-t0:.0f}s)', flush=True)
    res['control'][arm] = dict(per_agent=per, mean=float(np.mean(per)), worst=float(np.min(per)), per_task=[[float(np.mean([e_['success'] for e_ in eps if e_['agent'] == q and e_['task'] == t])) for t in TASKS] for q in range(NA)], episodes=eps)
    print(f'{arm}: mean {np.mean(per):.2f} worst {np.min(per):.2f} per agent {np.round(per, 2).tolist()}', flush=True)
    os.makedirs(A.out, exist_ok=True); res['seconds'] = round(time.time() - t0); json.dump(res, open(os.path.join(A.out, f'vchan{A.tag}_s{A.seed}.json'), 'w'), indent=1)
print('DONE', flush=True)
