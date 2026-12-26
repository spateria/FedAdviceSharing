# Federated value stitching on puzzle-3x3 (2026-12-21), the analogue of st/vstitch.py for a discrete channel.
# Channel = the 9 lights (512 configurations). Agents = the 4 light-count band agents of the paper (results/puzzle_rel_ev_ol, alone_*, event goals + object-local mask).
# Agent side: its value V_j(s, g) and its coverage = the configurations its own region data visits (at least --min_visits states).
# Server side, no data: Z = configurations some agent covers, B = configurations covered by >= 2 agents;
#   D0(x, y) = min over agents covering both of d_j(x, y), d_j from V_j on lifted states (a state of j's own data with that configuration, mean over --lift_k);
#   Bellman-Ford over B, Dst(z, g) = min(D0, min_b D0(z, b) + D(b, g)); a network D_theta(config, goal config) fitted to Dst (the learned global value).
# Readout (all arms identical): candidates = covered configurations within reach of the current one under the covering agents' one-hop values
# (d <= reach, reach = --reach_mult x the median steps between light changes in the agents' data); the agent's private low actor gets the candidate
# with the lowest score to the goal configuration; re-pick when the lights change or after --hold steps. No press rule and no transition graph are used.
# Arms: vstitch (federated chained network), vtable (federated chained table, no network), vlocal (own value only), vcentral (pooled agent's value),
# vcstitch (same chaining and fit on the pooled value), vcfit (fit to the pooled value, no chaining), direct (goal configuration handed to the low actor).
# Diagnostic: Spearman with the true minimum press count (lights-out BFS; truth only). Usage: vstitch_puzzle.py <seed> [--episodes 50 --arms ...]
import sys, os, json, time, argparse, numpy as np
IMPLS = os.path.expanduser('~/next_work/subgoal_teaching/ext/ogbench/impls'); sys.path.insert(0, IMPLS); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import jax, jax.numpy as jnp, flax, optax
from utils.env_utils import make_env_and_datasets
from hiql_xy import HIQLXY, get_config
from regions import traj_bounds, action_map
from puzzle_regions import configure, puzzle_region_runs, ON
from scipy.stats import spearmanr
ap = argparse.ArgumentParser(); ap.add_argument('seed', type=int)
ap.add_argument('--dir', default=os.path.expanduser('~/next_work/subgoal_teaching/results/puzzle_rel_ev_ol')); ap.add_argument('--step', type=int, default=200000)
ap.add_argument('--n_traj', type=int, default=1000); ap.add_argument('--margin', type=int, default=1); ap.add_argument('--min_visits', type=int, default=5)
ap.add_argument('--lift_k', type=int, default=4); ap.add_argument('--fit_steps', type=int, default=20000); ap.add_argument('--reach_mult', type=float, default=1.5)
ap.add_argument('--hold', type=int, default=50); ap.add_argument('--episodes', type=int, default=0); ap.add_argument('--arms', default='vstitch,vtable,vcentral,vcstitch')
ap.add_argument('--tag', default=''); ap.add_argument('--readout', default='greedy', choices=['greedy', 'nearest'], help='greedy: lowest score within reach; nearest: among candidates within reach whose score beats the current configuration by --progress x the median press time, the one nearest by the covering agents\' one-hop value (no candidate in reach: the nearest configuration)'); ap.add_argument('--progress', type=float, default=0.5); ap.add_argument('--hop_fallback', action='store_true', help='readout: where no holder covers both the current and a candidate configuration, the hop is the arm\'s own global estimate (stitched network / chained table)'); ap.add_argument('--trace_offline', action='store_true', help='per task: the pick chain from the start configuration, assuming every pick is reached (true press counts printed)')
A = ap.parse_args(); t0 = time.time(); ENV = 'puzzle-3x3-play-v0'; GAMMA = 0.99
env, train, _ = make_env_and_datasets(ENV); starts, ends = traj_bounds(train); O = np.asarray(train['observations'])
cfg = get_config(); configure(cfg, 'lights', 'all'); cfg.rel_low = True; tmpl = HIQLXY.create(0, O[:1], np.asarray(train['actions'][:1]), cfg)
src = np.random.default_rng(A.seed).permutation(len(ends))[:A.n_traj]  # same source trajectories as pilot.py (region split)
BITS = 1 << np.arange(9)
def code(X): return (np.rint(np.asarray(X)[..., ON]).astype(int) * BITS).sum(-1)
def bits(c): return ((np.asarray(c)[..., None] >> np.arange(9)) & 1).astype(np.float32)
CODE = code(O)
vf = jax.jit(lambda ag, s, g: ag.V(s, g))
def steps(ag, S, G):
    out = []
    for i in range(0, len(S), 65536):
        v = np.clip(np.asarray(vf(ag, S[i:i + 65536], G[i:i + 65536]), np.float64), -1 / (1 - GAMMA) * 0.999, 0.0); out.append(np.log(1 + (1 - GAMMA) * v) / np.log(GAMMA))
    return np.concatenate(out)
def load(f): p = flax.serialization.from_bytes(tmpl.network.params, open(f, 'rb').read()); return tmpl.replace(network=tmpl.network.replace(params=p))
# ---- agent side: value, coverage (configurations visited), lift (configuration -> states of its own data with that configuration)
def holder(idx, seed):
    cs, n = np.unique(CODE[idx], return_counts=True); cov = np.zeros(512, bool); cov[cs[n >= A.min_visits]] = True
    r = np.random.default_rng(seed); ex = {}
    for c in np.flatnonzero(cov):
        pool = idx[CODE[idx] == c]; ex[c] = O[r.choice(pool, A.lift_k, replace=len(pool) < A.lift_k)]
    return cov, ex
AG, COVJ, EXJ, GAP = [], [], [], []
for q in range(4):
    runs = puzzle_region_runs(O, starts, ends, src, q, A.margin, 20); idx = np.concatenate(runs); cov, ex = holder(idx, A.seed * 10 + q)
    AG.append(load(f'{A.dir}/alone_s{A.seed}_a{q}_step{A.step}.msgpack')); COVJ.append(cov); EXJ.append(ex)
    for r_ in runs:
        ch = np.flatnonzero(np.diff(CODE[r_]) != 0)
        if len(ch) > 1: GAP += np.diff(ch).tolist()
COV = np.stack(COVJ, 1)  # 512 x 4
CEN = load(f'{A.dir}/pooled_s{A.seed}_a0_step{A.step}.msgpack'); _, EXC = holder(np.concatenate([np.arange(starts[t], ends[t] + 1) for t in src]), A.seed * 10 + 9)
GAPM = float(np.median(GAP)); REACH = A.reach_mult * GAPM
print(f'agents ready ({time.time()-t0:.0f}s): covered configurations per agent {COV.sum(0).tolist()}, union {COV.any(1).sum()}, >=2 agents {(COV.sum(1) >= 2).sum()}; median steps between light changes {GAPM:.0f}, reach {REACH:.0f}', flush=True)
def local(X, Y, central=False):
    """min over holders covering both configurations of the holder's step estimate (mean over the lift_k paired exemplars); inf where none does."""
    X, Y = np.asarray(X), np.asarray(Y); D = np.full((len(X), len(Y)), np.inf)
    hold = [('c', COV.any(1))] if central else [(j, COV[:, j]) for j in range(4)]
    for j, cv in hold:
        ix, iy = np.flatnonzero(cv[X]), np.flatnonzero(cv[Y])
        if len(ix) == 0 or len(iy) == 0: continue
        ag, ex = (CEN, EXC) if j == 'c' else (AG[j], EXJ[j])
        if j == 'c': ix = ix[[X[i] in ex for i in ix]]; iy = iy[[Y[i] in ex for i in iy]]
        d = 0
        for k in range(A.lift_k):
            SX = np.stack([ex[X[i]][k] for i in ix]); SY = np.stack([ex[Y[i]][k] for i in iy])
            d = d + steps(ag, np.repeat(SX, len(iy), 0), np.tile(SY, (len(ix), 1))).reshape(len(ix), len(iy))
        D[np.ix_(ix, iy)] = np.minimum(D[np.ix_(ix, iy)], d / A.lift_k)
    return D
Z = np.flatnonzero(COV.any(1)); Bp = np.flatnonzero(COV.sum(1) >= 2)
def chain(central=False):
    D0 = local(Z, Z, central); DBB = local(Bp, Bp, central); DZB = local(Z, Bp, central); DB = local(Bp, Z, central)
    for it in range(100):
        new = np.minimum(DB, np.min(DBB[:, :, None] + DB[None, :, :], axis=1))
        if np.allclose(new, DB, equal_nan=True): break
        DB = new
    return D0, np.minimum(D0, np.min(DZB[:, :, None] + DB[None, :, :], axis=1))
D0, Dst = chain(); Dc0, Dcst = chain(True)
print(f'tables ready ({time.time()-t0:.0f}s): Z {len(Z)} B {len(Bp)}, finite D0 {np.isfinite(D0).mean():.2f} Dst {np.isfinite(Dst).mean():.2f}; centralised Dc0 {np.isfinite(Dc0).mean():.2f}', flush=True)
ZI = -np.ones(512, int); ZI[Z] = np.arange(len(Z))
class Glob(flax.linen.Module):
    @flax.linen.compact
    def __call__(self, x):
        for h in (256, 256, 256): x = jax.nn.gelu(flax.linen.Dense(h)(x))
        return flax.linen.Dense(1)(x)[..., 0]
gnet = Glob(); gopt = optax.adam(1e-3)
def gin(cx, cy): return np.concatenate([bits(cx) * 2 - 1, bits(cy) * 2 - 1], -1).astype(np.float32)
@jax.jit
def gupd(p, st, X, y):
    l, g = jax.value_and_grad(lambda p: ((gnet.apply(p, X) - y) ** 2).mean())(p); u, st = gopt.update(g, st); return optax.apply_updates(p, u), st, l
def fit(T):
    tr = np.argwhere(np.isfinite(T)); gp = gnet.init(jax.random.PRNGKey(A.seed), jnp.zeros((1, 18))); gst = gopt.init(gp); r_ = np.random.default_rng(2000 + A.seed)
    for k in range(A.fit_steps):
        I = tr[r_.integers(0, len(tr), 1024)]; gp, gst, l = gupd(gp, gst, gin(Z[I[:, 0]], Z[I[:, 1]]), (T[I[:, 0], I[:, 1]] / 100).astype(np.float32))
    return gp
NETS = {'vstitch': fit(Dst), 'vcfit': fit(Dc0), 'vcstitch': fit(Dcst)}
netf = jax.jit(lambda p, X: gnet.apply(p, X) * 100)
print(f'networks fitted ({time.time()-t0:.0f}s)', flush=True)
# ---- diagnostic: true minimum number of presses (lights-out on the 3x3 grid: a press flips the button and its 4-neighbours); truth only, never used by an arm
PRESS = []
for i in range(9):
    m = 1 << i; r, c = divmod(i, 3)
    for dr, dc in ((0, 1), (1, 0), (0, -1), (-1, 0)):
        if 0 <= r + dr < 3 and 0 <= c + dc < 3: m |= 1 << ((r + dr) * 3 + c + dc)
    PRESS.append(m)
def bfs(s):
    d = -np.ones(512, int); d[s] = 0; fr = [s]
    while fr:
        nf = []
        for c in fr:
            for m in PRESS:
                if d[c ^ m] < 0: d[c ^ m] = d[c] + 1; nf.append(c ^ m)
        fr = nf
    return d
TRUE = np.stack([bfs(c) for c in range(512)])
res = dict(cmd=' '.join(sys.argv), seed=A.seed, nz=len(Z), nb=len(Bp), covered=COV.sum(0).tolist(), reach=REACH, gap=GAPM)
ii, jj = np.meshgrid(np.arange(len(Z)), np.arange(len(Z)), indexing='ij'); ii, jj = ii.ravel(), jj.ravel(); off = ii != jj; ii, jj = ii[off], jj[off]
t = TRUE[Z[ii], Z[jj]].astype(float); band = lambda c: np.digitize(bits(c).sum(-1), [4, 5, 6])
cross = band(Z[ii]) != band(Z[jj])
ests = dict(one_hop_D0=D0[ii, jj], chained_table=Dst[ii, jj], centralised_value=Dc0[ii, jj], centralised_chained_table=Dcst[ii, jj])
for k, p in NETS.items(): ests[k + '_network'] = np.asarray(netf(p, gin(Z[ii], Z[jj])))
for k, e in ests.items():
    f = np.isfinite(e) & cross
    res[k] = dict(finite_share=float(np.isfinite(e[cross]).mean()), spearman_cross_band=float(spearmanr(e[f], t[f])[0]) if f.sum() > 10 else None)
    print(k, res[k], flush=True)
# ---- control
if True:
    lowf = jax.jit(lambda ag, ob, w: jnp.clip(ag.network.select('low_actor')(*ag.low_in(ob, w), temperature=0.0).mode(), -1, 1))
    DBG = {}
    def chained_to(cands, gcode, central=False):
        key = (central, gcode)
        if key not in DBG:
            db = local(Bp, [gcode], central)[:, 0]; DBBc = local(Bp, Bp, central) if central not in DBG else DBG[central]; DBG[central] = DBBc
            for it in range(100):
                new = np.minimum(db, np.min(DBBc + db[None, :], 1))
                if np.allclose(new, db, equal_nan=True): break
                db = new
            DBG[key] = db
        return np.minimum(local(cands, [gcode], central)[:, 0], np.min(local(cands, Bp, central) + DBG[key][None, :], 1))
    def pick(arm, q, cur, gcode):
        if cur == gcode: return gcode
        hop = local([cur], Z, arm in ('vcentral', 'vcfit', 'vcstitch'))[0]
        if A.hop_fallback and arm in ('vstitch', 'vtable'):
            gap = ~np.isfinite(hop)
            if gap.any(): hop[gap] = np.asarray(netf(NETS['vstitch'], gin(np.full(gap.sum(), cur), Z[gap]))) if arm == 'vstitch' else np.array([chained_to([cur], int(z_))[0] for z_ in Z[gap]])
        ok = (hop <= REACH) & (Z != cur)
        if arm == 'vlocal': ok &= COV[Z, q]
        if gcode in set(Z[ok].tolist()): return gcode
        if not ok.any():
            if A.readout == 'greedy': return gcode
            fin = np.isfinite(hop) & (Z != cur); ok = fin & (hop <= np.min(np.where(fin, hop, np.inf)) + 1e-6)  # nearest configuration
            if not ok.any(): return gcode
        W = Z[ok]; HW = hop[ok]
        if arm in NETS: sc_ = np.asarray(netf(NETS[arm], gin(W, np.full(len(W), gcode))))
        elif arm == 'vtable': sc_ = chained_to(W, gcode)
        elif arm == 'vcentral': sc_ = local(W, [gcode], True)[:, 0] if gcode in EXC else np.zeros(len(W))
        elif arm == 'vlocal': sc_ = local(W, [gcode])[:, 0] if COV[gcode, q] else np.zeros(len(W))
        sc_ = np.where(np.isfinite(sc_), sc_, 1e6)
        if A.readout == 'nearest':
            here = score_of(arm, q, cur, gcode); prog = sc_ < here - A.progress * GAPM
            if prog.any(): return int(W[prog][int(np.argmin(HW[prog]))])
        return int(W[int(np.argmin(sc_))])
    def score_of(arm, q, c, gcode):
        if arm in NETS: return float(np.asarray(netf(NETS[arm], gin(np.array([c]), np.array([gcode]))))[0])
        if arm == 'vtable': return float(chained_to([c], gcode)[0])
        if arm == 'vcentral': return float(local([c], [gcode], True)[0, 0])
        return float(local([c], [gcode])[0, 0])
    # offline pick check (truth only for scoring): random (current, goal) pairs; share of picks one true press away, share that cut the true press count
    rr = np.random.default_rng(9); PK = {}; Hs = []
    for _ in range(200):
        cur, g_ = int(rr.choice(Z)), int(rr.choice(Z))
        if TRUE[cur, g_] < 2: continue
        hop = local([cur], Z)[0]; Hs.append((np.isfinite(hop) & (Z != cur)).sum())
        inr = (hop <= REACH) & (Z != cur); PK.setdefault('_candidates', []).append((inr.sum(), (TRUE[cur, Z[inr]] == 1).mean() if inr.any() else np.nan, (TRUE[cur, Z] == 1).sum()))
        for arm in ('vstitch', 'vtable', 'vcentral', 'vcstitch'):
            w_ = pick(arm, 0, cur, g_); PK.setdefault(arm, []).append((TRUE[cur, w_] == 1, TRUE[w_, g_] < TRUE[cur, g_], TRUE[cur, w_]))
    res['pick_check'] = {}
    for k, v in PK.items():
        v = np.array(v, float)
        res['pick_check'][k] = dict(n_cand=float(np.mean(v[:, 0])), one_press_share=float(np.nanmean(v[:, 1])), true_one_press=float(np.mean(v[:, 2]))) if k == '_candidates' else dict(one_press=float(v[:, 0].mean()), closer=float(v[:, 1].mean()), mean_presses=float(v[:, 2].mean()))
        print('pick check', k, res['pick_check'][k], flush=True)
    res['control'] = {}
    if not A.episodes: A.arms = ''
    if A.trace_offline:
        res['trace'] = {}
        for task in range(1, 6):
            ob, info = env.reset(options=dict(task_id=task)); c0, gc = int(code(ob)), int(code(info['goal']))
            for arm in ('vstitch', 'vtable', 'vcentral', 'vcstitch'):
                for q in range(4):
                    cur = c0; path = [cur]
                    for _ in range(12):
                        if cur == gc: break
                        cur = pick(arm, q, cur, gc); path.append(cur)
                    tr_ = [int(TRUE[c, gc]) for c in path]; res['trace'][f'{task}_{arm}_{q}'] = dict(path=path, presses_to_goal=tr_, covered_by=[COV[c].astype(int).tolist() for c in path])
                    if q == 0: print('trace task', task, 'start', c0, 'goal', gc, 'lights', int(bits(gc).sum()), arm, 'presses to goal', tr_, 'cover', [''.join(map(str, COV[c].astype(int))) for c in path[:6]], flush=True)
    for arm in [a_ for a_ in A.arms.split(',') if a_]:
        per = []; eps = []
        for q in range(4):
            M = action_map(q, np.asarray(train['actions']).shape[-1]); sr = []
            for task in range(1, 6):
                for e in range(A.episodes):
                    ob, info = env.reset(options=dict(task_id=task)); gcode = int(code(info['goal'])); done = False; n = 0; cur = int(code(ob)); c0 = cur; w = gcode if arm == 'direct' else pick(arm, q, cur, gcode); since = 0; npick = 1
                    while not done:
                        c_now = int(code(ob))
                        if arm != 'direct' and (c_now != cur or since >= A.hold): cur = c_now; w = pick(arm, q, cur, gcode); since = 0; npick += 1
                        a = np.asarray(lowf(AG[q], np.asarray(ob, np.float32), bits(w))); ob, _, term, trunc, info = env.step(np.clip(M.T @ a, -1, 1)); done = term or trunc; n += 1; since += 1
                    sr.append(float(info['success'])); eps.append(dict(agent=q, task=task, success=int(info['success']), steps=n, picks=npick, end_presses=int(TRUE[int(code(ob)), gcode]), start_presses=int(TRUE[c0, gcode])))
            per.append(float(np.mean(sr)))
        res['control'][arm] = dict(per_agent=per, mean=float(np.mean(per)), worst=float(np.min(per)), per_task=[[float(np.mean([e_['success'] for e_ in eps if e_['agent'] == q and e_['task'] == t_])) for t_ in range(1, 6)] for q in range(4)], episodes=eps)
        print('control', arm, {k: v for k, v in res['control'][arm].items() if k != 'episodes'}, f'({time.time()-t0:.0f}s)', flush=True)
res['seconds'] = round(time.time() - t0); os.makedirs(os.path.expanduser('~/next_work/subgoal_teaching/results/vstitch'), exist_ok=True)
json.dump(res, open(os.path.expanduser(f'~/next_work/subgoal_teaching/results/vstitch/vstitch_puzzle{A.tag}_s{A.seed}.json'), 'w'), indent=1); print('DONE', flush=True)
