# Learning the channel (2026-12-26, owner: "learned channel in paper 1"). Each agent j learns a private projection psi_j: own observation -> Z = R^d.
# What the fleet needs from Z: one shared hop-cost head f(z, z') must reproduce every agent's own hop costs (the costs it would publish), so Z is a
# statistic of the private state that is SUFFICIENT for the fleet's costs; a noise bottleneck keeps it MINIMAL (only what the others want to know).
# Alignment: within a body the server averages psi (a shared encoder on a shared sensor is the strongest anchor, docs/NOTES_subgoal_theory.md);
# across bodies it needs public anchors (--anchors, stage 2). The controllers and values are the trained HIQL agents, untouched: Z is used only by
# the server to name points, to index hop costs and to pick candidates (st/vchan.py); the controller is handed a raw state of its own data (the lift).
# Teacher: the agent's own value V_j inverted to steps, clipped to --cutoff, on pairs of its own region data (half within one run, half random).
# Output: results/chan/chan<tag>_s<seed>.msgpack (psi per agent, f) and .json (losses, probe R^2 of z -> x-y and z -> body state, alignment error on
# overlap pairs; the x-y diagnostics use the true position, which the method never sees).
# Usage: python3 -I st/learn_channel.py <seed> --env pointmaze-medium-navigate-v0 --dir results/region_rel --step 100000 [--d 2 --align avg|none]
import sys, os, json, time, argparse, numpy as np
ROOT = os.environ.get('OGFLEET_ROOT') or os.path.dirname(os.path.dirname(os.path.abspath(__file__))); IMPLS = os.path.join(ROOT, 'ext/ogbench/impls'); sys.path.insert(0, IMPLS); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import jax, jax.numpy as jnp, flax, flax.linen as nn, optax
GAMMA = 0.99

class MLP(nn.Module):
    dims: tuple
    @nn.compact
    def __call__(self, x):
        for i, d in enumerate(self.dims):
            x = nn.Dense(d)(x)
            if i < len(self.dims) - 1: x = nn.LayerNorm()(x); x = nn.gelu(x)
        return x

def steps_from_value(v):
    """Value -> steps, the inversion of vstitch.py."""
    v = np.clip(np.asarray(v, np.float64), -1 / (1 - GAMMA) * 0.999, 0.0); return np.log(1 + (1 - GAMMA) * v) / np.log(GAMMA)

def load_channel(path):
    """-> dict with 'psi': list of callables obs(np) -> z(np), one per agent, 'd', 'meta' (the json)."""
    meta = json.load(open(path.replace('.msgpack', '.json'))); blob = flax.serialization.msgpack_restore(open(path, 'rb').read())
    psi_net = MLP(tuple(meta['psi_dims'])); fns = []
    for j in range(meta['n_agents']):
        p = blob[f'psi_{j}']; mu, sd = np.asarray(meta['norm_mean'][j], np.float32), np.asarray(meta['norm_std'][j], np.float32)
        ap = jax.jit(lambda x, p=p, mu=mu, sd=sd: psi_net.apply({'params': p}, (x - mu) / sd))
        fns.append(lambda X, ap=ap: np.asarray(ap(np.asarray(X, np.float32))))
    dec_net = MLP(tuple(meta['dec_dims'])); decs = []
    for j in range(meta['n_agents']):
        p = blob[f'dec_{j}']; ad = jax.jit(lambda z, p=p: dec_net.apply({'params': p}, z)); decs.append(lambda Z, ad=ad: np.asarray(ad(np.asarray(Z, np.float32))))
    return dict(psi=fns, dec=decs, d=meta['d'], meta=meta)

if __name__ == '__main__':
    from utils.env_utils import make_env_and_datasets
    from hiql_xy import HIQLXY, get_config
    from regions import traj_bounds, region_runs, maze_centre
    ap = argparse.ArgumentParser(); ap.add_argument('seed', type=int)
    ap.add_argument('--env', default='pointmaze-medium-navigate-v0'); ap.add_argument('--dir', default=os.path.join(ROOT, 'results/region_rel')); ap.add_argument('--step', type=int, default=100000)
    ap.add_argument('--agents', default='', help='mixed fleet: dir:env:index:step per agent, comma separated (as vstitch.py); psi is averaged only among agents of the same env')
    ap.add_argument('--n_traj', type=int, default=400); ap.add_argument('--margin', type=float, default=2.0); ap.add_argument('--cutoff', type=float, default=50.0)
    ap.add_argument('--d', type=int, default=2); ap.add_argument('--hidden', type=int, default=256); ap.add_argument('--rounds', type=int, default=200); ap.add_argument('--local', type=int, default=50); ap.add_argument('--batch', type=int, default=1024); ap.add_argument('--lr', type=float, default=3e-4)
    ap.add_argument('--align', default='avg', choices=['avg', 'none'], help='avg: the server averages psi among agents of one body every round (the within-body anchor); none: psi private (negative control). f is averaged in both')
    ap.add_argument('--noise', type=float, default=1.0, help='bottleneck: std of the Gaussian noise added to z in training (0 = none)'); ap.add_argument('--beta', type=float, default=1e-3, help='bottleneck: weight of mean ||z||^2 (with the noise this is a fixed-variance information bottleneck)')
    ap.add_argument('--same_run', type=float, default=0.5, help='share of training pairs taken within one run of the agent (the rest random pairs of its region)')
    ap.add_argument('--anchor', default='none', choices=['none', 'dec'], help='dec (redesign 2, 26 Dec 23:50): one decoder per body, z -> the agent\'s private goal interface (x-y), trained with psi and averaged like it; two places cannot share a code (forbids the folds that failed the 26 Dec gate). none: costs only')
    ap.add_argument('--lam', type=float, default=1.0, help='weight of the anchor decoder loss (normalised x-y units)')
    ap.add_argument('--dec_steps', type=int, default=3000, help='training steps of each agent\'s private decoder z -> goal interface'); ap.add_argument('--tag', default=''); ap.add_argument('--out', default=os.path.join(ROOT, 'results/chan'))
    A = ap.parse_args(); t0 = time.time(); rng = np.random.default_rng(A.seed)
    SPEC = [(d_, e_, int(i_), int(s_)) for d_, e_, i_, s_ in (x.split(':') for x in A.agents.split(','))] if A.agents else [(A.dir, A.env, q, A.step) for q in range(4)]
    ENVS, TRS, OS, TMPLS, SRCS, BOUNDS = {}, {}, {}, {}, {}, {}
    for d_, e_, i_, s_ in SPEC:
        if e_ in ENVS: continue
        env_, train_, _ = make_env_and_datasets(e_); ENVS[e_] = env_; TRS[e_] = train_; OS[e_] = np.asarray(train_['observations'], np.float32); BOUNDS[e_] = traj_bounds(train_)
        cfg_ = get_config(); cfg_.rel_low = True; TMPLS[e_] = HIQLXY.create(0, OS[e_][:1], np.asarray(train_['actions'][:1]), cfg_); SRCS[e_] = np.random.default_rng(A.seed).permutation(len(BOUNDS[e_][1]))[:A.n_traj]
    vf = jax.jit(lambda ag, s, g: ag.V(s, g))
    AG, RUNS, IDX, NORM = [], [], [], []
    for q, (d_, e_, i_, s_) in enumerate(SPEC):
        tm_ = TMPLS[e_]; p = flax.serialization.from_bytes(tm_.network.params, open(f'{d_}/alone_s{A.seed}_a{i_}_step{s_}.msgpack', 'rb').read()); AG.append(tm_.replace(network=tm_.network.replace(params=p)))
        st_, en_ = BOUNDS[e_]; runs = region_runs(TRS[e_], st_, en_, SRCS[e_], i_, A.margin, 20, maze_centre(e_)); RUNS.append(runs); IDX.append(np.concatenate(runs))
        O_ = OS[e_]; NORM.append((O_.mean(0), O_.std(0) + 1e-6))  # body-level normaliser from the public dataset file, the same for every agent of a body (so psi can be averaged)
    print(f'agents {len(SPEC)}, region transitions {[len(i) for i in IDX]}, bodies {[e_.split("-")[0] for _, e_, _, _ in SPEC]} ({time.time()-t0:.0f}s)', flush=True)
    psi_dims = (A.hidden, A.hidden, A.d); f_dims = (A.hidden, A.hidden, 1); psi_net = MLP(psi_dims); f_net = MLP(f_dims)
    k0 = jax.random.PRNGKey(A.seed); od = {e_: OS[e_].shape[1] for e_ in OS}
    PSI = [psi_net.init(jax.random.fold_in(k0, q), jnp.zeros((1, od[SPEC[q][1]])))['params'] for q in range(len(SPEC))]
    f0 = f_net.init(jax.random.fold_in(k0, 999), jnp.zeros((1, 2 * A.d)))['params']; F = [f0 for _ in SPEC]  # every agent starts from the same f
    da_net = MLP((128, 128, 2)); DA = [da_net.init(jax.random.fold_in(k0, 7000 + q), jnp.zeros((1, A.d)))['params'] for q in range(len(SPEC))]  # anchor decoder (redesign 2), averaged within a body like psi
    opt = optax.adam(A.lr); OPT = [opt.init((PSI[q], F[q], DA[q])) for q in range(len(SPEC))]
    def loss_fn(params, key, S, G, c, mu, sd):
        pp, fp, dp = params; zs = psi_net.apply({'params': pp}, (S - mu) / sd); zg = psi_net.apply({'params': pp}, (G - mu) / sd)
        k1, k2 = jax.random.split(key); zs_n = zs + A.noise * jax.random.normal(k1, zs.shape); zg_n = zg + A.noise * jax.random.normal(k2, zg.shape)
        pred = f_net.apply({'params': fp}, jnp.concatenate([zs_n, zg_n], -1))[:, 0]
        mse = jnp.mean((pred - c / A.cutoff) ** 2); bott = jnp.mean(jnp.sum(zs ** 2, -1) + jnp.sum(zg ** 2, -1)) / 2
        if A.anchor == 'dec':  # the agent's private goal interface decoded from the clean code; the decoder is shared within the body, so one code cannot mean two places
            anc = (jnp.mean((da_net.apply({'params': dp}, zs) - (S[:, :2] - mu[:2]) / sd[:2]) ** 2) + jnp.mean((da_net.apply({'params': dp}, zg) - (G[:, :2] - mu[:2]) / sd[:2]) ** 2)) / 2
            return mse + A.beta * bott + A.lam * anc, (mse, bott)
        return mse + A.beta * bott, (mse, bott)
    @jax.jit
    def update(params, ost, key, S, G, c, mu, sd):
        (l, aux), g = jax.value_and_grad(loss_fn, has_aux=True)(params, key, S, G, c, mu, sd); u, ost = opt.update(g, ost); return optax.apply_updates(params, u), ost, l, aux
    def batch(q):
        """pairs of agent q's region data: --same_run within one run (gap <= cutoff), the rest random; target = the agent's own value in steps, clipped to cutoff"""
        O_ = OS[SPEC[q][1]]; n_same = int(A.batch * A.same_run); runs = RUNS[q]; lens = np.array([len(r) for r in runs]); pr = lens / lens.sum()
        ri = rng.choice(len(runs), n_same, p=pr); a = np.array([rng.integers(0, len(runs[i])) for i in ri]); gap = rng.integers(1, int(A.cutoff) + 1, n_same)
        b = np.minimum(a + gap, lens[ri] - 1); s_idx = np.array([runs[i][x] for i, x in zip(ri, a)]); g_idx = np.array([runs[i][x] for i, x in zip(ri, b)])
        s_idx = np.concatenate([s_idx, rng.choice(IDX[q], A.batch - n_same)]); g_idx = np.concatenate([g_idx, rng.choice(IDX[q], A.batch - n_same)])
        S, G = O_[s_idx], O_[g_idx]; c = np.clip(steps_from_value(vf(AG[q], S, G)), 1.0, A.cutoff).astype(np.float32); return S, G, c
    def average(trees):
        return jax.tree_util.tree_map(lambda *x: sum(x) / len(x), *trees)
    hist = []
    for r in range(A.rounds):
        L = []
        for q in range(len(SPEC)):
            mu, sd = NORM[q]; params, ost = (PSI[q], F[q], DA[q]), OPT[q]
            for it in range(A.local):
                S, G, c = batch(q); k0, k1 = jax.random.split(k0); params, ost, l, aux = update(params, ost, k1, S, G, c, mu, sd)
            PSI[q], F[q], DA[q] = params; OPT[q] = ost; L.append((float(l), float(aux[0]), float(aux[1])))
        F = [average(F)] * len(SPEC)  # the fleet's one hop-cost head
        if A.align == 'avg':  # the within-body anchor: one psi per body
            for e_ in od:
                ids = [q for q in range(len(SPEC)) if SPEC[q][1] == e_]; avg = average([PSI[q] for q in ids]); avg_d = average([DA[q] for q in ids])
                for q in ids: PSI[q] = avg; DA[q] = avg_d
        hist.append(dict(round=r, loss=[x[0] for x in L], mse=[x[1] for x in L], bott=[x[2] for x in L]))
        if r % 20 == 0 or r == A.rounds - 1: print(f'round {r}: mse {np.round([x[1] for x in L], 4).tolist()} bott {np.round([x[2] for x in L], 2).tolist()} ({time.time()-t0:.0f}s)', flush=True)
    # ---- diagnostics (use the true x-y, which the method never sees): what z carries, and whether the agents' z agree where their regions overlap
    enc = jax.jit(lambda p, x: psi_net.apply({'params': p}, x))
    def encode(q, X): mu, sd = NORM[q]; return np.asarray(enc(PSI[q], (np.asarray(X, np.float32) - mu) / sd))
    def ridge_r2(Zt, Y, lam=1e-3):
        n = len(Zt); tr, te = np.arange(n) % 2 == 0, np.arange(n) % 2 == 1; X = np.concatenate([Zt, np.ones((n, 1))], 1)
        W = np.linalg.solve(X[tr].T @ X[tr] + lam * np.eye(X.shape[1]), X[tr].T @ Y[tr]); P = X[te] @ W
        ss = ((Y[te] - Y[te].mean(0)) ** 2).sum(0); return float(np.mean(1 - ((Y[te] - P) ** 2).sum(0) / np.maximum(ss, 1e-9)))
    probe, Zall, REACH = [], [], []; print(f'training done ({time.time()-t0:.0f}s)', flush=True)
    for q in range(len(SPEC)):
        O_ = OS[SPEC[q][1]]; sub = IDX[q][::5]; Zq = encode(q, O_[sub]); Zall.append(Zq)
        probe.append(dict(agent=q, r2_xy=ridge_r2(Zq, O_[sub, :2]), r2_body=ridge_r2(Zq, O_[sub, 2:]) if O_.shape[1] > 2 else None, z_std=np.std(Zq, 0).round(3).tolist()))
        ia = np.concatenate([r[25:] for r in RUNS[q] if len(r) > 25]); ib = np.concatenate([r[:-25] for r in RUNS[q] if len(r) > 25]); dd = np.linalg.norm(encode(q, O_[ia]) - encode(q, O_[ib]), axis=1); REACH.append(float(np.median(dd)))  # 25-step displacement in Z: the reach unit of this agent
    # ---- private decoders (agent side, never shared): z -> the controller's goal interface (x-y on mazes), fitted on the agent's own data. The controller
    #      accepts raw goal states, so a named point of the channel must be turned back into one; the decoder extrapolates a little past the agent's data (one reach).
    print(f'probe done ({time.time()-t0:.0f}s)', flush=True); dec_dims = (128, 128, 2); dec_net = MLP(dec_dims); DEC = []; dopt = optax.adam(1e-3)
    @jax.jit
    def dupd(p, s, Zb, Yb):
        l, g = jax.value_and_grad(lambda p: jnp.mean((dec_net.apply({'params': p}, Zb) - Yb) ** 2))(p); u, s = dopt.update(g, s); return optax.apply_updates(p, u), s, l
    for q in range(len(SPEC)):
        O_ = OS[SPEC[q][1]]; Zq = encode(q, O_[IDX[q]]); Yq = O_[IDX[q], :2]; pd = dec_net.init(jax.random.fold_in(k0, 5000 + q), jnp.zeros((1, A.d)))['params']; sd_ = dopt.init(pd)
        for it in range(A.dec_steps):
            b = rng.integers(0, len(Zq), 1024); pd, sd_, l = dupd(pd, sd_, Zq[b], Yq[b])
        DEC.append(pd); probe[q]['dec_mse'] = float(l)
    print('decoder mse (x-y units^2)', [round(p_['dec_mse'], 4) for p_ in probe], flush=True)
    align = []
    from scipy.spatial import cKDTree
    for i in range(len(SPEC)):
        for j in range(i + 1, len(SPEC)):
            Oi, Oj = OS[SPEC[i][1]], OS[SPEC[j][1]]; si, sj = IDX[i][::5], IDX[j][::5]; tree = cKDTree(Oj[sj, :2]); d_, k_ = tree.query(Oi[si, :2]); m = d_ < 0.5
            if m.sum() < 20: align.append(dict(pair=[i, j], n=int(m.sum()), err=None)); continue
            zi = encode(i, Oi[si[m]]); zj = encode(j, Oj[sj[k_[m]]]); err = float(np.median(np.linalg.norm(zi - zj, axis=1)) / np.mean([REACH[i], REACH[j]]))
            align.append(dict(pair=[i, j], n=int(m.sum()), err=err))  # median Z-distance of co-located states, in reach units; well below 1 means aligned
    # ---- folds (26 Dec 23:30 finding): the converse of alignment. States of agent i that have a state of agent j within the cover radius in Z but far away
    #      in x-y: distinct abstract states that the server would merge. The 26 Dec gate failed on these (agents 1 and 3: 96% near in Z, half of them > 3 units apart).
    for a_ in align:
        i, j = a_['pair']; Oi, Oj = OS[SPEC[i][1]], OS[SPEC[j][1]]; si, sj = IDX[i][::5], IDX[j][::5]; d_, k_ = cKDTree(Zall[j]).query(Zall[i]); near = d_ <= 0.3 * REACH[i]
        dx = np.linalg.norm(Oi[si][near, :2] - Oj[sj][k_[near], :2], axis=1) if near.any() else np.zeros(0)
        a_['near'] = float(near.mean()); a_['fold'] = float((dx > 3.0).mean()) if len(dx) else None; a_['fold_median_xy'] = float(np.median(dx)) if len(dx) else None
    print('folds (share of agent i states with a j state within cover in Z; share of those > 3 units apart in x-y)', [(a_['pair'], round(a_['near'], 2), None if a_['fold'] is None else round(a_['fold'], 2)) for a_ in align], flush=True)
    print('probe', probe, flush=True); print('reach in Z', np.round(REACH, 3).tolist(), flush=True); print('alignment (overlap pairs, Z-distance / reach)', [(a['pair'], a['n'], None if a['err'] is None else round(a['err'], 2)) for a in align], flush=True)
    os.makedirs(A.out, exist_ok=True); base = os.path.join(A.out, f'chan{A.tag}_s{A.seed}')
    open(base + '.msgpack', 'wb').write(flax.serialization.msgpack_serialize({**{f'psi_{q}': PSI[q] for q in range(len(SPEC))}, **{f'dec_{q}': DEC[q] for q in range(len(SPEC))}, 'f': F[0]}))
    meta = dict(cmd=' '.join(sys.argv), seed=A.seed, agents=A.agents, spec=[list(s) for s in SPEC], n_agents=len(SPEC), d=A.d, psi_dims=list(psi_dims), f_dims=list(f_dims), dec_dims=list(dec_dims), cutoff=A.cutoff, align=A.align, anchor=A.anchor, lam=A.lam, noise=A.noise, beta=A.beta,
                norm_mean=[n[0].tolist() for n in NORM], norm_std=[n[1].tolist() for n in NORM], reach_z=REACH, probe=probe, alignment=align, history=hist[-5:], final_mse=[x[1] for x in L], seconds=round(time.time() - t0))
    json.dump(meta, open(base + '.json', 'w'), indent=1); print('CHAN DONE', base, flush=True)
