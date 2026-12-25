# Baseline (2026-12-25, owner's question): a value network over the channel only, V(z, g), trained by every agent on its own region and averaged at the server.
# It fits any mix of bodies. Loss, network and goal mixture are HIQL's (IVL expectile 0.7, gamma 0.99, 3x512 twin, layer norm, tau 0.005, goals 0.2 current / 0.5 geometric future / 0.3 random).
# Variants (fixed before any score was seen): own1000 = random goals from the agent's own data, average every 1000 steps; named1000 / named10 = random goals are named points
# anywhere some agent has data (the server names them; values can then spread between regions through the average), average every 1000 / 10 steps;
# pool = the same network on all source trajectories (centralised reference). Optimiser states stay local. Read out by st/vstitch.py --fedv, arms fedv_<variant>[_hop].
# Usage: fed_channel_value.py <seed> --env E --n_traj 400 --steps 100000 --variant named10 --out DIR
import sys, os, json, time, argparse, subprocess, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.environ.get('OGFLEET_ROOT') or os.path.dirname(HERE); sys.path.insert(0, os.path.join(ROOT, 'ext/ogbench/impls')); sys.path.insert(0, HERE)
import jax, jax.numpy as jnp, flax, optax
from utils.env_utils import make_env_and_datasets
from utils.networks import GCValue
from regions import traj_bounds, region_runs, maze_centre
ap = argparse.ArgumentParser(); ap.add_argument('seed', type=int); ap.add_argument('--env', default='pointmaze-medium-navigate-v0'); ap.add_argument('--n_traj', type=int, default=400); ap.add_argument('--margin', type=float, default=2.0)
ap.add_argument('--steps', type=int, default=100000); ap.add_argument('--variant', choices=['own1000', 'named1000', 'named10', 'pool'], required=True); ap.add_argument('--out', required=True); A = ap.parse_args()
t0 = time.time(); GAMMA, TAU, B = 0.99, 0.005, 1024; SYNC = 10 if A.variant == 'named10' else 1000
_, train, _ = make_env_and_datasets(A.env); XY = np.asarray(train['observations'])[:, :2].astype(np.float32); st, en = traj_bounds(train)
src = np.random.default_rng(A.seed).permutation(len(en))[:A.n_traj]  # the source trajectories of the paper's agents
RUNS = [[np.arange(st[t], en[t] + 1) for t in src]] if A.variant == 'pool' else [region_runs(train, st, en, src, q, A.margin, 20, maze_centre(A.env)) for q in range(4)]
n = len(RUNS); sizes = [sum(map(len, r)) for r in RUNS]; L = max(sizes); P = np.zeros((n, L, 2), np.float32); END = np.zeros((n, L), np.int32); VAL = []
for j, runs in enumerate(RUNS):
    P[j, :sizes[j]] = XY[np.concatenate(runs)]; e = np.cumsum([len(r) for r in runs]) - 1; END[j, :sizes[j]] = np.repeat(e, [len(r) for r in runs]); VAL.append(np.flatnonzero(np.arange(sizes[j]) != END[j, :sizes[j]]))
NV = np.array([len(v) for v in VAL]); V_ = np.zeros((n, NV.max()), np.int32)
for j in range(n): V_[j, :NV[j]] = VAL[j]
allp = np.concatenate([P[j, :sizes[j]] for j in range(n)]); c = np.unique(np.floor(allp / 0.5).astype(int), axis=0); r0 = np.random.default_rng(A.seed)
NAMED = jnp.asarray(((c[r0.integers(0, len(c), 20000)] + r0.random((20000, 2))) * 0.5).astype(np.float32))  # uniform over the 0.5-unit cells some agent visited
net = GCValue(hidden_dims=(512, 512, 512), layer_norm=True, ensemble=True); opt = optax.adam(3e-4); p0 = net.init(jax.random.PRNGKey(A.seed), P[0, :1], P[0, :1])
stack = lambda t: jax.tree_util.tree_map(lambda x: jnp.stack([x] * n), t); par, tar = stack(p0), stack(p0); ost = jax.vmap(opt.init)(par)
P, END, V_, NVj, SZ = map(jnp.asarray, (P, END, V_, NV, np.array(sizes))); own = A.variant in ('own1000', 'pool')
def step1(p, t, o, k, X, E, V, nv, sz):
    k1, k2, k3, k4, k5 = jax.random.split(k, 5); i = V[jax.random.randint(k1, (B,), 0, nv)]; off = 1 + jnp.floor(jnp.log(jax.random.uniform(k2, (B,), minval=1e-7)) / jnp.log(GAMMA)).astype(jnp.int32)
    gt = jnp.minimum(i + off, E[i]); ri = jax.random.randint(k3, (B,), 0, sz); u = jax.random.uniform(k4, (B,)); cur, fut = u < 0.2, (u >= 0.2) & (u < 0.7); gi = jnp.where(cur, i, jnp.where(fut, gt, ri))
    g = X[gi]; hit = gi == i
    if not own: rnd = ~(cur | fut); g = jnp.where(rnd[:, None], NAMED[jax.random.randint(k5, (B,), 0, len(NAMED))], g); hit = hit & ~rnd  # a foreign goal is never marked as reached
    s, s2 = X[i], X[i + 1]; r = hit.astype(jnp.float32) - 1.0; m = 1.0 - hit.astype(jnp.float32); n1, n2 = net.apply(t, s2, g); v1t, v2t = net.apply(t, s, g)
    adv = r + GAMMA * m * jnp.minimum(n1, n2) - (v1t + v2t) / 2; w = jnp.where(adv >= 0, 0.7, 0.3); q1, q2 = r + GAMMA * m * n1, r + GAMMA * m * n2
    def loss(p): v1, v2 = net.apply(p, s, g); return (w * (q1 - v1) ** 2).mean() + (w * (q2 - v2) ** 2).mean()
    l, gr = jax.value_and_grad(loss)(p); up, o = opt.update(gr, o, p); p = optax.apply_updates(p, up); return p, jax.tree_util.tree_map(lambda a, b: TAU * a + (1 - TAU) * b, p, t), o, l
@jax.jit
def rounds(par, tar, ost, key):  # 1000 steps, averaged every SYNC steps
    def body(cy, x):
        p, t, o, key = cy; key, k = jax.random.split(key); p, t, o, l = jax.vmap(step1)(p, t, o, jax.random.split(k, n), P, END, V_, NVj, SZ); return (p, t, o, key), l
    def rnd(cy, x):
        (p, t, o, key), l = jax.lax.scan(body, cy, None, length=SYNC); avg = lambda T: jax.tree_util.tree_map(lambda a: jnp.broadcast_to(a.mean(0), a.shape), T); return (avg(p), avg(t), o, key), l[-1]
    (par, tar, ost, key), l = jax.lax.scan(rnd, (par, tar, ost, key), None, length=1000 // SYNC); return par, tar, ost, key, l[-1]
os.makedirs(A.out, exist_ok=True); tag = f'{A.variant}_s{A.seed}'; key = jax.random.PRNGKey(1000 + A.seed); print('transitions', sizes, 'averaged every', SYNC, 'named cells', len(c), flush=True)
for b in range(A.steps // 1000):
    par, tar, ost, key, l = rounds(par, tar, ost, key)
    if b % 10 == 0 or b == A.steps // 1000 - 1: print(f'step {(b + 1) * 1000} loss {np.round(np.asarray(l), 3).tolist()} ({time.time() - t0:.0f}s)', flush=True)
open(f'{A.out}/{tag}.msgpack', 'wb').write(flax.serialization.to_bytes(jax.tree_util.tree_map(lambda x: x[0], par)))
json.dump(dict(cmd=' '.join(sys.argv), seed=A.seed, variant=A.variant, sync=SYNC, steps=A.steps, transitions=sizes, commit=subprocess.run(['git', '-C', HERE, 'rev-parse', '--short', 'HEAD'], capture_output=True, text=True).stdout.strip(), sec=time.time() - t0), open(f'{A.out}/{tag}.json', 'w')); print('DONE', flush=True)
