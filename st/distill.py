# Distil the planner readout of the merged abstract graph into each agent's private high-level policy (high actor), so the agent
# needs no graph at run time: knowledge received from others becomes part of its own policy. Low actor and value are untouched.
# Targets: for situations s from the agent's own data and goals g drawn from the merged graph's node centres (places anyone has
# been), w = plan(s, g) in the shared channel; the rest of w copies s (the body-local low actor ignores it under rel_low).
# Usage: python distill.py <run_dir> <seed> <step> [--rel_low --steps 5000 --episodes 10 --radius_frac 0.5 --agents dir:env:q[:step],...]
import sys, os, json, time, argparse, numpy as np
ROOT = os.environ.get('OGFLEET_ROOT') or os.path.dirname(os.path.dirname(os.path.abspath(__file__))); IMPLS = os.path.join(ROOT, 'ext/ogbench/impls'); sys.path.insert(0, IMPLS); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import jax, jax.numpy as jnp, flax, optax
from utils.env_utils import make_env_and_datasets
from hiql_xy import HIQLXY, get_config
from regions import traj_bounds, region_runs, action_map
from abstract_graph import AbstractGraph, horizon_radius
ap = argparse.ArgumentParser(); ap.add_argument('dir'); ap.add_argument('seed', type=int); ap.add_argument('step', type=int)
ap.add_argument('--episodes', type=int, default=10); ap.add_argument('--rel_low', action='store_true'); ap.add_argument('--env', default='pointmaze-medium-navigate-v0')
ap.add_argument('--n_traj', type=int, default=400); ap.add_argument('--n_agents', type=int, default=4); ap.add_argument('--margin', type=float, default=2.0); ap.add_argument('--min_run', type=int, default=20)
ap.add_argument('--radius_frac', type=float, default=0.5); ap.add_argument('--horizon', type=int, default=25); ap.add_argument('--min_count', type=int, default=2)
ap.add_argument('--steps', type=int, default=5000); ap.add_argument('--batch', type=int, default=1024); ap.add_argument('--lr', type=float, default=3e-4); ap.add_argument('--n_targets', type=int, default=100000)
ap.add_argument('--agents', default=''); ap.add_argument('--tag', default=''); ap.add_argument('--s_from', default='nodes', choices=['own', 'nodes']); ap.add_argument('--s_jitter', type=float, default=0.5); A = ap.parse_args()
cfg = get_config(); cfg.rel_low = A.rel_low; cpu = jax.devices('cpu')[0]
SPEC = [(a.split(':') + [str(A.step)])[:4] for a in A.agents.split(',')] if A.agents else [[A.dir, A.env, str(q), str(A.step)] for q in range(A.n_agents)]
BODY = {}
def body(name):
    if name not in BODY:
        env, train, _ = make_env_and_datasets(name); starts, ends = traj_bounds(train); src = np.random.default_rng(A.seed).permutation(len(ends))[:A.n_traj]
        BODY[name] = dict(env=env, train=train, starts=starts, ends=ends, src=src, obs=np.asarray(train['observations']), tmpl=HIQLXY.create(0, train['observations'][:1], train['actions'][:1], cfg), adim=train['actions'].shape[-1])
    return BODY[name]
def load(tmpl, f): return flax.serialization.from_bytes(tmpl.network.params, open(f, 'rb').read())

runs_all, agraphs, radii = [], [], []
for d, e, q, _ in SPEC:
    B = body(e); runs = [B['obs'][r] for r in region_runs(B['train'], B['starts'], B['ends'], B['src'], int(q), A.margin, A.min_run)]
    r = horizon_radius([Z[:, :2] for Z in runs], A.horizon, A.radius_frac); ag = AbstractGraph(r)
    for Z in runs: ag.add_run(Z[:, :2])
    runs_all.append(runs); agraphs.append(ag); radii.append(r)
merged = AbstractGraph.merge([g.message(A.min_count) for g in agraphs], float(np.mean(radii))); nodes = merged.C
out = dict(cmd=' '.join(sys.argv), start=time.strftime('%Y-%m-%dT%H:%M:%S'), args=vars(A), spec=SPEC, merged=dict(nodes=len(nodes), edges=len(merged.edges)), agents=[])

def evaluate(env, ag, M):
    actor = jax.jit(ag.sample_actions); key = jax.random.PRNGKey(A.seed); res = []
    for task in range(1, 6):
        succ = []
        for _ in range(A.episodes):
            ob, info = env.reset(options=dict(task_id=task)); g = info['goal']; done = False
            while not done:
                key, sk = jax.random.split(key); a = np.asarray(actor(ob, g, seed=sk, temperature=0.0))
                ob, _, term, trunc, info = env.step(np.clip(M.T @ a, -1, 1)); done = term or trunc
            succ.append(float(info['success']))
        res.append(float(np.mean(succ)))
    return res

for j, (d, e, q, st) in enumerate(SPEC):
    B = body(e); M = action_map(int(q), B['adim']); params = load(B['tmpl'], f'{d}/alone_s{A.seed}_a{q}_step{st}.msgpack')
    ag = B['tmpl'].replace(network=B['tmpl'].network.replace(params=params, tx=optax.adam(A.lr), opt_state=optax.adam(A.lr).init(params)))
    rng = np.random.default_rng(A.seed * 10 + j); S = np.concatenate(runs_all[j]); S = S[rng.integers(0, len(S), A.n_targets)]
    if A.s_from == 'nodes':  # v2: situations from the whole merged graph (node centres + jitter inside the node radius), body part from own data; v1 used own-quadrant situations only and failed on tasks that start elsewhere
        ang = rng.uniform(0, 2 * np.pi, A.n_targets); rad = merged.r * A.s_jitter * np.sqrt(rng.uniform(0, 1, A.n_targets))
        S[:, :2] = nodes[rng.integers(0, len(nodes), A.n_targets)] + np.stack([rad * np.cos(ang), rad * np.sin(ang)], 1)
    G_xy = nodes[rng.integers(0, len(nodes), A.n_targets)]; plan = merged.planner(radii[j] / A.radius_frac)
    W = S.copy(); G = S.copy(); G[:, :2] = G_xy
    for i in range(A.n_targets): W[i, :2] = plan(S[i, :2], G_xy[i])[0][:2]
    S, G, W = [jnp.asarray(x, jnp.float32) for x in (S, G, W)]
    def loss_fn(p, s, g, w):
        dist = ag.network.select('high_actor')(s, g, params=p); return -dist.log_prob(w).mean()
    @jax.jit
    def train_step(net, s, g, w):
        l, grads = jax.value_and_grad(loss_fn)(net.params, s, g, w); return net.apply_gradients(grads=grads), l
    net = ag.network; t0 = time.time()
    for it in range(A.steps):
        k = np.random.randint(0, A.n_targets, A.batch); net, l = train_step(net, S[k], G[k], W[k])
        if (it + 1) % 1000 == 0: print(f'agent {j} step {it+1} nll {float(l):.3f} ({time.time()-t0:.0f}s)', flush=True)
    dist = jax.device_put(ag.replace(network=net), cpu); own = jax.device_put(ag, cpu)
    r = dict(agent=j, env=e, quadrant=int(q), own_high=evaluate(B['env'], own, M), distilled=evaluate(B['env'], dist, M), final_nll=float(l))
    print(f'agent {j} own_high {np.mean(r["own_high"]):.2f} distilled {np.mean(r["distilled"]):.2f} {r["distilled"]}', flush=True)
    out['agents'].append(r); json.dump(out, open(f'{A.dir}/distill{A.tag}_s{A.seed}_step{A.step}.json', 'w'))
    open(f'{A.dir}/distilled{A.tag}_s{A.seed}_a{q}_step{A.step}.msgpack', 'wb').write(flax.serialization.to_bytes(net.params))
print('DONE', flush=True)
