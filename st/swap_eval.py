# Bottleneck test: give each "alone" agent the subgoal picker (high actor) of the pooled agent, keep its own low actor
# and value. If success jumps toward pooled, subgoal choice is the bottleneck; if not, the low-level controller is.
# Subgoals live in the shared x-y space, so the pooled high actor is valid for every body.
# Usage: python swap_eval.py <pilot_dir> <seed> <step> [--episodes N]
import sys, os, json, time, argparse, numpy as np
ROOT = os.environ.get('OGFLEET_ROOT') or os.path.dirname(os.path.dirname(os.path.abspath(__file__))); IMPLS = os.path.join(ROOT, 'ext/ogbench/impls'); sys.path.insert(0, IMPLS); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import jax, flax
from utils.env_utils import make_env_and_datasets
from hiql_xy import HIQLXY, get_config
ap = argparse.ArgumentParser(); ap.add_argument('dir'); ap.add_argument('seed', type=int); ap.add_argument('step', type=int)
ap.add_argument('--episodes', type=int, default=10); ap.add_argument('--rel_low', action='store_true'); ap.add_argument('--env', default='pointmaze-medium-navigate-v0'); A = ap.parse_args()
MAPS = [np.eye(2), np.array([[0., -1.], [1., 0.]]), np.array([[-1., 0.], [0., 1.]]), np.array([[0., 1.], [1., 0.]])]
cfg = get_config(); cfg.rel_low = A.rel_low; env, train, _ = make_env_and_datasets(A.env)
cpu = jax.devices('cpu')[0]
tmpl = HIQLXY.create(0, train['observations'][:1], train['actions'][:1], cfg)
def load(f): return flax.serialization.from_bytes(tmpl.network.params, open(f, 'rb').read())
def with_params(p): return jax.device_put(tmpl.replace(network=tmpl.network.replace(params=p)), cpu)
pooled = load(f'{A.dir}/pooled_s{A.seed}_a0_step{A.step}.msgpack')

def evaluate(ag, M):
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

out = dict(cmd=' '.join(sys.argv), start=time.strftime('%Y-%m-%dT%H:%M:%S'), agents=[])
for j, M in enumerate(MAPS):
    own = load(f'{A.dir}/alone_s{A.seed}_a{j}_step{A.step}.msgpack')
    swap = dict(own); swap['modules_high_actor'] = pooled['modules_high_actor']
    r = dict(agent=j, own=evaluate(with_params(own), M), pooled_high=evaluate(with_params(swap), M))
    if j == 0:  # identity body: the reverse swap (own high actor, pooled low actor and value) is also valid
        rev = dict(pooled); rev['modules_high_actor'] = own['modules_high_actor']; r['own_high_pooled_low'] = evaluate(with_params(rev), M)
    out['agents'].append(r); print({k: (round(float(np.mean(v)), 2) if isinstance(v, list) else v) for k, v in r.items()}, flush=True)
out['pooled'] = evaluate(with_params(pooled), MAPS[0]); print('pooled', round(float(np.mean(out['pooled'])), 2), flush=True)
json.dump(out, open(f'{A.dir}/swap_s{A.seed}_step{A.step}.json', 'w')); print('DONE', flush=True)
