# Pilot (HANDOVER_subgoal_teaching.md section 7): point agents with different action mappings, oracle x-y subgoal space.
# Arms: alone | teach (shared subgoal pool) | teach_nofilter | fedavg (average all networks, the policy-averaging baseline) | fedavg_high (average the high-level policy only; PAvg-style) | qavg (average the value only; QAvg-style, Jin et al. 2022) | pooled (one agent, all data, same body: upper bound)
#       | share_states (region split only: every agent's x-y runs train value and high actor, own runs train the low actor; the state-only sharing baseline).
# Each agent gets a disjoint random set of trajectories and its own signed-permutation action map M_j (data actions a_j = M_j a,
# env receives M_j^T a_j). Every agent is evaluated on all 5 navigate tasks.
# Usage (from impls/ on sys.path): python pilot.py <arm> <seed> [--steps N --eval_every N --n_traj N --episodes N --quick]
import sys, os, json, time, argparse, subprocess, numpy as np
ROOT = os.environ.get('OGFLEET_ROOT') or os.path.dirname(os.path.dirname(os.path.abspath(__file__))); IMPLS = os.path.join(ROOT, 'ext/ogbench/impls'); sys.path.insert(0, IMPLS); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import jax, jax.numpy as jnp, flax
from utils.env_utils import make_env_and_datasets
from utils.datasets import Dataset, HGCDataset
from hiql_xy import HIQLXY, get_config
from regions import traj_bounds, region_runs, action_map, maze_centre, set_grid

ap = argparse.ArgumentParser(); ap.add_argument('arm'); ap.add_argument('seed', type=int)
ap.add_argument('--env', default='pointmaze-medium-navigate-v0'); ap.add_argument('--n_agents', type=int, default=4); ap.add_argument('--n_traj', type=int, default=25)
ap.add_argument('--steps', type=int, default=200000); ap.add_argument('--eval_every', type=int, default=50000); ap.add_argument('--episodes', type=int, default=10)
ap.add_argument('--sync_every', type=int, default=1000); ap.add_argument('--pool_per_agent', type=int, default=2048); ap.add_argument('--pool_batch', type=int, default=512)
ap.add_argument('--save', action='store_true', help='save each agent\'s params at every eval'); ap.add_argument('--split', default='random', choices=['random', 'region'], help='region: agent j only sees the parts of the source trajectories inside maze quadrant j (plus margin)')
ap.add_argument('--obj_local', default='', choices=['', 'all', 'rooms'], help='scene: object-local low-actor input (HIQLXY.obj_mask). all: every object hidden unless the step names it; rooms: only drawer and window hidden unless named'); ap.add_argument('--rel_low', action='store_true'); ap.add_argument('--high_xy', action='store_true', help='high-level policy over the shared channel only (x-y in, x-y out); the shared-high-level baseline (Hejna 2020, Devin 2017) when combined with fedavg_high'); ap.add_argument('--quadrants', default='', help='region split: which quadrants this run trains, e.g. 2,3 (default all n_agents); agent files are named by quadrant'); ap.add_argument('--margin', type=float, default=2.0); ap.add_argument('--min_run', type=int, default=20)
ap.add_argument('--equi', type=float, default=0.0, help='with --rep_dim: weight of the action-equivariance term on phi (latent step predicted from action and proprioception)'); ap.add_argument('--iso', type=float, default=0.0, help='with --rep_dim: weight of the local isometry term on phi (one step = one latent unit)'); ap.add_argument('--metric', action='store_true', help='with --rep_dim: value is -scale * ||phi(s) - phi(g)||, so phi is trained as an isometry to temporal distance')
ap.add_argument('--domain', default='maze', choices=['maze', 'scene', 'cube', 'puzzle'], help='puzzle: OGBench puzzle-3x3-play, channel = 9 lights, regions = bands of the light count (st/puzzle_regions.py); scene: OGBench scene-play, shared channel = object configuration, regions = drawer/window rooms (st/scene_regions.py); cube: OGBench cube-single-play, channel = cube xyz, regions = table strips or quadrants (st/cube_regions.py)'); ap.add_argument('--regions', default='strips', choices=['strips', 'quadrants'], help='cube: region split')
ap.add_argument('--chan', default='objects', choices=['objects', 'hand'], help='scene channel: objects (7-d object configuration) | hand (10-d: effector xyz + objects)'); ap.add_argument('--event_eps', type=float, default=0.0, help='scene: >0 = event goals (st/event_goals.py): the low actor\'s goal is the first state within --event_max steps whose shared channel moved more than this; 0 = HIQL\'s s_{t+k}'); ap.add_argument('--event_max', type=int, default=50)
ap.add_argument('--rep_dim', type=int, default=0, help='>0: learned situation space of this dimension, no shared frame (st/hiql_rep.py); arms rep (private phi) and rep_avg (server averages phi only)')
ap.add_argument('--grid', default='', help='maze fleet-size study: region split as RxC cells over the data extent (e.g. 1x2 for 2 agents, 2x3 for 6); default quadrants')
ap.add_argument('--private_frame', default='none', choices=['none', 'rigid', 'similarity'], help='mazes: agent q observes x-y (and, on ant, x-y velocity) in its own private frame (st/align.py private_transform(seed, q)); no shared frame anywhere in training')
ap.add_argument('--out', default=os.path.join(ROOT, 'results/pilot'))
A = ap.parse_args(); set_grid(A.grid)
import align as AL
assert A.private_frame == 'none' or (A.split == 'region' and A.arm in ('rep', 'alone')), '--private_frame: region split, per-agent arms only'
def PF(q, X):
    """Agent q's private view of observations X: x-y (obs 0:2) by its similarity transform; on ant (29-d) also the x-y velocity (obs 15:17) by the linear part."""
    if A.private_frame == 'none': return X
    T = AL.private_transform(A.seed, int(q), A.private_frame); X = np.array(X, np.float32, copy=True)
    X[..., :2] = AL.apply(T, X[..., :2].reshape(-1, 2)).reshape(X[..., :2].shape)
    if X.shape[-1] == 29: X[..., 15:17] = (X[..., 15:17].reshape(-1, 2) @ T[:2, :2].T).reshape(X[..., 15:17].shape)
    return X
commit = subprocess.run(['git', '-C', IMPLS, 'rev-parse', '--short', 'HEAD'], capture_output=True, text=True).stdout.strip()
os.makedirs(A.out, exist_ok=True); tag = f'{A.arm}{"_xy" if A.high_xy else ""}_s{A.seed}'
if A.rep_dim: from hiql_rep import HIQLRep as HIQLXY, get_config as rep_config; cfg = rep_config(A.rep_dim, A.metric, A.iso, A.equi)
else: cfg = get_config()
if A.domain == 'scene': from scene_regions import configure, scene_region_runs, channel; configure(cfg, A.chan, A.obj_local)
if A.domain == 'cube': from cube_regions import configure, cube_region_runs, channel, set_regions; configure(cfg); set_regions(A.regions, A.n_agents)
if A.domain == 'puzzle': from puzzle_regions import configure, puzzle_region_runs, channel, set_size; set_size(A.env); configure(cfg, 'lights', A.obj_local)
if A.event_eps > 0: from event_goals import EventHGCDataset; assert A.domain in ('scene', 'cube', 'puzzle')
if 'doors' in A.env: import bodyworld; bodyworld.install()
env, train, _ = make_env_and_datasets(A.env)
QS = [int(q) for q in A.quadrants.split(',')] if A.quadrants else list(range(A.n_agents)); ADIM = train['actions'].shape[-1]
MAPS = [action_map(q, ADIM) for q in range(A.n_agents)]
log = dict(cmd=' '.join(sys.argv), ogbench_commit=commit, start=time.strftime('%Y-%m-%dT%H:%M:%S'), args=vars(A), quadrants=QS, maps=[m.tolist() for m in MAPS])
print(log, flush=True)
TEACH = A.arm.startswith('teach'); cfg.rel_low = A.rel_low; cfg.high_xy = A.high_xy
if A.arm == 'teach_nofilter': cfg.reach_thr = -1e9  # control: accept every pooled subgoal
starts, ends = traj_bounds(train)
rng = np.random.default_rng(A.seed); order = rng.permutation(len(ends))
def subset(trajs, M):
    idx = np.concatenate([np.arange(starts[t], ends[t] + 1) for t in trajs]); d = {k: np.asarray(v)[idx] for k, v in train.items()}
    d['actions'] = (d['actions'] @ M.T).astype(np.float32); return HGCDataset(Dataset.create(**d), cfg)
def subset_idx(idx, M):
    d = {k: np.asarray(v)[idx] for k, v in train.items()}; d['actions'] = (d['actions'] @ M.T).astype(np.float32); return d
def region_idx(trajs, j):
    if A.domain == 'scene': return scene_region_runs(np.asarray(train['observations']), starts, ends, trajs, j, A.margin, A.min_run)
    if A.domain == 'cube': return cube_region_runs(np.asarray(train['observations']), starts, ends, trajs, j, A.margin, A.min_run)
    if A.domain == 'puzzle': return puzzle_region_runs(np.asarray(train['observations']), starts, ends, trajs, j, A.margin, A.min_run)
    return region_runs(train, starts, ends, trajs, j, A.margin, A.min_run, maze_centre(A.env))
def build(runs, M, n_own=None, q=None):
    """n_own: only the first n_own runs carry actions (state-only sharing); the rest get zero actions and are never used by the low actor."""
    idx = np.concatenate(runs); d = subset_idx(idx, M)
    if q is not None: d.update({k: PF(q, d[k]) for k in ('observations', 'next_observations') if k in d})
    last = np.cumsum([len(r) for r in runs]) - 1
    if n_own is not None: d['actions'][sum(len(r) for r in runs[:n_own]):] = 0.
    d['terminals'] = np.zeros(len(idx), np.float32); d['terminals'][last] = 1; d['terminals'][last - 1] = 1; d['valids'] = np.ones(len(idx), np.float32); d['valids'][last] = 0
    if A.event_eps > 0:
        ds = EventHGCDataset(Dataset.create(**d), cfg).set_events(channel(d['observations']), A.event_eps, A.event_max)
        print(f'event goals: channel moved > {A.event_eps} within {A.event_max} steps for {ds.event_frac:.2f} of the steps, median gap {ds.event_gap:.0f} steps', flush=True); return ds
    return HGCDataset(Dataset.create(**d), cfg)
if A.split == 'region':  # n_traj = number of source trajectories shared by all agents
    src = order[:A.n_traj]; full = [np.arange(starts[t], ends[t] + 1) for t in src]
    if A.arm == 'pooled': data = [build(full, MAPS[0])]; maps = [MAPS[0]]
    elif A.arm == 'share_states':  # state-only trajectory sharing: value and high actor see every agent's x-y runs, low actor only own runs (with actions)
        maps = MAPS[:A.n_agents]; runs = [region_idx(src, j) for j in range(A.n_agents)]
        own = [build(runs[j], M) for j, M in enumerate(maps)]
        data = [build(runs[j] + [r for k in range(A.n_agents) if k != j for r in runs[k]], M, n_own=len(runs[j])) for j, M in enumerate(maps)]
        log['own_transitions'] = [int(d.size) for d in own]
    else:
        maps = [MAPS[q] for q in QS]; data = [build(region_idx(src, q), M, q=q) for q, M in zip(QS, maps)]
    log['transitions'] = [int(d.size) for d in data]; print('transitions per agent', log['transitions'], flush=True)
elif A.arm == 'pooled':
    agent_trajs = [order[:A.n_agents * A.n_traj]]; maps = [MAPS[0]]
else:
    agent_trajs = [order[j * A.n_traj:(j + 1) * A.n_traj] for j in range(A.n_agents)]; maps = MAPS[:A.n_agents]
if A.split == 'random': data = [subset(t, M) for t, M in zip(agent_trajs, maps)]
ex = data[0].sample(1); agents = [HIQLXY.create(A.seed * 100 + j, ex['observations'], ex['actions'], cfg) for j in range(len(data))]
np.random.seed(A.seed)

hw = jax.jit(lambda ag, s, g, w: ag.high_weights(s, g, w))
def make_pool():
    """Each agent offers its highest-weighted (situation, goal, subgoal) triples from its own high-level batches."""
    out = []
    for j, (ag, d) in enumerate(zip(agents, data)):
        b = d.sample(4 * A.pool_per_agent); wt = np.asarray(hw(ag, b['observations'], b['high_actor_goals'], b['high_actor_targets']))
        k = np.argsort(-wt)[:A.pool_per_agent]
        out.append(dict(s=b['observations'][k], g=b['high_actor_goals'][k], w=b['high_actor_targets'][k], wt=wt[k], src=np.full(len(k), j)))
    return {key: np.concatenate([o[key] for o in out]) for key in out[0]}

def evaluate(ag, M, n_ep, q=0):
    actor = jax.jit(ag.sample_actions); key = jax.random.PRNGKey(np.random.randint(0, 2**31)); res = []
    for task in range(1, 6):
        succ = []
        for _ in range(n_ep):
            ob, info = env.reset(options=dict(task_id=task)); g = info['goal']; done = False
            while not done:
                key, sk = jax.random.split(key); a = np.asarray(actor(PF(q, ob), PF(q, g), seed=sk, temperature=0.0))
                ob, _, term, trunc, info = env.step(np.clip(M.T @ a, -1, 1)); done = term or trunc
            succ.append(float(info['success']))
        res.append(float(np.mean(succ)))
    return res

AVG = dict(fedavg=None, fedavg_high=('modules_high_actor',), qavg=('modules_value', 'modules_target_value'), rep_avg=('modules_phi',))  # which parameter modules the server averages
def server_average(agents):
    mean = jax.tree_util.tree_map(lambda *x: sum(x) / len(x), *[ag.network.params for ag in agents]); keep = AVG[A.arm]
    return [ag.replace(network=ag.network.replace(params={k: (mean[k] if keep is None or k in keep else v) for k, v in ag.network.params.items()})) for ag in agents]
hist = []; pool = None; t0 = time.time()
for step in range(1, A.steps + 1):
    if TEACH and (pool is None or step % A.sync_every == 0): pool = make_pool()
    if A.arm in AVG and step % A.sync_every == 0: agents = server_average(agents)  # federated averaging every sync_every steps: all modules (fedavg), the high-level policy only (fedavg_high, PAvg-style), the value only (qavg, QAvg-style), or the situation encoder only (rep_avg)
    infos = []
    for j, (ag, d) in enumerate(zip(agents, data)):
        b = d.sample(cfg.batch_size)
        if A.arm == 'share_states':
            bo = own[j].sample(cfg.batch_size); b.update(own_observations=bo['observations'], own_next_observations=bo['next_observations'], own_actions=bo['actions'], own_low_actor_goals=bo['low_actor_goals'])
        if TEACH:
            k = np.flatnonzero(pool['src'] != j); k = k[np.random.randint(0, len(k), A.pool_batch)]
            b.update(pool_s=pool['s'][k], pool_g=pool['g'][k], pool_w=pool['w'][k], pool_wt=pool['wt'][k])
        agents[j], info = ag.update(b); infos.append(info)
    if step % 5000 == 0:
        extra = f" pool_accept {np.mean([float(i['high_actor/pool_accept']) for i in infos]):.2f}" if TEACH else ''
        print(f'step {step} {time.time()-t0:.0f}s value_loss {np.mean([float(i["value/value_loss"]) for i in infos]):.3f}{extra}', flush=True)
    if step % A.eval_every == 0 or step == A.steps:
        if A.arm == 'rep_avg': agents = server_average(agents)  # so the saved phi is identical across agents
        te = time.time(); ev = [evaluate(jax.device_put(ag, jax.devices('cpu')[0]), M, A.episodes, QS[j] if A.split == 'region' and A.arm != 'pooled' else 0) for j, (ag, M) in enumerate(zip(agents, maps))]
        hist.append(dict(step=step, per_agent=ev, mean=[float(np.mean(e)) for e in ev], sec=time.time() - t0))
        print(f'EVAL step {step} per-agent success {[round(float(np.mean(e)), 2) for e in ev]} (eval {time.time()-te:.0f}s)', flush=True)
        json.dump(dict(log=log, hist=hist), open(f'{A.out}/{tag}.json', 'w'))
        if A.save:
            for j, ag in enumerate(agents): open(f'{A.out}/{tag}_a{QS[j] if A.split == "region" and A.arm != "pooled" else j}_step{step}.msgpack', 'wb').write(flax.serialization.to_bytes(ag.network.params))
print('DONE', flush=True)
