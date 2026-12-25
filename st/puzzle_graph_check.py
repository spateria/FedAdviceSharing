# CPU check of the puzzle domain before any GPU: per-band maps (AbstractGraph over the 9-light channel), merged map, task reachability by own and merged map, direct-goal feasibility.
import sys, os, json, numpy as np, collections
ROOT = os.environ.get('OGFLEET_ROOT') or os.path.dirname(os.path.dirname(os.path.abspath(__file__))); IMPLS = os.path.join(ROOT, 'ext/ogbench/impls'); sys.path.insert(0, IMPLS); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault('MUJOCO_GL', 'egl')
from utils.env_utils import make_env_and_datasets
from regions import traj_bounds
from abstract_graph import AbstractGraph, horizon_radius
import puzzle_regions as PR
seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0; margin = int(sys.argv[2]) if len(sys.argv) > 2 else 1; frac = float(sys.argv[3]) if len(sys.argv) > 3 else 0.4; n_traj = 1000  # frac 0.4: radius 0.8 < 1.0, so configurations one light apart stay distinct nodes
env, train, _ = make_env_and_datasets('puzzle-3x3-play-v0'); starts, ends = traj_bounds(train); obs = np.asarray(train['observations'])
src = np.random.default_rng(seed).permutation(len(ends))[:n_traj]; Z = PR.channel(obs)
out = dict(seed=seed, margin=margin, agents=[])
msgs, radii = [], []
for j in range(4):
    runs = PR.puzzle_region_runs(obs, starts, ends, src, j, margin, 20); zr = [Z[r] for r in runs]
    r = horizon_radius(zr, 25, frac, 0.5); g = AbstractGraph(r)
    for z in zr: g.add_run(z)
    m = g.message(2); msgs.append(m); radii.append(r)
    out['agents'].append(dict(band=PR.BANDS[j], runs=len(runs), steps=int(sum(len(x) for x in runs)), radius=r, nodes=len(m['nodes']), edges=len(m['edges'])))
    print(f'agent {j} band {PR.BANDS[j]}: {len(runs)} runs, {sum(len(x) for x in runs)} steps, radius {r:.2f}, {len(m["nodes"])} nodes, {len(m["edges"])} edges', flush=True)
M = AbstractGraph.merge(msgs, float(np.mean(radii))); comps = M.components(); out['merged'] = dict(nodes=len(M.C), edges=len(M.edges), parts=int(max(comps)) + 1)
print('merged', out['merged'], flush=True)
# tasks: start and goal light vectors, lights-out distance, reachability on own and merged maps
def reach(G, z0, z1):
    k0, k1 = G.assign(z0, create=False), G.assign(z1, create=False)
    if np.linalg.norm(G.C[k0] - z0) > G.r + 1e-6 or np.linalg.norm(G.C[k1] - z1) > G.r + 1e-6: return 'node missing'
    adj = collections.defaultdict(list)
    for (i, j2) in G.edges: adj[i].append(j2); adj[j2].append(i)
    D = {k0: 0}; q = collections.deque([k0])
    while q:
        u = q.popleft()
        for v in adj[u]:
            if v not in D: D[v] = D[u] + 1; q.append(v)
    return D.get(k1, 'no path')
own = [AbstractGraph.merge([m], r) for m, r in zip(msgs, radii)]
out['tasks'] = []
for t in range(1, 6):
    ob, info = env.reset(options=dict(task_id=t)); z0, z1 = PR.channel(ob), PR.channel(info['goal'])
    rec = dict(task=t, start_on=int(z0.sum()), goal_on=int(z1.sum()), flips=int(np.abs(z1 - z0).sum()), merged=reach(M, z0, z1), own=[reach(G, z0, z1) for G in own])
    out['tasks'].append(rec); print(rec, flush=True)
# event coverage: steps within 50 of the next press
ch = (np.abs(np.diff(Z, axis=0)).sum(1) > 0.5); print('press steps', int(ch.sum()), 'fraction of steps within 50 of a press', float(np.mean([ch[i:i + 50].any() for i in range(0, len(ch), 97)])))
json.dump(out, open(f'subgoal_teaching/results/puzzle_check/check_bands_m{margin}_f{frac}_s{seed}.json', 'w'), indent=1); print('DONE')
