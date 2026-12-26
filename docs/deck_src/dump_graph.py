import os, sys, json, numpy as np
IMPLS = os.path.expanduser('~/next_work/subgoal_teaching/ext/ogbench/impls'); sys.path.insert(0, IMPLS); sys.path.insert(0, os.path.expanduser('~/next_work/subgoal_teaching/st'))
from utils.env_utils import make_env_and_datasets
from regions import traj_bounds, region_runs
from subgoal_graph import SubgoalGraph
from abstract_graph import AbstractGraph, horizon_radius
env, train, _ = make_env_and_datasets('pointmaze-medium-navigate-v0')
starts, ends = traj_bounds(train); src = np.random.default_rng(0).permutation(len(ends))[:400]
xy = np.asarray(train['observations'])[:, :2]
u = env.unwrapped
maze = None
for attr in ('maze_map', '_maze_map', 'maze_arr'):
    if hasattr(u, attr): maze = np.asarray(getattr(u, attr)).tolist(); break
out = dict(maze=maze, agents=[])
for q in range(4):
    runs = [xy[r] for r in region_runs(train, starts, ends, src, q, 2, 20)]
    g = SubgoalGraph(2.0, -2.0, 2)
    for Z in runs: g.add_run(Z)
    m = g.message()
    r = horizon_radius(runs, 25, 0.5); ag = AbstractGraph(r)
    for Z in runs: ag.add_run(Z)
    am = ag.message(2)
    pts = np.concatenate(runs)[::40]
    out['agents'].append(dict(q=q, n_runs=len(runs), n_points=int(sum(len(Z) for Z in runs)), cells=[list(c) for c in m['nodes']], cell_edges=[[list(a), list(b)] for a, b in m['edges']],
        anodes=np.asarray(am['nodes']).tolist(), aedges=[list(e[:2]) for e in am['edges']], radius=float(r), sample=pts.tolist()))
json.dump(out, open(sys.argv[1], 'w'))
print('maze', maze is not None, [ (a['n_runs'], a['n_points'], len(a['cells']), len(a['cell_edges']), len(a['anodes']), len(a['aedges'])) for a in out['agents']])
print(np.array(maze) if maze is not None else 'no maze attr', [k for k in dir(u) if 'maze' in k.lower()][:10])
