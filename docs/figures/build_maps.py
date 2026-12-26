# Rebuild the abstract maps for a maze fleet (as graph_eval.py does, no controllers) and dump them for the figures.
import sys, os, json, numpy as np
sys.path.insert(0, '/home/shubhamp/next_work/subgoal_teaching/st'); sys.path.insert(0, '/home/shubhamp/next_work/subgoal_teaching/ext/ogbench/impls')
from utils.env_utils import make_env_and_datasets
from regions import traj_bounds, region_runs, maze_centre
from abstract_graph import AbstractGraph, horizon_radius
env_name, seed, n_traj, margin, beta, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4]), float(sys.argv[5]), sys.argv[6]
env, train, _ = make_env_and_datasets(env_name); starts, ends = traj_bounds(train)
src = np.random.default_rng(seed).permutation(len(ends))[:n_traj]; xy = np.asarray(train['observations'])[:, :2]
graphs, radii, msgs = [], [], []
for q in range(4):
    runs = [xy[r] for r in region_runs(train, starts, ends, src, q, margin, 20, maze_centre(env_name))]
    r = horizon_radius(runs, 25, 0.5, 0.0); g = AbstractGraph(r)
    for Z in runs: g.add_run(Z)
    graphs.append(g); radii.append(r); msgs.append(g.message(2))
scales = [25 / (r / 0.5) for r in radii]
merged = AbstractGraph.merge(msgs, float(np.mean(radii)), cost='min', scales=scales)
before = [int(c) for c in merged.components()]; edges_before = set(merged.edges.keys())
added = merged.bridge(beta, float(np.mean(scales))); after = [int(c) for c in merged.components()]
bridge_edges = [list(e) for e in merged.edges if e not in edges_before]
dump = dict(env=env_name, seed=seed, radii=radii, agents=[dict(nodes=g.C.tolist(), edges=[list(k) for k, c in g.edges.items() if len(c) >= 2]) for g in graphs],
            merged=dict(nodes=merged.C.tolist(), edges=[list(k) for k in merged.edges], parts_before=before, parts_after=after, bridge_edges=bridge_edges, added=added))
json.dump(dump, open(out, 'w'))
print(env_name, 'radii', [round(r, 2) for r in radii], 'own nodes', [len(g.C) for g in graphs], 'merged', len(merged.C), 'edges', len(merged.edges), 'parts before', max(before) + 1, 'after', max(after) + 1, 'bridges', added, bridge_edges)
