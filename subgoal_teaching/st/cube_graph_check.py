# CPU check for the cube domain (no controllers): does the server-merged abstract graph connect each task's start to its goal
# when every agent only saw the cube in one region of the table (strips along y, or quadrants), and does any agent's own graph?
# Usage: python cube_graph_check.py <root> <seed> [--n_traj 400 --margin 0.3 --min_run 20 --horizon 25 --radius_frac 0.5 --min_count 2]
import sys, os, json, time, argparse, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from abstract_graph import AbstractGraph, horizon_radius
from cube_regions import channel, room, traj_bounds_raw, cube_region_runs, set_channel, set_regions
ap = argparse.ArgumentParser(); ap.add_argument('root'); ap.add_argument('seed', type=int); ap.add_argument('--n_traj', type=int, default=400)
ap.add_argument('--margin', type=float, default=0.3); ap.add_argument('--min_run', type=int, default=20); ap.add_argument('--horizon', type=int, default=25)
ap.add_argument('--radius_frac', type=float, default=0.5); ap.add_argument('--min_count', type=int, default=2); ap.add_argument('--moving', type=float, default=0.1, help='radius from windows whose channel moved more than this (play data: the channel is still most of the time)')
ap.add_argument('--out', default='subgoal_teaching/results/cube_check'); ap.add_argument('--tag', default=''); ap.add_argument('--chan', default='cube', choices=['cube', 'hand']); ap.add_argument('--regions', default='strips', choices=['strips', 'quadrants']); ap.add_argument('--n_strips', type=int, default=4)
A = ap.parse_args(); os.makedirs(A.out, exist_ok=True); set_channel(A.chan); set_regions(A.regions, A.n_strips); NR = 4; t0 = time.strftime('%Y-%m-%dT%H:%M:%S')
d = np.load(os.path.expanduser('~/.ogbench/data/cube-single-play-v0.npz')); obs = d['observations']; starts, ends = traj_bounds_raw(d['terminals'])
rng = np.random.default_rng(A.seed); trajs = rng.permutation(len(ends))[:A.n_traj]
graphs, radii, msgs, zruns_all = [], [], [], []
for j in range(NR):
    runs = cube_region_runs(obs, starts, ends, trajs, j, A.margin, A.min_run); Z = [channel(obs[a]) for a in runs]
    disp = np.concatenate([np.linalg.norm(z[A.horizon:] - z[:-A.horizon], axis=1) for z in Z if len(z) > A.horizon])
    r = A.radius_frac * float(np.median(disp[disp > A.moving])); g = AbstractGraph(r)
    for z in Z: g.add_run(z)
    graphs.append(g); radii.append(r); msgs.append(g.message(A.min_count)); zruns_all.append(Z)
    print(f'region {j}: runs {len(runs)} steps {sum(map(len, runs))} median 25-step move all {np.median(disp):.2f} moving {np.median(disp[disp > A.moving]):.2f} radius {r:.2f} nodes {len(g.C)} edges {len(msgs[-1]["edges"])}', flush=True)
scales = [A.horizon / (r / A.radius_frac) for r in radii]
merged = AbstractGraph.merge(msgs, float(np.mean(radii)), cost='min', scales=scales); parts = int(max(merged.components())) + 1
print(f'merged: nodes {len(merged.C)} edges {len(merged.edges)} parts {parts}', flush=True)
# tasks: start and goal observations from the environment (MUJOCO_GL=egl)
import ogbench
env = ogbench.make_env_and_datasets('cube-single-play-v0', env_only=True); tasks = []
for t in range(1, 6):
    ob, info = env.reset(options=dict(task_id=t)); tasks.append((t, env.unwrapped.task_infos[t - 1]['task_name'], channel(ob), channel(info['goal'])))
out = dict(cmd=' '.join(sys.argv), start=t0, args=vars(A), radii=radii, sizes=[dict(nodes=len(g.C), edges=len(m['edges'])) for g, m in zip(graphs, msgs)], merged=dict(nodes=len(merged.C), edges=len(merged.edges), parts=parts), tasks=[])
mplan = merged.planner(np.mean(radii) / A.radius_frac); lplans = [g.local_planner_costs().planner(r / A.radius_frac) for g, r in zip(graphs, radii)]
def path_cost(G, z, gz):  # Dijkstra cost start->goal in steps, or None
    adj = {}
    for (i, j), (c, n) in G.edges.items(): adj.setdefault(i, []).append((j, c)); adj.setdefault(j, []).append((i, c))
    import heapq; k = G.assign(z, create=False); gk = G.assign(gz, create=False)
    if np.linalg.norm(G.C[gk] - gz) > G.r or np.linalg.norm(G.C[k] - z) > G.r: return None  # start or goal outside every node: not in the map
    D = {k: 0.0}; pq = [(0.0, k)]
    while pq:
        dd, u = heapq.heappop(pq)
        if dd > D.get(u, np.inf): continue
        for v, c in adj.get(u, ()):
            if dd + c < D.get(v, np.inf): D[v] = dd + c; heapq.heappush(pq, (dd + c, v))
    return D.get(gk)
cover = [float(np.mean([np.linalg.norm(g.C - c, axis=1).min() <= r for c in merged.C])) for g, r in zip(graphs, radii)]; out['own_cover_of_merged_nodes'] = cover
print('fraction of merged nodes within an own node radius, agents 0..3:', [round(c, 2) for c in cover])
print('task | start room -> goal room | own graph reaches goal (agents 0..3) | merged reaches | merged cost (steps) | goal within radius of an own node (agents 0..3)')
for t, name, cz, gz in tasks:
    own = [path_cost(g.local_planner_costs(), cz, gz) for g in graphs]; mc = path_cost(merged, cz, gz)
    near = [bool(np.linalg.norm(g.C - gz, axis=1).min() <= r) if len(g.C) else False for g, r in zip(graphs, radii)]
    from cube_regions import region_of_xy; sr, gr = int(region_of_xy(cz[-3], cz[-2])), int(region_of_xy(gz[-3], gz[-2]))  # cube x, y: the last three channel entries are the cube
    rec = dict(task=t, name=name, start_room=sr, goal_room=gr, own_cost=[None if c is None else float(c) for c in own], merged_cost=None if mc is None else float(mc), goal_near_own_node=near, start=cz.tolist(), goal=gz.tolist())
    out['tasks'].append(rec); print(t, name, f'{sr}->{gr}', ['-' if c is None else round(c) for c in own], '-' if mc is None else round(mc), near, flush=True)
json.dump(out, open(f'{A.out}/check{A.tag}_m{A.margin}_s{A.seed}.json', 'w')); print('DONE')
