# Offline ceiling of any map arm on puzzle-4x4-play-v0: a map built from observed board transitions can only reach goals that lie in the
# dataset's transition graph. Builds the union over the whole dataset (a superset of any fleet or pooled map), then BFS from each evaluation
# task's start board to its goal board. Reports per task: goal visited, path exists, shortest observed-path length in presses. CPU only.
import sys, os, json, collections, numpy as np
ROOT = os.environ.get('OGFLEET_ROOT') or os.path.dirname(os.path.dirname(os.path.abspath(__file__))); IMPLS = os.path.join(ROOT, 'ext/ogbench/impls'); sys.path.insert(0, IMPLS); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault('MUJOCO_GL', 'egl')
from utils.env_utils import make_env_and_datasets
from regions import traj_bounds
import puzzle_regions as PR
ENV = sys.argv[1] if len(sys.argv) > 1 else 'puzzle-4x4-play-v0'
env, train, _ = make_env_and_datasets(ENV); starts, ends = traj_bounds(train); O = np.asarray(train['observations'])
NB = PR.set_size(ENV); ON = list(PR.ON); BITS = 1 << np.arange(NB)
def code(X): return (np.rint(np.asarray(X)[..., ON]).astype(np.int64) * BITS).sum(-1)
C = code(O); adj = collections.defaultdict(set)
for s, e in zip(starts, ends):
    c = C[s:e + 1]; ch = np.flatnonzero(np.diff(c) != 0)
    for a, b in zip(c[ch].tolist(), c[ch + 1].tolist()): adj[a].add(b)
boards = set(adj) | {b for v in adj.values() for b in v}
print(f'{ENV}: {len(boards)} boards visited of {1 << NB}, {sum(len(v) for v in adj.values())} distinct observed transitions, {len(starts)} trajectories', flush=True)
def bfs(s):
    d = {s: 0}; q = collections.deque([s])
    while q:
        u = q.popleft()
        for v in adj.get(u, ()):
            if v not in d: d[v] = d[u] + 1; q.append(v)
    return d
out = []
for task in range(1, 6):
    ob, info = env.reset(options=dict(task_id=task)); s, g = int(code(ob)), int(code(info['goal'])); d = bfs(s)
    out.append(dict(task=task, start=s, goal=g, start_visited=s in boards, goal_visited=g in boards, path_exists=g in d, presses_on_map=d.get(g)))
    print(out[-1], flush=True)
n = sum(o['path_exists'] for o in out); print(f'ceiling: {n} of 5 tasks reachable on any observed-transition map -> success at most {n / 5:.2f} per agent', flush=True)
json.dump(dict(env=ENV, boards=len(boards), tasks=out, ceiling=n / 5), open(os.path.join(ROOT, f'results/vstitch/map_ceiling_{ENV.split("-")[1]}.json'), 'w'))
