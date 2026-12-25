# OGFleet body world, version 0 (2026-12-25): the medium maze with two doors on its ring of 12 cells. Gap (1.2 wide) in cell (3, 3): the ball fits, the ant does not. Beam (underside at 0.8)
# in cell (6, 2): the ant fits, the ball (1.1 high) does not. Every goal stays reachable for both bodies, by different routes.
# Tasks 1 and 2: the gap is the short way. Tasks 3 and 4: the beam is the short way. Task 5: no door on the way (control).
# As a script: design check. Each body follows (a) its own shortest route, (b) the other body's, cell by cell, with its trained low-level controller. Usage: bodyworld.py <ball|ant> <out.json> [tries]
import sys, os, json, time, collections, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.environ.get('OGFLEET_ROOT') or os.path.dirname(HERE); sys.path.insert(0, os.path.join(ROOT, 'ext/ogbench/impls')); sys.path.insert(0, HERE)
import xml.etree.ElementTree as ET
import ogbench.locomaze.maze as MZ
RADIUS, GAP, BEAM = 0.55, 1.2, 0.8; DOORS = dict(gap=(3, 3), beam=(6, 2)); BLOCKED = dict(ball='beam', ant='gap'); KIND = dict(ball='point', ant='ant')
TASKS = [((2, 2), (4, 4)), ((1, 6), (1, 1)), ((6, 1), (5, 4)), ((5, 3), (4, 1)), ((1, 1), (4, 1))]
xy = lambda c: np.array([c[1] * 4.0 - 4, c[0] * 4.0 - 4])
def door_boxes():
    (gx, gy), (bx, by) = xy(DOORS['gap']), xy(DOORS['beam']); h = (4 - GAP) / 2  # both corridors run along x
    return [((gx, gy - 2 + h / 2, 1), (0.25, h / 2, 1)), ((gx, gy + 2 - h / 2, 1), (0.25, h / 2, 1)), ((bx, by, BEAM + 1), (0.25, 2, 1))]
def make(body, **kw):
    orig = MZ.ET.ElementTree.write
    def write(tree, *a, **k):
        wb = tree.find('.//worldbody')
        for n, (p, s) in enumerate(door_boxes()): ET.SubElement(wb, 'geom', name=f'door_{n}', type='box', pos=' '.join(map(str, p)), size=' '.join(map(str, s)), contype='1', conaffinity='1', material='wall')
        if body == 'ball': g = tree.find('.//geom[@name="pointbody"]'); g.set('size', str(RADIUS)); g.set('pos', f'0 0 {RADIUS}')
        return orig(tree, *a, **k)
    MZ.ET.ElementTree.write = write
    try: return MZ.make_maze_env(KIND[body], 'maze', maze_type='medium', **kw)
    finally: MZ.ET.ElementTree.write = orig
def route(m, s, g, body):  # shortest route in cells for a body: its blocked door is a wall
    bad = DOORS[BLOCKED[body]]; prev = {s: None}; q = collections.deque([s])
    while q:
        c = q.popleft()
        for a, b in ((0, 1), (1, 0), (0, -1), (-1, 0)):
            n = (c[0] + a, c[1] + b)
            if m[n] == 0 and n != bad and n not in prev: prev[n] = c; q.append(n)
    r = [g]
    while prev[r[-1]] is not None: r.append(prev[r[-1]])
    return r[::-1]
# Dataset names understood after install(): balldoors-medium-stitch-v0 and antdoors-medium-stitch-v0 (files in $OGFLEET_ROOT/data/bodyworld, made by st/bodyworld_record.py).
NAMES = {'balldoors-medium-stitch-v0': 'ball', 'antdoors-medium-stitch-v0': 'ant'}; DATA = os.path.join(ROOT, 'data/bodyworld')
def make_eval(body, **kw):
    """Evaluation environment: the five tasks above, 1000 steps, as in OGBench's medium mazes."""
    from gymnasium.wrappers import TimeLimit
    env = make(body, **kw); env.task_infos = [dict(task_name=f'task{i}', init_ij=s, init_xy=env.ij_to_xy(s), goal_ij=g, goal_xy=env.ij_to_xy(g)) for i, (s, g) in enumerate(TASKS, 1)]; env.num_tasks = len(TASKS)
    return TimeLimit(env, 1000)
def install():
    """Make ogbench.make_env_and_datasets understand the names above; every other name goes to OGBench unchanged."""
    import ogbench
    from ogbench.utils import load_dataset
    orig = ogbench.make_env_and_datasets
    if getattr(orig, 'bodyworld', False): return
    def patched(name, *a, **k):
        if name not in NAMES: return orig(name, *a, **k)
        env = make_eval(NAMES[name])
        if k.get('env_only'): return env
        return (env, *(load_dataset(f'{DATA}/{name}{v}.npz', compact_dataset=k.get('compact_dataset', False)) for v in ('', '-val')))
    patched.bodyworld = True; ogbench.make_env_and_datasets = patched
if __name__ == '__main__':
    import jax, jax.numpy as jnp, flax
    from hiql_xy import HIQLXY, get_config
    body, out, N = sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 10; D, step = dict(ball=('region_rel', 100000), ant=('region_rel_ant', 300000))[body]; other = 'ant' if body == 'ball' else 'ball'
    env = make(body, terminate_at_goal=False); ob, _ = env.reset(options=dict(task_info=dict(init_ij=(1, 1), goal_ij=(1, 2)))); cfg = get_config(); cfg.rel_low = True; m = env.maze_map
    T = HIQLXY.create(0, np.asarray(ob, np.float32)[None], np.zeros((1, env.action_space.shape[0]), np.float32), cfg); p = flax.serialization.from_bytes(T.network.params, open(f'{ROOT}/results/{D}/pooled_s0_a0_step{step}.msgpack', 'rb').read()); AGT = T.replace(network=T.network.replace(params=p))
    low = jax.jit(lambda o, w: jnp.clip(AGT.network.select('low_actor')(*AGT.low_in(o, w), temperature=0.0).mode(), -1, 1)); res = dict(cmd=' '.join(sys.argv), body=body, tries=N, tasks=[]); t0 = time.time()
    for t, (s, g) in enumerate(TASKS, 1):
        row = dict(task=t)
        for name, who in (('own', body), ('other', other)):
            r = route(m, s, g, who); ok, ends = [], []
            for k in range(N):
                np.random.seed(k); ob, info = env.reset(seed=k, options=dict(task_info=dict(init_ij=s, goal_ij=g))); G = np.asarray(env.cur_goal_xy, float); i = 0; hit = False
                for n in range(1000):
                    z = np.asarray(ob[:2], float)
                    while i < len(r) - 1 and np.linalg.norm(xy(r[i]) - z) < 1.0: i += 1
                    c = G if i == len(r) - 1 else xy(r[i])
                    if n % 5 == 0: d = c - z; w = (z + d * min(1, 2.5 / max(np.linalg.norm(d), 1e-6))).astype(np.float32)
                    ob, _, _, _, info = env.step(np.asarray(low(np.asarray(ob, np.float32), w)))
                    if info['success']: hit = True; break
                ok.append(hit); ends.append(np.asarray(ob[:2], float).round(1).tolist())
            row[name] = float(np.mean(ok)); row[name + '_cells'] = len(r) - 1; row[name + '_ends'] = ends
        res['tasks'].append(row); print(body, 'task', t, {k: v for k, v in row.items() if 'ends' not in k}, f'({time.time() - t0:.0f}s)', flush=True); json.dump(res, open(out, 'w'), indent=1)
    print('DONE')
