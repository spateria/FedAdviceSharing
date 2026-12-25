# Which body gets through which passage? (2026-12-25, design of the OGFleet body worlds.) Medium maze, straight corridor at (8, 8); a door of one kind is put across it:
# gap = two walls with an opening of the given width; beam = a bar whose underside is at the given height; bar = a block on the floor of the given height.
# The body starts at (4, 8) and is steered to (12, 8) by its own trained low-level controller (pooled agent, seed 0), subgoal at most 2.5 units ahead. Passed = x > 10.5 within 600 steps.
# Usage: passage_probe.py <body> <out.json> [tries]. Bodies: point, mini (ball of radius 0.35, same controller), ball<radius>, ant, humanoid.
import sys, os, json, time, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.environ.get('OGFLEET_ROOT') or os.path.dirname(HERE); sys.path.insert(0, os.path.join(ROOT, 'ext/ogbench/impls')); sys.path.insert(0, HERE)
import jax, jax.numpy as jnp, flax, xml.etree.ElementTree as ET
import ogbench.locomaze.maze as MZ
from hiql_xy import HIQLXY, get_config
body, out, N = sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 10; RAD_ = 0.35 if body == 'mini' else float(body[4:]) if body.startswith('ball') else None; kind = 'point' if RAD_ else body
D, step = dict(point=('region_rel', 100000), ant=('region_rel_ant', 300000), humanoid=('region_rel_humanoid', 500000))[kind]
def boxes(door, v):
    if door == 'gap': h = (4 - v) / 2; return [((8, 6 + h / 2, 1), (0.25, h / 2, 1)), ((8, 10 - h / 2, 1), (0.25, h / 2, 1))]
    if door == 'beam': return [((8, 8, v + 1), (0.25, 2, 1))]
    if door == 'bar': return [((8, 8, v / 2), (0.25, 2, v / 2))]
    return []
def make(door, v):
    import gymnasium
    orig = MZ.ET.ElementTree.write
    def write(tree, *a, **k):  # add the door just before the maze file is written
        wb = tree.find('.//worldbody')
        for n, (p, s) in enumerate(boxes(door, v)): ET.SubElement(wb, 'geom', name=f'door_{n}', type='box', pos=' '.join(map(str, p)), size=' '.join(map(str, s)), contype='1', conaffinity='1', material='wall')
        if RAD_: g = tree.find('.//geom[@name="pointbody"]'); g.set('size', str(RAD_)); g.set('pos', f'0 0 {RAD_}')
        return orig(tree, *a, **k)
    MZ.ET.ElementTree.write = write
    try: return MZ.make_maze_env(kind, 'maze', maze_type='medium', terminate_at_goal=False)
    finally: MZ.ET.ElementTree.write = orig
env = make('none', 0); ob, _ = env.reset(options=dict(task_info=dict(init_ij=(3, 2), goal_ij=(3, 4)))); cfg = get_config(); cfg.rel_low = True
T = HIQLXY.create(0, np.asarray(ob, np.float32)[None], np.zeros((1, env.action_space.shape[0]), np.float32), cfg); p = flax.serialization.from_bytes(T.network.params, open(f'{ROOT}/results/{D}/pooled_s0_a0_step{step}.msgpack', 'rb').read()); AGT = T.replace(network=T.network.replace(params=p))
low = jax.jit(lambda o, w: jnp.clip(AGT.network.select('low_actor')(*AGT.low_in(o, w), temperature=0.0).mode(), -1, 1)); res = dict(cmd=' '.join(sys.argv), body=body, tries=N, passed={}); t0 = time.time()
for door, vals in ((('none', [0]), ('gap', [0.8, 1.0, 1.2, 1.5, 1.8, 2.2]), ('beam', [0.6, 0.8, 1.0, 1.2, 1.5]), ('bar', [0.1, 0.2, 0.3, 0.4])) if len(sys.argv) < 5 else (('gap', [1.1, 1.2, 1.3, 1.4]), ('beam', [0.7, 0.75, 0.8, 0.9]))):
    for v in vals:
        env = make(door, v); ok = []
        for k in range(N):
            np.random.seed(k); ob, _ = env.reset(seed=k, options=dict(task_info=dict(init_ij=(3, 2), goal_ij=(3, 4)))); hit = False
            for n in range(600):
                x, y = float(ob[0]), float(ob[1])
                if x > 10.5: hit = True; break
                if n % 5 == 0: d = np.array([min(x + 2.5, 12.5), 8.0]); w = d.astype(np.float32)
                ob = env.step(np.asarray(low(np.asarray(ob, np.float32), w)))[0]
            ok.append(hit)
        res['passed'][f'{door}_{v}'] = float(np.mean(ok)); print(body, door, v, np.mean(ok), f'({time.time() - t0:.0f}s)', flush=True); json.dump(res, open(out, 'w'), indent=1)
print('DONE')
