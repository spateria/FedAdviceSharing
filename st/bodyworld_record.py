# Records one body's data in the two-door world, following OGBench's stitch recipe (start in a random cell, walk to a cell 4 cells away, 200 steps, action noise 0.2).
# Differences from OGBench, to be stated in the paper: (1) distances are counted on the body's own map, so no recording goes through a door the body does not fit; door cells are never a start or a goal;
# (2) the ant is driven by our own pooled low-level controller (region_rel_ant, seed 0), because OGBench's expert is not released with the code; the ball by the goal direction, as OGBench's point.
# (3) with a fifth argument `stop`, an episode ends when the body arrives. Used for the ball: it arrives after about 75 of the 201 steps, and 63% of its first recording was waiting at the goal.
# Usage: bodyworld_record.py <ball|ant> <out.npz> <episodes> <seed> [stop]. Run shards with different seeds, then join: bodyworld_record.py join <out.npz> <shard> ...
import sys, os, json, time, numpy as np
KEYS = ('observations', 'actions', 'terminals')
if sys.argv[1] == 'join':
    P = [np.load(f) for f in sys.argv[3:]]; np.savez_compressed(sys.argv[2], **{k: np.concatenate([p[k] for p in P]) for k in KEYS}); print('joined', len(P), sum(len(p['terminals']) for p in P)); sys.exit()
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bodyworld as B
body, out, NE, seed = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]); STOP = len(sys.argv) > 5 and sys.argv[5] == 'stop'; rng = np.random.default_rng(seed); np.random.seed(seed)
env = B.make(body, terminate_at_goal=False); m = env.maze_map; closed = set(B.DOORS.values()); cells = [(i, j) for i in range(8) for j in range(8) if m[i, j] == 0 and (i, j) not in closed]
R = {(s, g): B.route(m, s, g, body) for s in cells for g in cells}; ob, _ = env.reset(options=dict(task_info=dict(init_ij=(1, 1), goal_ij=(1, 2))))
if body == 'ant':
    import jax, jax.numpy as jnp, flax
    from hiql_xy import HIQLXY, get_config
    cfg = get_config(); cfg.rel_low = True; T = HIQLXY.create(0, np.asarray(ob, np.float32)[None], np.zeros((1, env.action_space.shape[0]), np.float32), cfg)
    p = flax.serialization.from_bytes(T.network.params, open(f'{B.ROOT}/results/region_rel_ant/pooled_s0_a0_step300000.msgpack', 'rb').read()); AGT = T.replace(network=T.network.replace(params=p))
    low = jax.jit(lambda o, w: jnp.clip(AGT.network.select('low_actor')(*AGT.low_in(o, w), temperature=0.0).mode(), -1, 1))
D = {k: [] for k in KEYS}; doors = dict(gap=0, beam=0); arrived = 0; t0 = time.time()
for e in range(NE):
    s = cells[rng.integers(len(cells))]; far = [g for g in cells if len(R[s, g]) == 5]; g = far[rng.integers(len(far))] if far else s; r = R[s, g]; i = 0
    ob, _ = env.reset(seed=int(rng.integers(2**31)), options=dict(task_info=dict(init_ij=s, goal_ij=g))); G = np.asarray(env.cur_goal_xy, float); xs = []; hit = False
    for n in range(201):
        z = np.asarray(ob[:2], float); xs.append(z)
        while i < len(r) - 1 and np.linalg.norm(B.xy(r[i]) - z) < 1.0: i += 1
        d = (G if i == len(r) - 1 else B.xy(r[i])) - z
        if body == 'ball': a = d / (np.linalg.norm(d) + 1e-6)
        else:
            if n % 5 == 0: w = (z + d * min(1, 2.5 / max(np.linalg.norm(d), 1e-6))).astype(np.float32)
            a = np.asarray(low(np.asarray(ob, np.float32), w))
        a = np.clip(a + rng.normal(0, 0.2, a.shape), -1, 1); D['observations'].append(np.asarray(ob, np.float32)); D['actions'].append(a.astype(np.float32)); D['terminals'].append(n == 200)
        ob, _, _, _, info = env.step(a); hit |= bool(info['success'])
        if STOP and hit and n >= 20: D['terminals'][-1] = True; break
    arrived += hit; X = np.array(xs)
    for k, c in B.DOORS.items():
        q = B.xy(c); near = np.abs(X[:, 1] - q[1]) < 2; side = np.sign(X[near, 0] - q[0]); doors[k] += int(np.any(side[1:] * side[:-1] < 0))
np.savez_compressed(out, **{k: np.array(v) for k, v in D.items()}); info = dict(cmd=' '.join(sys.argv), start=time.strftime('%Y-%m-%dT%H:%M:%S', time.localtime(t0)), body=body, seed=seed, episodes=NE, steps=len(D['terminals']), arrived=arrived / NE, door_crossings=doors, seconds=round(time.time() - t0))
json.dump(info, open(out.replace('.npz', '.json'), 'w'), indent=1); print(info)
