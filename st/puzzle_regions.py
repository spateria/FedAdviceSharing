# Puzzle (OGBench puzzle-3x3-play): shared channel and region split, the analogue of cube_regions.py and scene_regions.py.
# Observation (55-d, ogbench puzzle_env.compute_observation): 0:6 joint pos, 6:12 joint vel, 12:15 effector xyz ((pos - centre) x 10), 15:17 effector yaw
# cos/sin, 17 gripper opening, 18 gripper contact; then 9 buttons x 4 entries: [light off, light on] one-hot, button press depth (x 120), button velocity.
# Shared channel c(s) = the 9 "light on" indicators (binary). The map over it is the lights-out transition graph: a press flips the button's light and
# its 4-neighbours' (3 to 5 flips), so a goal several flips away is no single press and a controller cannot see the route (topology the direct goal lacks).
# Regions = bands of the number of lights on: 0-3, 4, 5, 6-9 (about a quarter of the play steps each); agent j only sees runs whose light count stays inside
# band j widened by `margin` lights. Every agent presses all 9 buttons inside its band, so the skill set is complete in every region (what scene lacked).
import re, numpy as np
N_BTN = 9; ON = [20 + 4 * i for i in range(N_BTN)]; OFF = [19 + 4 * i for i in range(N_BTN)]
KINDS = dict(lights=(ON, tuple([1.] * N_BTN)), objects=(ON, tuple([1.] * N_BTN)))
KIND = 'lights'; CH, SCALE = KINDS[KIND]
BANDS = [(0, 3), (4, 4), (5, 5), (6, 9)]

SIZE_BANDS = {9: [(0, 3), (4, 4), (5, 5), (6, 9)], 16: [(0, 6), (7, 7), (8, 8), (9, 16)], 20: [(0, 8), (9, 9), (10, 10), (11, 20)]}  # 4x4 and 4x5: same design as 3x3 (low tail, two middle counts, high tail)

def set_size(env_name):
    """puzzle-3x3 (9 buttons) or puzzle-4x4 (16 buttons, 83-d observation): resets the button indices and the bands in place (imported names stay valid)."""
    global N_BTN, KINDS, CH, SCALE
    m = re.search(r'(\d)x(\d)', env_name); n = int(m.group(1)) * int(m.group(2)) if m else 9; N_BTN = n  # puzzle-3x3, 4x4, 4x5, 4x6
    ON[:] = [20 + 4 * i for i in range(n)]; OFF[:] = [19 + 4 * i for i in range(n)]; BANDS[:] = SIZE_BANDS[n]
    KINDS = dict(lights=(ON, tuple([1.] * n)), objects=(ON, tuple([1.] * n))); CH, SCALE = KINDS[KIND]; return n

def set_channel(kind):
    global KIND, CH, SCALE; KIND = kind if kind in KINDS else 'lights'; CH, SCALE = KINDS[KIND]; return CH

def set_regions(kind='bands', n=4):
    assert n == len(BANDS), 'puzzle regions: 4 bands of the light count'

def channel_of(kind):
    ch, sc = KINDS[kind if kind in KINDS else 'lights']; sc = np.asarray(sc, np.float32)
    return lambda obs: np.asarray(obs, np.float32)[..., ch] * sc

def channel(obs):
    obs = np.asarray(obs, np.float32); return obs[..., CH] * np.asarray(SCALE, np.float32)

def count(obs):
    return np.rint(np.asarray(obs)[..., ON]).sum(-1).astype(int)

def room(obs):
    c = count(obs); r = np.zeros_like(c)
    for j, (lo, hi) in enumerate(BANDS): r[(c >= lo) & (c <= hi)] = j
    return r

def inside(c, j, margin):
    lo, hi = BANDS[j]; return (c >= lo - margin) & (c <= hi + margin)

def puzzle_region_runs(obs, starts, ends, trajs, j, margin=1, min_run=20):
    """Contiguous runs (>= min_run steps) of the chosen trajectories whose light count stays in band j widened by margin lights."""
    ins_all = inside(count(obs), j, margin); runs = []
    for t in trajs:
        a = np.arange(starts[t], ends[t] + 1); ins = ins_all[a]
        edges = np.flatnonzero(np.diff(np.r_[0, ins.astype(int), 0]))
        runs += [a[b:e] for b, e in zip(edges[::2], edges[1::2]) if e - b >= min_run]
    return runs

def obj_groups(kind='lights', mode='all'):
    """Button groups for the object-local controller: (channel index whose flip names the button, observation slice of the button's 4 entries).
    The low actor then sees the arm, the flip pattern, and the entries of the buttons the step names, and no other light: the same function in every configuration."""
    return tuple(((i,), (19 + 4 * i, 23 + 4 * i)) for i in range(N_BTN))

def configure(cfg, kind='lights', obj_local=''):
    """HIQL settings for puzzle-3x3-play: the shared channel (9 lights) for the low actor, subgoal_steps 10 as in ogbench impls/hyperparameters.sh."""
    set_channel(kind); cfg.chan = tuple(CH); cfg.chan_scale = tuple(SCALE); cfg.subgoal_steps = 10
    cfg.obj_groups = obj_groups(kind, obj_local or 'all'); cfg.obj_local = bool(obj_local); return cfg
