# Cube (OGBench cube-single-play): shared channel and region split, the analogue of regions.py (maze) and scene_regions.py.
# Observation (28-d, ogbench cube_env.compute_observation): 0:6 joint pos, 6:12 joint vel, 12:15 effector xyz ((pos - centre) x 10),
# 15:17 effector yaw cos/sin, 17 gripper opening, 18 gripper contact, 19:22 cube xyz ((pos - centre) x 10, so 1 unit = 10 cm), 22:26 cube quat, 26:28 cube yaw cos/sin.
# Shared channel c(s) = cube xyz (3-d). Regions: the table split along its long axis (y, about -2.1 .. 2.1) into n_strips strips
# ('strips', default 4, bounds at -1.05, 0, 1.05) or into quadrants by the sign of x and y ('quadrants'); agent j only sees runs whose cube stays inside
# region j widened by `margin` channel units. The cube's position is a position-like channel: a carried cube moves the same way everywhere on the table.
import numpy as np
CUBE = [19, 20, 21]; HAND = [12, 13, 14]
KINDS = dict(objects=(CUBE, (1., 1., 1.)), cube=(CUBE, (1., 1., 1.)), hand=(HAND + CUBE, (1., 1., 1., 1., 1., 1.)))
KIND = 'cube'; CH, SCALE = KINDS[KIND]
REGION = 'strips'; N_STRIPS = 4; Y_LO, Y_HI = -2.1, 2.1

def set_channel(kind):
    global KIND, CH, SCALE; KIND = kind if kind in KINDS else 'cube'; CH, SCALE = KINDS[KIND]; return CH

def set_regions(kind='strips', n_strips=4):
    global REGION, N_STRIPS; REGION = kind; N_STRIPS = n_strips

def channel_of(kind):
    ch, sc = KINDS[kind if kind in KINDS else 'cube']; sc = np.asarray(sc, np.float32)
    return lambda obs: np.asarray(obs, np.float32)[..., ch] * sc

def channel(obs):
    obs = np.asarray(obs, np.float32); return obs[..., CH] * np.asarray(SCALE, np.float32)

def strip_bounds():
    return np.linspace(Y_LO, Y_HI, N_STRIPS + 1)[1:-1]

def region_of_xy(x, y):
    """Region index of a cube position (channel x, y)."""
    if REGION == 'quadrants': return (np.asarray(x) >= 0).astype(int) * 2 + (np.asarray(y) >= 0).astype(int)
    return np.searchsorted(strip_bounds(), np.asarray(y))

def room(obs):
    obs = np.asarray(obs); return region_of_xy(obs[..., CUBE[0]], obs[..., CUBE[1]])

def inside(x, y, j, margin):
    """Cube position inside region j widened by margin (channel units)."""
    if REGION == 'quadrants':
        okx = (x >= -margin) if j // 2 == 1 else (x <= margin); oky = (y >= -margin) if j % 2 == 1 else (y <= margin); return okx & oky
    b = np.r_[-np.inf, strip_bounds(), np.inf]; return (y >= b[j] - margin) & (y <= b[j + 1] + margin)

def traj_bounds_raw(terminals):
    ends = np.flatnonzero(terminals); starts = np.concatenate([[0], ends[:-1] + 1]); return starts, ends

def cube_region_runs(obs, starts, ends, trajs, j, margin=0.3, min_run=20):
    """Contiguous runs (>= min_run steps) of the chosen trajectories whose cube stays in region j widened by margin."""
    o = np.asarray(obs); ins_all = inside(o[:, CUBE[0]], o[:, CUBE[1]], j, margin); runs = []
    for t in trajs:
        a = np.arange(starts[t], ends[t] + 1); ins = ins_all[a]
        edges = np.flatnonzero(np.diff(np.r_[0, ins.astype(int), 0]))
        runs += [a[b:e] for b, e in zip(edges[::2], edges[1::2]) if e - b >= min_run]
    return runs

def configure(cfg, kind='cube'):
    """HIQL settings for cube-single-play: the shared channel (cube xyz) for the low actor, subgoal_steps 10 as in ogbench impls/hyperparameters.sh."""
    set_channel(kind); cfg.chan = tuple(CH); cfg.chan_scale = tuple(SCALE); cfg.subgoal_steps = 10; return cfg
