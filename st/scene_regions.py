# Scene (OGBench scene-play): shared channel and region split, the analogue of regions.py for the manipulation domain.
# Observation (40-d, ogbench scene_env.compute_observation): 0:19 arm proprioception, 19:22 cube xyz (x10, centred at 0.425,0,0),
# 22:28 cube quat and yaw, 28:30 button 0 state one-hot, 30:32 button 0 pos/vel, 32:36 button 1, 36:38 drawer pos (x18) and vel, 38:40 window pos (x15) and vel.
# Shared channel c(s), 7-d: cube xyz, BS x button 0 state, BS x button 1 state, drawer pos, window pos. BS = 3 so that a button
# toggle (a jump of BS sqrt 2) is never covered by one node. Regions: the four configurations of the sliders (drawer open or shut,
# window open or shut), split at the midpoints; agent j only sees runs inside room j widened by `margin` slider units.
import numpy as np
BS = 3.0; DRAWER_MID = -1.45; WINDOW_MID = 1.5  # drawer range -2.95 (open) .. 0 (shut); window 0 (shut) .. 3.0 (open)
OBJ = [19, 20, 21, 29, 33, 36, 38]; HAND = [12, 13, 14]  # effector xyz, already (pos - centre) x 10 like the cube
KINDS = dict(objects=(OBJ, (1., 1., 1., BS, BS, 1., 1.)),  # 7-d: object configuration only
             hand=(HAND + OBJ, (1., 1., 1.) + (1., 1., 1., BS, BS, 1., 1.)))  # 10-d: hand position + objects (the analogue of the maze channel, which is the body's position)
KIND = 'objects'; CH, SCALE = KINDS[KIND]

def set_channel(kind):
    global KIND, CH, SCALE; KIND = kind; CH, SCALE = KINDS[kind]; return CH

def channel_of(kind):
    ch, sc = KINDS[kind]; sc = np.asarray(sc, np.float32)
    return lambda obs: np.asarray(obs, np.float32)[..., ch] * sc

def channel(obs):
    obs = np.asarray(obs, np.float32); return obs[..., CH] * np.asarray(SCALE, np.float32)

def room(obs):
    """0: both shut, 1: window open, 2: drawer open, 3: both open."""
    obs = np.asarray(obs); return (obs[..., 36] < DRAWER_MID).astype(int) * 2 + (obs[..., 38] > WINDOW_MID).astype(int)

def traj_bounds_raw(terminals):
    ends = np.flatnonzero(terminals); starts = np.concatenate([[0], ends[:-1] + 1]); return starts, ends

def scene_region_runs(obs, starts, ends, trajs, j, margin=0.5, min_run=20):
    """Contiguous runs (>= min_run steps) of the chosen trajectories whose drawer and window stay in room j widened by margin (slider units)."""
    d = np.asarray(obs)[:, 36]; w = np.asarray(obs)[:, 38]; dopen, wopen = j // 2 == 1, j % 2 == 1
    ins_all = ((d <= DRAWER_MID + margin) if dopen else (d >= DRAWER_MID - margin)) & ((w >= WINDOW_MID - margin) if wopen else (w <= WINDOW_MID + margin))
    runs = []
    for t in trajs:
        a = np.arange(starts[t], ends[t] + 1); ins = ins_all[a]
        edges = np.flatnonzero(np.diff(np.r_[0, ins.astype(int), 0]))
        runs += [a[b:e] for b, e in zip(edges[::2], edges[1::2]) if e - b >= min_run]
    return runs

def configure(cfg, kind='objects'):
    """HIQL settings for scene-play: the shared channel (objects | hand) for the low actor, subgoal_steps 10 as in ogbench impls/hyperparameters.sh."""
    set_channel(kind); cfg.chan = tuple(CH); cfg.chan_scale = tuple(SCALE); cfg.subgoal_steps = 10; return cfg
