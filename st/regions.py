# Region split shared by pilot.py and graph_eval.py: agent j only sees contiguous runs of the source trajectories inside maze quadrant j.
import numpy as np

def traj_bounds(train):
    ends = np.nonzero(train['valids'] == 0)[0]  # compact format: terminals marks the last two states, valids==0 only the last
    starts = np.concatenate([[0], ends[:-1] + 1]); return starts, ends

CENTRE = {'medium': (10., 10.), 'large': (18., 12.)}  # quadrant split point per maze size (midpoint of the dataset's x-y extent)

def maze_centre(env_name):
    return next(c for k, c in CENTRE.items() if k in env_name)

def region_runs(train, starts, ends, trajs, j, margin=2.0, min_run=20, centre=(10., 10.)):
    """Contiguous runs (>= min_run steps) of the source trajectories that stay inside quadrant j (x, y split at `centre`) widened by margin."""
    xy = np.asarray(train['observations'])[:, :2]; m = margin; left, low = j % 2 == 0, j < 2; cx, cy = centre
    lo = np.array([-1e3 if left else cx - m, -1e3 if low else cy - m]); hi = np.array([cx + m if left else 1e3, cy + m if low else 1e3])
    runs = []
    for t in trajs:
        a = np.arange(starts[t], ends[t] + 1); ins = np.all((xy[a] >= lo) & (xy[a] <= hi), 1)
        edges = np.flatnonzero(np.diff(np.r_[0, ins.astype(int), 0]))
        runs += [a[b:e] for b, e in zip(edges[::2], edges[1::2]) if e - b >= min_run]
    return runs

MAPS2 = [np.eye(2), np.array([[0., -1.], [1., 0.]]), np.array([[-1., 0.], [0., 1.]]), np.array([[0., 1.], [1., 0.]])]  # identity, rotate 90, mirror x, swap

def action_map(q, adim):
    """Body of the agent in quadrant q: a signed permutation of the action axes (q = 0 is the identity). 2-d: the fixed maps of the pilot."""
    if adim == 2: return MAPS2[q]
    if q == 0: return np.eye(adim)
    r = np.random.default_rng(1000 + q); return np.eye(adim)[r.permutation(adim)] * r.choice([-1., 1.], adim)[:, None]
