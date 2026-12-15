# Region split shared by pilot.py and graph_eval.py: agent j only sees contiguous runs of the source trajectories inside maze quadrant j.
import numpy as np

def traj_bounds(train):
    ends = np.nonzero(train['valids'] == 0)[0]  # compact format: terminals marks the last two states, valids==0 only the last
    starts = np.concatenate([[0], ends[:-1] + 1]); return starts, ends

def region_runs(train, starts, ends, trajs, j, margin=2.0, min_run=20):
    """Contiguous runs (>= min_run steps) of the source trajectories that stay inside quadrant j (x, y split at 10) widened by margin."""
    xy = np.asarray(train['observations']); m = margin; left, low = j % 2 == 0, j < 2
    lo = np.array([-1e3 if left else 10. - m, -1e3 if low else 10. - m]); hi = np.array([10. + m if left else 1e3, 10. + m if low else 1e3])
    runs = []
    for t in trajs:
        a = np.arange(starts[t], ends[t] + 1); ins = np.all((xy[a] >= lo) & (xy[a] <= hi), 1)
        edges = np.flatnonzero(np.diff(np.r_[0, ins.astype(int), 0]))
        runs += [a[b:e] for b, e in zip(edges[::2], edges[1::2]) if e - b >= min_run]
    return runs
