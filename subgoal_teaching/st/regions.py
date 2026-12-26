# Region split shared by pilot.py and graph_eval.py: agent j only sees contiguous runs of the source trajectories inside maze quadrant j.
import numpy as np

def traj_bounds(train):
    ends = np.nonzero(train['valids'] == 0)[0]  # compact format: terminals marks the last two states, valids==0 only the last
    starts = np.concatenate([[0], ends[:-1] + 1]); return starts, ends

CENTRE = {'medium': (10., 10.), 'large': (18., 12.), 'giant': (26., 18.)}  # quadrant split point per maze size (midpoint of the dataset's x-y extent)

def maze_centre(env_name):
    return next(c for k, c in CENTRE.items() if k in env_name)

def maze_cells_key(env_name, cells):
    """Key of st/maze_cells.json for this env: the exact name, else the entry of the same maze size (medium point, ant, humanoid, navigate or stitch share one layout; so do large and giant across datasets)."""
    if env_name in cells: return env_name
    size = env_name.split('-')[1]; return next(k for k in cells if k.split('-')[1] == size)

GRID = None  # (rows, cols): fleet-size study; None = the 2x2 quadrant split at `centre` (every result before 2026-12-19)

def set_grid(spec):
    """'RxC' -> grid split with R rows (y) and C columns (x) over the dataset's x-y extent; '' -> quadrants."""
    global GRID; GRID = tuple(int(v) for v in spec.lower().split('x')) if spec else None; return GRID

def region_box(train, j, margin):
    """Lower and upper x-y bounds of region j widened by margin: quadrant j at `centre` (GRID None) or cell j of GRID over the data extent
    (row-major, row = y band from low to high, col = x band from left to right); outer sides open."""
    xy = np.asarray(train['observations'])[:, :2]; m = margin
    R, Cc = GRID; lo_xy, hi_xy = np.percentile(xy, 0.5, axis=0), np.percentile(xy, 99.5, axis=0)
    xs = np.linspace(lo_xy[0], hi_xy[0], Cc + 1); ys = np.linspace(lo_xy[1], hi_xy[1], R + 1); row, col = divmod(j, Cc)
    lo = np.array([-1e3 if col == 0 else xs[col] - m, -1e3 if row == 0 else ys[row] - m]); hi = np.array([1e3 if col == Cc - 1 else xs[col + 1] + m, 1e3 if row == R - 1 else ys[row + 1] + m])
    return lo, hi

def region_runs(train, starts, ends, trajs, j, margin=2.0, min_run=20, centre=(10., 10.)):
    """Contiguous runs (>= min_run steps) of the source trajectories that stay inside region j (quadrant j split at `centre`, or GRID cell j) widened by margin."""
    xy = np.asarray(train['observations'])[:, :2]; m = margin; left, low = j % 2 == 0, j < 2; cx, cy = centre
    lo = np.array([-1e3 if left else cx - m, -1e3 if low else cy - m]); hi = np.array([cx + m if left else 1e3, cy + m if low else 1e3])
    if GRID is not None: lo, hi = region_box(train, j, margin)
    runs = []
    for t in trajs:
        a = np.arange(starts[t], ends[t] + 1); ins = np.all((xy[a] >= lo) & (xy[a] <= hi), 1)
        edges = np.flatnonzero(np.diff(np.r_[0, ins.astype(int), 0]))
        runs += [a[b:e] for b, e in zip(edges[::2], edges[1::2]) if e - b >= min_run]
    return runs

MAPS2 = [np.eye(2), np.array([[0., -1.], [1., 0.]]), np.array([[-1., 0.], [0., 1.]]), np.array([[0., 1.], [1., 0.]]),  # identity, rotate 90, mirror x, swap (the pilot's four bodies)
         np.array([[1., 0.], [0., -1.]]), np.array([[0., 1.], [-1., 0.]]), np.array([[-1., 0.], [0., -1.]]), np.array([[0., -1.], [-1., 0.]])]  # mirror y, rotate -90, rotate 180, swap and negate (bodies 5 to 8 for the fleet-size study)

def action_map(q, adim):
    """Body of the agent in quadrant q: a signed permutation of the action axes (q = 0 is the identity). 2-d: the fixed maps of the pilot."""
    if adim == 2: return MAPS2[q]
    if q == 0: return np.eye(adim)
    r = np.random.default_rng(1000 + q); return np.eye(adim)[r.permutation(adim)] * r.choice([-1., 1.], adim)[:, None]
