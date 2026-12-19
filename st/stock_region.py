# Stock OGBench agent (impls/main.py, unchanged) trained on ONE region agent's data: the same band split as pilot.py (seed-ordered source trajectories, light-count
# band widened by margin, contiguous runs of at least min_run steps), evaluated in the real environment on the standard tasks. The fair flat baseline for the fleet:
# "what does the strongest published offline GCRL method get from this agent's data alone". Usage (from anywhere, -I):
#   python3 -I st/stock_region.py --band 2 --split_seed 0 --n_traj 1000 --margin 1 -- --env_name=puzzle-3x3-play-v0 --agent=agents/gciql.py --agent.alpha=1.0 ...
# Everything after `--` goes to main.py. The band selection is applied by replacing main.make_env_and_datasets; main.py itself is not edited.
import sys, os, argparse, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); IMPLS = os.path.join(HERE, '..', 'ext', 'ogbench', 'impls')
ap = argparse.ArgumentParser(); ap.add_argument('--band', type=int, required=True); ap.add_argument('--split_seed', type=int, default=0); ap.add_argument('--n_traj', type=int, default=1000)
ap.add_argument('--margin', type=int, default=1); ap.add_argument('--min_run', type=int, default=20); A, rest = ap.parse_known_args()
if rest and rest[0] == '--': rest = rest[1:]
os.chdir(IMPLS); sys.path.insert(0, IMPLS); sys.path.insert(0, HERE)
import main as M
from puzzle_regions import puzzle_region_runs
orig = M.make_env_and_datasets
def patched(env_name, frame_stack=None):
    env, train, val = orig(env_name, frame_stack=frame_stack)
    obs = np.asarray(train['observations']); ends = np.flatnonzero(np.asarray(train['valids']) == 0); starts = np.r_[0, ends[:-1] + 1]  # as regions.traj_bounds (compact format)
    order = np.random.default_rng(A.split_seed).permutation(len(ends)); src = order[:A.n_traj]
    runs = puzzle_region_runs(obs, starts, ends, src, A.band, A.margin, A.min_run); idx = np.concatenate(runs); last = np.cumsum([len(r) for r in runs]) - 1
    d = {k: np.asarray(v)[idx] for k, v in train.items()}
    d['terminals'] = np.zeros(len(idx), np.float32); d['terminals'][last] = 1; d['terminals'][last - 1] = 1; d['valids'] = np.ones(len(idx), np.float32); d['valids'][last] = 0
    print(f'stock_region: band {A.band} margin {A.margin}: {len(runs)} runs, {len(idx)} transitions of {len(obs)} (split seed {A.split_seed}, {A.n_traj} source trajectories)', flush=True)
    return env, d, val
M.make_env_and_datasets = patched
sys.argv = [sys.argv[0]] + rest; M.app.run(M.main)
