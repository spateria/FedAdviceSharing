# Who has recorded a crossing of which door? Door crossings (x passes the door's centre inside one contiguous run) per quadrant agent and body. Usage: bodyworld_coverage.py <out.json>
import sys, os, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bodyworld as B
from regions import region_runs, maze_centre
res = {}
for name, body in B.NAMES.items():
    f = np.load(f'{B.DATA}/{name}.npz'); O = f['observations'][:, :2]; e = np.flatnonzero(f['terminals']); s = np.r_[0, e[:-1] + 1]
    for j in range(4):
        runs = region_runs(dict(observations=O), s, e, range(len(e)), j, 2.0, 20, maze_centre(name)); c = {}
        for k, cell in B.DOORS.items():
            q = B.xy(cell); n = 0
            for r in runs:
                X = O[r]; near = np.abs(X[:, 1] - q[1]) < 2; side = np.sign(X[near, 0] - q[0]); n += int(np.any(side[1:] * side[:-1] < 0))
            c[k] = n
        res[f'{body}_{j}'] = dict(steps=int(sum(map(len, runs))), **c); print(body, 'quadrant', j, res[f'{body}_{j}'])
json.dump(res, open(sys.argv[1], 'w'), indent=1)
