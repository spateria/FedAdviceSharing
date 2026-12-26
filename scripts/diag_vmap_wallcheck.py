# Offline check of a dumped point-medium value map: which edges cross walls, and does task 1's shortest path use one.
import sys, json, numpy as np
from scipy.sparse.csgraph import dijkstra
npz = np.load(sys.argv[1]); cells = json.load(open(sys.argv[2]))['pointmaze-medium-navigate-v0']
u = cells['unit']; wall = {(i, j) for i, j, w, xy in cells['cells'] if w}; xy = {(i, j): xy for i, j, w, xy in cells['cells']}
# grid: cell (i,j) centre xy; map a point to the nearest cell centre
C = np.array([xy[k] for k in sorted(xy)]); K = sorted(xy)
def in_wall(P):
    d = ((P[:, None, :] - C[None]) ** 2).sum(-1); k = d.argmin(1); return np.array([K[j] in wall for j in k])
def crosses(a, b, n=24):
    t = np.linspace(0, 1, n)[:, None]; return in_wall(a[None] * (1 - t) + b[None] * t).any()
NP, WNN, WVM = npz['NP'], npz['WNN'], npz['WVM']; nZ = int(npz['nZ'])
net_edges = np.argwhere(np.isfinite(WVM) & ~np.isfinite(WNN)); tab_edges = np.argwhere(np.isfinite(WNN))
print('nodes', len(NP), 'in wall', int(in_wall(NP).sum()), 'table edges', len(tab_edges), 'network edges', len(net_edges))
rng = np.random.default_rng(0)
for name, E in [('table', tab_edges), ('network', net_edges)]:
    S = E[rng.choice(len(E), min(4000, len(E)), replace=False)]
    cr = np.array([crosses(NP[a], NP[b]) for a, b in S]); print(f'{name} edges crossing a wall: {cr.mean():.3f} of a sample of {len(S)}; mean cost {np.mean([WVM[a,b] for a,b in S]):.1f}')
for t in [1, 2, 3, 4, 5]:
    if f'goal_{t}' not in npz: continue
    g, s0 = npz[f'goal_{t}'], npz[f'start_{t}']; dg = npz[f'dg_table_{t}'].copy(); gp = ~np.isfinite(dg); dg[gp] = npz[f'dg_net_{t}'][gp]; dg[dg > float(npz['cutoff'])] = np.inf
    M = np.full((len(NP) + 1, len(NP) + 1), np.inf); M[:len(NP), :len(NP)] = WVM; M[:len(NP), -1] = dg; M[~np.isfinite(M)] = 0
    D, pred = dijkstra(M.T, directed=True, indices=len(NP), return_predecessors=True)
    near = np.argsort(np.linalg.norm(NP - s0, axis=1))[:5]; print(f'task {t}: start {s0.round(1)} goal {g.round(1)}, reachable nodes {int(np.isfinite(D[:len(NP)]).sum())}, D at 5 nearest start nodes {D[near].round(1)}')
    n = int(near[np.argmin(D[near])]); path = [n]
    while pred[path[-1]] >= 0 and pred[path[-1]] != len(NP): path.append(int(pred[path[-1]]))
    out = []
    for a, b in zip(path[:-1], path[1:]):
        kind = 'T' if np.isfinite(WNN[a, b]) else 'N'; w = crosses(NP[a], NP[b]); out.append(f"{NP[a].round(1).tolist()}->{NP[b].round(1).tolist()} {kind} {WVM[a,b]:.1f}{' WALL' if w else ''}")
    last = path[-1]; out.append(f"{NP[last].round(1).tolist()}->goal {'T' if np.isfinite(npz[f'dg_table_{t}'][last]) else 'N'} {dg[last]:.1f}{' WALL' if crosses(NP[last], g) else ''}")
    print('  path:', ' | '.join(out))
