# Offline test of the repair on a dumped value map: network edges only with cost >= 1 step and displacement <= the fleet table's reach (p99 or max of one-hop table pair displacements).
import sys, json, numpy as np
from scipy.sparse.csgraph import dijkstra
npz = np.load(sys.argv[1]); mode = sys.argv[3]; cells = json.load(open(sys.argv[2]))['pointmaze-medium-navigate-v0']
wall = {(i, j) for i, j, w, xy in cells['cells'] if w}; xy = {(i, j): xy for i, j, w, xy in cells['cells']}
C = np.array([xy[k] for k in sorted(xy)]); K = sorted(xy)
def in_wall(P):
    d = ((P[:, None, :] - C[None]) ** 2).sum(-1); k = d.argmin(1); return np.array([K[j] in wall for j in k])
def crosses(a, b, n=24):
    t = np.linspace(0, 1, n)[:, None]; return in_wall(a[None] * (1 - t) + b[None] * t).any()
NP, WNN, WVM = npz['NP'], npz['WNN'], npz['WVM'].copy(); cutoff = float(npz['cutoff'])
Dm = np.linalg.norm(NP[:, None] - NP[None], axis=-1); fin = np.isfinite(WNN)
dmax = {'p99': np.percentile(Dm[fin], 99), 'max': Dm[fin].max()}[mode]
print(f'table pairs: {fin.sum()}, displacement p99 {np.percentile(Dm[fin], 99):.2f} max {Dm[fin].max():.2f}, using {mode} = {dmax:.2f}; table costs min {WNN[fin].min():.2f}')
net = np.isfinite(WVM) & ~fin
bad = net & ((WVM < 1.0) | (Dm > dmax)); print(f'network edges {net.sum()}, removed {bad.sum()} (cost<1: {(net & (WVM < 1.0)).sum()}, too far: {(net & (Dm > dmax)).sum()}), kept {net.sum() - bad.sum()}')
WVM[bad] = np.inf
rng = np.random.default_rng(0); E = np.argwhere(net & ~bad)
if len(E):
    S = E[rng.choice(len(E), min(3000, len(E)), replace=False)]; print(f'kept network edges crossing a wall: {np.mean([crosses(NP[a], NP[b]) for a, b in S]):.3f} of {len(S)}')
for t in [1, 2, 3, 4, 5]:
    g, s0 = npz[f'goal_{t}'], npz[f'start_{t}']; dgt = npz[f'dg_table_{t}']; dgn = npz[f'dg_net_{t}']; dg = dgt.copy(); gp = ~np.isfinite(dg)
    dG = np.linalg.norm(NP - g, axis=1); fill = dgn.copy(); fill[(fill < 1.0) | (dG > dmax)] = np.inf; dg[gp] = fill[gp]; dg[dg > cutoff] = np.inf
    M = np.full((len(NP) + 1, len(NP) + 1), np.inf); M[:len(NP), :len(NP)] = WVM; M[:len(NP), -1] = dg; M[~np.isfinite(M)] = 0
    D, pred = dijkstra(M.T, directed=True, indices=len(NP), return_predecessors=True)
    near = np.argsort(np.linalg.norm(NP - s0, axis=1))[:5]; n = int(near[np.argmin(D[near])]); path = [n]
    while pred[path[-1]] >= 0 and pred[path[-1]] != len(NP): path.append(int(pred[path[-1]]))
    walls = sum(crosses(NP[a], NP[b]) for a, b in zip(path[:-1], path[1:])) + int(crosses(NP[path[-1]], g)); nnet = sum(not np.isfinite(WNN[a, b]) for a, b in zip(path[:-1], path[1:])) + int(not np.isfinite(dgt[path[-1]]))
    print(f'task {t}: reachable {int(np.isfinite(D[:len(NP)]).sum())}, D at start {D[n]:.1f}, path {len(path)} nodes, network edges on path {nnet}, wall crossings {walls}')
