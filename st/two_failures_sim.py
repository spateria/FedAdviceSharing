"""Controlled check of the two-failures claim (2026-12-25), CPU, under a minute. Exact controller; only the estimates are wrong.
Graph: the 3x3 lights-out boards (512 nodes, 9 presses) and a grid maze with the medium-maze walls, 416 free nodes. Goals and starts random, 300 pairs per cell.
  pooled      one estimate per (node, goal) pair, d*(1 + eps*u), u uniform in [-1, 1], independent per pair; read greedily (min over neighbours of hop + estimate).
  composed    one estimate per edge, 1 + eps*u with the same law, then the min-plus closure, then the same readout.
  false edges a share p of extra node pairs reported at cost 1 that no controller call can execute: the agent stays where it is. The pooled value never sees them.
An agent fails if it revisits a node (deterministic readout: it is stuck). Writes results/vstitch/two_failures_sim.json"""
import json, os, numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
H = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(H, '..', 'results', 'vstitch', 'two_failures_sim.json')
def lights():
    m = []; 
    for r in range(3):
        for c in range(3): m.append(sum(1 << (a * 3 + b) for a, b in ((r, c), (r + 1, c), (r - 1, c), (r, c + 1), (r, c - 1)) if 0 <= a < 3 and 0 <= b < 3))
    return [(i, i ^ k) for i in range(512) for k in m], 512
def maze():
    L = json.load(open(os.path.join(H, 'maze_cells.json')))['pointmaze-medium-navigate-v0']; free = {(i, j) for i, j, w, xy in L['cells'] if not w}; k = 4
    P = [(a, b) for a in range(8 * k) for b in range(8 * k) if (a // k, b // k) in free]; ix = {p: n for n, p in enumerate(P)}
    return [(ix[p], ix[q]) for p in P for q in ((p[0] + 1, p[1]), (p[0] - 1, p[1]), (p[0], p[1] + 1), (p[0], p[1] - 1)) if q in ix], len(P)
def run(E, n, eps, p, rng, trials=300, goals=10):
    E = np.array(E); true = csr_matrix((np.ones(len(E)), (E[:, 0], E[:, 1])), shape=(n, n)); adj = [E[E[:, 0] == i, 1] for i in range(n)]
    c = 1 + eps * rng.uniform(-1, 1, len(E)); k = int(round(p * len(E))); F = rng.integers(0, n, (k, 2)); F = F[F[:, 0] != F[:, 1]]
    real = set(map(tuple, E.tolist())); F = np.array([f for f in F.tolist() if tuple(f) not in real]).reshape(-1, 2).astype(int)
    A = np.vstack([E, F]); W = np.full((n, n), np.inf); np.minimum.at(W, (A[:, 0], A[:, 1]), np.r_[c, np.ones(len(F))]); G = csr_matrix((W[np.isfinite(W)], np.nonzero(np.isfinite(W))), shape=(n, n)); ok = dict(pooled=0, composed=0); stretch = []; T = 0; gs = rng.choice(n, goals, replace=False)
    for g in gs:
        D = dijkstra(true.T, indices=g); C = dijkstra(G.T, indices=g); V = D * (1 + eps * rng.uniform(-1, 1, n)); V[g] = 0
        for s in rng.choice(n, trials // goals, replace=False):
            if s == g or not np.isfinite(D[s]): continue
            T += 1
            for name, val in (('pooled', V), ('composed', C)):
                z, seen = int(s), set(); steps = 0
                while z != g and z not in seen:
                    seen.add(z); nb = adj[z] if name == 'pooled' else np.flatnonzero(np.isfinite(W[z])); hop = 1.0 if name == 'pooled' else W[z, nb]
                    w = int(nb[np.argmin(hop + val[nb])]); steps += 1
                    if (z, w) in real: z = w
                ok[name] += z == g
                if name == 'composed' and z == g: stretch.append(steps / D[s])
    return dict(pooled=ok['pooled'] / T, composed=ok['composed'] / T, stretch=float(np.mean(stretch)) if stretch else None, n=T)
if __name__ == '__main__':
    res = dict(doc=__doc__, eps=[0, .05, .1, .2, .3, .5, .7, .9], p=[0, .001, .003, .01, .03, .1]); 
    for name, (E, n) in (('puzzle 3x3', lights()), ('medium maze', maze())):
        rng = np.random.default_rng(0); res[name] = dict(by_eps=[run(E, n, e, 0, rng) for e in res['eps']], by_false=[run(E, n, .1, p, rng) for p in res['p']])
        print(name, n, 'nodes'); [print(f"  eps {e:4.2f}  pooled {r['pooled']:.2f}  composed {r['composed']:.2f}  route length x{r['stretch']:.2f}") for e, r in zip(res['eps'], res[name]['by_eps'])]; [print(f"  false edges {p:5.3f} (eps 0.1)  pooled {r['pooled']:.2f}  composed {r['composed']:.2f}") for p, r in zip(res['p'], res[name]['by_false'])]
    json.dump(res, open(OUT, 'w'), indent=1)
