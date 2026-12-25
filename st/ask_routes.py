# Request version of the value map, offline test (2026-12-25). Reads the graph dumps of st/vstitch.py (VMAP_DUMP). The server holds the named points, which agent covers
# which point (one bit each) and one number per fleet: the lowest cost per channel unit (`rate`, a quantile of cost / length over table pairs). It assumes every hop that
# one agent covers at both ends costs rate * length, finds the shortest route, ASKS for the true cost of the hops on it, and repeats until the route holds no unasked hop
# (lazy shortest paths, Dellin and Srinivasa 2016). A hop nobody covers at both ends is never used. Compared with the full table (all pairs reported) and the value map with network hops.
# Usage: ask_routes.py <dump.npz> <out.json> [--q 0.01]
import sys, json, time, argparse, numpy as np
from scipy.sparse.csgraph import dijkstra
from scipy.sparse import csr_matrix
ap = argparse.ArgumentParser(); ap.add_argument('dump'); ap.add_argument('out'); ap.add_argument('--q', type=float, default=0.01); ap.add_argument('--limit', type=float, default=100); A = ap.parse_args()
z = np.load(A.dump); NP = z['NP'].astype(float); W = z['WNN']; V = z['WVM']; CN = z['CN']; cut = float(z['cutoff']); n = len(NP); reach = float(np.mean(z['reach']))
D = np.linalg.norm(NP[:, None] - NP[None], axis=-1); both = (CN.astype(int) @ CN.T.astype(int)) > 0; np.fill_diagonal(both, False); fin = np.isfinite(W)
ratio = W[fin] / np.maximum(D[fin], 1e-6); rate = float(np.quantile(ratio, A.q)); res = dict(dump=A.dump.split('/')[-1], q=A.q, rate=rate, reach=reach, cutoff=cut, full_pairs=int(both.sum()), table_edges=int(fin.sum()), tasks={})
class Graph:  # fixed sparsity, costs changed in place; a refused hop becomes BIG; nodes n = goal, n + 1 = start
    BIG = 1e9
    def __init__(self, C, dg, sc):
        M = np.full((n + 2, n + 2), np.inf); M[:n, :n] = C; M[:n, n] = dg; M[n + 1, :n] = sc; I, J = np.nonzero(np.isfinite(M)); self.m = csr_matrix((M[I, J], (I, J)), shape=(n + 2, n + 2)); self.m.sort_indices()
    def set(self, a, b, v):
        lo_, hi_ = self.m.indptr[a], self.m.indptr[a + 1]; self.m.data[lo_ + np.searchsorted(self.m.indices[lo_:hi_], b)] = v if np.isfinite(v) else self.BIG
    def route(self):
        d, p = dijkstra(self.m, directed=True, indices=n + 1, return_predecessors=True)
        if not d[n] < self.BIG: return np.inf, []
        r = [n]
        while r[-1] != n + 1: r.append(int(p[r[-1]]))
        return float(d[n]), r[::-1]
for t in range(1, 6):
    t0 = time.time(); s, g = z[f'start_{t}'], z[f'goal_{t}'].astype(float); ds = np.linalg.norm(NP - s, axis=1); sc = np.where(ds <= reach, np.maximum(rate * ds, 1e-3), np.inf)  # first hop: the agent's own, one controller call
    dgT = z[f'dg_table_{t}'].copy(); dgT[dgT > cut] = np.inf; dG = np.linalg.norm(NP - g, axis=1); cg = CN[np.argmin(dG)]; bg = (CN & cg).any(1)
    full, rf = Graph(W, dgT, sc).route(); dgN = z[f'dg_net_{t}'].copy(); dgV = np.where(np.isfinite(dgT), dgT, np.where((dgN >= 1) & (dgN <= cut) & (dG <= 2 * reach), dgN, np.inf)); vm, rv = Graph(V, dgV, sc).route()
    est = np.where(both, np.maximum(rate * D, 1e-3), np.inf); est[est > cut] = np.inf; eg = np.where(bg, np.maximum(rate * dG, 1e-3), np.inf); eg[eg > cut] = np.inf; asked = set(); rounds = 0; G = Graph(est, eg, sc)
    while True:
        c, r = G.route(); new = [(a, b) for a, b in zip(r[1:-1], r[2:]) if (a, b) not in asked]
        if not new or time.time() - t0 > A.limit: break
        rounds += 1
        for a, b in new:
            asked.add((a, b))
            G.set(a, b, dgT[a] if b == n else W[a, b])
    hop = lambda r: [float(np.linalg.norm((g if b == n else NP[b]) - (s if a == n + 1 else NP[a]))) for a, b in zip(r[:-1], r[1:])]
    res['tasks'][t] = dict(full_cost=full, asked_cost=c, vmap_cost=vm, asked=len(asked), rounds=rounds, done=not new, full_hop=max(hop(rf), default=None), asked_hop=max(hop(r), default=None), vmap_hop=max(hop(rv), default=None), sec=round(time.time() - t0, 1)); print(t, res['tasks'][t], flush=True)
json.dump(res, open(A.out, 'w'), indent=1); print('DONE', flush=True)
