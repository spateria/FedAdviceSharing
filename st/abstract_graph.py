# Learned abstraction inside the shared situation channel (owner decision 2026-12-15): no fixed grid.
# Each agent builds its own node set from the situations it visited by a greedy cover of radius r (r is set from the agent's
# own data: a fraction of the median displacement over the subgoal horizon), records edges between consecutive nodes with
# the number of steps taken, and sends only nodes (centres), edges and step costs. The server merges node sets by the same
# cover rule, so nodes from different agents closer than r collapse into one, and keeps the cheapest edge cost.
# Readout: Dijkstra in step costs from the goal node; the subgoal is the node about H steps along the path (H = subgoal horizon).
# Works for any shared channel (x-y in mazes, object state in scene), which the grid of subgoal_graph.py does not.
import numpy as np, heapq


class AbstractGraph:
    def __init__(self, radius, mean_centres=True):
        self.r = float(radius); self.mean_centres = mean_centres  # mean_centres: node centre = running mean of its points, not the first point seen
        self.C = np.zeros((0, 0), np.float32); self.count = []; self.edges = {}  # (i, j) -> [sum_steps, n]

    def assign(self, z, create=True):
        if len(self.C):
            d = np.linalg.norm(self.C - z, axis=1); k = int(d.argmin())
            if d[k] <= self.r: return k
        if not create: return k if len(self.C) else -1
        self.C = np.vstack([self.C, z[None]]) if len(self.C) else z[None].astype(np.float32); self.count.append(0); return len(self.C) - 1

    def add_run(self, Z):
        """Z: (T, d) situations of one contiguous run (shared channel only)."""
        prev, t_prev = None, 0
        for t, z in enumerate(np.asarray(Z, np.float32)):
            k = self.assign(z); self.count[k] += 1
            if self.mean_centres: self.C[k] += (z - self.C[k]) / self.count[k]
            if prev is not None and k != prev:
                e = self.edges.setdefault((min(prev, k), max(prev, k)), [0.0, 0]); e[0] += t - t_prev; e[1] += 1; t_prev = t
            elif prev is None: t_prev = t
            prev = k

    def message(self, min_count=2):
        return dict(nodes=self.C.tolist(), edges=[(i, j, s / n, n) for (i, j), (s, n) in self.edges.items() if n >= min_count])

    @classmethod
    def merge(cls, msgs, radius):
        g = cls(radius)
        for m in msgs:
            idx = [g.assign(np.asarray(c, np.float32)) for c in m['nodes']]
            for i, j, cost, n in m['edges']:
                a, b = idx[i], idx[j]
                if a == b: continue
                e = g.edges.setdefault((min(a, b), max(a, b)), [np.inf, 0]); e[0] = min(e[0], cost); e[1] += n
        g.count = [1] * len(g.C); return g

    def planner(self, horizon):
        adj = {}  # edge costs must already be mean steps (merged graphs store min of means; call local_planner_costs() on an agent's own graph)
        for (i, j), (c, n) in self.edges.items():
            adj.setdefault(i, []).append((j, c)); adj.setdefault(j, []).append((i, c))
        cache = {}
        def dist_from(gk):
            if gk not in cache:
                D = {gk: 0.0}; pq = [(0.0, gk)]
                while pq:
                    d, u = heapq.heappop(pq)
                    if d > D.get(u, np.inf): continue
                    for v, c in adj.get(u, ()):
                        if d + c < D.get(v, np.inf): D[v] = d + c; heapq.heappush(pq, (d + c, v))
                cache[gk] = D
            return cache[gk]
        def plan(z, goal_z):
            gk = self.assign(np.asarray(goal_z, np.float32), create=False); k = self.assign(np.asarray(z, np.float32), create=False); D = dist_from(gk)
            if k == gk: return np.asarray(goal_z, np.float32), True
            if k not in D: return np.asarray(goal_z, np.float32), False
            cur, spent = k, 0.0
            while cur != gk:
                nxt, c = min(((v, c) for v, c in adj[cur] if v in D), key=lambda vc: D[vc[0]] + vc[1])
                if spent + c > horizon and spent > 0: break
                cur, spent = nxt, spent + c
            return (np.asarray(goal_z, np.float32) if cur == gk else self.C[cur]), True
        return plan

    def local_planner_costs(self):
        """Turn summed step costs into mean step costs (call on an agent's own graph before planning)."""
        g = AbstractGraph(self.r); g.C = self.C.copy(); g.count = list(self.count); g.edges = {k: [s / n, n] for k, (s, n) in self.edges.items() if n > 0}; return g


def horizon_radius(Z_runs, horizon, frac=0.5):
    """r = frac x median displacement in the shared channel over `horizon` steps, from the agent's own runs."""
    d = np.concatenate([np.linalg.norm(Z[horizon:] - Z[:-horizon], axis=1) for Z in Z_runs if len(Z) > horizon])
    return frac * float(np.median(d))
