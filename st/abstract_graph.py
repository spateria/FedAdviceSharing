# Learned abstraction inside the shared situation channel (owner decision 2026-12-15): no fixed grid.
# Each agent builds its own node set from the situations it visited by a greedy cover of radius r (r is set from the agent's
# own data: a fraction of the median displacement over the subgoal horizon), records edges between consecutive nodes with
# the number of steps taken, and sends only nodes (centres), edges and step costs. The server merges node sets by the same
# cover rule, so nodes from different agents closer than r collapse into one, and keeps the cheapest edge cost.
# Readout: Dijkstra in step costs (median steps per edge) from the goal node; the subgoal is the farthest node along the path within
# `reach` of the current situation (reach = the agent's median displacement over the subgoal horizon, the displacement its controller was trained on).
# Works for any shared channel (x-y in mazes, object state in scene), which the grid of subgoal_graph.py does not.
import numpy as np, heapq


class AbstractGraph:
    def __init__(self, radius, mean_centres=True):
        self.r = float(radius); self.mean_centres = mean_centres  # mean_centres: node centre = running mean of its points, not the first point seen
        self.C = np.zeros((0, 0), np.float32); self.count = []; self.edges = {}  # (i, j) -> list of step counts (local) or [cost, n] (merged)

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
                self.edges.setdefault((min(prev, k), max(prev, k)), []).append(t - t_prev); t_prev = t
            elif prev is None: t_prev = t
            prev = k

    def message(self, min_count=2):
        return dict(nodes=self.C.tolist(), edges=[(i, j, float(np.median(c)), len(c)) for (i, j), c in self.edges.items() if len(c) >= min_count])

    @classmethod
    def merge(cls, msgs, radius, cost='min', scales=None):
        """Server merge. cost: 'min' = cheapest reported step cost (default); 'hops' = 1 per edge (ignores reported costs);
        'calib' = step cost divided by the sender's scale (steps per unit of the shared channel), so bodies with different speeds are comparable, then min."""
        g = cls(radius)
        for mi, m in enumerate(msgs):
            idx = [g.assign(np.asarray(c, np.float32)) for c in m['nodes']]
            for i, j, c, n in m['edges']:
                a, b = idx[i], idx[j]
                if a == b: continue
                if cost == 'hops': c = 1.0
                elif cost == 'calib': c = c / scales[mi]
                e = g.edges.setdefault((min(a, b), max(a, b)), [np.inf, 0]); e[0] = min(e[0], c); e[1] += n
        g.count = [1] * len(g.C); return g

    def components(self):
        """Connected parts of the graph (node index -> part id)."""
        parent = list(range(len(self.C)))
        def find(a):
            while parent[a] != a: parent[a] = parent[parent[a]]; a = parent[a]
            return a
        for (i, j) in self.edges: parent[find(i)] = find(j)
        roots = {find(k) for k in range(len(self.C))}; lab = {r: n for n, r in enumerate(sorted(roots))}
        return [lab[find(k)] for k in range(len(self.C))]

    def bridge(self, beta, scale):
        """Joining rule for regions that share no node: while the graph has more than one part, take the closest pair of nodes
        in different parts; if their distance is at most beta x r, add an edge between them with cost = distance x scale
        (scale = steps per unit of the shared channel, the fleet's typical speed). Stop when no pair qualifies. Returns the number of edges added."""
        added = 0
        while True:
            comp = self.components()
            if max(comp) == 0: return added
            D = np.linalg.norm(self.C[:, None] - self.C[None], axis=-1); same = np.asarray(comp)[:, None] == np.asarray(comp)[None]
            D[same] = np.inf; k = int(D.argmin()); i, j = divmod(k, len(self.C))
            if D[i, j] > beta * self.r: return added
            self.edges[(min(i, j), max(i, j))] = [float(D[i, j] * scale), 0]; added += 1

    def planner(self, reach):
        adj = {}  # edge cost = median steps (merged graphs: min over agents); call local_planner_costs() on an agent's own graph first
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
            m = self.C.shape[1]; z = np.asarray(z, np.float32)[:m]; goal_z = np.asarray(goal_z, np.float32)[:m]  # channel = leading dims of the observation
            gk = self.assign(goal_z, create=False); k = self.assign(z, create=False); D = dist_from(gk)
            if k == gk: return np.asarray(goal_z, np.float32), True
            if k not in D: return np.asarray(goal_z, np.float32), False
            cur = k; path = []
            while cur != gk:
                cur = min(((v, c) for v, c in adj[cur] if v in D), key=lambda vc: D[vc[0]] + vc[1])[0]; path.append(cur)
            z = np.asarray(z, np.float32); pick = path[0]
            for node in path:  # farthest node on the path still within reach of the current situation
                if np.linalg.norm(self.C[node] - z) <= reach: pick = node
                else: break
            return (np.asarray(goal_z, np.float32) if pick == gk else self.C[pick]), True
        return plan

    def local_planner_costs(self):
        """Turn summed step costs into mean step costs (call on an agent's own graph before planning)."""
        g = AbstractGraph(self.r); g.C = self.C.copy(); g.count = list(self.count); g.edges = {k: [float(np.median(c)), len(c)] for k, c in self.edges.items() if len(c) > 0}; return g


def horizon_radius(Z_runs, horizon, frac=0.5, moving=0.0):
    """r = frac x median displacement in the shared channel over `horizon` steps, from the agent's own runs.
    moving > 0: median over the windows whose displacement exceeds `moving` (play data: the object channel is still most of the time)."""
    d = np.concatenate([np.linalg.norm(Z[horizon:] - Z[:-horizon], axis=1) for Z in Z_runs if len(Z) > horizon])
    if moving > 0: d = d[d > moving]
    return frac * float(np.median(d))
