# Discrete subgoal graph in the shared x-y space (owner's "variant B" in discrete form, oracle space).
# Each agent builds a graph from its own trajectories: nodes are grid cells it visited, edges are cell-to-cell moves it observed.
# It sends only the graph (no actions, no body states, no full trajectories). The server merges graphs by union.
# A teaching is read out by planning: shortest path on the merged graph; the subgoal is the cell centre `ahead` hops along the path.
import numpy as np
from collections import deque


class SubgoalGraph:
    def __init__(self, cell=2.0, origin=-2.0, min_count=2):
        self.cell, self.origin, self.min_count = cell, origin, min_count
        self.nodes = {}   # cell (i, j) -> visit count
        self.edges = {}   # frozenset({c1, c2}) -> count

    def to_cell(self, xy):
        c = np.floor((np.asarray(xy)[:2] - self.origin) / self.cell).astype(int); return int(c[0]), int(c[1])
    def centre(self, c): return (np.array(c, dtype=np.float32) + 0.5) * self.cell + self.origin

    def add_run(self, xy):
        """xy: (T, >=2) states of one contiguous run of experience."""
        cells = [self.to_cell(p) for p in xy]
        for c in cells: self.nodes[c] = self.nodes.get(c, 0) + 1
        for a, b in zip(cells[:-1], cells[1:]):
            if a != b: e = frozenset((a, b)); self.edges[e] = self.edges.get(e, 0) + 1

    def message(self):
        """What the agent sends: cells and cell pairs with counts above the threshold (coarse visitation map, no actions)."""
        return dict(nodes=list(self.nodes), edges=[tuple(e) for e, n in self.edges.items() if n >= self.min_count])

    @classmethod
    def merge(cls, msgs, **kw):
        g = cls(**kw); g.min_count = 1
        for m in msgs:
            for c in m['nodes']: g.nodes[tuple(c)] = g.nodes.get(tuple(c), 0) + 1
            for e in m['edges']: e = frozenset(map(tuple, e)); g.edges[e] = g.edges.get(e, 0) + 1
        return g

    # ---- planning ----
    def adjacency(self):
        adj = {c: set() for c in self.nodes}
        for e, n in self.edges.items():
            if n >= self.min_count:
                a, b = tuple(e); adj.setdefault(a, set()).add(b); adj.setdefault(b, set()).add(a)
        return adj

    def snap(self, c):
        if c in self.nodes: return c
        cs = np.array(list(self.nodes)); k = np.argmin(np.abs(cs - np.array(c)).sum(1)); return tuple(cs[k])

    def planner(self, ahead=2):
        adj = self.adjacency(); cache = {}
        def dist_from(goal_cell):
            if goal_cell not in cache:
                d = {goal_cell: 0}; q = deque([goal_cell])
                while q:
                    u = q.popleft()
                    for v in adj.get(u, ()):
                        if v not in d: d[v] = d[u] + 1; q.append(v)
                cache[goal_cell] = d
            return cache[goal_cell]
        def plan(xy, goal_xy):
            """Returns the subgoal x-y and whether a path was found."""
            gc = self.snap(self.to_cell(goal_xy)); cc = self.snap(self.to_cell(xy)); d = dist_from(gc)
            if cc == gc: return np.asarray(goal_xy[:2], np.float32), True
            if cc not in d: return np.asarray(goal_xy[:2], np.float32), False   # disconnected: head straight for the goal
            cur = cc
            for _ in range(ahead):
                if cur == gc: return np.asarray(goal_xy[:2], np.float32), True
                cur = min(adj[cur], key=lambda v: (d.get(v, 1e9), v))
            return self.centre(cur), True
        return plan
