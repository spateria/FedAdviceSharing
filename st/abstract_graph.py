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
        self.X = None  # optional exemplars: one full observation per node (the agent's own state nearest the node centre); lets a stock goal-conditioned policy take a node as its goal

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

    def set_exemplars(self, Z_runs, O_runs):
        """Exemplar per node: the observation (O_runs, full state) whose channel point (Z_runs) is nearest the node centre."""
        best = np.full(len(self.C), np.inf); self.X = np.zeros((len(self.C), O_runs[0].shape[1]), np.float32)
        for Z, O in zip(Z_runs, O_runs):
            for z, o in zip(np.asarray(Z, np.float32), O):
                k = self.assign(z, create=False); d = float(np.linalg.norm(self.C[k] - z))
                if d < best[k]: best[k] = d; self.X[k] = o
        return self

    def message(self, min_count=2):
        m = dict(nodes=self.C.tolist(), edges=[(i, j, float(np.median(c)), len(c)) for (i, j), c in self.edges.items() if len(c) >= min_count])
        if self.X is not None: m['exemplars'] = self.X.tolist()
        return m

    @classmethod
    def merge(cls, msgs, radius, cost='min', scales=None, reliable=0.0, strict=False):
        """Server merge. cost: 'min' = cheapest reported step cost (default); 'hops' = 1 per edge (ignores reported costs);
        'calib' = step cost divided by the sender's scale (steps per unit of the shared channel), so bodies with different speeds are comparable, then min.
        reliable > 0: reliability rule (filter_unreliable) with this violation-rate threshold; needs overlap (several senders in one region)."""
        g = cls(radius); g.node_src = []; g.reporters = {}; g.audit = {}; X = {}; Xd = {}
        for mi, m in enumerate(msgs):
            idx = [g.assign(np.asarray(c, np.float32)) for c in m['nodes']]
            while len(g.node_src) < len(g.C): g.node_src.append(set())
            for k in idx: g.node_src[k].add(mi)
            if 'exemplars' in m:  # keep, per merged node, the exemplar whose channel point is nearest the merged centre
                for i, k in enumerate(idx):
                    d = float(np.linalg.norm(np.asarray(m['nodes'][i], np.float32) - g.C[k]))
                    if d < Xd.get(k, np.inf): Xd[k] = d; X[k] = np.asarray(m['exemplars'][i], np.float32)
            fake = m.get('fake', [False] * len(m['edges']))
            for (i, j, c, n), fk in zip(m['edges'], fake):
                a, b = idx[i], idx[j]
                if a == b: continue
                if cost == 'hops': c = 1.0
                elif cost == 'calib': c = c / scales[mi]
                e = g.edges.setdefault((min(a, b), max(a, b)), [np.inf, 0]); e[0] = min(e[0], c); e[1] += n
                g.reporters.setdefault((min(a, b), max(a, b)), []).append((float(c), mi, bool(fk)))
        g.count = [1] * len(g.C)
        if X: g.X = np.stack([X[k] for k in range(len(g.C))])
        if reliable > 0: g.filter_unreliable(reliable, len(msgs), strict=strict)
        return g

    def filter_unreliable(self, tau, M, near=2.0, strict=False):
        """Reliability rule (server side, uses only the messages). A sender's edge is *unconfirmed* when it is the only sender of that
        edge although some other sender has nodes at both ends (it stood at both places and never reported going between them).
        A sender's node is *unsupported* when it is the only sender of that node although some other sender has two or more nodes
        within `near` x r (it worked all around that place and never stood there). The sender's violation rate = share of its edges
        that are unconfirmed or touch an unsupported node. Senders with rate > tau are untrusted; their unconfirmed or unsupported
        edges are dropped (an edge is kept if any trusted sender reports it; strict: every edge that only untrusted senders report is dropped), the cost of a multi-sender edge becomes the median over
        senders (not the min), and nodes left isolated by the drop are removed. Records the audit in self.audit."""
        C = self.C; r = self.r; src = self.node_src; rep = self.reporters
        D = np.linalg.norm(C[:, None] - C[None], axis=-1)
        has = np.zeros((M, len(C)), bool)
        for k, s in enumerate(src):
            for mi in s: has[mi, k] = True
        unsupported = np.zeros(len(C), bool)
        for k in range(len(C)):
            if len(src[k]) == 1:
                mi = next(iter(src[k])); others = [m for m in range(M) if m != mi and (has[m] & (D[k] <= near * r)).sum() >= 2]
                unsupported[k] = len(others) > 0
        flag = {}
        for (a, b), reps in rep.items():
            senders = {mi for _, mi, _ in reps}
            unconf = len(senders) == 1 and any(has[m, a] and has[m, b] for m in range(M) if m not in senders)
            flag[(a, b)] = unconf or (len(senders) == 1 and (unsupported[a] or unsupported[b]))
        viol = np.zeros(M); tot = np.zeros(M)
        for e, reps in rep.items():
            for mi in {mi for _, mi, _ in reps}: tot[mi] += 1; viol[mi] += flag[e]
        rate = viol / np.maximum(tot, 1); untrusted = rate > tau
        deg_before = {k: 0 for k in range(len(C))}
        for (a, b) in self.edges: deg_before[a] += 1; deg_before[b] += 1
        dropped = [e for e, reps in rep.items() if (flag[e] or strict) and all(untrusted[mi] for _, mi, _ in reps)]  # strict: an untrusted sender's edge counts only if a trusted sender confirms it
        for e in dropped: del self.edges[e]
        for e, reps in rep.items():
            if e in self.edges and len({mi for _, mi, _ in reps}) >= 2: self.edges[e][0] = float(np.median([c for c, _, _ in reps]))
        isfake = lambda e: any(fk for _, _, fk in rep[e])
        self.audit = dict(rate=rate.tolist(), untrusted=untrusted.tolist(), edges_before=len(rep), dropped=len(dropped),
                          dropped_fake=sum(isfake(e) for e in dropped), dropped_real=sum(not isfake(e) for e in dropped),
                          kept_fake=sum(isfake(e) for e in self.edges), kept_real=sum(not isfake(e) for e in self.edges), unsupported_nodes=int(unsupported.sum()),
                          kept_fake_edges=[(list(e), [(mi, fk) for _, mi, fk in rep[e]]) for e in self.edges if isfake(e)])
        deg = {k: 0 for k in range(len(C))}
        for (a, b) in self.edges: deg[a] += 1; deg[b] += 1
        keep = [k for k in range(len(C)) if deg[k] > 0 or deg_before[k] == 0]
        if len(keep) < len(C):
            new = {k: i for i, k in enumerate(keep)}; self.C = C[keep]; self.count = [1] * len(keep); self.node_src = [src[k] for k in keep]
            self.edges = {(new[a], new[b]): v for (a, b), v in self.edges.items()}; self.reporters = {(new[a], new[b]): v for (a, b), v in rep.items() if a in new and b in new}
            if self.X is not None: self.X = self.X[keep]
            self.audit['nodes_removed'] = len(C) - len(keep)

    def apply_rule(self, rule, M, f=3):
        """Table 3 baselines, applied to the plain union (self.reporters and self.node_src from merge()). A sender *holds* an edge when it has
        nodes at both ends. vote: keep an edge only if a strict majority of its holders report it (FedCDnv-vote style; a real edge seen by one of two
        holders is lost). krum: multi-Krum over senders; the distance between two senders is the share of edges one reports among those the other
        holds but does not report, symmetrised; each sender's score is the sum of its M - f - 2 smallest distances; the f highest-scoring senders
        are dropped with every edge only they report (needs f). weight: Fed-CAW style continuous credibility, edge cost divided by
        (reporters / holders); nothing is dropped, unconfirmed edges just cost more. Records self.audit like filter_unreliable."""
        src = self.node_src; rep = self.reporters
        has = np.zeros((M, len(self.C)), bool)
        for k, ss in enumerate(src):
            for mi in ss: has[mi, k] = True
        holders = {e: {m for m in range(M) if has[m, e[0]] and has[m, e[1]]} for e in rep}
        reporters = {e: {mi for _, mi, _ in reps} for e, reps in rep.items()}
        isfake = lambda e: any(fk for _, _, fk in rep[e]); dropped = []; untrusted = [False] * M
        if rule == 'vote':
            dropped = [e for e in rep if len(reporters[e]) <= len(holders[e] | reporters[e]) / 2]
        elif rule == 'krum':
            Dm = np.zeros((M, M))
            for e in rep:
                for a in reporters[e]:
                    for b in holders[e] - reporters[e]: Dm[a, b] += 1; Dm[b, a] += 1
            tot = np.array([sum(1 for e in rep if m in reporters[e]) for m in range(M)], float); Dm = Dm / np.maximum(tot[:, None] + tot[None, :], 1)
            k = max(M - f - 2, 1); score = np.array([np.sort(np.delete(Dm[m], m))[:k].sum() for m in range(M)])
            bad = set(np.argsort(-score)[:f].tolist()); untrusted = [m in bad for m in range(M)]
            dropped = [e for e in rep if reporters[e] <= bad]
        elif rule == 'weight':
            for e in rep:
                if e in self.edges: self.edges[e][0] = self.edges[e][0] * len(holders[e] | reporters[e]) / len(reporters[e])
        for e in dropped: self.edges.pop(e, None)
        self.audit = dict(rule=rule, untrusted=untrusted, edges_before=len(rep), dropped=len(dropped), dropped_fake=sum(isfake(e) for e in dropped),
                          dropped_real=sum(not isfake(e) for e in dropped), kept_fake=sum(isfake(e) for e in self.edges), kept_real=sum(not isfake(e) for e in self.edges))
        if rule == 'krum': self.audit['score'] = score.tolist()
        deg = {k: 0 for k in range(len(self.C))}
        for (a, b) in self.edges: deg[a] += 1; deg[b] += 1
        keep = [k for k in range(len(self.C)) if deg[k] > 0]
        if dropped and len(keep) < len(self.C):
            new = {k: i for i, k in enumerate(keep)}; self.C = self.C[keep]; self.count = [1] * len(keep); self.node_src = [src[k] for k in keep]
            self.edges = {(new[a], new[b]): v for (a, b), v in self.edges.items()}; self.reporters = {(new[a], new[b]): v for (a, b), v in rep.items() if a in new and b in new}
            if self.X is not None: self.X = self.X[keep]
            self.audit['nodes_removed'] = len(self.C) - len(keep) if False else len(src) - len(keep)
        return self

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

    def verifying_planner(self, reach, patience=3.0, min_steps=40):
        """Receiver-side verification: the planner of `planner(reach)` plus online edge pruning. The planner tracks the planned distance to the goal
        (Dijkstra cost from the agent's nearest node plus the distance to that node). If it has not improved for more than `patience` times the cost
        of the first edge of the current plan (at least `min_steps` steps), that first edge is dropped from this agent's copy of the map and the plan is
        recomputed. Dropped edges stay dropped for the rest of the evaluation (test-time repair, no message to the server). Audit in self.pruned."""
        G = AbstractGraph(self.r); G.C = self.C; G.count = self.count; G.X = self.X; G.edges = dict(self.edges); self.pruned = []
        state = dict(best=np.inf, stall=0, goal=None, plan=G.planner(reach, index=False, with_path=True))
        def plan(z, goal_z):
            gz = tuple(np.round(np.asarray(goal_z, np.float32), 3))
            if gz != state['goal']: state.update(best=np.inf, stall=0, goal=gz)  # new episode or new goal
            (w, ok), path, k, D = state['plan'](z, goal_z)
            if path:
                cur = D.get(k, np.inf) + float(np.linalg.norm(G.C[k] - np.asarray(z, np.float32)[:G.C.shape[1]]))
                if cur < state['best'] - 1e-6: state.update(best=cur, stall=0)
                else:
                    state['stall'] += 1; e = (min(k, path[0]), max(k, path[0])); budget = G.edges[e][0] if e in G.edges else min_steps
                    if state['stall'] > max(min_steps, patience * budget):
                        G.edges.pop(e, None); self.pruned.append(list(e)); state.update(best=np.inf, stall=0, plan=G.planner(reach, index=False, with_path=True))
                        (w, ok), path, k, D = state['plan'](z, goal_z)
            return w, ok
        return plan

    def planner(self, reach, index=False, with_path=False):
        """index=True: plan returns (node index, ok) with -1 meaning 'go to the goal itself' (goal node reached, or no path)."""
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
            if k == gk: return (((-1 if index else np.asarray(goal_z, np.float32)), True), None, k, D) if with_path else ((-1 if index else np.asarray(goal_z, np.float32)), True)
            if k not in D: return (((-1 if index else np.asarray(goal_z, np.float32)), False), None, k, D) if with_path else ((-1 if index else np.asarray(goal_z, np.float32)), False)
            cur = k; path = []
            while cur != gk:
                cur = min(((v, c) for v, c in adj[cur] if v in D), key=lambda vc: D[vc[0]] + vc[1])[0]; path.append(cur)
            z = np.asarray(z, np.float32); pick = path[0]
            for node in path:  # farthest node on the path still within reach of the current situation
                if np.linalg.norm(self.C[node] - z) <= reach: pick = node
                else: break
            res = ((-1 if pick == gk else pick), True) if index else ((np.asarray(goal_z, np.float32) if pick == gk else self.C[pick]), True)
            return (res, path[:path.index(pick) + 1], k, D) if with_path else res
        return plan

    def local_planner_costs(self):
        """Turn summed step costs into mean step costs (call on an agent's own graph before planning)."""
        g = AbstractGraph(self.r); g.C = self.C.copy(); g.count = list(self.count); g.X = self.X; g.edges = {k: [float(np.median(c)), len(c)] for k, c in self.edges.items() if len(c) > 0}; return g


def horizon_radius(Z_runs, horizon, frac=0.5, moving=0.0):
    """r = frac x median displacement in the shared channel over `horizon` steps, from the agent's own runs.
    moving > 0: median over the windows whose displacement exceeds `moving` (play data: the object channel is still most of the time)."""
    d = np.concatenate([np.linalg.norm(Z[horizon:] - Z[:-horizon], axis=1) for Z in Z_runs if len(Z) > horizon])
    if moving > 0: d = d[d > moving]
    return frac * float(np.median(d))
