# Map alignment without a shared frame (Gap 1, step 1; 2026-12-20).
# Each agent describes places in its own private coordinates: z_j = s_j R_j x + t_j (rotation, optional mirror, scale, shift; unknown to everyone else).
# It sends its map (node centres in its own coordinates, edges, step costs) and its node radius r_j (in its own units).
# The server never sees x, R_j, s_j or t_j. It (1) divides each map by the sender's radius (same body => same scale up to data noise),
# (2) finds, for each pair of senders, candidate rotations, mirrors, scales and shifts, and (3) picks one transform per sender into a
# reference frame so that the whole fleet agrees at once, and (4) merges as before, then hands each receiver the merged map in its own coordinates.
# Node shape alone does not identify the alignment: maze quadrants look alike under rotation and mirroring, and the true overlap is a thin
# strip, so stacking two maps on top of each other matches more nodes than the truth (measured 2026-12-20). The anchor is where each agent's
# knowledge ends: an *exit* is a point where one of its runs is cut by its region edge while the trajectory goes on; its *probe* is a point one
# planning radius beyond the exit in the direction of travel. Someone else's map must cover every probe. Candidates are voted from probes
# landing on the other agent's nodes; the fleet score counts probes explained by some other agent's map, minus conflicts (a node landing
# where the other agent worked all around and never stood: a wall in its map). This step is known from robot map merging with unknown relative pose (Huang and Beevers 2005); it is the
# baseline for the private-code case (step 2), not a claim.
import numpy as np
from scipy.spatial import cKDTree


def private_transform(seed, j, kind):
    """Private coordinates of agent j: 3x3 homogeneous matrix. kind: none | rigid (rotation, mirror, shift) | similarity (+ scale 0.5..2)."""
    if kind == 'none': return np.eye(3)
    rng = np.random.default_rng(7919 * (seed + 1) + 104729 * (j + 1))
    th = rng.uniform(0, 2 * np.pi); R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    if rng.random() < 0.5: R = R @ np.diag([1., -1.])
    s = float(np.exp(rng.uniform(np.log(0.5), np.log(2.0)))) if kind == 'similarity' else 1.0
    T = np.eye(3); T[:2, :2] = s * R; T[:2, 2] = rng.uniform(-20, 20, 2); return T


def apply(T, P): P = np.asarray(P, float); return P @ T[:2, :2].T + T[:2, 2]


def scale_of(T): return float(np.sqrt(abs(np.linalg.det(T[:2, :2]))))


def umeyama(B, A, reflect):
    """Similarity T with T(B) ~ A; reflect fixes the handedness (det sign) of the linear part."""
    mb, ma = B.mean(0), A.mean(0); Bc, Ac = B - mb, A - ma
    if reflect: Bc = Bc * np.array([1., -1.])
    U, S, Vt = np.linalg.svd(Ac.T @ Bc / len(B)); d = np.sign(np.linalg.det(U @ Vt)) or 1.0; D = np.diag([1., d])
    R = U @ D @ Vt; var = (Bc ** 2).sum() / len(B); s = float(np.trace(np.diag(S) @ D) / max(var, 1e-9))
    L = s * R @ (np.diag([1., -1.]) if reflect else np.eye(2)); T = np.eye(3); T[:2, :2] = L; T[:2, 2] = ma - L @ mb; return T


class PairScore:
    """Agreement of map B mapped into map A's (radius-normalised) frame.
    probes explained: B's probes within probe_tol of an A node, and A's probes within probe_tol of a B node (mapped back).
    conflict: a node farther than `far` from every node of the other map although the other map has nodes on at least 3 of 4 sides of it within
    `around` (the other agent worked all around that place and never stood there: a wall in its map). Both directions.
    Score = explained probes - lam x conflicts (+ 0.05 x node matches to break ties)."""
    probe_tol = 1.5
    def __init__(self, PA, PB, FA, FB, tol=1.0, far=1.5, around=4.0, lam=2.0):
        self.PA, self.PB, self.FA, self.FB = PA, PB, FA, FB; self.tA, self.tB = cKDTree(PA), cKDTree(PB); self.tol, self.far, self.around, self.lam = tol, far, around, lam

    def _conf(self, tree, P, Q):
        d, _ = tree.query(Q); conf = 0
        for q, nb in zip(Q[d > self.far], tree.query_ball_point(Q[d > self.far], self.around)):
            if len(nb) < 3: continue
            v = P[nb] - q; ang = np.floor((np.arctan2(v[:, 1], v[:, 0]) + np.pi) / (np.pi / 2)).astype(int) % 4
            conf += len(set(ang.tolist())) >= 3
        return conf, int((d <= self.tol).sum())

    def conflicts(self, T):
        return self._conf(self.tA, self.PA, apply(T, self.PB))[0] + self._conf(self.tB, self.PB, apply(np.linalg.inv(T), self.PA))[0]

    def __call__(self, T):
        Ti = np.linalg.inv(T); c1, m1 = self._conf(self.tA, self.PA, apply(T, self.PB)); c2, m2 = self._conf(self.tB, self.PB, apply(Ti, self.PA))
        e1 = int((self.tA.query(apply(T, self.FB))[0] <= self.probe_tol).sum()) if len(self.FB) else 0
        e2 = int((self.tB.query(apply(Ti, self.FA))[0] <= self.probe_tol).sum()) if len(self.FA) else 0
        return dict(score=e1 + e2 - self.lam * (c1 + c2) + 0.05 * 0.5 * (m1 + m2), explained=e1 + e2, match=0.5 * (m1 + m2), conflict=c1 + c2)


def register(PA, PB, FA, FB, n_theta=72, scales=(0.9, 1.0, 1.1), bin_=0.75, peaks=3, top=12, icp_iters=10):
    """Candidate transforms of B into A (radius-normalised maps P, probes F). Hough voting over translations, for each rotation, mirror and
    scale, from B's probes landing on A's nodes and A's probes landing on B's nodes. The best peaks are refined on node pairs (nearest-node
    matching + Umeyama with fixed handedness) and rescored by explained probes minus conflicts. Returns up to `top` distinct (T, stats), best first."""
    S = PairScore(PA, PB, FA, FB); cands = []
    for reflect in (False, True):
        F = np.diag([1., -1.]) if reflect else np.eye(2)
        for th in np.linspace(0, 2 * np.pi, n_theta, endpoint=False):
            R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]]) @ F
            for s in scales:
                L = s * R; V = np.concatenate([(PA[:, None, :] - (FB @ L.T)[None]).reshape(-1, 2), (FA[:, None, :] - (PB @ L.T)[None]).reshape(-1, 2)])
                key = np.floor(V / bin_).astype(np.int64); u, inv, cnt = np.unique(key[:, 0] * 100003 + key[:, 1], return_inverse=True, return_counts=True)
                for p in np.argsort(-cnt)[:peaks]:
                    T = np.eye(3); T[:2, :2] = L; T[:2, 2] = V[inv == p].mean(0); cands.append((int(cnt[p]), reflect, T))
    cands.sort(key=lambda c: -c[0]); out = []
    for votes, reflect, T in cands[:300]:
        T0 = T
        for _ in range(icp_iters):
            Q = apply(T, PB); d, i = S.tA.query(Q); ok = d <= 1.0
            if ok.sum() < 3: break
            T2 = umeyama(PB[ok], PA[i[ok]], reflect)
            if not 0.6 <= scale_of(T2) <= 1.6 or np.abs(T2[:2, 2] - T0[:2, 2]).max() > 3.0: break  # refinement may not wander off the voted shift
            T = T2
        st = S(T); st['votes'] = votes
        if any(np.abs(T - T1).max() < 0.5 for T1, _ in out): continue
        out.append((T, st)); out.sort(key=lambda c: -c[1]['score']); out = out[:top]
    return out


def synchronise(P, F, ref=0, top=12, sweeps=4, lam=2.0):
    """One transform per agent into agent `ref`'s normalised frame, chosen so that the whole fleet agrees.
    Fleet score = probes explained by some other agent's map (each probe counted once) - lam x conflicts over all pairs.
    Candidates for agent j: direct registrations ref<-j and two-step chains ref<-k<-j. Coordinate ascent from several starts.
    Returns (G list, fleet stats, pair table)."""
    n = len(P); reg = {(a, b): register(P[a], P[b], F[a], F[b], top=top) for a in range(n) for b in range(n) if a != b}
    trees = [cKDTree(p) for p in P]; scorer = {(a, b): PairScore(P[a], P[b], F[a], F[b]) for a in range(n) for b in range(a + 1, n)}
    cand = {ref: [np.eye(3)]}
    for j in range(n):
        if j == ref: continue
        c = [T for T, _ in reg[(ref, j)]]
        for k in range(n):
            if k in (ref, j): continue
            c += [T1 @ T2 for T1, _ in reg[(ref, k)][:5] for T2, _ in reg[(k, j)][:5]]
        cand[j] = c
    fleet = lambda G: fleet_score(G, P, F, trees, scorer, lam)
    best, bestv = None, None
    for i in range(4):
        G = [cand[j][min(i, len(cand[j]) - 1)] for j in range(n)]; v = fleet(G)
        for _ in range(sweeps):
            changed = False
            for j in range(n):
                if j == ref: continue
                for T in cand[j]:
                    G2 = G[:j] + [T] + G[j + 1:]; v2 = fleet(G2)
                    if v2['score'] > v['score'] + 1e-9: G, v, changed = G2, v2, True
            if not changed: break
        if bestv is None or v['score'] > bestv['score']: best, bestv = G, v
    pairs = {f'{a}-{b}': scorer[(a, b)](np.linalg.inv(best[a]) @ best[b]) for a in range(n) for b in range(a + 1, n)}
    return best, bestv, pairs


def exits(runs_idx, Z_runs, starts, ends, step_back=5):
    """Exit and entry points of an agent's runs: where a run is cut by its region edge while the source trajectory goes on.
    Returns (points, unit directions of travel out of the region), in the agent's own coordinates."""
    pts, dirs = [], []
    for a, Z in zip(runs_idx, Z_runs):
        t = int(np.searchsorted(ends, a[0])); s0, e0 = starts[t], ends[t]; Z = np.asarray(Z, float)
        if len(Z) <= step_back: continue
        if a[-1] < e0: pts.append(Z[-1]); dirs.append(Z[-1] - Z[-1 - step_back])
        if a[0] > s0: pts.append(Z[0]); dirs.append(Z[0] - Z[step_back])
    D = np.asarray(dirs, float).reshape(-1, Z_runs[0].shape[1]) if dirs else np.zeros((0, 2))
    return np.asarray(pts, float).reshape(len(D), -1), D / (np.linalg.norm(D, axis=1, keepdims=True) + 1e-9)


def probes(pts, dirs, dist, min_sep):
    """Probe points `dist` beyond each exit along its direction, thinned so that no two are closer than min_sep."""
    keep = []
    for q in pts + dist * dirs:
        if all(np.linalg.norm(q - k) > min_sep for k in keep): keep.append(q)
    return np.asarray(keep, float).reshape(-1, pts.shape[1] if len(pts) else 2)


def fleet_score(G, P, F, trees=None, scorer=None, lam=2.0):
    """Fleet agreement of transforms G (agent j's normalised frame -> reference frame): probes explained by some other agent's map
    (each probe once) - lam x conflicts over all pairs."""
    n = len(P); trees = trees or [cKDTree(p) for p in P]; scorer = scorer or {(a, b): PairScore(P[a], P[b], F[a], F[b]) for a in range(n) for b in range(a + 1, n)}
    expl = 0; tot = 0
    for j in range(n):
        if not len(F[j]): continue
        Q = apply(G[j], F[j]); hit = np.zeros(len(Q), bool)
        for k in range(n):
            if k == j: continue
            hit |= trees[k].query(apply(np.linalg.inv(G[k]), Q))[0] <= PairScore.probe_tol
        expl += int(hit.sum()); tot += len(Q)
    conf = sum(scorer[(a, b)].conflicts(np.linalg.inv(G[a]) @ G[b]) for a in range(n) for b in range(a + 1, n))
    return dict(score=expl - lam * conf, explained=expl, probes=tot, conflicts=conf)


def synchronise_incremental(P, F, ref=0, top=12, sweeps=3, lam=2.0, starts=3, beam=4, branch=3):
    """Fleet alignment by growing one map: start from the best-agreeing pair, then repeatedly place the agent that agrees best with the union of
    the agents already placed (its probes and nodes against theirs), then re-fit each agent against the union of all the others while the fleet
    score improves. Pairwise evidence is weak where two neighbours share only a thin strip; the union gives each new agent every neighbour's
    exits at once. Tries the `starts` best starting pairs and keeps the best fleet score. Transforms are into agent `ref`'s normalised frame."""
    n = len(P); trees = [cKDTree(p) for p in P]; scorer = {(a, b): PairScore(P[a], P[b], F[a], F[b]) for a in range(n) for b in range(a + 1, n)}
    fleet = lambda G: fleet_score(G, P, F, trees, scorer, lam)
    pair = {(a, b): register(P[a], P[b], F[a], F[b], top=top) for a in range(n) for b in range(a + 1, n)}
    order = sorted(pair, key=lambda k: -(pair[k][0][1]['score'] if pair[k] else -1e9))
    def union(G, members):
        PU = np.concatenate([apply(G[k], P[k]) for k in members]); FU = np.concatenate([apply(G[k], F[k]) for k in members if len(F[k])] or [np.zeros((0, 2))]); return PU, FU
    best, bestv = None, None
    for a, b in order[:starts]:
        for T_ab, _ in pair[(a, b)][:2]:
            G0 = [None] * n; G0[a] = np.eye(3); G0[b] = T_ab; states = [(G0, [a, b])]
            while len(states[0][1]) < n:  # beam search: keep the `beam` best partial fleets, each extended by the `branch` best fits of every unplaced agent
                kids = []
                for G, placed in states:
                    PU, FU = union(G, placed)
                    for j in range(n):
                        if j in placed: continue
                        for T, _ in register(PU, P[j], FU, F[j], top=branch):
                            G2 = list(G); G2[j] = T; pl = placed + [j]
                            sub = fleet_score([G2[k] for k in pl], [P[k] for k in pl], [F[k] for k in pl], lam=lam); kids.append((sub['score'], G2, pl))
                kids.sort(key=lambda k: -k[0]); states = [(G2, pl) for _, G2, pl in kids[:beam]]
            G = states[0][0]
            v = fleet(G)
            for _ in range(sweeps):
                changed = False
                for j in range(n):
                    others = [k for k in range(n) if k != j]; PU, FU = union(G, others)
                    for T, _ in register(PU, P[j], FU, F[j], top=3):
                        G2 = G[:j] + [T] + G[j + 1:]; v2 = fleet(G2)
                        if v2['score'] > v['score'] + 1e-9: G, v, changed = G2, v2, True
                if not changed: break
            if bestv is None or v['score'] > bestv['score']: best, bestv = G, v
    Gr = np.linalg.inv(best[ref]); best = [Gr @ T for T in best]  # express in the reference agent's frame
    pairs = {f'{a}-{b}': scorer[(a, b)](np.linalg.inv(best[a]) @ best[b]) for a in range(n) for b in range(a + 1, n)}
    return best, bestv, pairs
