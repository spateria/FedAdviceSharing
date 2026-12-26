# TTGS baseline (Opryshko, Quan, Voelcker, Du, Gilitschenski, "Test-Time Graph Search for Goal-Conditioned RL", ICML 2026): REIMPLEMENTATION from the
# paper's description (docs/research_notes: nodes = M random dataset states; directed edges weighted by the frozen agent's value turned into predicted steps,
# d = log_gamma(1 + (1 - gamma) V(s, g)); edges longer than a trust region tau get a superlinear penalty; Dijkstra; at each step the farthest waypoint on
# the path within a budget T, the goal itself when it is within T). Single agent, one graph from one dataset, the agent's own value: the published
# per-agent graph design. Used as the "own data, published graph" row: each agent builds its TTGS graph from its own region data with its own value.
# Settings not fixed by the note and chosen here: M = 1000 nodes (paper 4000), tau = 25 steps, T = 2 tau, penalty p(x) = x * 1000^((x - tau) / tau) for x > tau,
# the waypoint is recomputed every `every` steps (the paper recomputes per step; the value is evaluated against all M nodes each time).
import numpy as np, jax, jax.numpy as jnp, heapq


class TTGS:
    def __init__(self, agent, states, gamma=0.99, M=1000, tau=25.0, T=None, every=5, seed=0):
        rng = np.random.default_rng(seed); self.S = np.asarray(states, np.float32)[rng.choice(len(states), min(M, len(states)), replace=False)]
        self.ag = agent; self.gamma = gamma; self.tau = tau; self.T = 2 * tau if T is None else T; self.every = every
        self.vf = jax.jit(lambda ag, s, g: ag.V(s, g))
        M = len(self.S); self.W = np.zeros((M, M), np.float32)  # W[i, j] = penalised predicted steps from node i to node j
        for i in range(0, M, 256):
            blk = self.S[i:i + 256]; S_rep = np.repeat(blk, M, 0); G_rep = np.tile(self.S, (len(blk), 1))
            self.W[i:i + 256] = self.penal(self.steps(S_rep, G_rep)).reshape(len(blk), M)
        np.fill_diagonal(self.W, np.inf)

    def steps(self, s, g):
        v = np.asarray(self.vf(self.ag, s, g), np.float64); v = np.clip(v, -1 / (1 - self.gamma) * 0.999, 0.0)
        return np.log(1 + (1 - self.gamma) * v) / np.log(self.gamma)  # HIQL: reward -1 per step until the goal, so V = -(1 - gamma^d) / (1 - gamma)

    def penal(self, d):
        return np.where(d > self.tau, d * 1000.0 ** ((d - self.tau) / self.tau), d)

    def set_goal(self, g):
        """Dijkstra to the goal (added as the terminal node): D[k] = cost from node k to the goal, nxt[k] = next node on that path (-1 = goal)."""
        g = np.asarray(g, np.float32); M = len(self.S)
        wg = self.penal(self.steps(self.S, np.repeat(g[None], M, 0)))  # node -> goal
        D = wg.copy(); nxt = np.full(M, -1); done = np.zeros(M, bool)
        for _ in range(M):  # dense Dijkstra over the reversed graph
            cand = np.where(done, np.inf, D); k = int(cand.argmin())
            if not np.isfinite(cand[k]): break
            done[k] = True; via = self.W[:, k] + D[k]; better = via < D; D[better] = via[better]; nxt[better] = k
        self.g, self.D, self.nxt = g, D, nxt; self.t = 0; self.w = g

    def plan(self, ob, g):
        """Waypoint (a full dataset state, or the goal) for the current observation; the interface of AbstractGraph.planner."""
        if getattr(self, 'g', None) is None or not np.array_equal(self.g, np.asarray(g, np.float32)): self.set_goal(g)
        if self.t % self.every == 0:
            ob = np.asarray(ob, np.float32); M = len(self.S)
            ds = self.steps(np.repeat(ob[None], M + 1, 0), np.vstack([self.S, self.g[None]])); d_nodes, d_goal = ds[:M], ds[M]
            if d_goal <= self.T: self.w = self.g
            else:
                k = int((self.penal(d_nodes) + self.D).argmin()); pick = k
                while self.nxt[k] >= 0 and d_nodes[self.nxt[k]] <= self.T: k = self.nxt[k]; pick = k  # farthest node on the path within the budget
                self.w = self.S[pick]
        self.t += 1
        return self.w, True
