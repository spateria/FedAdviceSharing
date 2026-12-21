# Learned, decentralised coordination policies and their federation (Gate 1).
# Each agent decides its own intent from its own view: go | wait (at the door mouth) | pocket (step into the side pocket) | back (back out to the holding spot).
# A team's habit (convention) is which travel direction yields: 'E' or 'W'. Teams learn by outcome-weighted behaviour cloning from their own recorded episodes.
import numpy as np, torch, torch.nn as nn
from .corridor import D, POCKET
from .team import PASS_S, WAIT, goals, queue_spot

INTENTS = ['go', 'wait', 'pocket', 'back']; GO, WT, PK, BK = range(4)
NF = 7

def meeting(S, Y, dirs, k):
    """Index of the opposing agent agent k must negotiate with, or None. Only the front agent of each direction negotiates."""
    if S[k] >= PASS_S: return None
    front = {}
    for i, d in enumerate(dirs):
        if S[i] < PASS_S and (d not in front or S[i] > S[front[d]]): front[d] = i
    if front.get(dirs[k]) != k or -dirs[k] not in front: return None
    return front[-dirs[k]]

def feats(S, Y, dirs, k, o, kind):
    return np.array([S[k], Y[k], S[o], Y[o], dirs[k], 1.0 if kind == 'P' else 0.0, 1.0], np.float32)

def behind(S, Y, dirs, k):
    """Agent k is not the front of its direction and an opposing agent is still to come: the shared queue rule (all coordinated arms)."""
    front = max((i for i, d in enumerate(dirs) if d == dirs[k] and S[i] < PASS_S), key=lambda i: S[i], default=None)
    opp = any(d != dirs[k] and S[i] < PASS_S for i, d in enumerate(dirs))
    return front is not None and front != k and opp and S[k] < PASS_S

def target(intent, S, Y, k, o, g):
    if intent == PK and o is not None and S[o] < 0.25: return (0.0, POCKET[1])
    if intent == BK and o is not None and S[o] < PASS_S: return WAIT
    if intent == WT: return (min(S[k], -D - 0.2), 0.0)
    return (g, 0.0)

class Teacher:
    """Scripted team habit for data: yielder = the front agent travelling in direction conv ('E' = +1). If that agent is already past the
    door centre, the other backs out instead. The passer waits at the door mouth until a pocket yielder is tucked in. explore: random yielder, mode and trigger."""
    def __init__(self, dirs, kind, conv, rng, explore=False):
        self.dirs, self.kind, self.c, self.rng, self.G = dirs, kind, (1 if conv == 'E' else -1), rng, goals(dirs)
        self.explore = explore; self.pair = None; self.labels = []
        if explore: self.rand = (rng.random() < 0.5, rng.random() < 0.5, rng.uniform(0.4, 2.5))  # flip yielder, flip mode, trigger gap
    def __call__(self, S, Y, t):
        n = len(self.dirs); T = [(g, 0.0) for g in self.G]; lab = [None] * n
        e = [k for k in range(n) if meeting(S, Y, self.dirs, k) is not None]
        for k in range(n):
            if behind(S, Y, self.dirs, k): T[k] = queue_spot(S, self.dirs, k, self.G)
        if len(e) == 2:
            a, b = e; gap = abs(self.dirs[a] * S[a] + self.dirs[b] * S[b]); trig = self.rand[2] if self.explore else 2.0
            if self.pair != (a, b) and gap < trig:
                y = a if self.dirs[a] == self.c else b
                if self.explore and self.rand[0]: y = b if y == a else a
                mode = PK if self.kind == 'P' else BK
                if self.explore and self.rand[1] and self.kind == 'P': mode = BK
                if S[y] > 0.1: y = b if y == a else a; mode = BK
                self.pair, self.y, self.mode = (a, b), y, mode
            if self.pair == (a, b):
                y = self.y; o = b if y == a else a; lab[y] = self.mode
                lab[o] = WT if (self.mode == PK and Y[y] < POCKET[1] - 0.08 and S[o] < -0.15) else GO
                T[y] = target(self.mode, S, Y, y, o, self.G[y]); T[o] = target(lab[o], S, Y, o, y, self.G[o])
            else:
                for k in e: lab[k] = GO
        self.labels.append(lab); return T

class Learned:
    """Decentralised execution: agent k uses policy pols[k] on its own view; pocket/back intents are kept until the meeting ends."""
    def __init__(self, dirs, kind, pols):
        self.dirs, self.kind, self.pols, self.G = dirs, kind, pols, goals(dirs); self.commit = [None] * len(dirs)
    def __call__(self, S, Y, t):
        n = len(self.dirs); T = [(g, 0.0) for g in self.G]
        for k in range(n):
            if behind(S, Y, self.dirs, k): T[k] = queue_spot(S, self.dirs, k, self.G); continue
            o = meeting(S, Y, self.dirs, k)
            if o is None: self.commit[k] = None; continue
            if self.commit[k] is not None and self.commit[k][1] == o: it = self.commit[k][0]
            else:
                it = int(self.pols[k](feats(S, Y, self.dirs, k, o, self.kind)[None]).argmax())
                if it in (PK, BK): self.commit[k] = (it, o)
            T[k] = target(it, S, Y, k, o, self.G[k])
        return T

# ---------- policy network and training ----------
class Pol(nn.Module):
    def __init__(self): super().__init__(); self.f = nn.Sequential(nn.Linear(NF, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, 4))
    def forward(self, x): return self.f(x)
def as_fn(net):
    def f(x):
        with torch.no_grad(): return net(torch.as_tensor(x)).numpy()
    return f

def dataset(logs, labels_per_env, fin, dirs, kind, T, beta=100.0):
    """Rows (features, intent, weight) from recorded episodes; weight = exp(-(finish - best)/beta), unfinished episodes weight exp(-T/beta)."""
    X, A, W = [], [], []; best = fin[fin >= 0].min() if (fin >= 0).any() else T
    for b, labs in enumerate(labels_per_env):
        w = np.exp(-((fin[b] if fin[b] >= 0 else 2 * T) - best) / beta)
        for t, lab in enumerate(labs[:-1] if len(labs) > T else labs):
            if t % 2: continue
            S = logs[t, b, :, 0]; Y = logs[t, b, :, 1]
            for k, l in enumerate(lab):
                if l is None: continue
                o = meeting(S, Y, dirs, k)
                if o is None: continue
                X.append(feats(S, Y, dirs, k, o, kind)); A.append(l); W.append(w)
    return np.array(X, np.float32), np.array(A, np.int64), np.array(W, np.float32)

def train(net, X, A, W, steps=2000, lr=3e-3, seed=0):
    g = torch.Generator().manual_seed(seed); opt = torch.optim.Adam(net.parameters(), lr=lr)
    X, A, W = torch.as_tensor(X), torch.as_tensor(A), torch.as_tensor(W); W = W / W.mean()
    for _ in range(steps):
        i = torch.randint(0, len(X), (512,), generator=g)
        loss = (nn.functional.cross_entropy(net(X[i]), A[i], reduction='none') * W[i]).mean(); opt.zero_grad(); loss.backward(); opt.step()
    return float(loss)

# ---------- server ----------
def fedavg(datasets, rounds=20, local=100, seed=0):
    """FedAvg: common initialisation, local steps on each team's own rows, parameter average each round."""
    torch.manual_seed(seed); glob = Pol()
    for r in range(rounds):
        sd = []
        for k, (X, A, W) in enumerate(datasets):
            net = Pol(); net.load_state_dict(glob.state_dict()); train(net, X, A, W, steps=local, seed=seed * 1000 + r * 10 + k); sd.append(net.state_dict())
        glob.load_state_dict({key: sum(s[key] for s in sd) / len(sd) for key in sd[0]})
    return glob

def probes(n, rng):
    """Synthetic meeting situations in the shared abstract view (no team data): both agents before or in the door, either direction, either door type."""
    S = rng.uniform(-2.2, 0.6, (n, 2)); Y = rng.choice([0.0, 0.0, POCKET[1], WAIT[1]], (n, 2)) + rng.normal(0, 0.03, (n, 2))
    d = rng.choice([-1.0, 1.0], n); kP = rng.integers(0, 2, n).astype(np.float32)
    X = np.stack([S[:, 0], Y[:, 0], S[:, 1], Y[:, 1], d, kP, np.ones(n)], 1).astype(np.float32)
    Xo = np.stack([S[:, 1], Y[:, 1], S[:, 0], Y[:, 0], -d, kP, np.ones(n)], 1).astype(np.float32)  # the same meeting from the other agent's view
    return X, Xo

def meet_probes(n, rng):
    """Probe meetings at the moment a habit decides (2026-12-21): both agents on the centreline, nobody yielding yet, at the start of a meeting,
    i.e. in the environment's spawn band for front agents (1.3 to 2.1 m before the door, corridor.py; public environment definition, no team data).
    Uniform probes put most of their mass where every habit says 'go' (agents past the door, already tucked in) or where the teams never were
    (both near the door centre), so the habit did not show. Band chosen after inspecting seed-0 smoke-run team policies (small data)."""
    S = rng.uniform(-2.1, -1.3, (n, 2)); Y = rng.normal(0, 0.03, (n, 2))
    d = rng.choice([-1.0, 1.0], n); kP = rng.integers(0, 2, n).astype(np.float32)
    X = np.stack([S[:, 0], Y[:, 0], S[:, 1], Y[:, 1], d, kP, np.ones(n)], 1).astype(np.float32)
    Xo = np.stack([S[:, 1], Y[:, 1], S[:, 0], Y[:, 0], -d, kP, np.ones(n)], 1).astype(np.float32)
    return X, Xo

def swap(X): X = X.copy(); X[:, 4] = -X[:, 4]; return X  # the direction relabelling (east <-> west): the convention symmetry

def joint(f, X, Xo, g):
    """A team's joint decision on each probe meeting (my intent, other's intent), after relabelling by g (0 = identity, 1 = swap)."""
    t = swap if g else (lambda z: z); return f(t(X)).argmax(1), f(t(Xo)).argmax(1)

def align_distill(team_fns, coverage, seed=0, n=20000, steps=3000, habit_probes='meet'):
    """Ours: (1) pick for every team the relabelling (identity or east-west swap) under which its joint decisions agree most with the
    reference team's, on probe meetings of door types both teams have seen (coverage); (2) distil one policy from the relabelled teams,
    each probe answered by the teams that have seen its door type. No team data reaches the server."""
    rng = np.random.default_rng(seed); X, Xo = probes(n, rng); K = len(team_fns); kind = X[:, 5].astype(int)
    ref = int(np.argmax([sum(c.values()) for c in coverage])); g = [0] * K; agree = [1.0] * K; placed = {ref}
    # Habit sign (2026-12-21): on probe meetings of the door types a team has seen, the share of meetings in which the east-bound agent is the one
    # that yields (pocket, back or wait) while the other goes. It does not depend on the door type, so teams that share no door type can still be
    # aligned: a team is relabelled when its habit sign is opposite to the reference team's.
    habit = []; HX, HXo = meet_probes(n, np.random.default_rng(seed + 7)) if habit_probes == 'meet' else (X, Xo); hkind = HX[:, 5].astype(int)
    for k, f in enumerate(team_fns):
        m = np.array([coverage[k].get(kd, 0) > 0 for kd in ('R', 'P')])[hkind]
        me, ot = f(HX[m]).argmax(1), f(HXo[m]).argmax(1); d = HX[m][:, 4]            # d = +1: the 'me' view is the east-bound agent
        yl = lambda z: np.isin(z, [PK, BK])  # a yield is pocket or back; on pocket doors the passer's 'wait' is not a yield
        east_y = np.where(d > 0, yl(me), yl(ot)); west_y = np.where(d > 0, yl(ot), yl(me)); one = east_y != west_y
        habit.append(float(east_y[one].mean()) if one.sum() > 20 else float('nan'))
    for k in range(K):
        if k != ref and not np.isnan(habit[k]) and not np.isnan(habit[ref]): g[k] = int((habit[k] > 0.5) != (habit[ref] > 0.5)); placed.add(k)
    while len(placed) < K:  # fallback for teams without a habit estimate: place against any placed team that shares a door type (chained alignment)
        best = None
        for k in range(K):
            if k in placed: continue
            for p in placed:
                m = np.array([coverage[k].get(kd, 0) > 0 and coverage[p].get(kd, 0) > 0 for kd in ('R', 'P')])[kind]
                if m.sum() < 100: continue
                rp = joint(team_fns[p], X[m], Xo[m], g[p])
                for gg in (0, 1):
                    rk = joint(team_fns[k], X[m], Xo[m], gg); a = float(((rk[0] == rp[0]) & (rk[1] == rp[1])).mean())
                    if best is None or a > best[0]: best = (a, k, gg)
        if best is None: k = next(k for k in range(K) if k not in placed); placed.add(k); agree[k] = float('nan'); continue
        a, k, gg = best; g[k] = gg; agree[k] = a; placed.add(k)
    # distillation targets: average of relabelled team probabilities, weighted by coverage of the probe's door type
    P = np.zeros((n, 4)); Wt = np.zeros(n)
    for k, f in enumerate(team_fns):
        w = np.array([coverage[k].get('R', 0), coverage[k].get('P', 0)], np.float32)[kind]
        z = f(swap(X) if g[k] else X); p = np.exp(z - z.max(1, keepdims=True)); p /= p.sum(1, keepdims=True); P += w[:, None] * p; Wt += w
    P /= np.maximum(Wt, 1e-9)[:, None]; keep = Wt > 0
    torch.manual_seed(seed); net = Pol(); opt = torch.optim.Adam(net.parameters(), lr=3e-3); Xt = torch.as_tensor(X[keep]); Pt = torch.as_tensor(P[keep], dtype=torch.float32)
    for _ in range(steps):
        i = torch.randint(0, len(Xt), (512,)); loss = -(Pt[i] * torch.log_softmax(net(Xt[i]), 1)).sum(1).mean(); opt.zero_grad(); loss.backward(); opt.step()
    # pairwise agreement after relabelling, as a diagnostic, for teams that share a door type with the reference
    for k in range(K):
        if k == ref: continue
        m = np.array([coverage[k].get(kd, 0) > 0 and coverage[ref].get(kd, 0) > 0 for kd in ('R', 'P')])[kind]
        if m.sum() >= 100:
            rp = joint(team_fns[ref], X[m], Xo[m], g[ref]); rk = joint(team_fns[k], X[m], Xo[m], g[k]); agree[k] = float(((rk[0] == rp[0]) & (rk[1] == rp[1])).mean())
        else: agree[k] = float('nan')
    return net, dict(relabel=g, agreement=agree, reference=ref, habit=habit)

def distill_noalign(team_fns, coverage, seed=0):
    """Ablation: the same distillation without the relabelling step."""
    rng = np.random.default_rng(seed); X, _ = probes(20000, rng); kind = X[:, 5].astype(int); P = np.zeros((len(X), 4)); Wt = np.zeros(len(X))
    for k, f in enumerate(team_fns):
        w = np.array([coverage[k].get('R', 0), coverage[k].get('P', 0)], np.float32)[kind]; z = f(X); p = np.exp(z - z.max(1, keepdims=True)); p /= p.sum(1, keepdims=True); P += w[:, None] * p; Wt += w
    P /= np.maximum(Wt, 1e-9)[:, None]; keep = Wt > 0; torch.manual_seed(seed); net = Pol(); opt = torch.optim.Adam(net.parameters(), lr=3e-3)
    Xt = torch.as_tensor(X[keep]); Pt = torch.as_tensor(P[keep], dtype=torch.float32)
    for _ in range(3000):
        i = torch.randint(0, len(Xt), (512,)); loss = -(Pt[i] * torch.log_softmax(net(Xt[i]), 1)).sum(1).mean(); opt.zero_grad(); loss.backward(); opt.step()
    return net
