# Team-level deciders and body controllers. A decider maps the team's channel (s, y per agent) to a target (s, y) per agent.
# Channel: s = progress along the agent's own travel direction (s = dir * x), y = world y (the pocket is at y > 0).
import math, numpy as np, torch
from .corridor import D, R, POCKET, VMAX

PASS_S = D + R + 0.05          # an agent with s above this has cleared the door
WAIT = (-D - 0.35, -0.27)      # holding spot before the door, beside the centreline

def goals(dirs):
    seen = {1: 0, -1: 0}; out = []
    for d in dirs: out.append(2.2 - 0.45 * seen[d]); seen[d] += 1
    return np.array(out)

def active_pair(S, dirs):
    """Nearest unpassed eastbound and westbound agents; None if no opposing pair. Returns (i, j) sorted by s descending (role 0 first)."""
    best = {}
    for k, d in enumerate(dirs):
        if S[k] < PASS_S and (d not in best or S[k] > S[best[d]]): best[d] = k
    if 1 not in best or -1 not in best: return None
    i, j = best[1], best[-1]
    return (i, j) if (S[i], -i) >= (S[j], -j) else (j, i)

def queue_spot(S, dirs, k, G):
    """Holding target of a queued agent k: the holding spot WAIT moved 0.5 m back per same-direction unpassed agent ahead of it, so a yielder
    backing out to WAIT and the agents queued behind it never share a spot (fix of 2026-12-21; before it every queued agent was sent to WAIT itself)."""
    rank = sum(1 for i, d in enumerate(dirs) if i != k and d == dirs[k] and S[i] < PASS_S and S[i] > S[k])
    spot = WAIT[0] - 0.5 * rank
    return (min(G[k], spot), WAIT[1]) if S[k] < spot + 0.05 else (S[k], WAIT[1])

def hold_others(T, S, dirs, pair, G):
    """Coordinated arms: unpassed agents outside the active pair wait before the door (the same queue rule in every coordinated arm)."""
    for k in range(len(dirs)):
        if k in pair or S[k] >= PASS_S: continue
        T[k] = queue_spot(S, dirs, k, G)
    return T

class Naive:
    name = 'naive'
    def __init__(self, dirs, kind, rng): self.G = goals(dirs)
    def __call__(self, S, Y, t): return [(g, 0.0) for g in self.G]

class Backoff:
    """Independent agents on the route (what a per-agent map gives): each heads for its goal; when stuck for 20 steps it retreats, with probability one half, for a random 20 to 60 steps."""
    name = 'backoff'
    def __init__(self, dirs, kind, rng):
        self.G = goals(dirs); self.rng = rng; n = len(dirs)
        self.hist = [[] for _ in range(n)]; self.until = np.zeros(n, int); self.tgt = [None] * n
    def __call__(self, S, Y, t):
        out = []
        for k, g in enumerate(self.G):
            h = self.hist[k]; h.append(S[k])
            if t < self.until[k]: out.append(self.tgt[k]); continue
            if len(h) > 20 and h[-1] - h[-21] < 0.05 and S[k] < g - 0.15 and self.rng.random() < 0.5:
                self.until[k] = t + self.rng.integers(20, 61); self.tgt[k] = (S[k] - 0.8, self.rng.choice([-0.27, 0.27])); self.hist[k] = []
                out.append(self.tgt[k]); continue
            out.append((g, 0.0))
        return out

class Convention:
    """Hand-coded per-type convention (the oracle). P: the pair member nearer the door centre steps into the pocket unless it has already passed it.
    R: the pair member further from the door backs out to the holding spot. Optional: random yielder/mode/trigger and noise (behaviour data)."""
    name = 'oracle'
    def __init__(self, dirs, kind, rng, random_choice=False):
        self.dirs, self.kind, self.rng, self.G = dirs, kind, rng, goals(dirs)
        self.rand = random_choice; self.mode = None
        if random_choice:
            self.yrole = int(rng.integers(2)); self.trigger = rng.uniform(0.6, 2.0)
            self.ymode = 'pocket' if (kind == 'P' and rng.random() < 0.7) else 'back'; self.back = (-D - 0.3 - rng.uniform(0, 0.4), rng.choice([-0.27, 0.27]))
        self.yielder = None
    def __call__(self, S, Y, t):
        T = [(g, 0.0) for g in self.G]; pair = active_pair(S, self.dirs)
        if pair is None: self.yielder = None; return T
        T = hold_others(T, S, self.dirs, pair, self.G); a, b = pair
        if not self.rand:
            if self.yielder is None or self.yielder not in pair:  # choose once per meeting, then keep the choice (no flip-flop when the two are level)
                if self.kind == 'P': self.yielder, self.mode = (a, 'pocket') if S[a] < 0.1 else (b, 'back')
                else: self.yielder, self.mode = b, 'back'
            y = self.yielder; other = b if y == a else a; mode = self.mode; back = WAIT
        else:
            gap = abs(self.dirs[a] * S[a] + self.dirs[b] * S[b])  # |x_a - x_b|
            if self.yielder is None and gap < self.trigger: self.yielder = pair[self.yrole]
            if self.yielder is None or self.yielder not in pair: return T
            y = self.yielder; other = b if y == a else a; mode = self.ymode; back = self.back
        if mode == 'pocket':
            if S[other] < 0.25:
                T[y] = (POCKET[0] * self.dirs[y], POCKET[1])
                if Y[y] < POCKET[1] - 0.08 and S[other] < -0.15: T[other] = (min(S[other], -D - 0.2), 0.0)  # the passer waits at the door mouth until the yielder is tucked in
        else:
            T[y] = back
        return T

# ---------- body controllers ----------
def wrap(a): return (a + math.pi) % (2 * math.pi) - math.pi

def act(agent, dirn, target_sy, noise=0.0, rng=None):
    """target_sy: (B, 2) array of (s, y) for this agent -> action tensor."""
    tgt = torch.tensor(np.stack([dirn * target_sy[:, 0], target_sy[:, 1]], 1), dtype=torch.float32)
    pos = agent.state.pos; d = tgt - pos; dist = torch.linalg.vector_norm(d, dim=1)
    if agent.body == 'holo':
        v = d * 2.0; n = torch.linalg.vector_norm(v, dim=1, keepdim=True).clamp(min=1e-6); v = v * torch.clamp(VMAX / n, max=1.0)
        v[dist < 0.03] = 0
        if noise: v = v + torch.tensor(rng.normal(0, noise, v.shape), dtype=torch.float32)
        return v
    th = agent.state.rot[:, 0]; e = torch.atan2(d[:, 1], d[:, 0]) - th; e = (e + math.pi) % (2 * math.pi) - math.pi
    speed = torch.clamp(1.5 * dist, max=VMAX)
    rev = (torch.cos(e) < 0) & (dist < 0.9)
    er = (e + math.pi + math.pi) % (2 * math.pi) - math.pi  # heading error if driving backwards
    w = torch.where(rev, 3 * er, 3 * e).clamp(-2, 2)
    v = torch.where(rev, -speed * torch.cos(er).clamp(min=0) ** 2 * (er.abs() < 0.5), speed * torch.cos(e).clamp(min=0) ** 2 * (e.abs() < 0.5))  # turn in place first when facing well away
    v[dist < 0.03] = 0; w[dist < 0.03] = 0
    u = torch.stack([v, w], 1)
    if noise: u = u + torch.tensor(rng.normal(0, noise, u.shape), dtype=torch.float32) * torch.tensor([1.0, 3.0])
    return u
