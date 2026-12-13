import numpy as np
import os
L, H, HID = 96, 24, int(os.environ.get("HID", "128"))
SIZES = [('A', (L, H)), ('W1', (L, HID)), ('b1', (HID,)), ('W2', (HID, H)), ('b2', (H,))]
OFF = {}; o = 0
for n, s in SIZES:
    k = int(np.prod(s)); OFF[n] = (o, o + k, s); o += k
NP = o
ARL, ARH = np.arange(L), np.arange(H)

def init(rng):
    p = np.zeros(NP, np.float32)
    a, b, s = OFF['W1']; p[a:b] = (rng.standard_normal(b - a) * np.sqrt(2.0 / L)).astype(np.float32)
    return p

def view(p, n):
    a, b, s = OFF[n]; return p[a:b].reshape(s)

class Client:
    def __init__(self, series, name, group=''):
        T = len(series); a = int(T * .7); b = int(T * .8)
        mu = series[:a].mean(); sd = series[:a].std() + 1e-6
        self.z = np.clip((series - mu) / sd, -10, 10).astype(np.float32)
        self.name = name; self.group = group
        self.tr = np.arange(0, a - L - H + 1)
        self.va = np.arange(a - L, b - L - H + 1, 4)
        self.te = np.arange(b - L, T - L - H + 1, 4)
    def batch(self, idx):
        X = self.z[idx[:, None] + ARL]; Y = self.z[idx[:, None] + L + ARH]
        last = X[:, -1:]
        return X - last, Y - last

def forward(p, X):
    Hd = np.maximum(X @ view(p, 'W1') + view(p, 'b1'), 0)
    return X @ view(p, 'A') + Hd @ view(p, 'W2') + view(p, 'b2'), Hd

def grad(p, X, Y):
    P, Hd = forward(p, X)
    G = 2 * (P - Y) / (X.shape[0] * H)
    g = np.empty(NP, np.float32)
    a, b, _ = OFF['A']; g[a:b] = (X.T @ G).ravel()
    a, b, _ = OFF['W2']; g[a:b] = (Hd.T @ G).ravel()
    a, b, _ = OFF['b2']; g[a:b] = G.sum(0)
    dH = (G @ view(p, 'W2').T) * (Hd > 0)
    a, b, _ = OFF['W1']; g[a:b] = (X.T @ dH).ravel()
    a, b, _ = OFF['b1']; g[a:b] = dH.sum(0)
    n = np.linalg.norm(g)
    if n > 5: g *= 5 / n
    return g

def mse(p, c, which='te'):
    X, Y = c.batch(getattr(c, which))
    P, _ = forward(p, X)
    return float(((P - Y) ** 2).mean())

def local_train(p, c, steps, lr, rng, bs=64):
    p = p.copy()
    for _ in range(steps):
        X, Y = c.batch(rng.choice(c.tr, bs))
        p -= lr * grad(p, X, Y)
    return p

def fedavg(p, clients, rounds, rng, m=20, E=10, lr=0.02):
    for r in range(rounds):
        sel = rng.choice(len(clients), min(m, len(clients)), replace=False)
        p = np.mean([local_train(p, clients[i], E, lr, rng) for i in sel], axis=0)
    return p

def pooled(p, clients, steps, rng, lr=0.02, nc=8, per=64):
    p = p.copy()
    for _ in range(steps):
        sel = rng.choice(len(clients), nc, replace=False)
        XY = [clients[i].batch(rng.choice(clients[i].tr, per)) for i in sel]
        p -= lr * grad(p, np.concatenate([a for a, _ in XY]), np.concatenate([b for _, b in XY]))
    return p

def evalall(p, clients, which='te'):
    return np.array([mse(p, c, which) for c in clients])

def load(path, group, maxzero=0.2, limit=None, rng=None):
    a = np.load(path)
    tr = a[:int(len(a) * .7)]
    ok = np.where((tr == 0).mean(0) <= maxzero)[0]
    if limit and len(ok) > limit: ok = np.sort(rng.choice(ok, limit, replace=False))
    return [Client(a[:, j], f'{group}{j}', group) for j in ok]
