# Private grounding of an abstract node (scene): hand target for an object-channel subgoal.
# The shared abstract world model lives in the object channel (7-d; the fleet merges it). The controller that works on scene
# is the hand-channel low actor (effector xyz + objects, 10-d): it must be told where the hand goes. Each agent learns from its
# own data a grounder h_j(s, c_obj*) -> hand xyz: the hand position at the first state (within max_steps) whose object channel
# has moved more than eps from the current one (an "event"; pairs without an event are not used). At eval the planner gives the
# next object-channel node c*, the grounder supplies hand* = h_j(s, c*), and the low actor gets the 10-d subgoal [hand*, c*].
# Nothing about the grounder is shared: it is the agent's private map from "what should change" to "where my hand goes".
import numpy as np, jax, jax.numpy as jnp, optax

HAND = [12, 13, 14]
def init(key, din, dout, hidden=(256, 256)):
    ps = []; d = din
    for h in list(hidden) + [dout]:
        key, k = jax.random.split(key); ps.append((jax.random.normal(k, (d, h)) * np.sqrt(2.0 / d), jnp.zeros(h))); d = h
    return ps
def forward(ps, x):
    for W, b in ps[:-1]: x = jax.nn.gelu(x @ W + b)
    W, b = ps[-1]; return x @ W + b

def event_pairs(obs_runs, chan_obj, eps, max_steps):
    """(s_t, c_obj(s_t'), hand(s_t')) for every step t of every run with an event t' within max_steps."""
    S, C, H = [], [], []
    for o in obs_runs:
        c = chan_obj(o); n = len(o); t = np.arange(n); evt = np.full(n, -1)
        for k in range(1, max_steps + 1):
            idx = np.minimum(t + k, n - 1); moved = (np.linalg.norm(c[idx] - c, axis=1) > eps) & (evt < 0) & (idx > t); evt[moved] = idx[moved]
        ok = evt >= 0; S.append(o[ok]); C.append(c[evt[ok]]); H.append(o[evt[ok]][:, HAND])
    return np.concatenate(S).astype(np.float32), np.concatenate(C).astype(np.float32), np.concatenate(H).astype(np.float32)

def train(S, C, H, seed=0, steps=3000, batch=1024, lr=1e-3, hidden=(256, 256)):
    """Residual regression: hand* = hand(s) + f(s, c* - c_obj(s), c*). Returns params as numpy arrays and the final MSE."""
    mu, sd = S.mean(0), S.std(0) + 1e-3; cm, cs = C.mean(0), C.std(0) + 1e-3
    def feats(s, c): return jnp.concatenate([(s - mu) / sd, (c - cm) / cs], -1)
    ps = init(jax.random.PRNGKey(seed), S.shape[1] + C.shape[1], 3, hidden); opt = optax.adam(lr); st = opt.init(ps)
    def loss(ps, s, c, h): return jnp.mean((s[:, HAND] + forward(ps, feats(s, c)) - h) ** 2)
    @jax.jit
    def step(ps, st, s, c, h):
        l, g = jax.value_and_grad(loss)(ps, s, c, h); u, st = opt.update(g, st, ps); return optax.apply_updates(ps, u), st, l
    rng = np.random.default_rng(seed); l = None
    for i in range(steps):
        k = rng.integers(0, len(S), batch); ps, st, l = step(ps, st, S[k], C[k], H[k])
    return dict(ps=[(np.asarray(W), np.asarray(b)) for W, b in ps], mu=mu, sd=sd, cm=cm, cs=cs), float(l)

def grounder(P):
    """numpy callable (s, c*) -> hand* (3,)."""
    ps = P['ps']
    def h(s, c):
        x = np.concatenate([(np.asarray(s, np.float32) - P['mu']) / P['sd'], (np.asarray(c, np.float32) - P['cm']) / P['cs']])
        for W, b in ps[:-1]: x = jax.nn.gelu(x @ W + b)
        W, b = ps[-1]; return np.asarray(s, np.float32)[HAND] + np.asarray(x @ W + b)
    return h

def save(P, f): np.savez(f, **{f'W{i}': W for i, (W, _) in enumerate(P['ps'])}, **{f'b{i}': b for i, (_, b) in enumerate(P['ps'])}, mu=P['mu'], sd=P['sd'], cm=P['cm'], cs=P['cs'], n=len(P['ps']))
def load(f):
    z = np.load(f); n = int(z['n']); return dict(ps=[(z[f'W{i}'], z[f'b{i}']) for i in range(n)], mu=z['mu'], sd=z['sd'], cm=z['cm'], cs=z['cs'])
