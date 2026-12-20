import numpy as np, torch, vmas
from .corridor import Corridor
from .team import goals, act

def make(kind, bodies, dirs, B, seed):
    g = torch.Generator().manual_seed(seed)
    return vmas.make_env(scenario=Corridor(), num_envs=B, device='cpu', continuous_actions=True, seed=seed,
                         kind=kind, bodies=bodies, dirs=dirs, gen=g)

PASS_WIN = 0.8  # an agent beside the centreline holds still while an opposing agent on the centreline is within this distance along the corridor
GAP = 0.35  # following distance between same-direction teammates (agent diameter 0.2)

def follow(S, Y, tg, dirs):
    """Shared car-following rule (every arm): an agent does not drive its target s past (teammate ahead in its own direction) - GAP when that teammate
    is within 0.5 ahead and laterally within 0.2 (fix of 2026-12-21: queued agents released after the opposing agent passed tailgated and pushed the leader)."""
    tg = tg.copy(); n = len(dirs)
    for k in range(n):
        for i in range(n):
            if i == k or dirs[i] != dirs[k]: continue
            close = (S[:, i] > S[:, k]) & (S[:, i] - S[:, k] < 0.5) & (np.abs(Y[:, i] - Y[:, k]) < 0.2) & (tg[:, k, 0] > S[:, k])
            tg[:, k, 0] = np.where(close, np.minimum(tg[:, k, 0], S[:, i] - GAP), tg[:, k, 0])
    return tg

def clear_passing(S, Y, tg, dirs, G):
    """Shared rule (every arm): an agent standing beside the centreline (|y| > 0.15) does not move towards the centre or advance while an opposing
    agent on the centreline (|y| < 0.15) is within 0.45 of it along the corridor. It may still move away from the centre (to a holding spot or pocket).
    Fix of 2026-12-21: a released queued agent or a returning yielder cut back to the centreline into the side of the agent still passing it."""
    tg = tg.copy(); n = len(dirs); X = S * np.array(dirs)[None]
    for k in range(n):
        beside = np.abs(Y[:, k]) > 0.15
        for i in range(n):
            if dirs[i] == dirs[k]: continue
            passing = beside & (np.abs(Y[:, i]) < 0.15) & (np.abs(X[:, i] - X[:, k]) < PASS_WIN) & (S[:, i] < G[i] - 0.15)  # a finished opposing agent at its goal does not block
            towards = (np.abs(tg[:, k, 1]) < np.abs(Y[:, k]) - 0.02) | (tg[:, k, 0] > S[:, k] + 0.02)
            frz = passing & towards
            tg[:, k, 0] = np.where(frz, S[:, k], tg[:, k, 0]); tg[:, k, 1] = np.where(frz, Y[:, k], tg[:, k, 1])
    return tg

def route(S, Y, tg):
    """Door-mouth waypoints: an agent outside the door that must go through it first lines up with the opening; an agent inside the door that must leave sideways first steps out along the centreline."""
    from .corridor import D
    tg = tg.copy(); ts, ty = tg[..., 0], tg[..., 1]
    enter = (S < -D - 0.02) & (ts > -D) & (np.abs(Y) > 0.05)
    tg[..., 0] = np.where(enter, np.where(S < -D - 0.25, -D - 0.2, -D + 0.1), ts); tg[..., 1] = np.where(enter, 0.0, ty)
    leave = (~enter) & (S > -D - 0.02) & (S < D) & (ts < -D) & (np.abs(ty) > 0.05) & (np.abs(Y) < 0.1)
    tg[..., 0] = np.where(leave, -D - 0.25, tg[..., 0]); tg[..., 1] = np.where(leave, 0.0, tg[..., 1])
    from .corridor import DW
    outpk = (Y > 0.08) & (np.abs(S) < 0.2) & (tg[..., 1] < DW)  # leaving the side pocket: straight down to the centreline first
    tg[..., 0] = np.where(outpk, S, tg[..., 0]); tg[..., 1] = np.where(outpk, 0.0, tg[..., 1])
    return tg

def rollout(kind, bodies, dirs, make_decider, B=100, T=600, seed=0, noise=0.0, return_decs=False):
    """Runs B episodes in parallel. make_decider(b, rng) -> stateful decider for env b. Returns channel log (T+1, B, n, 2), finish step per env (-1 if not),
    and a contact record per env (before the finish step): max_overlap = deepest agent-agent penetration (2R - distance, metres),
    contact_steps = number of steps with any two agents closer than 2R + 0.01, push = total backward motion along an agent's own direction while in contact."""
    from .corridor import R as RAD
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    env = make(kind, bodies, dirs, B, seed); env.reset()
    n = len(dirs); dirs_a = np.array(dirs); G = goals(dirs)
    decs = [make_decider(b, np.random.default_rng(seed * 100003 + b)) for b in range(B)]
    log = np.zeros((T + 1, B, n, 2), np.float32); fin = np.full(B, -1)
    con = dict(max_overlap=np.zeros(B), contact_steps=np.zeros(B, int), push=np.zeros(B)); Sprev = None; cprev = np.zeros((B, n), bool)
    for t in range(T + 1):
        P = np.stack([a.state.pos.numpy() for a in env.agents], 1)  # B, n, 2
        S = P[:, :, 0] * dirs_a[None]; Y = P[:, :, 1]
        log[t, :, :, 0] = S; log[t, :, :, 1] = Y
        dd = np.linalg.norm(P[:, :, None] - P[:, None], axis=-1); dd[:, np.arange(n), np.arange(n)] = np.inf
        live = fin < 0; ov = np.clip(2 * RAD - dd, 0, None).max(2)  # B, n: deepest penetration of each agent
        cnow = dd.min(2) < 2 * RAD + 0.01
        con['max_overlap'] = np.where(live, np.maximum(con['max_overlap'], ov.max(1)), con['max_overlap'])
        con['contact_steps'] += live & cnow.any(1)
        if Sprev is not None: con['push'] += np.where(live, (np.clip(Sprev - S, 0, None) * (cnow | cprev)).sum(1), 0.0)
        Sprev, cprev = S, cnow
        done = (S >= G[None] - 0.15).all(1); fin[(fin < 0) & done] = t
        if t == T: break
        tg = np.zeros((B, n, 2), np.float32)
        for b in range(B):
            tg[b] = [(g, 0.0) for g in G] if fin[b] >= 0 else decs[b](S[b], Y[b], t)
        tg = clear_passing(S, Y, follow(S, Y, route(S, Y, tg), dirs), dirs, G)
        acts = [act(a, dirs[k], tg[:, k], noise, rng) for k, a in enumerate(env.agents)]
        env.step(acts)
    return (log, fin, decs, con) if return_decs else (log, fin, con)
