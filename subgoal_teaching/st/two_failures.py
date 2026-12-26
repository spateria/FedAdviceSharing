"""Two ways to fail (2026-12-25). Offline test, CPU, no new episodes.
Claim A: a centralised value read greedily fails at a DEAD END (a local minimum of the value that is not the goal).
Claim B: the value map cannot have dead ends (its distances are a min-plus closure); it fails when its route uses a FALSE EDGE, a cheap edge the controller cannot execute.
Definitions, fixed before any route was looked at (25 Dec 14:40):
  geodesic      shortest path inside the free cells, on a 0.5 unit grid with 8 neighbours.
  false edge    geodesic > 2 x straight distance AND geodesic - straight distance > 4 units (one maze cell): the straight move the controller is handed ends behind a wall.
  route         the server's shortest path from the start (cheapest of the nodes within 2 units of it, hop included) to the task goal.
  prediction B  a (fleet, seed, task) fails (fleet success < 0.5) if and only if its route has at least one false edge.
  test A        failed centralised episodes end inside a dead-end cell (within its half diagonal) listed in the JSON of the run; baseline: the share of free cells, goal excluded, that are listed dead ends.
FIRST RESULT (25 Dec 14:40): prediction B under the detour definition FAILED. On the first 43 routes it finds no false edge, yet mixed raw seed 2 fails tasks 1, 2 and 5.
Cause seen on that seed: each failed route holds one edge from the gap-filling network that is 12 to 15 units long, against a controller reach of 2.6.
SECOND DEFINITION, chosen on those 43 routes (point 0-2, ant 0-2, mixed raw 0 and 2, mixed scaled 0; failures >= 4.8 x reach, successes <= 3.5 x) and frozen here before the
others were dumped or read:
  impossible edge   straight length > 4 x the controllers' mean reach.
  prediction B2     a (fleet, seed, task) fails (success < 0.5) if and only if its route has an impossible edge.
  held-out          ant stitch 0-2, humanoid stitch 0-2, mixed raw 1, mixed scaled 1 and 2.
Usage: python3 -I two_failures.py    writes results/vstitch/two_failures.json"""
import json, os, glob, sys, numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
H = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(H, '..', 'results'); V = os.path.join(R, 'vstitch')
L = json.load(open(os.path.join(H, 'maze_cells.json')))['pointmaze-medium-navigate-v0']; U = L['unit']
CX = np.array([xy for i, j, w, xy in L['cells']], float); CW = np.array([bool(w) for i, j, w, xy in L['cells']])
h = 0.5; lo = CX.min(0) - U / 2 + h / 2; n = np.round((CX.max(0) + U / 2 - lo) / h).astype(int) + 1
gx, gy = np.meshgrid(np.arange(n[0]), np.arange(n[1]), indexing='ij'); GP = np.stack([gx.ravel(), gy.ravel()], 1) * h + lo
free = ~CW[((GP[:, None] - CX[None]) ** 2).sum(-1).argmin(1)]; F = free.reshape(n); r, c, w = [], [], []
for a, b in ((1, 0), (0, 1), (1, 1), (1, -1)):
    I = np.argwhere(F); J = I + [a, b]; ok = (J >= 0).all(1) & (J < n).all(1); I, J = I[ok], J[ok]; ok = F[J[:, 0], J[:, 1]]
    if a and b: ok &= F[I[:, 0] + a, I[:, 1]] & F[I[:, 0], I[:, 1] + b]
    I, J = I[ok], J[ok]; r += (I[:, 0] * n[1] + I[:, 1]).tolist(); c += (J[:, 0] * n[1] + J[:, 1]).tolist(); w += [h * np.hypot(a, b)] * len(I)
G = coo_matrix((w, (r, c)), shape=(len(GP), len(GP))).tocsr(); fidx = np.flatnonzero(free); GEO = {}
snap = lambda p: int(fidx[((GP[fidx] - np.asarray(p)[None]) ** 2).sum(1).argmin()])
def geo(a, b):
    i, j = snap(a), snap(b)
    if i not in GEO: GEO[i] = dijkstra(G, directed=False, indices=i)
    return max(float(GEO[i][j]), float(np.linalg.norm(np.asarray(a) - np.asarray(b))))
def false_edge(a, b): s = float(np.linalg.norm(np.asarray(a) - np.asarray(b))); g = geo(a, b); return g > 2 * s and g - s > U
def route_points(z, t): return route(z, t, True)
def route(z, t, points=False):
    NP, W = z['NP'].astype(float), z['WVM'].copy(); m = len(NP); g, s0 = z[f'goal_{t}'].astype(float), z[f'start_{t}'].astype(float); cut = float(z['cutoff'])
    D_ = np.linalg.norm(NP[:, None] - NP[None], axis=-1); dmax = D_[np.isfinite(z['WNN'])].max()
    dg = z[f'dg_table_{t}'].copy(); gp = ~np.isfinite(dg); fill = z[f'dg_net_{t}'].copy(); fill[(fill < 1) | (np.linalg.norm(NP - g, axis=1) > dmax)] = np.inf; dg[gp] = fill[gp]; dg[dg > cut] = np.inf
    M = np.full((m + 1, m + 1), np.inf); M[:m, :m] = W; M[:m, -1] = dg; M[~np.isfinite(M)] = 0
    D, P = dijkstra(M.T, directed=True, indices=m, return_predecessors=True); near = np.flatnonzero((np.linalg.norm(NP - s0, axis=1) <= 2.0) & np.isfinite(D[:m]))
    # dead ends of the composed distance: a finite node whose every out-edge leads to a node at least as far (must be none)
    MM = np.where(M > 0, M, np.inf); nxt = np.min(np.where(np.isfinite(MM), D[None, :], np.inf), 1)[:m]; fin = np.isfinite(D[:m]); dead = int((fin & (nxt >= D[:m])).sum())
    if len(near) == 0: return None
    k = int(near[D[near].argmin()]); path = [k]
    while P[path[-1]] >= 0 and P[path[-1]] != m: path.append(int(P[path[-1]]))
    pts = [NP[i] for i in path] + [g]
    if points: return [s0] + pts
    kind = ['table' if np.isfinite(z['WNN'][a, b]) else 'network' for a, b in zip(path[:-1], path[1:])] + ['table' if np.isfinite(z[f'dg_table_{t}'][path[-1]]) else 'network']
    fe = [dict(a=a.round(1).tolist(), b=b.round(1).tolist(), straight=round(float(np.linalg.norm(a - b)), 1), geodesic=round(geo(a, b), 1), kind=q) for a, b, q in zip(pts[:-1], pts[1:], kind) if false_edge(a, b)]
    rc = float(np.mean(z['reach'])); ln = [float(np.linalg.norm(a - b)) / rc for a, b in zip(pts[:-1], pts[1:])]
    le = [dict(a=a.round(1).tolist(), b=b.round(1).tolist(), reaches=round(x, 1), kind=q) for a, b, x, q in zip(pts[:-1], pts[1:], ln, kind) if x > LONG]
    return dict(longest=max(ln), long_edges=le, cost=float(D[k]), edges=len(pts) - 1, route_geodesic=sum(geo(a, b) for a, b in zip(pts[:-1], pts[1:])), true_geodesic=geo(s0, g), false_edges=fe, dead_ends_of_composed_cost=dead)
LONG = 4.0; SEEN = {('point', 0), ('point', 1), ('point', 2), ('ant', 0), ('ant', 1), ('ant', 2), ('mixed raw', 0), ('mixed raw', 2), ('mixed scaled', 0)}
FLEETS = [('point', 'point_ro_vmap_s{}', 'vstitch_ro_vmap_s{}'), ('ant', 'ant_e50_vmap_s{}', 'vstitch_ant_e50_vmap_s{}'), ('ant stitch', 'antstitch_e50_vmap_s{}', 'vstitch_antstitch_e50_vmap_s{}'), ('humanoid stitch', 'humstitch_e50_vmap_s{}', 'vstitch_humstitch_e50_vmap_s{}'),
          ('mixed raw', 'mixed_vmap_s{}', 'vstitch_mixed_e50_vmap_s{}'), ('mixed scaled', 'mixed_vmaps_s{}', 'vstitch_mixed_e50_vmap_scaled_s{}')]
if __name__ == '__main__':
    rows = []; out = dict(definitions=__doc__)
    for name, d, j in FLEETS:
        for s in range(3):
            f = os.path.join(R, 'vmap_dumps', d.format(s) + '.npz'); q = os.path.join(V, j.format(s) + '.json')
            if not os.path.exists(f): print('no dump', name, s); continue
            z = np.load(f); pt = np.mean(json.load(open(q))['control']['vmap']['per_task'], 0) if os.path.exists(q) else [None] * 5
            for t in range(1, 6):
                o = route(z, t); 
                if o is None: print('no route', name, s, t); continue
                rows.append(dict(fleet=name, seed=s, task=t, success=None if pt[t - 1] is None else float(pt[t - 1]), **o))
                print(f"{name:16s} s{s} t{t} success {'--' if pt[t-1] is None else format(pt[t-1], '.2f')} | false edges {len(o['false_edges'])} | route {o['edges']} edges, geodesic {o['route_geodesic']:.0f} vs true {o['true_geodesic']:.0f} | dead ends {o['dead_ends_of_composed_cost']}", [(e['a'], e['b'], e['geodesic'], e['kind']) for e in o['false_edges']][:2])
    for split, sel in (('seen', True), ('held-out', False)):
        kk = [r for r in rows if r['success'] is not None and ((r['fleet'], r['seed']) in SEEN) == sel]; c2 = {a: {b: sum(1 for r in kk if bool(r['long_edges']) == (a == 'impossible edge') and (r['success'] < .5) == (b == 'fail')) for b in ('fail', 'succeed')} for a in ('impossible edge', 'clean route')}
        out[f'B2_{split}'] = c2; print(f'B2 {split}:', c2)
        if not sel: [print(f"  {r['fleet']:16s} s{r['seed']} t{r['task']} success {r['success']:.2f} longest edge {r['longest']:.1f} x reach {'IMPOSSIBLE ' + r['long_edges'][0]['kind'] if r['long_edges'] else ''}") for r in kk]
    k = [r for r in rows if r['success'] is not None]; tab = {a: {b: sum(1 for r in k if (len(r['false_edges']) > 0) == (a == 'false edge') and (r['success'] < 0.5) == (b == 'fail')) for b in ('fail', 'succeed')} for a in ('false edge', 'clean route')}
    out.update(rows=rows, contingency=tab); print('value map, routes against outcomes:', tab)
    from scipy.stats import fisher_exact
    if len(k): out['fisher_p'] = float(fisher_exact([[tab['false edge']['fail'], tab['false edge']['succeed']], [tab['clean route']['fail'], tab['clean route']['succeed']]])[1]); print('fisher p', out['fisher_p'])
    # test A: centralised value, failed episodes against listed dead-end cells
    A = []; FC = CX[~CW]
    for f in sorted(glob.glob(os.path.join(V, 'vstitch_ant_e50_vcentral_s*.json')) + glob.glob(os.path.join(V, 'vstitch_antstitch_e50_vcentral_s*.json'))):
        d = json.load(open(f)); de = d.get('dead_ends', {}).get('vcentral')
        if not de: continue
        for x in de:
            C = np.array(x['cells'], float).reshape(-1, 2); ep = [e for e in d['control']['vcentral']['episodes'] if e['task'] == x['task']]; bad = [e for e in ep if not e['success']]
            g = np.array(ep[0]['goal']); far = FC[np.linalg.norm(FC - g, axis=1) > U]
            near = lambda X: (np.linalg.norm(np.asarray(X, float)[:, None] - C[None], axis=-1).min(1) <= U / 2 * np.sqrt(2)) if len(C) else np.zeros(len(X), bool)
            A.append(dict(run=os.path.basename(f), task=x['task'], success=float(np.mean([e['success'] for e in ep])), n_fail=len(bad), fail_in_dead_end=int(near([e['end'] for e in bad]).sum()) if bad else 0, base=float(near(far).mean()), start_in_dead_end=bool(near([ep[0]['start']])[0])))
    nf = sum(a['n_fail'] for a in A); out['centralised'] = dict(rows=A, failed_episodes=nf, in_dead_end_cell=sum(a['fail_in_dead_end'] for a in A) / max(nf, 1), chance=float(np.average([a['base'] for a in A], weights=[a['n_fail'] + 1e-9 for a in A])) if A else None)
    print('centralised: failed episodes', nf, 'ending in a dead-end cell', out['centralised']['in_dead_end_cell'], 'chance', out['centralised']['chance'])
    for lab, sel in (('start is a dead end', True), ('start is not', False)): v = [a['success'] for a in A if a['start_in_dead_end'] == sel]; print(' ', lab, len(v), 'task-seed pairs, mean success', round(float(np.mean(v)), 3) if v else None)
    json.dump(out, open(os.path.join(V, 'two_failures.json'), 'w'), indent=1)
