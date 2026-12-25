# Subgoal-graph mechanism, evaluated on the saved "alone" agents of a region run (their low actor and value need no retraining).
# Arms per agent j (own low actor always): own_high = its own trained high actor (reference, same as the alone eval);
#   graph_local = planner on the graph built from agent j's own quadrant only (ablation: no sharing);
#   graph_merged = planner on the server-merged graph of all agents (the mechanism).
#   graph_samebody = planner on the merged graph of the agents with the same body only (mixed fleets: is the other body's map knowledge needed?).
# Mixed fleets: --agents dir:env:quadrant[:step],... (each agent's alone params come from its dir; graphs are built from its own body's data in its quadrant).
# Single-source baseline: arms graph_single, agraph_single = agent --source's graph frozen and handed to all (no merge).
# Learned abstraction (abstract_graph.py): arms agraph_local, agraph_merged, agraph_samebody; --radius_frac, --horizon.
# Usage: python graph_eval.py <run_dir> <seed> <step> [--rel_low --cell 2 --ahead 2 --min_count 2 --episodes 10 --arms a,b --agents ...]
import sys, os, json, time, argparse, numpy as np
ROOT = os.environ.get('OGFLEET_ROOT') or os.path.dirname(os.path.dirname(os.path.abspath(__file__))); IMPLS = os.path.join(ROOT, 'ext/ogbench/impls'); sys.path.insert(0, IMPLS); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import jax, flax
from utils.env_utils import make_env_and_datasets
from hiql_xy import HIQLXY, get_config
from regions import traj_bounds, region_runs, action_map, maze_centre, set_grid, maze_cells_key
from subgoal_graph import SubgoalGraph
from abstract_graph import AbstractGraph, horizon_radius
import align as AL
ap = argparse.ArgumentParser(); ap.add_argument('dir'); ap.add_argument('seed', type=int); ap.add_argument('step', type=int)
ap.add_argument('--episodes', type=int, default=10); ap.add_argument('--rel_low', action='store_true'); ap.add_argument('--env', default='pointmaze-medium-navigate-v0')
ap.add_argument('--n_traj', type=int, default=400); ap.add_argument('--n_agents', type=int, default=4); ap.add_argument('--margin', type=float, default=2.0); ap.add_argument('--min_run', type=int, default=20)
ap.add_argument('--cell', type=float, default=2.0); ap.add_argument('--ahead', type=int, default=2); ap.add_argument('--min_count', type=int, default=2)
ap.add_argument('--radius_frac', type=float, default=0.5, help='learned abstraction: node radius = frac x median displacement over --horizon steps in the agent\'s own data'); ap.add_argument('--horizon', type=int, default=25); ap.add_argument('--chan', default='objects', choices=['objects', 'hand'], help='scene channel: objects | hand (effector xyz + objects); must match the controllers'); ap.add_argument('--graph_chan', default='', choices=['', 'objects', 'hand'], help='scene: channel the abstract graph is built in (default --chan); objects with --chan hand = shared object map + private grounding (st/grounding.py)'); ap.add_argument('--ground_eps', type=float, default=0.5); ap.add_argument('--ground_max', type=int, default=50); ap.add_argument('--ground_steps', type=int, default=3000); ap.add_argument('--moving', type=float, default=0.0, help='node radius from windows whose channel moved more than this (scene: 0.1, as in scene_graph_check.py; 0 = all windows)'); ap.add_argument('--first_centres', action='store_true', help='abstract graph: node centre = first point seen (old behaviour) instead of the running mean')
ap.add_argument('--arms', default='own_high,graph_local,graph_merged'); ap.add_argument('--tag', default='')
ap.add_argument('--agents', default='', help='dir:env:quadrant per agent, comma separated; default: quadrants 0..n_agents-1 of <run_dir> with --env')
ap.add_argument('--merge_radius', default='mean', help='server merge radius for the learned abstraction: mean|min|max of the agents\' radii, or own = a merged graph per receiver at its own radius')
ap.add_argument('--cost', default='min', help='server edge cost rule: min|hops|calib (see AbstractGraph.merge)')
ap.add_argument('--n_traj_agents', default='', help='unequal data: source trajectories per agent, comma separated (default --n_traj for all)')
ap.add_argument('--chan_noise', type=float, default=0.0, help='mazes: Gaussian noise (units) added to the channel wherever the map pipeline reads it: the runs that build every map (receivers and extra senders) and the position the planner reads at test time; the controller is untouched')
ap.add_argument('--corrupt', default='', help='k:dx = agent k reports its nodes shifted by dx along x (a localisation fault); tests the naive union')
ap.add_argument('--source', type=int, default=0, help='single-source baseline (arms graph_single, agraph_single): the graph of this one agent, frozen, is handed to every receiver (Shi and Li 2026 design, no server merge)')
ap.add_argument('--bridge', type=float, default=0.0, help='joining rule for disjoint regions: after the merge, connect parts of the merged graph through their closest node pair when closer than bridge x radius (0 = off)')
ap.add_argument('--extra', default='', help='map-only senders (no controller): quadrant:kind:level per sender, comma separated; kind clean | fake (level = false edges as a fraction of its real edges, random node pairs it never traversed) | jitter (level = sigma of node-centre noise in channel units, a localisation fault) | cost (level = factor on its reported step costs). All senders of one quadrant, the receiver first, split that quadrant\'s trajectories into disjoint slices (same total data as the 4-agent fleet)')
ap.add_argument('--reliable', type=float, default=0.0, help='server reliability rule (AbstractGraph.filter_unreliable) with this violation-rate threshold; 0 = plain union')
ap.add_argument('--reliable_strict', action='store_true', help='with --reliable: an untrusted sender keeps only the edges another sender confirms')
ap.add_argument('--stock', action='store_true', help='scene: receivers are stock OGBench HIQL agents trained by st/scene_stock.py (files room<q>_s<seed>_step<step>.msgpack, or pooled_... with --arm_prefix pooled); the planner hands the stock hierarchical policy a node exemplar state as its goal (no low-actor replacement, no grounding)')
ap.add_argument('--regions', default='strips', choices=['strips', 'quadrants'], help='cube: region split (st/cube_regions.py)'); ap.add_argument('--domain', default='maze', choices=['maze', 'scene', 'cube', 'puzzle'], help='scene: channel = object configuration (st/scene_regions.py), regions = drawer/window rooms; grid arms (graph_*) do not apply')
ap.add_argument('--rep_dim', type=int, default=0, help='>0: agents of st/hiql_rep.py; the abstraction is built in each agent\'s learned latent phi(s), not in x-y (no shared frame)')
ap.add_argument('--arm_prefix', default='alone', help='parameter file prefix: alone | rep | rep_avg'); ap.add_argument('--equi', type=float, default=0.0, help='with --rep_dim: weight of the action-equivariance term on phi (latent step predicted from action and proprioception)'); ap.add_argument('--iso', type=float, default=0.0, help='with --rep_dim: weight of the local isometry term on phi (one step = one latent unit)'); ap.add_argument('--metric', action='store_true', help='agents trained with pilot.py --metric')
ap.add_argument('--goal_mode', default='exemplar', choices=['exemplar', 'hybrid'], help='--stock: goal handed to the stock policy for a planned node: exemplar = the sender\'s own observation nearest the node centre; hybrid = the true goal observation with the channel entries overwritten by the node centre (arm pose and the rest from the true goal)')
ap.add_argument('--obj_local', default='', choices=['', 'all', 'rooms'], help='scene: object-local controller input, all | rooms (must match training); the private grounder is masked the same way'); ap.add_argument('--reach_mult', type=float, default=0.0, help='planner reach = reach_mult x node radius (0 = radius / radius_frac, the default of 2 radii)')
ap.add_argument('--grasp_gate', type=float, default=-1.0, help='cube: grasp-aware handover. The planner step is handed to the low actor only while the gripper contact entry (obs 18) exceeds this value; before that the low actor gets a zero channel displacement (its training input during approach and grasp). -1 = off')
ap.add_argument('--grid', default='', help='maze fleet-size study: RxC region cells (must match training)'); ap.add_argument('--merge_rule', default='', choices=['', 'vote', 'krum', 'weight'], help='Table 3 baselines on the plain union: vote = strict majority of the senders holding both endpoint nodes (FedCDnv-vote style); krum = multi-Krum over sender maps, drops the krum_f most deviating senders; weight = Fed-CAW style continuous credibility, edge cost divided by the share of holders that report it, nothing dropped'); ap.add_argument('--krum_f', type=int, default=3)
ap.add_argument('--ttgs_M', type=int, default=1000); ap.add_argument('--ttgs_tau', type=float, default=25.0); ap.add_argument('--ttgs_every', type=int, default=5)
ap.add_argument('--private', default='none', choices=['none', 'rigid', 'similarity'], help='mazes: each agent describes places in its own private coordinates (st/align.py: rotation, mirror, shift; similarity adds scale 0.5..2). Maps are sent in those coordinates; arms agraph_private (plain union) and agraph_aligned (server alignment) apply')
ap.add_argument('--align_frac', type=float, default=0.25, help='alignment map radius = align_frac x median horizon displacement (finer than the planning map)'); ap.add_argument('--align_mode', default='incremental', choices=['incremental', 'pairwise'])
ap.add_argument('--map_margin', type=float, default=-1.0, help='region margin for the data the maps are built from (default --margin, the controllers\' margin); a wider map margin means more overlap between neighbours')
ap.add_argument('--private_frame', default='none', choices=['none', 'rigid', 'similarity'], help='with --rep_dim: agents trained with pilot.py --private_frame; each agent observes x-y in its own frame. Arms lgraph_local / lgraph_union / lgraph_aligned build maps in each agent\'s learned latent and align them with st/align.py')
ap.add_argument('--trace', action='store_true', help='print one line per evaluation episode: picks, node switches, steps on the true goal, final channel distance to the goal')
A = ap.parse_args(); set_grid(A.grid)
def PF(q, X):
    """Agent q's private view (as pilot.py --private_frame): x-y by its similarity transform; on ant also the x-y velocity."""
    if A.private_frame == 'none': return X
    T = AL.private_transform(A.seed, int(q), A.private_frame); X = np.array(X, np.float32, copy=True)
    X[..., :2] = AL.apply(T, X[..., :2].reshape(-1, 2)).reshape(X[..., :2].shape)
    if X.shape[-1] == 29: X[..., 15:17] = (X[..., 15:17].reshape(-1, 2) @ T[:2, :2].T).reshape(X[..., 15:17].shape)
    return X
if A.rep_dim: from hiql_rep import HIQLRep as HIQLXY, get_config as rep_config; cfg = rep_config(A.rep_dim, A.metric, A.iso, A.equi)
else: cfg = get_config(); cfg.rel_low = A.rel_low
if A.domain == 'scene':
    from scene_regions import configure, scene_region_runs, channel, channel_of, obj_groups, mask_states; configure(cfg, A.chan, A.obj_local)
    gchan = channel_of(A.graph_chan or A.chan); GROUND = bool(A.graph_chan) and A.graph_chan != A.chan
    if GROUND: import grounding
elif A.domain == 'cube':
    from cube_regions import configure, cube_region_runs, channel, channel_of, set_regions; configure(cfg); set_regions(A.regions, A.n_agents); gchan = channel_of('cube'); GROUND = False
elif A.domain == 'puzzle':
    from puzzle_regions import configure, puzzle_region_runs, channel, channel_of, set_size; set_size(A.env); configure(cfg, 'lights', A.obj_local); gchan = channel_of('lights'); GROUND = False
if A.stock:
    from agents.hiql import HIQLAgent, get_config as stock_config; scfg = stock_config(); scfg.subgoal_steps = 10; scfg.high_alpha = 3.0; scfg.low_alpha = 3.0
cpu = jax.devices('cpu')[0]
SPEC = [(a.split(':') + [str(A.step)])[:4] for a in A.agents.split(',')] if A.agents else [[A.dir, A.env, str(q), str(A.step)] for q in range(A.n_agents)]
BODY = {}
def body(name):
    """Per environment: env, dataset, trajectory bounds, the seed's source trajectories, a parameter template."""
    if name not in BODY:
        env, train, _ = make_env_and_datasets(name); starts, ends = traj_bounds(train)
        src = np.random.default_rng(A.seed).permutation(len(ends))[:A.n_traj]  # same split as pilot.py
        BODY[name] = dict(env=env, train=train, starts=starts, ends=ends, src=src, xy=gchan(train['observations']) if A.domain in ('scene', 'cube', 'puzzle') else np.asarray(train['observations'])[:, :2],
                          tmpl=(HIQLAgent.create(0, train['observations'][:1], train['actions'][:1], scfg) if A.stock else HIQLXY.create(0, train['observations'][:1], train['actions'][:1], cfg)), adim=train['actions'].shape[-1])
    return BODY[name]
def load(tmpl, f): return flax.serialization.from_bytes(tmpl.network.params, open(f, 'rb').read())
def with_params(tmpl, p): return jax.device_put(tmpl.replace(network=tmpl.network.replace(params=p)), cpu)

def encoder(ag):
    f = jax.jit(lambda ag, s: ag.phi(s))
    return lambda X: np.concatenate([np.asarray(f(ag, np.asarray(X[i:i + 8192], np.float32))) for i in range(0, len(X), 8192)])
graphs, agraphs, radii, AGENTS, node_xy, GROUNDERS, OWN_OBS = [], [], [], [], [], [], []  # OWN_OBS: each agent's own region observations (TTGS baseline)
EXTRA = [x.split(':') for x in A.extra.split(',')] if A.extra else []
NSEND = {}  # quadrant -> number of senders (receiver + map-only extras); each sender gets a disjoint slice of the quadrant's source trajectories
for sp in SPEC: NSEND[sp[2]] = NSEND.get(sp[2], 0) + 1
for q, _, _ in EXTRA: NSEND[q] = NSEND.get(q, 0) + 1
SLOT = {}
def slot(q): SLOT[q] = SLOT.get(q, -1) + 1; return SLOT[q]
NRNG = np.random.default_rng(2000 + A.seed)
def noisy(Z):
    """Channel noise for the map pipeline (--chan_noise, mazes): a fresh Gaussian draw per channel reading."""
    return Z if A.chan_noise <= 0 else np.asarray(Z, np.float32) + NRNG.normal(0, A.chan_noise, np.shape(Z)).astype(np.float32)
POOLMAP = {}
def pooled_map(e, r):
    """Baseline: one map built from ALL source trajectories of the environment (every agent's channel data pooled, nothing private), radius r."""
    if e not in POOLMAP:
        B = body(e); g = AbstractGraph(r)
        for t in B['src']: g.add_run(noisy(B['xy'][np.arange(B['starts'][t], B['ends'][t] + 1)]))
        POOLMAP[e] = g.local_planner_costs(); print(f'pooled-channel map for {e}: {len(g.C)} nodes, {len(POOLMAP[e].edges)} edges from {len(B["src"])} trajectories', flush=True)
    return POOLMAP[e]
ORACLE = {}
def oracle_map(e, scale):
    """Upper bound: the ground-truth maze graph (free cells of the maze layout, st/maze_cells.json): nodes at free-cell centres and at the midpoints between adjacent free cells (2 units apart), edge cost = 2 units x this agent's steps per unit."""
    key = (e, round(float(scale), 3))
    if key not in ORACLE:
        import json as _j; cells = _j.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'maze_cells.json')))
        name = maze_cells_key(e, cells)  # one layout per maze size (medium: point, ant, humanoid; navigate and stitch)
        m = cells[name]; free = {(i, j): tuple(xy) for i, j, wall, xy in m['cells'] if not wall}; u = m['unit']
        g = AbstractGraph(u * 0.55); pts = []; idx = {}
        def node(p):
            if p not in idx: idx[p] = len(pts); pts.append(p)
            return idx[p]
        edges = {}
        for (i, j), (x, y) in free.items():
            for di, dj in ((0, 1), (1, 0)):
                if (i + di, j + dj) in free:
                    x2, y2 = free[(i + di, j + dj)]; mid = ((x + x2) / 2, (y + y2) / 2); a, b, c = node((x, y)), node(mid), node((x2, y2))
                    edges[(min(a, b), max(a, b))] = [u / 2 * scale, 1]; edges[(min(b, c), max(b, c))] = [u / 2 * scale, 1]
        g.C = np.asarray(pts, np.float32); g.count = [1] * len(pts); g.edges = edges; ORACLE[key] = g
        print(f'oracle map for {e}: {len(pts)} nodes, {len(edges)} edges, {len(free)} free cells', flush=True)
    return ORACLE[key]
def domain_runs(B, src, q, e):
    """Region runs of agent q (region index) from the source trajectories src, per domain."""
    O = np.asarray(B['train']['observations'])
    if A.domain == 'scene': return scene_region_runs(O, B['starts'], B['ends'], src, int(q), A.margin, A.min_run)
    if A.domain == 'cube': return cube_region_runs(O, B['starts'], B['ends'], src, int(q), A.margin, A.min_run)
    if A.domain == 'puzzle': return puzzle_region_runs(O, B['starts'], B['ends'], src, int(q), A.margin, A.min_run)
    return region_runs(B['train'], B['starts'], B['ends'], src, int(q), A.margin, A.min_run, maze_centre(e))
for d, e, q, st in SPEC:
    B = body(e); g = SubgoalGraph(A.cell, -2.0, A.min_count); src = B['src'][:int(A.n_traj_agents.split(',')[len(graphs)])] if A.n_traj_agents else B['src']; src = src[slot(q)::NSEND[q]]
    idx_runs = domain_runs(B, src, q, e); runs = [noisy(B['xy'][r]) for r in idx_runs]; OWN_OBS.append(np.asarray(B['train']['observations'])[np.concatenate(idx_runs)])
    if A.domain == 'maze':
        for Z in runs: g.add_run(Z)
    pfile = f'{d}/{"pooled" if A.arm_prefix == "pooled" else "room" + q}_s{A.seed}_step{st}.msgpack' if A.stock else f'{d}/{A.arm_prefix}_s{A.seed}_a{q}_step{st}.msgpack'
    graphs.append(g); AGENTS.append(with_params(B['tmpl'], load(B['tmpl'], pfile)))
    if A.domain == 'scene' and GROUND:  # private grounder: object-channel subgoal -> hand target, from this agent's own event pairs
        gf = f'{d}/ground_e{A.ground_eps}_k{A.ground_max}_s{A.seed}_a{q}{"_ol" + A.obj_local if A.obj_local else ""}.npz'; OG = obj_groups(A.graph_chan, A.obj_local or 'all')
        if not os.path.exists(gf):
            obs = np.asarray(B['train']['observations']); S_, C_, H_ = grounding.event_pairs([obs[r] for r in idx_runs], gchan, A.ground_eps, A.ground_max)
            if A.obj_local: S_ = mask_states(S_, C_ - gchan(S_), OG)  # the grounder is object-local too
            P, l = grounding.train(S_, C_, H_, seed=A.seed, steps=A.ground_steps); grounding.save(P, gf); print(f'agent {q}: grounder trained on {len(S_)} event pairs{" (object-local)" if A.obj_local else ""}, mse {l:.4f}', flush=True)
        h0 = grounding.grounder(grounding.load(gf))
        GROUNDERS.append((lambda s, c, h0=h0: h0(mask_states(s, np.asarray(c) - gchan(s), OG), c)) if A.obj_local else h0)
    if A.rep_dim:  # the abstraction lives in this agent's own latent
        enc = encoder(AGENTS[-1]); obs = np.asarray(B['train']['observations']); zruns = [enc(PF(q, obs[r])) for r in idx_runs]
    else: zruns = runs
    r = horizon_radius(zruns, A.horizon, A.radius_frac, A.moving); ag = AbstractGraph(r, mean_centres=not A.first_centres)
    for Z in zruns: ag.add_run(Z)
    if A.stock: ag.set_exemplars(zruns, [np.asarray(B['train']['observations'])[rr] for rr in idx_runs])
    agraphs.append(ag); radii.append(r)
    xy_sum = np.zeros((len(ag.C), runs[0].shape[1])); xy_sq = np.zeros_like(xy_sum); n = np.zeros(len(ag.C))  # diagnostic only: where each latent node sits in x-y (never used by the method)
    for Z, XY in zip(zruns, runs):
        for z, xy in zip(Z, XY): k = ag.assign(z, create=False); xy_sum[k] += xy; xy_sq[k] += xy ** 2; n[k] += 1
    node_xy.append(dict(mean=xy_sum / np.maximum(n, 1)[:, None], std=np.sqrt(np.maximum(xy_sq / np.maximum(n, 1)[:, None] - (xy_sum / np.maximum(n, 1)[:, None]) ** 2, 0))))
PRIV = None  # private coordinates (--private): each agent's maps in its own frame; server alignment without a shared frame (st/align.py)
if A.domain == 'maze' and any(a in ('agraph_private', 'agraph_aligned', 'agraph_privlocal', 'agraph_truealign') for a in A.arms.split(',')):
    assert not A.extra and not A.bridge and not A.reliable and not A.chan_noise, '--private: extras, bridge, reliability rule and channel noise not supported'
    PRIV = dict(T=[], r=[], ra=[], msg=[], P=[], F=[], local=[]); mm = A.margin if A.map_margin < 0 else A.map_margin; t0 = time.time()
    for j, (d, e, q, st) in enumerate(SPEC):
        B = body(e); idx = region_runs(B['train'], B['starts'], B['ends'], B['src'], int(q), mm, A.min_run, maze_centre(e))
        T = AL.private_transform(A.seed, j, A.private); Zr = [AL.apply(T, B['xy'][rr]) for rr in idx]
        rp = horizon_radius(Zr, A.horizon, A.radius_frac); gp = AbstractGraph(rp)
        for Z in Zr: gp.add_run(Z.astype(np.float32))
        ra = horizon_radius(Zr, A.horizon, A.align_frac); ga = AbstractGraph(ra)
        for Z in Zr: ga.add_run(Z.astype(np.float32))
        pts, dirs = AL.exits(idx, Zr, B['starts'], B['ends'])
        PRIV['T'].append(T); PRIV['r'].append(rp); PRIV['ra'].append(ra); PRIV['msg'].append(gp.message(A.min_count)); PRIV['local'].append(gp.local_planner_costs())
        PRIV['P'].append(np.asarray(ga.message(1)['nodes'], float) / ra); PRIV['F'].append(AL.probes(pts / ra, dirs, rp / ra, 1.0))
    G, fs, pairs = (AL.synchronise_incremental if A.align_mode == 'incremental' else AL.synchronise)(PRIV['P'], PRIV['F'])
    Inv = np.linalg.inv; Nrm = lambda r: np.diag([1 / r, 1 / r, 1.])
    Gt = [Nrm(PRIV['ra'][0]) @ PRIV['T'][0] @ Inv(PRIV['T'][j]) @ Inv(Nrm(PRIV['ra'][j])) for j in range(len(SPEC))]  # truth, diagnostic only
    u0 = PRIV['ra'][0] / AL.scale_of(PRIV['T'][0])  # one unit of the reference frame in maze units
    err = [float(np.median(np.linalg.norm(AL.apply(G[j], PRIV['P'][j]) - AL.apply(Gt[j], PRIV['P'][j]), axis=1)) * u0) for j in range(len(SPEC))]
    ref_msgs = [dict(nodes=AL.apply(G[j], np.asarray(m['nodes'], float) / PRIV['ra'][j]).tolist(), edges=m['edges']) for j, m in enumerate(PRIV['msg'])]
    Mref = AbstractGraph.merge(ref_msgs, float(np.mean([rp / ra for rp, ra in zip(PRIV['r'], PRIV['ra'])])), cost=A.cost, scales=[1.0] * len(SPEC))
    PRIV['aligned'] = []
    for j in range(len(SPEC)):
        g = AbstractGraph(PRIV['r'][j]); g.C = (AL.apply(Inv(G[j]), Mref.C) * PRIV['ra'][j]).astype(np.float32); g.count = [1] * len(g.C); g.edges = dict(Mref.edges); PRIV['aligned'].append(g)
    Pu = AbstractGraph.merge(PRIV['msg'], float(np.mean(PRIV['r'])), cost=A.cost, scales=[1.0] * len(SPEC))  # plain union of private-frame maps (no alignment)
    PRIV['union'] = [Pu] * len(SPEC)
    Mt = AbstractGraph.merge([dict(nodes=AL.apply(Gt[j], np.asarray(m['nodes'], float) / PRIV['ra'][j]).tolist(), edges=m['edges']) for j, m in enumerate(PRIV['msg'])], Mref.r, cost=A.cost, scales=[1.0] * len(SPEC))
    PRIV['truealign'] = []  # control: the same merge with the true alignment (isolates alignment error from everything else)
    for j in range(len(SPEC)):
        g = AbstractGraph(PRIV['r'][j]); g.C = (AL.apply(Inv(Gt[j]), Mt.C) * PRIV['ra'][j]).astype(np.float32); g.count = [1] * len(g.C); g.edges = dict(Mt.edges); PRIV['truealign'].append(g)
    PRIV['diag'] = dict(private=A.private, map_margin=mm, align_mode=A.align_mode, fleet=fs, pairs=pairs, align_err_units=err, aligned=[float(x) < float(np.mean(PRIV['r'])) for x in err],
                        G=[g.tolist() for g in G], G_true=[g.tolist() for g in Gt], merged_nodes=len(Mref.C), merged_edges=len(Mref.edges), merged_parts=int(max(Mref.components())) + 1,
                        bytes_per_agent=[int(16 * len(Pp) + 16 * len(Ff) + 8 * len(m['nodes']) * 2 + 24 * len(m['edges'])) for Pp, Ff, m in zip(PRIV['P'], PRIV['F'], PRIV['msg'])], seconds=round(time.time() - t0, 1))
    print('private frames:', A.private, '| fleet', fs, '| alignment error per agent (maze units)', [round(x, 2) for x in err], '| merged', len(Mref.C), 'nodes', len(Mref.edges), 'edges', PRIV['diag']['merged_parts'], 'parts', f'({PRIV["diag"]["seconds"]}s)', flush=True)
LPRIV = None  # learned private spaces (--rep_dim): each agent's map lives in its own latent; the server aligns latent maps (st/align.py), x-y used only for diagnostics
if A.rep_dim and any(a.startswith('lgraph') for a in A.arms.split(',')):
    LPRIV = dict(r=[], ra=[], msg=[], P=[], F=[], local=[], H=[], fitres=[]); mm = A.margin if A.map_margin < 0 else A.map_margin; t0 = time.time()
    for j, (d, e, q, st) in enumerate(SPEC):
        B = body(e); idx = region_runs(B['train'], B['starts'], B['ends'], B['src'], int(q), mm, A.min_run, maze_centre(e)); obs = np.asarray(B['train']['observations'])
        enc = encoder(AGENTS[j]); Zr = [enc(PF(q, obs[rr])).astype(np.float64) for rr in idx]
        rp = horizon_radius(Zr, A.horizon, A.radius_frac); gp = AbstractGraph(rp)
        for Z in Zr: gp.add_run(Z.astype(np.float32))
        ra = horizon_radius(Zr, A.horizon, A.align_frac); ga = AbstractGraph(ra)
        for Z in Zr: ga.add_run(Z.astype(np.float32))
        pts, dirs = AL.exits(idx, Zr, B['starts'], B['ends'])
        LPRIV['r'].append(rp); LPRIV['ra'].append(ra); LPRIV['msg'].append(gp.message(A.min_count)); LPRIV['local'].append(gp.local_planner_costs())
        LPRIV['P'].append(np.asarray(ga.message(1)['nodes'], float) / ra); LPRIV['F'].append(AL.probes(pts / ra, dirs, rp / ra, 1.0))
        Zall = np.concatenate(Zr); XYall = B['xy'][np.concatenate(idx)]  # diagnostic: best similarity latent -> true x-y, and how far the latent is from one
        best = min((AL.umeyama(Zall, XYall, rf) for rf in (False, True)), key=lambda H: np.median(np.linalg.norm(AL.apply(H, Zall) - XYall, axis=1)))
        LPRIV['H'].append(best); LPRIV['fitres'].append(float(np.median(np.linalg.norm(AL.apply(best, Zall) - XYall, axis=1))))
    G, fs, pairs = (AL.synchronise_incremental if A.align_mode == 'incremental' else AL.synchronise)(LPRIV['P'], LPRIV['F'])
    Inv = np.linalg.inv; H0 = LPRIV['H'][0]; ra0 = LPRIV['ra'][0]
    err = []
    for j in range(len(SPEC)):  # where agent j's alignment nodes land in x-y (through agent 0's latent-to-x-y fit) against where agent j's own fit puts them
        Pj = LPRIV['P'][j]; err.append(float(np.median(np.linalg.norm(AL.apply(H0, AL.apply(G[j], Pj) * ra0) - AL.apply(LPRIV['H'][j], Pj * LPRIV['ra'][j]), axis=1))))
    rn = float(np.mean([rp / ra for rp, ra in zip(LPRIV['r'], LPRIV['ra'])]))
    ref_msgs = [dict(nodes=AL.apply(G[j], np.asarray(m['nodes'], float) / LPRIV['ra'][j]).tolist(), edges=m['edges']) for j, m in enumerate(LPRIV['msg'])]
    Mref = AbstractGraph.merge(ref_msgs, rn, cost=A.cost, scales=[1.0] * len(SPEC)); LPRIV['aligned'] = []
    for j in range(len(SPEC)):
        g = AbstractGraph(LPRIV['r'][j]); g.C = (AL.apply(Inv(G[j]), Mref.C) * LPRIV['ra'][j]).astype(np.float32); g.count = [1] * len(g.C); g.edges = dict(Mref.edges); LPRIV['aligned'].append(g)
    LPRIV['union'] = AbstractGraph.merge(LPRIV['msg'], float(np.mean(LPRIV['r'])), cost=A.cost, scales=[1.0] * len(SPEC))
    LPRIV['diag'] = dict(private_frame=A.private_frame, map_margin=mm, fleet=fs, pairs=pairs, align_err_units=err, latent_fit_residual_units=LPRIV['fitres'],
                         merged_nodes=len(Mref.C), merged_edges=len(Mref.edges), merged_parts=int(max(Mref.components())) + 1, G=[g.tolist() for g in G], seconds=round(time.time() - t0, 1))
    print('learned private spaces | fleet', fs, '| alignment error (maze units, via latent fits)', [round(x, 2) for x in err], '| latent-to-x-y fit residual', [round(x, 2) for x in LPRIV['fitres']],
          '| merged', len(Mref.C), 'nodes', LPRIV['diag']['merged_parts'], 'parts', flush=True)
xmsgs, xscales, xradii, xkinds = [], [], [], []  # map-only senders (--extra), maze domain
rng = np.random.default_rng(1000 + A.seed)
for q, kind, level in EXTRA:
    e = next(sp[1] for sp in SPEC if sp[2] == q); B = body(e); src = B['src'][slot(q)::NSEND[q]]
    idx_runs = domain_runs(B, src, q, e); runs = [noisy(B['xy'][r]) for r in idx_runs]  # map-only senders: same region split as the receivers, any domain
    r = horizon_radius(runs, A.horizon, A.radius_frac, A.moving); ag = AbstractGraph(r, mean_centres=not A.first_centres)
    for Z in runs: ag.add_run(Z)
    m = ag.message(A.min_count); lv = float(level)
    if kind == 'fake':  # reports connections it never traversed: random node pairs, cost drawn from its real edges
        nE = len(m['edges']); nN = len(m['nodes']); have = {(i, j) for i, j, _, _ in m['edges']}; costs = [c for _, _, c, _ in m['edges']]; fk = [False] * nE
        while sum(fk) < round(lv * nE):
            i, j = sorted(int(x) for x in rng.integers(0, nN, 2))
            if i == j or (i, j) in have: continue
            have.add((i, j)); m['edges'].append((i, j, float(rng.choice(costs)), A.min_count)); fk.append(True)
        m['fake'] = fk
    elif kind == 'jitter': m['nodes'] = (np.asarray(m['nodes']) + rng.normal(0, lv, np.asarray(m['nodes']).shape)).tolist()
    elif kind == 'cost': m['edges'] = [(i, j, c * lv, n) for i, j, c, n in m['edges']]
    xmsgs.append(m); xradii.append(r); xscales.append(A.horizon / (r / A.radius_frac)); xkinds.append(f'{q}:{kind}:{level}')
msgs = [g.message() for g in graphs]; merged = SubgoalGraph.merge(msgs, cell=A.cell, origin=-2.0)
samebody = [SubgoalGraph.merge([m for m, sp in zip(msgs, SPEC) if sp[1] == e], cell=A.cell, origin=-2.0) for _, e, _, _ in SPEC]
amsgs = [g.message(A.min_count) for g in agraphs]; scales = [A.horizon / (r / A.radius_frac) for r in radii]  # steps per unit of the shared channel, per agent
if A.corrupt:
    ck, cdx = A.corrupt.split(':'); amsgs[int(ck)]['nodes'] = [[c[0] + float(cdx)] + list(c[1:]) for c in amsgs[int(ck)]['nodes']]
R = dict(mean=np.mean, min=np.min, max=np.max)
amsgs_all, scales_all, radii_all = amsgs + xmsgs, scales + xscales, radii + xradii
amerged_all = [AbstractGraph.merge(amsgs_all, float(R[A.merge_radius](radii_all)) if A.merge_radius != 'own' else radii[j], cost=A.cost, scales=scales_all, reliable=A.reliable, strict=A.reliable_strict) for j in range(len(SPEC))]
if A.merge_rule:
    for g in amerged_all: g.apply_rule(A.merge_rule, len(amsgs_all), f=A.krum_f)
parts_before = [int(max(g.components())) + 1 for g in amerged_all]
bridged = [g.bridge(A.bridge, float(np.mean(scales))) if A.bridge > 0 else 0 for g in amerged_all]
parts_after = [int(max(g.components())) + 1 for g in amerged_all]
amerged = amerged_all[0]
asingle = AbstractGraph.merge([amsgs[A.source]], radii[A.source], cost=A.cost, scales=[scales[A.source]])  # single-source baseline: one agent's graph, frozen
asame = [AbstractGraph.merge([m for m, sp in zip(amsgs, SPEC) if sp[1] == e], float(np.mean([r for r, sp in zip(radii, SPEC) if sp[1] == e])), cost=A.cost, scales=[sc for sc, sp in zip(scales, SPEC) if sp[1] == e]) for _, e, _, _ in SPEC]
out = dict(private_diag=PRIV['diag'] if PRIV else None, latent_private_diag=LPRIV['diag'] if LPRIV else None, cmd=' '.join(sys.argv), start=time.strftime('%Y-%m-%dT%H:%M:%S'), args=vars(A), spec=SPEC, agents=[],
           graph_sizes=[dict(nodes=len(m['nodes']), edges=len(m['edges'])) for m in msgs], merged=dict(nodes=len(merged.nodes), edges=len(merged.edges)),
           agraph_sizes=[dict(nodes=len(m['nodes']), edges=len(m['edges']), radius=r, scale=sc) for m, r, sc in zip(amsgs, radii, scales)], amerged=[dict(nodes=len(g.C), edges=len(g.edges)) for g in amerged_all],
           amerged_parts_before_bridge=parts_before, amerged_parts_after_bridge=parts_after, bridge_edges_added=bridged, bridge=A.bridge, margin=A.margin,
           extra=xkinds, extra_sizes=[dict(nodes=len(m['nodes']), edges=len(m['edges']), fake=int(sum(m.get('fake', []))), radius=r) for m, r in zip(xmsgs, xradii)], reliable=A.reliable, reliable_strict=A.reliable_strict, audit=amerged_all[0].audit,
           amerged_dump=dict(nodes=amerged_all[0].C.tolist(), edges=[(int(a), int(b), float(c), int(n)) for (a, b), (c, n) in amerged_all[0].edges.items()]))
if EXTRA or A.reliable: print('extra senders', out['extra'], out['extra_sizes'], '| audit', out['audit'], flush=True)
print('graph sizes', out['graph_sizes'], 'merged', out['merged'], flush=True); print('abstract graph sizes', out['agraph_sizes'], 'merged', out['amerged'], 'parts before/after bridge', parts_before, parts_after, 'bridge edges', bridged, flush=True)
# Fold diagnostics (x-y used only to judge the latent, never by the method): a local fold = one latent node covering x-y points spread > 2 units;
# a merge fold = one merged node joining nodes of different agents whose x-y centres are > 4 units apart (the server glued places that are not the same place).
out['local_fold_nodes'] = [int((nx['std'].max(1) > 2.0).sum()) for nx in node_xy]
mf = []; G0 = amerged_all[0]; MEMB = {}  # merged node -> [(agent, x-y mean)]; one assign per local node (the old loop re-assigned every local node once per merged node: 23k x 47k on puzzle-4x4, never finished)
for j, (ag, nx) in enumerate(zip(agraphs, node_xy)):
    for i in range(len(ag.C)): MEMB.setdefault(G0.assign(ag.C[i], create=False), []).append((j, nx['mean'][i]))
for k, members in MEMB.items():
    if len({j for j, _ in members}) >= 2:
        pts = np.array([m for _, m in members]); mf.append(float(np.max(np.linalg.norm(pts[:, None] - pts[None], axis=-1))))
out['merge_shared_nodes'] = len(mf); out['merge_fold_nodes'] = int(sum(d > 4.0 for d in mf)); out['merge_node_xy_spread'] = mf
print('local fold nodes per agent', out['local_fold_nodes'], '| merged nodes shared by >=2 agents', out['merge_shared_nodes'], 'of which folds (>4 units apart)', out['merge_fold_nodes'], flush=True)

@jax.jit
def low_act(ag, ob, w, key):
    inp = ag.low_in_z(ob, w) if A.rep_dim else ag.low_in(ob, w)  # rep: w is a latent node centre
    return jax.numpy.clip(ag.network.select('low_actor')(*inp, temperature=0.0).sample(seed=key), -1, 1)
@jax.jit
def full_act(ag, ob, g, key): return ag.sample_actions(ob, g, seed=key, temperature=0.0)

def evaluate(env, ag, M, plan, q=0):
    key = jax.random.PRNGKey(A.seed); res = []; nopath = 0; lens = []
    for task in range(1, 6):
        succ = []; ln = []
        for _ in range(A.episodes):
            ob, info = env.reset(options=dict(task_id=task)); g = info['goal']; done = False; n = 0; tr = dict(switch=0, on_goal=0, picks=set(), last=None, mind=np.inf)
            while not done:
                key, sk = jax.random.split(key); n += 1
                ob_, g_ = (PF(q, ob), PF(q, g)) if A.private_frame != 'none' else (ob, g)
                if plan is None: a = full_act(ag, ob_, g_, sk)
                else:
                    w, ok = plan(ob_, g_); nopath += (not ok); a = full_act(ag, ob_, np.asarray(w, np.float32), sk) if A.stock else low_act(ag, ob_, np.asarray(w, np.float32), sk)
                    if A.trace and A.domain in ('scene', 'cube', 'puzzle'):
                        wc = gchan(w) if np.shape(w) == np.shape(g) else np.asarray(w, np.float32)  # stock: w is a full observation; rel_low: w is the channel target
                        same = np.allclose(wc, gchan(g)); key_w = 'G' if same else tuple(np.round(wc[:3], 3)); tr['on_goal'] += same; tr['picks'].add(key_w)
                        if tr['last'] is not None and key_w != tr['last']: tr['switch'] += 1
                        tr['last'] = key_w; tr['mind'] = min(tr['mind'], float(np.linalg.norm(gchan(ob) - wc))) if not same else tr['mind']
                ob, _, term, trunc, info = env.step(np.clip(M.T @ np.asarray(a), -1, 1)); done = term or trunc
            succ.append(float(info['success'])); ln.append(n)
            if A.trace and A.domain in ('scene', 'cube', 'puzzle'): print(f'  trace task {task} success {int(info["success"])} steps {n} distinct_goals {len(tr["picks"])} switches {tr["switch"]} steps_on_true_goal {tr["on_goal"]} min_dist_to_pick {tr["mind"]:.2f} final_dist_to_goal {float(np.linalg.norm(gchan(ob) - gchan(g))):.2f}', flush=True)
        res.append(float(np.mean(succ))); lens.append(float(np.mean(ln)))
        if A.episodes >= 20: print(f'  agent {q} task {task} {np.mean(succ):.2f} ({len(succ)} episodes)', flush=True)
    return res, (nopath, lens)

arms = A.arms.split(',')
for j, (d, e, q, st) in enumerate(SPEC):
    B = body(e); M = np.eye(B['adim'], dtype=np.float32) if A.stock else action_map(int(q), B['adim']); ag = AGENTS[j]; r = dict(agent=j, env=e, quadrant=int(q), step=int(st))
    if A.stock:
        def wrap(plan, G):  # plan gives a node index; the stock policy's goal is that node's exemplar state, or the true goal
            def p(ob, g):
                k, ok = plan(gchan(ob), gchan(g))
                if k < 0: return g, ok
                if A.goal_mode == 'exemplar': return G.X[k], ok
                import scene_regions as SR; ch, sc = SR.KINDS[A.graph_chan or A.chan]; h = np.array(g, np.float32); h[list(ch)] = G.C[k] / np.asarray(sc, np.float32)
                if 29 in ch: h[28] = 1.0 - h[29]
                if 33 in ch: h[32] = 1.0 - h[33]
                return h, ok  # hybrid: true goal with the node's object configuration
            return p
    elif A.rep_dim: enc = encoder(ag); wrap = lambda plan: (lambda ob, g: plan(enc(ob[None])[0], enc(g[None])[0]))
    elif A.domain == 'scene' and GROUND:
        def wrap(plan, h=GROUNDERS[j]):
            def p(ob, g):
                c, ok = plan(gchan(ob), gchan(g)); return np.concatenate([h(ob, c), c]).astype(np.float32), ok  # [hand*, c*]: the 10-d hand-channel subgoal
            return p
    elif A.domain == 'cube' and A.grasp_gate >= 0:
        def wrap(plan):
            def p(ob, g):
                c, ok = plan(gchan(ob), gchan(g))
                return (c if ob[18] > A.grasp_gate else gchan(ob)), ok  # grasp-aware handover: the map plans the cube's route, the controller owns the approach
            return p
    elif A.domain in ('scene', 'cube', 'puzzle'): wrap = lambda plan: (lambda ob, g: plan(gchan(ob), gchan(g)))
    else: wrap = (lambda plan: (lambda ob, g: plan(np.concatenate([noisy(ob[:2]), ob[2:]]), g))) if A.chan_noise > 0 else (lambda plan: plan)
    for arm in arms:
        G = dict(graph_local=graphs[j], graph_merged=merged, graph_samebody=samebody[j], graph_single=graphs[A.source]).get(arm); plan = None if G is None else G.planner(A.ahead)
        if arm == 'ttgs_own':  # published per-agent graph design (reimplementation, st/ttgs.py): the agent's own value over its own data, no server
            from ttgs import TTGS; t0 = time.time(); tt = TTGS(ag, OWN_OBS[j], gamma=float(ag.config['discount']), M=A.ttgs_M, tau=A.ttgs_tau, every=A.ttgs_every, seed=A.seed)
            print(f'agent {j} ttgs graph: {len(tt.S)} nodes from {len(OWN_OBS[j])} own states ({time.time()-t0:.0f}s)', flush=True); plan = tt.plan
        if arm == 'direct':  # control: the goal's channel value handed to the low actor as the relative subgoal, no map and no planner (with the grasp gate on cube when set)
            plan = wrap(lambda z, gz: (np.asarray(gz, np.float32), True)) if A.domain in ('scene', 'cube', 'puzzle') and not A.stock else (lambda ob, g: (np.asarray(g, np.float32), True))
        if arm == 'agraph_pooledmap': plan = wrap(pooled_map(e, float(np.mean(radii))).planner(radii[j] * A.reach_mult if A.reach_mult > 0 else radii[j] / A.radius_frac))  # pooled channel trajectories + the same planner (800 KB per agent, not private)
        elif arm == 'oracle': plan = wrap(oracle_map(e, scales[j]).planner(radii[j] * A.reach_mult if A.reach_mult > 0 else radii[j] / A.radius_frac))  # ground-truth maze graph + the same controller
        elif arm == 'agraph_verify':  # merged map + receiver-side verification (online edge pruning when the controller fails to complete a planned hop)
            VG = amerged_all[j]; plan = wrap(VG.verifying_planner(radii[j] * A.reach_mult if A.reach_mult > 0 else radii[j] / A.radius_frac)); r['verify_graph'] = VG
        elif arm in ('agraph_private', 'agraph_aligned', 'agraph_privlocal', 'agraph_truealign'):  # the agent plans in its own private coordinates and converts the subgoal back for its controller
            Gs = dict(agraph_private=PRIV['union'][j], agraph_aligned=PRIV['aligned'][j], agraph_privlocal=PRIV['local'][j], agraph_truealign=PRIV['truealign'][j])[arm]; Tj = PRIV['T'][j]; Tji = np.linalg.inv(Tj)
            def plan(ob, g, P_=Gs.planner(PRIV['r'][j] / A.radius_frac), Tj=Tj, Tji=Tji):
                if A.private_frame != 'none':  # the agent already observes its private frame (pilot.py --private_frame): plan and hand the subgoal in that frame
                    w, ok = P_(np.asarray(ob[:2], np.float32), np.asarray(g[:2], np.float32)); return np.asarray(w, np.float32)[:2], ok
                zo = AL.apply(Tj, np.asarray(ob[:2], float)[None])[0]; zg = AL.apply(Tj, np.asarray(g[:2], float)[None])[0]
                w, ok = P_(np.asarray(zo, np.float32), np.asarray(zg, np.float32)); return AL.apply(Tji, np.asarray(w, float)[:2][None])[0].astype(np.float32), ok
        elif arm in ('lgraph_local', 'lgraph_union', 'lgraph_aligned'):  # learned private latent maps: own, plain union, server-aligned
            Gs = dict(lgraph_local=LPRIV['local'][j], lgraph_union=LPRIV['union'], lgraph_aligned=LPRIV['aligned'][j])[arm]; plan = wrap(Gs.planner(LPRIV['r'][j] / A.radius_frac))
        elif arm.startswith('agraph'):
            Gs = dict(agraph_local=agraphs[j].local_planner_costs(), agraph_merged=amerged_all[j], agraph_samebody=asame[j], agraph_single=asingle)[arm]
            reach = radii[j] * A.reach_mult if A.reach_mult > 0 else radii[j] / A.radius_frac; plan = wrap(Gs.planner(reach, index=True), Gs) if A.stock else wrap(Gs.planner(reach))  # reach = this agent's median horizon displacement
        t0 = time.time(); r[arm], (r[arm + '_nopath_steps'], r[arm + '_ep_len']) = evaluate(B['env'], ag, M, plan, int(q))
        if arm == 'agraph_verify': VG = r.pop('verify_graph'); r['verify_pruned'] = VG.pruned; print(f'agent {j} pruned {len(VG.pruned)} segments: {VG.pruned[:12]}', flush=True)
        print(f'agent {j} {arm} {np.mean(r[arm]):.2f} {r[arm]} ep_len {[round(x) for x in r[arm + "_ep_len"]]} nopath {r[arm + "_nopath_steps"]} ({time.time()-t0:.0f}s)', flush=True)
    out['agents'].append(r)
    json.dump(out, open(f'{A.dir}/graph{A.tag}_s{A.seed}_step{A.step}.json', 'w'))
print('DONE', flush=True)
