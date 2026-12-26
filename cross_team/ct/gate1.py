# Gate 1 (cross-team coordination sharing): do teams with opposite habits gain from a server that aligns habits before combining them?
# 2026-12-20 23:40: contact record added (rollout); clean_success counts an episode only if no agent pushed into another deeper than --ov metres. Output results/gate1<tag>_s<seed>.json
# Usage: python -I -m ct.gate1 <seed> [--B 100] [--T 600]   (run from ~/next_work/cross_team). Output results/gate1_s<seed>.json
import sys, os, json, time, subprocess, argparse, numpy as np, torch
from .rollout import rollout
from .team import Naive
from .learned import Teacher, Learned, Pol, as_fn, dataset, train, fedavg, align_distill, distill_noalign

ap = argparse.ArgumentParser(); ap.add_argument('seed', type=int); ap.add_argument('--B', type=int, default=100); ap.add_argument('--T', type=int, default=600)
ap.add_argument('--data_batches', type=int, default=3); ap.add_argument('--ov', type=float, default=0.01, help='an episode is clean if no agent-agent penetration exceeds this (metres)')
ap.add_argument('--tag', default='c'); ap.add_argument('--habit_probes', default='meet', help='meet (meeting-region probes) | uniform (the gate1e probes)'); ap.add_argument('--align_only', action='store_true', help='stop after the alignment (smoke checks)'); A = ap.parse_args()
H = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TEAMS = [dict(name='T1', bodies=['holo'] * 2, dirs=[1, -1], seen=['P'], conv='E'), dict(name='T2', bodies=['diff'] * 2, dirs=[1, -1], seen=['R'], conv='W'),
         dict(name='T3', bodies=['holo'] * 3, dirs=[1, 1, -1], seen=['R'], conv='E'), dict(name='T4', bodies=['diff'] * 3, dirs=[1, 1, -1], seen=['P'], conv='W')]
CROSS = [('T1', 'T2'), ('T3', 'T4')]  # 2-agent meetings between the east agent of one team and the west agent of another (each with its own body)
out = dict(cmd=' '.join(sys.argv), commit=subprocess.run(['git', '-C', H, 'rev-parse', '--short', 'HEAD'], capture_output=True, text=True).stdout.strip(),
           start=time.strftime('%Y-%m-%dT%H:%M:%S'), args=vars(A), teams=TEAMS, data={}, eval={}); t0 = time.time()
torch.manual_seed(A.seed)
# 1. each team records episodes under its own habit (70%) and exploration (30%) in the door types it has seen, and trains its own policy
DS, fns, nets, cov = [], [], [], []
for i, tm in enumerate(TEAMS):
    Xs, As, Ws = [], [], []
    for kind in tm['seen']:
        for b in range(A.data_batches):
            sd = 10000 * A.seed + 100 * i + b
            log, fin, decs, con = rollout(kind, tm['bodies'], tm['dirs'], lambda e, r: Teacher(tm['dirs'], kind, tm['conv'], r, explore=r.random() < 0.3), B=A.B, T=A.T, seed=sd, return_decs=True)
            X, Ac, W = dataset(log, [d.labels for d in decs], fin, tm['dirs'], kind, A.T); Xs.append(X); As.append(Ac); Ws.append(W)
            out['data'].setdefault(tm['name'], []).append(dict(kind=kind, seed=sd, rows=len(X), success=float((fin >= 0).mean()), clean=float(((fin >= 0) & (con['max_overlap'] <= A.ov)).mean())))
    D = (np.concatenate(Xs), np.concatenate(As), np.concatenate(Ws)); DS.append(D)
    net = Pol(); loss = train(net, *D, seed=A.seed * 10 + i); nets.append(net); fns.append(as_fn(net)); cov.append({k: 1 for k in tm['seen']})
    print(f'{tm["name"]} data {len(D[0])} rows, intents {np.bincount(D[1], minlength=4).tolist()}, loss {loss:.3f} ({time.time()-t0:.0f}s)', flush=True)
# 2. servers
pooled = Pol(); train(pooled, *[np.concatenate(z) for z in zip(*DS)], seed=A.seed * 10 + 9)   # centralised: one learner on everyone's rows
fa = fedavg(DS, seed=A.seed)
os.makedirs(f'{H}/results/nets', exist_ok=True); torch.save([n_.state_dict() for n_ in nets], f'{H}/results/nets/gate1{A.tag}_s{A.seed}_teams.pt')  # team policies, for later server-side checks without retraining
ours, info = align_distill(fns, cov, seed=A.seed, habit_probes=A.habit_probes); noal = distill_noalign(fns, cov, seed=A.seed)
out['align'] = info; print('alignment', info, flush=True)
if A.align_only: print('DONE (align_only)', flush=True); sys.exit(0)
G = dict(pooled=as_fn(pooled), fedavg=as_fn(fa), distill_noalign=as_fn(noal), ours=as_fn(ours))
ARMS = ['naive', 'oracle', 'own'] + list(G)
def decider(arm, dirs, kind, pols):
    if arm == 'naive': return lambda e, r: Naive(dirs, kind, r)
    if arm == 'oracle': return lambda e, r: Teacher(dirs, kind, 'E', r)
    return lambda e, r: Learned(dirs, kind, pols)
def run(key, bodies, dirs, kind, pols_by_arm, sd):
    res = {}
    for arm in ARMS:
        log, fin, con = rollout(kind, bodies, dirs, decider(arm, dirs, kind, pols_by_arm.get(arm)), B=A.B, T=A.T, seed=sd)
        ok = fin >= 0; clean = con['max_overlap'] <= A.ov
        res[arm] = dict(success=float(ok.mean()), success_400=float((ok & (fin <= 400)).mean()), median_steps=float(np.median(fin[ok])) if ok.any() else None,
                        clean_success=float((ok & clean).mean()), contact_rate=float((con['contact_steps'] > 0).mean()), mean_push=float(con['push'].mean()),
                        max_overlap=np.round(con['max_overlap'], 3).tolist(), push=np.round(con['push'], 3).tolist(), fin=fin.tolist())
    out['eval'][key] = res; print(key, {a: (round(r['success'], 2), round(r['clean_success'], 2)) for a, r in res.items()}, f'({time.time()-t0:.0f}s)', flush=True)
# 3. every team on both door types (seen and unseen)
for i, tm in enumerate(TEAMS):
    for kind in ('R', 'P'):
        pols = {a: [G[a]] * len(tm['dirs']) for a in G}; pols['own'] = [fns[i]] * len(tm['dirs'])
        run(f'{tm["name"]}_{kind}_{"seen" if kind in tm["seen"] else "unseen"}', tm['bodies'], tm['dirs'], kind, pols, 777 + 10000 * A.seed + 10 * i + (kind == 'P'))
# 4. meetings between teams: east agent from team a, west agent from team b, each with its own body; 'own' = each uses its own team's policy
nm = {t['name']: i for i, t in enumerate(TEAMS)}
for a, b in CROSS:
    ia, ib = nm[a], nm[b]
    for kind in ('R', 'P'):
        pols = {x: [G[x], G[x]] for x in G}; pols['own'] = [fns[ia], fns[ib]]
        run(f'cross_{a}E_{b}W_{kind}', [TEAMS[ia]['bodies'][0], TEAMS[ib]['bodies'][-1]], [1, -1], kind, pols, 999 + 10000 * A.seed + 10 * ia + ib + (kind == 'P'))
out['seconds'] = round(time.time() - t0); os.makedirs(f'{H}/results', exist_ok=True); json.dump(out, open(f'{H}/results/gate1{A.tag}_s{A.seed}.json', 'w'), indent=1); print('DONE', flush=True)
