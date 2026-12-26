import sys, json, time, numpy as np
from sklearn.cluster import KMeans
sys.path.insert(0, sys.argv[1]); from fedlib import *
out = sys.argv[2]; LR = 0.05; R = 400
elec = load(out + '/electricity.npy', 'E')
traf = load(out + '/traffic.npy', 'T', limit=300, rng=np.random.default_rng(7))
def profile(c):
    z = c.z[:len(c.tr) // 168 * 168]
    return z.reshape(-1, 168).mean(0)
P = np.array([profile(c) for c in elec])
lab = KMeans(2, n_init=10, random_state=0).fit_predict(P)
big = np.argmax(np.bincount(lab))
print('shape clusters', np.bincount(lab).tolist(), flush=True)
def splits(seed):
    r = np.random.default_rng(seed); perm = r.permutation(len(elec)); h = len(elec) // 2
    return {
        'random': ([elec[i] for i in perm[:h]], [elec[i] for i in perm[h:]]),
        'shape_cluster': ([c for c, l in zip(elec, lab) if l == big], [c for c, l in zip(elec, lab) if l != big]),
        'cross_domain': ([elec[i] for i in perm[:h]], traf[:h]),
    }
def stats(new, ref):
    rel = (new - ref) / ref
    return dict(mean_rel=float(rel.mean()), harmed2=float((rel > .02).mean()), harmed5=float((rel > .05).mean()),
                harmed10=float((rel > .10).mean()), improved2=float((rel < -.02).mean()), worst=float(rel.max()), best=float(rel.min()))
res = []
for seed in range(3):
    for sname, (I, G) in splits(seed).items():
        t = time.time(); p0 = init(np.random.default_rng(seed))
        M1 = fedavg(p0, I, R, np.random.default_rng(10 + seed), lr=LR)
        noj = fedavg(M1, I, R, np.random.default_rng(20 + seed), lr=LR)
        noj2 = fedavg(M1, I, R, np.random.default_rng(30 + seed), lr=LR)
        join = fedavg(M1, I + G, R, np.random.default_rng(20 + seed), lr=LR)
        join2x = fedavg(M1, I + G, 2 * R, np.random.default_rng(40 + seed), lr=LR)
        scratch = fedavg(p0, I + G, 2 * R, np.random.default_rng(50 + seed), lr=LR)
        e = {k: evalall(v, I) for k, v in dict(M1=M1, noj=noj, noj2=noj2, join=join, join2x=join2x, scratch=scratch).items()}
        g = {k: evalall(v, G) for k, v in dict(M1=M1, join=join, scratch=scratch).items()}
        row = dict(seed=seed, split=sname, nI=len(I), nG=len(G),
                   inc_mse={k: float(v.mean()) for k, v in e.items()}, new_mse={k: float(v.mean()) for k, v in g.items()},
                   noise=stats(e['noj2'], e['noj']), join_vs_nojoin=stats(e['join'], e['noj']), join2x_vs_nojoin=stats(e['join2x'], e['noj']),
                   scratch_vs_nojoin=stats(e['scratch'], e['noj']), join_vs_M1=stats(e['join'], e['M1']), nojoin_vs_M1=stats(e['noj'], e['M1']),
                   newcomer_join_vs_zeroshot=stats(g['join'], g['M1']),
                   per_site=dict(noj=e['noj'].tolist(), join=e['join'].tolist(), M1=e['M1'].tolist(), scratch=e['scratch'].tolist()))
        res.append(row)
        print(f"seed {seed} {sname:13s} nI {len(I)} nG {len(G)} sec {time.time()-t:.0f}", flush=True)
        for k in ('noise', 'join_vs_nojoin', 'join2x_vs_nojoin', 'scratch_vs_nojoin', 'join_vs_M1', 'nojoin_vs_M1'):
            s = row[k]; print(f"   {k:18s} mean {s['mean_rel']:+.4f}  harmed>2% {s['harmed2']:.3f}  >5% {s['harmed5']:.3f}  >10% {s['harmed10']:.3f}  improved>2% {s['improved2']:.3f}  worst {s['worst']:+.3f}", flush=True)
        print(f"   incumbent mean MSE {row['inc_mse']}", flush=True)
        print(f"   newcomer mean MSE {row['new_mse']}", flush=True)
        json.dump(res, open(out + '/e1.json', 'w'))
