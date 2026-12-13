# Stabilised protocol: cosine learning-rate decay, equal expected participation for incumbents, seed-noise controls.
import sys, json, time, numpy as np
from sklearn.cluster import KMeans
sys.path.insert(0, sys.argv[1]); from fedlib import *
out = sys.argv[2]
def fed(p, clients, rounds, seed, lr0, m=20, E=10, track=None):
    rng = np.random.default_rng(seed); hist = []
    for r in range(rounds):
        lr = lr0 * 0.5 * (1 + np.cos(np.pi * r / rounds))
        sel = rng.choice(len(clients), m, replace=False)
        p = np.mean([local_train(p, clients[i], E, lr, rng) for i in sel], axis=0)
        if track is not None and r >= rounds - 10: hist.append(evalall(p, track))
    return (p, np.array(hist)) if track is not None else p
elec = load(out + '/electricity.npy', 'E')
traf = load(out + '/traffic.npy', 'T', limit=300, rng=np.random.default_rng(7))
def profile(c):
    z = c.z[:len(c.tr) // 168 * 168]; return z.reshape(-1, 168).mean(0)
lab = KMeans(2, n_init=10, random_state=0).fit_predict(np.array([profile(c) for c in elec])); big = np.argmax(np.bincount(lab))
def splits(seed):
    perm = np.random.default_rng(seed).permutation(len(elec)); h = len(elec) // 2
    return {'random': ([elec[i] for i in perm[:h]], [elec[i] for i in perm[h:]]),
            'shape_cluster': ([c for c, l in zip(elec, lab) if l == big], [c for c, l in zip(elec, lab) if l != big]),
            'cross_domain': ([elec[i] for i in perm[:h]], traf[:h])}
def stats(new, ref):
    rel = (new - ref) / ref
    return dict(mean=float(rel.mean()), h2=float((rel > .02).mean()), h5=float((rel > .05).mean()), h10=float((rel > .10).mean()),
                i2=float((rel < -.02).mean()), worst=float(rel.max()), p95=float(np.quantile(rel, .95)))
res = []
for seed in range(2):
    for sname, (I, G) in splits(seed).items():
        t = time.time(); p0 = init(np.random.default_rng(seed)); ratio = (len(I) + len(G)) / len(I)
        M1, hist = fed(p0, I, 600, 10 + seed, .05, track=I)
        M1b = fed(p0, I, 600, 11 + seed, .05)
        nojA = fed(M1, I, 300, 20 + seed, .02); nojB = fed(M1, I, 300, 21 + seed, .02)
        joinA = fed(M1, I + G, int(300 * ratio), 30 + seed, .02); joinB = fed(M1, I + G, int(300 * ratio), 31 + seed, .02)
        scr = fed(p0, I + G, int(600 * ratio), 40 + seed, .05)
        e = {k: evalall(v, I) for k, v in dict(M1=M1, M1b=M1b, nojA=nojA, nojB=nojB, joinA=joinA, joinB=joinB, scr=scr).items()}
        g = {k: evalall(v, G) for k, v in dict(M1=M1, joinA=joinA, scr=scr).items()}
        churn = float((hist.std(0) / hist.mean(0)).mean())
        row = dict(seed=seed, split=sname, nI=len(I), nG=len(G), churn_last10=churn,
                   inc={k: float(v.mean()) for k, v in e.items()}, new={k: float(v.mean()) for k, v in g.items()},
                   noise_scratch=stats(e['M1b'], e['M1']), noise_cont=stats(e['nojB'], e['nojA']),
                   joinA_vs_noj=stats(e['joinA'], e['nojA']), joinB_vs_noj=stats(e['joinB'], e['nojA']),
                   joinA_vs_M1=stats(e['joinA'], e['M1']), noj_vs_M1=stats(e['nojA'], e['M1']), scr_vs_M1=stats(e['scr'], e['M1']),
                   per_site={k: v.tolist() for k, v in e.items()})
        res.append(row); json.dump(res, open(out + '/e2.json', 'w'))
        print(f"seed {seed} {sname:13s} nI {len(I)} nG {len(G)} sec {time.time()-t:.0f} per-site churn over last 10 rounds (cv) {churn:.4f}", flush=True)
        for k in ('noise_scratch', 'noise_cont', 'joinA_vs_noj', 'joinB_vs_noj', 'joinA_vs_M1', 'noj_vs_M1', 'scr_vs_M1'):
            s = row[k]; print(f"   {k:14s} mean {s['mean']:+.4f}  worse>2% {s['h2']:.3f}  >5% {s['h5']:.3f}  >10% {s['h10']:.3f}  better>2% {s['i2']:.3f}  p95 {s['p95']:+.3f}  worst {s['worst']:+.3f}", flush=True)
        print("   incumbent mean MSE", {k: round(v, 4) for k, v in row['inc'].items()}, flush=True)
        print("   newcomer mean MSE", {k: round(v, 4) for k, v in row['new'].items()}, flush=True)
