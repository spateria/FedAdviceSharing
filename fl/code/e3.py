# Capacity check: does harm to incumbents persist with a 4x wider model?
import sys, json, time, numpy as np
from sklearn.cluster import KMeans
sys.path.insert(0, sys.argv[1]); from fedlib import *
out, sname = sys.argv[2], sys.argv[3]
def fed(p, clients, rounds, seed, lr0, m=20, E=10):
    rng = np.random.default_rng(seed)
    for r in range(rounds):
        lr = lr0 * 0.5 * (1 + np.cos(np.pi * r / rounds))
        p = np.mean([local_train(p, clients[i], E, lr, rng) for i in rng.choice(len(clients), m, replace=False)], axis=0)
    return p
elec = load(out + '/electricity.npy', 'E'); traf = load(out + '/traffic.npy', 'T', limit=300, rng=np.random.default_rng(7))
def profile(c):
    z = c.z[:len(c.tr) // 168 * 168]; return z.reshape(-1, 168).mean(0)
lab = KMeans(2, n_init=10, random_state=0).fit_predict(np.array([profile(c) for c in elec])); big = np.argmax(np.bincount(lab))
perm = np.random.default_rng(0).permutation(len(elec)); h = len(elec) // 2
I, G = {'shape_cluster': ([c for c, l in zip(elec, lab) if l == big], [c for c, l in zip(elec, lab) if l != big]),
        'cross_domain': ([elec[i] for i in perm[:h]], traf[:h])}[sname]
t = time.time(); p0 = init(np.random.default_rng(0)); ratio = (len(I) + len(G)) / len(I)
M1 = fed(p0, I, 600, 10, .05); noj = fed(M1, I, 300, 20, .02); join = fed(M1, I + G, int(300 * ratio), 30, .02)
e = {k: evalall(v, I) for k, v in dict(M1=M1, noj=noj, join=join).items()}
rel = (e['join'] - e['noj']) / e['noj']
print(f"HID {HID} {sname} nI {len(I)} nG {len(G)} sec {time.time()-t:.0f}")
print("  incumbent mean MSE", {k: round(float(v.mean()), 4) for k, v in e.items()})
print(f"  join vs no-join: mean {rel.mean():+.4f}  worse>2% {(rel>.02).mean():.3f}  >5% {(rel>.05).mean():.3f}  >10% {(rel>.10).mean():.3f}  worst {rel.max():+.3f}")
print("  newcomer mean MSE M1 %.4f join %.4f" % (evalall(M1, G).mean(), evalall(join, G).mean()))
