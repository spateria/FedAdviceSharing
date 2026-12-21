import numpy as np, sys
from scipy.stats import spearmanr
d = np.load(sys.argv[1], allow_pickle=True); Z, B = d['Z'], d['B']; NB = 16; side = 4; NC = 1 << NB
PRESS = []
for i in range(NB):
    m = 1 << i; r, c = divmod(i, side)
    for dr, dc in ((0, 1), (1, 0), (0, -1), (-1, 0)):
        if 0 <= r + dr < side and 0 <= c + dc < side: m |= 1 << ((r + dr) * side + c + dc)
    PRESS.append(m)
PRESS = np.array(PRESS)
dist = np.full(NC, -1, np.int64); dist[0] = 0; fr = np.array([0]); k = 0
while len(fr):
    k += 1; nb = np.unique((fr[:, None] ^ PRESS[None]).ravel()); nb = nb[dist[nb] < 0]; dist[nb] = k; fr = nb
print('reachable patterns', (dist >= 0).sum(), 'max presses', dist.max())
bits = lambda c: ((np.asarray(c)[:, None] >> np.arange(NB)) & 1).sum(1)
band = np.digitize(bits(Z), [7, 8, 9])
T = dist[Z[:, None] ^ Z[None, :]]
cross = (band[:, None] != band[None, :]) & (T >= 0) & ~np.eye(len(Z), dtype=bool)
same = (band[:, None] == band[None, :]) & (T >= 0) & ~np.eye(len(Z), dtype=bool)
ncov = d['COV'][Z].sum(1)
print('Z per band', np.bincount(band), 'covered-by-k agents', np.bincount(ncov))
print('reachable cross pairs', cross.sum(), 'same-band', same.sum())
def rep(name, E, mask):
    f = np.isfinite(E) & mask; t = T[f]; e = E[f]
    rho = spearmanr(e, t)[0]; bias = np.median(e - t)
    bins = [(1, 2), (3, 4), (5, 6), (7, 8), (9, 12)]
    mb = ' '.join(f'{lo}-{hi}:{np.median(e[(t >= lo) & (t <= hi)]):.1f}' if ((t >= lo) & (t <= hi)).any() else f'{lo}-{hi}:-' for lo, hi in bins)
    print(f'{name:28s} finite {f.sum()/mask.sum():.2f} rho {rho:.3f} med(est-true) {bias:+.1f}  median est by true presses {mb}')
for nm, key in [('fed one-hop D0', 'D0'), ('fed chained Dst', 'Dst'), ('pooled one-hop Dc0', 'Dc0'), ('pooled chained Dcst', 'Dcst')]:
    rep(nm + ' cross', d[key], cross); rep(nm + ' same', d[key], same)
# unreachable pairs: how many finite entries (cross-class leakage), and their estimate size
unr = (T < 0) & ~np.eye(len(Z), dtype=bool)
for key in ['D0', 'Dst', 'Dc0', 'Dcst']:
    E = d[key]; f = np.isfinite(E) & unr; print(f'{key}: finite on unreachable {f.sum()/unr.sum():.2f}, median est {np.median(E[f]):.1f}; finite on reachable {(np.isfinite(E) & (T>=0) & ~np.eye(len(Z),dtype=bool)).mean():.2f}')
# D0 on cross pairs by number of holders covering both configurations
E = d['D0']; both = np.minimum(ncov[:, None], ncov[None, :])
for k in (1, 2, 3, 4):
    m = cross & np.isfinite(E) & (both == k)
    if m.sum() > 20: print(f'D0 cross, min-cover {k}: n {m.sum()} rho {spearmanr(E[m], T[m])[0]:.3f} med bias {np.median(E[m]-T[m]):+.1f}')
# truth-ordering: how often does the estimate order a pair of pairs correctly, by truth gap
