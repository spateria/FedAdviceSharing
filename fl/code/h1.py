# Hopping test: labels at one end of a chain of client groups, unlabelled groups in between, target at the far end.
import sys, json, time, gzip, glob, textwrap, numpy as np, pandas as pd
S = sys.argv[1]; DS = sys.argv[2]; TH = float(sys.argv[3]) if len(sys.argv) > 3 else 0.0
full = open(S + '/code/u1.py').read(); head = full.split("if DS == 'c24':")[0].replace("(Pt.max(1) > 0.7)", "(Pt.max(1) > TH)")
sys.argv = [sys.argv[0], S, DS]; exec(head)
class U:
    def __init__(self, Xtr, ytr, Xte, yte): self.raw = {'tr': (Xtr, ytr.astype(np.int64)), 'te': (Xte, yte.astype(np.int64))}
def chunk(idx, k, rng): idx = rng.permutation(idx); return [idx[i::k] for i in range(k)]
def build(seed):
    rng = np.random.default_rng(seed)
    if DS == 'rot':
        from scipy.ndimage import rotate
        D = S + '/data/fmnist/'; rd = lambda f, o: np.frombuffer(gzip.open(D + f).read(), np.uint8, offset=o)
        X = rd('train-images-idx3-ubyte.gz', 16).reshape(-1, 28, 28).astype(np.float32) / 255; Y = rd('train-labels-idx1-ubyte.gz', 8)
        perm = rng.permutation(len(Y)); st = []; o = 0
        for ang in (0, 15, 30, 45, 60):
            g = []
            for k in range(8):
                i = perm[o:o + 600]; o += 600; x = X[i] if ang == 0 else rotate(X[i], ang, axes=(1, 2), reshape=False, order=1)
                x = x.reshape(600, -1); g.append(U(x[:450], Y[i][:450], x[450:], Y[i][450:]))
            st.append(g)
        return st, 784, 10, ['0 deg', '15', '30', '45', '60 deg']
    if DS.startswith('ptb'):
        X = np.load(S + '/out/ptb_X.npy'); m_ = pd.read_csv(S + '/out/ptb_meta.csv'); f = m_.strat_fold.values; y = m_.y.values
        if DS == 'ptb_age': key = m_.age.values; bins = [(0, 40), (40, 50), (50, 60), (60, 70), (70, 200)]; names = ['<40', '40s', '50s', '60s', '70+']
        else: key = m_.year.values; bins = [(1984, 1990), (1990, 1993), (1993, 1996), (1996, 1999), (1999, 2002)]; names = ['84-89', '90-92', '93-95', '96-98', '99-01']
        if DS.endswith('_rev'): bins = bins[::-1]; names = names[::-1]
        st = []
        for lo, hi in bins:
            idx = np.flatnonzero((key >= lo) & (key < hi)); g = []
            for c in chunk(idx, 6, rng): g.append(U(X[c][f[c] <= 6], y[c][f[c] <= 6], X[c][f[c] >= 7], y[c][f[c] >= 7]))
            st.append(g)
        return st, X.shape[1], 2, names
    if DS.startswith('c24'):
        info = pd.read_csv(S + '/out/c24_sites.csv').set_index('pid'); order = ['18-29', '30-37', '38-52', '53+']
        if DS.endswith('_rev'): order = order[::-1]
        st = {a: [] for a in order}
        for fn in sorted(glob.glob(S + '/out/c24/*.npz')):
            d = np.load(fn); pid = fn[-8:-4]; r = np.random.default_rng(int(pid[1:])); Xa, ya, t = d['X'], d['y'], d['t']; blk = t // 30; ub = np.unique(blk); q = r.random(len(ub))
            part = dict(zip(ub, np.where(q < .7, 0, np.where(q < .8, 1, 2)))); s = np.array([part[b] for b in blk]); st[info.loc[pid, 'age']].append(U(Xa[s == 0], ya[s == 0], Xa[s == 2], ya[s == 2]))
        return [st[a] for a in order], 24, 4, order
stages0, F, C, NAMES = build(0); m = M(F, C); res = []; print(DS, 'stages', NAMES, 'clients per stage', [len(g) for g in stages0], 'threshold', TH, flush=True)
RS, RA = 400, 150
for seed in range(3):
    stages, _, _, _ = build(seed); src = stages[0]; tgt = stages[-1]; mid = stages[1:-1]; allu = [u for g in stages for u in g]; normalise(allu, src); t0 = time.time()
    k = min(8, len(src)); p0 = m.init(np.random.default_rng(seed)); M0 = fed(m, p0, src, [], RS, 10 + seed, 0.05, 'sup', mm=k)
    nh = len(stages) - 1; tot = RA * nh; out = {}
    def rec(name, p): out[name] = dict(target=float(m.errs(p, tgt).mean()), source=float(m.errs(p, src).mean()), stages=[float(m.errs(p, g).mean()) for g in stages])
    rec('source_only', M0)
    rec('direct', fed(m, M0, [], tgt, tot, 20 + seed, 0.02, 'pseudo', mm=8))
    p = M0
    for i, g in enumerate(stages[1:]): p = fed(m, p, [], g, RA, 30 + seed + i, 0.02, 'pseudo', mm=8)
    rec('hop', p)
    rec('all_at_once', fed(m, M0, [], [u for g in stages[1:] for u in g], tot, 40 + seed, 0.02, 'pseudo', mm=8))
    p = M0
    for i, g in enumerate(stages[1:]): p = fed(m, p, src, g, RA, 50 + seed + i, 0.02, 'pseudo', mm=8)
    rec('hop_source_stays', p)
    rec('direct_source_stays', fed(m, M0, src, tgt, tot, 60 + seed, 0.02, 'pseudo', mm=8))
    rec('oracle_labels', fed(m, M0, src + tgt, [], tot, 70 + seed, 0.02, 'sup', mm=8))
    res.append(out); json.dump(dict(names=NAMES, th=TH, runs=res), open(S + f'/out/h1_{DS}_{TH}.json', 'w'))
    print(f'seed {seed} {time.time()-t0:.0f}s', flush=True)
    for a, v in out.items(): print(f"   {a:20s} target err {v['target']:.3f} | source err {v['source']:.3f} | per stage " + ' '.join(f'{x:.3f}' for x in v['stages']), flush=True)
print('MEAN over seeds'); 
for a in res[0]: print(f"   {a:20s} target {np.mean([r[a]['target'] for r in res]):.3f}  source {np.mean([r[a]['source'] for r in res]):.3f}")
