# Tuning sweep for the incumbent-only federated model M1 on bearings (fixes M1 far above centralised).
# Same sites and splits as exp_join.py pad. Reports M1 error per site and pooled-weighted, and the centralised reference
# with the same total SGD steps. Usage: python -I tune_m1.py <root> <split> <seed> <lr> <rounds> [local_steps] [k]
import sys, os, json, time, subprocess, glob, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fedcore import CNN1D, Site, Fed, DEV
R0, SPLIT, SEED, LR, R1 = sys.argv[1], sys.argv[2], int(sys.argv[3]), float(sys.argv[4]), int(sys.argv[5])
LS = int(sys.argv[6]) if len(sys.argv) > 6 else 10; K = int(sys.argv[7]) if len(sys.argv) > 7 else 8
commit = subprocess.run(['git', '-C', R0, 'rev-parse', '--short', 'HEAD'], capture_output=True, text=True).stdout.strip()
out = f'{R0}/results/pad_tune'; os.makedirs(out, exist_ok=True); tag = f'{SPLIT}_s{SEED}_lr{LR}_r{R1}_ls{LS}_k{K}'
log = dict(cmd=' '.join(sys.argv), commit=commit, start=time.strftime('%Y-%m-%dT%H:%M:%S')); print(log, flush=True)
B = {f.split('/')[-1][:-4]: dict(np.load(f)) for f in sorted(glob.glob(f'{R0}/data/cache/pad_raw/*.npz'))}
cls = lambda b: 0 if b.startswith('K0') else 1 if b.startswith('KA') else 2
Hh = sorted(b for b in B if b.startswith('K0')); A_ = sorted(b for b in B if b.startswith('KA')); I_ = sorted(b for b in B if b.startswith('KI'))
groups = [[Hh[g]] + A_[g::6] + I_[g::6] for g in range(6)]; conds = sorted(set(B[Hh[0]]['cond'])); slow = [c for c in conds if c.startswith('N09')][0]
raw = []
for g in range(6):
    for c in conds:
        Xs, ys, ms = [], [], []
        for b in groups[g]:
            k = B[b]['cond'] == c; Xs.append(B[b]['X'][k]); ys += [cls(b)] * int(k.sum()); ms.append(B[b]['meas'][k])
        Xs = torch.from_numpy(np.concatenate(Xs))[:, None]; ys = torch.tensor(ys); ms = np.concatenate(ms); tr = torch.from_numpy(ms <= 14); te = torch.from_numpy(ms >= 17)
        raw.append(dict(Xtr=Xs[tr], ytr=ys[tr], Xte=Xs[te], yte=ys[te], g=g, cond=c))
del B
perm = np.random.default_rng(SEED).permutation(len(raw)); h = len(raw) // 2
Ii = {'random_half': list(perm[:h]), 'new_machines': [i for i, s in enumerate(raw) if s['g'] < 3],
      'slow_speed_joins': [i for i, s in enumerate(raw) if s['cond'] != slow]}[SPLIT]
Xi = torch.cat([raw[i]['Xtr'] for i in Ii]).float(); mu = Xi.mean(); sd = Xi.std() + 1e-6; del Xi
mk = lambda x: ((x.float() - mu) / sd).to(DEV)
I = [Site(mk(raw[i]['Xtr']), raw[i]['ytr'].to(DEV), mk(raw[i]['Xte']), raw[i]['yte'].to(DEV)) for i in Ii]
F = Fed(CNN1D(1, 3), 3, steps=LS); k = min(K, len(I)); nI = np.array([len(u.yte) for u in I]); t0 = time.time()
p0 = F.init(SEED); M1, _ = F.fed(p0, I, [], R1, 10 + SEED, LR, k); e = F.errs(M1, I)
cen = F.central(p0, I, R1 * k * LS, 10 + SEED, LR); ec = F.errs(cen, I)
res = dict(log=log, split=SPLIT, seed=SEED, lr=LR, rounds=R1, local_steps=LS, k=k, M1=float(np.average(e, weights=nI)), M1_worst=float(e.max()),
           central=float(np.average(ec, weights=nI)), per_site=e.tolist(), sec=time.time() - t0)
print(f"{tag}: M1 {res['M1']:.4f} (worst site {res['M1_worst']:.3f}) central {res['central']:.4f} [{res['sec']:.0f}s]", flush=True)
json.dump(res, open(f'{out}/{tag}.json', 'w')); print('DONE', flush=True)
