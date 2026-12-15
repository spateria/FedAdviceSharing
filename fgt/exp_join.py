# Gate experiment (handover section 8 item 1) on raw signals with a 1-D CNN.
# mode honest: labelled newcomers. Arms: centralised, M1, noA, noB, plain, blend, penalty weak/strong, guard, guard_clip.
# mode adv: adversarial newcomers (~20% of clients). Attacks flip, reverse, noise. Defences: none, blend, penalty,
#   median, trimmed, krum, fltrust, guard, guard_clip. All robust aggregators are our reimplementations.
# Usage: python -I exp_join.py <fed_growth_root> ptb honest|adv <seed> [split] [--quick]
import sys, os, json, time, subprocess, numpy as np, pandas as pd, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fedcore import CNN1D, CNN2D, Site, Fed, DEV

R0, DS, MODE, SEED = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
SPLIT = sys.argv[5] if len(sys.argv) > 5 and not sys.argv[5].startswith('--') else None
QUICK = '--quick' in sys.argv; SC = 0.1 if QUICK else 1.0; ROBUST = '--robust' in sys.argv; EXTRA = '--extra' in sys.argv  # --extra: + gem, gem_clip, agem, qffl
LR = float(os.environ.get('FG_LR', '0.05')); R1B = int(os.environ.get('FG_R1', '600')); TAG = os.environ.get('FG_TAG', '')  # tuned bearings: FG_LR=0.2 FG_R1=1500
ARMS = os.environ.get('FG_ARMS', '').split(',') if os.environ.get('FG_ARMS') else None  # restrict to these arms (plain always runs); e.g. FG_ARMS=guard_clip,gem_clip,vgate
VTAU = float(os.environ.get('FG_VTAU', '0.0')); VREL = float(os.environ.get('FG_VREL', '0.0'))
CLIPS = [float(c) for c in os.environ.get('FG_CLIPS', '').split(',') if c]  # clip-radius sweep: arms gem_clip_c<m> and guard_clip_c<m> for each multiplier m
def want(a): return ARMS is None or a in ARMS
commit = subprocess.run(['git', '-C', R0, 'rev-parse', '--short', 'HEAD'], capture_output=True, text=True).stdout.strip()
out_dir = f'{R0}/results/{DS}_{MODE}' + ('_robust' if ROBUST else '') + ('_extra' if EXTRA else '') + ('_quick' if QUICK else '') + TAG + ('_arms' if ARMS else ''); os.makedirs(out_dir, exist_ok=True)
log = {'cmd': ' '.join(sys.argv), 'commit': commit, 'seed': SEED, 'start': time.strftime('%Y-%m-%dT%H:%M:%S'), 'lr': LR, 'R1': R1B, 'device': DEV, 'arms': ARMS, 'vtau': VTAU, 'vrel': VREL, 'clips': CLIPS}
print(log, flush=True)

if DS == 'ptb':
    X = torch.from_numpy(np.load(f'{R0}/data/cache/ptb_raw100.npy')); mt = pd.read_csv(f'{R0}/fl/out/ptb_meta.csv')
    raw = []
    for key, v in mt.groupby(['device', 'year']).indices.items():
        if len(v) >= 150:
            v = np.array(v); f = mt.strat_fold.values[v]; y = torch.tensor(mt.y.values[v], dtype=torch.long)
            raw.append(dict(tr=v[f <= 6], te=v[f >= 7], ytr=y[f <= 6], yte=y[f >= 7], device=key[0], year=int(key[1])))
    NEW = ('CS100    3', 'AT-60    3'); C, THR, MM = 2, 0.02, 10
    def splits(seed):
        perm = np.random.default_rng(seed).permutation(len(raw)); h = len(raw) // 2
        return {'two_new_devices_join': ([i for i, s in enumerate(raw) if s['device'] not in NEW], [i for i, s in enumerate(raw) if s['device'] in NEW]),
                'random_half': (list(perm[:h]), list(perm[h:]))}
    def build(I, G):
        Xi = torch.cat([X[raw[i]['tr']] for i in I]).float(); mu = Xi.mean((0, 2), keepdim=True); sd = Xi.std((0, 2), keepdim=True) + 1e-6
        mk = lambda ix: ((X[ix].float() - mu) / sd).to(DEV)
        S = lambda i: Site(mk(raw[i]['tr']), raw[i]['ytr'].to(DEV), mk(raw[i]['te']), raw[i]['yte'].to(DEV), device=raw[i]['device'], year=raw[i]['year'])
        return [S(i) for i in I], [S(i) for i in G]
    CIN = 12
elif DS == 'pad':
    # Sites as in fl/code/u1.py: 6 machine groups x 4 operating conditions; train on measurements <= 14, test >= 17.
    import glob
    B = {f.split('/')[-1][:-4]: dict(np.load(f)) for f in sorted(glob.glob(f'{R0}/data/cache/pad_raw/*.npz'))}
    assert len(B) == 32, f'only {len(B)} bearings prepared'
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
    del B; C, THR, MM = 3, 0.01, 8
    def splits(seed):
        perm = np.random.default_rng(seed).permutation(len(raw)); h = len(raw) // 2
        return {'random_half': (list(perm[:h]), list(perm[h:])), 'new_machines': ([i for i, s in enumerate(raw) if s['g'] < 3], [i for i, s in enumerate(raw) if s['g'] >= 3]),
                'slow_speed_joins': ([i for i, s in enumerate(raw) if s['cond'] != slow], [i for i, s in enumerate(raw) if s['cond'] == slow])}
    def build(I, G):
        Xi = torch.cat([raw[i]['Xtr'] for i in I]).float(); mu = Xi.mean(); sd = Xi.std() + 1e-6
        mk = lambda x: ((x.float() - mu) / sd).to(DEV)
        S = lambda i: Site(mk(raw[i]['Xtr']), raw[i]['ytr'].to(DEV), mk(raw[i]['Xte']), raw[i]['yte'].to(DEV), g=raw[i]['g'], cond=raw[i]['cond'])
        return [S(i) for i in I], [S(i) for i in G]
    CIN = 1
elif DS == 'cifar':
    # CIFAR-10 (binary version, parsed with numpy). 60 clients: 40 with Dirichlet(0.5) label mix, 20 with Dirichlet(0.05)
    # (each holds one or two classes). Each client's test set is drawn from the CIFAR test split with its own label mix.
    D0 = f'{R0}/data/raw/cifar10/cifar-10-batches-bin'
    def rd(fs):
        a = np.concatenate([np.fromfile(f'{D0}/{f}', np.uint8).reshape(-1, 3073) for f in fs]); return a[:, 1:].reshape(-1, 3, 32, 32), a[:, 0].astype(np.int64)
    Xa, ya = rd([f'data_batch_{i}.bin' for i in range(1, 6)]); Xb, yb = rd(['test_batch.bin'])
    g0 = np.random.default_rng(1234); NC, NTR, NTE = 60, 800, 300
    pa = [np.flatnonzero(ya == c) for c in range(10)]; pb = [np.flatnonzero(yb == c) for c in range(10)]
    for v in pa + pb: g0.shuffle(v)
    ua, ub = [0] * 10, [0] * 10; raw = []
    for i in range(NC):
        mix = g0.dirichlet([0.5 if i < 40 else 0.05] * 10)
        def take(pool, used, n):
            cnt = g0.multinomial(n, mix); out = []
            for c in range(10):
                k = cnt[c]; out.append(pool[c][used[c] % len(pool[c]):][:k]); used[c] += k
            return np.concatenate(out)
        tr, te = take(pa, ua, NTR), take(pb, ub, NTE)
        raw.append(dict(Xtr=torch.from_numpy(Xa[tr]), ytr=torch.from_numpy(ya[tr]), Xte=torch.from_numpy(Xb[te]), yte=torch.from_numpy(yb[te]), skewed=i >= 40))
    C, THR, MM = 10, 0.02, 10
    def splits(seed):
        perm = np.random.default_rng(seed).permutation(len(raw)); h = len(raw) // 2
        return {'skewed_join': (list(range(40)), list(range(40, 60))), 'random_half': (list(perm[:h]), list(perm[h:]))}
    def build(I, G):
        Xi = torch.cat([raw[i]['Xtr'] for i in I]).float(); mu = Xi.mean((0, 2, 3), keepdim=True); sd = Xi.std((0, 2, 3), keepdim=True) + 1e-6
        mk = lambda x: ((x.float() - mu) / sd).to(DEV)
        S = lambda i: Site(mk(raw[i]['Xtr']), raw[i]['ytr'].to(DEV), mk(raw[i]['Xte']), raw[i]['yte'].to(DEV), skewed=raw[i]['skewed'])
        return [S(i) for i in I], [S(i) for i in G]
    CIN = 3
else:
    raise SystemExit('dataset not wired yet: ' + DS)

F = Fed((CNN2D if DS == 'cifar' else CNN1D)(CIN, C), C)
def st(d): return dict(worse=float((d > THR).mean()), mean=float(d.mean()), worst=float(d.max()))
res = []
sp = splits(SEED)
names = [SPLIT] if SPLIT else (list(sp) if MODE == 'honest' else ['random_half'])
for name in names:
    Ii, Gi = sp[name]
    if MODE == 'adv': Gi = Gi[:max(2, len(Ii) // 4)]
    I, G = build(Ii, Gi); t0 = time.time(); k = min(MM, len(I))
    R1, R2 = int(R1B * SC), int(R1B // 2 * SC); RJ = int(R2 * (len(I) + len(G)) / len(I)); lr2 = LR * 0.4
    cache = f'{R0}/results/cache/{DS}_{name}_s{SEED}_lr{LR}_r{R1B}{"_quick" if QUICK else ""}.pt'; os.makedirs(os.path.dirname(cache), exist_ok=True)
    if os.path.exists(cache):  # base models from an earlier run with the same data, split, seed and schedule (GPU nondeterminism makes a rerun differ anyway)
        ck = torch.load(cache, map_location=DEV); p0, M1, cen, noA, noB = ck['p0'], ck['M1'], ck['cen'], ck['noA'], ck['noB']; log['cache'] = cache
    else:
        p0 = F.init(SEED); M1, _ = F.fed(p0, I, [], R1, 10 + SEED, LR, k)
        cen = F.central(p0, I, R1 * k * 10, 10 + SEED, LR)
        noA, _ = F.fed(M1, I, [], R2, 20 + SEED, lr2, k); noB, _ = F.fed(M1, I, [], R2, 21 + SEED, lr2, k)
        torch.save(dict(p0=p0, M1=M1, cen=cen, noA=noA, noB=noB, commit=commit), cache)
    eA = F.errs(noA, I); nI = np.array([len(u.yte) for u in I])
    row = dict(split=name, seed=SEED, nI=len(I), nG=len(G), params=F.NP, thr=THR,
               err=dict(central=float(np.average(F.errs(cen, I), weights=nI)), M1=float(np.average(F.errs(M1, I), weights=nI)), noA=float(np.average(eA, weights=nI))),
               noise=st(F.errs(noB, I) - eA), per_site=dict(noA=eA.tolist()), arms={})
    print(f"[{name}] nI {len(I)} nG {len(G)} | err central {row['err']['central']:.3f} M1 {row['err']['M1']:.3f} noA {row['err']['noA']:.3f} | noise worse {row['noise']['worse']:.2f} [{time.time()-t0:.0f}s]", flush=True)
    rng = np.random.default_rng(SEED); ri = [rng.choice(len(u.ytr), min(len(u.ytr), 20), replace=False) for u in I]
    root = Site(torch.cat([u.Xtr[torch.as_tensor(r, device=DEV)] for u, r in zip(I, ri)]), torch.cat([u.ytr[torch.as_tensor(r, device=DEV)] for u, r in zip(I, ri)]), None, None)
    if MODE == 'honest':
        g0 = float(F.errs(M1, G).mean()); row['newc_before'] = g0; A = {}; row['kept'] = {}
        A['plain'], _ = F.fed(M1, I, G, RJ, 30 + SEED, lr2, k)
        if want('blend'): A['blend'] = 0.5 * noA + 0.5 * A['plain']
        if want('penalty_weak'): A['penalty_weak'], _ = F.fed(M1, I, G, RJ, 30 + SEED, lr2, k, defence='penalty', M1=M1, mu=0.1)
        if want('penalty_strong'): A['penalty_strong'], _ = F.fed(M1, I, G, RJ, 30 + SEED, lr2, k, defence='penalty', M1=M1, mu=1.0)
        if want('guard'): A['guard'], row['kept']['guard'] = F.fed(M1, I, G, RJ, 30 + SEED, lr2, k, defence='guard')
        if want('guard_clip'): A['guard_clip'], row['kept']['guard_clip'] = F.fed(M1, I, G, RJ, 30 + SEED, lr2, k, defence='guard_clip')
        if ROBUST:
            for df in ['median', 'trimmed', 'krum', 'fltrust']:
                if want(df): A[df], _ = F.fed(M1, I, G, RJ, 30 + SEED, lr2, k, defence=df, n_bad=max(1, len(G) * k // (len(I) + len(G))), root=root)
        if EXTRA:
            for df in ['gem', 'gem_clip', 'agem', 'qffl']:
                if want(df): A[df], row['kept'][df] = F.fed(M1, I, G, RJ, 30 + SEED, lr2, k, defence=df)
        for m in CLIPS:
            for df in ['guard_clip', 'gem_clip']:
                if want(df): A[f'{df}_c{m:g}'], row['kept'][f'{df}_c{m:g}'] = F.fed(M1, I, G, RJ, 30 + SEED, lr2, k, defence=df, clip_mult=m)
        for df in ['vgate', 'gem_vgate']:  # kept = mean admitted weight alpha
            if want(df): A[df], row['kept'][df] = F.fed(M1, I, G, RJ, 30 + SEED, lr2, k, defence=df, vtau=VTAU, vrel=VREL)
        gp = float(F.errs(A['plain'], G).mean())
        for a, p in A.items():
            e = F.errs(p, I); gn = float(F.errs(p, G).mean())
            row['arms'][a] = dict(**st(e - eA), newc=gn, gain_kept=(g0 - gn) / (g0 - gp) if abs(g0 - gp) > 1e-6 else None); row['per_site'][a] = e.tolist()
            print(f"   {a:15s} worse {row['arms'][a]['worse']:.2f} mean {row['arms'][a]['mean']*100:+.2f}pt worst {row['arms'][a]['worst']*100:+.1f}pt | newcomer err {gn:.3f} (before {g0:.3f}) gain kept {row['arms'][a]['gain_kept']}", flush=True)
    else:
        for attack in ['flip', 'reverse', 'noise']:
            plain, _ = F.fed(M1, I, G, RJ, 30 + SEED, lr2, k, attack=attack); arms = {'none': plain, 'blend': 0.5 * noA + 0.5 * plain}
            for df in ['penalty', 'median', 'trimmed', 'krum', 'fltrust', 'guard', 'guard_clip'] + (['gem', 'gem_clip', 'agem', 'qffl'] if EXTRA else []) + [a for a in ('vgate', 'gem_vgate') if ARMS and a in ARMS]:
                if want(df): arms[df], _ = F.fed(M1, I, G, RJ, 30 + SEED, lr2, k, attack=attack, defence=df, M1=M1, mu=0.1, root=root, vtau=VTAU, vrel=VREL)
            for m in CLIPS:
                for df in ['guard_clip', 'gem_clip']:
                    if want(df): arms[f'{df}_c{m:g}'], _ = F.fed(M1, I, G, RJ, 30 + SEED, lr2, k, attack=attack, defence=df, clip_mult=m)
            for a, p in arms.items():
                e = F.errs(p, I); row['arms'][f'{attack}|{a}'] = st(e - eA); row['per_site'][f'{attack}|{a}'] = e.tolist()
            print(f"  {attack:8s} " + ' | '.join(f"{a} {row['arms'][attack+'|'+a]['worse']:.2f} ({row['arms'][attack+'|'+a]['mean']*100:+.1f}pt)" for a in arms) + f" [{time.time()-t0:.0f}s]", flush=True)
    row['sec'] = time.time() - t0; res.append(row)
    json.dump(dict(log=log, rows=res), open(f'{out_dir}/{name if SPLIT else "all"}_s{SEED}.json', 'w'))
print('DONE', flush=True)
