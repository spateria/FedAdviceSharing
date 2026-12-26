import sys, time, json, numpy as np
sys.path.insert(0, sys.argv[1]); from c24lib import *
S = sys.argv[2]; sites = load(S); LR = 0.05
def splits(seed):
    by_date = sorted(sites, key=lambda s: s.meta['date']); perm = np.random.default_rng(seed).permutation(len(sites)); h = len(sites) // 2
    return {'recording_date': (by_date[:h], by_date[h:]),
            'random': ([sites[i] for i in perm[:h]], [sites[i] for i in perm[h:]]),
            'age_young_then_old': ([s for s in sites if s.meta['age'] in ('18-29', '30-37')], [s for s in sites if s.meta['age'] in ('38-52', '53+')]),
            'age_old_then_young': ([s for s in sites if s.meta['age'] in ('38-52', '53+')], [s for s in sites if s.meta['age'] in ('18-29', '30-37')]),
            'sex_F_then_M': ([s for s in sites if s.meta['sex'] == 'F'], [s for s in sites if s.meta['sex'] == 'M'])}
def st(new, ref):
    d = new - ref
    return dict(mean=float(d.mean()), h1=float((d > .01).mean()), h2=float((d > .02).mean()), h5=float((d > .05).mean()), i1=float((d < -.01).mean()), worst=float(d.max()), best=float(d.min()))
res = []
for seed in range(3):
    for name, (I, G) in splits(seed).items():
        normalise(sites, I); t = time.time(); p0 = init(np.random.default_rng(seed)); ratio = (len(I) + len(G)) / len(I)
        M1 = fed(p0, I, 600, 10 + seed, LR); nojA = fed(M1, I, 300, 20 + seed, LR / 2.5); nojB = fed(M1, I, 300, 21 + seed, LR / 2.5)
        joinA = fed(M1, I + G, int(300 * ratio), 30 + seed, LR / 2.5); joinB = fed(M1, I + G, int(300 * ratio), 31 + seed, LR / 2.5)
        scr = fed(p0, I + G, int(600 * ratio), 40 + seed, LR)
        e = {k: errs(v, I) for k, v in dict(M1=M1, nojA=nojA, nojB=nojB, joinA=joinA, joinB=joinB, scr=scr).items()}
        g = {k: errs(v, G) for k, v in dict(M1=M1, joinA=joinA, scr=scr).items()}
        row = dict(seed=seed, split=name, nI=len(I), nG=len(G), inc={k: float(v.mean()) for k, v in e.items()}, new={k: float(v.mean()) for k, v in g.items()},
                   noise=st(e['nojB'], e['nojA']), joinA=st(e['joinA'], e['nojA']), joinB=st(e['joinB'], e['nojA']), scr=st(e['scr'], e['nojA']),
                   newcomer_gain=st(g['joinA'], g['M1']), per_site={k: v.tolist() for k, v in e.items()}, pids=[s.pid for s in I])
        res.append(row); json.dump(res, open(S + '/out/c1.json', 'w'))
        print(f"seed {seed} {name:19s} nI {len(I)} nG {len(G)} sec {time.time()-t:.0f}", flush=True)
        for k in ('noise', 'joinA', 'joinB', 'scr'):
            s = row[k]; print(f"   {k:6s} vs no-join: mean {s['mean']*100:+.2f}pt  worse>1pt {s['h1']:.3f}  >2pt {s['h2']:.3f}  >5pt {s['h5']:.3f}  better>1pt {s['i1']:.3f}  worst {s['worst']*100:+.1f}pt", flush=True)
        print("   incumbent err", {k: round(v, 4) for k, v in row['inc'].items()}, "| newcomer err", {k: round(v, 4) for k, v in row['new'].items()}, flush=True)
