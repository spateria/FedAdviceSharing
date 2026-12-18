# Aggregate graph-eval JSON files over seeds: per-arm mean, per-seed fleet means, worst agent per seed, and a two-sided Wilcoxon signed-rank test
# between a reference arm and every other arm over the paired per-seed fleet means (ALPS protocol, ICML 2026). Usage:
#   python3 -I st/aggregate.py <glob with {s} for the seed> --seeds 0-7 --ref agraph_merged
# e.g. python3 -I st/aggregate.py 'results/region_rel/graph_e50_point_s{s}_step100000.json' --seeds 0-7
import sys, json, glob, argparse, numpy as np
ap = argparse.ArgumentParser(); ap.add_argument('pattern'); ap.add_argument('--seeds', default='0-7'); ap.add_argument('--ref', default='agraph_merged'); A = ap.parse_args()
lo, hi = (int(x) for x in A.seeds.split('-')); seeds = list(range(lo, hi + 1)); per = {}
for s in seeds:
    fs = glob.glob(A.pattern.format(s=s))
    if not fs: print(f'seed {s}: missing'); continue
    d = json.load(open(fs[0]))
    for a in d['agents']:
        for k, v in a.items():
            if isinstance(v, list) and len(v) == 5 and not k.endswith('_ep_len'): per.setdefault(k, {}).setdefault(s, []).append(float(np.mean(v)))
try: from scipy.stats import wilcoxon
except ImportError: wilcoxon = None
print(f'{"arm":16s} {"mean":>6s} {"sd":>5s} {"worst":>6s}  per-seed fleet mean (worst agent)      Wilcoxon p against {A.ref}')
for arm, by in per.items():
    ss = sorted(by); fm = np.array([np.mean(by[s]) for s in ss]); wa = np.array([min(by[s]) for s in ss])
    p = ''
    if arm != A.ref and A.ref in per and wilcoxon is not None:
        common = [s for s in ss if s in per[A.ref]]; x = [np.mean(per[A.ref][s]) for s in common]; y = [np.mean(by[s]) for s in common]
        if len(common) >= 5 and any(abs(a - b) > 1e-9 for a, b in zip(x, y)): p = f'p = {wilcoxon(x, y).pvalue:.3g} (n = {len(common)})'
        elif len(common) < 5: p = f'n = {len(common)} < 5'
        else: p = 'identical'
    print(f'{arm:16s} {fm.mean():6.2f} {fm.std():5.2f} {wa.min():6.2f}  {" ".join(f"{m:.2f}({w:.2f})" for m, w in zip(fm, wa)):40s} {p}')
