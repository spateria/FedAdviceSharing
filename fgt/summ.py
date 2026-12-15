# Summarise exp_join JSON results. Usage: python summ.py <results_dir> [arm,arm,...]
# Honest: per split, per arm: share of incumbents harmed per seed, newcomer gain kept per seed, worst site (pt). Adversarial: harmed share per attack.
import sys, json, glob, numpy as np
D = sys.argv[1]; only = sys.argv[2].split(',') if len(sys.argv) > 2 else None
rows = [r for f in sorted(glob.glob(f'{D}/*_s*.json')) for r in json.load(open(f))['rows']]
for split in sorted({r['split'] for r in rows}):
    R = sorted([r for r in rows if r['split'] == split], key=lambda r: r['seed'])
    print(f"[{split}] seeds {[r['seed'] for r in R]} | err central {[round(r['err']['central'], 3) for r in R]} M1 {[round(r['err']['M1'], 3) for r in R]} | noise harmed {[round(r['noise']['worse'], 2) for r in R]}")
    arms = [a for a in R[0]['arms'] if only is None or a.split('|')[-1] in only]
    for a in arms:
        v = [r['arms'][a] for r in R if a in r['arms']]
        J = lambda xs, fmt: ' '.join(fmt % x for x in xs)
        line = "  %-22s harmed %s | mean %spt | worst %spt" % (a, J([x['worse'] for x in v], '%.2f'), J([x['mean'] * 100 for x in v], '%+.1f'), J([x['worst'] * 100 for x in v], '%+.1f'))
        if 'gain_kept' in v[0]: line += " | gain kept " + ' '.join('n/a' if x['gain_kept'] is None else '%.2f' % x['gain_kept'] for x in v)
        if 'kept' in R[0] and a in R[0]['kept']: line += " | kept/alpha " + J([r['kept'][a] for r in R if a in r['kept']], '%.2f')
        print(line)
