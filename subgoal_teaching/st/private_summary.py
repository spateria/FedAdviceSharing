# Summary of the private-coordinate batch (scripts/st_private_batch.sh): per body and map margin, fleet mean and worst agent over seeds per arm,
# alignment success (every agent within one planning radius of its true position), and paired Wilcoxon tests of the aligned merge against
# the plain private union and against each agent's own map. Usage: python private_summary.py <results root> [out.json]
import sys, os, json, glob, numpy as np
from scipy.stats import wilcoxon
root = sys.argv[1]; ARMS = ['agraph_privlocal', 'agraph_private', 'agraph_aligned', 'agraph_truealign', 'agraph_merged']
NAMES = dict(agraph_privlocal='own map', agraph_private='plain union', agraph_aligned='aligned', agraph_truealign='true alignment', agraph_merged='shared x-y')
out = {}
for body, d, st in [('point', 'region_rel', 100000), ('ant', 'region_rel_ant', 300000)]:
    for m in (2, 4, 6):
        files = sorted(glob.glob(f'{root}/{d}/graph_priv_m{m}_{body}_s*_step{st}.json'))
        if not files: continue
        fleet = {a: [] for a in ARMS}; worst = {a: [] for a in ARMS}; ok = []; err = []
        for f in files:
            J = json.load(open(f)); ag = J['agents']
            if len(ag) < 4: continue
            for a in ARMS:
                v = [np.mean(x[a]) for x in ag]; fleet[a].append(float(np.mean(v))); worst[a].append(float(np.min(v)))
            dg = J['private_diag']; ok.append(all(dg['aligned'])); err.append(max(dg['align_err_units']))
        n = len(ok)
        if n == 0: continue
        row = dict(seeds=n, aligned_seeds=int(sum(ok)), max_align_err_per_seed=[round(e, 2) for e in err])
        for a in ARMS: row[NAMES[a]] = dict(mean=round(float(np.mean(fleet[a])), 3), sd=round(float(np.std(fleet[a])), 3), worst=round(float(np.min(worst[a])), 3), per_seed=[round(x, 3) for x in fleet[a]])
        for b in ('agraph_private', 'agraph_privlocal'):
            x, y = np.array(fleet['agraph_aligned']), np.array(fleet[b])
            row[f'p aligned vs {NAMES[b]}'] = float(wilcoxon(x, y, alternative='greater').pvalue) if n >= 5 and np.any(x != y) else None
        out[f'{body} margin {m}'] = row
        print(f'{body} margin {m}: {n} seeds, aligned {sum(ok)}/{n} | ' + ' | '.join(f'{NAMES[a]} {np.mean(fleet[a]):.2f} ({np.min(worst[a]):.2f})' for a in ARMS)
              + f" | p vs union {row['p aligned vs plain union']}, vs own {row['p aligned vs own map']}")
if len(sys.argv) > 2: json.dump(out, open(sys.argv[2], 'w'), indent=1)
