# Generates gen/numbers.tex (macros) and gen/table1.tex, gen/table_fleetsize.tex, gen/table_perseed.tex from the 50-episode, 8-seed evaluation JSON
# (results/*/graph_e50_*). Re-run after st_eval_8seeds.sh ends. Usage: python3 -I make_tables.py
import json, glob, os, numpy as np
H = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(H, '..', '..', 'subgoal_teaching', 'results')
try: from scipy.stats import wilcoxon
except ImportError: wilcoxon = None
SET = [('point', 'region_rel', 100000, 'Medium point maze'), ('ant', 'region_rel_ant', 300000, 'Medium ant maze'), ('large', 'large_rel_ant', 300000, 'Large ant maze'), ('puzzle', 'puzzle_rel_ev_ol', 200000, 'Puzzle 3x3')]
ARMS = ['own_high', 'direct', 'agraph_local', 'agraph_single', 'ttgs_own', 'agraph_merged', 'agraph_pooledmap', 'oracle', 'agraph_verify']

def load(pattern):
    """per arm: {seed: [per-agent means]}"""
    per = {}
    for f in sorted(glob.glob(pattern)):
        d = json.load(open(f))
        if 'spec' in d and len(d['agents']) < len(d['spec']): continue  # evaluation still running for this seed: skip until every agent is in
        s = d['args']['seed'] if 'args' in d and isinstance(d['args'], dict) and 'seed' in d['args'] else int(f.split('_s')[-1].split('_')[0])
        for a in d['agents']:
            for k, v in a.items():
                if k in ARMS and isinstance(v, list): per.setdefault(k, {})[s] = per.get(k, {}).get(s, []) + [float(np.mean(v))]
    return per

def stat(per, arm):
    if arm not in per or not per[arm]: return None
    by = per[arm]; ss = sorted(by); fm = np.array([np.mean(by[s]) for s in ss]); wa = np.array([min(by[s]) for s in ss])
    return dict(mean=fm.mean(), sd=fm.std(), worst=wa.min(), n=len(ss), seeds=ss, fm=fm, wa=wa)

def pval(per, a, b='agraph_merged'):
    if wilcoxon is None or a not in per or b not in per: return None
    common = [s for s in sorted(per[a]) if s in per[b]]; x = [np.mean(per[b][s]) for s in common]; y = [np.mean(per[a][s]) for s in common]
    if len(common) < 5 or all(abs(u - v) < 1e-9 for u, v in zip(x, y)): return None
    return wilcoxon(x, y).pvalue, len(common)

def fmt(st, worst=True):
    if st is None: return '--'
    return f"{st['mean']:.2f} ({st['worst']:.2f})" if worst else f"{st['mean']:.2f}"

mac = []; rows = []; perseed = []
def M(name, val): mac.append(f'\\newcommand{{\\{name}}}{{{val}}}')
for key, d, step, label in SET:
    fl = load(f'{R}/{d}/graph_e50_{key}_s*_step{step}.json'); po = load(f'{R}/{d}/graph_e50_{key}_pooled_s*_step{step}.json')
    b3 = load(f'{R}/{d}/graph_e50_{key}_b3_s*_step{step}.json') if key == 'large' else {}
    S = {a: stat(fl, a) for a in ARMS}; P = {a: stat(po, a) for a in ['own_high', 'direct', 'agraph_local', 'ttgs_own']}; B = stat(b3, 'agraph_merged') if b3 else None
    n = S['agraph_merged']['n'] if S['agraph_merged'] else 0
    K = key.capitalize()
    for a, nm in [('own_high', 'Alone'), ('direct', 'Direct'), ('agraph_local', 'Own'), ('agraph_single', 'Single'), ('ttgs_own', 'Ttgs'), ('agraph_merged', 'Merged')]:
        if S[a]: M(f'{K}{nm}', f"{S[a]['mean']:.2f}"); M(f'{K}{nm}Worst', f"{S[a]['worst']:.2f}")
    for a, nm in [('own_high', 'CenOwn'), ('direct', 'CenDirect'), ('agraph_local', 'CenPlanner'), ('ttgs_own', 'CenTtgs')]:
        if P[a]: M(f'{K}{nm}', f"{P[a]['mean']:.2f}")
    if B: M(f'{K}Bridge', f"{B['mean']:.2f}"); M(f'{K}BridgeWorst', f"{B['worst']:.2f}")
    M(f'{K}Seeds', str(n))
    merged_cell = fmt(S['agraph_merged']) + (f" / {fmt(B)}" if B else '')
    rows.append(f"{label} & {fmt(P['own_high'], False)} & {fmt(P['agraph_local'], False)} & {fmt(S['own_high'])} & {fmt(S['direct'])} & {fmt(S['agraph_local'])} & {fmt(S['agraph_single'])} & {fmt(S['ttgs_own'])} & \\textbf{{{merged_cell}}} \\\\")
    # per-seed table with p-values
    for a, nm in [('own_high', 'alone'), ('direct', 'direct goal'), ('agraph_local', 'own map'), ('agraph_single', 'single-source map'), ('ttgs_own', 'TTGS, own data'), ('agraph_merged', 'merged map')]:
        st = S[a]
        if not st: continue
        pv = pval(fl, a); ptxt = '--' if a == 'agraph_merged' else ('n/a' if pv is None else f"{pv[0]:.3g}")
        perseed.append(f"{label} & {nm} & " + ' & '.join(f"{m:.2f}" for m in st['fm']) + f" & {st['mean']:.2f} $\\pm$ {st['sd']:.2f} & {st['worst']:.2f} & {ptxt} \\\\")
# extra fleets, 3 seeds, 50 episodes: medium humanoid maze (quadrant split as the ant, 500k steps; scripts/st_humanoid_train.sh + st_humanoid_takeover.sh, 2026-12-22),
# ant and humanoid medium STITCH fleets (OGBench *-medium-stitch-v0, 2000 / 1996 source trajectories of 200 / 400 steps = navigate's step budget; scripts/st_antstitch_launch.sh,
# st_humstitch_launch.sh, 2026-12-24). Each gets a row after the medium ant row (humanoid, ant stitch, humanoid stitch) and macros <Key><Arm>[Worst], <Key>Cen{Own,Direct,Planner}, <Key>Seeds, <Key>MergedPerSeed.
EXTRA = [('Humanoid', 'Medium humanoid maze$^{\\ddagger}$', f'{R}/region_rel_humanoid/graph_hum_e50_fleet_s*_step500000.json', f'{R}/region_rel_humanoid/graph_hum_e50_pooled_s*_step500000.json'),
         ('AntStitch', 'Medium ant maze, stitch data$^{\\ddagger}$', f'{R}/region_rel_antstitch/graph_e50_antstitch_s*_step300000.json', f'{R}/region_rel_antstitch/graph_e50_antstitch_pooled_s*_step300000.json'),
         ('HumStitch', 'Medium humanoid maze, stitch data$^{\\ddagger}$', f'{R}/region_rel_humstitch/graph_e50_humstitch_s*_step500000.json', f'{R}/region_rel_humstitch/graph_e50_humstitch_pooled_s*_step500000.json')]
ins = 2
for key, label, fpat, ppat in EXTRA:
    hf = load(fpat); hp = load(ppat)
    HS = {a: stat(hf, a) for a in ARMS}; HP = {a: stat(hp, a) for a in ['own_high', 'direct', 'agraph_local']}
    if not HS['agraph_merged']: M(f'{key}Seeds', '0'); continue
    for a, nm in [('own_high', 'Alone'), ('direct', 'Direct'), ('agraph_local', 'Own'), ('agraph_single', 'Single'), ('agraph_merged', 'Merged')]:
        if HS[a]: M(f'{key}{nm}', f"{HS[a]['mean']:.2f}"); M(f'{key}{nm}Worst', f"{HS[a]['worst']:.2f}")
    for a, nm in [('own_high', 'CenOwn'), ('direct', 'CenDirect'), ('agraph_local', 'CenPlanner')]:
        if HP[a]: M(f'{key}{nm}', f"{HP[a]['mean']:.2f}")
    M(f'{key}Seeds', str(HS['agraph_merged']['n'])); M(f'{key}MergedPerSeed', ' / '.join(f'{x:.2f}' for x in HS['agraph_merged']['fm']))
    rows.insert(ins, f"{label} & {fmt(HP['own_high'], False)} & {fmt(HP['agraph_local'], False)} & {fmt(HS['own_high'])} & {fmt(HS['direct'])} & {fmt(HS['agraph_local'])} & {fmt(HS['agraph_single'])} & -- & \\textbf{{{fmt(HS['agraph_merged'])}}} \\\\"); ins += 1
    for a, nm in [('own_high', 'alone'), ('direct', 'direct goal'), ('agraph_local', 'own map'), ('agraph_single', 'single-source map'), ('agraph_merged', 'merged map')]:
        st_ = HS[a]
        if st_: perseed.append(f"{label.split('$')[0]} & {nm} & " + ' & '.join(f"{m:.2f}" for m in st_['fm']) + f" & {st_['mean']:.2f} $\\pm$ {st_['sd']:.2f} & {st_['worst']:.2f} & n/a \\\\")
# fleet size (medium point, seeds 0-2, 50 episodes): 2 agents (1x2), 4 agents (quadrants, seeds 0-2 of the main table), 6 agents (2x3)
fs_rows = []; W = {2: 'Two', 4: 'Four', 6: 'Six'}
for grid, nag, d in [('1x2', 2, 'region_rel_grid1x2'), ('quad', 4, 'region_rel'), ('2x3', 6, 'region_rel_grid2x3')]:
    pat = f'{R}/{d}/graph_e50_point_grid{grid}_s*_step100000.json' if grid != 'quad' else f'{R}/region_rel/graph_e50_point_s[012]_step100000.json'
    fl = load(pat); S = {a: stat(fl, a) for a in ['own_high', 'direct', 'agraph_local', 'agraph_single', 'agraph_merged']}
    if S['agraph_merged']:
        fs_rows.append(f"{nag} & {fmt(S['own_high'])} & {fmt(S['direct'])} & {fmt(S['agraph_local'])} & {fmt(S['agraph_single'])} & \\textbf{{{fmt(S['agraph_merged'])}}} & {S['agraph_merged']['n']} \\\\")
        M(f'Fleet{W[nag]}Merged', f"{S['agraph_merged']['mean']:.2f}"); M(f'Fleet{W[nag]}Alone', f"{S['own_high']['mean']:.2f}"); M(f'Fleet{W[nag]}Own', f"{S['agraph_local']['mean']:.2f}")
os.makedirs(f'{H}/gen', exist_ok=True)
open(f'{H}/gen/numbers.tex', 'w').write('% generated by make_tables.py from results/*/graph_e50_*; do not edit\n' + '\n'.join(mac) + '\n')
open(f'{H}/gen/table1.tex', 'w').write('\n'.join(rows) + '\n')
open(f'{H}/gen/table_fleetsize.tex', 'w').write('\n'.join(fs_rows) + '\n')
open(f'{H}/gen/table_perseed.tex', 'w').write('\n'.join(perseed) + '\n')
print('\n'.join(rows)); print(); print('\n'.join(fs_rows)); print(); print(len(mac), 'macros')

# ---- reviewer batch (gen/table_rev.tex) and the per-band stock GCIQL macro
def cond(tag_pt, tag_ant, arm='agraph_merged'):
    cells = []
    for d, step, tag in [('region_rel', 100000, tag_pt), ('region_rel_ant', 300000, tag_ant)]:
        fl = load(f'{R}/{d}/graph_{tag}_s*_step{step}.json'); st = stat(fl, arm); cells.append(fmt(st) if st else '--')
    return ' & '.join(cells)
rev = []
rev.append(f"Merged map (ours) & {cond('bases_point', 'bases_ant', 'agraph_merged')} \\\\")
rev.append(f"Pooled-channel map + same planner & {cond('bases_point', 'bases_ant', 'agraph_pooledmap')} \\\\")
rev.append(f"Oracle maze graph + same controller & {cond('bases_point', 'bases_ant', 'oracle')} \\\\")
rev.append("\\midrule")
for lv in ['0.05', '0.1']:
    rev.append(f"One sender, {int(float(lv)*100)}\\% false edges, plain union & {cond(f'lowfake{lv}_plain_point', f'lowfake{lv}_plain_ant')} \\\\")
    rev.append(f"\\quad same, strict rule & {cond(f'lowfake{lv}_strict_point', f'lowfake{lv}_strict_ant')} \\\\")
rev.append(f"One sender shifted 3 units, plain union & {cond('shift3_plain_point', 'shift3_plain_ant')} \\\\")
rev.append(f"\\quad same, strict rule & {cond('shift3_strict_point', 'shift3_strict_ant')} \\\\")
rev.append("\\midrule")
rev.append(f"Clean map, receiver verification & {cond('verify_clean_point', 'verify_clean_ant', 'agraph_verify')} \\\\")
for lv in ['0.05', '0.1']:
    rev.append(f"One sender, {int(float(lv)*100)}\\% false edges, receiver verification & {cond(f'verify_lowfake{lv}_point', f'verify_lowfake{lv}_ant', 'agraph_verify')} \\\\")
rev.append("\\midrule")
for sg in ['0.5', '1.0', '2.0']:
    rev.append(f"Channel noise $\\sigma = {sg}$, merged map & {cond(f'noise{sg}_point', f'noise{sg}_ant', 'agraph_merged')} \\\\")
open(f'{H}/gen/table_rev.tex', 'w').write('\n'.join(rev) + '\n')
# flagged senders in the low-volume and shift runs
import json as _j
flags = {}
for d, step in [('region_rel', 100000), ('region_rel_ant', 300000)]:
    for f in sorted(glob.glob(f'{R}/{d}/graph_lowfake*_strict_*_s*_step{step}.json') + glob.glob(f'{R}/{d}/graph_shift3_strict_*_s*_step{step}.json')):
        au = _j.load(open(f)).get('audit') or {}; flags[os.path.basename(f)] = [i for i, u in enumerate(au.get('untrusted', [])) if u]
open(f'{H}/gen/rev_flags.txt', 'w').write('\n'.join(f'{k}: {v}' for k, v in flags.items()) + '\n')
# per-band stock GCIQL on puzzle: last row of each band's eval.csv (mean over tasks = column 6), band means
import csv
vals = []
for b in range(4):
    fs = glob.glob(f'{R}/puzzle_stock_bands/OGBench/puzzle_stock_gciql_band{b}/*/eval.csv')
    if fs:
        rows_ = list(csv.reader(open(fs[0])))
        if len(rows_) > 1: vals.append((float(rows_[-1][5]), int(rows_[-1][6])))
if vals:
    txt = ' / '.join(f'{v:.2f}' for v, _ in vals) + f' for bands 0 to 3 at {vals[0][1]//1000}k steps (mean over tasks)'
    open(f'{H}/gen/numbers.tex', 'a').write(f'\\newcommand{{\\PuzzleStockBand}}{{{txt}}}\n')
else: open(f'{H}/gen/numbers.tex', 'a').write('\\newcommand{\\PuzzleStockBand}{(pending)}\n')
print('\n'.join(rev)); print(flags)

# ---- private coordinates (gen/table_private.tex) from gen/private_summary.json (st/private_summary.py over scripts/st_private_batch.sh)
ps = json.load(open(f'{H}/gen/private_summary.json')); prow = []
for body in ('point', 'ant'):
    for m in (6, 4, 2):
        r = ps.get(f'{body} margin {m}')
        if not r: continue
        c = lambda k: f"{r[k]['mean']:.2f} ({r[k]['worst']:.2f})"
        prow.append(f"{body.capitalize()} & {m} & {r['aligned_seeds']}/{r['seeds']} & {c('own map')} & {c('plain union')} & \\textbf{{{c('aligned')}}} & {c('true alignment')} & {c('shared x-y')} \\\\")
        if m == 6: M(f'Priv{body.capitalize()}Aligned', f"{r['aligned']['mean']:.2f}"); M(f'Priv{body.capitalize()}Own', f"{r['own map']['mean']:.2f}"); M(f'Priv{body.capitalize()}Union', f"{r['plain union']['mean']:.2f}"); M(f'Priv{body.capitalize()}Shared', f"{r['shared x-y']['mean']:.2f}")
open(f'{H}/gen/table_private.tex', 'w').write('\n'.join(prow) + '\n')
open(f'{H}/gen/numbers.tex', 'a').write('\n'.join(m for m in mac if '{\\Priv' in m) + '\n')
print('\n'.join(prow))

# ---- sharing baselines on the medium ant maze and the 3x3 puzzle (gen/table_bl.tex): fedavg_high (PAvg-style), qavg (QAvg-style), teach (shared subgoal pool),
# share_states (channel trajectories, state only) from pilot.py training JSON <arm>_s<seed>.json (final evaluation, 50 episodes per task, hist[-1]);
# alone / single / TTGS / merged / centralised cells are the Table 1 macros (same agents and checkpoints). scripts/st_baselines_ant_puzzle.sh, 2026-12-22.
def bl(d, arm, step):
    """per seed: per-agent success at the final step of the training JSON"""
    out = {}
    for f in sorted(glob.glob(f'{R}/{d}/{arm}_s*.json')):
        j = json.load(open(f)); h = [x for x in j['hist'] if x['step'] == step]
        if h: out[int(j['log']['args'].get('seed', f.split('_s')[-1].split('.')[0]))] = [float(x) for x in h[-1]['mean']]
    return out
BL = [('fedavg_high', 'Average the high-level policy \\citep{jin2022qavg}'), ('qavg', 'Average the value head \\citep{jin2022qavg}'), ('teach', 'Shared subgoal pool (situation, goal, subgoal)'), ('share_states', 'Share channel trajectories, state only')]
blrows = []; done = {}
for arm, nm in BL:
    cells = []
    for d, step, K in [('region_rel_ant', 300000, 'Ant'), ('puzzle_rel_ev_ol', 200000, 'Puzzle')]:
        st_ = stat({arm: bl(d, arm, step)}, arm); cells.append(fmt(st_) + (f" [{st_['n']}]" if st_ and st_['n'] < 3 else '') if st_ else '--'); done[(arm, K)] = st_['n'] if st_ else 0
        if st_: M(f'{K}Bl{arm.replace("_", "").capitalize()}', f"{st_['mean']:.2f}"); M(f'{K}Bl{arm.replace("_", "").capitalize()}Worst', f"{st_['worst']:.2f}")
    blrows.append(f"{nm} & {cells[0]} & {cells[1]} \\\\")
mc = lambda K, nm: f'\\{K}{nm}\\ (\\{K}{nm}Worst)'
blrows = [f"Alone & {mc('Ant', 'Alone')} & {mc('Puzzle', 'Alone')} \\\\"] + blrows + [
    f"One agent's map for all & {mc('Ant', 'Single')} & {mc('Puzzle', 'Single')} \\\\",
    f"TTGS on own data \\citep{{opryshko2026ttgs}} & {mc('Ant', 'Ttgs')} & -- \\\\",
    f"\\textbf{{Merged map (ours)}} & \\textbf{{{mc('Ant', 'Merged')}}} & \\textbf{{{mc('Puzzle', 'Merged')}}} \\\\", "\\midrule",
    f"Centralised, own policy & \\AntCenOwn & \\PuzzleCenOwn \\\\", f"Centralised + planner & \\AntCenPlanner & \\PuzzleCenPlanner \\\\"]
open(f'{H}/gen/table_bl.tex', 'w').write('\n'.join(blrows) + '\n')
open(f'{H}/gen/numbers.tex', 'a').write('\n'.join(m for m in mac if 'Bl' in m and ('{\\AntBl' in m or '{\\PuzzleBl' in m)) + '\n')
print('\n'.join(blrows)); print('baseline seeds done:', done)
