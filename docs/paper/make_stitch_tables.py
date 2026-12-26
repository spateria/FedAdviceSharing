# Generates gen/numbers_stitch.tex (macros), gen/table_stitch.tex (value composition table) and gen/table_giant.tex (giant ant and puzzle-4x4 rows of
# Table 1) from the logged JSON under subgoal_teaching/results/. Run after make_tables.py: python3 -I make_stitch_tables.py
import json, glob, os, numpy as np
H = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(H, '..', '..', 'subgoal_teaching', 'results'); V = f'{R}/vstitch'
mac = []
def M(name, val): mac.append(f'\\newcommand{{\\{name}}}{{{val}}}')
def ctrl(pattern, arm):
    """per seed: per-agent success of one control arm from vstitch*.json files (vmapb: the vmap arm run with --est both)"""
    out = {}; key = 'vmap' if arm == 'vmapb' else arm
    for f in sorted(glob.glob(pattern)):
        d = json.load(open(f)); c = d.get('control', {})
        if key in c: out[int(d['seed'])] = [float(x) for x in c[key]['per_agent']]
    return out
def st(by):
    if not by: return None
    ss = sorted(by); fm = np.array([np.mean(by[s]) for s in ss]); wa = np.array([min(by[s]) for s in ss])
    return dict(mean=fm.mean(), worst=wa.min(), n=len(ss), fm=fm, wa=wa)
def fmt(s, worst=True, bold=False, star=''):
    if s is None: return '--'
    t = f"{s['mean']:.2f} ({s['worst']:.2f}){star}" if worst else f"{s['mean']:.2f}{star}"
    return f'\\textbf{{{t}}}' if bold else t
# ---- value composition: columns = centralised value (vcentral), centralised table + network (vcstitch), own value (vlocal), Dijkstra over own values (vgraph), federated (vstitch), hybrid (vhybrid)
# point own-value and own-Dijkstra cells: the new-readout 8-seed runs (vstitch_ro_*, scripts/st_value_8seeds.sh, 2026-12-22) replace the starred old-readout
# cells (vstitch_e50_*) as soon as any exist; the footnote a of tab:stitch must then lose its "starred cells" sentence.
RO_OWN = bool(glob.glob(f'{V}/vstitch_ro_vlocal_s*.json')) and bool(glob.glob(f'{V}/vstitch_ro_vgraph_s*.json'))
own_tag = 'ro' if RO_OWN else 'e50'
ROWS = [
  ('Point', 'Medium point maze$^{a}$', dict(vcentral=f'{V}/vstitch_ro_vcentral_s*.json', vcstitch=f'{V}/vstitch_ro_vcstitch_s*.json', vlocal=f'{V}/vstitch_{own_tag}_vlocal_s*.json', vgraph=f'{V}/vstitch_{own_tag}_vgraph_s*.json', vstitch=f'{V}/vstitch_ro_vstitch_s*.json', vmap=f'{V}/vstitch_ro_vmap_s*.json'), 'PointMerged', ''),
  ('Ant', 'Medium ant maze$^{b}$', dict(vcentral=f'{V}/vstitch_ant_e50_vcentral_s*.json', vcstitch=f'{V}/vstitch_ant_e50_vcstitch_s*.json', vlocal=f'{V}/vstitch_ant_e50_vlocal_s*.json', vgraph=f'{V}/vstitch_ant_e50_vgraph_s*.json', vstitch=f'{V}/vstitch_ant_e50_vstitch_s*.json', vmap=f'{V}/vstitch_ant_e50_vmap_s*.json'), 'AntMerged', ''),
  ('Pthree', 'Puzzle 3x3$^{c}$', dict(vcentral=f'{V}/vstitch_puzzlen_p33_e50_s*.json', vcstitch=f'{V}/vstitch_puzzlen_p33_e50_s*.json', vstitch=f'{V}/vstitch_puzzlen_p33_e50_s*.json', vhybrid=f'{V}/vstitch_puzzlen_p33_hyb50_s*.json', vmap=f'{V}/vstitch_puzzlen_p33_vmap50_s*.json', vmapb=f'{V}/vstitch_puzzlen_p33_vmapb50_s*.json'), 'PuzzleMerged', ''),
  ('Pfour', 'Puzzle 4x4$^{c}$', dict(vcentral=f'{V}/vstitch_puzzlen_p44_e50_s*.json', vcstitch=f'{V}/vstitch_puzzlen_p44_e50_s*.json', vstitch=f'{V}/vstitch_puzzlen_p44_e50_s*.json', vhybrid=f'{V}/vstitch_puzzlen_p44_hyb50_s*.json', vmap=f'{V}/vstitch_puzzlen_p44_vmap50_s*.json', vmapb=f'{V}/vstitch_puzzlen_p44_vmapb50_s*.json'), None, ''),
]
# puzzle 4x5 (scripts/jobs_p45_eval.txt, 2026-12-23): the row appears once any 4x5 value JSON exists; no map arm was run on 4x5 (2^20 boards; cell is a dash), no hybrid
if glob.glob(f'{V}/vstitch_puzzlen_p45_*_s*.json'):
    ROWS.append(('Pfive', 'Puzzle 4x5$^{e}$', dict(vcentral=f'{V}/vstitch_puzzlen_p45_e50_s*.json', vcstitch=f'{V}/vstitch_puzzlen_p45_e50_s*.json', vstitch=f'{V}/vstitch_puzzlen_p45_e50_s*.json', vmap=f'{V}/vstitch_puzzlen_p45_vmap50_s*.json'), 'NOMAP', ''))
# stitch datasets (2026-12-25, scripts/jobs_stitch_value_all.txt): a row appears once the value map AND the centralised value have all 3 seeds
for key_, lab_, n_ in [('HumStitch', 'Medium humanoid, stitch data', 'humstitch'), ('AntStitch', 'Medium ant, stitch data', 'antstitch')]:
    if all(len(glob.glob(f'{V}/vstitch_{n_}_e50_{a_}_s*.json')) >= 3 for a_ in ('vmap', 'vcentral')):
        ROWS.insert(2, (key_, lab_, {a_: f'{V}/vstitch_{n_}_e50_{a_}_s*.json' for a_ in ('vcentral', 'vcstitch', 'vlocal', 'vgraph', 'vstitch', 'vmap') if len(glob.glob(f'{V}/vstitch_{n_}_e50_{a_}_s*.json')) >= 3}, f'{key_}Merged', ''))
lines = []
for key, label, pats, mapmac, note in ROWS:
    S = {arm: st(ctrl(p, arm)) for arm, p in pats.items()}
    for arm, nm in [('vcentral', 'CenValue'), ('vcstitch', 'CenChain'), ('vlocal', 'OwnValue'), ('vgraph', 'OwnDijkstra'), ('vstitch', 'Fed'), ('vhybrid', 'Hybrid'), ('vmap', 'VMap'), ('vmapb', 'VMapBoth')]:
        if S.get(arm): M(f'{key}{nm}', f"{S[arm]['mean']:.2f}"); M(f'{key}{nm}Worst', f"{S[arm]['worst']:.2f}"); M(f'{key}{nm}Seeds', str(S[arm]['n']))
    star = '*' if key == 'Point' and not RO_OWN else ''
    mapcell = '--' if mapmac == 'NOMAP' else (f'\\{mapmac}\\ (\\{mapmac}Worst)' if mapmac else '0.00 (0.00)$^{d}$')
    fed_bold = key == 'Pfour'; nobold = key in ('Pfive', 'HumStitch')  # 4x5 and humanoid stitch: the value map is not the best value method, nothing is bold
    lines.append(f"{label} & {fmt(S.get('vcentral'))} & {fmt(S.get('vcstitch'))} & {fmt(S.get('vlocal'), star=star)} & {fmt(S.get('vgraph'), star=star)} & {fmt(S.get('vstitch'), bold=fed_bold)} & {mapcell} & {fmt(S.get('vhybrid'), bold=S.get('vhybrid') is not None and not nobold)} & {fmt(S.get('vmap'), bold=S.get('vmap') is not None and not nobold)} \\\\")
    # per-task means for the 4x4 federated arm (used in the text)
    if key == 'Pfour':
        for f in sorted(glob.glob(pats['vstitch'])):
            d = json.load(open(f)); pt = np.array(d['control']['vstitch']['per_task']); M(f"PfourFedTasksSeed{['Zero','One','Two','Three','Four','Five','Six','Seven'][int(d['seed'])]}", ' / '.join(f'{x:.2f}' for x in pt.mean(0)))  # no digits in LaTeX macro names
        hp = [json.load(open(f)).get('hybrid_picks', {}) for f in sorted(glob.glob(pats['vhybrid']))]
        M('PfourHybridMapPicks', str(sum(h.get('map', 0) for h in hp))); M('PfourHybridValuePicks', str(sum(h.get('value', 0) for h in hp)))
    if key == 'Pthree':
        hp = [json.load(open(f)).get('hybrid_picks', {}) for f in sorted(glob.glob(pats['vhybrid']))]
        mp, vp = sum(h.get('map', 0) for h in hp), sum(h.get('value', 0) for h in hp); M('PthreeHybridMapShare', f'{100 * mp / max(1, mp + vp):.0f}')
M('PointOwnReadout', 'new' if RO_OWN else 'old')
# ---- value map with the one-hop network fitted by federated averaging (--fit fedavg: each agent fits its own one-hop table locally, the server averages weights; no table crosses), 2026-12-23
for key, pat in [('Pthree', f'{V}/vstitch_puzzlen_p33_vmapfed50_s*.json'), ('Pfour', f'{V}/vstitch_puzzlen_p44_vmapfed50_s*.json')]:
    S_ = st(ctrl(pat, 'vmap'))
    if S_:
        M(f'{key}VMapFed', f"{S_['mean']:.2f}"); M(f'{key}VMapFedWorst', f"{S_['worst']:.2f}"); M(f'{key}VMapFedSeeds', str(S_['n']))
        rm = [json.load(open(f)).get('fit') or {} for f in sorted(glob.glob(pat))]
        M(f'{key}VMapFedRmse', f"{np.mean([r['rmse_fleet_table'] for r in rm if 'rmse_fleet_table' in r]):.0f}"); M(f'{key}VMapFedRmseCen', f"{np.mean([r['rmse_central_table'] for r in rm if 'rmse_central_table' in r]):.0f}")
# ---- puzzle 4x5 hop-capped value map (2026-12-24 test, scripts/jobs_p45_hopcap.txt): the server distance bounded to routes of at most K edges
for k_, nm_ in [(1, 'One'), (3, 'Three')]:
    S_ = st(ctrl(f'{V}/vstitch_puzzlen_p45_vmap50_cap{k_}_s*.json', 'vmap'))
    if S_: M(f'PfiveVMapCap{nm_}', f"{S_['mean']:.2f}"); M(f'PfiveVMapCap{nm_}Worst', f"{S_['worst']:.2f}"); M(f'PfiveVMapCap{nm_}Seeds', str(S_['n'])); M(f'PfiveVMapCap{nm_}PerSeed', ' / '.join(f'{x:.2f}' for x in S_['fm']))
S_ = st(ctrl(f'{V}/vstitch_puzzlen_p45_vmap50_s*.json', 'vmap'))
if S_: M('PfiveVMapPerSeed', ' / '.join(f'{x:.2f}' for x in S_['fm']))
# ---- puzzle 4x5 (negative result): one-hop table rank quality and the agents' own success, for the text
p45 = sorted(glob.glob(f'{V}/vstitch_puzzlen_p45_vmap50_s*.json'))
if p45:
    d45 = [json.load(open(f)) for f in p45]; M('PfiveOneHopSpearman', f"{np.mean([d['one_hop_D0']['spearman_cross_band'] for d in d45]):.2f}"); M('PfivePresses', ', '.join(str(g['true_presses']) for g in d45[0]['goals']))
    M('PfiveNodes', f"{int(np.mean([d['union'] for d in d45])):d}")
    for key, n in [('Pthree', 'p33'), ('Pfour', 'p44')]:
        dd = [json.load(open(f)) for f in sorted(glob.glob(f'{V}/vstitch_puzzlen_{n}_vmap50_s*.json'))]
        if dd: M(f'{key}OneHopSpearman', f"{np.mean([d['one_hop_D0']['spearman_cross_band'] for d in dd]):.2f}")
open(f'{H}/gen/table_stitch.tex', 'w').write('\n'.join(lines) + '\n')
# ---- main table of the one-thesis draft (2026-12-24): the value map against the centralised value arms, the noise control and the data instance; the ablation
# columns (Dijkstra, stitched, hybrid) stay in gen/table_stitch.tex for the appendix table
ALONE = {'Point': 'PointAlone', 'Ant': 'AntAlone', 'Pthree': 'PuzzleAlone', 'Pfour': 'PfourAlone', 'AntStitch': 'AntStitchAlone', 'HumStitch': 'HumStitchAlone'}
vmain = []
for key, label, pats, mapmac, note in ROWS:
    S = {arm: st(ctrl(p, arm)) for arm, p in pats.items()}
    alone = f'\\{ALONE[key]}\\ (\\{ALONE[key]}Worst)' if key in ALONE else '--'
    mapcell = '--' if mapmac == 'NOMAP' else (f'\\{mapmac}\\ (\\{mapmac}Worst)' if mapmac else '0.00 (0.00)$^{d}$')
    nobold = key in ('Pfive', 'HumStitch')
    vmain.append(f"{label} & {fmt(S.get('vcentral'))} & {fmt(S.get('vcstitch'))} & {alone} & {fmt(S.get('vlocal'))} & {mapcell} & {fmt(S.get('vmap'), bold=S.get('vmap') is not None and not nobold)} \\\\")
import re; vmain = [re.sub(r'\$\^\{[abce]\}\$', '', v) for v in vmain]  # footnote marks belong to the appendix table
open(f'{H}/gen/table_vmain.tex', 'w').write('\n'.join(vmain) + '\n')
print('\n'.join(vmain))
# ---- Table 1 rows: giant ant (map benchmark) and puzzle-4x4 (map ceiling)
ARMS = ['own_high', 'direct', 'agraph_local', 'agraph_single', 'ttgs_own', 'agraph_merged']
def load(pattern):
    per = {}
    for f in sorted(glob.glob(pattern)):
        d = json.load(open(f))
        if 'spec' in d and len(d['agents']) < len(d['spec']): continue
        s = d['args']['seed']
        for a in d['agents']:
            for k, v in a.items():
                if k in ARMS and isinstance(v, list): per.setdefault(k, {})[s] = per.get(k, {}).get(s, []) + [float(np.mean(v))]
    return per
def stat(per, arm):
    return st(per[arm]) if arm in per else None
fl = load(f'{R}/giant_rel_ant/graph_giant_e50_fleet_s*_step300000.json'); po = load(f'{R}/giant_rel_ant/graph_giant_e50_pooled_s*_step300000.json')
G = {a: stat(fl, a) for a in ARMS}; GP = {a: stat(po, a) for a in ['own_high', 'agraph_local']}
for a, nm in [('own_high', 'Alone'), ('agraph_local', 'Own'), ('agraph_single', 'Single'), ('agraph_merged', 'Merged')]:
    if G[a]: M(f'Giant{nm}', f"{G[a]['mean']:.2f}"); M(f'Giant{nm}Worst', f"{G[a]['worst']:.2f}")
M('GiantCenOwn', f"{GP['own_high']['mean']:.2f}"); M('GiantCenPlanner', f"{GP['agraph_local']['mean']:.2f}"); M('GiantSeeds', str(G['agraph_merged']['n']))
M('GiantMergedPerSeed', ' / '.join(f'{x:.2f}' for x in G['agraph_merged']['fm']))
giant_row = f"Giant ant maze$^{{\\ddagger}}$ & {fmt(GP['own_high'], False)} & {fmt(GP['agraph_local'], False)} & {fmt(G['own_high'])} & -- & {fmt(G['agraph_local'])} & {fmt(G['agraph_single'])} & -- & \\textbf{{{fmt(G['agraph_merged'])}}} \\\\"
# puzzle-4x4 map row: the eval is running; the ceiling is 0.00 by construction (map_ceiling_4x4.json); own policies and pooled policy from the training JSON are 0.00
ce = json.load(open(f'{V}/map_ceiling_4x4.json')); M('PfourMapCeiling', f"{ce['ceiling']:.2f}"); M('PfourBoardsVisited', str(ce['boards']))
p44 = glob.glob(f'{R}/puzzle44_rel_ev_ol/graph_p44_fleet_e50_s*_step200000.json'); p44p = glob.glob(f'{R}/puzzle44_rel_ev_ol/graph_p44_pooled_e50_s*_step200000.json')
if p44 and all(len(json.load(open(f))['agents']) == 4 for f in p44):
    f4 = load(f'{R}/puzzle44_rel_ev_ol/graph_p44_fleet_e50_s*_step200000.json'); p4 = load(f'{R}/puzzle44_rel_ev_ol/graph_p44_pooled_e50_s*_step200000.json')
    F = {a: stat(f4, a) for a in ARMS}; FP = {a: stat(p4, a) for a in ['own_high', 'direct', 'agraph_local']}
    p44_row = f"Puzzle 4x4$^{{\\ddagger}}$ & {fmt(FP['own_high'], False)} & {fmt(FP['agraph_local'], False)} & {fmt(F['own_high'])} & {fmt(F['direct'])} & {fmt(F['agraph_local'])} & {fmt(F['agraph_single'])} & -- & {fmt(F['agraph_merged'])} \\\\"
    for a, nm in [('own_high', 'Alone'), ('direct', 'Direct'), ('agraph_local', 'Own'), ('agraph_single', 'Single'), ('agraph_merged', 'Merged')]:
        if F[a]: M(f'Pfour{nm}', f"{F[a]['mean']:.2f}"); M(f'Pfour{nm}Worst', f"{F[a]['worst']:.2f}")
    M('PfourCenOwn', f"{FP['own_high']['mean']:.2f}"); M('PfourCenPlanner', f"{FP['agraph_local']['mean']:.2f}"); M('PfourMapStatus', 'measured')
else:
    p44_row = "Puzzle 4x4$^{\\ddagger}$ & 0.00 & 0.00$^{d}$ & 0.00 & -- & 0.00$^{d}$ & 0.00$^{d}$ & -- & 0.00$^{d}$ \\\\"
    M('PfourMapStatus', 'ceiling')
open(f'{H}/gen/table_giant.tex', 'w').write(giant_row + '\n' + p44_row + '\n')
open(f'{H}/gen/numbers_stitch.tex', 'w').write('% generated by make_stitch_tables.py from results/vstitch and results/giant_rel_ant; do not edit\n' + '\n'.join(mac) + '\n')
print('\n'.join(lines)); print(giant_row); print(p44_row); print(len(mac), 'macros')
