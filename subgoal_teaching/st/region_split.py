# Within-region vs cross-region split of the gain (owner question, 2026-12-22): does an agent trained in region a benefit from agent b's lessons only
# on tasks that end in region b, or also on tasks inside region a?  Reads the per-agent per-task success already in the result JSON (no new runs).
# Each (agent, task) pair is labelled by where the task's goal lies: 'own' = goal inside the agent's own region, 'other' = goal in another region.
# A second label uses the start: 'own' start / 'other' start.  Regions: maze quadrants split at regions.CENTRE (q = (x >= cx) + 2 (y >= cy)),
# puzzle light-count bands (puzzle_regions.SIZE_BANDS).  Task starts and goals: results/vstitch/task_infos.json (dumped from ogbench task_infos).
# Usage: python3 -I st/region_split.py <subgoal_teaching root>   -> results/vstitch/region_split.json and a printed table.
import json, glob, sys, os, numpy as np
R = sys.argv[1] if len(sys.argv) > 1 else '.'
T = json.load(open(f'{R}/results/vstitch/task_infos.json'))
CENTRE = {'medium': (10., 10.), 'large': (18., 12.), 'giant': (26., 18.)}
BANDS = {9: [(0, 3), (4, 4), (5, 5), (6, 9)], 16: [(0, 6), (7, 7), (8, 8), (9, 16)], 20: [(0, 8), (9, 9), (10, 10), (11, 20)]}

def region_of(env, key, i):
    t = T[env][i]
    if 'puzzle' in env:
        s = np.asarray(t[key]); c = int(np.rint(s).sum()); return next(j for j, (lo, hi) in enumerate(BANDS[len(s)]) if lo <= c <= hi)
    cx, cy = next(c for k, c in CENTRE.items() if k in env); x, y = t[key]; return int(x >= cx) + 2 * int(y >= cy)

def labels(env):
    """[(start_region, goal_region)] for the five tasks."""
    sk, gk = ('init_button_states', 'goal_button_states') if 'puzzle' in env else ('init_xy', 'goal_xy')
    return [(region_of(env, sk, i), region_of(env, gk, i)) for i in range(5)]

# ---- sources: (label, env, kind, file glob, arms); kind 'map' = graph_eval JSON (agents[j][arm] = 5 task means), 'val' = vstitch JSON (control[arm]['per_task'][q])
SRC = [
  ('Medium point, map', 'pointmaze-medium-navigate-v0', 'map', f'{R}/results/region_rel/graph_e50_point_s*_step100000.json', ['own_high', 'agraph_local', 'agraph_merged']),
  ('Medium ant, map', 'antmaze-medium-navigate-v0', 'map', f'{R}/results/region_rel_ant/graph_e50_ant_s*_step300000.json', ['own_high', 'agraph_local', 'agraph_merged']),
  ('Large ant, map', 'antmaze-large-navigate-v0', 'map', f'{R}/results/large_rel_ant/graph_e50_large_s*_step300000.json', ['own_high', 'agraph_local', 'agraph_merged']),
  ('Large ant, map (bridge 3)', 'antmaze-large-navigate-v0', 'map', f'{R}/results/large_rel_ant/graph_e50_large_b3_s*_step300000.json', ['agraph_merged']),
  ('Giant ant, map', 'antmaze-giant-navigate-v0', 'map', f'{R}/results/giant_rel_ant/graph_giant_e50_fleet_s*_step300000.json', ['own_high', 'agraph_local', 'agraph_merged']),
  ('Medium humanoid, map', 'humanoidmaze-medium-navigate-v0', 'map', f'{R}/results/region_rel_humanoid/graph_hum_e50_fleet_s*_step500000.json', ['own_high', 'agraph_local', 'agraph_merged']),
  ('Puzzle 3x3, map', 'puzzle-3x3-play-v0', 'map', f'{R}/results/puzzle_rel_ev_ol/graph_e50_puzzle_s*_step200000.json', ['own_high', 'agraph_local', 'agraph_merged']),
  ('Puzzle 4x4, map', 'puzzle-4x4-play-v0', 'map', f'{R}/results/puzzle44_rel_ev_ol/graph_p44_fleet_e50_s*_step200000.json', ['own_high', 'agraph_local', 'agraph_merged']),
  ('Medium point, value', 'pointmaze-medium-navigate-v0', 'val', f'{R}/results/vstitch/vstitch_ro_vstitch_s*.json', ['vstitch']),
  ('Medium point, value (own arms)', 'pointmaze-medium-navigate-v0', 'val', f'{R}/results/vstitch/vstitch_ro_{{vlocal,vgraph}}_s*.json', ['vlocal', 'vgraph']),  # new readout, 8 seeds (st_value_8seeds.sh); empty until those land
  ('Medium point, value (old readout)', 'pointmaze-medium-navigate-v0', 'val', f'{R}/results/vstitch/vstitch_e50_{{vlocal,vgraph}}_s*.json', ['vlocal', 'vgraph']),
  ('Medium ant, value', 'antmaze-medium-navigate-v0', 'val', f'{R}/results/vstitch/vstitch_ant_e50_{{vlocal,vgraph,vstitch}}_s*.json', ['vlocal', 'vgraph', 'vstitch']),
  ('Puzzle 3x3, value', 'puzzle-3x3-play-v0', 'val', f'{R}/results/vstitch/vstitch_puzzlen_p33_e50_s*.json', ['vcentral', 'vcstitch', 'vstitch']),
  ('Puzzle 3x3, hybrid', 'puzzle-3x3-play-v0', 'val', f'{R}/results/vstitch/vstitch_puzzlen_p33_hyb50_s*.json', ['vhybrid']),
  ('Puzzle 4x4, value', 'puzzle-4x4-play-v0', 'val', f'{R}/results/vstitch/vstitch_puzzlen_p44_e50_s*.json', ['vcentral', 'vcstitch', 'vstitch']),
  ('Puzzle 4x4, hybrid', 'puzzle-4x4-play-v0', 'val', f'{R}/results/vstitch/vstitch_puzzlen_p44_hyb50_s*.json', ['vhybrid']),
]

def expand(pat):
    import itertools, re
    m = re.search(r'\{([a-z,]+)\}', pat)
    if not m: return sorted(glob.glob(pat))
    return sorted(f for alt in m.group(1).split(',') for f in glob.glob(pat.replace(m.group(0), alt)))

def per_task(kind, d, arm):
    """{agent: [5 task means]} or {} if the arm is absent."""
    if kind == 'map': return {a['agent']: a[arm] for a in d['agents'] if arm in a and isinstance(a[arm], list) and len(a[arm]) == 5}
    c = d.get('control', {}).get(arm)
    if not c or 'per_task' not in c: return {}
    return {q: c['per_task'][q] for q in range(len(c['per_task']))}

OUT = {}; print(f"{'setting':34s} {'arm':14s} {'seeds':>5s} | goal own: n  mean | goal other: n  mean | start&goal own | neither")
for label, env, kind, pat, arms in SRC:
    L = labels(env); files = expand(pat)
    if not files: print(f'{label:34s} (no files)'); continue
    for arm in arms:
        cells = dict(goal_own=[], goal_other=[], both_own=[], neither=[], start_own=[], start_other=[])
        seeds = 0
        for f in files:
            d = json.load(open(f)); pt = per_task(kind, d, arm)
            if not pt: continue
            seeds += 1
            for q, vals in pt.items():
                for i, v in enumerate(vals):
                    s, g = L[i]
                    cells['goal_own' if g == q else 'goal_other'].append(v); cells['start_own' if s == q else 'start_other'].append(v)
                    if s == q and g == q: cells['both_own'].append(v)
                    if s != q and g != q: cells['neither'].append(v)
        if not seeds: continue
        st = {k: dict(n=len(v), mean=float(np.mean(v)) if v else None) for k, v in cells.items()}
        OUT[f'{label} | {arm}'] = dict(env=env, arm=arm, seeds=seeds, files=len(files), task_regions=L, **st)
        f_ = lambda k: f"{st[k]['n']:3d} {st[k]['mean']:.2f}" if st[k]['mean'] is not None else '  -   -- '
        print(f"{label:34s} {arm:14s} {seeds:5d} | {f_('goal_own'):>10s} | {f_('goal_other'):>12s} | {f_('both_own'):>10s} | {f_('neither'):>8s}")
print('\ntask regions (start, goal) per env:'); [print(' ', e, labels(e)) for e in T]
json.dump(OUT, open(f'{R}/results/vstitch/region_split.json', 'w'), indent=1); print('wrote results/vstitch/region_split.json')

# ---- paper table (docs/paper/gen/table_split.tex): one row per setting and arm, means by goal location
TEX = os.path.join(R, '..', 'docs', 'paper', 'gen', 'table_split.tex')
ROWS = [('Medium point, map', 'agraph_local', 'Own map'), ('Medium point, map', 'agraph_merged', 'Merged map'),
        ('Medium ant, map', 'agraph_local', 'Own map'), ('Medium ant, map', 'agraph_merged', 'Merged map'),
        ('Large ant, map', 'agraph_local', 'Own map'), ('Large ant, map (bridge 3)', 'agraph_merged', 'Merged map, bridge'),
        ('Giant ant, map', 'agraph_local', 'Own map'), ('Giant ant, map', 'agraph_merged', 'Merged map'),
        ('Medium humanoid, map', 'agraph_local', 'Own map'), ('Medium humanoid, map', 'agraph_merged', 'Merged map'),
        ('Puzzle 3x3, map', 'agraph_local', 'Own map'), ('Puzzle 3x3, map', 'agraph_merged', 'Merged map'),
        ('Medium point, value', 'vstitch', 'Stitched value'),
        ('Medium ant, value', 'vlocal', 'Own value'), ('Medium ant, value', 'vstitch', 'Stitched value'),
        ('Puzzle 3x3, value', 'vcentral', 'Centralised value'), ('Puzzle 3x3, value', 'vstitch', 'Stitched value'), ('Puzzle 3x3, hybrid', 'vhybrid', 'Hybrid'),
        ('Puzzle 4x4, value', 'vcentral', 'Centralised value'), ('Puzzle 4x4, value', 'vstitch', 'Stitched value'), ('Puzzle 4x4, hybrid', 'vhybrid', 'Hybrid')]
lines = []; last = None
for label, arm, name in ROWS:
    k = f'{label} | {arm}'
    if k not in OUT: continue
    o = OUT[k]; setting = label.split(',')[0].replace('Large ant', 'Large ant maze').replace('Medium point', 'Medium point maze').replace('Medium ant', 'Medium ant maze').replace('Giant ant', 'Giant ant maze').replace('Medium humanoid', 'Medium humanoid maze')
    c = lambda key: f"{o[key]['mean']:.2f}" if o[key]['mean'] is not None else '--'
    first = setting if setting != last else ''; last = setting
    lines.append(f"{first} & {name} & {o['seeds']} & {c('goal_own')} & {c('goal_other')} & {c('both_own')} & {c('neither')} \\\\")
os.makedirs(os.path.dirname(TEX), exist_ok=True); open(TEX, 'w').write('\n'.join(lines) + '\n'); print('wrote', TEX, len(lines), 'rows')
