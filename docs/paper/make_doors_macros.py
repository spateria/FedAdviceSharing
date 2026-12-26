# Generates gen/numbers_doors.tex (macros \Doors*) for tab:doors and app:doors from results/vstitch/vstitch_doors_*.json (2026-12-26).
# Mean over agents and the seeds present, worst agent over seeds in brackets; a missing fleet gives "--" and a seed count of 0. Run: python3 -I make_doors_macros.py
import json, glob, os, numpy as np
H = os.path.dirname(os.path.abspath(__file__)); V = os.path.join(H, '..', '..', 'subgoal_teaching', 'results', 'vstitch')
mac = []
def M(n, v): mac.append(f'\\newcommand{{\\{n}}}{{{v}}}')
def load(tag):
    out = {}
    for f in sorted(glob.glob(f'{V}/vstitch_doors_{tag}_s*.json')):
        d = json.load(open(f)); out[int(d['seed'])] = d['control']
    return out
def cell(runs, arm):
    v = [c[arm] for c in runs.values() if arm in c]
    if not v: return '--'
    return f"{np.mean([x['mean'] for x in v]):.2f} ({min(x['worst'] for x in v):.2f})"
for tag, name, arms in [('ball', 'Ball', dict(Cen='vcentral', Own='vlocal', VMap='vmap', Node='vmap_node')), ('ant', 'Ant', dict(Cen='vcentral', Own='vlocal', VMap='vmap', Node='vmap_node')),
                        ('single', 'Single', dict(VMap='vmap', Node='vmap_node')), ('paired', 'Paired', dict(VMap='vmap', Node='vmap_node'))]:
    runs = load(tag); M(f'Doors{name}Seeds', len(runs))
    for k, arm in arms.items(): M(f'Doors{name}{k}', cell(runs, arm))
# prediction 1 on the paired fleet: balls are agents 0-3, ants 4-7; the closed body is the ant on tasks 1-2 and the ball on tasks 3-4
runs = load('paired')
if runs:
    closed, t5 = [], []
    for c in runs.values():
        pt = np.array(c['vmap']['per_task'])  # agents x tasks
        closed += list(pt[4:8, 0:2].ravel()) + list(pt[0:4, 2:4].ravel()); t5 += list(pt[:, 4])
    cm, fm = float(np.mean(closed)), float(np.mean(t5))
    verdict = 'holds' if cm <= 0.3 and fm >= 0.8 else 'fails'
    M('DoorsPredOne', f'{verdict} ({len(runs)} seed{"s" if len(runs) > 1 else ""}: closed-body tasks {cm:.2f}, task 5 {fm:.2f})')
else:
    M('DoorsPredOne', 'pending (the paired run had not finished)')
os.makedirs(f'{H}/gen', exist_ok=True); open(f'{H}/gen/numbers_doors.tex', 'w').write('\n'.join(mac) + '\n'); print('\n'.join(mac))
