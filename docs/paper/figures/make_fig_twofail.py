# Two ways to fail (2026-12-25). Left: where the centralised value's failed episodes end on task 4 of the medium ant maze, and its dead-end cells. Middle: the server's
# route for a task the value map fails. Right: success per task. Reads results/vstitch/*.json, two_failures.json and the dumps. Writes fig_twofail.pdf/.png and gen/numbers_twofail.tex.
import json, glob, os, sys, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
H = os.path.dirname(os.path.abspath(__file__)); B = os.path.join(H, '..', '..', '..', 'subgoal_teaching'); V = f'{B}/results/vstitch'; sys.path.insert(0, f'{B}/st'); import two_failures as T
plt.rcParams.update({'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False, 'pdf.fonttype': 42}); BLUE, GREY, RED, INK = '#2563eb', '#9ca3af', '#dc2626', '#111827'
D = json.load(open(f'{V}/two_failures.json')); R = D['rows']; c = D['centralised']; tab = D['contingency']
fig, ax = plt.subplots(1, 3, figsize=(6.75, 2.3), gridspec_kw=dict(width_ratios=[1.25, 1.25, 1.8]))
def maze(a, title):
    for (x, y), w in zip(T.CX, T.CW):
        if w: a.add_patch(Rectangle((x - T.U / 2, y - T.U / 2), T.U, T.U, fc='#e5e7eb', ec='none'))
    a.set_xlim(T.CX[:, 0].min() + 1, T.CX[:, 0].max() - 1); a.set_ylim(T.CX[:, 1].min() + 1, T.CX[:, 1].max() - 1); a.set_aspect('equal'); a.axis('off'); a.set_title(title, fontsize=8)
maze(ax[0], '(a) task 4: dead end and route')
ends = []; cells = []; runs = [json.load(open(f)) for f in sorted(glob.glob(f'{V}/vstitch_ant_e50_vcentral_s*.json'))]
for d in runs:
    ends += [e['end'] for e in d['control']['vcentral']['episodes'] if e['task'] == 4 and not e['success']]
ends = np.array(ends); ep = [e for e in runs[0]['control']['vcentral']['episodes'] if e['task'] == 4][0]; r = np.random.default_rng(0); k = r.permutation(len(ends))[:300]
ax[0].scatter(ends[k, 0], ends[k, 1], s=3, color=RED, alpha=.35, lw=0, zorder=3)
mark = lambda a, p, m, t, dy=-2.4: (a.plot(*p, m, color=INK, ms=5, zorder=5), a.text(p[0], p[1] + dy, t, ha='center', va='center', fontsize=6.5, color=INK, zorder=6))
z = np.load(f"{B}/results/vmap_dumps/ant_e50_vmap_s0.npz"); pts = np.array(T.route_points(z, 4))[1:]; ax[0].plot(pts[:, 0], pts[:, 1], '-', color=BLUE, lw=1.3, marker='o', ms=2.2, zorder=4)
mark(ax[0], [16, 20], 'o', 'start'); mark(ax[0], [0, 20], '*', 'goal')
maze(ax[1], '(b) value map: an impossible hop'); z = np.load(f"{B}/results/vmap_dumps/mixed_vmap_s2.npz"); pts = np.array(T.route_points(z, 5))[1:]; ln = np.linalg.norm(np.diff(pts, axis=0), axis=1); k = int(ln.argmax())
ax[1].plot(pts[:, 0], pts[:, 1], '-', color=BLUE, lw=1.3, marker='o', ms=2.2, zorder=3); ax[1].plot(pts[k:k + 2, 0], pts[k:k + 2, 1], '-', color=RED, lw=2.2, zorder=4)
mark(ax[1], z['start_5'], 'o', 'start', 2.2); mark(ax[1], z['goal_5'], '*', 'goal', -2.0); print('panel b: longest hop', ln.max().round(1), 'units')
a = ax[2]; load = lambda t, k: np.array([np.mean(json.load(open(f))['control'][k]['per_task'], 0) for f in sorted(glob.glob(f'{V}/vstitch_{t}_s*.json')) if int(f.split('_s')[-1][:-5]) < 3]); x0 = 0; tk, tl = [], []
for lab, t in (('ant', 'ant_e50'), ('ant, stitch data', 'antstitch_e50')):
    cv, vm = load(t + '_vcentral', 'vcentral'), load(t + '_vmap', 'vmap')
    for t_ in range(5):
        x = x0 + t_; a.bar(x - .2, cv[:, t_].mean(), .38, color=GREY, lw=0, label='centralised value' if x == 0 else None); a.bar(x + .2, vm[:, t_].mean(), .38, color=BLUE, lw=0, label='value map' if x == 0 else None)
        a.plot([x - .2] * len(cv), cv[:, t_], '.', color=INK, ms=2.5); a.plot([x + .2] * len(vm), vm[:, t_], '.', color=INK, ms=2.5); tk.append(x); tl.append(str(t_ + 1))
    a.text(x0 + 2, -.27, f'task, {lab}', ha='center', va='top', fontsize=7); x0 += 5.8
a.set_xticks(tk); a.set_xticklabels(tl, fontsize=7); a.tick_params(length=2); a.set_ylim(0, 1.02); a.set_yticks([0, .5, 1]); a.set_title('(c) success per task (dots: seeds)', fontsize=8); a.legend(fontsize=6.5, frameon=False, loc='lower center', bbox_to_anchor=(.5, -.62), ncol=2, handlelength=1)
fig.tight_layout(pad=.3, w_pad=.8); fig.savefig(f'{H}/fig_twofail.pdf', bbox_inches='tight', pad_inches=.02); fig.savefig(f'{H}/fig_twofail.png', dpi=200, bbox_inches='tight', pad_inches=.02)
gap = {}
for lab, t in (('Ant', 'ant_e50'), ('Point', 'ro')): d = (load(t + '_vmap', 'vmap') - load(t + '_vcentral', 'vcentral')).mean(0); gap[lab] = (d.mean(), np.delete(d, 3).mean(), load(t + '_vmap', 'vmap').mean(0)[3], load(t + '_vcentral', 'vcentral').mean(0)[3])
st_ = [q['success'] for q in c['rows'] if q['start_in_dead_end']]; ns = [q['success'] for q in c['rows'] if not q['start_in_dead_end']]; n0 = lambda v: f'{v:.2f}'.replace('-0.00', '0.00')
m = dict(FailedEpisodes=f"{c['failed_episodes']:,}".replace(',', '\\,'), InDead=f"{100 * c['in_dead_end_cell']:.0f}", Chance=f"{100 * c['chance']:.0f}", StartDead=n0(np.mean(st_)), StartClear=n0(np.mean(ns)), StartDeadN=len(st_), StartClearN=len(ns),
         FalseFail=tab['false edge']['fail'], FalseSucceed=tab['false edge']['succeed'], CleanFail=tab['clean route']['fail'], CleanSucceed=tab['clean route']['succeed'], Routes=sum(sum(v.values()) for v in tab.values()),
         FalseTotal=sum(tab['false edge'].values()), CleanTotal=sum(tab['clean route'].values()), AntGap=n0(gap['Ant'][0]), AntGapRest=n0(gap['Ant'][1]), AntTaskFourMap=n0(gap['Ant'][2]), AntTaskFourCen=n0(gap['Ant'][3]), PointGap=n0(gap['Point'][0]), PointGapRest=n0(gap['Point'][1]), PointTaskFourMap=n0(gap['Point'][2]), PointTaskFourCen=n0(gap['Point'][3]))
open(f'{H}/../gen/numbers_twofail.tex', 'w').write('% generated by figures/make_fig_twofail.py; do not edit\n' + '\n'.join(f'\\newcommand{{\\TF{k}}}{{{v}}}' for k, v in m.items()) + '\n'); print(m)
