# Estimated against true distance (2026-12-24): what each estimator says the distance to the goal is, in its own near-range unit, against the truth.
# Composed = the value map's shortest-path cost (and its route length in one-hop edges); pooled = the centralised agent's value; stitched = the global network.
# Reads results/vstitch/vstitch_curve_{point,ant}_s*.json and vstitch_puzzlen_curve_{p33,p44,p45}_s*.json (written by --curve in st/vstitch.py and
# st/vstitch_puzzle_n.py). Writes fig_hops.pdf/.png and gen/numbers_hops.tex. Run: python3 -I make_fig_hops.py
import json, glob, os, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt, matplotlib.ticker
H = os.path.dirname(os.path.abspath(__file__)); V = os.path.join(H, '..', '..', '..', 'subgoal_teaching', 'results', 'vstitch')
plt.rcParams.update({'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False, 'pdf.fonttype': 42})
SET = [('point', 'Point maze', f'{V}/vstitch_curve_point_s*.json', 'cells', 2), ('ant', 'Ant maze', f'{V}/vstitch_curve_ant_s*.json', 'cells', 2),
       ('pthree', 'Puzzle 3x3', f'{V}/vstitch_puzzlen_curve_p33_s*.json', 'presses', 1), ('pfour', 'Puzzle 4x4', f'{V}/vstitch_puzzlen_curve_p44_s*.json', 'presses', 1), ('pfive', 'Puzzle 4x5', f'{V}/vstitch_puzzlen_curve_p45_s*.json', 'presses', 2)]
EST = [('composed', 'value map (composed)', '#2563eb'), ('pooled', 'centralised value', '#9ca3af'), ('netfar', 'stitched network', '#f59e0b')]
NUM = ['Zero', 'One', 'Two', 'Three', 'Four', 'Five', 'Six', 'Seven', 'Eight', 'Nine', 'Ten', 'Eleven', 'Twelve']
def load(pat, kind):
    out = []
    for f in sorted(glob.glob(pat)):
        d = json.load(open(f)); tk = 'true_geo' if kind == 'cells' else 'true_presses'; div = float(d['onehop_scale']['unit']) if kind == 'cells' else 1.0; rows = []
        for c in d['curve']:
            tr = np.array(c[tk], float) / div; ok = np.isfinite(tr) & (tr > 0)
            rows.append(np.stack([np.array(c['hops'], float)[ok], tr[ok], np.array(c['composed'], float)[ok], np.array(c['pooled'], float)[ok], np.array(c['netfar'], float)[ok]], 1))
        out.append(np.concatenate(rows))
    return out
def table(X, t0, tmax=12):
    """per true-distance bin (rounded): n, median route hops, and each estimate divided by its own unit (its median per true unit at distance t0)"""
    t = np.round(X[:, 1]); bins = [b for b in range(1, tmax + 1) if (t == b).sum() >= 20]; unit = {}
    for j, (k, _, _) in enumerate(EST): m = t == t0; unit[k] = float(np.median(X[m, 2 + j] / X[m, 1]))
    rows = {}
    for b in bins:
        m = t == b; rows[b] = dict(n=int(m.sum()), hops=float(np.median(X[m, 0])), **{k: float(np.median(X[m, 2 + j] / unit[k])) for j, (k, _, _) in enumerate(EST)}, **{k + '_q': (float(np.percentile(X[m, 2 + j] / unit[k], 25)), float(np.percentile(X[m, 2 + j] / unit[k], 75))) for j, (k, _, _) in enumerate(EST)})
    return rows, unit
fig, axs = plt.subplots(1, len(SET), figsize=(6.75, 1.6)); mac = []; TAB = {}
for ax, (key, title, pat, kind, t0) in zip(axs, SET):
    S = load(pat, kind); ax.set_title(title if S else f'{title} (pending)', fontsize=8)
    if not S: ax.axis('off'); continue
    X = np.concatenate(S); rows, unit = table(X, t0); TAB[key] = (rows, unit); bs = sorted(rows); lim = max(bs) + 0.5
    ax.plot([0, lim], [0, lim], color='#111827', lw=0.6, ls=':')
    for k, lab, col in EST:
        y = [rows[b][k] for b in bs]; ax.plot(bs, y, color=col, lw=1.6 if k == 'composed' else 1.2, marker='o', ms=2.2, label=lab)
        if k == 'composed': ax.fill_between(bs, [rows[b][k + '_q'][0] for b in bs], [rows[b][k + '_q'][1] for b in bs], color=col, alpha=0.12, lw=0)
    ax.set_xlim(0, lim); ax.set_ylim(0, max(lim, max(rows[b]['composed'] for b in bs) + 0.5)); ax.set_xlabel(f'true distance ({kind})', fontsize=7); ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(nbins=4, integer=True)); ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(nbins=4, integer=True)); ax.grid(color='#e5e7eb', lw=0.5); ax.set_axisbelow(True); ax.tick_params(labelsize=7)
    far = bs[-1]; K = key.capitalize()
    mac += [f'\\newcommand{{\\Hops{K}Far}}{{{far}}}', f'\\newcommand{{\\Hops{K}FarHops}}{{{rows[far]["hops"]:.0f}}}', f'\\newcommand{{\\Hops{K}Seeds}}{{{len(S)}}}', f'\\newcommand{{\\Hops{K}Unit}}{{{t0}}}']
    mac += [f'\\newcommand{{\\Hops{K}{k.capitalize()}Far}}{{{rows[far][k]:.1f}}}' for k, _, _ in EST]
    mac += [f'\\newcommand{{\\Hops{K}{k.capitalize()}Unit}}{{{unit[k]:.0f}}}' for k, _, _ in EST]
    mid = [b for b in bs if b >= 6]; mid = mid[0] if mid else far
    mac += [f'\\newcommand{{\\Hops{K}Mid}}{{{mid}}}'] + [f'\\newcommand{{\\Hops{K}{k.capitalize()}Mid}}{{{rows[mid][k]:.1f}}}' for k, _, _ in EST]
    # route optimality: share of pairs whose value-map route has more edges than the true distance (puzzle: presses)
    if kind == 'presses': mac.append(f'\\newcommand{{\\Hops{K}LongRoutes}}{{{100 * float(np.mean(X[:, 0] > X[:, 1])):.0f}}}')
axs[0].set_ylabel('estimated distance\n(own one-hop unit)', fontsize=7); axs[2].legend(fontsize=5.5, frameon=False, loc='upper left', handlelength=1.2)
fig.tight_layout(pad=0.3, w_pad=0.5); fig.savefig(f'{H}/fig_hops.pdf'); fig.savefig(f'{H}/fig_hops.png', dpi=160); plt.close(fig)
os.makedirs(f'{H}/../gen', exist_ok=True); open(f'{H}/../gen/numbers_hops.tex', 'w').write('% generated by figures/make_fig_hops.py from results/vstitch/*curve*; do not edit\n' + '\n'.join(mac) + '\n')
for key, (rows, unit) in TAB.items():
    print(key, 'units', {k: round(v, 1) for k, v in unit.items()}); print('  ' + ' | '.join(f'{b}: n{r["n"]} h{r["hops"]:.0f} c{r["composed"]:.1f} p{r["pooled"]:.1f} s{r["netfar"]:.1f}' for b, r in rows.items()))
print('written', len(mac), 'macros')
