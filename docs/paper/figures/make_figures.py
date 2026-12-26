# Paper figures for FAWM, from the logged JSON (docs/figures/*.json) and the numbers in STATUS.md / the outline. Run: python3 -I make_figures.py  (writes PDFs next to it)
import json, os, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
H = os.path.dirname(os.path.abspath(__file__)); SRC = os.path.join(H, '..', '..', 'figures')
plt.rcParams.update({'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False, 'pdf.fonttype': 42})
Q = ['#2563eb', '#dc2626', '#16a34a', '#9333ea']; GREY = '#9ca3af'; DARK = '#111827'
mz = json.load(open(f'{SRC}/mazes.json'))

def draw_maze(ax, name):
    m = mz[name]; u = m['unit']
    for i, j, wall, (x, y) in m['cells']:
        if wall: ax.add_patch(plt.Rectangle((x - u / 2, y - u / 2), u, u, color='#e5e7eb', lw=0))
    xs = [c[3][0] for c in m['cells']]; ys = [c[3][1] for c in m['cells']]
    ax.set_xlim(min(xs) - u / 2, max(xs) + u / 2); ax.set_ylim(min(ys) - u / 2, max(ys) + u / 2); ax.set_aspect('equal'); ax.axis('off')

def fig_maps():
    a = json.load(open(f'{SRC}/maps_large_ant_s0.json')); name = a['env']
    fig, axs = plt.subplots(1, 3, figsize=(6.75, 2.0))
    for ax, title in zip(axs, ['(a) four own maps, one per agent', '(b) merged map: 2 parts', '(c) merged map + bridge: 1 part']): draw_maze(ax, name); ax.set_title(title, fontsize=8)
    for q, g in enumerate(a['agents']):
        N = np.array(g['nodes'])
        for i, j in g['edges']: axs[0].plot(N[[i, j], 0], N[[i, j], 1], color=Q[q], lw=0.6, alpha=0.8)
        axs[0].scatter(N[:, 0], N[:, 1], s=4, color=Q[q], zorder=3)
    M = np.array(a['merged']['nodes']); parts = np.array(a['merged']['parts_before']); be = set(map(tuple, a['merged']['bridge_edges']))
    for ax, show_bridge in ((axs[1], False), (axs[2], True)):
        for i, j in a['merged']['edges']:
            if (i, j) in be or (j, i) in be:
                if show_bridge: ax.plot(M[[i, j], 0], M[[i, j], 1], color='#f59e0b', lw=1.6, zorder=4)
            else: ax.plot(M[[i, j], 0], M[[i, j], 1], color=DARK, lw=0.5, alpha=0.7)
        cols = [Q[p % 4] if not show_bridge else DARK for p in parts]
        ax.scatter(M[:, 0], M[:, 1], s=4, c=cols, zorder=3)
    for ax in axs: 
        for t in mz[name]['tasks']: ax.scatter(*t[1], marker='*', s=18, color='#f59e0b', edgecolor=DARK, lw=0.3, zorder=5)
    fig.tight_layout(pad=0.3); fig.savefig(f'{H}/fig_maps.pdf'); fig.savefig(f'{H}/fig_maps.png', dpi=130); plt.close(fig)

def fig_reliability():
    # Table 3 (3 seeds, 10 episodes): success of the merged map against the number of false-edge senders among 10
    k = [0, 1, 2, 3]
    data = {'Point': dict(plain=[0.89, 0.28, 0.26, 0.02], strict=[0.93, 0.93, 0.93, 0.94], vote=[None, 0.76, 0.78, 0.72], krum=[None, 0.72, 0.47, 0.35], weight=[None, 0.48, 0.44, 0.05]),
            'Ant': dict(plain=[0.93, 0.21, 0.18, 0.02], strict=[0.94, 0.94, 0.94, 0.96], vote=[None, 0.73, 0.60, 0.11], krum=[None, 0.93, 0.35, 0.23], weight=[None, 0.43, 0.37, 0.01]),
            'Puzzle': dict(plain=[0.98, 0.30, 0.01, 0.01], strict=[0.98, 0.99, 0.99, 0.98])}
    lab = dict(plain='plain union', strict='reliability rule (ours)', vote='majority vote', krum='multi-Krum ($f$ known)', weight='credibility weight')
    sty = dict(plain=dict(color=GREY, marker='o'), strict=dict(color='#dc2626', marker='s'), vote=dict(color='#2563eb', marker='^', ls='--'), krum=dict(color='#16a34a', marker='v', ls='--'), weight=dict(color='#9333ea', marker='D', ls='--'))
    fig, axs = plt.subplots(1, 3, figsize=(6.75, 2.1), sharey=True)
    for ax, (name, d) in zip(axs, data.items()):
        for key, ys in d.items():
            xs = [x for x, y in zip(k, ys) if y is not None]; yy = [y for y in ys if y is not None]
            ax.plot(xs, yy, lw=1, ms=3.5, label=lab[key], **sty[key])
        ax.set_title(name, fontsize=8); ax.set_xticks(k); ax.set_xlabel('faulty senders'); ax.set_ylim(-0.03, 1.05)
    axs[0].set_ylabel('success (merged map)'); fig.legend(*axs[0].get_legend_handles_labels(), fontsize=6.5, ncol=5, frameon=False, loc='lower center', bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(pad=0.3, rect=(0, 0.1, 1, 1)); fig.savefig(f'{H}/fig_reliability.pdf'); fig.savefig(f'{H}/fig_reliability.png', dpi=130); plt.close(fig)

def fig_direct():
    # Table 2b: where is the map needed? alone / direct goal / own map / merged map, per setting (10-episode, 3-seed numbers; puzzle 3 seeds)
    S = ['Medium\npoint', 'Medium\nant', 'Large\nant', 'Puzzle\n3x3', 'Cube\n(table)']
    rows = {'alone': [0.10, 0.15, 0.00, 0.00, 0.14], 'direct goal': [0.24, 0.00, 0.00, 0.00, 0.31], 'own map': [0.45, 0.32, 0.03, 0.39, 0.30], 'merged map': [0.89, 0.94, 0.87, 0.99, 0.31]}
    cols = [GREY, '#f59e0b', '#2563eb', '#dc2626']; x = np.arange(len(S)); w = 0.2
    fig, ax = plt.subplots(figsize=(3.3, 2.1))
    for i, (k, v) in enumerate(rows.items()): ax.bar(x + (i - 1.5) * w, v, w, label=k, color=cols[i])
    ax.set_xticks(x); ax.set_xticklabels(S, fontsize=7); ax.set_ylabel('success'); ax.set_ylim(0, 1.12); ax.legend(fontsize=6, frameon=False, ncol=4, loc='lower center', bbox_to_anchor=(0.5, -0.42))
    ax.axvline(3.5, color=GREY, lw=0.5, ls=':'); ax.text(1.5, 1.04, 'channel has topology', ha='center', fontsize=6, color='#374151'); ax.text(4.0, 1.04, 'open', ha='center', fontsize=6, color='#374151')
    fig.tight_layout(pad=0.3); fig.savefig(f'{H}/fig_direct.pdf'); fig.savefig(f'{H}/fig_direct.png', dpi=130); plt.close(fig)

def fig_bytes():
    # Table 4 / Section 4.5 (medium point, same split and seeds): bytes per agent per round against fleet success
    pts = [('alone', 1, 0.10), ('value head averaged', 4.2e6, 0.07), ('high policy averaged', 2.1e6, 0.25), ('subgoal pool', 1e5, 0.30), ('channel trajectories', 8e5, 0.41), ('channel trajectories + planner', 8e5, 0.89), ('TTGS, own data', 1, 0.39), ('single map for all', 1e3, 0.41), ('merged map (ours)', 1e3, 0.89)]
    fig, ax = plt.subplots(figsize=(3.3, 1.9))
    for name, b, s in pts:
        c = '#dc2626' if 'ours' in name else (GREY if b == 1 else '#2563eb'); ax.scatter(b, s, s=18, color=c, zorder=3)
        off = {'single map for all': (4, -9), 'subgoal pool': (4, 3), 'channel trajectories': (-70, 5), 'channel trajectories + planner': (-105, 4), 'high policy averaged': (-50, -10), 'value head averaged': (-60, -9), 'merged map (ours)': (-45, 6)}.get(name, (4, 2)); ax.annotate(name, (b, s), textcoords='offset points', xytext=off, fontsize=6)
    ax.set_xscale('log'); ax.set_xlim(0.5, 3e7); ax.set_ylim(0, 1.0); ax.set_xlabel('bytes per agent per round (1 = nothing shared)'); ax.set_ylabel('fleet success')
    ax.axhline(1.00, color=GREY, lw=0.5, ls=':'); ax.text(0.6, 0.93, 'centralised + planner 1.00', fontsize=6, color='#374151')
    fig.tight_layout(pad=0.3); fig.savefig(f'{H}/fig_bytes.pdf'); fig.savefig(f'{H}/fig_bytes.png', dpi=130); plt.close(fig)

def fig_margin():
    # Table 2: overlap margin and the bridge (medium point)
    lab = ['margin 2', 'margin 1', 'margin 0.5', 'touch (0)', 'touch + bridge', 'gap 1']; v = [0.89, 0.84, 0.75, 0.40, 0.71, 0.37]
    fig, ax = plt.subplots(figsize=(3.3, 1.6)); ax.bar(range(6), v, color=[DARK, DARK, DARK, GREY, '#f59e0b', GREY])
    ax.set_xticks(range(6)); ax.set_xticklabels(lab, fontsize=6.5); ax.set_ylabel('success (merged map)'); ax.set_ylim(0, 1)
    for i, y in enumerate(v): ax.text(i, y + 0.02, f'{y:.2f}', ha='center', fontsize=6)
    fig.tight_layout(pad=0.3); fig.savefig(f'{H}/fig_margin.pdf'); fig.savefig(f'{H}/fig_margin.png', dpi=130); plt.close(fig)


def fig_method():
    """Figure 1: the method on the medium point maze (real logged maps, seed 0): (a) four agents, four regions, private bodies; (b) one agent's map; (c) merged map; (d) readout."""
    a = json.load(open(f'{SRC}/maps_medium_point_s0.json')); name = a['env']
    fig, axs = plt.subplots(1, 4, figsize=(6.75, 2.15))
    titles = ['(a) fleet: 4 regions, private bodies,\nshared channel = position', '(b) agent 0: abstract map of\nits own data (nodes, edges, steps)', '(c) server: merge by radius,\nbridge gaps; 1 KB per agent', '(d) readout: Dijkstra, farthest node\nin reach -> private low-level controller']
    for ax, t in zip(axs, titles): draw_maze(ax, name); ax.set_title(t, fontsize=6.5)
    m = mz[name]; xs = [c[3][0] for c in m['cells']]; ys = [c[3][1] for c in m['cells']]; cx, cy = 10, 10
    x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
    for q, (sx, sy) in enumerate([(0, 0), (1, 0), (0, 1), (1, 1)]):
        axs[0].add_patch(plt.Rectangle((x0 if sx == 0 else cx, y0 if sy == 0 else cy), (cx - x0) if sx == 0 else (x1 - cx), (cy - y0) if sy == 0 else (y1 - cy), color=Q[q], alpha=0.18, lw=0))
        axs[0].text(x0 + 2 if sx == 0 else x1 - 2, y0 + 2 if sy == 0 else y1 - 2, f'agent {q}', fontsize=6, color=Q[q], ha='left' if sx == 0 else 'right', va='bottom' if sy == 0 else 'top')
    g = a['agents'][0]; N = np.array(g['nodes'])
    for i, j in g['edges']: axs[1].plot(N[[i, j], 0], N[[i, j], 1], color=Q[0], lw=0.8)
    axs[1].scatter(N[:, 0], N[:, 1], s=6, color=Q[0], zorder=3)
    M = np.array(a['merged']['nodes']); be = set(map(tuple, a['merged']['bridge_edges']))
    for ax in axs[2:]:
        for i, j in a['merged']['edges']:
            col = '#f59e0b' if ((i, j) in be or (j, i) in be) else DARK; ax.plot(M[[i, j], 0], M[[i, j], 1], color=col, lw=0.5 if col == DARK else 1.4, alpha=0.7)
        ax.scatter(M[:, 0], M[:, 1], s=5, color=DARK, zorder=3)
    # (d) a planned path: Dijkstra on the merged graph between two far nodes, hop costs = 1 (illustration only)
    import heapq
    adj = {}
    for i, j in a['merged']['edges']: adj.setdefault(i, []).append(j); adj.setdefault(j, []).append(i)
    s_node = int(np.argmin(np.linalg.norm(M - np.array([x0 + 2, y0 + 2]), axis=1))); g_node = int(np.argmin(np.linalg.norm(M - np.array([x1 - 2, y1 - 2]), axis=1)))
    dist = {s_node: 0}; prev = {}; pq = [(0, s_node)]
    while pq:
        d, u = heapq.heappop(pq)
        if d > dist.get(u, 1e9): continue
        for v in adj.get(u, []):
            nd = d + float(np.linalg.norm(M[u] - M[v]))
            if nd < dist.get(v, 1e9): dist[v] = nd; prev[v] = u; heapq.heappush(pq, (nd, v))
    if g_node in dist:
        path = [g_node]
        while path[-1] != s_node: path.append(prev[path[-1]])
        P = M[path[::-1]]; axs[3].plot(P[:, 0], P[:, 1], color='#dc2626', lw=1.6, zorder=4)
        axs[3].scatter(*P[0], s=30, color=Q[0], edgecolor=DARK, lw=0.4, zorder=6); axs[3].scatter(*P[-1], marker='*', s=50, color='#f59e0b', edgecolor=DARK, lw=0.4, zorder=6)
        k = min(2, len(P) - 1); axs[3].scatter(*P[k], s=26, facecolor='white', edgecolor='#dc2626', lw=1.2, zorder=6); axs[3].annotate('subgoal', P[k], textcoords='offset points', xytext=(4, -9), fontsize=6, color='#dc2626')
        axs[3].annotate('agent', P[0], textcoords='offset points', xytext=(-4, 5), fontsize=6, color=Q[0]); axs[3].annotate('goal', P[-1], textcoords='offset points', xytext=(-16, -9), fontsize=6)
    fig.tight_layout(pad=0.3, rect=(0, 0, 1, 0.97)); fig.savefig(f'{H}/fig_method.pdf'); fig.savefig(f'{H}/fig_method.png', dpi=130); plt.close(fig)


def fig_operator():
    """The composition operator as a schematic: local cost models -> min-plus closure at the server -> planner readout by each agent; the three instances below."""
    from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
    fig, ax = plt.subplots(figsize=(7.0, 3.0)); ax.set_xlim(0, 10); ax.set_ylim(0, 4.3); ax.axis('off')
    cols = ['#4C72B0', '#DD8452', '#55A868', '#C44E52']
    def box(x, y, w, h, text, fc='#f4f4f4', ec='#555555', fs=8, lw=0.9):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.04,rounding_size=0.12', fc=fc, ec=ec, lw=lw)); ax.text(x + w / 2, y + h / 2, text, ha='center', va='center', fontsize=fs, linespacing=1.25)
    def arrow(x0, y0, x1, y1, c='#555555'): ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle='-|>', mutation_scale=9, lw=0.9, color=c))
    # agents and local cost models
    for j in range(4):
        x = 0.3 + j * 1.55
        box(x, 3.35, 1.3, 0.75, f'agent {j + 1}\nprivate', fc='white', ec=cols[j], fs=7.5, lw=1.2)
        box(x, 2.2, 1.3, 0.75, f'$(P_{j + 1}, c_{j + 1})$\none-hop costs', fc='#fbfbfb', ec=cols[j], fs=7.5, lw=1.0)
        arrow(x + 0.65, 3.33, x + 0.65, 2.98, cols[j]); arrow(x + 0.65, 2.18, 3.4 + (j - 1.5) * 0.35, 1.72, cols[j])
    # server
    box(1.6, 0.95, 3.6, 0.78, 'server, no data\n$C = \\mathrm{cl}_{(\\min,+)}(\\min_j c_j \\cup \\mathrm{bridges})$', fc='#eef2f8', ec='#2b4c7e', fs=8, lw=1.2)
    arrow(5.22, 1.34, 6.05, 1.34)
    # readout
    box(6.1, 0.95, 3.6, 0.78, 'agent at $z(s)$, goal $g$\n$w^* = \\arg\\min_{w \\in \\rho_j}\\, c(z(s), w) + C(w, g)$', fc='#f8f3ee', ec='#9c5a1e', fs=8, lw=1.2)
    ax.text(7.9, 0.72, 'hand $w^*$ to the private controller; replan when the channel changes', ha='center', va='top', fontsize=7, color='#444444')
    # instances
    ax.text(6.4, 4.1, 'estimator $c_j$', fontsize=7.5, fontweight='bold', va='top'); ax.text(6.4, 3.8, 'observed transitions', fontsize=7.5, va='top'); ax.text(6.4, 3.5, 'goal-conditioned value', fontsize=7.5, va='top'); ax.text(6.4, 3.2, 'value + one-hop fit', fontsize=7.5, va='top'); ax.text(6.4, 2.9, 'min of the two', fontsize=7.5, va='top')
    ax.text(8.55, 4.1, 'instance', fontsize=7.5, fontweight='bold', va='top'); ax.text(8.55, 3.8, 'merged map', fontsize=7.5, va='top'); ax.text(8.55, 3.5, 'stitched value', fontsize=7.5, va='top'); ax.text(8.55, 3.2, 'value map', fontsize=7.5, va='top'); ax.text(8.55, 2.9, 'value map, data edges', fontsize=7.5, va='top')
    ax.plot([6.3, 9.8], [3.93, 3.93], color='#999999', lw=0.6); ax.plot([6.3, 9.8], [2.6, 2.6], color='#999999', lw=0.6)
    fig.tight_layout(pad=0.2); fig.savefig(f'{H}/fig_operator.pdf'); fig.savefig(f'{H}/fig_operator.png', dpi=160); plt.close(fig)

if __name__ == '__main__':
    fig_maps(); fig_reliability(); fig_direct(); fig_bytes(); fig_margin(); fig_method(); fig_operator(); print('figures written to', H)
