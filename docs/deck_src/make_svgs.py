import json, sys, os, numpy as np
sys.path.insert(0, os.path.expanduser('~/next_work/subgoal_teaching/st'))
from abstract_graph import AbstractGraph
OUT = sys.argv[1]
d = json.load(open(sys.argv[2])); M = np.array(d['maze'])
COL = ['#1F7A6D', '#B8781F', '#3A4F8C', '#C4576B']
TEAL, AMBER, NAVY, LINE, BODY = '#1F7A6D', '#B8781F', '#14213D', '#D7DBD3', '#4A5568'
U, OX, SUF, SZ = (84, 14, '', 700) if len(sys.argv) < 4 else (62, 12, '520', 520)

def px(x): return OX + (x / 4 + 1.5) * U
def maze_svg(parts, w=None, h=None):
    w = w or SZ; h = h or SZ
    s = [f'<svg width="{w}" height="{h}" viewBox="0 0 {w} {h}" xmlns="http://www.w3.org/2000/svg">', f'<rect width="{w}" height="{h}" fill="#FFFFFE"/>']
    for i in range(8):
        for j in range(8):
            if M[i, j]: s.append(f'<rect x="{OX + j * U}" y="{OX + i * U}" width="{U}" height="{U}" fill="{LINE}"/>')
    s += parts; s.append('</svg>'); return '\n'.join(s)

# 1. regions: sample points per agent
parts = [f'<line x1="{px(10):.0f}" y1="{OX}" x2="{px(10):.0f}" y2="{OX + 8 * U}" stroke="{NAVY}" stroke-width="2" stroke-dasharray="8 8"/>',
         f'<line x1="{OX}" y1="{px(10):.0f}" x2="{OX + 8 * U}" y2="{px(10):.0f}" stroke="{NAVY}" stroke-width="2" stroke-dasharray="8 8"/>']
for a in d['agents']:
    P = np.array(a['sample'])[::24]
    for x, y in P: parts.append(f'<circle cx="{px(x):.0f}" cy="{px(y):.0f}" r="4" fill="{COL[a["q"]]}" fill-opacity="0.8"/>')
open(f'{OUT}/fig_regions{SUF}.svg', 'w').write(maze_svg(parts))

# 2. local grid graphs per agent (cells as squares, edges as lines)
def cc(c): return (c[0] + 0.5) * 2.0 - 2.0  # grid cell index -> x-y centre (cell 2, origin -2)
parts = []
for a in d['agents']:
    col = COL[a['q']]
    for c in a['cells']: parts.append(f'<rect x="{px(cc(c[:1])) - U / 4:.0f}" y="{px(cc(c[1:])) - U / 4:.0f}" width="{U / 2:.0f}" height="{U / 2:.0f}" rx="6" fill="{col}" fill-opacity="0.25"/>')
    for e in a['cell_edges']:
        (x1, y1), (x2, y2) = e
        parts.append(f'<line x1="{px(cc([x1])):.0f}" y1="{px(cc([y1])):.0f}" x2="{px(cc([x2])):.0f}" y2="{px(cc([y2])):.0f}" stroke="{col}" stroke-width="3"/>')
    for c in a['cells']: parts.append(f'<circle cx="{px(cc(c[:1])):.0f}" cy="{px(cc(c[1:])):.0f}" r="6" fill="{col}"/>')
open(f'{OUT}/fig_local{SUF}.svg', 'w').write(maze_svg(parts))

# 3. merged grid graph (one colour) + learned abstraction merged nodes
cells = {}; edges = {}
for a in d['agents']:
    for c in a['cells']: cells[tuple(c)] = 1
    for e in a['cell_edges']: edges[frozenset((tuple(e[0]), tuple(e[1])))] = 1
parts = []
for e in edges:
    (x1, y1), (x2, y2) = tuple(e)
    parts.append(f'<line x1="{px(cc([x1])):.0f}" y1="{px(cc([y1])):.0f}" x2="{px(cc([x2])):.0f}" y2="{px(cc([y2])):.0f}" stroke="{TEAL}" stroke-width="3"/>')
for c in cells: parts.append(f'<circle cx="{px(cc(c[:1])):.0f}" cy="{px(cc(c[1:])):.0f}" r="6" fill="{TEAL}"/>')
open(f'{OUT}/fig_merged{SUF}.svg', 'w').write(maze_svg(parts))
msgs = [dict(nodes=a['anodes'], edges=[(i, j, 1.0, 2) for i, j in a['aedges']]) for a in d['agents']]
G = AbstractGraph.merge(msgs, float(np.mean([a['radius'] for a in d['agents']])))
parts = []
for (i, j), c in G.edges.items():
    parts.append(f'<line x1="{px(G.C[i][0]):.0f}" y1="{px(G.C[i][1]):.0f}" x2="{px(G.C[j][0]):.0f}" y2="{px(G.C[j][1]):.0f}" stroke="{AMBER}" stroke-width="3"/>')
for x, y in G.C: parts.append(f'<circle cx="{px(x):.0f}" cy="{px(y):.0f}" r="{G.r / 4 * U / 2:.0f}" fill="{AMBER}" fill-opacity="0.15"/>')
for x, y in G.C: parts.append(f'<circle cx="{px(x):.0f}" cy="{px(y):.0f}" r="7" fill="{AMBER}"/>')
open(f'{OUT}/fig_learned{SUF}.svg', 'w').write(maze_svg(parts))
print('merged grid', len(cells), len(edges), 'learned merged', len(G.C), len(G.edges), 'radius', round(G.r, 2))

# 4. network glyph helper
def net(x, y, layers, col, w=180, h=160, r=7):
    """Feed-forward network glyph: layers = list of node counts (capped at 6 drawn), left to right."""
    s = []; cols = []
    n_l = len(layers); dx = w / (n_l - 1)
    for li, n in enumerate(layers):
        k = min(n, 6); ys = [y + h / 2 + (t - (k - 1) / 2) * (h / max(k - 1, 1)) * 0.9 for t in range(k)] if k > 1 else [y + h / 2]
        cols.append([(x + li * dx, yy) for yy in ys])
    for a, b in zip(cols[:-1], cols[1:]):
        for (x1, y1) in a:
            for (x2, y2) in b: s.append(f'<line x1="{x1:.0f}" y1="{y1:.0f}" x2="{x2:.0f}" y2="{y2:.0f}" stroke="{col}" stroke-width="1" stroke-opacity="0.5"/>')
    for c in cols:
        for (cx, cy) in c: s.append(f'<circle cx="{cx:.0f}" cy="{cy:.0f}" r="{r}" fill="#FFFFFE" stroke="{col}" stroke-width="2.5"/>')
    return s

def svg(w, h, parts): return '\n'.join([f'<svg width="{w}" height="{h}" viewBox="0 0 {w} {h}" xmlns="http://www.w3.org/2000/svg">'] + parts + ['</svg>'])

# 4a. policy averaging: three different networks -> mean
parts = []
specs = [(2, 2, COL[0]), (29, 8, COL[2]), (69, 21, COL[3])]
for k, (i, o, col) in enumerate(specs):
    y = 40 + k * 210
    parts.append(f'<rect x="20" y="{y - 20}" width="300" height="200" rx="16" fill="#FFFFFE" stroke="{col}" stroke-width="2"/>')
    parts += net(60, y + 30, [i, 6, 6, o], col, w=220, h=120)
    parts.append(f'<path d="M 340 {y + 80} L 470 {y + 80} L 470 360" fill="none" stroke="{BODY}" stroke-width="3"/>')
parts.append(f'<path d="M 470 360 L 560 360" fill="none" stroke="{BODY}" stroke-width="3"/>')
parts.append(f'<rect x="560" y="300" width="220" height="120" rx="16" fill="#F6EFE0" stroke="{AMBER}" stroke-width="3"/>')
# mismatch marks
parts.append(f'<line x1="640" y1="330" x2="700" y2="390" stroke="{AMBER}" stroke-width="6"/>')
parts.append(f'<line x1="700" y1="330" x2="640" y2="390" stroke="{AMBER}" stroke-width="6"/>')
open(f'{OUT}/fig_avg.svg', 'w').write(svg(800, 680, parts))

# 4b. observation spaces -> shared channel
parts = []
for k, (dim, col) in enumerate([(2, COL[0]), (29, COL[2]), (69, COL[3])]):
    cx = 150 + k * 260; cy = 150
    rx = 60 + dim ** 0.5 * 8
    parts.append(f'<ellipse cx="{cx}" cy="{cy}" rx="{rx:.0f}" ry="90" fill="{col}" fill-opacity="0.12" stroke="{col}" stroke-width="2.5"/>')
    rng = np.random.default_rng(k)
    for _ in range(18):
        a = rng.uniform(0, 2 * np.pi); rr = rng.uniform(0, 0.85)
        parts.append(f'<circle cx="{cx + rr * rx * np.cos(a):.0f}" cy="{cy + rr * 90 * np.sin(a):.0f}" r="4" fill="{col}"/>')
    parts.append(f'<path d="M {cx} 250 L {cx} 330 L 400 400" fill="none" stroke="{BODY}" stroke-width="3" stroke-dasharray="10 8"/>')
# shared channel plane (parallelogram)
parts.append(f'<path d="M 80 560 L 300 410 L 720 410 L 500 560 Z" fill="{TEAL}" fill-opacity="0.12" stroke="{TEAL}" stroke-width="3"/>')
for (gx, gy) in [(0.2, 0.3), (0.45, 0.25), (0.7, 0.35), (0.3, 0.65), (0.55, 0.6), (0.8, 0.7)]:
    x = 80 + gx * 420 + (1 - gy) * 220; y = 560 - gy * 150
    parts.append(f'<circle cx="{x:.0f}" cy="{y:.0f}" r="8" fill="{TEAL}"/>')
pts = [(0.2, 0.3), (0.45, 0.25), (0.7, 0.35), (0.55, 0.6), (0.3, 0.65), (0.8, 0.7)]
def P(gx, gy): return (80 + gx * 420 + (1 - gy) * 220, 560 - gy * 150)
for a, b in [(0, 1), (1, 2), (1, 4), (4, 3), (3, 5), (2, 5)]:
    (x1, y1), (x2, y2) = P(*pts[a]), P(*pts[b])
    parts.append(f'<line x1="{x1:.0f}" y1="{y1:.0f}" x2="{x2:.0f}" y2="{y2:.0f}" stroke="{TEAL}" stroke-width="3"/>')
open(f'{OUT}/fig_spaces.svg', 'w').write(svg(800, 600, parts))

# 4c. hierarchy: private networks + shared graph
parts = []
# shared graph box (top)
parts.append(f'<rect x="20" y="20" width="760" height="150" rx="16" fill="#E3EFEB" stroke="{TEAL}" stroke-width="3"/>')
gp = [(120, 95), (230, 60), (340, 120), (450, 70), (560, 110), (670, 80)]
for a, b in [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (1, 3)]:
    parts.append(f'<line x1="{gp[a][0]}" y1="{gp[a][1]}" x2="{gp[b][0]}" y2="{gp[b][1]}" stroke="{TEAL}" stroke-width="3"/>')
for x, y in gp: parts.append(f'<circle cx="{x}" cy="{y}" r="9" fill="{TEAL}"/>')
# private box (bottom)
parts.append(f'<rect x="20" y="230" width="760" height="330" rx="16" fill="#FFFFFE" stroke="{NAVY}" stroke-width="3" stroke-dasharray="12 8"/>')
parts += net(60, 300, [4, 6, 6, 1], NAVY, w=180, h=140)      # value
parts += net(310, 300, [4, 6, 6, 2], NAVY, w=180, h=140)     # high actor
parts += net(560, 300, [6, 6, 6, 8], NAVY, w=180, h=140)     # low actor
# arrows: graph -> planner -> high actor target; high -> low
parts.append(f'<path d="M 400 170 L 400 290" fill="none" stroke="{AMBER}" stroke-width="4" stroke-dasharray="10 8"/>')
parts.append(f'<path d="M 490 370 L 560 370" fill="none" stroke="{NAVY}" stroke-width="3"/>')
parts.append(f'<path d="M 552 362 L 566 370 L 552 378 Z" fill="{NAVY}"/>')
parts.append(f'<path d="M 392 282 L 400 296 L 408 282 Z" fill="{AMBER}"/>')
open(f'{OUT}/fig_hier.svg', 'w').write(svg(800, 600, parts))
for f in os.listdir(OUT):
    if f.endswith('.svg'): print(f, os.path.getsize(f'{OUT}/{f}'))
