import json, math, html
S = '/tmp/claude-1006/s/534662141850/scratchpad'
mz = json.load(open(f'{S}/mazes.json')); ant = json.load(open(f'{S}/maps_large_ant_s0.json')); pt = json.load(open(f'{S}/maps_medium_point_s0.json'))
Q = ['#2563eb', '#dc2626', '#16a34a', '#9333ea']  # quadrant colours (one meaning each: which agent)

def maze_svg(name, maps, mode, W=420, title=''):
    m = mz[name]; cells = m['cells']; unit = m['unit']
    xs = [c[3][0] for c in cells]; ys = [c[3][1] for c in cells]
    x0, x1, y0, y1 = min(xs) - unit / 2, max(xs) + unit / 2, min(ys) - unit / 2, max(ys) + unit / 2
    sc = W / (x1 - x0); H = (y1 - y0) * sc
    X = lambda x: (x - x0) * sc; Y = lambda y: H - (y - y0) * sc
    cx, cy = ((18, 12) if 'large' in name else (10, 10))
    parts = []
    parts.append(f'<rect x="0" y="0" width="{W:.0f}" height="{H:.0f}" fill="#f8fafc"/>')
    for i, j, v, xy in cells:
        if v == 1: parts.append(f'<rect x="{X(xy[0]-unit/2):.1f}" y="{Y(xy[1]+unit/2):.1f}" width="{unit*sc:.1f}" height="{unit*sc:.1f}" fill="#cbd5e1"/>')
    parts.append(f'<line x1="{X(cx):.1f}" y1="0" x2="{X(cx):.1f}" y2="{H:.0f}" stroke="#94a3b8" stroke-dasharray="4 4"/><line x1="0" y1="{Y(cy):.1f}" x2="{W:.0f}" y2="{Y(cy):.1f}" stroke="#94a3b8" stroke-dasharray="4 4"/>')
    def quad(n): return (1 if n[0] >= cx else 0) * 2 + (1 if n[1] >= cy else 0)  # colour by centre position (approximate owner)
    if mode == 'own':
        g = maps['agents'][0]; N = g['nodes']
        for a, b in g['edges']: parts.append(f'<line x1="{X(N[a][0]):.1f}" y1="{Y(N[a][1]):.1f}" x2="{X(N[b][0]):.1f}" y2="{Y(N[b][1]):.1f}" stroke="{Q[0]}" stroke-width="1.5" opacity="0.8"/>')
        for n in N: parts.append(f'<circle cx="{X(n[0]):.1f}" cy="{Y(n[1]):.1f}" r="3.5" fill="{Q[0]}"/>')
    else:
        g = maps['merged']; N = g['nodes']; br = {tuple(e) for e in g['bridge_edges']}; comp = g['parts_before']
        for a, b in g['edges']:
            if (a, b) in br or (b, a) in br: continue
            parts.append(f'<line x1="{X(N[a][0]):.1f}" y1="{Y(N[a][1]):.1f}" x2="{X(N[b][0]):.1f}" y2="{Y(N[b][1]):.1f}" stroke="#475569" stroke-width="1.3" opacity="0.7"/>')
        if mode == 'bridge':
            for a, b in g['bridge_edges']: parts.append(f'<line x1="{X(N[a][0]):.1f}" y1="{Y(N[a][1]):.1f}" x2="{X(N[b][0]):.1f}" y2="{Y(N[b][1]):.1f}" stroke="#f59e0b" stroke-width="4"/>')
        for k, n in enumerate(N):
            col = Q[quad(n)] if mode != 'parts' else ['#0f766e', '#b45309', '#be185d', '#1d4ed8'][comp[k] % 4]
            parts.append(f'<circle cx="{X(n[0]):.1f}" cy="{Y(n[1]):.1f}" r="3.5" fill="{col}"/>')
    for k, (s, gl) in enumerate(m['tasks']):
        parts.append(f'<circle cx="{X(s[0]):.1f}" cy="{Y(s[1]):.1f}" r="5" fill="none" stroke="#0f172a" stroke-width="1.5"/><text x="{X(s[0])+6:.1f}" y="{Y(s[1])-4:.1f}" font-size="10" fill="#0f172a">s{k+1}</text>')
        parts.append(f'<rect x="{X(gl[0])-4.5:.1f}" y="{Y(gl[1])-4.5:.1f}" width="9" height="9" fill="none" stroke="#0f172a" stroke-width="1.5"/><text x="{X(gl[0])+6:.1f}" y="{Y(gl[1])-4:.1f}" font-size="10" fill="#0f172a">g{k+1}</text>')
    return f'<svg viewBox="0 0 {W:.0f} {H:.0f}" role="img" aria-label="{html.escape(title)}" style="max-width:100%;height:auto">' + ''.join(parts) + '</svg>'

def bar_chart(groups, series, colors, ymax=1.0, W=560, H=260, ylabel='success'):
    # groups: labels; series: dict name -> list of values per group
    L, Rm, T, B = 50, 10, 20, 50; pw = W - L - Rm; ph = H - T - B; n = len(groups); k = len(series); gw = pw / n; bw = gw / (k + 1)
    out = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="bar chart" style="max-width:100%;height:auto">']
    for t in [0, 0.25, 0.5, 0.75, 1.0]:
        y = T + ph * (1 - t / ymax); out.append(f'<line x1="{L}" y1="{y:.1f}" x2="{W-Rm}" y2="{y:.1f}" stroke="#e2e8f0"/><text x="{L-6}" y="{y+4:.1f}" font-size="11" text-anchor="end" fill="#334155">{t:.2f}</text>')
    for gi, gname in enumerate(groups):
        for si, (sname, vals) in enumerate(series.items()):
            v = vals[gi]
            if v is None: continue
            x = L + gi * gw + (si + 0.5) * bw; h = ph * v / ymax
            out.append(f'<rect x="{x:.1f}" y="{T+ph-h:.1f}" width="{bw*0.9:.1f}" height="{h:.1f}" fill="{colors[si]}"/><text x="{x+bw*0.45:.1f}" y="{T+ph-h-4:.1f}" font-size="10" text-anchor="middle" fill="#0f172a">{v:.2f}</text>')
        out.append(f'<text x="{L+gi*gw+gw/2:.1f}" y="{H-B+16}" font-size="11" text-anchor="middle" fill="#0f172a">{html.escape(gname)}</text>')
    out.append(f'<text x="14" y="{T+ph/2:.1f}" font-size="11" text-anchor="middle" fill="#334155" transform="rotate(-90 14 {T+ph/2:.1f})">{ylabel}</text>')
    lx = L
    for si, sname in enumerate(series):
        out.append(f'<rect x="{lx}" y="{H-18}" width="12" height="12" fill="{colors[si]}"/><text x="{lx+16}" y="{H-8}" font-size="11" fill="#0f172a">{html.escape(sname)}</text>'); lx += 16 + 7 * len(sname) + 20
    out.append('</svg>'); return ''.join(out)

def scatter_bytes(points, W=560, H=300):
    L, Rm, T, B = 50, 20, 20, 50; pw = W - L - Rm; ph = H - T - B
    lo, hi = 2, 8  # log10 bytes 100 B .. 100 MB
    out = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="bytes crossing the server against fleet success" style="max-width:100%;height:auto">']
    for e in range(lo, hi + 1):
        x = L + pw * (e - lo) / (hi - lo); out.append(f'<line x1="{x:.1f}" y1="{T}" x2="{x:.1f}" y2="{T+ph}" stroke="#e2e8f0"/><text x="{x:.1f}" y="{T+ph+16}" font-size="11" text-anchor="middle" fill="#334155">{["100 B","1 KB","10 KB","100 KB","1 MB","10 MB","100 MB"][e-lo]}</text>')
    for t in [0, 0.5, 1.0]:
        y = T + ph * (1 - t); out.append(f'<line x1="{L}" y1="{y:.1f}" x2="{W-Rm}" y2="{y:.1f}" stroke="#e2e8f0"/><text x="{L-6}" y="{y+4:.1f}" font-size="11" text-anchor="end" fill="#334155">{t:.1f}</text>')
    for name, b, s, col, dy in points:
        x = L + pw * (math.log10(b) - lo) / (hi - lo); y = T + ph * (1 - s)
        out.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="6" fill="{col}"/><text x="{x+9:.1f}" y="{y+dy:.1f}" font-size="11" fill="#0f172a">{html.escape(name)}</text>')
    out.append(f'<text x="{L+pw/2:.1f}" y="{H-6}" font-size="11" text-anchor="middle" fill="#334155">bytes crossing the server per agent (log scale; map and trajectory sizes are estimates from counts)</text>')
    out.append(f'<text x="14" y="{T+ph/2:.1f}" font-size="11" text-anchor="middle" fill="#334155" transform="rotate(-90 14 {T+ph/2:.1f})">fleet success, medium point</text></svg>'); return ''.join(out)

def method_svg():
    # four panels left to right: regions and private controllers; own abstract maps; server merge, bridge, audit; planner readout
    W, H = 1180, 360; p = []
    def panel(x, title, sub):
        p.append(f'<rect x="{x}" y="40" width="260" height="290" rx="8" fill="#f8fafc" stroke="#cbd5e1"/><text x="{x+130}" y="28" font-size="14" font-weight="600" text-anchor="middle" fill="#0f172a">{title}</text><text x="{x+130}" y="348" font-size="11" text-anchor="middle" fill="#334155">{sub}</text>')
    # panel a
    panel(10, '(a) Fleet: one region each', 'private data, private body, private controller')
    for i, (dx, dy) in enumerate([(0, 0), (1, 0), (0, 1), (1, 1)]):
        x, y = 40 + dx * 100, 70 + dy * 100
        p.append(f'<rect x="{x}" y="{y}" width="90" height="90" fill="{Q[i]}" opacity="0.12" stroke="{Q[i]}"/><text x="{x+45}" y="{y+22}" font-size="11" text-anchor="middle" fill="{Q[i]}">agent {i}</text>')
        p.append(f'<text x="{x+45}" y="{y+52}" font-size="10" text-anchor="middle" fill="#0f172a">{["point","ant","point","ant"][i]} body</text><text x="{x+45}" y="{y+68}" font-size="10" text-anchor="middle" fill="#0f172a">own HIQL controller</text>')
    p.append('<text x="140" y="290" font-size="11" text-anchor="middle" fill="#334155">shared: situation channel (x-y) only</text>')
    # panel b: own abstract maps
    panel(300, '(b) Private abstraction', 'nodes: greedy cover, radius r; edges: observed hops with step cost')
    import random; random.seed(3)
    for i, (dx, dy) in enumerate([(0, 0), (1, 0), (0, 1), (1, 1)]):
        x, y = 330 + dx * 100, 70 + dy * 100; pts = [(x + 15 + 60 * random.random(), y + 15 + 60 * random.random()) for _ in range(6)]
        p.append(f'<rect x="{x}" y="{y}" width="90" height="90" fill="none" stroke="{Q[i]}" stroke-dasharray="3 3"/>')
        for a in range(len(pts) - 1): p.append(f'<line x1="{pts[a][0]:.0f}" y1="{pts[a][1]:.0f}" x2="{pts[a+1][0]:.0f}" y2="{pts[a+1][1]:.0f}" stroke="{Q[i]}" stroke-width="1.5"/>')
        for a, b in pts: p.append(f'<circle cx="{a:.0f}" cy="{b:.0f}" r="4" fill="{Q[i]}"/>')
    p.append('<text x="430" y="290" font-size="11" text-anchor="middle" fill="#334155">message: nodes, edges, costs (about 1 to 3 KB)</text>')
    # panel c: server
    panel(590, '(c) Server: merge, bridge, audit', 'union by radius; bridge joins parts within 3 r; audit drops unconfirmed senders')
    p.append('<rect x="620" y="70" width="200" height="140" fill="none" stroke="#475569"/>')
    merged_pts = [(640, 90), (680, 100), (720, 90), (660, 140), (700, 150), (740, 130), (780, 100), (790, 160), (650, 190), (710, 195)]
    edges = [(0, 1), (1, 2), (0, 3), (3, 4), (4, 5), (2, 5), (6, 7), (8, 9), (3, 8)]
    for a, b in edges: p.append(f'<line x1="{merged_pts[a][0]}" y1="{merged_pts[a][1]}" x2="{merged_pts[b][0]}" y2="{merged_pts[b][1]}" stroke="#475569" stroke-width="1.5"/>')
    p.append(f'<line x1="{merged_pts[5][0]}" y1="{merged_pts[5][1]}" x2="{merged_pts[6][0]}" y2="{merged_pts[6][1]}" stroke="#f59e0b" stroke-width="4"/><text x="775" y="118" font-size="10" fill="#b45309">bridge</text>')
    p.append(f'<line x1="{merged_pts[2][0]}" y1="{merged_pts[2][1]}" x2="{merged_pts[9][0]}" y2="{merged_pts[9][1]}" stroke="#dc2626" stroke-width="2" stroke-dasharray="5 3"/><text x="735" y="175" font-size="10" fill="#dc2626">false edge: dropped</text>')
    for k, (a, b) in enumerate(merged_pts): p.append(f'<circle cx="{a}" cy="{b}" r="4" fill="{Q[k % 4]}"/>')
    p.append('<text x="720" y="240" font-size="11" text-anchor="middle" fill="#0f172a">node colour = sender</text><text x="720" y="258" font-size="11" text-anchor="middle" fill="#0f172a">cost = min over senders (median with the audit)</text><text x="720" y="290" font-size="11" text-anchor="middle" fill="#334155">no data, no parameters cross the server</text>')
    # panel d: readout
    panel(880, '(d) Readout on each agent', 'Dijkstra to the goal node; next node 2 r ahead as a relative subgoal')
    path = [(910, 200), (950, 170), (990, 150), (1030, 120), (1070, 90), (1110, 80)]
    for a in range(len(path) - 1): p.append(f'<line x1="{path[a][0]}" y1="{path[a][1]}" x2="{path[a+1][0]}" y2="{path[a+1][1]}" stroke="#475569" stroke-width="1.5"/>')
    for a, b in path: p.append(f'<circle cx="{a}" cy="{b}" r="4" fill="#475569"/>')
    p.append('<circle cx="910" cy="200" r="7" fill="none" stroke="#0f172a" stroke-width="1.5"/><text x="900" y="222" font-size="10" fill="#0f172a">agent</text><rect x="1104" y="74" width="12" height="12" fill="none" stroke="#0f172a" stroke-width="1.5"/><text x="1098" y="66" font-size="10" fill="#0f172a">goal</text>')
    p.append('<defs><marker id="arr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="#2563eb"/></marker></defs>')
    p.append('<line x1="910" y1="200" x2="988" y2="152" stroke="#2563eb" stroke-width="2.5" marker-end="url(#arr)"/><text x="930" y="150" font-size="10" fill="#2563eb">subgoal: channel step</text>')
    p.append('<text x="1010" y="250" font-size="11" text-anchor="middle" fill="#0f172a">private low actor executes the step</text><text x="1010" y="268" font-size="11" text-anchor="middle" fill="#0f172a">with its own body</text><text x="1010" y="290" font-size="11" text-anchor="middle" fill="#334155">replan every step; no learning at the server</text>')
    for x in (270, 560, 850): p.append(f'<line x1="{x}" y1="185" x2="{x+30}" y2="185" stroke="#0f172a" stroke-width="2" marker-end="url(#arr2)"/>')
    p.append('<defs><marker id="arr2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="#0f172a"/></marker></defs>')
    return f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="The method in four panels: a fleet with one region each, private abstract maps, the server merge with bridge and audit, and the planner readout on each agent" style="max-width:100%;height:auto">' + ''.join(p) + '</svg>'

def scene_vs_maze_svg():
    W, H = 900, 300; p = []
    p.append('<text x="225" y="24" font-size="14" font-weight="600" text-anchor="middle" fill="#0f172a">Position-like channel (maze, cube): the skill carries</text>')
    p.append('<text x="675" y="24" font-size="14" font-weight="600" text-anchor="middle" fill="#0f172a">Configuration-like channel (scene rooms): it does not</text>')
    for i, (dx, dy) in enumerate([(0, 0), (1, 0), (0, 1), (1, 1)]):
        x, y = 70 + dx * 150, 50 + dy * 110
        p.append(f'<rect x="{x}" y="{y}" width="150" height="110" fill="{Q[i]}" opacity="0.10" stroke="{Q[i]}"/>')
    path = [(100, 140), (160, 110), (240, 100), (300, 150), (340, 220)]
    for a in range(len(path) - 1): p.append(f'<line x1="{path[a][0]}" y1="{path[a][1]}" x2="{path[a+1][0]}" y2="{path[a+1][1]}" stroke="#475569" stroke-width="2"/>')
    for a, b in path: p.append(f'<circle cx="{a}" cy="{b}" r="5" fill="#475569"/>')
    p.append('<text x="225" y="285" font-size="11" text-anchor="middle" fill="#334155">a step is "move 2 units that way": the same motor act in every region; agent 0 can follow the path end to end</text>')
    rooms = ['drawer shut, window shut', 'drawer shut, window open', 'drawer open, window shut', 'drawer open, window open']
    for i, (dx, dy) in enumerate([(0, 0), (1, 0), (0, 1), (1, 1)]):
        x, y = 520 + dx * 150, 50 + dy * 110
        p.append(f'<rect x="{x}" y="{y}" width="150" height="110" fill="{Q[i]}" opacity="0.10" stroke="{Q[i]}"/><text x="{x+75}" y="{y+16}" font-size="10" text-anchor="middle" fill="{Q[i]}">{rooms[i]}</text>')
    path2 = [(560, 130), (640, 120), (700, 110), (760, 150), (800, 220)]
    for a in range(len(path2) - 1): p.append(f'<line x1="{path2[a][0]}" y1="{path2[a][1]}" x2="{path2[a+1][0]}" y2="{path2[a+1][1]}" stroke="#475569" stroke-width="2"/>')
    for k, (a, b) in enumerate(path2): p.append(f'<circle cx="{a}" cy="{b}" r="5" fill="{"#475569" if k < 2 else "#dc2626"}"/>')
    p.append('<text x="700" y="100" font-size="10" fill="#dc2626">goals the room-0 controller never saw</text>')
    p.append('<text x="675" y="285" font-size="11" text-anchor="middle" fill="#334155">a step is "press the button with the drawer open": a different act per room; agent 0 fails at the first room change</text>')
    return f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="Why the method needs a position-like channel: on a maze a map step is the same motor act everywhere, in scene rooms it is a different act per room" style="max-width:100%;height:auto">' + ''.join(p) + '</svg>'

figs = []
def fig(num, title, svg, caption): figs.append(f'<figure id="fig{num}"><h2>Figure {num}. {html.escape(title)}</h2>{svg}<figcaption>{caption}</figcaption></figure>')

fig(1, 'The federated abstract world model', method_svg(),
    'Four agents each hold one quadrant\'s data and a private controller with its own body. Each builds an abstract map over the shared situation channel and sends only nodes, edges and costs. The server merges the maps by radius, joins disconnected parts with the bridge rule, and drops edges that only an unconfirmed sender reports. Each agent plans on the merged map and hands the next node to its private low actor as a relative channel step.')
fig(2, 'Real maps on the large ant maze (seed 0, 400 trajectories, margin 2, radii 1.3 to 1.6)',
    '<div class="row">' + '<div><h3>(a) Agent 0\'s own map, 52 nodes</h3>' + maze_svg('antmaze-large-navigate-v0', ant, 'own', 380, 'agent 0 own map') + '</div>'
    + '<div><h3>(b) Merged map, 96 nodes, 3 parts</h3>' + maze_svg('antmaze-large-navigate-v0', ant, 'parts', 380, 'merged map coloured by connected part') + '</div>'
    + '<div><h3>(c) Merged + bridge: 2 edges, 1 part</h3>' + maze_svg('antmaze-large-navigate-v0', ant, 'bridge', 380, 'merged map with the two bridge edges') + '</div></div>',
    'Grey cells are walls, dashed lines the quadrant split, circles s1 to s5 the task starts and squares g1 to g5 the goals. (a) One agent\'s map covers its quadrant only, so it reaches no task: alone 0.00, own map 0.03. (b) The union of the four maps has three parts (node colour = part). (c) The bridge adds the two amber edges and the fleet reaches 0.87, against 0.79 without the bridge and 0.57 for a centralised agent on the same data. Maps rebuilt from the data with the paper\'s code; node counts match the logged runs within a few nodes.')
fig(3, 'Medium point maze: own map against merged map (seed 0)',
    '<div class="row"><div><h3>(a) Agent 0\'s own map, 22 nodes</h3>' + maze_svg('pointmaze-medium-navigate-v0', pt, 'own', 340, 'agent 0 own map, medium point') + '</div><div><h3>(b) Merged map, 36 nodes, 1 part (colour = quadrant of the node)</h3>' + maze_svg('pointmaze-medium-navigate-v0', pt, 'merged', 340, 'merged map, medium point') + '</div></div>',
    'Each task starts in one quadrant and ends in another. Alone 0.10, own map 0.45, merged map 0.89, centralised with the same planner 1.00 (3 seeds).')
fig(4, 'The merge is a server problem: overlap margin and the bridge (medium point, 3 seeds)',
    bar_chart(['margin 2', 'margin 1', 'margin 0.5', 'touch (0)', 'gap 1', 'gap 2'], {'merged map': [0.89, 0.84, 0.75, 0.40, 0.37, 0.38], 'merged + bridge': [None, None, None, 0.71, None, None]}, ['#475569', '#f59e0b']),
    'Success of the merged learned map as the regions\' overlap shrinks. At margin 0 the regions touch, the merged map falls into 4 parts and success drops to 0.40; the bridge joins the parts and restores 0.71. Bridge values at gap 1 and gap 2 are in STATUS.md 2026-12-16 and can be added.')
fig(5, 'Reliability-weighted merge: 3 of 10 senders faulty (medium maze, 3 seeds)',
    '<div class="row"><div><h3>Point fleet</h3>' + bar_chart(['none', 'false edges', 'jitter 1.5', 'costs x 0.2'], {'plain union': [0.96, 0.02, 0.70, 0.88], 'strict rule': [0.93, 0.94, 0.83, 0.83]}, ['#94a3b8', '#2563eb'], W=440) + '</div><div><h3>Ant fleet</h3>' + bar_chart(['none', 'false edges', 'jitter 1.5', 'costs x 0.2'], {'plain union': [0.92, 0.02, 0.73, 0.94], 'strict rule': [0.94, 0.96, 0.93, 0.93]}, ['#94a3b8', '#2563eb'], W=440) + '</div></div>',
    'Four receivers plus six map-only senders, one faulty sender in each of three regions. A sender that invents edges destroys the plain union (0.02); the strict rule flags exactly the three faulty senders in every seed and restores the clean-fleet level (0.94 point, 0.96 ant). Cost faults change no topology and are not flagged, as intended.')
fig(6, 'What crosses the server against what it buys (medium point, same split and seeds)',
    scatter_bytes([('alone', 1e2, 0.10, '#94a3b8', 4), ('merged map (ours)', 1e3, 0.89, '#2563eb', 4), ('single agent\'s map', 1e3, 0.41, '#94a3b8', 14), ('subgoal pool', 3e4, 0.30, '#94a3b8', 4), ('FedAvg high-level policies', 4e6, 0.25, '#94a3b8', 4), ('value head averaging', 1e6, 0.07, '#94a3b8', 4), ('channel trajectories', 1.2e6, 0.41, '#94a3b8', -8), ('centralised + planner (all data)', 2e7, 1.00, '#0f172a', 4), ('centralised, own policy', 2e7, 0.63, '#0f172a', 4)]),
    'Map message about 1 KB (25 nodes, 43 edges), trajectory sharing about 1.2 MB (150k x-y pairs), parameter averaging a few MB; the parameter and raw-data sizes are order-of-magnitude placeholders to be measured before submission. The merged map sits alone in the top-left corner.')
fig(7, 'Why the method needs a position-like channel (the scene limitation)', scene_vs_maze_svg(),
    'On a maze or with a carried cube, a map step means the same motor act in every region, so a quadrant agent can follow a merged-map path through quadrants it never visited. In the scene domain the regions are object configurations; a path from one room to another asks the controller for acts it never trained on, and every room agent scores 0.00 with a planner interface that lifts the centralised agent from 0.50 to 0.70.')

page = f'''<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>FAWM paper figures</title>
<meta name="claude:search" content="Figures for a research paper on a federated abstract world model: a method schematic, real abstract maps drawn on maze layouts, bar charts of overlap and reliability experiments, a bytes-against-success scatter, and a diagram of the scene limitation. Static inline SVG figures with captions, for review before writing the paper.">
<style>
body{{font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif;max-width:1240px;margin:0 auto;padding:24px;color:#0f172a;background:#fff;line-height:1.45}}
h1{{font-size:22px;margin:0 0 4px}} .sub{{color:#334155;margin:0 0 24px;font-size:14px}}
figure{{margin:0 0 40px;padding:16px;border:1px solid #e2e8f0;border-radius:10px}} h2{{font-size:16px;margin:0 0 12px}} h3{{font-size:13px;margin:8px 0 4px;color:#334155;font-weight:600}}
figcaption{{font-size:13px;color:#334155;margin-top:10px}} .row{{display:flex;gap:16px;flex-wrap:wrap}} .row>div{{flex:1 1 300px;min-width:0}}
nav{{font-size:13px;margin-bottom:20px}} nav a{{margin-right:12px}}
</style></head><body>
<h1>Federated abstract world model: paper figures</h1>
<p class="sub">Draft figures for the outline in docs/PAPER_OUTLINE_fawm.md. Numbers from the logged runs (3 seeds, 10 episodes per task unless stated); maps rebuilt from the data with the paper's code. 18 December 2026.</p>
<nav>{' '.join(f'<a href="#fig{i}">Fig {i}</a>' for i in range(1, 8))}</nav>
{''.join(figs)}
</body></html>'''
open('/home/shubhamp/next_work/docs/figures/index.html', 'w').write(page); print('written', len(page))
