import json
F = '/tmp/claude-1006/s/180194327123/scratchpad/fig'
S = '/tmp/claude-1006/s/180194327123/scratchpad/deck10/project/slides'
def svg(name, label):
    return open(f'{F}/{name}.svg').read().replace('<svg ', f'<svg aria-label="{label}" style="position:absolute; left:0; top:0" ', 1)
def fig_host(name, w, h, label, labels):
    out = [f'<div style="position:relative; width:{w}px; height:{h}px; flex:none">', svg(name, label)]
    for (x, y, wd, txt, cls) in labels:
        out.append(f'<p class="{cls}" style="position:absolute; left:{x}px; top:{y}px; width:{wd}px">{txt}</p>')
    out.append('</div>'); return '\n'.join(out)
def bar(v, label, sub, ours=False):
    return f'<div class="bargrp"><p class="val">{v:.2f}</p><div class="bar{" ours" if ours else ""}" style="height:{int(v*300)}px"></div><p class="small" style="text-align:center">{label}<br>{sub}</p></div>'

s = {}
s['cover'] = '''<section id="cover" class="dark" style="justify-content:center; gap:32px" data-transition="fade">
<p class="eyebrow">SMU · RESEARCH DIRECTION FOR GROUP DISCUSSION</p>
<h1>Federated subgoal teaching</h1>
<p class="lead" style="max-width:1500px">Agents with different bodies, each knowing a different part of the world, must help each other reach goals none of them has seen. What should they share?</p>
<hr class="rule" style="width:240px">
<p style="color:#C9D6D3">A subgoal is an intermediate target an agent sets itself on the way to a goal. Teaching here means agents telling each other which subgoals lead where. Ten slides: the problem, why existing sharing fails, the method, the first results, and what remains.</p>
<aside>One question for the whole talk: what is the right object to share between unlike agents. Our answer is a small graph over the situation they all can read, not the policy.</aside>
</section>
'''

s['why-share'] = f'''<section id="why-share" data-transition="fade">
<h2>Why agents must share knowledge, and why pooling data is not an answer</h2>
<div class="row" style="align-items:flex-start; gap:48px">
{fig_host('fig_regions520', 520, 520, 'Medium maze with the recorded positions of four agents, one colour per quadrant', [
  (22, 14, 120, 'Agent 0', 'lab0'), (416, 14, 120, 'Agent 1', 'lab1'), (22, 484, 120, 'Agent 2', 'lab2'), (416, 484, 120, 'Agent 3', 'lab3')])}
<div class="col" style="gap:18px">
<ul>
<li>Real data: four agents on one maze, each confined to its own quadrant (1,000 to 1,600 runs each). Goals can be anywhere.</li>
<li>Alone, an agent reaches 0.10 of the goals; the worst agent 0.00. One agent trained on everyone's data reaches 0.66. That gap is knowledge the fleet holds and each agent lacks.</li>
<li>Pooling is not allowed in practice: the raw logs show where each agent went and how its body moves, and they are large.</li>
<li>Where this appears: robots of different models in different homes; carts, carriers and arm robots serving different hospital wings; mixed-vendor warehouse fleets, each in one zone. The situation is common, the body is not, and the data stays home.</li>
</ul>
<p class="small">Data: OGBench, a public benchmark of offline datasets (ICLR 2025). This maze is driven by a point, a 2-d point mass. The same layout exists for an ant (a four-legged simulated robot, 29 sensor readings, 8 motors) and a humanoid (two-legged, 69 readings, 21 motors), plus a manipulation scene. Success = fraction of episodes that reach the goal, over 5 goals, 10 episodes each, 3 seeds.</p>
</div>
</div>
<aside>Start from the data. Each colour is one agent's experience. The question is what agent 0 must receive so that it can reach a goal in agent 3's quadrant without any raw data moving.</aside>
</section>
'''

s['averaging'] = f'''<section id="averaging" class="alt" data-transition="fade">
<h2>The default, averaging policies, cannot work here</h2>
<div class="row" style="align-items:flex-start; gap:48px">
{fig_host('fig_avg', 800, 680, 'Three policy networks with different input and output widths feeding a weight average that is crossed out', [
  (36, 2, 340, 'Point: 2 in, 2 out', 'labn'), (36, 212, 340, 'Ant: 29 in, 8 out', 'labn'), (36, 422, 340, 'Humanoid: 69 in, 21 out', 'labn'),
  (560, 430, 240, 'Average the weights?', 'labn')])}
<div class="col" style="gap:18px">
<h3>The setting</h3>
<p>N agents, each with a private offline dataset of its own body in its own region. Regions disjoint, bodies different. All can read one shared situation channel: position in a maze, object state in a scene. A server relays small messages. Wanted: every agent reaches goals anywhere.</p>
<h3>Why averaging fails, measured</h3>
<ul>
<li>Shapes differ by body: point, ant and humanoid read 2, 29 and 69 inputs and drive 2, 8 and 21 outputs. There is no common network to average.</li>
<li>Even with equal bodies, weights fitted to disjoint regions have nothing in common. Federated averaging (FedAvg: every agent trains the same network, a server averages the weights) collapsed to 0 success in our pilot.</li>
<li>A policy encodes the body: how to walk, balance, grasp. None of that should cross agents. What should cross is the structure of the situation.</li>
</ul>
</div>
</div>
<aside>The problem statement and the first negative result on one slide. Both failure modes of averaging are measured, not argued.</aside>
</section>
'''

s['existing'] = '''<section id="existing" class="foot" data-transition="fade">
<h2>What existing methods share, and what each lacks</h2>
<table>
<tr class="head"><th style="width:21%">What is shared</th><th style="width:21%">Representative papers</th><th style="width:12%">Different bodies</th><th style="width:12%">Disjoint regions</th><th style="width:11%">Small message</th><th style="width:11%">Private data</th><th style="width:12%">Point maze</th></tr>
<tr><td>Nothing (learn alone)</td><td>HIQL, Park et al. 2023</td><td class="part">n/a</td><td class="no">No</td><td class="ok">Yes</td><td class="ok">Yes</td><td>0.10, worst 0</td></tr>
<tr><td>All policy weights</td><td>FedAvg, McMahan 2017</td><td class="no">No: one net</td><td class="no">No: noisy</td><td class="no">No: model</td><td class="ok">Yes</td><td>0 in pilot</td></tr>
<tr><td>High policy or value</td><td>PAvg, QAvg, Jin 2022</td><td class="part">Partly</td><td class="no">No: noisy</td><td class="part">Partly</td><td class="ok">Yes</td><td>0.24 / 0.07</td></tr>
<tr><td>Shared high level only</td><td>Hejna 2020; Devin 2017</td><td class="ok">Yes</td><td class="no">No: same maze</td><td class="part">Partly</td><td class="ok">Yes</td><td>0.21</td></tr>
<tr><td>Aligned encoders</td><td>Gupta 2017; DAIL 2020</td><td class="ok">Yes</td><td class="no">No overlap</td><td class="ok">Yes</td><td class="ok">Yes</td><td>not run</td></tr>
<tr><td>Subgoal advice</td><td>Kim 2020; FedHPD 2025</td><td class="ok">Yes</td><td class="part">Partly</td><td class="ok">Yes</td><td class="ok">Yes</td><td>0.30</td></tr>
<tr><td>State trajectories</td><td>Duan 2026; map merging</td><td class="ok">Yes</td><td class="ok">Yes</td><td class="no">No: 1.2 MB</td><td class="no">No</td><td>0.41</td></tr>
<tr><td>Own graph, no sharing</td><td>SoRB 2019; DHRL 2022; GAS 2025</td><td class="part">n/a</td><td class="no">No</td><td class="ok">Yes</td><td class="ok">Yes</td><td>0.38</td></tr>
<tr><td>All data pooled</td><td>Abe et al. 2026</td><td class="no">No</td><td class="ok">Yes</td><td class="no">No</td><td class="no">No</td><td>0.66</td></tr>
<tr class="ours"><td>Ours: merged subgoal graph</td><td>this work</td><td class="ok">Yes</td><td class="ok">Yes</td><td class="ok">Yes: bytes</td><td class="ok">Yes</td><td>0.93</td></tr>
</table>
<p class="footer">Yes and No are design properties. Last column: mean success on the point maze, four agents on disjoint quadrants, 3 seeds, 100k training steps. HIQL is the offline hierarchical method every agent trains locally. PAvg and QAvg average only the policy or only the value function. Every baseline is our reimplementation adapted to offline, server-only, mixed bodies. No published method covers all four columns; the nearest, GAS (ICML 2025), is single-agent.</p>
<aside>Walk the columns. Only the graph row ticks every column. PAvg-style averaging of the high level gives 0.24, QAvg-style averaging of the value 0.07, and a body-agnostic high level over the channel averaged across agents 0.21. None covers disjoint regions.</aside>
</section>
'''

s['private-shared'] = f'''<section id="private-shared" class="alt" data-transition="fade">
<h2>What is given, what is learned, what is shared</h2>
<div class="row" style="align-items:flex-start; gap:48px">
{fig_host('fig_hier', 800, 600, 'A shared subgoal graph above three private networks: value, high-level policy and low-level policy', [
  (40, 134, 720, 'SHARED: subgoal graph (nodes, edges, costs)', 'labt'),
  (40, 240, 400, 'PRIVATE to each agent', 'labn'),
  (420, 200, 340, 'planner targets, distilled', 'laba'),
  (40, 470, 230, 'Value V(s, g)', 'labn'), (290, 470, 240, 'High level: subgoal w', 'labn'), (540, 470, 240, 'Low level: this body', 'labn')])}
<div class="col" style="gap:14px">
<h3>Given: the subgoal space</h3>
<p>The shared situation channel z(s): x-y position in mazes, object state in the scene. This is the one assumption. It is not learned, and we argue it cannot be: with disjoint regions there is no overlap on which to align private encoders.</p>
<h3>Learned from each agent's own data</h3>
<p>The graph inside the channel: nodes by a greedy cover whose radius comes from the agent's own horizon, edges from observed moves, step costs. Privately, the three networks of HIQL (hierarchical implicit Q-learning, the offline method each agent trains): a value V(s, g) scoring how near state s is to goal g, a high level proposing a subgoal, a low level producing motor actions.</p>
<h3>Shared: the graph only</h3>
<p>Node centres, edges, costs: a few hundred bytes. Never shared: observations, actions, weights. The planner on the merged graph gives the high level its target.</p>
</div>
</div>
<aside>Three answers the group will ask for. The subgoal space is given, the graph over it is learned, and only the graph is shared. The three networks are exactly HIQL's and stay home.</aside>
</section>
'''

s['build-graph'] = f'''<section id="build-graph" data-transition="fade">
<h2>Each agent builds its own graph from its own runs</h2>
<div class="row" style="align-items:flex-start; gap:48px">
{fig_host('fig_local520', 520, 520, 'Four local grid graphs, one per agent, coloured by quadrant', [])}
<div class="col" style="gap:14px">
<p class="lead">Four steps, all on the agent, all from its private runs projected into the channel.</p>
<ul>
<li><b>Radius.</b> Measure how far the agent's own controller moves in one subgoal horizon (the 25 steps the low level gets to reach a subgoal). Radius = half the median displacement. On point: 1.86 units. No hand-set grid.</li>
<li><b>Nodes.</b> Greedy cover: walk the runs; a visited situation farther than the radius from every node becomes a new node; node centres are running means. 20 to 23 nodes per agent.</li>
<li><b>Edges and costs.</b> Consecutive nodes along a run get an edge; its cost is the median number of steps taken. Edges seen fewer than twice are dropped.</li>
<li><b>Message.</b> Nodes, edges, costs. About 20 nodes and 40 edges, a few hundred bytes, against 1.2 MB of trajectories.</li>
</ul>
<p class="small">Figure: the grid version (2-unit cells, 32 to 37 cells per agent, seed 0) used in the first experiments. The learned cover replaces the grid and is shown on the next slide.</p>
</div>
</div>
<aside>What leaves the agent is drawn on the left: a coarse visitation map in the channel, nothing about the body. The radius rule is the one new idea in the local step: the abstraction scale is the controller's reach.</aside>
</section>
'''

flow = ['<b>1. Agent j</b> sends nodes, edges, step costs',
        '<b>2. Server</b> merges: same cover rule, nodes within r collapse to one, cheapest edge kept, counts summed',
        '<b>3. Server</b> broadcasts the merged graph (36 nodes, 50 edges here)',
        '<b>4. Agent j</b> runs shortest-path search (Dijkstra) from the goal node; subgoal = farthest node on the path within its own reach',
        '<b>5. Private low level</b> reaches the subgoal with its own body; repeat']
boxes = ''.join(f'<div class="card" style="padding:16px 20px; gap:0"><p style="font-size:22px; line-height:1.3">{t}</p></div>' for t in flow)
s['share-merge'] = f'''<section id="share-merge" class="alt" data-transition="fade">
<h2>The server merges the graphs, and each agent plans on the result</h2>
<div class="row" style="gap:48px; align-items:flex-start">
<div style="position:relative; width:400px; height:400px; flex:none; overflow:hidden"><div style="transform:scale(0.769); transform-origin:0 0">{fig_host('fig_merged520', 520, 520, 'The merged grid graph over the whole maze', [])}</div></div>
<div style="position:relative; width:400px; height:400px; flex:none; overflow:hidden"><div style="transform:scale(0.769); transform-origin:0 0">{fig_host('fig_learned520', 520, 520, 'The merged learned abstraction: fewer nodes with their radius, edges between them', [])}</div></div>
<div class="col" style="gap:10px">
<h3>Aggregation rule</h3>
<p>Union, not average. The server runs the same greedy cover over all received node centres, so two agents' nodes at the same place become one. An edge seen twice keeps the cheaper cost. Grid version: union by cell identity.</p>
<h3>Readout</h3>
<p>Shortest path in step costs, exact at any horizon. The agent takes only the next hop within its own reach, so the private controller stays in the regime it was trained on.</p>
<p class="small">Left: merged grid, 104 cells. Middle: merged learned cover, 36 nodes, 50 edges. Seed 0.</p>
</div>
</div>
<div class="cards" style="gap:16px">{boxes}</div>
<aside>The whole protocol in five boxes. One round of messages suffices for a fixed fleet; a late agent sends its graph and receives the merged one. No gradients, no weights, no raw states.</aside>
</section>
'''

s['results'] = '''<section id="results" class="foot tight" data-transition="fade">
<h2>Results on the point maze and the mixed fleet</h2>
<div class="row" style="gap:40px; align-items:flex-start">
<div style="width:1010px; flex:none; display:flex; flex-direction:column; gap:8px">
<h3 style="font-size:30px">Table 1. What to share: four point agents, one quadrant each</h3>
<table>
<tr class="head"><th style="width:42%">Method</th><th style="width:28%">Shared object</th><th style="width:12%">Mean</th><th style="width:18%">Worst agent</th></tr>
<tr><td>Learn alone (HIQL, Park 2023)</td><td>nothing</td><td>0.10</td><td>0.00</td></tr>
<tr><td>FedAvg (McMahan 2017)</td><td>all weights</td><td>0.00</td><td>0.00</td></tr>
<tr><td>PAvg (Jin 2022)</td><td>high-level policy</td><td>0.24</td><td>0.08 to 0.20</td></tr>
<tr><td>QAvg (Jin 2022)</td><td>value function</td><td>0.07</td><td>0.00</td></tr>
<tr><td>Shared high level (Hejna 2020, Devin 2017)</td><td>channel-input high level</td><td>0.21</td><td>0.06 to 0.20</td></tr>
<tr><td>Subgoal advice (Kim 2020)</td><td>subgoal triples</td><td>0.30</td><td>0.00 to 0.30</td></tr>
<tr><td>Trajectory sharing (Duan 2026)</td><td>position runs, 1.2 MB</td><td>0.41</td><td>0.20 to 0.40</td></tr>
<tr><td>Own graph, no sharing (SoRB 2019 style)</td><td>nothing</td><td>0.38</td><td>0.20 to 0.40</td></tr>
<tr><td>All data pooled, one agent (reference)</td><td>all raw data</td><td>0.66</td><td>one agent</td></tr>
<tr class="ours"><td>Merged grid graph (ours)</td><td>cells, edges</td><td>0.93</td><td>0.80 to 0.98</td></tr>
<tr class="ours"><td>Merged learned graph (ours)</td><td>nodes, edges, costs</td><td>0.89</td><td>0.56 to 0.80</td></tr>
</table>
</div>
<div class="col" style="gap:8px">
<h3 style="font-size:30px">Table 2. Does the body matter: two points, two ants</h3>
<table>
<tr class="head"><th>Method</th><th>Point 0</th><th>Point 1</th><th>Ant 2</th><th>Ant 3</th><th>Mean</th></tr>
<tr><td>Learn alone</td><td>0.30</td><td>0.00</td><td>0.15</td><td>0.00</td><td>0.11</td></tr>
<tr><td>Own graph, no sharing</td><td>0.40</td><td>0.36</td><td>0.19</td><td>0.19</td><td>0.29</td></tr>
<tr><td>Same-body graphs only</td><td>0.52</td><td>0.60</td><td>0.22</td><td>0.27</td><td>0.40</td></tr>
<tr class="ours"><td>Merged, all four (ours)</td><td>0.99</td><td>0.91</td><td>0.76</td><td>0.76</td><td>0.86</td></tr>
</table>
<h3 style="font-size:30px; margin-top:10px">Table 3. Four ants, 300k steps, learned abstraction</h3>
<table>
<tr class="head"><th>Method</th><th>Mean</th><th>Worst agent</th></tr>
<tr><td>Learn alone</td><td>0.15</td><td>0.00</td></tr>
<tr><td>Own learned graph</td><td>0.33</td><td>0.12 to 0.18</td></tr>
<tr><td>Merged grid graph</td><td>0.72</td><td>0.62 to 0.64</td></tr>
<tr><td>Ant on all data (reference)</td><td>0.86 to 0.92</td><td>one agent</td></tr>
<tr class="ours"><td>Merged learned graph (ours)</td><td>0.94</td><td>0.88 to 0.96</td></tr>
</table>
</div>
</div>
<p class="footer">Success = fraction of goal-reaching episodes, 5 goals x 10 episodes per agent, mean over 3 seeds; worst agent = the lowest agent, range over seeds. Tables 1 and 2: 100k training steps, grid graph. Ant: four-legged simulated robot on the point's maze. All baselines are our reimplementations.</p>
<aside>Table 1 answers what to share: the graph beats every published sharing scheme and pooled raw data. Table 2 answers whether the body matters: ants reach 0.76 from a map drawn mostly by point agents. Table 3: with more training and the learned abstraction, ants beat the ant trained on all the data.</aside>
</section>
'''

s['why-wins'] = '''<section id="why-wins" class="alt foot" data-transition="fade">
<h2>Why the graph wins, with the evidence for each reason</h2>
<div class="cards">
<div class="card"><h3>The body is irrelevant to the map</h3><p>The graph lives in the channel, which every body reads the same way. A point agent's nodes help an ant as much as another ant's.</p><p class="small">Ant from same-body graphs: 0.22 to 0.27. From all four agents: 0.76.</p></div>
<div class="card"><h3>Union covers disjoint regions exactly</h3><p>Averaging needs overlap; disjoint experience averages to noise. A union of graphs is the whole map, nothing lost.</p><p class="small">All weights averaged: 0. High level only: 0.24. Channel-only high level: 0.21. Value only: 0.07. Merged graph: 0.93.</p></div>
<div class="card"><h3>Planning is exact at long horizon</h3><p>A learned high level must judge far goals and is weak there. The planner chains short hops the controller can reach, exactly.</p><p class="small">Ours 0.93 against 0.66 for one agent on all the data. Same reason GAS (offline graph planner, ICML 2025) beats HIQL when short pieces must be chained.</p></div>
<div class="card"><h3>The scale comes from the data</h3><p>A hand-set grid breaks when too fine or too coarse. Radius from the controller's own reach sets the scale per body.</p><p class="small">Grid with 1-unit cells: 0.78 to 0.84; 4-unit: 0.74 to 0.85; 2-unit: 0.88 to 0.99. Learned radius: 0.89 point, 0.94 ant.</p></div>
</div>
<p class="footer">Caveats: the learned graph loses whole tasks on some point seeds (an edge through a wall; fix: admit edges from observed traversals only). The distilled private policy is at half the planner, so deployment still needs the server.</p>
<aside>Each card is a mechanism plus a measured number. The third one is the deepest: the graph removes the long-horizon value problem, which is also the reason graph methods are back in offline RL.</aside>
</section>
'''

s['remaining'] = '''<section id="remaining" data-transition="fade">
<h2>What remains is bounded, and what to decide together</h2>
<div class="row" style="gap:48px">
<div class="col">
<h3>Remaining work, all with code in place</h3>
<ul>
<li><b>Published baselines.</b> PAvg, QAvg and the shared-high-level design: done (0.24, 0.07, 0.21). Value-edge graphs, a GAS-style cover, alignment on the boundary margin: planned.</li>
<li><b>Self-contained agent.</b> Distil (train the private high level to imitate the planner) so deployment needs no server: 0.33 to 0.56 against the planner at 0.9. Next: imitate the next node, add the planner's rollouts.</li>
<li><b>Third body and the scene.</b> Humanoid on the same maze (data on disk). The OGBench manipulation scene (drawer, window, cube, buttons), object state as the channel, agents split by object.</li>
<li><b>Fleet tests.</b> A late joiner, unequal data, message size against success.</li>
<li><b>Impossibility argument.</b> No alignment across disjoint regions without a shared channel. Needs a check.</li>
</ul>
</div>
<div class="col" style="flex:0.8">
<h3>Questions for the group</h3>
<ul>
<li>Is a given shared channel an acceptable assumption, or must the channel be learned from a small overlap?</li>
<li>Which fleet setting matters most: late joiners, many agents, or unequal data?</li>
<li>Is the one-line claim right: share the map, not the body?</li>
</ul>
<p class="small">No new environment or dataset is needed for any item. Point and ant runs take hours on one GPU; graph building and merging take seconds on CPU. All numbers in this deck are from logged runs on OGBench data.</p>
</div>
</div>
<aside>End on the three questions. The left column is the scope; each item already has a script, so the direction can be closed out rather than opened further.</aside>
</section>
'''
for n, (k, v) in enumerate(s.items(), 1):
    v = v.replace('<aside>', f'<p class="pnum">{n} / {len(s)}</p>\n<aside>', 1)
    open(f'{S}/{k}.html', 'w').write(v)
order = list(s)
d = json.load(open('/tmp/claude-1006/s/180194327123/scratchpad/deck/project/deck.json'))
d['order'] = order
d['sections'] = {"s1": {"description": "Why agents must share, and why averaging fails.", "start": "cover"},
                 "s2": {"description": "What existing methods lack.", "start": "existing"},
                 "s3": {"description": "The method: given, learned, shared; building and merging the graph.", "start": "private-shared"},
                 "s4": {"description": "Results and why the graph wins.", "start": "results"},
                 "s5": {"description": "Remaining work and questions.", "start": "remaining"}}
json.dump(d, open('/tmp/claude-1006/s/180194327123/scratchpad/deck10/project/deck.json', 'w'))
print(order, {k: len(v) for k, v in s.items()})
