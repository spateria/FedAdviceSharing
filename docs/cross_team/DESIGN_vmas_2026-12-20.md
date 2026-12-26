# Cross-team coordination sharing on VMAS: experiment design (2026-12-20)

Status: design only. Nothing installed, trained or run. VMAS 1.5.2 source read (scenarios give_way, multi_give_way, passage; dynamics holonomic, diff_drive, kinematic_bicycle).

## Verdict

One question decides whether this is worth doing: can teams that each learned to get through *some* kinds of narrow passage share a small "who goes first, who waits where" map? And with that map, do teams that never met a kind of passage get through it without deadlock?

The design reuses the FAWM recipe one level up. Each team sends a small graph and no data or weights. The new part is that the graph's nodes are *joint* situations named by role ("the one nearer the door", "the one in the pocket"), not by agent identity. Teams of different sizes and bodies can then merge their graphs.

A cheap gate comes first. If the per-agent FAWM map already gets through without deadlock, coordination knowledge adds nothing and we stop.

## Terms

- **Team**: 2 or 3 agents that trained together in one layout, on their own data.
- **Bottleneck**: a stretch of corridor only one agent fits through at a time.
- **Role**: an agent's place in the current bottleneck situation, set by geometry rather than identity. For example, "first", the agent closest to the bottleneck entrance on its side, or "waiting", the agent in a side pocket. Any agent can take any role.
- **Joint map**: a graph whose nodes are joint situations described by roles. An example node: first is in the door, second is 1 m away on the other side, pocket is empty. Edges are observed joint transitions, with their step cost.
- **Deadlock**: no agent's distance to its goal improves for 100 steps.

## World: a corridor with bottleneck types

A custom VMAS scenario, built from VMAS primitives as give_way and passage are. Each layout is a corridor in which agents travel in both directions and meet at bottlenecks of four types:

| Type | What coordination it needs |
| --- | --- |
| P: door with a side pocket | One agent steps into the pocket and the other passes (as in give_way). |
| R: door with no pocket | One agent backs off to the wider part and the other passes. |
| Q: single-file stretch, 3 agents | Agents queue in an order. |
| J: two doors close together | The order at door 1 must suit door 2 (composition). |

**Split across 4 teams.** Each team sees only some bottleneck types:

| Team | Size | Body | Types seen |
| --- | --- | --- | --- |
| 1 | 2 | holonomic | P |
| 2 | 2 | diff_drive | R |
| 3 | 3 | holonomic | P, Q |
| 4 | 3 | diff_drive | R, Q |

Type J is held out from every team. It tests composition, much as cross-region tasks did in FAWM.

**Test.** Every team runs on every type, in layouts it never trained in.

## Method

1. **Private agent controllers.** Each agent has its own controller, trained on its team's offline data. Like the FAWM low-level actor, it takes a relative subgoal: a target point along its route, plus the action "wait here". It is goal-conditioned (HIQL low level, or GCIQL).
2. **Joint map per team.**
   - **Channel per agent:** signed distance to the next bottleneck along its route, plus lateral offset (in pocket or not).
   - **Joint node:** the channels of the k agents nearest the bottleneck, sorted by role (k = 2). Sorting by role is what makes the node independent of who is who and of team size.
   - **Cover and edges:** a greedy cover over joint nodes, with edges from consecutive nodes along each recorded episode, as in FAWM.
   - **Bottleneck type:** sent as a label, since all teams can see the geometry.
3. **Server.** Merges the joint maps by union, keeping the cheapest cost per edge, exactly as FAWM does.
4. **Readout.**
   - At each step the team runs Dijkstra on the joint graph, from the current joint node to the "all passed" node.
   - It assigns roles from geometry and gives each agent its role's next channel subgoal.
   - Each agent decides from its own observation. Every agent runs the same planner on the same map, so all reach the same plan with no message during the episode. (A run where agents also talk during the episode is an ablation.)
5. **Composition (type J).** Two type nodes are chained: the "all passed" node of door 1 is the start of door 2. This tests whether the merged map orders agents at door 1 to suit door 2. Whether the cost-based plan does this unaided is itself one of the results.

## Data

- No public offline VMAS data exists, so we generate it.
- **Per team:** train MAPPO in the team's own layouts (VMAS runs vectorised on GPU), then record 2,000 episodes mixing the trained policy with 30% noisy actions, so that some data shows deadlocks and recoveries.
- **Kept fixed:** data size per team, the same total, and the same seeds across arms.

## Arms (report in this order)

1. **Centralised, pooled data:** one learner on all teams' data, with its own policy and with the same joint planner.
2. **Alone:** each team's own policy.
3. **Spatial map only:** the per-agent FAWM map merged across teams, each agent planning independently. This is the key control, because it has route knowledge but no coordination knowledge.
4. **Own joint map:** the team's own joint graph, not merged.
5. **Single team's joint map:** given to all teams; mean over the 4 sources.
6. **Merged joint map (ours).**
7. **Hand-coded right-of-way rule:** for example, the agent heading east always yields. This is the oracle, and shows how much a fixed convention already solves.
8. **Federated weight averaging:** average each role's controller weights across teams of the same body, in the style of Fleet-Merge. Reimplemented; must be marked as such.
9. **Noise control:** the same agents and seeds with no join.

## Measures

- **Primary:** team success, meaning all agents reach their goals within the time limit.
- **Also:** deadlock rate, collisions, steps to finish.
- **For every number:** mean over teams, the worst team, 8 seeds × 50 episodes per type, and paired Wilcoxon tests against the merged joint map.

## What would make the claim

- **On unseen types:** merged joint map > spatial map only, and > own joint map. Within 0.1 of centralised with the planner.
- **Across sizes:** a 2-agent team uses Q knowledge that came only from 3-agent teams.
- **Across bodies:** diff-drive teams use P knowledge that came only from holonomic teams.
- **On type J:** above own and single maps, which tests composition.

## Gate (cheap, run first, CPU only)

- **G0:** build the corridor scenario. Run scripted agents with the spatial map only (arm 3) on all types.
  - If the deadlock rate is under 10%, no coordination is needed. Change the layouts, or stop.
- **G1:** use scripted controllers and joint maps built from scripted data (no learning).
  - The merged joint map must beat the spatial map on unseen types.
  - If it does not, the role-based node is wrong. Stop before any GPU spend.

Both gates run on CPU in about a day.

## Compute (after gates; needs the owner's approval)

- MAPPO behaviour policies: 4 teams × 8 seeds, minutes each on one GPU.
- Controllers: about 32 agents' worth × 8 seeds, under an hour each.
- Estimate: about 1 to 2 GPU-days in total.

## Risks

- **A fixed convention may solve it** (arm 7). Then the paper is about learning *which* convention each bottleneck needs. That holds only if types need different conventions (P: yield into the pocket; R: back off; Q: order). The type table is built so they do.
- **Role sorting can be ambiguous** when distances tie. Break ties by heading, and report how often ties happen.
- **"Every agent runs the same planner"** assumes they all see the joint node consistently. Under observation noise they may disagree; measure this with VMAS obs_noise.
- **Scope:** this is a new track. By the CLAUDE.md rule, if started it gets its own folder and repo. It should not delay the FAWM ICML submission (paper due 22 Jan).

## Relation to literature (see related_work/07)

- **BiKT:** pools data into one learner.
- **Fleet-Merge:** merges weights of single-robot policies.
- **ODIS and HiSSD:** pool data.
- **RELIC:** concurrent work, LLM-based, not cited as prior work.

We know of no work that sends a role-indexed joint graph between teams.
