# The composition operator, formally (draft 2026-12-23, for sec:method; theory unchecked until a person checks it)

Owner ask (23 Dec): formalise the method; the map must not read as an ad hoc construction.

## Objects

- Channel. A map z: O -> Z from observations to a shared channel (x-y in mazes; the light vector in puzzles). Z is what every agent reports; everything else is private.
- Reach. For agent j, rho_j subset of Z x Z: the pairs (z, z') its controller can cover in one call (within a hop radius; one press pattern). Reach is what the controller was trained on; it defines where a one-hop estimate is trusted.
- Local cost estimator. Agent j publishes a local cost model m_j = (P_j, c_j): a finite set of named points P_j subset of Z inside its coverage and c_j: P_j x P_j -> [0, inf], finite only on rho_j. Two estimators are used:
  - data estimator: c_j(p, p') = empirical step count of observed transitions p -> p' in D_j (inf if never observed);
  - value estimator: c_j(p, p') = T(V_j(s_p, s_p')), the step transform of the agent's goal-conditioned value on lifted states.
  A learned one-hop model f_theta fitted to the union of local tables extends c to pairs off the named points; in the puzzle it takes the channel difference, so one agent's one-hop costs transfer to boards it never saw.
- Bridges. Pairs (p, p') with p in P_j, p' in P_k, j != k, within beta in the channel, with cost from an agent covering both or the channel's own distance.

## Composition (server, no data)

C = closure_(min,+) ( min_j c_j  union  bridges ): the shortest-path (min-plus) closure of the union graph G = (P, E), P = union of P_j, E = all finite local costs, taking the minimum where several agents estimate the same pair.

Properties (to check by hand before they go in the paper):
1. Order-free and idempotent: the operator is a commutative idempotent semiring closure, so the result does not depend on who sends first, and a duplicate sender changes nothing. This is why the no-join noise control is exact for a duplicate.
2. Monotone: adding a sender never increases a cost. Hence the failure mode is a false low cost (false edge), never a lost path, and the audit must look for disagreement in overlap, which is what the reliability rule does.
3. With the data estimator, C is exactly shortest paths over the union of observed transition graphs (the merged map).
4. With the value estimator, C is the fixed point of the Bellman operator on the abstract graph seeded with local values: value iteration where each agent supplies the local Q-values of its region (Dean and Lin 1995; SoRB readout; Transitive RL's composition rule).

## Readout (agent, private)

From state s with goal g: candidates W within reach of z(s); for each w the cost hop(z(s), w) + D*(w), where D* is the Dijkstra distance to g over G (an edge w -> n by f_theta when w is not named, or directly w -> g). Hand argmin w to the private controller as a relative subgoal. Replan when the channel changes.

## The arms of the paper as instances

| Arm | Estimator | Composition | Readout |
| --- | --- | --- | --- |
| Merged map | data | min-plus closure (union, bridges) | planner (Dijkstra, next node) |
| Stitched value | value | min-plus chain through bridge points, then one global fit to far pairs | greedy one step on the global fit |
| Dijkstra (SoRB-style, no network) | value, named points only | min-plus closure | planner |
| Hybrid | data where a short path exists, else the stitched value | gate per goal | planner / greedy |
| Value map (new, `vmap`) | value: table where covered, one-hop fit elsewhere; `--est both` adds the data edges | min-plus closure | planner |

The value map is the operator with the value estimator and the planner readout: learn local, compose by search. It removes the hybrid gate (the data edge is one more estimator, combined by min) and the global fit to far pairs (the fit is asked only for one-hop costs, where it was trained).

## What changes in the paper if the value map works

- Section 3: one definition, four instances, one readout. The hybrid paragraph goes.
- Table 2 (value composition): column "Value map" replaces "Hybrid".
- The 4x4 finding is restated: composition beats pooling because (a) the local estimator is sharper than the pooled one on each band and (b) the closure composes them exactly; the XOR fit supplies the one-hop costs the data never shows.

## Measured so far

Mazes: the SoRB-style Dijkstra over the fleet's table (no network) is already run as `vgraph`: ant 0.61 (worst 0.46) against stitched 0.70 and merged map 0.93; point 0.51 (old readout). So on mazes the planner readout over named points alone does not beat the greedy fit; the value map adds the one-hop fit for edges off the named points, which is the untested part.
Puzzle: `vmap` smoke on 4x4 seed 0 running (log `logs/st/vstitch_p44_vmap_smoke_s0.log`).
