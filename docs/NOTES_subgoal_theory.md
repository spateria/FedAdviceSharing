# Theory notes for federated abstract world models (unchecked)

Written 2026-12-16 by Claude to fill the method gaps listed on the deck's slide 14. Rule 5 applies: nothing here is checked by a person. Each statement names what the code actually does where that differs.

Terms. Z: the abstract state space (today: x-y position). A local abstract model is M_i = (Z_i, T_i, c_i): nodes, transitions, step costs built by agent i from its own runs. The server merges the M_i into one M.

## 1. The tabular merge equals the pooled-data estimate (mean costs); the current code uses median and min

Setting. Fix a common node set Z (the same for all agents). Agent i observes n_i(z, z') transitions from node z to node z', with step counts s_i(z, z', k), k = 1..n_i(z, z'). The pooled estimate uses all agents' transitions as one data set.

Statement. (a) Transition frequencies. The pooled estimate P(z' | z) = sum_i n_i(z, z') / sum_i n_i(z) equals the count-weighted average of the local estimates P_i(z' | z) = n_i(z, z') / n_i(z) with weights n_i(z) / sum_j n_j(z). Proof: multiply out. (b) Mean costs. The pooled mean step cost of edge (z, z') equals the n_i(z, z')-weighted average of the local means. Same proof. (c) Existence of an edge. The pooled rule "edge exists if seen at least m times" equals "sum of local counts at least m", so a server that receives counts recovers it exactly; a server that receives only each agent's thresholded edge list does not (an edge seen once by each of two agents is dropped by both and never reaches the server).

What the code does. `AbstractGraph.message` sends the median local step cost and the count per edge after thresholding at min_count = 2 locally. `AbstractGraph.merge` keeps the minimum reported cost. So the current server rule is a lower envelope of local medians, not the pooled mean. The server-merge tests of 2026-12-16 02:55 found that cost rule (min, hops, per-body calibrated) changes success by at most 0.04 on the mixed fleet, within seed noise, so the choice does not matter on this benchmark. To make the merge equal the pooled estimate, send (count, sum of steps) per edge and average; this is a two-line change and costs no privacy beyond the count.

Node set. The nodes are not a fixed Z: each agent runs a greedy cover of radius r on its own visited points, and the server re-covers the union of node centres with the mean radius. A greedy cover is order-dependent, so cover(union of points) and cover(union of covers) differ. Bound: every pooled point lies within r of a local centre, and every local centre lies within r of a server node, so every pooled point is within 2r of a server node. The server node set is a 2r-cover of the pooled data; it is not the cover the pooled estimate would build. The merge tests show the radius rule (min, max, mean, per receiver) does not change success either.

Verdict for the deck. The general server rule stated on slide 4 ("merge over Z, trusting each agent where it has experience") is exactly the count-weighted average, and for frequencies and mean costs it is the pooled estimate. Only (c) and the node cover deviate, and both deviations are bounded as above.

## 2. When can private encoders agree on Z without pooled data

Setting. Agent i has a private encoder phi_i from its own observations to Z. The agents share one transition model T on Z (slide 5, "next"). Agent i's data constrains phi_i only through the loss of T on its own transitions. Let G be the set of maps g on Z that leave T invariant, meaning T(g z, w) = g T(z, w) for the transitions the agents use. For a translation-like latent model, where the next z is z plus a displacement that depends on the private action, G contains every translation of Z; if the model is also direction-blind, G contains every rigid motion.

Statement (non-identifiability under disjoint experience). If no real situation is visited by two agents and there are no anchors, then for any choice g_1, ..., g_K in G, the encoders g_i phi_i fit every agent's data exactly as well as phi_i, and the server receives local models that are each a copy of the true one moved by g_i. Nothing the server receives distinguishes the two cases. So alignment is not identifiable: each agent's region can be placed anywhere in Z consistent with its own shape.

Proof sketch. Agent i's loss depends on its transitions only through T(phi_i(o), w) against phi_i(o'). Replacing phi_i by g_i phi_i changes both sides by g_i, and T commutes with g_i by the definition of G, so the loss is unchanged. Because experiences are disjoint, no term of any loss involves two agents' encoders at once. Hence the product of the g_i acts freely on the set of optimal encoder tuples.

What fixes it. An anchor is a situation whose Z-coordinates are known to two agents. For G = translations in R^d, one anchor shared by agents i and j forces g_i = g_j on that pair; a connected overlap graph over the agents then forces one common g, and one absolute anchor fixes it. For rigid motions, d points in general position per pair. A shared encoder (the same network applied by every agent to the same kind of observation) is the strongest anchor: the equation phi_i = phi_j holds on every input. That is why averaging the encoder across the four point agents (2026-12-16 06:10) gave a fold-free latent: all four agents read the same sensor. Across bodies with different sensors the encoders cannot be averaged, and the statement above applies in full.

Where the world itself breaks the tie. If T is not translation invariant (walls, one-way doors, absolute features in the shared model), then G is smaller and local shape can locate a region. That is the asymmetric gridworld of the earlier tabular study (alignment 99%); the symmetric gridworld (chance) is the counterexample where G contains the room symmetries.

Verdict for the deck. The claim "learn the shared space from a small overlap or a few anchor situations" is right and the amount needed can be stated: one shared situation per neighbouring pair for translation ambiguity, d for rigid-motion ambiguity, and zero if agents share the sensor and the encoder is averaged. Zero overlap, private sensors, no anchors: impossible, by the statement above. This matches the owner's decision of 2026-12-15 (no private-encoder alignment across disjoint regions).

## 3. Joining rule for regions that share no node

Rule (implemented 2026-12-16, `AbstractGraph.bridge`). After the union merge, while the merged graph has more than one connected part, take the closest pair of nodes in different parts. If their distance is at most beta times the merge radius, add an edge between them with cost = distance times the fleet's typical steps per unit of Z. Stop when no pair qualifies.

What it assumes. That free space between two neighbouring regions is traversable in a straight line in Z. A bridge across a wall is a wrong edge; the planner will issue a subgoal the controller cannot reach, and the task fails with a long episode rather than with "no path". The boundary-overlap sweep (margins 1, 0.5, 0, -0.5, -1 units, three seeds, with beta = 0 and 3) measures how often that happens.

Prediction before reading the sweep. With overlap at or above the radius the union alone connects the regions. With a gap larger than the radius the union is disconnected and tasks whose goal lies in another part fail with no path. The bridge recovers those unless the bridge crosses a wall.
