# Federated value stitching: related work (2026-12-20)

Idea checked: each client learns a goal-conditioned value (steps from A to B) only on its own region from private offline data. Regions overlap a little. The server builds one global goal-conditioned value by chaining local values through overlap points, global(z, g) = min over b of local_i(z, b) + global(b, g), fitted as a network by iterated distillation. Clients then use it to pick subgoals for private low-level controllers (bodies may differ).

Search: web search, standard and extended modes, 2026-12-20. Prior work cutoff: arXiv posted on or before 2026-06-30. Later preprints are marked concurrent. Claims come from abstracts, venue pages and search snippets. Full texts were not read unless stated.

## Verdict

The setting looks new. The operator is not.

- No paper found learns region-limited goal-conditioned values at separate clients and chains them into one global value at a server. Federated RL papers aggregate values or policies by averaging, ensembling, or weighting. None composes them along paths.
- The chaining operator itself is old and well known. "Solve regions separately, then combine through boundary states" is Dean and Lin (IJCAI 1995) and Hauskrecht et al. (UAI 1998). "Min over intermediate states of d(s, k) + d(k, g)" is the triangle-inequality update of Transitive RL (ICLR 2026) and the graph search of SoRB (NeurIPS 2019). These are all centralised: one learner, one dataset or one known model.
- Honest claim: "We show that federated goal-conditioned RL with region-limited clients needs composition, not averaging, and give a learned, data-free (server side) version of the classical boundary-state decomposition." The new part is where the operator runs (server, with only local value networks, no data) and the coverage structure (each client competent only locally). Do not claim the Bellman / shortest-path chaining as new.
- Nearest prior work, by axis:
  - Operator: Transitive RL (Park et al., ICLR 2026). Same min-over-midpoints update, but on one pooled dataset.
  - Setting: FedLCB-Q (Woo et al., ICML 2024). Federated offline RL where only the union of client data must cover the optimal policy. But it averages Q-estimates (weighted), tabular, same agent, not goal-conditioned, no chaining.
  - Region decomposition: Dean and Lin (IJCAI 1995). Partitioned MDP, local solutions combined through boundary states. Known model, no learning, no privacy.
  - Distilling region experts into one global model: Divide-and-Conquer RL (Ghosh et al., ICLR 2018). Local policies per context, distilled into a global policy. It distills policies, not values, and does not chain through overlaps; global competence comes from union of contexts, not composition of paths.

## Table

Columns: (A) what is shared or combined; (B) data pooled?; (C) clients have disjoint or partial coverage?; (D) bodies differ?; (E) chains values through overlaps?

| Paper | Venue, year | Link | (A) | (B) | (C) | (D) | (E) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Woo, Shi, Joshi, Chi. FedLCB-Q, collaborative single-policy coverage | ICML 2024 | arXiv 2402.05876; PMLR v235 woo24b | Local Q-estimates, weighted average | No | Yes, only union must cover optimal policy | No | No. Averaging. Tabular. |
| Rengarajan et al. FEDORA | arXiv 2305.03097 (venue not verified here) | arXiv 2305.03097 | Ensemble of client critics and actors at server | No | Heterogeneous data quality, not region split | No | No |
| FOVA, mixed-quality offline FRL | arXiv 2512.02350 (venue not verified) | arXiv 2512.02350 | Vote plus advantage-weighted aggregation | No | Quality varies | No | No |
| FORLER, Q-ensemble aggregation | arXiv 2602.02055 (venue not verified) | arXiv 2602.02055 | Q-ensemble at server, actor rectification | No | Heterogeneous | No | No |
| Jin et al. QAvg / PAvg, FRL with environment heterogeneity | AISTATS 2022 | arXiv 2204.02634 | Q or policy weights averaged | No | Different environments | No, same spaces | No |
| CAESAR | arXiv 2403.20156 (venue not verified) | arXiv 2403.20156 | Selective value aggregation | No | Heterogeneous MDPs | No | No |
| FedHPD, heterogeneous FRL via policy distillation | AAMAS 2025 (extended abstract) | arXiv 2502.00870 | Action distributions on a public state set | No | Not region split | Different networks, same task | No |
| FedHQL, heterogeneous federated Q-learning | arXiv 2301.11135 (venue not verified) | arXiv 2301.11135 | Q-values across differently parameterised agents | No | Not region split | Different networks | No |
| Fleet-Merge (see file 07) | ICLR 2024 | see 07 | Merged policy weights | No | Different tasks per robot | No | No |
| He, Joshi. FedGuide | CoRL 2026. CONCURRENT (arXiv July 2026) | arXiv 2609.18964 | Diffusion behaviour priors merged by OT mixture of experts | No | Heterogeneous envs; coverage split not stated | Not stated | No |
| Actor-critic decoupling theory in federated offline RL | CONCURRENT (arXiv Dec 2026), not read | arXiv 2612.08702 | Unverified | No | Unverified | Unverified | Not from abstract |
| Ghosh et al. Divide-and-Conquer RL | ICLR 2018 | arXiv 1711.09874 | Local policies per initial-state context, distilled into a global policy | Yes, one learner | Yes, contexts partition start states | No | No. Distils policies. |
| Dean, Lin. Decomposition techniques for planning in stochastic domains | IJCAI 1995 | ijcai.org/proceedings/1995/145 | Local policies per region, combined via states on region boundaries | Known model, one planner | Yes, partition | No | Yes, exact, via boundary states. No learning. |
| Hauskrecht, Meuleau, Kaelbling, Dean, Boutilier. Hierarchical solution of MDPs using macro-actions | UAI 1998 | arXiv 1301.7381 | Region macros; abstract MDP over boundary states | Known model | Yes, regions | No | Yes, abstract MDP over boundary states. No learning, no privacy. |
| Vertovec, Margellos. State aggregation for distributed value iteration | IEEE L-CSS 2023 (DOI 10.1109/LCSYS.2023.3285655) | arXiv 2303.10675 | Each agent owns a state partition; aggregated costs for outside states exchanged when they matter | No raw data, but known local model | Yes, partition | No | Partly: outside costs enter local DP. Tabular, no goal conditioning, no learning from data. |
| Eysenbach, Salakhutdinov, Levine. SoRB | NeurIPS 2019 | arXiv 1906.05253 | Graph over replay states, edges from a learned goal-conditioned value, shortest path | Yes | No | No | Yes, Dijkstra over local distances. Single agent. |
| Park, Oberai, Atreya, Levine. Transitive RL | ICLR 2026 | arXiv 2510.22512 | Value update Q(si, sj) from Q(si, sk) and Q(sk, sj), sk in-trajectory | Yes | No | No | Yes, learned triangle-inequality composition. Single dataset. Nearest operator. |
| Zheng, Zhan, Yan. VAST, horizon-adaptive value stitching | NeurIPS 2026 (arXiv 2606.21136, June 2026, prior) | arXiv 2606.21136 | Horizon-conditioned value, stitching over sub-goals | Yes | No | No | Yes, recursive composition. Single dataset. |
| GTRL, grounding divide-and-conquer value learning with TD | CONCURRENT (arXiv Sep 2026) | arXiv 2609.33259 | TRL plus one-step TD | Yes | No | No | Yes, centralised |
| Recursive value learning for long-horizon offline GCRL | CONCURRENT (arXiv Sep 2026) | arXiv 2609.02237 | Triangle-inequality value recursion | Yes | No | No | Yes, centralised |
| Wang, Torralba, Isola, Zhang. QRL | ICML 2023 | arXiv 2304.01203 | Quasimetric value | Yes | No | No | Implicit (triangle inequality built into the model) |
| Myers, Zheng, Eysenbach, Levine. TMD | NeurIPS 2025 | arXiv 2509.20478 | Quasimetric temporal distance, distillation | Yes | No | No | Implicit |
| Park, Kreiman, Levine. HILP | ICML 2024 | arXiv 2402.15567 | Temporal-distance-preserving Hilbert representation | Yes | No | No | No |
| Myers et al. contrastive successor distances | ICML 2024 (venue from memory; not verified here) | arXiv 2406.17098 | Quasimetric from contrastive successor features | Yes | No | No | Implicit |
| Is TD learning the gold standard for stitching? | arXiv 2510.21995 (venue not verified) | arXiv 2510.21995 | Analysis: stitching from quasimetric architectures and scale | Yes | No | No | Analysis only |
| GAS, graph-assisted stitching | arXiv 2506.07744 (venue not verified) | arXiv 2506.07744 | Temporal-distance graph, shortest path for subgoals | Yes | No | No | Yes, graph, centralised |
| Nangue Tasse, James, Rosman. Boolean task algebra | NeurIPS 2020 (venue from memory; arXiv 2001.01394 verified) | arXiv 2001.01394 | Goal-oriented value functions combined by AND, OR, NOT (min, max) | Yes, one agent | No. Composition across tasks (rewards), same states | No | No. Composes over tasks, not over space. |
| Barreto et al. Successor features and GPI | NIPS 2017 | arXiv 1606.05312 | Max over several policies' values on a new reward | One agent | No. Same dynamics, different rewards | No | No |
| Zhang et al. FedSage / FedSage+, subgraph FL with missing neighbours | NeurIPS 2021 (venue from memory; arXiv verified) | arXiv 2106.13430 | GNN weights; generator for missing cross-client edges | No | Yes, each client holds a subgraph; cross-client edges missing | n/a | No. Analogy only: closest FL problem shape (local pieces, missing links), but for node classification. |

## What is new, what is not

Not new, cite as foundations:
1. Region decomposition with boundary states (Dean and Lin 1995; Hauskrecht et al. 1998).
2. Min-over-midpoint value composition (SoRB 2019 as graph search; Transitive RL 2026 as a learned update; VAST 2026).
3. Quasimetric value models whose triangle inequality gives stitching (QRL, TMD).
4. Federated offline RL where only the union of data covers the task (FedLCB-Q). This is the theory anchor for "collaborative coverage", but it averages.

New, if the experiments hold:
1. The composition runs at a server on clients' value networks only. No trajectories, no models, no policies leave clients.
2. Clients are competent only in their region. Averaging provably or empirically fails (0.25 vs 0.89). No federated paper found tests this regime for goal-conditioned values.
3. The global value feeds subgoals to private low-level controllers of different bodies. No federated paper found shares a body-agnostic subgoal value across embodiments.

Reviewer risks, one line each:
- "This is SoRB / Dean-Lin with extra steps." Answer needs the learned, generalising global net (not a lookup over overlap points) and a gain over a pure graph baseline built from the same local values.
- "Overlap points leak data." Server needs overlap points b. Say what is sent (states or embeddings at the overlap) and its privacy cost.
- "Centralised TRL on pooled data is the upper bound." Report it first, per rule 3.

## Theory to cite on composing partial (quasi)metrics

- Quotient (glued) pseudometric as an infimum over chains: d(x, y) = inf over finite chains x = a0, b0 ~ a1, b1 ~ ... of the sum of d(a_i, b_i). This is Burago, Burago, Ivanov, A Course in Metric Geometry (AMS GSM 33, 2001), Definition 3.1.12, as cited by secondary sources found in search. Book text not checked here. Mathlib's formal gluing construction is a verifiable reference: https://math.iisc.ac.in/~gadgil/proofs-and-programs-2023/doc/Mathlib/Topology/MetricSpace/Gluing.html
- Gluing geodesic spaces along isometric convex subsets (Reshetnyak gluing theorem) is in Bridson and Haefliger, Metric Spaces of Non-positive Curvature (1999), per lecture notes arXiv 1903.08539. Exact lemma numbers not verified.
- Gated subsets (every point has a nearest point in A through which all distances to A pass), from the hyperconvex gluing paper arXiv 1502.00826. Relevant because overlaps that are "gated" give exact chaining.
- Our own reasoning, unchecked (rule 5): the chain infimum of local quasimetrics is itself a quasimetric (triangle inequality holds, symmetry not needed). It is an upper bound on the true distance. It is exact when every optimal path changes region only at sampled overlap points and each local value is exact on its region. Error then grows with overlap sampling gaps and local value error, times the number of region crossings. Dean and Lin's convergence result (as reported by Parr, arXiv 1301.7405) is the tabular, known-model version of this.

## Search gaps

- No federated paper found that is goal-conditioned at all, apart from concurrent FedGuide, whose abstract does not mention goal conditioning.
- Not checked: Distral (Teh et al. 2017) and federated MoE gating by data coverage. Likely related to "distil region experts", not to chaining.
- Venues marked "from memory" were not confirmed in this search.

## Sources

- https://arxiv.org/abs/2402.05876 , https://proceedings.mlr.press/v235/woo24b.html
- https://arxiv.org/abs/2305.03097
- https://arxiv.org/abs/2512.02350
- https://arxiv.org/abs/2602.02055
- https://arxiv.org/abs/2204.02634
- https://arxiv.org/abs/2403.20156
- https://arxiv.org/abs/2502.00870 , https://aamas.csc.liv.ac.uk/Proceedings/aamas2025/pdfs/p2568.pdf
- https://arxiv.org/abs/2301.11135
- https://arxiv.org/abs/2609.18964
- https://arxiv.org/abs/2612.08702
- https://arxiv.org/abs/1711.09874
- https://ijcai.org/proceedings/1995/145
- https://arxiv.org/abs/1301.7381 , https://arxiv.org/abs/1301.7405
- https://arxiv.org/abs/2303.10675
- https://arxiv.org/abs/1906.05253
- https://arxiv.org/abs/2510.22512 , https://iclr.cc/virtual/2026/poster/10008996
- https://arxiv.org/abs/2606.21136 , https://neurips.cc/virtual/2026/poster/154836
- https://arxiv.org/abs/2609.33259
- https://arxiv.org/abs/2609.02237
- https://arxiv.org/abs/2304.01203
- https://arxiv.org/abs/2509.20478 , https://nips.cc/virtual/2025/poster/118249
- https://arxiv.org/abs/2402.15567
- https://arxiv.org/abs/2406.17098
- https://arxiv.org/abs/2510.21995
- https://arxiv.org/abs/2506.07744
- https://arxiv.org/abs/2001.01394
- https://arxiv.org/abs/1606.05312
- https://arxiv.org/abs/2106.13430
- https://arxiv.org/abs/1903.08539 , https://arxiv.org/abs/1502.00826
