# ICML 2025 and ICML 2026 work on graph, landmark and abstract-model planning in offline goal-conditioned RL (OGBench)

Scope note. Researched 2026-12-18. Venue verified on an official page (proceedings.mlr.press v267, icml.cc virtual, iclr.cc, neurips.cc) or on the arXiv "Comments" line for each paper listed as ICML; where only the arXiv comment or a keyword line supports the venue, this is stated. Numbers are quoted only where the table row was read (arXiv HTML, PMLR PDF text). "OGBench" is Park et al., ICLR 2025. All OGBench numbers are success rate in percent, mean ± std over seeds, unless stated. "GAS" reports normalized return, max 100, and uses 4 seeds; everyone else uses the OGBench 8-seed protocol unless noted.

Paper count. ICML 2025 main conference: 7 (GAS, CGCIVL, Goal-Space Planning with Subgoal Models, Subgoal-Guided Policy Heuristic Search, Flow Q-Learning, GO-Skill, Gong et al.). ICML 2026 main conference: 8 (TTGS, LAVL, ALPS, CTA, CoGHP, HSVL/SVL, UHM, LEO) plus 1 ICML 2026 workshop spotlight (Wibault et al.). Non-ICML but central, venue marked: OGBench (ICLR 2025), OTA (NeurIPS 2025), SAW (NeurIPS 2025), CompDiffuser (NeurIPS 2025), SHARSA (NeurIPS 2025), Eik-HiQRL (ICLR 2026), Dual Goal Representations (ICLR 2026), Multistep Quasimetric Learning (ICLR 2026), BGP (NeurIPS 2026). arXiv-only, venue unverified: VPFlow, Diffusion Subgoal Planning, "Beyond Success Rates", Frozen HWM subgoals, QPHIL (ICLR 2025 workshop).

## Key question 1: Which ICML 2025 and 2026 papers plan over graphs or landmarks built from offline data, and how do they build nodes and edges?

### Takeaway
Exactly three ICML main-conference papers in 2025-2026 plan with a graph built from the offline dataset and hand nodes to a goal-conditioned low-level policy: GAS (ICML 2025; nodes = clusters in a learned temporal-distance space, edges = pairs within a temporal radius, Dijkstra), TTGS (ICML 2026; nodes = 4000 random dataset states, edges = value-derived step distances from a frozen agent with a soft long-edge penalty, Dijkstra, no training) and ALPS (ICML 2026; nodes = k-means centroids in a Laplacian latent, edges from dataset transitions, Dijkstra, CEM low level over a latent world model). All three are single-agent, build one graph from one dataset, and none merges graphs across agents or bodies. BGP (NeurIPS 2026) is the fourth graph planner and the only one with uncertainty-chosen landmarks.

### Cited Findings

**Paper card: Graph-Assisted Stitching for Offline Hierarchical RL (GAS). Baek, Park, Park, Oh, Kim. ICML 2025 (PMLR v267, baek25a).**
- Links: [PMLR page](https://proceedings.mlr.press/v267/baek25a.html); [arXiv 2506.07744](https://arxiv.org/abs/2506.07744); [arXiv HTML](https://arxiv.org/html/2506.07744).
- Claim as stated (abstract): "GAS outperforms prior offline HRL methods across locomotion, navigation, and manipulation tasks." The arXiv abstract also states that on "the most stitching-critical task" GAS scores 88.3 against a previous best of 1.0 — [arXiv abs](https://arxiv.org/abs/2506.07744).
- Method: GAS "formulates subgoal selection as a graph search problem rather than learning an explicit high-level policy"; states are embedded by a Temporal Distance Representation (TDR) trained with an expectile TD objective so that Euclidean distance in a 32-d latent approximates optimal step count, then clustered into shared nodes across trajectories; Dijkstra selects the subgoal sequence and a low-level policy reaches them — [arXiv HTML](https://arxiv.org/html/2506.07744).
- Node and edge construction: states filtered by a Temporal Efficiency (TE) score (cosine similarity between the TDR displacement to the "optimal" H_TD-distant future state and the displacement to the state actually reached after H_TD steps; threshold 0.99 for most tasks, 0.9 for kitchen and visual) are scanned in order and assigned to the nearest existing centre if within a threshold (Algorithm 2 uses H_TD/2, Section 4.1 says H_TD; the paper is inconsistent), otherwise a new cluster is opened; centres are replaced by cluster means; edges connect node pairs whose TDR distance is at most H_TD; edge weights are not explicitly defined (TDR distance is implied by Dijkstra use) — [arXiv HTML](https://arxiv.org/html/2506.07744).
- Execution: Dijkstra distances to the goal embedding are precomputed once per episode; at each step the agent considers nodes within H_TD of its current embedding and picks the one minimizing precomputed distance plus distance from the current state; the subgoal is passed to the low-level policy as a normalized direction vector between current and subgoal embeddings (their Eq. 13) — [arXiv HTML](https://arxiv.org/html/2506.07744).
- Abstraction: graph over a learned temporal-distance latent (not raw x-y). Low level: goal-conditioned policy conditioned on the latent direction.
- Benchmarks: OGBench antmaze navigate/stitch/explore, scene-play, D4RL kitchen-partial, visual variants. Baselines: GCBC, GCIQL, QRL, CRL, HGCBC, HHILP, HIQL. No GCIVL column; no cube rows; no humanoidmaze rows — [arXiv HTML](https://arxiv.org/html/2506.07744).
- Headline numbers (Table 1; GAS column last; normalized return): antmaze-medium-navigate 96.3 ± 1.3 (HIQL 95.3 ± 1.3, HHILP 96.3 ± 0.4, CRL 95.3 ± 1.0); antmaze-large-navigate 93.2 ± 0.5 (HIQL 89.9 ± 2.2, HHILP 86.8 ± 3.6); antmaze-giant-navigate 77.6 ± 2.9 (HIQL 67.3 ± 5.5); antmaze-medium-stitch 98.1 ± 1.2; antmaze-large-stitch 96.3 ± 0.9 (HIQL 71.7 ± 4.8); antmaze-giant-stitch 88.3 ± 3.6 (HIQL 1.0 ± 1.2); scene-play 73.6 ± 8.0 (GCIQL 50.4 ± 1.4, HIQL 40.0 ± 9.6, HHILP 43.4 ± 5.2) — [arXiv HTML](https://arxiv.org/html/2506.07744).
- Protocol: 4 seeds; five test goals per dataset (kitchen one), 50 rollouts per goal; 1M gradient steps for state-based antmaze and scene, 500k for kitchen and visual — [arXiv HTML](https://arxiv.org/html/2506.07744).
- Limitations stated: lower visual performance attributed to lack of representation learning for pixels; sensitivity to H_TD which "varies across tasks" (scene-play 70.7 to 73.6 across tested H_TD); BC coefficient depends on data quality. No limitation section; no discussion of object-configuration goals; cube not evaluated — [arXiv HTML](https://arxiv.org/html/2506.07744).
- Relation to our paper: MUST CITE and MUST COMPARE. Closest single-agent ancestor: offline data to graph nodes to Dijkstra to goal-conditioned low level. Differences to state: GAS clusters in a learned TDR latent, we cover in a shared situation channel with a data-set radius; GAS has one dataset and one body, we merge graphs across agents with disjoint data and different bodies; GAS passes a latent direction, we pass a relative subgoal in the situation channel.

**Paper card: Test-Time Graph Search for Goal-Conditioned RL (TTGS). Opryshko, Quan, Voelcker, Du, Gilitschenski. ICML 2026 (poster).**
- Links: [icml.cc poster 61785](https://icml.cc/virtual/2026/poster/61785); [arXiv 2510.07257](https://arxiv.org/abs/2510.07257); [arXiv HTML v2, 22 May 2026](https://arxiv.org/html/2510.07257v2).
- Claim as stated (abstract): "existing GCRL policies can complete long-horizon tasks when combined with a lightweight, training-free planning wrapper" — [arXiv HTML v2](https://arxiv.org/html/2510.07257v2).
- Method: a training-free wrapper around a frozen offline GCRL agent (HIQL, GCIQL, QRL, SAW, OTA); builds a directed graph on a random subset of dataset states, weights edges with a value-derived distance, runs Dijkstra once per episode and feeds waypoints as subgoals to the frozen policy — [arXiv HTML v2](https://arxiv.org/html/2510.07257v2).
- Node and edge construction: M = 4000 randomly sampled dataset states (about 0.4 percent of an OGBench dataset); clustering-based selection tested and gave no significant gain; edge weight is the frozen agent's V(s,g) converted to predicted steps (for per-step-penalty agents, log base gamma of 1 + (1 - gamma)V); edges longer than a trust region tau get a superlinear penalty p(x) = x * 1000^(x/tau) instead of being removed; self loops dropped — [arXiv HTML v2](https://arxiv.org/html/2510.07257v2).
- Execution: at each step pick the farthest waypoint ahead within a budget T (T about 2 tau works best); if the goal is within T, target the goal — [arXiv HTML v2](https://arxiv.org/html/2510.07257v2).
- Abstraction: graph over raw dataset states, distances from a learned value. Low level: the frozen pretrained goal-conditioned policy.
- Headline numbers (base to +TTGS, 8 seeds, 50 rollouts): antmaze-medium-navigate HIQL 95.2 ± 0.7 to 95.2 ± 1.3, GCIQL 72.3 ± 4.7 to 81.1 ± 4.7; antmaze-large-navigate HIQL 90.6 ± 2.5 to 92.3 ± 2.3, GCIQL 35.8 ± 2.7 to 57.2 ± 3.8; antmaze-giant-navigate HIQL 65.0 ± 4.1 to 65.8 ± 4.0; antmaze-large-stitch HIQL 73.0 ± 6.0 to 90.8 ± 2.3; antmaze-giant-stitch HIQL 1.4 ± 1.1 to 78.6 ± 13.4; humanoidmaze-giant-navigate HIQL 16.0 ± 8.6 to 85.3 ± 6.1; scene-play GCIQL 50 ± 7 to 52 ± 4; cube-triple-play GCIQL 4 ± 2 to 4 ± 2; puzzle-4x5-play 12 ± 3 to 13 ± 3. No cube-single-play row — [arXiv HTML v2](https://arxiv.org/html/2510.07257v2).
- Protocol: 8 seeds, 50 rollouts per task, public OGBench code and default hyperparameters for base agents; graph build 35-100 s, shortest path under 1 s — [arXiv HTML v2](https://arxiv.org/html/2510.07257v2).
- Limitations stated: helps only when long-horizon stitching is needed, the base policy is locally reliable and the dataset covers intermediate states; "on manipulation tasks, evaluation goals lie outside the data manifold, so gains are small (0-2 points)" and TTGS falls back to base behaviour; requires test-time access to a subset of training data; dominant failure is the base policy failing short hops, not infeasible plans — [arXiv HTML v2](https://arxiv.org/html/2510.07257v2).
- Relation to our paper: MUST CITE and MUST COMPARE (or borrow as a single-agent graph baseline on top of HIQL). The "frozen low-level policy plus graph" pattern is ours; difference is their graph needs the agent's own value function on its own data, ours needs only the shared situation channel so graphs from other bodies can be merged.

**Paper card: Laplacian Representations for Decision-Time Planning (ALPS). Shehmar, Schlegel, Taylor, Machado. ICML 2026 (arXiv comment: "Accepted at ICML 2026", journal ref PMLR 2026; listed in ICML 2026 Poster Session 4 per icml.cc search results).**
- Links: [arXiv 2602.05031](https://arxiv.org/abs/2602.05031); [arXiv HTML](https://arxiv.org/html/2602.05031).
- Claim as stated: the Laplacian representation "is an effective latent space for planning with learned models"; ALPS "outperforms commonly used baselines on a selection of offline goal-conditioned RL tasks from OGBench" — [arXiv abs](https://arxiv.org/abs/2602.05031).
- Method: learns Laplacian eigenvectors with ALLO, scaled as phi_i / sqrt(lambda_i) to approximate commute-time distance; trains a one-step latent forward model with multi-step autoregressive loss and a behaviour-cloned goal-conditioned prior; k-means in the Laplacian space gives graph vertices, dataset transitions give edges (pruned by nucleus sampling), Dijkstra gives the next centroid as subgoal; the low level is CEM over the latent model scored by Laplacian distance to the subgoal plus an action penalty, replanned every step — [arXiv HTML](https://arxiv.org/html/2602.05031).
- Abstraction: graph over k-means centroids in a learned Laplacian latent; latent world model; no learned goal-conditioned policy at the low level (CEM with BC prior).
- Headline numbers (Table 2; ALPS last): antmaze-medium-navigate 97 ± 2 (HIQL 96 ± 1); antmaze-large-navigate 93 ± 5 (HIQL 91 ± 2); antmaze-large-stitch 95 ± 2 (HIQL 67 ± 5); pointmaze-large-navigate 80 ± 8 (QRL 86 ± 9); pointmaze-large-stitch 96 ± 2 (QRL 84 ± 15); humanoidmaze-medium-navigate 89 ± 5; humanoidmaze-medium-stitch 68 ± 5 (HIQL 88 ± 2); scene-play 26 ± 3 (GCIQL 51 ± 4); cube-single-play 68 ± 6 (GCIQL 68 ± 6); cube-double 2 ± 1 — [arXiv HTML](https://arxiv.org/html/2602.05031).
- Protocol: 8 seeds state-based, 4 pixel; five state-goal pairs; 3 evaluation epochs x 5 goals x 50 rollouts = 750 rollouts per task; two-sided Wilcoxon signed-rank with Holm-Bonferroni, p < 0.001 across domains — [arXiv HTML](https://arxiv.org/html/2602.05031).
- Limitations stated: drops on multi-cube variants, attributed to the global Laplacian and growing joint state dimension, factorized representations suggested; teleport mazes break the symmetric Laplacian; the BC prior hurts on the simplest pointmaze-navigate tasks; symmetrization "may be problematic in general" — [arXiv HTML](https://arxiv.org/html/2602.05031).
- Relation to our paper: MUST CITE and should compare on mazes. It is the ICML paper closest to the phrase "abstract world model for planning". Differences: their abstraction is learned (Laplacian), ours is the shared channel; they plan with CEM over a latent dynamics model, we hand a relative subgoal to a learned goal-conditioned policy; single agent.

**Paper card: Goal-Space Planning with Subgoal Models (GSP). Lo, Roice, Panahi, Jordan, White, Mihucz, Aminmansour, White. ICML 2025 poster (journal-to-conference track; JMLR v25 24-0040).**
- Links: [icml.cc poster 46711](https://icml.cc/virtual/2025/poster/46711); [JMLR](https://jmlr.org/papers/v25/24-0040.html).
- Claim as stated (paraphrase of poster page): GSP restricts background (Dyna-style) planning to a set of abstract subgoals and learns only local subgoal-conditioned models, which "propagates value from the abstract space" and makes base learners learn "significantly faster across different domains" — [icml.cc](https://icml.cc/virtual/2025/poster/46711).
- Abstraction: a hand-given set of abstract subgoals with local subgoal-conditioned models; online model-based RL, no OGBench, no offline data — [icml.cc](https://icml.cc/virtual/2025/poster/46711).
- Relation to our paper: CITE as related (planning in a subgoal space with local models); differs in being online, value-propagation rather than shortest path, and subgoals provided rather than built.

**Paper card: Subgoal-Guided Policy Heuristic Search with Learned Subgoals. Tuero, Buro, Lelis. ICML 2025 (PMLR v267, tuero25a).**
- Link: [PMLR page](https://proceedings.mlr.press/v267/tuero25a.html).
- Claim and method: learns subgoals and subgoal-conditioned policies from the trees expanded by policy tree search, including failed attempts, to improve sample efficiency of learning a policy and heuristic in an online search setting; no benchmark named on the page — [PMLR page](https://proceedings.mlr.press/v267/tuero25a.html).
- Relation: DIFFERS (online combinatorial search, no OGBench). Cite only if a "subgoal planning" paragraph needs ICML breadth.

**Paper card (venue marked NeurIPS 2026): Escaping Path Mirages in Offline GCRL (Branch-aware Graph Planning, BGP). Bae, Hwang, Choi, Kim, Han. arXiv comment "Accepted to NeurIPS 2026".**
- Link: [arXiv 2610.40130](https://arxiv.org/abs/2610.40130).
- Claim and method (abstract paraphrase): in stochastic long-horizon settings agents overcommit to "path mirages", dataset paths that look successful only through stochasticity; BGP represents high-variability points as graph nodes and uses segmented learning on goal-conditioned edges to avoid unreliable branches; "substantial gains over prior methods on diverse OGBench tasks" — [arXiv abs](https://arxiv.org/abs/2610.40130). A search snippet describes "uncertainty-guided landmark construction" and a two-phase graph with a shared landmark set and distinct edge sets — [search result summary](https://arxiv.org/html/2610.40130); I did not read the tables, so no numbers are quoted.
- Relation: CITE as concurrent graph-planning work; the only one that picks landmarks by uncertainty rather than by cover or clustering.

**Paper card (venue marked ICLR 2025 workshop): Navigation with QPHIL: Quantizing Planner for Hierarchical Implicit Q-Learning. Canesse et al.**
- Links: [arXiv 2411.07760](https://arxiv.org/abs/2411.07760v1); [ICLR 2025 workshop listing](https://iclr.cc/virtual/2025/32496); [mlanthology ICLR-W 2025](https://mlanthology.org/iclrw/2025/canesse2025iclrw-navigation).
- Relation: workshop only; cite if a discrete-token planner over HIQL is discussed. Not read in detail.

### Inferences
- Across GAS, TTGS and ALPS the node-building recipe is always "pick representatives in some space, connect pairs within a temporal radius or by observed transitions, run Dijkstra". None uses a greedy cover with a data-set radius in a shared channel, and none has a merge step, so our contribution sits in the merge and the body-agnostic channel, not in the planner.
- TTGS's finding that random 4000-state node sets match clustering suggests node selection is not where gains come from; edge reliability (soft penalty, TE filter) is.
- All three are evaluated with one body per dataset. No ICML paper in this set reports transfer of a graph between agents with different embodiments.

### Gaps
- GAS's PMLR PDF was not read; numbers come from the arXiv HTML (v3, July 2025), which the arXiv page says is the ICML version.
- BGP tables not read; its landmark selection details are from a search snippet only.
- QPHIL was not read beyond the venue check.
- I could not confirm TTGS or ALPS on proceedings.mlr.press (ICML 2026 volume page not located in this pass); the icml.cc poster page and the arXiv acceptance comments are the evidence.

## Key question 2: Which papers propose abstract or latent world models used for subgoal planning with a goal-conditioned low-level policy?

### Takeaway
ICML 2025-2026 work on this is dominated by learned-latent subgoal representations inside HIQL-style hierarchies (LAVL, CoGHP, CTA, HSVL, OTA, SAW) rather than explicit abstract world models; the only explicit latent world model used for subgoal planning at ICML is ALPS (above), and UHM is a non-goal-conditioned horizon model. The "shared abstract graph as a world model" framing therefore has no direct ICML precedent, but every hierarchical paper above is a possible low-level policy or comparison for us.

### Cited Findings

**Paper card: Latent Representation Alignment for Offline GCRL (LAVL). Kang, Kim, Oh. ICML 2026 (arXiv comment "Accepted in ICML 2026"; code repo titled "ICML'26").**
- Links: [arXiv 2605.25740](https://arxiv.org/abs/2605.25740); [arXiv HTML](https://arxiv.org/html/2605.25740); [GitHub oh-lab/LAVL](https://github.com/oh-lab/LAVL).
- Claim as stated: "LAVL consistently outperforms existing offline GCRL methods, achieving the highest performance on 20 out of 22 datasets" — [arXiv HTML](https://arxiv.org/html/2605.25740).
- Method: value V(s,g) = -||phi_S(s) - phi_G(phi(g))||_2 with separate (asymmetric) state and goal encoders, 64-d latent, trained with an expectile IVL loss plus a finite-difference continuity regularizer; keeps HIQL's two-level structure (high-level policy outputs a subgoal representation w = phi(g), low-level policy pi(a|s,w)), both via AWR; a single unitary value function; no graph and no explicit subgoal states — [arXiv HTML](https://arxiv.org/html/2605.25740).
- Abstraction: learned latent (asymmetric embedding); hierarchy; no graph.
- Headline numbers (Table 1, 8 seeds; LAVL last; CGCIVL and OTA reproduced by the authors): antmaze-medium-navigate 97 ± 1 (HIQL 96 ± 1, OTA 96 ± 1); antmaze-large-navigate 93 ± 1 (HIQL 91 ± 2, OTA 92 ± 1, CGCIVL 90 ± 1); antmaze-giant-navigate 85 ± 2 (OTA 77 ± 4); antmaze-large-stitch 92 ± 1; antmaze-giant-stitch 82 ± 2 (OTA 37 ± 6); humanoidmaze-giant-navigate 83 ± 2 (OTA 92 ± 1); cube-single-play 83 ± 4 (GCIQL 68 ± 6, HIQL 15 ± 3, CGCIVL 23 ± 4, OTA 9 ± 1); cube-double-play 42 ± 8 (GCIQL 40 ± 5); scene-play 88 ± 4 (GCIQL 51 ± 4, HIQL 38 ± 3, CGCIVL 56 ± 16, OTA 30 ± 4) — [arXiv HTML](https://arxiv.org/html/2605.25740).
- Protocol: 8 seeds; five goals; each goal 50 times at 800K, 900K and 1M steps, 750 evaluations per dataset; 1M gradient steps; notes that Eik-HIQL reports best-during-training scores, a different protocol — [arXiv HTML](https://arxiv.org/html/2605.25740).
- Limitations stated: "policy extraction for long-horizon tasks with high-dimensional action spaces remains challenging"; extension to real robots open; cube-double 42 ± 8 and cube-triple 11 ± 2 not framed as a limitation — [arXiv HTML](https://arxiv.org/html/2605.25740).
- Relation: MUST CITE; strongest current HIQL-family number on scene-play and the natural "improved low-level policy" to plug under our graph. Differs: no graph, single agent.

**Paper card: Chain-of-Goals Hierarchical Policy for Long-Horizon Offline GCRL (CoGHP). Choi, Lee, Seo. ICML 2026 (arXiv listing marked ICML 2026 accepted per search summary; HTML v2 keyword line "ICML" only; earlier OpenReview ICLR 2026 submission exists). Confirm on icml.cc before citing as ICML.**
- Links: [arXiv 2602.03389](https://arxiv.org/abs/2602.03389); [arXiv HTML v2](https://arxiv.org/html/2602.03389v2); [OpenReview ePycZoAvYQ](https://openreview.net/forum?id=ePycZoAvYQ).
- Claim as stated: "CoGHP consistently outperforms strong offline baselines, demonstrating improved performance on long-horizon tasks" — [arXiv HTML v2](https://arxiv.org/html/2602.03389v2).
- Method: one MLP-Mixer network with a causal token mixer autoregressively emits latent subgoals (encoded future states) from farthest to nearest and then a primitive action; trained with HIQL-style shared IQL value and advantage weighting; no graph or planner — [arXiv HTML v2](https://arxiv.org/html/2602.03389v2).
- Headline numbers (Table 1, 8 seeds; columns GCBC, GCIVL, GCIQL, QRL, CRL, HIQL, OTA, SAW, CoGHP): antmaze-medium-navigate 97 ± 2; antmaze-large-navigate 90 ± 3 (HIQL 91 ± 2, OTA 92 ± 1); antmaze-giant-navigate 78 ± 8; scene-play 78 ± 7 (SAW 63 ± 6, OTA 20 ± 4, HIQL 38 ± 3); cube-single-noisy 97 ± 3 (GCIQL 99 ± 1); cube-double-noisy 54 ± 5. Cube-single-play not in the visible table — [arXiv HTML v2](https://arxiv.org/html/2602.03389v2).
- On goal-space type: "In navigation environments, intermediate subgoals play an important role" but "excessive hierarchical decomposition can interfere with the precise control required for manipulation tasks" — [arXiv HTML v2](https://arxiv.org/html/2602.03389v2).
- Relation: CITE; competitor on scene-play; differs (no graph, single agent).

**Paper card: Compositional Transduction with Latent Analogies for Offline GCRL (CTA). Kim, Kim, Hong, Oh. ICML 2026 (arXiv comment "ICML 2026"; SNU RLLAB news and GitHub state ICML 2026).**
- Links: [arXiv 2605.20609](https://arxiv.org/abs/2605.20609); [arXiv HTML](https://arxiv.org/html/2605.20609); [GitHub rllab-snu/CTA](https://github.com/rllab-snu/CTA); [RLLAB news](https://rllab.snu.ac.kr/news/two-papers-from-rllab-are-accepted-to-icml-2026).
- Claim as stated: CTA is "substantially outperforming prior methods that do not perform analogy transduction" on OGBench manipulation — [arXiv HTML](https://arxiv.org/html/2605.20609).
- Method: the "analogy" between s and g is the temporal-distance difference field alpha(s,g)(x) = d*(x,g) - d*(x,s), approximated by a dual analogy phi(g) - phi(s) from temporal-distance factors; a high-level policy proposes the next k-step analogy and a low-level policy realises it; policies and value use bilinear transduction with the current state as anchor; hierarchical, no graph — [arXiv HTML](https://arxiv.org/html/2605.20609).
- Abstraction: latent "analogy" (relative displacement in a temporal-distance embedding) as subgoal. This is the closest ICML analogue to our relative subgoal.
- Headline numbers (8 seeds; column order GCBC, QRL, CRL, GCIVL, GCIQL, HIQL, CRL-dual, GCIVL-dual, GCIQL-dual, HIQL-dual, HIQL-dual+alpha, CTA): scene-play 5, 5, 19, 42, 51, 38, 44 ± 5, 72 ± 6, 53 ± 3, 87 ± 4, 80 ± 5, CTA 90 ± 4; cube-single-play 6, 5, 19, 53, 68, 15, 60 ± 1, 89 ± 3, 87 ± 2, 69 ± 3, 74 ± 4, CTA 86 ± 3; cube-double-play 1, 1, 10, 36, 40, 6, 24 ± 5, 60 ± 4, 40 ± 5, 38 ± 8, 30 ± 3, CTA 50 ± 5 — [arXiv HTML](https://arxiv.org/html/2605.20609). ("dual" = baselines on dual goal representations of Park, Mann, Levine, ICLR 2026.)
- Limitations stated: benefit requires separable endogenous and exogenous components and diverse combinations; "gains may be smaller where there is little exogenous variation, such as in mazes"; theory-surrogate gap so context invariance not guaranteed — [arXiv HTML](https://arxiv.org/html/2605.20609).
- Relation: MUST CITE for cube and scene; it holds the best read scene-play number (90 ± 4). Differs: no graph, no merging, single agent, manipulation only.

**Paper card: SVL: Goal-Conditioned RL as Survival Learning (SVL / HSVL). ICML 2026 poster 61425 (authors not captured; arXiv HTML has no author block in my read).**
- Links: [icml.cc poster 61425](https://icml.cc/virtual/2026/poster/61425); [arXiv 2604.17551](https://arxiv.org/html/2604.17551).
- Claim as stated (abstract, shortened): SVL with hierarchical actors "matches or surpasses strong hierarchical TD and Monte Carlo baselines" — [arXiv HTML](https://arxiv.org/html/2604.17551).
- Method: models the hazard of reaching the goal by maximum likelihood on event and right-censored trajectories, recovers V as a discounted sum of survival probabilities (no TD bootstrapping); HSVL adds a HIQL-style high-level policy proposing subgoals every k steps; no graph — [arXiv HTML](https://arxiv.org/html/2604.17551).
- Headline numbers (4 seeds; HSVL last): antmaze-medium-navigate 96 ± 1; antmaze-large-navigate 92 ± 1 (HIQL 91 ± 2); antmaze-giant-navigate 74 ± 1; antmaze-large-stitch 31 ± 2 (HIQL 67 ± 5); humanoidmaze-giant-navigate 81 ± 1; cube-single-play 14 ± 2 (GCIQL 68 ± 6). No scene-play row — [arXiv HTML](https://arxiv.org/html/2604.17551).
- Relation: CITE as ICML 2026 hierarchical baseline; differs. Its weak stitch and cube numbers are useful evidence that value-side fixes alone do not solve stitching.

**Paper card: Offline RL with Universal Horizon Models (UHM). Chung, Lee, Oh. ICML 2026 poster 65156.**
- Link: [icml.cc poster 65156](https://icml.cc/virtual/2026/poster/65156); [arXiv 2605.15603](https://arxiv.org/pdf/2605.15603).
- Claim and method (poster page paraphrase): generalizes geometric horizon models to "directly predict future states under arbitrary horizons" and learns values with a winsorized horizon distribution; "outperforms competitive baselines" on 100 OGBench tasks, with gains on suboptimal data and long horizons; the OGBench single-task (reward) variants are used — [icml.cc](https://icml.cc/virtual/2026/poster/65156).
- Relation: DIFFERS (model-based, reward-maximizing, not goal-conditioned, not planning over abstractions). Cite only in a world-model paragraph.

**Paper card: Conservative Offline Goal-Conditioned Implicit V-Learning (CGCIVL). Ke, Lin, Liu, He, Yu. ICML 2025 (PMLR v267, ke25a).**
- Links: [PMLR page](https://proceedings.mlr.press/v267/ke25a.html); [icml.cc poster](https://icml.cc/virtual/2025/poster/46406); [OpenReview 5ryn8tYWHL](https://openreview.net/forum?id=5ryn8tYWHL).
- Claim as stated (abstract): "Evaluations on OGBench ... demonstrate that CGCIVL consistently surpasses state-of-the-art methods across diverse tasks" — [PMLR PDF text](https://raw.githubusercontent.com/mlresearch/v267/main/assets/ke25a/ke25a.pdf).
- Method: cross-trajectory state-goal pairs with no dataset path ("unconnected") get overestimated values under TD; CGCIVL adds a penalty term that pushes down values of unconnected pairs and uses a quasimetric model (Interval Quasimetric Embeddings) for connected pairs; flat value learning, no hierarchy or graph — [PMLR PDF text](https://raw.githubusercontent.com/mlresearch/v267/main/assets/ke25a/ke25a.pdf).
- Headline numbers (Table 1, 8 seeds, five goals; columns GCBC, GCIVL, GCIQL, QRL, CRL, HIQL, CGCIVL): pointmaze-medium-navigate 9, 63, 53, 82, 29, 79 ± 15, 87 ± 4; pointmaze-large-navigate 29, 45, 34, 86, 39, 58 ± 15, 92 ± 4; antmaze-medium-navigate 29, 72, 71, 88, 95, 96 ± 1, 95 ± 1; antmaze-large-navigate 24, 16, 34, 75, 83, 91 ± 2, 91 ± 2; antmaze-giant-navigate 0, 0, 0, 16, 16, 65 ± 5, 73 ± 5; antmaze-large-stitch 3, 18, 7, 18, 11, 67 ± 5, 79 ± 3; antmaze-giant-stitch 0, 0, 0, 0, 0, 25 ± 7, 36 ± 7; humanoidmaze-giant-navigate 0, 0, 0, 1, 3, 24 ± 7, 29 ± 9; cube-single-play 6, 53, 68, 5, 19, 15 ± 3, 84 ± 4; cube-double-play 1, 36, 40, 1, 10, 6 ± 2, 46 ± 4; scene-play 5, 42, 51, 5, 19, 38 ± 3, 77 ± 5; puzzle-3x3-play 2, 6, 95, 1, 3, 12, 13 ± 3 — [PMLR PDF text](https://raw.githubusercontent.com/mlresearch/v267/main/assets/ke25a/ke25a.pdf). Note: their HIQL antmaze-giant-stitch (25 ± 7) and humanoidmaze-giant-navigate (24 ± 7) differ from OGBench's 2 ± 2 and 12 ± 4; antmaze-giant-stitch was trained 2M steps per their appendix.
- Relation: MUST CITE (ICML 2025 OGBench SOTA claim, strong cube and scene). Differs: flat, no graph, single agent. LAVL's reproduction gives CGCIVL much lower cube-single (23 ± 4) and scene (56 ± 16) than the original (84 ± 4, 77 ± 5); flag this discrepancy if we quote either.

**Paper card: Flow Q-Learning (FQL). Park, Li, Levine. ICML 2025 (PMLR v267, park25f).**
- Links: [PMLR page](https://proceedings.mlr.press/v267/park25f.html); [icml.cc poster](https://icml.cc/virtual/2025/poster/45637); [arXiv 2502.02538](https://arxiv.org/abs/2502.02538v1).
- Claim and method (search summary): trains a BC flow policy and distils a one-step policy that maximizes Q; evaluated on "73 diverse state- and pixel-based tasks across the recently proposed OGBench and standard D4RL benchmarks" (OGBench single-task reward variants) — [PMLR page](https://proceedings.mlr.press/v267/park25f.html).
- Relation: DIFFERS (not goal-conditioned, no planning). Cite only as evidence that ICML accepts OGBench-only empirical papers.

**Paper card: Goal-Oriented Skill Abstraction for Offline Multi-Task RL (GO-Skill). He et al. ICML 2025 (PMLR v267 he25l, pp. 22566-22579).**
- Link: [PMLR page](https://proceedings.mlr.press/v267/he25l.html).
- Method: vector-quantized discrete skill library extracted goal-oriented from mixed multi-task offline data, a skill enhancement phase, and a high-level controller selecting skills; MetaWorld only — [PMLR page](https://proceedings.mlr.press/v267/he25l.html).
- Relation: DIFFERS (skill library, MetaWorld, no graph, no OGBench). Cite in a "shared abstractions across tasks" sentence if needed.

**Paper card: Improving the Continuity of Goal-Achievement Ability via Policy Self-Regularization for GCRL. Gong et al. ICML 2025 (PMLR v267 gong25g).**
- Link: [PMLR page](https://proceedings.mlr.press/v267/gong25g.html).
- Method: margin-based policy self-regularization keeping policy differences between adjacent goals near a minimal threshold, on GC-SAC, HER, GC-PPO; robotic arm and fixed-wing tasks; no subgoals, no graph, no OGBench — [PMLR page](https://proceedings.mlr.press/v267/gong25g.html).
- Relation: DIFFERS.

**Paper card: Goal-Conditioned Agents that Learn Everything All at Once (LEO). Matthews, Jackson, Beukman, Foster, Letcher, Fujimoto, Colas, Foerster. ICML 2026 poster 61317.**
- Links: [icml.cc poster 61317](https://icml.cc/virtual/2026/poster/61317); [OpenReview rQxW0hnXYh](https://openreview.net/forum?id=rQxW0hnXYh).
- Method: outputs values and actions for all goals in one network pass, a 250x speed-up over all-goals relabelling; Craftax and continuous control; no OGBench, no hierarchy, no graph — [icml.cc](https://icml.cc/virtual/2026/poster/61317).
- Relation: DIFFERS.

**Paper card (ICML 2026 workshop spotlight, not main conference): Abstraction for Offline Goal-Conditioned RL. Wibault, Goldie, León Villares, Osborne, Foerster. Workshop "Decision-Making from Offline Datasets to Online Adaptation", 11 July 2026.**
- Links: [icml.cc 69046](https://icml.cc/virtual/2026/69046); [OpenReview V882RePPcj](https://openreview.net/forum?id=V882RePPcj).
- Claim: hierarchy enables "absolute abstraction", not only temporal abstraction; introduces "relativised options" and distinct representations per level to reuse experience across similar regions; two simple algorithms; no OGBench named — [icml.cc](https://icml.cc/virtual/2026/69046).
- Relation: CITE (workshop) as the nearest statement of our "relative subgoal in a body-agnostic frame" idea.

**Non-ICML central cards (venue marked).**
- OTA (Ahn, Choi, Han, Moon), NeurIPS 2025 poster 116719: replaces HIQL's high-level value update with an n-step option-aware update to contract the effective horizon; claim "our approach contracts the effective horizon length, enabling better advantage estimates even in long-horizon regimes"; 8 seeds, 5 goals, 50 rollouts at 800K/900K/1M; antmaze-large-navigate 92 ± 1, antmaze-giant-navigate 77 ± 4, antmaze-giant-stitch 37 ± 6, humanoidmaze-giant-navigate 92 ± 1; no state-based cube row; scene-play appears only in a play-dataset table (HIQL 50 ± 5, OTA 56 ± 5) — [NeurIPS page](https://neurips.cc/virtual/2025/poster/116719); [arXiv HTML v2](https://arxiv.org/html/2505.12737v2). LAVL's reproduction puts OTA at cube-single 9 ± 1 and scene 30 ± 4 — [LAVL HTML](https://arxiv.org/html/2605.25740). MUST COMPARE as the strongest HIQL-family maze baseline.
- SAW (Zhou, Kao), NeurIPS 2025: flat policy bootstrapped on advantage-weighted in-trajectory subgoals, no subgoal generator; claim "our method matches or surpasses state-of-the-art offline GCRL algorithms"; antmaze-large-navigate 90 ± 3, antmaze-giant-navigate 73 ± 4, humanoidmaze-giant-navigate 35 ± 4, scene-play 63 ± 6, cube-single-play 72 ± 5 (different value hyperparameters), cube-double 40 ± 7; limitation: "subgoal-generating methods may do better on datasets requiring heavy stitching" — [arXiv HTML v3](https://arxiv.org/html/2505.14975v3); venue from search ([project/arXiv](https://arxiv.org/pdf/2505.14975v3)).
- CompDiffuser (Luo, Mishra, Du, Xu), NeurIPS 2025 poster 117705: bidirectional diffusion over overlapping trajectory chunks composed at test time for stitching; OGBench use not confirmed by me — [NeurIPS page](https://nips.cc/virtual/2025/poster/117705); [arXiv 2503.05153](https://arxiv.org/abs/2503.05153v2).
- Horizon Reduction Makes RL Scalable / SHARSA (Park et al.), NeurIPS 2025 poster 116623: horizon is "the main cause behind the poor scaling of offline RL"; billion-transition OGBench datasets — [NeurIPS page](https://neurips.cc/virtual/2025/poster/116623); [arXiv 2506.04168](https://arxiv.org/abs/2506.04168?context=cs).
- Eik-HiQRL (Giammarino, Qureshi), ICLR 2026 poster 10011452: Eikonal-PDE continuous-time QRL plus a hierarchical decomposition; "state-of-the-art performance in offline goal-conditioned navigation" and QRL gains in manipulation — [iclr.cc](https://iclr.cc/virtual/2026/poster/10011452); [arXiv 2512.12046](https://arxiv.org/html/2512.12046v2). LAVL notes it reports best-during-training scores — [LAVL HTML](https://arxiv.org/html/2605.25740).
- Dual Goal Representations (Park, Mann, Levine), ICLR 2026: a state is represented by its temporal distances to all other states; improves goal reaching across 20 OGBench tasks — [arXiv 2510.06714](https://arxiv.org/abs/2510.06714). CTA's table shows HIQL-dual at scene-play 87 ± 4 and GCIVL-dual at cube-single 89 ± 3 — [CTA HTML](https://arxiv.org/html/2605.20609).
- Multistep Quasimetric Learning (Zheng, Myers, Eysenbach, Levine), ICLR 2026: quasimetric distance from multistep Monte Carlo returns; long-horizon tasks up to 4000 steps; real-robot stitching — [arXiv 2511.07730](https://arxiv.org/abs/2511.07730).

### Inferences
- The field's ICML trajectory from 2025 to 2026 moved from fixing the value function (CGCIVL) to fixing the subgoal representation (LAVL, CTA, CoGHP) and to training-free graph wrappers (TTGS). A merged cross-agent graph is orthogonal to all three and can sit on top of any of them.
- CTA's "analogy" phi(g) - phi(s) and Wibault's "relativised options" are the two nearest ICML statements of a relative, frame-free subgoal; we should cite both when defining the relative subgoal handed to the low-level policy.
- Every hierarchical paper keeps HIQL's structure; our choice of HIQL as the low level is standard and defensible.

### Gaps
- Author list for SVL/HSVL was not captured from the arXiv HTML; take it from the icml.cc poster page before citing.
- CoGHP's ICML 2026 acceptance rests on a search summary of the arXiv listing; the HTML I read shows only an "ICML" keyword line.
- UHM and FQL numbers not recorded (single-task setting, out of scope).

## Key question 3: What are the current best offline GCRL numbers on OGBench antmaze-medium-navigate, antmaze-large-navigate, scene-play and cube-single-play, and from which papers?

### Takeaway
Antmaze-medium-navigate is saturated at 96-97 by many methods; antmaze-large-navigate tops out at 93 (GAS 93.2 ± 0.5 normalized return; LAVL 93 ± 1; ALPS 93 ± 5) against HIQL 91 ± 2, so the headroom for us on these two tasks is 2-6 points and the stitch and giant variants are where graph methods separate. On scene-play the best read numbers are CTA 90 ± 4 and LAVL 88 ± 4 (ICML 2026) versus HIQL 38 ± 3; on cube-single-play the best read are GCIVL on dual goal representations 89 ± 3, CTA 86 ± 3, CGCIVL 84 ± 4 and LAVL 83 ± 4 versus GCIQL 68 ± 6 and HIQL 15 ± 3.

### Cited Findings
- OGBench reference rows (GCBC, GCIVL, GCIQL, QRL, CRL, HIQL; 8 seeds): antmaze-medium-navigate 29 ± 4, 72 ± 8, 71 ± 4, 88 ± 3, 95 ± 1, 96 ± 1; antmaze-large-navigate 24 ± 2, 16 ± 5, 34 ± 4, 75 ± 6, 83 ± 4, 91 ± 2; antmaze-giant-navigate 0, 0, 0, 14 ± 3, 16 ± 3, 65 ± 5; antmaze-large-stitch 3 ± 3, 18 ± 2, 7 ± 2, 18 ± 2, 11 ± 2, 67 ± 5; pointmaze-medium-navigate 99 ± 6 (GCBC), 63 ± 6, 53 ± 8, 82 ± 5, 29 ± 7, 79 ± 5; pointmaze-large-navigate 29 ± 6, 45 ± 5, 34 ± 3, 86 ± 9, 39 ± 7, 58 ± 5; scene-play 5 ± 1, 42 ± 4, 51 ± 4, 5 ± 1, 19 ± 2, 38 ± 3; cube-single-play 6 ± 2, 53 ± 4, 68 ± 6, 5 ± 1, 19 ± 2, 15 ± 3; cube-double-play 1 ± 1, 36 ± 3, 40 ± 5, 1 ± 0, 10 ± 2, 6 ± 2 — [OGBench arXiv HTML](https://arxiv.org/html/2410.20092); [ICLR 2025 PDF](https://proceedings.iclr.cc/paper_files/paper/2025/file/ecd92623ac899357312aaa8915853699-Paper-Conference.pdf). Note CGCIVL's PDF lists pointmaze-medium-navigate GCBC as 9 ± 6 while the OGBench HTML read returned 99 ± 6; one of the two reads is a digit error, check the OGBench PDF before quoting GCBC on pointmaze — [CGCIVL PDF text](https://raw.githubusercontent.com/mlresearch/v267/main/assets/ke25a/ke25a.pdf).

Antmaze-medium-navigate (best read):
- LAVL 97 ± 1 (ICML 2026) — [LAVL](https://arxiv.org/html/2605.25740); ALPS 97 ± 2 (ICML 2026) — [ALPS](https://arxiv.org/html/2602.05031); CoGHP 97 ± 2 — [CoGHP](https://arxiv.org/html/2602.03389v2); SAW 97 ± 1 (NeurIPS 2025) — [SAW](https://arxiv.org/html/2505.14975v3); GAS 96.3 ± 1.3 normalized return (ICML 2025) — [GAS](https://arxiv.org/html/2506.07744); OTA 96 ± 1, HSVL 96 ± 1, HIQL 96 ± 1, CGCIVL 95 ± 1.

Antmaze-large-navigate (best read):
- GAS 93.2 ± 0.5 (normalized return, 4 seeds) — [GAS](https://arxiv.org/html/2506.07744); LAVL 93 ± 1 — [LAVL](https://arxiv.org/html/2605.25740); ALPS 93 ± 5 — [ALPS](https://arxiv.org/html/2602.05031); TTGS+HIQL 92.3 ± 2.3 — [TTGS](https://arxiv.org/html/2510.07257v2); OTA 92 ± 1 — [OTA](https://arxiv.org/html/2505.12737v2); HSVL 92 ± 1 — [SVL](https://arxiv.org/html/2604.17551); HIQL 91 ± 2, CGCIVL 91 ± 2, SAW 90 ± 3, CoGHP 90 ± 3.

Scene-play (best read):
- CTA 90 ± 4 (ICML 2026) — [CTA](https://arxiv.org/html/2605.20609); LAVL 88 ± 4 (ICML 2026) — [LAVL](https://arxiv.org/html/2605.25740); HIQL on dual goal representations 87 ± 4 (reported in CTA) — [CTA](https://arxiv.org/html/2605.20609); CoGHP 78 ± 7 — [CoGHP](https://arxiv.org/html/2602.03389v2); CGCIVL 77 ± 5 original (ICML 2025) but 56 ± 16 when reproduced by LAVL — [CGCIVL PDF text](https://raw.githubusercontent.com/mlresearch/v267/main/assets/ke25a/ke25a.pdf), [LAVL](https://arxiv.org/html/2605.25740); GAS 73.6 ± 8.0 normalized return — [GAS](https://arxiv.org/html/2506.07744); SAW 63 ± 6; TTGS+GCIQL 52 ± 4; GCIQL 51 ± 4; HIQL 38 ± 3; ALPS 26 ± 3 — [ALPS](https://arxiv.org/html/2602.05031).

Cube-single-play (best read):
- GCIVL on dual goal representations 89 ± 3 and GCIQL-dual 87 ± 2 (reported in CTA) — [CTA](https://arxiv.org/html/2605.20609); CTA 86 ± 3 — same; CGCIVL 84 ± 4 original (ICML 2025), 23 ± 4 as reproduced by LAVL — [CGCIVL PDF text](https://raw.githubusercontent.com/mlresearch/v267/main/assets/ke25a/ke25a.pdf), [LAVL](https://arxiv.org/html/2605.25740); LAVL 83 ± 4 — [LAVL](https://arxiv.org/html/2605.25740); RISoff 81 ± 6 and SAW 72 ± 5 (different value hyperparameters) — [SAW](https://arxiv.org/html/2505.14975v3); GCIQL 68 ± 6; ALPS 68 ± 6 — [ALPS](https://arxiv.org/html/2602.05031); HIQL 15 ± 3; HSVL 14 ± 2; OTA 9 ± 1 (LAVL reproduction).

Stitch and giant variants where graph methods separate:
- antmaze-large-stitch: GAS 96.3 ± 0.9 (normalized), ALPS 95 ± 2, LAVL 92 ± 1, TTGS+HIQL 90.8 ± 2.3, OTA 84 ± 3, CGCIVL 79 ± 3, HIQL 67 ± 5, HSVL 31 ± 2 — sources as above.
- antmaze-giant-stitch: GAS 88.3 ± 3.6 (normalized), LAVL 82 ± 2, TTGS+HIQL 78.6 ± 13.4, OTA 37 ± 6, CGCIVL 36 ± 7, HIQL 2 ± 2 (OGBench) or 25 ± 7 (CGCIVL's reproduction) — sources as above.

### Inferences
- On navigate tasks the gap between HIQL and the best 2026 method is within about 2 points at medium and large; a federated method should not be sold on these numbers. The stitch tasks, where one agent's data does not connect start to goal, are the natural stage for a merged graph, and the published single-agent graph methods already reach 90+ there, so the comparison must be against GAS/TTGS-style single-agent graphs built on each agent's own data, not against HIQL alone.
- For cube and scene the strong results come from goal representation changes (dual goal representations, LAVL's latent, CTA's analogy), not from graphs; TTGS and ALPS gain little or lose on these tasks.

### Gaps
- No ICML 2026 proceedings volume page was located, so "ICML 2026" rests on icml.cc poster pages and arXiv acceptance comments.
- GAS reports normalized return rather than success rate, so its scene-play and antmaze numbers are not strictly comparable to the success-rate tables.
- CGCIVL's original versus LAVL-reproduced cube and scene numbers differ by a factor of 1.4 to 3.6; cause unknown (possibly hyperparameters or the 2M-step runs).

## Key question 4: What limitations do these papers report for configuration-like (object state) goal spaces versus position-like ones?

### Takeaway
The graph planners say so directly: TTGS reports 0-2 point gains on manipulation because "evaluation goals lie outside the data manifold", and ALPS attributes its multi-cube collapse to a global representation over a growing joint object state. The hierarchy papers add that extra subgoal decomposition "can interfere with the precise control required for manipulation" (CoGHP) and that HIQL's state-based manipulation weakness is "related to subgoal representations" (OGBench). The published fix for object goals is a better goal embedding (dual goal representations, LAVL, CTA), not a better graph.

### Cited Findings
- TTGS: "On manipulation tasks, evaluation goals lie outside the data manifold, so gains are small (0-2 points)"; TTGS then falls back to base-policy behaviour; it helps only when the dataset covers intermediate states — [TTGS HTML v2](https://arxiv.org/html/2510.07257v2).
- ALPS: performance drops on multi-cube variants, attributed to the global Laplacian representation and growing joint state dimension; factorized representations suggested; cube-double 2 ± 1; not best on scene-play where GCIQL leads — [ALPS HTML](https://arxiv.org/html/2602.05031).
- OGBench: HIQL "struggles much more with state-based observations than pixel-based observations on manipulation tasks" and the authors suspect this "is related to subgoal representations"; for pixels the difficulty is "learning low-dimensional subgoal representations from states of high intrinsic dimensionality"; goals are full states by default, with oracle variants using the agent x-y in mazes — [OGBench HTML](https://arxiv.org/html/2410.20092).
- CoGHP: "excessive hierarchical decomposition can interfere with the precise control required for manipulation tasks"; future work is "adaptive mechanisms that adjust the number of subgoals based on task complexity" — [CoGHP HTML v2](https://arxiv.org/html/2602.03389v2).
- CTA: gains depend on separable endogenous and exogenous components and diverse combinations; "gains may be smaller where there is little exogenous variation, such as in mazes" (the mirror image: object tasks have context variation that position tasks lack) — [CTA HTML](https://arxiv.org/html/2605.20609).
- GAS: does not evaluate cube; scene-play 73.6 ± 8.0 is sensitive to H_TD (70.7 to 73.6) which "varies across tasks" — [GAS HTML](https://arxiv.org/html/2506.07744).
- HSVL: cube-single-play 14 ± 2, worse than GCIQL 68 ± 6; authors concede HSVL "mostly" outperforms and not on every task — [SVL HTML](https://arxiv.org/html/2604.17551).
- SAW: "subgoal-generating methods may do better on datasets requiring heavy stitching"; cube-single required different value hyperparameters — [SAW HTML v3](https://arxiv.org/html/2505.14975v3).
- OTA: no state-based manipulation results; reproduced by LAVL at cube-single 9 ± 1 and scene 30 ± 4 — [OTA HTML v2](https://arxiv.org/html/2505.12737v2), [LAVL HTML](https://arxiv.org/html/2605.25740).
- LAVL: states that "policy extraction for long-horizon tasks with high-dimensional action spaces remains challenging"; cube-double 42 ± 8, cube-triple 11 ± 2 — [LAVL HTML](https://arxiv.org/html/2605.25740).

### Inferences
- For our cube-single-play and scene-play experiments the risk is explicit in the literature: a graph over object configuration helps only if evaluation goals lie on or near the covered configurations, and the radius-based cover in object space will be sparse. Reporting the cover's recall of evaluation goals would pre-empt the TTGS objection.
- The strongest published results on object goals come from representation changes; combining our merged graph with LAVL or dual goal representations as the low level is the obvious ablation a reviewer will ask for.

### Gaps
- No paper in this set gives a formal statement about configuration-like versus position-like goal spaces; all evidence is empirical remarks.
- BGP's manipulation results were not read.

## Experimental protocol standard and how main claims are phrased

### Takeaway
The de facto standard is the OGBench protocol: 8 seeds (4 for pixels), 1M gradient steps, 5 fixed state-goal pairs per task, 50 rollouts per goal, evaluated at the 800K, 900K and 1M checkpoints and averaged (750 episodes per seed per dataset), binary success in percent with std over seeds. No paper reports a noise control of the kind in our rules; reproduced baselines are marked with a dagger (LAVL). Claims are phrased as "consistently outperforms" or "matches or surpasses" on N of M datasets, with a stitching task singled out for the headline jump.

### Cited Findings
- OGBench: 8 seeds (4 pixel); five pre-defined state-goal pairs; multiple rollouts per goal with slightly randomized starts and goals; 1M gradient steps (500K pixel); for one comparison "averages the last three evaluation epochs" — [OGBench HTML](https://arxiv.org/html/2410.20092).
- LAVL: 8 seeds; each of 5 goals evaluated 50 times at 800K, 900K and 1M steps, 750 evaluations per dataset; appendix comparisons with 5 seeds; notes Eik-HIQL uses best-during-training, a different protocol — [LAVL HTML](https://arxiv.org/html/2605.25740).
- OTA: 8 seeds; 5 goals; 50 rollouts per goal; checkpoints 800K/900K/1M (visual 300K/400K/500K) — [OTA HTML v2](https://arxiv.org/html/2505.12737v2).
- ALPS: 8 seeds state, 4 pixel; 3 epochs x 5 goals x 50 rollouts = 750; Wilcoxon signed-rank with Holm-Bonferroni, p < 0.001 — [ALPS HTML](https://arxiv.org/html/2602.05031).
- TTGS: 8 seeds, 50 rollouts, base agents with public OGBench code and default hyperparameters; notes OGBench randomizes start and goal even with fixed task id and seed — [TTGS HTML v2](https://arxiv.org/html/2510.07257v2).
- GAS: 4 seeds; 5 goals, 50 rollouts per goal; normalized return, max 100 — [GAS HTML](https://arxiv.org/html/2506.07744).
- CGCIVL: "average binary success rate (%) across five test-time goals for each task, averaged over 8 seeds"; "entries within 95% of the best-performing value in each row are highlighted in bold"; antmaze-giant-stitch trained 2M steps — [CGCIVL PDF text](https://raw.githubusercontent.com/mlresearch/v267/main/assets/ke25a/ke25a.pdf).
- HSVL: 4 seeds — [SVL HTML](https://arxiv.org/html/2604.17551). CTA: 8 seeds main table, 4 for the out-of-combination study — [CTA HTML](https://arxiv.org/html/2605.20609). SAW: 8 seeds state, 4 pixel (the HTML renders as "88" and "44") — [SAW HTML v3](https://arxiv.org/html/2505.14975v3).
- Claim phrasings, verbatim: GAS "outperforms prior offline HRL methods across locomotion, navigation, and manipulation tasks" — [GAS](https://arxiv.org/abs/2506.07744); CGCIVL "consistently surpasses state-of-the-art methods across diverse tasks" — [CGCIVL PDF text](https://raw.githubusercontent.com/mlresearch/v267/main/assets/ke25a/ke25a.pdf); LAVL "achieving the highest performance on 20 out of 22 datasets" — [LAVL](https://arxiv.org/html/2605.25740); TTGS "existing GCRL policies can complete long-horizon tasks when combined with a lightweight, training-free planning wrapper" — [TTGS](https://arxiv.org/html/2510.07257v2); CTA "substantially outperforming prior methods that do not perform analogy transduction" — [CTA](https://arxiv.org/html/2605.20609); CoGHP "consistently outperforms strong offline baselines" — [CoGHP](https://arxiv.org/html/2602.03389v2); SAW "matches or surpasses state-of-the-art offline GCRL algorithms" — [SAW](https://arxiv.org/html/2505.14975v3); OTA "contracts the effective horizon length, enabling better advantage estimates even in long-horizon regimes" — [OTA](https://arxiv.org/html/2505.12737v2).
- Diagnostic critique of the protocol: "Beyond Success Rates" (Töpperwien, Mohan, Lindauer; arXiv 2602.05459, venue not listed) argues success-rate-only comparison hides hyperparameter sensitivity of GCIQL, GCIVL, QRL, CRL and recommends reporting attainable success together with the hyperparameter range that reaches it — [arXiv abs](https://arxiv.org/abs/2602.05459).

### Inferences
- To be comparable we should run 8 seeds, 5 goals, 50 rollouts, average over the 800K/900K/1M checkpoints, and report HIQL from the public OGBench code at default hyperparameters; GAS's 4 seeds and normalized return make it the one outlier to flag when quoting.
- Our noise control (no-join A against B) and per-agent worst-case reporting go beyond the field standard and should be presented as such.

### Gaps
- Rollouts per goal for OGBench itself were not confirmed from the OGBench text (50 is taken from the follow-up papers).
- Whether ICML 2026 papers were required to report compute or variance beyond std was not checked.
