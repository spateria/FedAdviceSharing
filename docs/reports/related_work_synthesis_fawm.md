# Related-work synthesis for FAWM (federated abstract world model)

Written 2026-12-18 from the six notes in `docs/research_notes/ICML related work for FAWM/` and sections 0 and 5 of `docs/PAPER_OUTLINE_fawm.md`. Every paper below appears in at least one note. Venue status is copied from the notes: "verified" means the note read an official page (PMLR, icml.cc, iclr.cc, neurips.cc, OpenReview with venue string, RLJ); "arXiv comment" means only the arXiv Comments line; "unverified" means no official page was read. Nothing here has been checked by a person (rule 5). The owner must check every citation before it goes into the paper (outline, section 5).

Terms used once. FL: federated learning. RL: reinforcement learning. GCRL: goal-conditioned RL. HRL: hierarchical RL. OGBench: the offline GCRL benchmark of Park et al. (ICLR 2025). HIQL: Hierarchical Implicit Q-Learning, the standard offline hierarchical baseline and our low-level controller. Channel: the coarse observation every agent reports in shared units (x-y in mazes, cube position in manipulation). Map: an agent's graph of channel nodes and observed transitions. Merge: the server's union of maps. Reliability rule: the server's test that drops a sender whose edges are unsupported by other senders.

Name clashes to watch. The "Author et al. (venue year)" style collides for: Xu et al. (ICML 2026) is both the offline federated deep RL paper (Meng Xu) and Fed-CAW (Jiegang Xu); Xue et al. is ASOR (Zhenghai Xue, ICML 2025), DMAWM (Di Xue, ICML 2026) and XHugWBC (Yufei Xue, ICML 2026); Wang et al. (ICML 2025) is both HIDI (V. H. Wang) and FedCDnv (Yunxia Wang); Choi et al. (ICML 2026) is CoGHP (J. Choi) and RECENT (S. Choi); Feng et al. is GWM (2025) and DivMorph (2026). The draft below adds the method name in each case. The bibliography must use distinct keys.

---

## 1. Draft related-work section (five paragraphs, about 830 words)

The target was 600 words. This draft is about 830 because it cites all 30 must-cite papers once. To reach 600 without losing a paragraph, cut in this order: the CGCIVL and LAVL sentence (P2), the GO-Skill mention (P3), the TrajWorld sentence (P4), the Chu and Stella clause (P1), the DMAWM sentence (P1), the DivMorph sentence (P4). Each cut paper then moves to the table only.

**Federated RL and knowledge sharing between agents.** Federated RL shares a Q-table, a policy or network weights instead of data. Woo et al. (ICML 2024) show that offline agents need only collective coverage of the optimal policy, the nearest earlier premise to our disjoint regions, but with Q-tables. Zhang et al. (ICML 2025) bound regret and communication rounds for federated Q-learning in identical MDPs. Xu et al. (ICML 2026, offline federated deep RL) weight uploaded client networks by Q-value and policy inconsistency; Chu and Stella (ICML 2026) weight Q-value consensus by uncertainty. The one multi-agent world model, DMAWM (Xue et al., ICML 2026), is trained centrally. SoHip (Yi et al., ICML 2026) shares memories instead of models between heterogeneous federated predictors. In all of these the agents have one body and the message is a parameter vector or a learned representation. FAWM shares an explicit graph over a physical channel, one to three kilobytes per agent, between agents whose bodies differ, and the server never sees a parameter or a transition.

**Graph and landmark planning in offline GCRL.** OGBench (Park et al., ICLR 2025) is the standard offline GCRL benchmark; HIQL-style hierarchies and OTA (Ahn et al., NeurIPS 2025) are its strongest maze baselines. Graph planners build nodes from the dataset and hand waypoints to a goal-conditioned policy: GAS (Baek et al., ICML 2025) clusters a learned temporal-distance latent, TTGS (Opryshko et al., ICML 2026) wraps a frozen policy with a value-weighted graph over dataset states, ALPS (Shehmar et al., ICML 2026) plans over centroids in a Laplacian latent, AQM (Kobanda et al., ICML 2026) builds a sparse cover and prunes edges whose observed traversal time exceeds a budget, and BGSS (Liang et al., ICML 2026) routes through spectral bottlenecks with a pluggable controller. CGCIVL (Ke et al., ICML 2025) and LAVL (Kang et al., ICML 2026) repair the value function instead. Each builds one graph from one dataset for one body. FAWM builds one small map per agent over a given channel so that maps from different bodies and disjoint regions can be merged; its edge check is the cross-sender version of AQM's single-agent pruning.

**Hierarchical RL and subgoal abstraction.** Position-subset subgoals are a convention inherited from HIRO; HIDI (Wang et al., ICML 2025) uses x-y subgoals with relative inputs in mazes. Most 2026 work learns the subgoal space: CoGHP (Choi et al., ICML 2026), Wurzberger et al. (ICML 2026) and GO-Skill (He et al., ICML 2025). Two results caution against learned latents: ASGR (Hyeon et al., ICML 2026) shows value-learned goal representations collapse distinctions the actor needs, and ALPS fragments when irrelevant object positions vary. Zhou and Kao (NeurIPS 2025) argue hierarchy is unnecessary within one agent. Horizon generalisation (Myers et al., ICLR 2025) names the property FAWM relies on: a controller acts the same toward a waypoint as toward the goal behind it. None of these merges abstractions across agents or tests a controller in unvisited regions. FAWM fixes the abstraction to a shared channel so that different agents' maps share a frame, and shows that a body-local controller executes merged edges in regions it never visited.

**Cross-embodiment transfer and world models.** Cross-embodiment work at ICML 2026 bridges bodies with a learned shared representation and shares data or parameters through it. LAC-WM (Huang et al., ICML 2026) conditions a world model on a shared latent action space and finds that explicit per-body actions give disjoint representations that worsen as bodies are added. DivMorph (Feng et al., ICML 2026) trains one controller for many morphologies. TrajWorld (Yin et al., ICML 2025) pools trajectories from 80 environments into one dynamics model. DexMachina (Mandi et al., ICML 2026) transfers an object trajectory to several robot hands, each with its own policy, the closest use of an explicit task-space interface. ASOR (Xue et al., ICML 2025) restricts cross-dynamics imitation to states reachable under every dynamics. FAWM uses the shared channel as a planning and communication substrate, not a data format: controllers stay private, nothing is pooled, the channel is an interpretable coordinate rather than a learned latent, and ASOR's accessibility condition is the one a merged node must satisfy.

**Robust aggregation.** Byzantine-robust aggregation tolerates f of n arbitrary clients with an error floor of order f/(n-f) times heterogeneity. Gaucher et al. (ICML 2025) pair a sufficient condition with an impossibility theorem; Yang et al. (ICML 2025) prove that tolerance costs accuracy when no client is faulty. Consistency-based detection scores clients by agreement with peers: SPMC (He et al., ICML 2025) by margin contribution, FedCDnv (Wang et al., ICML 2025) by keeping causal relations stable across clients, and Fed-CAW (Xu et al., ICML 2026) by cross-client credibility of causal edges. All operate on parameter vectors or on causal graphs with no faulty client, and judge the merged object by F1 or accuracy. FAWM's rule thresholds a per-sender violation rate on spatial edges, requires confirmation by a second sender, is tested against senders that invent edges, and is judged by planning success on the merged map.

---

## 2. Must-cite papers (30)

Venue column: "verified" plus the page type the note read. "arXiv comment" or "unverified" where the notes left it so. P1 to P5 are the five paragraphs above. Short names are the notes' names.

| # | Title (short name) | First author | Venue, year | Why cited | Para | Venue status in notes |
|---|---|---|---|---|---|---|
| 1 | Gap-Dependent Bounds for Federated Q-Learning | Haochen Zhang | ICML 2025 | The ICML 2025 federated RL paper; cost counted in rounds, identical MDPs, Q-tables shared | P1 | Verified (PMLR v267 zhang25dl) |
| 2 | Expected Returns and Policy Inconsistency-Aware Offline Federated Deep RL | Meng Xu | ICML 2026 | Only ICML 2026 main paper with "federated" and "RL" in the title; offline; defines the parameter-averaging baseline setup | P1 | Verified (PMLR v306 xu26e; icml.cc 63115) |
| 3 | Value Aggregation with Uncertainty in Online Decentralized MARL (AGC) | Ziyue Chu | ICML 2026 | Trust-weighted aggregation of Q-values; same instinct as the reliability rule, different object and signal | P1 | Verified (PMLR v306 chu26a) |
| 4 | Federated Offline RL: Collaborative Single-Policy Coverage Suffices (FedLCB-Q) | Jiin Woo | ICML 2024 | Nearest earlier premise: disjoint offline coverage suffices collectively; Q-tables not graphs | P1 | Verified (PMLR v235 woo24b) |
| 5 | Social Hippocampus Memory Learning (SoHip) | Liping Yi | ICML 2026 | ICML 2026 precedent for "share an abstraction, not parameters" among heterogeneous federated agents; prediction tasks, not robots | P1 | Verified (icml.cc poster 63764) |
| 6 | Learning Disentangled Multi-Agent World Model (DMAWM) | Di Xue | ICML 2026 | The ICML multi-agent world model; shared environment module, central training, no privacy | P1 | Verified (PMLR v306 xue26e) |
| 7 | OGBench | Seohong Park | ICLR 2025 | Benchmark, protocol (8 seeds, 5 goals, 50 rollouts), reference rows | P2 | Verified (ICLR proceedings PDF) |
| 8 | Graph-Assisted Stitching for Offline HRL (GAS) | Seungho Baek | ICML 2025 | Closest single-agent ancestor: dataset to graph to Dijkstra to goal-conditioned low level, relative latent direction | P2 | Verified (PMLR v267 baek25a) |
| 9 | Test-Time Graph Search for GCRL (TTGS) | Opryshko | ICML 2026 | Training-free graph wrapper around a frozen policy; the pattern FAWM lifts to several agents; candidate single-agent baseline | P2 | Verified (icml.cc poster 61785); PMLR page not located in notes |
| 10 | Laplacian Representations for Decision-Time Planning (ALPS) | Shehmar | ICML 2026 | Closest to the phrase "abstract world model for planning"; multi-cube fragmentation supports our shared-frame argument | P2, P3 | Verified (PMLR 306:110655-110681 shehmar26a per the communication note) |
| 11 | Adaptive Quasimetric Mapping (AQM) | Anthony Kobanda | ICML 2026 | Sparse topological cover plus edge pruning against observed traversal time; single-agent cousin of the cross-sender edge check | P2 | Verified (PMLR v306 kobanda26a) |
| 12 | Bottleneck-Guided Spectral Subgoals (BGSS) | H. Liang | ICML 2026 | Keypoint graph plus pluggable low-level controller; structurally closest single-dataset planner | P2 | Verified (icml.cc poster 61973); seeds and benchmarks not available |
| 13 | Option-aware Temporally Abstracted Value (OTA) | H. Ahn | NeurIPS 2025 | Strongest HIQL-family maze baseline; must compare | P2 | Verified (neurips.cc poster 116719) |
| 14 | Conservative Offline GC Implicit V-Learning (CGCIVL) | Ke | ICML 2025 | ICML 2025 OGBench state-of-the-art claim; strong cube and scene; numbers disputed by LAVL's reproduction | P2 | Verified (PMLR v267 ke25a) |
| 15 | Latent Representation Alignment for Offline GCRL (LAVL) | H. Kang | ICML 2026 | Strongest HIQL-family number on scene-play; natural improved low level under our map | P2 | Verified (icml.cc poster 61589; arXiv comment) |
| 16 | HRL with Uncertainty-Guided Diffusional Subgoals (HIDI) | V. H. Wang | ICML 2025 | ICML 2025 instance of our design: x-y subgoal subset, relative subgoal input in mazes | P3 | Verified (PMLR v267 wang25dh) |
| 17 | Chain-of-Goals Hierarchical Policy (CoGHP) | J. Choi | ICML 2026 | Strongest 2026 offline hierarchical baseline on our tasks; subgoal-count sensitivity | P3 | Verified (PMLR 306:20198-20219 choi26k; icml.cc 66315) |
| 18 | Hierarchical Goal Abstractions via Learned Subset Relations | Fabian Wurzberger | ICML 2026 | Argues for learned abstract goals; the direct contrast to our fixed channel | P3 | Verified (icml.cc poster 64108); no PDF found |
| 19 | Action-Sufficient Goal Representations (ASGR) | J. Hyeon | ICML 2026 | Value-learned latents collapse action-relevant distinctions; supports our "channel must be given" result | P3 | Verified (PMLR v306 hyeon26a) |
| 20 | Horizon Generalization in RL | Vivek Myers | ICLR 2025 | Planning invariance: the vocabulary for why a body-local controller composes over merged edges | P3 | Verified (ICLR proceedings) |
| 21 | Flattening Hierarchies with Policy Bootstrapping (SAW) | J. L. Zhou | NeurIPS 2025 | Argues hierarchy is unnecessary within one agent; our hierarchy earns its place across agents | P3 | arXiv and search only; not read on neurips.cc in either note |
| 22 | Goal-Oriented Skill Abstraction (GO-Skill) | Jinmin He | ICML 2025 | Abstraction on state deltas transfers across tasks; one body, one dataset | P3 | Verified (PMLR v267 he25l) |
| 23 | Cross-Embodiment Robot Foundation World Models with Latent Actions (LAC-WM) | Huang Huang | ICML 2026 | Closest to "shared world model across bodies"; explicit per-body actions are disjoint, a shared channel is needed; borrow the scaling-with-embodiments protocol | P4 | Verified (PMLR v306 huang26bv; icml.cc 63978) |
| 24 | Knowledge Diversion for Morphology Control (DivMorph) | Fu Feng | ICML 2026 | The "one controller for all bodies" alternative | P4 | Verified (PMLR v306 feng26n) |
| 25 | DexMachina: Functional Retargeting for Bimanual Dexterous Manipulation | Zhao Mandi | ICML 2026 | Object trajectory as the only thing transferred across hands, each with its own policy; closest to our object channel | P4 | Verified (PMLR v306 mandi26a) |
| 26 | Trajectory World Models for Heterogeneous Environments (TrajWorld) | Yin | ICML 2025 | Pooled-trajectory world model across bodies; the central-pooling version of our trajectory-sharing baseline | P4 | Verified (PMLR v267 yin25f) |
| 27 | Policy Regularization on Globally Accessible States (ASOR) | Zhenghai Xue | ICML 2025 | "Globally accessible states": the reachability condition a merged node must satisfy | P4 | Verified (icml.cc poster 45810, spotlight) |
| 28 | Unified Breakdown Analysis for Byzantine Robust Gossip | Renaud Gaucher | ICML 2025 | Template for a robustness claim: sufficient condition plus impossibility theorem; "drop what peers do not support" | P5 | Verified (PMLR v267 gaucher25a) |
| 29 | On the Tension between Byzantine Robustness and No-Attack Accuracy | Yi-Rui Yang | ICML 2025 | The clean-case cost a reviewer will ask for (our 0.94 to 0.96 against the clean union) | P5 | Verified (PMLR v267 yang25aa) |
| 30 | Credibility-Aware Weighting Federated Causal Discovery (Fed-CAW) | Jiegang Xu | ICML 2026 | Closest to our merge: per-edge credibility from cross-client consistency; no faulty clients | P5 | Verified (icml.cc poster 62849; OpenReview); full text not read |

Second tier, verified in the notes, cut from the draft for length; add a clause where space allows: WorMI, Yoo et al. (ICML 2025, PMLR v267 yoo25a) and Zeng and Zhang (RLC 2025, RLJ) for fused or decentralised world models; Khodadadian et al. (ICML 2022, PMLR v162) and Woo et al. (ICML 2023, PMLR v202) for linear speedup; Jin et al. (AISTATS 2022, QAvg/PAvg) for environment heterogeneity; SSE, Hwang et al. (ICLR 2026, iclr.cc) for position-grid landmarks; RDT2, Songming Liu et al. (ICML 2026, PMLR v306 liu26bx) for the end-effector interface; XHugWBC, Yufei Xue et al. (ICML 2026, icml.cc 62003); Richens et al. (ICML 2025, PMLR v267) in the introduction, "general agents need world models"; Otsuka et al. (ICML 2026, icml.cc 64748) and Boudou et al. (ICML 2026, icml.cc 61938) for the (delta, c)-robust form and the poisoning versus Byzantine distinction; RFL, Qin et al. (ICML 2026, icml.cc 63787) for discrete rule sharing; EC-SGIQL, Haramati et al. (ICLR 2026) on cube and scene; SOLD, Mosbach et al. (ICML 2025, PMLR v267 mosbach25a) for the object channel; GWM, Feng et al. (ICML 2025, PMLR v267 feng25p) only to disown the name collision "graph world model".

Not in the notes with a venue: HIQL itself. Every note names HIQL as the low-level controller and baseline, but no note carries its citation. Add it by hand.

---

## 3. Closest competitors and nearest prior work

Each line: what they share, whether bodies differ, whether a server merges anything, and the exact difference.

1. **Xu et al. (ICML 2026), offline federated deep RL.** Shares full policy and Q networks (megabytes). One body, one task family. Server weighted-averages by Q-value and policy inconsistency per client. FAWM shares a 1 to 3 KB graph, bodies differ, weighting is per edge by cross-sender support. This is the parameter-averaging baseline, not a map method.
2. **TTGS (ICML 2026).** Shares nothing; single agent. No bodies, no server. Frozen policy plus graph over the agent's own dataset states, edges from the agent's own value function. FAWM's graph needs only the channel, so maps from other bodies can be merged. Natural single-agent baseline.
3. **GAS (ICML 2025).** Single agent, one dataset, one body, no server. Nodes are clusters in a learned temporal-distance latent, which has no common frame across agents. FAWM covers a shared channel with a dataset radius and merges.
4. **AQM (ICML 2026).** Single agent, one body, no server. Sparse cover under a learned quasimetric; prunes edges whose observed traversal time exceeds a budget. FAWM's reliability rule is the cross-sender analogue; AQM has no second sender to agree with.
5. **BGSS (ICML 2026).** Single agent, one body, no server. Keypoint reachability graph from spectral bottlenecks plus a pluggable controller. The single-dataset version of our planner-plus-private-controller split.
6. **ALPS (ICML 2026).** Single agent, one body, no server. k-means centroids in a Laplacian latent, CEM low level. Learned abstraction with no shared frame; its multi-cube fragmentation is evidence for our fixed channel.
7. **SoHip (ICML 2026).** Shares consolidated memories, not models. Agents are heterogeneous federated predictors, not bodies. Server aggregates long-term memories. Same motivation sentence as FAWM; different object (learned representation versus a discrete planable graph), different domain (prediction, not control).
8. **Fed-CAW (ICML 2026).** Shares privatised per-edge statistics of causal graphs. No bodies. Server weights edges by cross-client credibility. Closest merge mechanism; no faulty clients, continuous weights, merged object judged by F1, not by planning.
9. **FedCDnv (ICML 2025).** Shares local causal graphs over non-identical variable sets. No bodies. Server merges by two-level priority with plain voting as the beaten ablation. A federated graph merge by edge stability; no adversary, not spatial.
10. **DMAWM (ICML 2026).** Shared environment module inside one world model. Same body, one cooperative team. Central training, no server merge of private objects. "Multi-agent world model" by name only.
11. **WorMI (ICML 2025).** Fuses several independently learned neural world models by attention inside one agent. No bodies, no server, no privacy. Nearest ICML "merge world models" idea; neural fusion, not graph union.
12. **Zeng and Zhang (RLC 2025).** Agents share targeted information to train decentralised world models. Same body, one cooperative task. Only paper whose question is "how to communicate efficiently to train own world models". Mechanism not read.
13. **LAC-WM (ICML 2026).** Shares pooled video data and world-model parameters. Bodies differ. No server; central pretraining. Shared space is a learned latent action; ours is an explicit channel.
14. **DexMachina (ICML 2026).** Shares an object trajectory from one demonstration. Bodies differ (human hand to several robot hands), each hand learns its own policy. No fleet, no merge. Closest to our object channel at the single-demonstration level.
15. **Chu and Stella (ICML 2026), AGC.** Shares Q-values between neighbours, weighted by own uncertainty. One body. No server (networked consensus). Trust-weighted aggregation of a different object with a different trust signal.
16. **Jiang et al. (ICML 2026), secure MARL.** Shares actor-critic parameters with resilient consensus against Byzantine nodes. One body. Precedent for dropping untrusted contributions in multi-agent RL; parameters, adversarial model.
17. **Topological Necessities, Shi and Li (arXiv 2609.11014, unverified).** Body-independent "gates" from homology over successful trajectories transfer from PointMaze to Ant and Humanoid without retraining. Bodies differ. Single source, no server, no merge. Directly supports our premise; the outline already runs it as a baseline (section 4.5).
18. **Wang, Yang and Su (arXiv 2605.14423, unverified), single-timescale federated actor-critic.** Shared linear trunk, private critic heads and actors; heterogeneous action maps on Hopper. Bodies differ in action map only. Server averages parameters. Closest preprint to "shared abstraction, private controller"; shares parameters.
19. **FedLCB-Q, Woo et al. (ICML 2024).** Pessimistic federated Q-learning where only collective coverage is needed. One body. Server averages Q-tables. Nearest earlier statement of the disjoint-coverage premise.
20. **DF-ExpEnse (ICML 2026).** Fleet shares critic-ensemble statistics. Same body. No merge of maps. The ICML 2026 fleet-learning paper, homogeneous.
21. **RFL (ICML 2026).** Shares discrete class rules; server selects by coverage and benefit. Not RL, no bodies. Precedent for a discrete knowledge carrier instead of weights.

Top three by proximity to the claim: Xu et al. (ICML 2026) for the federated setting, TTGS (ICML 2026) for the planner, Fed-CAW (ICML 2026) for the merge rule. No single paper does all three, and no paper in the notes varies the body inside a federated setting.

---

## 4. Baselines to run or discuss

From explicit suggestions in the notes. All reimplementations must be marked as such (rule 1).

**Parameter averaging (already a baseline).** Set up as Xu et al. (ICML 2026): full model upload per round, server weighted average, broadcast. Report bytes as parameter count times 4 times rounds per agent (communication note). State that ICML federated RL assumes identical MDPs and our setting breaks it.

**Trajectory pooling (already a baseline).** Describe as TrajWorld-style central pooling (Yin et al., ICML 2025). Bytes equal transitions times (state plus action dimension) times 4.

**Single-agent graph planners on each agent's own data.** The graph note says the comparison must be against GAS- or TTGS-style graphs built per agent, not against HIQL alone, because single-agent graphs already reach 90 or more on stitch tasks. Options in order of cost:
- TTGS wrapper on each agent's own HIQL and own dataset (training-free, 35 to 100 s per graph). Shows what a per-agent graph without merging achieves. The communication note also suggests the subgoal-pooling baseline build its graph the TTGS way.
- AQM node construction (greedy dominating set under a learned quasimetric) compared with our radius cover in the channel. Node-construction comparison only.
- GAS (4 seeds, normalised return; flag the protocol difference).
- BGSS and ALPS: discuss, run only if a reviewer asks.

**Merge-rule baselines (Table 3 of the outline).** Robust-aggregation reviewers expect (robust note): plain union; majority vote per edge (FedCDnv-vote is the published analogue); median-like (keep edges whose cost is the coordinate-wise median across senders); Krum-like (keep the sender whose graph is closest to the others); a continuous credibility weight per edge (Fed-CAW style); a priority or confidence variant of voting (FedCDnv style); Wasserstein or optimal-transport matching of node centres (FedCDWA, ICML 2026) instead of the radius rule. Also report the clean-case cost with zero faulty senders (Yang et al., ICML 2025) and the measured honest-honest contradiction rate next to tau = 0.35.

**Stronger low-level controllers under the merged map.** LAVL (ICML 2026) or dual goal representations (Park, Mann, Levine, ICLR 2026) as the low level, and OTA (NeurIPS 2025) on mazes. The graph note calls this "the obvious ablation a reviewer will ask for" on cube and scene.

**Expected OGBench baseline set.** GCBC, GCIVL, GCIQL, QRL, CRL, HIQL, plus OTA and SAW in 2026 papers; CoGHP and EC-SGIQL (ICLR 2026) on cube and scene. Protocol: 8 seeds, 5 goals, 50 rollouts, average over the 800K, 900K and 1M checkpoints, public OGBench code at default hyperparameters.

**Already planned.** Shi and Li 2026 (Topological Necessities) as a baseline per outline section 4.5.

**Protocol to borrow.** LAC-WM's scaling curve over number of pretraining embodiments becomes success against number of agents in the fleet (cross-embodiment note). The communication note asks that the bytes figure state the conversion for each baseline explicitly.

**No reference setup exists for** a distillation baseline between agents in RL (communication note). If included, say so.

---

## 5. Duplicates across notes and conflicts to resolve

Duplicates with consistent venue (keep one card each):
- GAS: graph and hierarchical notes (PMLR v267 baek25a).
- GO-Skill: federated, graph, hierarchical and cross-embodiment notes (PMLR v267 he25l).
- Xu et al. offline federated deep RL: federated and communication notes (PMLR v306 xu26e).
- Zhang et al. federated Q-learning: federated and communication notes (PMLR v267 zhang25dl).
- Gaucher et al.: federated and robust notes (PMLR v267 gaucher25a).
- DMAWM: federated and communication notes (PMLR v306 xue26e).
- DivMorph: federated note (PMLR v306 feng26n) and cross-embodiment note (icml.cc 61886).
- Wurzberger et al.: hierarchical and cross-embodiment notes (icml.cc 64108).
- Jiang et al. secure MARL: federated note (PMLR v306 jiang26u, read) and robust note (icml.cc 62838, not read).

Conflicts and resolutions:
1. **ALPS venue.** Graph note: "could not confirm on proceedings.mlr.press". Communication note: PMLR 306:110655-110681 shehmar26a. Hierarchical note: PMLR 306. Resolve as verified ICML 2026.
2. **CoGHP venue.** Graph note: "confirm on icml.cc before citing as ICML" (arXiv keyword line only). Hierarchical note: PMLR 306:20198-20219 choi26k and icml.cc 66315. Resolve as verified ICML 2026.
3. **ECo-MoE venue.** Federated note: verified PMLR v306 wang26dk. Cross-embodiment note: community list only, "verify before citing". Resolve as verified via the federated note's PMLR id.
4. **SOLD venue.** Hierarchical note: icml.cc poster only. Communication note: PMLR 267:44911-44935 mosbach25a. Resolve as verified.
5. **Horizon Reduction Makes RL Scalable (SHARSA).** Graph note: verified neurips.cc poster 116623. Hierarchical note: "title only, unverified". Resolve as verified NeurIPS 2025.
6. **SAW and "Flattening Hierarchies with Policy Bootstrapping" are the same paper** (Zhou and Kao, arXiv 2505.14975), carded under two names in the graph and hierarchical notes. Venue NeurIPS 2025 (spotlight per the hierarchical note) rests on arXiv and search in both notes. Keep one entry and verify on neurips.cc.
7. **AQM also listed on iclr.cc 2026 virtual pages** (hierarchical note). The PMLR v306 entry is authoritative; cite as ICML 2026 only.
8. **TTGS not located on PMLR** in either the graph or communication note; icml.cc poster 61785 and arXiv acceptance comment only. Find the v306 id before submission.
9. **LAC-WM OpenReview id.** icml.cc lists S30Y1sBz34; the community list gives nfxxgHgWiL. Cite the PMLR page, not OpenReview.
10. **Shi and Li 2026 (Topological Necessities).** Outline section 5 says "run as a baseline, not cited". The hierarchical note says "must cite as preprint". A paper run as a baseline has to be cited. Owner decision needed; recommendation: cite as arXiv preprint and run.
11. **CGCIVL numbers.** Original cube-single 84 ± 4 and scene-play 77 ± 5 versus LAVL's reproduction 23 ± 4 and 56 ± 16. Flag whichever is quoted.
12. **HIQL antmaze-giant-stitch.** OGBench 2 ± 2 versus CGCIVL's reproduction 25 ± 7 (2M steps). Quote the OGBench number and say so.
13. **OGBench pointmaze-medium-navigate GCBC.** 99 ± 6 in one read, 9 ± 6 in CGCIVL's PDF; one is a digit error. Check the OGBench PDF.
14. **GAS reports normalised return over 4 seeds**, not success over 8. Flag when quoting next to success rates.
15. **ICML 2026 volume number.** The federated note calls it PMLR v306 with 6552 entries and several notes give v306 ids; the graph note says no ICML 2026 proceedings volume page was located. Treat v306 as the volume and fill in missing ids.
16. **Paper-count claims differ per note** (for example "exactly three ICML graph planners" in the graph note against BGSS and AQM also being graph planners in the hierarchical note). Use the union: GAS, TTGS, ALPS, AQM, BGSS are the ICML 2025 to 2026 graph planners.

---

## 6. Gaps, stated as positioning sentences (use with care)

Each sentence is what the notes support. Each note searched titles and abstracts of ICML 2025 and 2026 and some other venues, not full texts, so phrase as "we are not aware of" or "in the ICML 2025 and 2026 proceedings", never "no prior work".

1. "In the ICML 2025 and 2026 proceedings we found no paper in which several RL agents each build a graph, map or world model and a server or peer merges them; the nearest items are a single-agent topological graph with test-time edge pruning (AQM) and a test-time fusion of neural world models inside one agent (WorMI)." (federated, communication and robust notes)
2. "We found no federated RL paper in these proceedings whose agents have different bodies; heterogeneity in federated RL means different environments for one body." (federated note)
3. "No ICML 2025 or 2026 paper shares a discrete plan graph or goal graph between embodiments; every cross-embodiment paper learns a shared latent and shares data or parameters through it." (cross-embodiment note)
4. "No ICML 2025 or 2026 paper reports bytes transmitted against task success; federated RL counts rounds, MARL communication work reports return, and LLM multi-agent work counts tokens." (communication note). Our bytes figure must state its conversions.
5. "No ICML 2025 or 2026 paper gives a theorem for a discrete or set-valued merge under faulty senders; the closest are a correctness proof for causal-graph merging without an adversary (FedCDnv) and breakdown theorems for vector gossip (Gaucher et al.)." (robust note) Any such theorem of ours is unchecked until a person checks it (rule 5).
6. "No verified paper tests a frozen low-level controller executing map steps in regions it never visited; horizon generalisation (Myers et al., ICLR 2025) gives the vocabulary but not the experiment." (hierarchical note)
7. "No ICML paper argues for a coordinate-slice subgoal space over a learned latent; the position subset in HIDI and SSE is inherited convention. The indirect evidence is ASGR and ALPS." (hierarchical note) Our Appendix B comparison (four learned latents at most 0.49 against 0.89) would be new.
8. "No ICML 2025 or 2026 paper attempts to align latent subgoal spaces across agents or datasets." (hierarchical note). Our negative result on learned channels has no published precedent or contradiction.
9. "No paper in these notes states a formal condition separating configuration-like from position-like goal spaces; the evidence is empirical remarks (TTGS: evaluation goals lie outside the data manifold on manipulation; ALPS: multi-cube collapse; CoGHP: extra decomposition interferes with precise control)." (graph note) Section 6 of the paper should cite these remarks and present the scene limitation as consistent with them.
10. "The structured-object FL papers judge the merged object by F1 or accuracy, never by planning success on it." (robust note) Our success-rate-on-merged-map metric is a new evaluation axis.
11. "Multi-robot map merging and collaborative SLAM were not found at ICML 2025 or 2026; that literature is at robotics venues and was not searched." (communication and federated notes) The outline wants to cite it as the closest analogue. The notes hold nothing for it, so these citations must be found separately.
12. "No ICML paper sets up policy or model distillation as a cross-agent transfer baseline in RL." (communication note)
13. "No paper in these notes reports a no-join noise control or a worst-agent number; reproduced baselines are marked with a dagger (LAVL)." (graph note) Present our control and worst-agent reporting as going beyond the field standard; the Embodiment Gap survey (TMLR 2026, arXiv only) asks for adaptation effort next to success and can be cited with the venue flagged.
14. "No ICML paper was found on federated world models; a 2026 arXiv survey lists federated protocols for world-model training as open." (communication note; arXiv only)

Coverage caveats from the notes themselves: the cross-embodiment note scanned PMLR v267 only for first authors A to Hu; the communication note sampled about 20 percent of each index then searched by keyword; OpenReview pages were behind a browser check for several notes; the hierarchical note recommends a targeted scan of v306 for "subgoal", "option", "hierarch" and "abstraction" before the final section.

---

## Positioning sentence for the introduction

"Federated RL shares parameters or value estimates between agents with one body, and offline graph planners build one map from one dataset; we are not aware of prior work in which agents with different bodies and disjoint offline data plan on a merged abstract map while exchanging only a few kilobytes of graph, with a server that audits senders from the maps alone."
