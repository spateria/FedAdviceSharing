# Related work search 3: graph-based subgoal planning, offline hierarchical GCRL, OGBench numbers

Gathered 2026-12-15 by a search agent; items checked on arXiv abstract or HTML pages, proceedings pages, or the OGBench README. Not yet checked by a person (rule 5). "Unverified" marks claims seen only in search snippets. SR = success rate (%); NR = normalised return; FPS = farthest point sampling; TDR = temporal-distance representation.

## 1. Graph search over states or replay buffers (online, single agent)

1. SoRB. Eysenbach, Salakhutdinov, Levine. Search on the Replay Buffer: Bridging Planning and Reinforcement Learning. NeurIPS 2019. https://arxiv.org/abs/1906.05253 . Nodes: replay-buffer observations. Edges: distance from the GC value (predicted steps), long edges cut at MaxDist. Dijkstra or Floyd-Warshall gives subgoals; GC policy executes. Code: Colab demo.
2. SGM. Emmons, Jain, Laskin, Kurutach, Abbeel, Pathak. Sparse Graphical Memory for Robust Planning. NeurIPS 2020. https://arxiv.org/abs/2003.06417 (code: https://mishalaskin.github.io/sgm/). Nodes: a state becomes a node only if novel under two-way consistency, else merged. Edges within MaxDist, k-NN pruned; edge removed when the controller fails to traverse it. Theory: merging lengthens shortest paths at most linearly in the threshold. PointEnv, ViZDoom, SafetyGym.
3. MSS (map planner). Huang, Liu, Su. Mapping State Space using Landmarks for Universal Goal Reaching. NeurIPS 2019. https://arxiv.org/abs/1908.05451 (code: https://github.com/FangchenLiu/map_planner). Landmarks by FPS; edges weighted by UVFA value. PointMaze, AntMaze.
4. LEAP. Nasiriany, Pong, Lin, Levine. Planning with Goal-Conditioned Policies. NeurIPS 2019. https://arxiv.org/abs/1911.08453 . Latent subgoal sequence optimised under a TDM value; not a graph.
5. L3P. Zhang, Yang, Stadie. World Model as a Graph. ICML 2021. https://proceedings.mlr.press/v139/zhang21x.html (code: https://github.com/LunjunZhang/world-model-as-a-graph). Latent landmarks = clusters of achieved goals in a reachability-shaped latent; edges = learned reachability.
6. HRAC. Zhang, Guo, Tan, Hu, Chen. Generating Adjacency-Constrained Subgoals in HRL. NeurIPS 2020. https://arxiv.org/abs/2006.11485 (code: https://github.com/trzhang0116/HRAC). k-step adjacency network restricts subgoals; optimality preserved in deterministic MDPs.
7. HIGL. Kim, Seo, Shin. Landmark-Guided Subgoal Generation in HRL. NeurIPS 2021. https://arxiv.org/abs/2110.13625 (code: https://github.com/junsu-kim97/HIGL). Coverage landmarks (FPS, 20 or 40) plus novelty landmarks (RND); edges weighted by low-level value, cut above a threshold; first landmark on the path steers the high-level policy. Point Maze, Ant Maze U and W.
8. DHRL. Lee, Kim, Jang, Kim. DHRL: A Graph-Based Approach for Long-Horizon and Sparse HRL. NeurIPS 2022 oral. https://arxiv.org/abs/2210.05150 (code: https://github.com/jayLEE0301/dhrl_official). FPS over projected states, 300-500 landmarks, rebuilt periodically; directed edges when a hindsight-trained Q_graph distance is below a cutoff; Dijkstra waypoints; low level tracks each waypoint until reached or its estimated time elapses. PointMaze, AntMaze small to complex 56x56, Reacher3D, UR3.
9. PIG. Kim, Seo, Ahn, Son, Shin. Imitating Graph-Based Planning with Goal-Conditioned Policies. ICLR 2023. https://arxiv.org/abs/2303.11166 (code linked in paper). Self-imitation of the planner into the actor plus subgoal skipping. Large-U AntMaze at 1M steps: MSS+PIG 57.4 vs MSS 19.1.
10. SFL. Hoang, Sohn, Choi, Carvalho, Lee. Successor Feature Landmarks. NeurIPS 2021. https://arxiv.org/abs/2111.09858 . FPS landmarks, successor-feature similarity as distance.
11. CQM. Lee, Cho, Park, Kim. Curriculum RL with a Quantized World Model. NeurIPS 2023. https://arxiv.org/abs/2310.17330 . VQ-VAE codes as nodes, temporal relations as edges.
12. HILL. Zhang et al. Balancing Exploration and Exploitation in HRL via Latent Landmark Graphs. IJCNN 2023. https://arxiv.org/abs/2307.12063 (code: https://github.com/papercode2022/HILL).
13. LGAE. Cui, Fang, Yang, Liu. Landmark Guided Active Exploration. arXiv 2306.17484 (no venue). https://arxiv.org/abs/2306.17484 .
14. BEAG. Yoon, Lee, Ahn, Ok. Breadth-First Exploration on Adaptive Grid for RL. ICML 2024. https://proceedings.mlr.press/v235/yoon24d.html (code: https://github.com/ml-postech/BEAG). Nodes = a grid over goal space, refined around failed nodes; theory: a feasible path exists whenever an epsilon-path exists. Closest published thing to an epsilon-net node set.
15. HG2P. Wang, Sun, Tang, Shi, Jiao. arXiv 2410.09505 (no venue). https://arxiv.org/abs/2410.09505 .
16. SSE. Hwang, Lee, Kim, Han. Strict Subgoal Execution. ICLR 2026. https://arxiv.org/abs/2506.21039 . Graph-based HRL; edge costs adjusted from observed low-level failures; grid landmarks per snippet (unverified).
17. TTGS. Opryshko, Quan, Voelcker, Du, Gilitschenski. Test-Time Graph Search for Goal-Conditioned RL. arXiv 2510.07257 (v2 May 2026, no venue). https://arxiv.org/abs/2510.07257 (code: https://ktolnos.github.io/ttgs). Offline, training-free: 4000 uniformly sampled dataset states as nodes (clustering gave no gain); edge cost from V(s,g) inverted through the discounted-return identity, superlinear penalty above tau instead of removal; Dijkstra once per episode; farthest waypoint within T about 2 tau. 8 seeds.

## 2. Offline goal-conditioned RL with hierarchy; offline graph or landmark planning

18. HIQL. Park, Ghosh, Eysenbach, Levine. HIQL: Offline Goal-Conditioned RL with Latent States as Actions. NeurIPS 2023. https://arxiv.org/abs/2307.11949 (code: seohong.me/projects/hiql/). Action-free value V(s,g) by IVL; high level outputs the representation of s_{t+k} by AWR; low level conditioned on it. k = 25 on D4RL antmaze; OGBench k = 100 humanoidmaze, 25 other locomotion, 10 manipulation. D4RL antmaze SR (8 seeds): medium-diverse 86.8, medium-play 84.1, large-diverse 88.2, large-play 86.1, ultra-diverse 52.9, ultra-play 39.2.
19. GAS. Baek, Park, Park, Oh, Kim. Graph-Assisted Stitching for Offline Hierarchical RL. ICML 2025. https://proceedings.mlr.press/v267/baek25a.html , https://arxiv.org/abs/2506.07744 (code: https://github.com/qortmdgh4141/GAS). Offline. Nodes: dataset states in a 32-d TDR space, filtered by temporal efficiency (keep at least 0.9), greedy clustering at interval H_TD (join the nearest centre if within H_TD/2), centres = means. Edges: within TDR distance H_TD. Dijkstra precomputes node-to-goal distances; subgoal = node within H_TD minimising the sum. Low level DDPG+BC with IQL value. Reports NR: antmaze-medium-navigate 96.3 (HIQL 95.3), antmaze-medium-stitch 98.1 (HIQL 92.0), antmaze-large-stitch 96.3 (71.7), antmaze-giant-stitch 88.3 (1.0), antmaze-medium-explore 98.1 (32.2), scene-play 73.6 (HIQL 40.0, GCIQL 50.4). No humanoidmaze rows. This is the closest published method to our learned abstraction (greedy cover at one scale, Dijkstra, readout within the scale).
20. BGP. Bae, Hwang, Choi, Kim, Han. Escaping Path Mirages in Offline Goal-Conditioned RL. arXiv 2610.40130 (2026, no venue; no public code URL). https://arxiv.org/abs/2610.40130 . Landmarks = high-uncertainty dataset states clustered by K-means++; goal-conditioned edge costs from expected distance reduction; Dijkstra waypoints executed by HIQL. 5 seeds.
21. ProQ. Kobanda, Radji, Petitbois, Maillard, Portelas. Projective Quasimetric Planning. arXiv 2506.18847 (v3 Jan 2026, no venue). https://arxiv.org/abs/2506.18847 . Quasimetric distance; keypoints spread by a repulsive energy; OOD detector keeps keypoints reachable.
22. OTA. Ahn, Choi, Han, Moon. Option-aware Temporally Abstracted Value for Offline GCRL. arXiv 2505.12737 (v2 Nov 2025, no venue). https://arxiv.org/abs/2505.12737 (code: https://github.com/ota-v/ota-v). n-step option-level TD target for the high-level value in a HIQL hierarchy. 8 seeds.
23. TMD. Myers, Zheng, Eysenbach, Levine. Offline GCRL with Quasimetric Representations (Temporal Metric Distillation). arXiv 2509.20478 (NeurIPS 2025 per the Berkeley PDF; arXiv lists no venue). https://arxiv.org/abs/2509.20478 (code: https://github.com/vivekmyers/tmd-release).
24. SCoTS. Lee, Choi. State-Covering Trajectory Stitching for Diffusion Planners. arXiv 2506.00895 (no venue). https://arxiv.org/abs/2506.00895 (code: https://github.com/leekwoon/scots). Offline augmentation by stitching segments in a temporal-distance latent. OGBench SR (5 seeds): antmaze-medium-stitch 97 (HIQL 94), large-stitch 93 (67), giant-stitch 87 (2); pointmaze stitch 100.
25. DCRL. Jeon, Lee. Recursive Value Learning for Long-Horizon Offline GCRL. arXiv 2609.02237 (2026, no venue). https://arxiv.org/abs/2609.02237 .
26. CFHRL. Ke et al. Adaptive Coarse-to-Fine Subgoal Refinement for Long-Horizon Offline GCRL. arXiv 2605.28127 (2026, no venue). https://arxiv.org/abs/2605.28127 . Stops refining when a learned reachability cost says the target is locally executable: relevant to abstraction scale from the horizon.
27. Other 2026 offline hierarchical preprints (arXiv abstract pages only, no graph): NFTR 2607.07855, PathBridger 2608.29061, HiQC 2607.20834 (RLC/RLJ 2026 listed), RSIQL 2609.19414, HIFQL 2604.08960, DSP 2609.34575, ReQRL 2610.00778, Informational Curse of Horizon 2610.09247.
Older: DAWOG (Wang, Jin, Montana, Machine Learning 2023, arXiv 2303.09367); Li, Tang, Tomizuka, Zhan arXiv 2205.11790; Goal-Space Planning with Subgoal Models (Lo et al., arXiv 2206.02902).

## 3. Benchmarks and stitching

OGBench. Park, Frans, Eysenbach, Levine. OGBench: Benchmarking Offline Goal-Conditioned RL. ICLR 2025. https://arxiv.org/abs/2410.20092 , https://github.com/seohongpark/ogbench .
- 8 environment types, 85 datasets, 6 reference algorithms (GCBC, GCIVL, GCIQL, QRL, CRL, HIQL), JAX. Locomotion: pointmaze, antmaze, humanoidmaze, antsoccer; sizes medium, large, giant, teleport. Manipulation: cube, scene, puzzle. Drawing: powderworld. Visual variants.
- Dataset types: navigate (noisy expert reaching random goals), stitch (short goal-reaching trajectories that must be combined), explore (high-noise exploration), play and noisy (manipulation).
- Sizes: antmaze-medium-navigate 1M transitions, 1,000 episodes of 1,000 steps; antmaze-medium-stitch 1M, 5,000 x 200; humanoidmaze-medium-navigate 2M, 1,000 x 2,000; scene-play, pointmaze-medium-navigate 1M, 1,000 x 1,000.
- Protocol: 5 state-goal pairs per dataset, 50 rollouts per goal per epoch, averaged over the last 3 epochs; 8 seeds; 1M gradient steps.
- Table 2 SR (GCBC / GCIVL / GCIQL / QRL / CRL / HIQL): antmaze-medium-navigate 29 / 72 / 71 / 88 / 95 / 96. antmaze-medium-stitch 45 / 44 / 29 / 59 / 53 / 94. humanoidmaze-medium-navigate 8 / 24 / 27 / 21 / 60 / 89. humanoidmaze-medium-stitch 29 / 12 / 12 / 18 / 36 / 88. scene-play 5 / 42 / 51 / 5 / 19 / 38. pointmaze-medium-navigate 99 / 63 / 53 / 82 / 29 / 79; pointmaze-medium-stitch 23 / 70 / 21 / 80 / 0 / 74.

Our protocol note: we evaluate 10 episodes per goal and 100k to 300k steps on quadrant data, so our absolute numbers are not comparable with Table 2; our pooled arm is the in-protocol reference.

D4RL antmaze stitching framing: Waypoint Transformer (Badrinath et al., NeurIPS 2023, https://arxiv.org/abs/2306.14069); Elastic Decision Transformer (Wu, Wang, Hamaya, NeurIPS 2023, https://arxiv.org/abs/2307.02484); SSD (Kim et al., arXiv 2402.07226, AAAI 2024 listing); DiffStitch (arXiv 2402.02439); Model-based Trajectory Stitching (Hepburn, Montana, arXiv 2211.11603); TempDATA (Lee, Kwon, ICML 2025, https://arxiv.org/abs/2505.13144); Learning Temporal Distances (Myers et al., ICML 2024, https://arxiv.org/abs/2406.17098).

Dataset split by region between agents: no paper found that partitions a goal-reaching dataset by region across agents and shares subgoal graphs. Nearest is FEDORA (NeurIPS 2024), not goal-conditioned.

## 4. Data-derived abstractions and the abstraction scale

- Coverage by FPS: MSS, HIGL, DHRL (300-500), PIG, SFL. Greedy radius cover: GAS (H_TD with TE filter). Grid or epsilon-path cover: BEAG, SSE. Uniform random: TTGS. Energy-spread keypoints: ProQ. Uncertainty-selected: BGP. Two-way consistency merge: SGM. Temporal-distance clustering: L3P, GAS, CQM, HILL.
- Reachability-based abstraction: HRAC; GARA (Zadem, Mover, Nguyen, arXiv 2309.07675, ICDL 2023); STAR (same authors, ICLR 2024, https://arxiv.org/abs/2401.09870 , code https://github.com/cosynus-lix/STAR).
- World graph: Shang, Trott, Zheng, Xiong, Socher. Learning World Graphs to Accelerate HRL. arXiv 1907.00664. https://arxiv.org/abs/1907.00664 .
- Abstraction scale from the policy horizon: no paper derives landmark spacing from a measured low-level reach. Closest: DHRL (cutoff and tracking time from Q_graph), GAS (single H_TD), TTGS (tau and T about 2 tau, swept 12/24/48), HIQL k per environment, OTA option length, CFHRL adaptive stopping, HiQC horizon c. Our radius = half the median displacement over the agent's own horizon is, as far as this search went, new.

## Agent's four single-agent graph baselines to reimplement on offline OGBench maze data

1. SoRB-style dense graph on dataset states with V as distance, via TTGS: training-free, isolates the graph's contribution, already has OGBench numbers on our tasks.
2. DHRL-style FPS landmarks with cutoff edges from a hindsight-trained Q: the canonical recipe (MSS, HIGL, PIG, BEAG build on it); port offline.
3. GAS: strongest published offline graph planner with code on OGBench; its single scale H_TD is the natural knob for an abstraction-scale study; no humanoidmaze, reports NR.
4. SGM: two-way consistency merging and edge cleanup with a path-length bound; the right contrast to coverage-based FPS; its merge rules are exactly what a graph-sharing paper must define.
Alternates: BGP (strong numbers, no public code), HIGL and PIG (online).

## Published numbers on our target tasks (SR %, mean, GAS is NR)

antmaze-medium-navigate: HIQL 96, CRL 95, QRL 88, GCIQL 71 (OGBench); OTA 96; HIQL+TTGS 95.2, GCIQL+TTGS 81.1; TMD 93.6; GAS 96.3 (HIQL 95.3).
humanoidmaze-medium-navigate: HIQL 89, CRL 60, GCIQL 27, QRL 21 (OGBench); BGP 95; OTA 94; HIQL+TTGS 93.3; TMD 64.6; NFTR 49.5 (snippet); HIFQL 37.1 with HIQL reproduced 88.9 (snippet). GAS and SCoTS: not reported.
scene-play: HIQL 38, GCIQL 51, GCIVL 42, CRL 19 (OGBench); BGP 60; GAS 73.6 NR (HIQL 40.0, GCIQL 50.4); GCIQL+TTGS 52.
Stitch rows: antmaze-medium-stitch HIQL 94, GAS 98.1 NR, SCoTS 97, HIQL+TTGS 95.4, OTA 93; humanoidmaze-medium-stitch HIQL 88, BGP 87, OTA 88, HIQL+TTGS 84.6; antmaze-giant-stitch HIQL 1 to 2, GAS 88.3 NR, SCoTS 87, HIQL+TTGS 78.6, OTA 37.

Caveats: HIQL numbers differ by a few points across papers (reproductions, 5 vs 8 seeds, SR vs NR). Several 2026 items are preprints without venues. The agent read arXiv HTML renderings, not full PDFs; details marked unverified need checking before citation.
