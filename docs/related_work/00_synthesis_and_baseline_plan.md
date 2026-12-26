# Related work synthesis and empirical-section plan (subgoal teaching, ICML 2027)

Written 2026-12-15 from the three search files in this folder (01 federated RL, 02 teaching/transfer/alignment/map merging, 03 graph planning and OGBench). The searches were done by agents and each item carries a URL; nothing below is checked by a person yet (rule 5). Items the agents flagged as unverified are marked in the three files.

## 1. What the literature does and does not cover

Verdict: no published method combines (a) server-only communication, (b) offline per-agent data, (c) different bodies, and (d) disjoint regions of one environment. Each pair of these has a literature; the four together do not. That is the gap the paper fills, and the related-work section should be organised around the five lines below.

1. Federated RL. Averages policies, values or Q across clients: QAvg/PAvg (Jin et al. AISTATS 2022), FedKL (Xie and Song 2023), FEDORA offline ensembles (Rengarajan et al. NeurIPS 2024), FedHPD distillation on public states (Jiang et al. AAMAS 2025), shared trunk plus personal head (Xiong et al. ICLR 2025), FedGuide (He and Joshi CoRL 2026). All assume identical observation and action spaces. Federated Control in MDPs (Jin et al. 2024) is the one paper whose setting is "one region per agent", tabular, same body. Theory on collective coverage: Woo et al. ICML 2023 and ICML 2024. None is goal-conditioned or hierarchical.
2. Transfer across bodies in hierarchical RL. Shared high level, body-specific low level: Hejna et al. ICML 2020 (point to ant mazes), Devin et al. ICRA 2017 (task module shared, robot module local), Christen et al. RA-L 2021 (planner layer across ball, ant, humanoid in mazes), Tirumala et al. 2019. All online and co-located; all bodies train on the same task or maze. Subgoal mapping across action spaces (Sivakumar et al. 2024) needs paired task experience.
3. Teaching and advising. Torrey and Taylor 2013, da Silva et al. 2017, Omidshafiei et al. AAAI 2019, Kim et al. AAMAS 2020 (heterogeneous action spaces), policy distillation (Rusu 2016). All need a co-present teacher in the same state space, or a shared action set. Our earlier subgoal-triple pool is the offline, server-mediated version of advising at the subgoal level; it reached 0.30.
4. Representation alignment across observation spaces. Gupta et al. ICLR 2017, DAIL (Kim et al. ICML 2020), Watahiki et al. CoLLAs 2024, relative representations (Moschella et al. ICLR 2023), vec2vec (Jha et al. NeurIPS 2025). Every one states a need for overlap: shared proxy skills, an alignment task set, parallel anchors, or the same underlying data distribution. Multi-robot map merging (Huang and Beevers 2005; Yu et al. 2020 review; Kimera-Multi, Swarm-SLAM, Hydra-Multi) needs loop closures or rendezvous for the same reason. These are the citations for our claim that alignment on disjoint regions is impossible without a shared channel, and they also say what the channel replaces: the measured correspondence.
5. Graph-based subgoal planning, single agent. Online: SoRB (2019), SGM (2020), MSS (2019), HRAC (2020), HIGL (2021), DHRL (2022), PIG (2023), BEAG (2024), SSE (ICLR 2026). Offline: HIQL (2023, our base), GAS (ICML 2025, greedy cover at one temporal scale, Dijkstra, readout within the scale), TTGS (2025, training-free graph on dataset states), BGP (2026). GAS is the nearest published method to our learned abstraction; the difference is that we build the cover per agent on its own data in the shared channel, merge at a server, and set the scale from the agent's own horizon displacement. No published method sets the node scale from a measured low-level reach.

## 2. What this means for the paper's claims

- Claim 1 (what to share): a merged subgoal graph beats weight averaging, state sharing and subgoal advice, and matches or beats pooled data. Baselines must now include the published forms, not only our simple ones.
- Claim 2 (bodies): map knowledge crosses bodies through the channel. The published comparator is the shared-high-level, private-low-level design (Hejna 2020, Devin 2017), run as federated averaging of a channel-input high-level policy.
- Claim 3 (learned abstraction): a data-derived cover with the scale from the horizon. The comparator is a GAS-style cover and a SoRB/TTGS-style dense graph with value-distance edges, both built per agent and merged with our server rule.
- Claim 4 (impossibility of alignment on disjoint regions): cite line 4 and show the negative control: an alignment method given only the boundary margin as overlap.

## 3. Baselines for the empirical section

Tier 1: run this week on point and ant, 3 seeds, region split. All reimplementations, adaptation stated in the paper.

| Published method | Our arm | Adaptation | Status |
|---|---|---|---|
| Pooled offline HIQL (centralised reference; cross-embodiment pooled data per Abe et al. ICLR 2026) | pooled | none | done, point and ant |
| FedAvg of all weights (McMahan 2017) | fedavg | offline local steps, average every 1000 steps | done in the first pilot: 0 |
| PAvg-style policy averaging (Jin et al. 2022) | fedavg_high | average only the high-level policy; low level and value private | running, point |
| QAvg-style value averaging (Jin et al. 2022) | qavg | average only the goal-conditioned value | running, point |
| Shared high level, private low level across bodies (Hejna 2020; Devin 2017) | fedavg_high with channel-input high level | high-level policy takes (z, g) in the channel so one architecture fits all bodies; averaged at the server | to build: `--high_xy` flag |
| Subgoal-level advising and distillation on shared states (Kim 2020; FedHPD 2025) | teach (subgoal-triple pool) | triples (s, g, w) pooled at the server, fitted with a reachability filter | done: 0.28 to 0.32 |
| State-trajectory sharing (shared motor experience, Duan 2026; map merging) | share_states | x-y runs pooled, actions private | done: 0.40 to 0.46 |
| Single-agent graph on own data (SoRB 2019; DHRL 2022; TTGS 2025) | graph_local, agraph_local | our cells or cover on own data, no sharing | done: 0.32 to 0.46 |
| Single-agent graph with value-distance edges (SoRB, TTGS) | graph_vlocal | nodes from own data, edge cost from the agent's own V(s, g); then merged with our rule to test whether value edges help | to build |

Tier 2: before 28 December if time allows.

| Published method | Our arm | Adaptation |
|---|---|---|
| GAS-style cover (Baek et al. ICML 2025) | agraph_gas | greedy cover at a fixed temporal scale in the channel, merged with our rule; compares the scale rule |
| Federated control with boundary values (Jin et al. 2024) | fedq_cells | tabular value over grid cells per agent, server broadcasts boundary values, agents bootstrap at their quadrant boundary |
| Alignment with boundary overlap (Gupta 2017; Watahiki 2024) | align_margin | per-body encoders aligned on the 2-unit boundary margin only; the negative control for claim 4 |
| FedKL (Xie and Song 2023) | fedavg_high_kl | KL penalty to the averaged high-level policy |

Not run, cited as inapplicable with the reason: FEDORA (identical networks, not goal-conditioned), FedGuide (online, shared spaces), action advising (co-present teacher, shared action set), multi-robot SLAM merging (needs loop closures).

## 4. Reporting rules for the empirical section

- Centralised pooled number first, then alone, then every baseline, then ours (rule 3).
- Per agent and worst agent for every arm (rule 2); mean over agents as the headline.
- Our protocol (10 episodes per goal, 100k to 300k steps, quadrant data) is not comparable with OGBench Table 2 (50 rollouts, 1M steps, full data). State this once; the pooled arm is the in-protocol ceiling. For calibration, OGBench reports HIQL at 96 on antmaze-medium-navigate, 89 on humanoidmaze-medium-navigate and 38 on scene-play.
- Every baseline marked as a reimplementation with its adaptation in one sentence.
- Communication per round in bytes for every arm.
