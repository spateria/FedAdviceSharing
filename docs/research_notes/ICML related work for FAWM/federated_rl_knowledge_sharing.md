# ICML 2025 and ICML 2026 work on federated RL and knowledge sharing between RL agents without raw data

Scope note. Researched 2026-12-18. Method: the full PMLR title indexes for ICML 2025 (volume 267, 3330 entries) and ICML 2026 (volume 306, 6552 entries) were downloaded and searched for federated, decentralized, distributed, concurrent, parallel, collaborative, multi-agent, transfer, skill, morphology, embodiment, topological and Byzantine terms. Every candidate abstract was then read on its PMLR page. Venue is "verified (PMLR vNNN, id)" when the paper page is in the ICML proceedings volume, "verified (icml.cc page)" when only the virtual-site page was read, and "arXiv comment" when the only support is the arXiv Comments line. Papers found by web search but absent from both PMLR volumes are listed with their real venue or as arXiv-only. Numbers are quoted from abstracts only. Nothing here was checked by a person yet.

Paper count. ICML 2025 main conference: 8 (Gap-Dependent Federated Q-Learning, Concurrent RLSVI, Deep Actor-Critic for Decentralized MARL, Diversity in Parallel Agents, Transfer Q-Learning with Composite MDPs, GO-Skill, WorMI, Byzantine Robust Gossip). ICML 2026 main conference: 15 (Policy-Inconsistency-Aware Offline FDRL, Value Aggregation with Uncertainty, Secure MARL with Byzantine Nodes, Corruption-Tolerant Asynchronous Q-Learning, COMAD, DMAWM, FedWave, FedDTL, DivMorph, LAC-WM, ECo-MoE, V2A, ROOT, AQM, Fed-Kalter). ICML 2026 workshop: 1 (Capacity-Aware Federated Offline RL). Non-ICML 2025-2026, venue marked: FedGuide (CoRL 2026), Provably Robust FRL (WWW 2025), FedHPD (AAMAS 2025), FOVA (IEEE/ACM ToN), Wang-Yang-Su (TMLR 2025). arXiv-only, no venue found: 7, listed at the end of Key question 1 and 3. Standard earlier references: 11, outside the ICML 2025/2026 scope.

Headline. No ICML 2025 or ICML 2026 main-conference paper shares graphs, maps or topological models between RL agents. Every federated RL paper in the two volumes shares parameters (Q-tables, Q-networks, actor-critic weights) or sufficient statistics. The two closest ideas to FAWM's reliability-weighted merge are uncertainty-weighted Q-value aggregation (Chu and Stella, ICML 2026) and resilient consensus against Byzantine agents (Jiang et al., ICML 2026; Gaucher et al., ICML 2025). The closest ideas to FAWM's heterogeneous bodies are universal morphology control (DivMorph) and cross-embodiment world models (LAC-WM), both single-model and both centralised.

## Key question 1: Which ICML 2025 and 2026 main-conference papers do federated RL, what do they share, and what do they report?

### Takeaway
Only one ICML 2025 paper is federated RL by name (Gap-Dependent Bounds for Federated Q-Learning, tabular theory: log T regret, communication cost freed from the M S A factor). Two more ICML 2025 papers are federated in substance: concurrent RLSVI (N agents, per-agent regret falls as 1/sqrt(N)) and deep actor-critic for decentralized MARL (O(1/T) global convergence with neighbour consensus). ICML 2026 has one offline federated deep RL paper (client weights from Q-values plus policy inconsistency, D4RL, seven base methods improved) and one decentralized Q-value aggregation paper (uncertainty-adaptive consensus weights). All share model parameters or value estimates. None shares an abstract map. Regret, sample complexity and communication rounds are the reported quantities in the theory papers; D4RL normalised return in the deep paper. The large body of 2025-2026 federated RL theory (Woo-Joshi-Chi personalized FRL, Fed-LSVI, FedPG, FedHSA, parameter-free federated TD) is on arXiv without a verified venue and is listed as such.

### Cited Findings

**Paper card: Gap-Dependent Bounds for Federated Q-Learning. Haochen Zhang, Zhong Zheng, Lingzhou Xue. ICML 2025. Venue verified (PMLR v267, zhang25dl).**
- Link: [PMLR page](https://proceedings.mlr.press/v267/zhang25dl.html); [arXiv 2502.02859](https://arxiv.org/abs/2502.02859).
- Summary: first gap-dependent analysis of regret and communication cost for on-policy federated Q-learning in tabular episodic finite-horizon MDPs. M agents run local Q-learning and synchronise Q-estimates through a server. With a strictly positive suboptimality gap the regret becomes log T type instead of sqrt T, and the communication cost bound no longer carries the M S A factor in its log T term. The gap-dependent regret shows a distinct multi-agent speedup pattern. For M = 1 it also improves the global switching cost. Theory only, no experiments reported in the abstract.
- What is shared: Q-value estimates (tabular), event-triggered synchronisation.
- Relation to FAWM: CITE as the ICML 2025 federated RL paper. Differs in every axis: same environment for all agents, shared Q-table, tabular theory. Useful for one sentence: federated RL to date means parameter or value averaging.

**Paper card: Concurrent Reinforcement Learning with Aggregated States via Randomized Least Squares Value Iteration. Yan Chen, Qinxun Bai, Yiteng Zhang, Maria Dimakopoulou, Shi Dong, Qi Sun, Zhengyuan Zhou. ICML 2025. Venue verified (PMLR v267, chen25c).**
- Link: [PMLR page](https://proceedings.mlr.press/v267/chen25c.html).
- Summary: N agents explore one environment concurrently with randomized least-squares value iteration over an aggregated (coarse) state representation. Polynomial worst-case regret in finite and infinite horizon. Per-agent regret falls at the optimal Theta(1/sqrt(N)) rate. Space complexity is K times lower than Russo (2019) and Agrawal et al. (2021) at a sqrt(K) regret cost, and the bound improves Russo (2019) by H^(1/2). Numerical experiments included.
- What is shared: agents pool experience into one randomised value function (centralised data, not federated in the privacy sense).
- Relation to FAWM: CITE as "concurrent RL with state aggregation". The coarse aggregated state is the same idea as FAWM's shared channel, but here it serves a value function over pooled data, not a transferable graph. Not a competitor.

**Paper card: Finite-Time Global Optimality Convergence in Deep Neural Actor-Critic Methods for Decentralized Multi-Agent Reinforcement Learning. Zhiyao Zhang, Myeung Suk Oh, Fnu Hairi, Ziyue Luo, Alvaro Velasquez, Jia Liu. ICML 2025. Venue verified (PMLR v267, zhang25bj).**
- Link: [PMLR page](https://proceedings.mlr.press/v267/zhang25bj.html).
- Summary: a deep neural actor-critic method for decentralized MARL in which agents collaborate without a central coordinator. First global optimality guarantee with finite-time rate O(1/T) for non-linear actor and critic in MARL. Extensive numerical experiments claimed.
- What is shared: critic and actor parameters through neighbour consensus (networked MARL).
- Relation to FAWM: CITE briefly in a decentralized-RL sentence. Parameter consensus, cooperative reward, same environment. Differs from FAWM on all axes.

**Paper card: Enhancing Diversity In Parallel Agents: A Maximum State Entropy Exploration Story. Vincenzo De Paola, Riccardo Zamboni, Mirco Mutti, Marcello Restelli. ICML 2025. Venue verified (PMLR v267, de-paola25a).**
- Link: [PMLR page](https://proceedings.mlr.press/v267/de-paola25a.html).
- Summary: N agents collect data in N copies of a simulator. The paper specialises their policies to maximise entropy of the pooled data while keeping inter-agent diversity, with a centralised policy gradient. Shows faster concentration for specialised parallel sampling distributions and gains over identical agents, plus synergy with batch RL.
- What is shared: data and a centralised policy update (no privacy constraint).
- Relation to FAWM: CITE as motivation that agents covering different regions is a benefit, not a nuisance. FAWM's disjoint-region datasets are the offline analogue. Not a competitor.

**Paper card: Expected Returns and Policy Inconsistency-Aware Offline Federated Deep Reinforcement Learning. Meng Xu, Zhongying Chen, Weiwei Fu, Yan Li, Shuguang Wang, Jianping Wang. ICML 2026. Venue verified (PMLR v306, xu26e; icml.cc poster 63115).**
- Links: [PMLR page](https://proceedings.mlr.press/v306/xu26e.html); [icml.cc poster](https://icml.cc/virtual/2026/poster/63115).
- Summary: offline federated deep RL aggregates client-side offline DRL models. The paper sets client aggregation weights from both Q-values (scaled) and policy inconsistency (distribution gap between learned policy and dataset policy), then reduces the global model's influence on clients that already beat it. Plugs into existing offline FDRL methods. On D4RL it improves seven state-of-the-art offline FDRL methods across several metrics.
- What is shared: full policy and Q-network parameters per client.
- Relation to FAWM: MUST CITE. It is the only ICML 2026 main-conference paper with "federated" and "reinforcement learning" in the title, and it is offline like FAWM. Three differences to state: they share networks (MB), FAWM shares a 1 to 3 KB graph; their clients share one body and one task family, FAWM has different bodies; their weighting is per client by Q and inconsistency, FAWM's is per edge by cross-sender support.

**Paper card: Value Aggregation with Uncertainty in Online Decentralized MARL. Ziyue Chu, Leonardo Stella. ICML 2026. Venue verified (PMLR v306, chu26a; icml.cc poster 66352).**
- Links: [PMLR page](https://proceedings.mlr.press/v306/chu26a.html); [icml.cc poster](https://icml.cc/virtual/2026/poster/66352).
- Summary: networked MARL agents accelerate training by aggregating Q-value estimates. The paper shows that convex averaging of estimates with unequal uncertainty and heterogeneous update depths causes "learning rollback", and proposes Adaptive Global Consensus (AGC), which sets aggregation weights from each agent's uncertainty. Guarantees on accelerated convergence and bounded learning variance, with empirical validation (environments not named on the page).
- What is shared: Q-value estimates between neighbours.
- Relation to FAWM: MUST CITE next to the reliability-weighted merge. Same instinct (do not average blindly, weight by trust), different object (Q-values versus graph edges) and different trust signal (own uncertainty versus agreement with other senders).

**Paper card: Secure Multi-agent Reinforcement Learning for Service Systems with Affinity and Byzantine Nodes: Stability Analysis and Protection Design. Yifan Jiang, Pan Jiasheng, Mengtian Li, Li Jin. ICML 2026. Venue verified (PMLR v306, jiang26u).**
- Link: [PMLR page](https://proceedings.mlr.press/v306/jiang26u.html).
- Summary: decentralized MARL for networked queueing service systems. Each node runs actor-critic with linear function approximation and exchanges parameters with neighbours. Byzantine agents can exploit the unbounded traffic state space to break consensus. The paper gives a resilient consensus-based MARL algorithm, proves almost-sure convergence of cooperative agents to a bounded neighbourhood of a stationary point, and shows it on LLM-serving routing, cloud polling and manufacturing logistics.
- What is shared: actor-critic parameters, with robust consensus.
- Relation to FAWM: CITE next to the reliability-weighted merge as the ICML 2026 precedent for dropping untrusted contributions in multi-agent RL. Differs: parameters not graphs, adversarial model not noisy-sender model.

**Paper card: Corruption-Tolerant Asynchronous Q-Learning with Near-Optimal Rates. Sreejeet Maity, Aritra Mitra. ICML 2026. Venue verified (PMLR v306, maity26a).**
- Link: [PMLR page](https://proceedings.mlr.press/v306/maity26a.html).
- Summary: single-agent asynchronous Q-learning with adversarially corrupted rewards. Robust variant matches existing finite-time rates up to an additive term in the corrupted fraction, with a matching information-theoretic lower bound.
- Relation to FAWM: optional cite for "robustness to a corrupted fraction of inputs" if the merge rule gets a theory paragraph. Not federated, not multi-agent.

**Paper card: Decoupled Training with Local Reinforcement Fine-Tuning in Federated Learning (FedDTL). Yuting Ma, Lechao Cheng, Xiaohua Xu. ICML 2026. Venue verified (PMLR v306, ma26h).**
- Link: [PMLR page](https://proceedings.mlr.press/v306/ma26h.html); [arXiv 2605.27900](https://arxiv.org/abs/2605.27900).
- Summary: federated vision-language model training that decouples image and text encoders across clients and server, then does SFT warm-up followed by an RL fine-tuning stage locally. Not a sequential-decision RL paper.
- Relation to FAWM: DIFFERS. Listed only because web search returns it for "federated RL ICML 2026". Do not cite as federated RL.

**Paper card (ICML 2026 workshop, not main): Capacity-Aware Federated Offline Reinforcement Learning for Resource-Heterogeneous Edge Clients. Seungchan Yu, Kyungjae Lee, Jungchan Cho, Jungwoo Lee. Poster at the 2nd AI4NextG workshop, ICML 2026. Venue verified (icml.cc page 78434 names the workshop).**
- Link: [icml.cc page](https://icml.cc/virtual/2026/78434).
- Summary: federated offline RL where high-capacity clients train a full Decision Transformer and low-capacity clients train masked sub-models; masked parameter aggregation and server-side progressive distillation. D4RL locomotion. Preliminary: low-capacity clients join without hurting the full model, and masked models beat uniformly low-capacity training.
- Relation to FAWM: cite only if client heterogeneity in compute is discussed. Shares parameters.

**arXiv-only federated RL theory from 2025-2026 (venue not found on the arXiv page; not in PMLR v267 or v306). Mark as preprints if cited.**
- Exploration via Exploitation: The Blessing of Reward Diversity in Personalized Federated RL. Jiin Woo, Gauri Joshi, Yuejie Chi. [arXiv 2611.12964](https://arxiv.org/abs/2611.12964). Shared dynamics, per-agent rewards; PF-UCBVI gets optimal linear speedup, greedy PF-EFVI gets logarithmic regret under enough reward diversity. Shares value estimates. Relevant to FAWM's "different agents, one world" setting, but same body.
- Provably Efficient Federated RL with Linear Function Approximation and Logarithmic Communication Cost (Fed-LSVI). Zihang Liang, Haochen Zhang, Lingzhou Xue. [arXiv 2609.00193](https://arxiv.org/abs/2609.00193). Agents exchange compressed sufficient statistics, not trajectories; regret O~(sqrt(M d^3 H^4 T)); communication logarithmic in T.
- On Global Convergence Rates for Federated Softmax Policy Gradient under Heterogeneous Environments. Safwan Labbi, Paul Mangold, Daniil Tiapkin, Eric Moulines. [arXiv 2505.23459](https://arxiv.org/abs/2505.23459). Federated averaging of softmax policies; gap to optimum scales with heterogeneity; federated optima may need stochastic policies.
- Achieving Tighter Finite-Time Rates for Heterogeneous Federated Stochastic Approximation under Markovian Sampling (FedHSA). Feng Zhu, Aritra Mitra, Robert W. Heath. [arXiv 2504.11645](https://arxiv.org/abs/2504.11645). M-fold linear speedup without projection under heterogeneous operators and Markov noise; covers federated TD and control.
- Parameter-Free Federated TD Learning with Markov Noise in Heterogeneous Environments. Ankur Naskar, Gugan Thoppe, Utsav Negi, Vijay Gupta. [arXiv 2510.07436](https://arxiv.org/abs/2510.07436). Two-timescale federated TD with Polyak-Ruppert averaging reaching the optimal rate without problem-dependent step sizes.

**Non-ICML 2025-2026 federated RL with a verified venue (cite with the right venue).**
- On the Convergence Rates of Federated Q-Learning across Heterogeneous Environments. Muxing Wang, Pengkun Yang, Lili Su. TMLR 2025 (per the OpenReview and mlanthology listings; [arXiv 2409.03897](https://arxiv.org/abs/2409.03897)). Linear speedup in K agents only while K(E-1) stays below a threshold; beyond it heterogeneity noise cancels the gain. Useful for FAWM's "merging across heterogeneous data stops helping at some point" discussion.
- FOVA: Offline Federated RL with Mixed-Quality Data. Nan Qiao, Sheng Yue, Ju Ren, Yaoxue Zhang. IEEE/ACM Transactions on Networking (arXiv comment; [arXiv 2512.02350](https://arxiv.org/abs/2512.02350)). Voting during local policy evaluation to pick high-return actions; provable improvement over the behaviour policy.

## Key question 2: Which ICML 2025/2026 papers share knowledge between RL agents other than parameters?

### Takeaway
Nothing in either volume shares subgoals, graphs or maps between agents. What is shared instead: discrete skill libraries extracted from offline multi-task data (GO-Skill, ICML 2025, single policy across tasks; COMAD, ICML 2026, coordination skills across a task stream), independently learned domain world models composed at test time (WorMI, ICML 2025), a shared environment module in a multi-agent world model (DMAWM, ICML 2026), and federated LoRA adapters plus a shared router among LLM agents (FedWave, ICML 2026). Robust aggregation rules for untrusted peers appear in decentralized learning (Byzantine Robust Gossip, ICML 2025) and networked MARL (Jiang et al., ICML 2026). FAWM's shared object, a few-KB abstract graph in a common channel, has no ICML precedent in these two years.

### Cited Findings

**Paper card: Goal-Oriented Skill Abstraction for Offline Multi-Task Reinforcement Learning (GO-Skill). Jinmin He, Kai Li, Yifan Zang, Haobo Fu, Qiang Fu, Junliang Xing, Jian Cheng. ICML 2025. Venue verified (PMLR v267, he25l).**
- Link: [PMLR page](https://proceedings.mlr.press/v267/he25l.html). Also carded in the sibling note graph_planning_offline_gcrl.md.
- Summary: extracts reusable skills from task-mixed offline data with goal-oriented extraction and vector quantisation into a discrete skill library, refines rare skills, and trains a hierarchical high-level policy over the library. MetaWorld manipulation.
- What is shared: a discrete skill codebook across tasks inside one learner.
- Relation to FAWM: CITE as "knowledge abstraction for sharing". Single agent, centralised data. FAWM's abstract graph is the navigation analogue of a skill library, but it is built per agent and merged.

**Paper card: Offline Multi-agent Continual Cooperation via Skill Partition and Reuse (COMAD). Yuchen Xiao, Lei Yuan, Ruiqi Xue, Tieyue Yin, Yang Yu. ICML 2026. Venue verified (PMLR v306, xiao26v).**
- Link: [PMLR page](https://proceedings.mlr.press/v306/xiao26v.html).
- Summary: discovers coordination skills from mixed multi-agent offline data with an auto-encoder, grows the skill library over a task stream, and uses a density-based reusability estimator to guide a skill-augmented, multi-head policy objective. Theory shows approximation of the continual skill-discovery optimum. Better forward and backward transfer on MARL benchmarks.
- What is shared: coordination skills across tasks (centralised training).
- Relation to FAWM: CITE in a "shared skills" sentence. Centralised, cooperative team, no privacy. Not a competitor.

**Paper card: World Model Implanting for Test-time Adaptation of Embodied Agents (WorMI). Minjong Yoo, Jinwoo Jang, Sihyung Yoon, Honguk Woo. ICML 2025. Venue verified (PMLR v267, yoo25a).**
- Link: [PMLR page](https://proceedings.mlr.press/v267/yoo25a.html).
- Summary: composes an LLM reasoning policy with independently learned domain-specific world models at test time. Prototype-based retrieval over trajectory abstractions picks which world models to implant; a world-wise compound attention fuses their knowledge. VirtualHome and ALFWorld.
- What is shared: independently learned world models, fused at test time.
- Relation to FAWM: CITE as the ICML 2025 paper closest to "merge several independently learned world models". Differences: their models are neural and fused in attention, FAWM's are explicit graphs merged by union with reliability weights; no privacy or communication constraint; single embodied agent.

**Paper card: Learning Disentangled Multi-Agent World Model for Decentralized Control (DMAWM). Di Xue, Jing Jiang, Shaowei Zhang, Wenhao Guo, Lei Yuan, Zongzhang Zhang, Yang Yu. ICML 2026. Venue verified (PMLR v306, xue26e).**
- Link: [PMLR page](https://proceedings.mlr.press/v306/xue26e.html).
- Summary: independent agent modules form a factorised latent from local observations; a shared environment module is trained to mirror that factorised structure, so imagined rollouts match decentralised execution. Beats model-based and model-free baselines in convergence speed and final performance.
- What is shared: one environment module across agents (centralised training).
- Relation to FAWM: CITE if the paper uses the phrase "multi-agent world model". Their world model is a latent neural model for a cooperative team; FAWM's is an explicit graph for independent agents.

**Paper card: Weaving in the Clouds: Achieving Synergistic Collaboration among LLM Agents via Federated Learning (FedWave). Jiaxing Zhao, Hongbin Xie, Yuzhen Lei, Xuan Song, Zhuoran Shi, Lianxin Li, Shuangxue Liu, Haoran Zhang. ICML 2026. Venue verified (PMLR v306, zhao26bd).**
- Link: [PMLR page](https://proceedings.mlr.press/v306/zhao26bd.html).
- Summary: LLM experts at different organisations solve sequential workflow tasks under data locality. Federated LoRA per role, a shared MoE router, a value-chain layer for stage dependencies, and a DPO stage. Beats federated baselines and approaches centralised multi-agent systems.
- What is shared: LoRA adapters and a router. Not sequential-decision RL.
- Relation to FAWM: marginal. Cite only for "federated multi-agent systems" breadth.

**Paper card: Unified Breakdown Analysis for Byzantine Robust Gossip. Renaud Gaucher, Aymeric Dieuleveut, Hadrien Hendrikx. ICML 2025. Venue verified (PMLR v267, gaucher25a).**
- Link: [PMLR page](https://proceedings.mlr.press/v267/gaucher25a.html).
- Summary: a framework F-RG for robust decentralized learning with robust-sum-like aggregation rules; an upper bound on the number of adversaries tolerated (breakdown point); a practical rule CS+ with near-optimal breakdown; recovers ClippedGossip and NNA as special cases. Not RL.
- Relation to FAWM: CITE next to the reliability-weighted merge as the ICML 2025 decentralized-learning view of "drop what peers do not support". FAWM's rule is on graph edges and uses cross-sender support, not on gradient vectors.

## Key question 3: Which papers in these two years study heterogeneous agents (different dynamics, bodies or action spaces) in a federated RL setting?

### Takeaway
None in the ICML 2025/2026 main conference combines federated RL with heterogeneous bodies. Heterogeneity in the federated RL papers is environment heterogeneity with one body (Gap-Dependent, Xu et al., and the arXiv theory). Heterogeneous bodies appear only in centralised settings: universal morphology control (DivMorph, ICML 2026), cross-embodiment world models with a unified latent action space (LAC-WM, ICML 2026), embodiment-conditioned MoE for evolving robots (ECo-MoE, ICML 2026), and cross-domain offline RL under dynamics shift (V2A and ROOT, ICML 2026; UCB-TQL, ICML 2025). The one 2026 federated paper with different action maps per agent (Wang, Yang, Su, single-timescale federated actor-critic) is arXiv-only. FAWM's combination of federated setting and different bodies is open in these two volumes.

### Cited Findings

**Paper card: Knowledge Diversion for Efficient Morphology Control and Policy Transfer (DivMorph). Fu Feng, Ruixiao Shi, Yucheng Xie, Jianlu Shen, Jing Wang, Xin Geng. ICML 2026. Venue verified (PMLR v306, feng26n).**
- Link: [PMLR page](https://proceedings.mlr.press/v306/feng26n.html).
- Summary: universal morphology control with a Transformer controller factorised by SVD into knowledge units; dynamic soft gating on task and morphology embeddings separates universal "learngenes" from morphology- and task-specific "tailors". Reports 3.3x better sample efficiency for cross-task transfer and 16.7x smaller single-agent deployment.
- Heterogeneity: robot morphology; one centralised training set.
- Relation to FAWM: CITE in the heterogeneous-bodies sentence. Opposite design: one universal controller for all bodies versus FAWM's private controller per body with a shared abstract map.

**Paper card: Cross-Embodiment Robot Foundation World Models with Latent Actions (LAC-WM). Huang Huang, Sriram Yenamandra, Arjun Majumdar, Elie Aljalbout, Tushar Nagarajan, Tsung-Yen Yang, Akshara Rai, Michael Rabbat, Li Fei-Fei, Jiajun Wu, Tingfan Wu, Franziska Meier. ICML 2026. Venue verified (PMLR v306, huang26bv).**
- Link: [PMLR page](https://proceedings.mlr.press/v306/huang26bv.html).
- Summary: a world model conditioned on a unified latent action space shared across embodiments. Beats an explicit-action world model by up to 46.7 percent on dexterous manipulation and 11.7 percent on a modified LIBERO; performance scales with the number of pretraining embodiments, while the explicit-action version degrades as embodiments are added.
- Heterogeneity: robot embodiment and action space; one centralised model.
- Relation to FAWM: MUST CITE. The paper's finding, that a shared abstraction across bodies must hide body-specific actions, is FAWM's design argument for a body-agnostic channel. Difference: they learn a latent action space from pooled video, FAWM uses an explicit coarse state channel and shares no data.

**Paper card: ECo-MoE: Embodiment-Conditioned Mixture of Experts Increases the Evolvability of Robots. Yibin Wang, Muhan Li, Zihan Guo, Sam Kriegman. ICML 2026. Venue verified (PMLR v306, wang26dk).**
- Link: [PMLR page](https://proceedings.mlr.press/v306/wang26dk.html).
- Summary: co-optimises a distribution of latent robot designs and a mixture of control experts gated by the design's latent coordinates; different body plans activate different expert combinations; pretrained experts can be plugged in.
- Relation to FAWM: optional cite for "controllers per body plan inside one shared structure". Centralised co-design, not federated.

**Paper card: Unifying Value Alignment and Assignment in Cross-Domain Offline Reinforcement Learning with Heterogeneous Datasets (V2A). Zhongjian Qiao, Jiafei Lyu, Chenjia Bai, Peisong Wang, Siyang Gao, Shuang Qiu. ICML 2026. Venue verified (PMLR v306, qiao26e).**
- Link: [PMLR page](https://proceedings.mlr.press/v306/qiao26e.html).
- Summary: cross-domain offline RL where source data come from several domains and several behaviour policies. Identifies value misassignment as the failure that misleads data filtering, and proposes V2A combining dynamics alignment, value alignment and value assignment.
- Heterogeneity: dynamics shift between source and target; all data pooled.
- Relation to FAWM: CITE as the ICML 2026 offline cross-dynamics transfer paper. They filter raw transitions from other domains; FAWM never sees other agents' transitions, only their abstract edges.

**Paper card: Transport or Discard: Robust Unbalanced Optimal Transport for Cross-Domain Policy Adaptation (ROOT). Wenyu Chen, Yujia Zhang, Wei Guo, Linli Ma, Yanbo Wang, Pinle Qin, Jianchao Zeng. ICML 2026. Venue verified (PMLR v306, chen26gd).**
- Link: [PMLR page](https://proceedings.mlr.press/v306/chen26gd.html).
- Summary: reweights source transitions by unbalanced optimal transport to the target so that kinematically infeasible source samples are discarded rather than forced onto the target support; weights decay exponentially with transport cost. D4RL dynamics-shift benchmarks.
- Relation to FAWM: CITE next to the reliability-weighted merge as the "discard unsupported foreign data" idea in the raw-transition setting. FAWM discards unsupported foreign edges.

**Paper card: Transfer Q-Learning with Composite MDP Structures (UCB-TQL). Jinhang Chai, Elynn Chen, Lin Yang. ICML 2025. Venue verified (PMLR v267, chai25b).**
- Link: [PMLR page](https://proceedings.mlr.press/v267/chai25b.html).
- Summary: transition dynamics modelled as shared low-rank structure plus sparse task-specific deviation. UCB-TQL transfers from a source task and gets regret O~(sqrt(e H^5 N)) on the target, independent of ambient dimension, where e counts sparse differences.
- Relation to FAWM: CITE as the ICML 2025 theory for "tasks share core dynamics but differ in sparse ways". FAWM's shared channel plays the role of the shared low-rank part; the private controllers play the sparse part.

**arXiv-only, heterogeneous action maps in federated RL (venue not found).**
- Collaborative Yet Personalized Policy Training: Single-Timescale Federated Actor-Critic. Leo Muxing Wang, Pengkun Yang, Lili Su. [arXiv 2605.14423](https://arxiv.org/abs/2605.14423). Shared low-dimensional linear representation (trunk), private critic heads and actors; finite-time convergence with linear speedup under Markovian sampling; PPO experiments on federated Hopper-v5 with heterogeneous action maps. The closest preprint to FAWM's "shared abstraction, private controller" split, but shares parameters.
- Heterogeneous Federated RL Using Wasserstein Barycenters (FedWB). Luiz Pereira, M. Hadi Amini. [arXiv 2506.15825](https://arxiv.org/abs/2506.15825). Fuses DQN weights by Wasserstein barycenters; CartPole with different pole lengths; qualitative result only.

**Non-ICML 2025-2026 heterogeneous federated RL with a verified venue.**
- FedGuide: Diffusion Prior Alignment and Value Baseline Guidance for Heterogeneous Federated RL. Zhilin He, Gauri Joshi. CoRL 2026 spotlight (arXiv comment; [arXiv 2609.18964](https://arxiv.org/abs/2609.18964)). Clients share diffusion behaviour priors fused by an optimal-transport mixture of experts instead of averaging policies; better client-average and worst-round returns under heterogeneity. Environment heterogeneity, one body.
- FedHPD: Heterogeneous Federated RL via Policy Distillation. [arXiv 2502.00870](https://arxiv.org/abs/2502.00870), extended abstract at AAMAS 2025 (arXiv comment). Black-box agents share action probability distributions on public states. Different network architectures, one body.
- Provably Robust Federated Reinforcement Learning. Minghong Fang, Xilong Wang, Neil Zhenqiang Gong. The Web Conference 2025 (arXiv comment; [arXiv 2502.08123](https://arxiv.org/abs/2502.08123)). Ensemble of global policies with majority vote or geometric median against a new "Normalized" attack on Byzantine-robust aggregation.

## Key question 4: Any ICML 2025/2026 paper that merges graphs, maps or topological models from several agents?

### Takeaway
No. The two volumes contain no paper in which several RL agents each build a graph or map and a server or peer merges them. The nearest items are: (a) AQM (ICML 2026), a single-agent sparse topological graph for offline goal-conditioned navigation that prunes edges at test time when observed traversal time exceeds a quasimetric budget; (b) Fed-Kalter (ICML 2026), federated graph learning that aggregates only structural GNN parameters across clients, which is about training GNNs on distributed graph data and not about merging maps; (c) WorMI (ICML 2025), which fuses several neural world models at test time. Multi-robot map merging work exists in robotics venues (collaborative SLAM, topological map merging for exploration), not at ICML 2025/2026. For FAWM this means the graph-merge contribution has no direct ICML competitor; the related-work paragraph should cite AQM for edge pruning and point to the robotics literature for map merging.

### Cited Findings

**Paper card: Adaptive Quasimetric Mapping: Principled Topological Abstraction for Robust Offline Goal-Conditioned Navigation (AQM). Anthony Kobanda, Waris Radji, Odalric-Ambrym Maillard, Remy Portelas. ICML 2026. Venue verified (PMLR v306, kobanda26a).**
- Link: [PMLR page](https://proceedings.mlr.press/v306/kobanda26a.html).
- Summary: learns a time-to-reach quasimetric from offline data, builds a sparse cover of the dataset support as a greedy dominating-set approximation, and at test time prunes graph edges whose observed traversal time exceeds a budget derived from the quasimetric, which enables zero-shot replanning after topological changes such as new obstacles. Up to 100x fewer keypoints than prior graph methods at competitive performance; classical and video-game-like navigation benchmarks.
- Relation to FAWM: MUST CITE and compare in the graph paragraph (the sibling note graph_planning_offline_gcrl.md may already card it; keep one card). Shared idea: a sparse topological graph with edges validated against observed step costs. Differences: single agent, single body, learned quasimetric for edge weights; FAWM uses the shared channel and observed transitions, and merges graphs from several bodies. AQM's test-time pruning is the single-agent cousin of FAWM's cross-sender edge check.

**Paper card: Federated Graph Learning via Structure-Aware Fusion Using a Kalman Framework with Learnable Dynamics (Fed-Kalter). Bisheng Tang, Xiaojun Chen. ICML 2026. Venue verified (PMLR v306, tang26b).**
- Link: [PMLR page](https://proceedings.mlr.press/v306/tang26b.html).
- Summary: federated graph learning (GNN training on client-held graphs) with a Kalman-style graph convolution that treats structural embeddings as latent states; only structural parameters are aggregated globally. 16 graph classification datasets.
- Relation to FAWM: DIFFERS. Listed to close the question: "federated graph" at ICML 2026 means distributed GNN training, not merging maps built by RL agents. Do not cite as related work unless a reviewer raises it.

**Cross-reference.** WorMI (ICML 2025, carded under Key question 2) is the only ICML 2025/2026 paper that fuses several independently learned world models, and it does so with neural attention in one agent. Graph planners GAS (ICML 2025), TTGS and ALPS (ICML 2026) build one graph from one dataset and are carded in graph_planning_offline_gcrl.md.

## Standard earlier references (outside the ICML 2025/2026 scope)

All venues verified on the publisher page unless stated.

- Federated Deep Reinforcement Learning (FedRL). Hankz Hankui Zhuo, Wenfeng Feng, Yufeng Lin, Qian Xu, Qiang Yang. arXiv 1901.08277, first posted January 2019, v3 February 2020; arXiv only, no peer-reviewed venue found. Grid-world and Text2Action; agents do not share observations. [arXiv](https://arxiv.org/abs/1901.08277).
- Finite-Time Analysis of Distributed TD(0) with Linear Function Approximation on Multi-Agent Reinforcement Learning. Thinh Doan, Siva Maguluri, Justin Romberg. ICML 2019 (PMLR v97, doan19a). Consensus TD(0) over a time-varying network. [PMLR](https://proceedings.mlr.press/v97/doan19a.html).
- Fault-Tolerant Federated Reinforcement Learning with Theoretical Guarantee (FedPG-BR). Xiaofeng Fan, Yining Ma, Zhongxiang Dai, Wei Jing, Cheston Tan, Bryan Kian Hsiang Low. NeurIPS 2021. Byzantine-robust federated policy gradient with sample efficiency growing in the number of agents. [NeurIPS](https://papers.nips.cc/paper/2021/hash/080acdcce72c06873a773c4311c2e464-Abstract.html).
- Federated Reinforcement Learning: Techniques, Applications, and Open Challenges. Jiaju Qi, Qihao Zhou, Lei Lei, Kan Zheng. Intelligence and Robotics 1(1):18-57, 2021 (arXiv comment). The standard survey; horizontal versus vertical FRL. [arXiv 2108.11887](https://arxiv.org/abs/2108.11887).
- Federated Reinforcement Learning with Environment Heterogeneity (QAvg, PAvg). Hao Jin, Yang Peng, Wenhao Yang, Shusen Wang, Zhihua Zhang. AISTATS 2022 (PMLR v151, jin22a). n agents with different transitions learn one policy without sharing trajectories; convergence to a suboptimal point whose gap grows with heterogeneity; personalisation by environment embeddings. [PMLR](https://proceedings.mlr.press/v151/jin22a.html).
- Federated Reinforcement Learning: Linear Speedup Under Markovian Sampling. Sajad Khodadadian, Pranay Sharma, Gauri Joshi, Siva Theja Maguluri. ICML 2022 (PMLR v162, khodadadian22a). Federated on-policy TD, off-policy TD and Q-learning with Markov noise and local steps; linear speedup in N. [PMLR](https://proceedings.mlr.press/v162/khodadadian22a.html).
- The Blessing of Heterogeneity in Federated Q-Learning: Linear Speedup and Beyond. Jiin Woo, Gauri Joshi, Yuejie Chi. ICML 2023 (PMLR v202, woo23a); long version JMLR 26, 2025. Importance averaging weighted by visitation; agents need only collectively cover the state-action space. [PMLR](https://proceedings.mlr.press/v202/woo23a.html).
- Federated Q-Learning: Linear Regret Speedup with Low Communication Cost. Zhong Zheng, Fengyu Gao, Lingzhou Xue, Jing Yang. ICLR 2024 (iclr.cc poster 18180 and proceedings page). FedQ-Hoeffding and FedQ-Bernstein; regret O~(sqrt(H^4 S A M T)) and O~(sqrt(H^3 S A M T)); communication O(M^2 H^4 S^2 A log(T/M)). [ICLR proceedings](https://proceedings.iclr.cc/paper_files/paper/2024/hash/fe318a2b6c699808019a456b706cd845-Abstract-Conference.html).
- Federated Offline Reinforcement Learning: Collaborative Single-Policy Coverage Suffices (FedLCB-Q). Jiin Woo, Laixi Shi, Gauri Joshi, Yuejie Chi. ICML 2024 (PMLR v235, woo24b). Pessimistic federated Q-learning; only collective coverage of the optimal policy is needed. The nearest earlier paper to FAWM's "disjoint offline datasets covering different regions" premise, with Q-tables instead of graphs. [PMLR](https://proceedings.mlr.press/v235/woo24b.html).
- Momentum for the Win: Collaborative Federated Reinforcement Learning across Heterogeneous Environments. Han Wang, Sihong He, Zhili Zhang, Fei Miao, James Anderson. ICML 2024 (PMLR v235, wang24v). FedSVRPG-M and FedHAPG-M converge to a stationary point of the average performance for any heterogeneity level. [PMLR](https://proceedings.mlr.press/v235/wang24v.html).
- The Sample-Communication Complexity Trade-off in Federated Q-Learning. Sudeep Salgia, Yuejie Chi. NeurIPS 2024 oral. Any linear-speedup federated Q-learning needs communication of order 1/(1-gamma); Fed-DVR-Q is order-optimal in both. [NeurIPS](https://proceedings.neurips.cc/paper_files/paper/2024/hash/45fc4a0da7e7f6fbabaabe2d20a441d1-Abstract.html).

Gap statement for the paper. Across these references and the two ICML volumes, the shared object is always a Q-function, a policy, a model's parameters, or sufficient statistics of one of these. FAWM's shared object is an abstract graph over a body-agnostic channel, a few KB per agent, merged by union with reliability weights, with the low-level controller kept private per body. No paper above does this.
