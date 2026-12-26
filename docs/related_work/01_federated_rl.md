# Related work search 1: federated RL across heterogeneous agents

Gathered 2026-12-15 by a search agent; every item was checked on its arXiv, PMLR, ICLR/NeurIPS, MDPI or GitHub page by the agent. Not yet checked by a person (rule 5). Flagged items at the end are the ones the agent could not fully verify.

Target setting for the "baseline fit" lines: four agents, each with offline data from one quadrant of one maze, different bodies (point, ant, humanoid), server-only communication.

Key finding: no verified paper federates policies across robots with different morphologies (different observation or action dimensions). Every federated RL paper found assumes shared state and action spaces; heterogeneity is in dynamics, rewards, initial states, data quality or state-space region. The closest formal match to "one quadrant per client" is Jin et al. 2024, Federated Control in MDPs (4.1), tabular only.

## 1. Federated RL that averages policies, values or Q; heterogeneous environments; personalised FRL

1.1 Hao Jin, Yang Peng, Wenhao Yang, Shusen Wang, Zhihua Zhang. Federated Reinforcement Learning with Environment Heterogeneity. AISTATS 2022, PMLR 151:18-37. https://proceedings.mlr.press/v151/jin22a.html , https://arxiv.org/abs/2204.02634
- Comms: Q tables (QAvg) or policy parameters (SoftPAvg, ProjPAvg, DQNAvg, DDPGAvg) averaged at the server; no trajectories. Environment-embedding personalisation heuristic.
- Homogeneity: same network, same state and action spaces; different transition kernels. Converges to a suboptimal point whose gap grows with heterogeneity.
- Code: https://github.com/pengyang7881187/FedRL (tabular RandomMDP, WindyCliff; DQNAvg, DDPGAvg on CartPole, Acrobot, HalfCheetah, Hopper; old PyTorch).
- Baseline fit: the de facto naive-averaging baseline. Online; identical nets. Our `fedavg_high` and `qavg` arms are the offline adaptation (policy-only and value-only averaging).

1.2 Zhijie Xie, S.H. Song. FedKL: Tackling Data Heterogeneity in Federated Reinforcement Learning by Penalizing KL Divergence. IEEE JSAC 2023 (DOI 10.1109/JSAC.2023.3242734 on arXiv page; volume and pages unverified). https://arxiv.org/abs/2204.08125
- Comms: policy synchronised and aggregated; local objective adds a KL penalty to the global policy and a per-round change penalty.
- Homogeneity: same network and spaces; heterogeneity in initial states and dynamics. Code: none found.
- Baseline fit: one extra loss term on top of 1.1.

1.3 Jiin Woo, Gauri Joshi, Yuejie Chi. The Blessing of Heterogeneity in Federated Q-Learning: Linear Speedup and Beyond. ICML 2023. https://arxiv.org/abs/2305.10697
- Comms: local Q estimates, periodically averaged; asynchronous variant with importance averaging by visitation.
- Homogeneity: one shared MDP; heterogeneity in behaviour policies and coverage, agents need only collectively cover the space. Tabular. Code: none found.
- Baseline fit: theory for "each client covers one quadrant"; tabular only.

1.4 Chenyu Zhang, Han Wang, Aritra Mitra, James Anderson. Finite-Time Analysis of On-Policy Heterogeneous Federated Reinforcement Learning. ICLR 2024. https://arxiv.org/abs/2401.15273
- Comms: linear function-approximation parameters (FedSARSA), averaged. Same features and spaces; rewards and transitions may differ. Third-party JAX implementation: https://github.com/pmangold/fed-sarsa (arXiv 2512.17688; not opened).
- Baseline fit: online, linear; weak fit.

1.5 Han Wang, Sihong He, Zhili Zhang, Fei Miao, James Anderson. Momentum for the Win: Collaborative Federated Reinforcement Learning across Heterogeneous Environments. ICML 2024, PMLR 235:50530-50560. https://proceedings.mlr.press/v235/wang24v.html , https://arxiv.org/abs/2405.19499
- Comms: momentum policy-gradient updates (FedSVRPG-M, FedHAPG-M). Same parameterisation and spaces; arbitrary environment heterogeneity. Code: none found. Online.

1.6 Hei Yi Mak, Flint Xiaofeng Fan, Luca A. Lanzendoerfer, Cheston Tan, Wei Tsang Ooi, Roger Wattenhofer. CAESAR: Enhancing Federated RL in Heterogeneous MDPs through Convergence-Aware Sampling with Screening. AAMAS 2024 ALA workshop; arXiv 2403.20156. https://arxiv.org/abs/2403.20156
- Comms: value functions; server-side convergence-aware sampling and screening. Tabular GridWorld, FrozenLake. Code: https://github.com/hughiemak/CAESAR
- Baseline fit: tabular only.

1.7 Leo Muxing Wang, Pengkun Yang, Lili Su. On the Convergence Rates of Federated Q-Learning across Heterogeneous Environments. arXiv 2409.03897 (v3 May 2026, no venue). https://arxiv.org/abs/2409.03897
- Local Q estimates averaged every E steps; E greater than 1 causes a fundamental degradation under heterogeneity. Tabular. Theory reference.

1.8 Guojun Xiong, Shufan Wang, Daniel Jiang, Jian Li. On the Linear Speedup of Personalized Federated Reinforcement Learning with Shared Representations. ICLR 2025. https://arxiv.org/abs/2411.15014
- Comms: shared representation parameters averaged; per-agent head stays local. CliffWalking, CartPole with 10 pole lengths, Acrobot, Hopper. Baselines named: FedDQN, FedQ-K, LFRL, PerDQNAvg, FedAsynQ-ImAvg. Code: none found.
- Baseline fit: "shared trunk, personal head" is the most natural averaging design for different bodies if the trunk is fed a body-agnostic input (position). Online; reimplementation needed.

1.9 Wenzheng Jiang, Ji Wang, Xiongtao Zhang, Weidong Bao, Cheston Tan, Flint Xiaofeng Fan. FedHPD: Heterogeneous Federated Reinforcement Learning via Policy Distillation. AAMAS 2025 extended abstract; full version arXiv 2502.00870. https://arxiv.org/abs/2502.00870 , https://aamas.csc.liv.ac.uk/Proceedings/aamas2025/pdfs/p2568.pdf
- Comms: action distributions on a server-built public state set (5k to 10k states); no weights. Agents may have different architectures (black-box). Same observation and action spaces required. CartPole, LunarLander, InvertedPendulum. Code: https://github.com/WinzhengKong/FedHPD (from paper footnote; not opened).
- Baseline fit: the only FRL baseline tolerating different networks. Different action spaces break it unless distillation is over a shared abstraction (a high-level subgoal policy conditioned on position). Natural comparator for an abstraction-sharing method.

1.10 Ukjo Hwang, Songnam Hong. Federated Reinforcement Learning in Heterogeneous Environments. arXiv 2507.14487 (July 2025, no venue). https://arxiv.org/abs/2507.14487 . Robust global objective, FedRQ tabular with expectile-loss deep extension. Code: none. Secondary.

1.11 Luiz Pereira, M. Hadi Amini. Heterogeneous Federated Reinforcement Learning Using Wasserstein Barycenters. arXiv 2506.15825 (June 2025, no venue). https://arxiv.org/abs/2506.15825 . DQN weights fused by Wasserstein barycenter; identical DQNs; CartPole variants. Code: none.

1.12 Zhilin He, Gauri Joshi. FedGuide: Diffusion Prior Alignment and Value Baseline Guidance for Heterogeneous Federated Reinforcement Learning. CoRL 2026 spotlight; arXiv 2609.18964. https://arxiv.org/abs/2609.18964
- Comms: each client uploads a diffusion behaviour-prior head; server returns a personalised OT mixture-of-experts prior; policies, critics and DICE baselines local (FedGuide-A variant averages policies). In-paper baselines: FedAvg, FedKL, federated DDPG, FedSVRPG-M. Explicitly assumes shared state and action spaces; "morphology" variants are parameter changes within one body. Bandit2D, Reacher, Hopper, Walker2D, HalfCheetah, MetaWorld10. Code link in paper: https://github.com/hhhhzl/fedguide (not opened).
- Baseline fit: strongest recent heterogeneous-FRL method on MuJoCo with a code link; online; shared dims required.

1.13 Yiran Pang, Zhen Ni, Xiangnan Zhong. Personalized Observation Normalization for Federated Reinforcement Learning in Simulation Environments with Heterogeneity. IJCNN 2025; arXiv 2605.27385. https://arxiv.org/abs/2605.27385 . FedAvg of policy parameters with local observation statistics; MuJoCo with heterogeneous dynamics; same body. Code: none.

1.14 Zengxia Guo, Bohui An, Zhongqi Lu. Approximated Behavioral Metric-based State Projection for Federated Reinforcement Learning. arXiv 2505.09959 (May 2025, no venue). https://arxiv.org/abs/2505.09959 . Shares a per-client state-projection function, not the policy; DeepMind Control. Unclear whether state spaces may differ. Code: none.

1.15 Feng Zhu, Robert W. Heath Jr., Aritra Mitra. Towards Fast Rates for Federated and Multi-Task Reinforcement Learning. CDC 2024; arXiv 2409.05291. https://arxiv.org/abs/2409.05291 . Bias-corrected policy gradients; reward heterogeneity; theory.

1.16 Jiin Woo, Gauri Joshi, Yuejie Chi. Exploration via Exploitation: The Blessing of Reward Diversity in Personalized Federated RL. arXiv 2611.12964 (Nov 2026, no venue). https://arxiv.org/abs/2611.12964 . Shared dynamics, personal rewards; tabular episodic; theory.

1.17 Survey: Jiaju Qi, Qihao Zhou, Lei Lei, Kan Zheng. Federated Reinforcement Learning: Techniques, Applications, and Open Challenges. Intelligence and Robotics 1(1):18-57, 2021. https://arxiv.org/abs/2108.11887 . Defines horizontal FRL (same spaces, separate environments) and vertical FRL (agents observe different parts of one environment). Our setting is horizontal in environment, vertical-like in coverage, and the body mismatch fits neither.

## 2. Federated RL or imitation for robots with different embodiments

No paper found that federates across different morphologies. All assume one embodiment or identical spaces.

2.1 Anurag Upadhyay, Xin Lu, Yashar Baradaranshokouhi, Jun Li, Yanguo Jing. F-DRL: Federated Dynamics Representation Learning for Robust Multi-Task Reinforcement Learning. Information (MDPI) 17(3):232, 2026. https://www.mdpi.com/2078-2489/17/3/232 . Shares a state encoder (about 7.7k parameters) plus a Gram fingerprint of latent dynamics; similarity-weighted aggregation; TD3 policy and buffer local; MetaWorld. Explicitly identical spaces; cross-embodiment stated as future work. Code: none.

2.2 Santiago Bou Betran, Alberta Longhini, Miguel Vasco, Yuchong Zhang, Danica Kragic. FLAME: A Federated Learning Benchmark for Robotic Manipulation. arXiv 2503.01729 (v2 Sep 2025). https://arxiv.org/abs/2503.01729 . Federated behaviour cloning over 160k demonstrations; embodiment differences not stated.

2.3 Biprodip Pal, Kaushik Roy, Yanming Zhu, Brendan Tidd, Alan Wee-Chung Liew, Peyman Moghadam. FedDRMan: Federated Subspace Guided Vision-Language-Action Policy Distillation for Non-IID Multi-Robot Manipulation. arXiv 2609.32239 (Sep 2026). https://arxiv.org/abs/2609.32239 . LIBERO; task non-IID. Code: none.

2.4 Zhekai Duan et al. Collective Robot Learning through Shared Motor Experience. arXiv 2612.22644 (Dec 2026). https://arxiv.org/abs/2612.22644 . Shares encoded motor experience (states, actions), not weights; pi0.5 and GR00T on LIBERO, RoboCasa365. Trajectory-level sharing; shared action space.

2.5 Zhuodong Liu et al. Modality-Decoupled Federated Learning for Privacy-Preserving Embodied Intelligence in 6G. IEEE Wireless Communications Magazine 2026; arXiv 2609.09591. https://arxiv.org/abs/2609.09591 . Communications-venue; weak fit.

2.6 Not federated, directly on the body problem: Haruki Abe, Takayuki Osa, Yusuke Mukuta, Tatsuya Harada. Cross-Embodiment Offline Reinforcement Learning for Heterogeneous Robot Datasets. ICLR 2026; arXiv 2602.18025. https://arxiv.org/abs/2602.18025 . Centralised offline RL over locomotion data from 16 platforms; gradient conflicts across morphologies; grouping by morphological similarity. Natural centralised reference for "offline RL across bodies".

## 3. Federated hierarchical or goal-conditioned RL; federated offline RL

No federated goal-conditioned RL paper found; no federated HRL paper with real option or subgoal hierarchies.

3.1 Desik Rengarajan, Nitin Ragothaman, Dileep Kalathil, Srinivas Shakkottai. Federated Ensemble-Directed Offline Reinforcement Learning (FEDORA). NeurIPS 2024; arXiv 2305.03097. https://arxiv.org/abs/2305.03097
- Comms: client policies and critics combined by ensemble at the server; local regularisation toward the federated policy and toward the local dataset; reported to beat offline RL on pooled data. Real mobile-robot demo. Same architecture (TD3-BC base); each client's data from a different behaviour policy. Code: https://github.com/DesikRengarajan/FEDORA (Flower-based and single-process; D4RL slices per client).
- Baseline fit: best-matched offline baseline: per-client static datasets, server only. Identical nets, so different bodies need a shared trunk with per-body adapters or padding.

3.2 Jiin Woo, Laixi Shi, Gauri Joshi, Yuejie Chi. Federated Offline Reinforcement Learning: Collaborative Single-Policy Coverage Suffices. ICML 2024, PMLR 235:53165-53201. https://proceedings.mlr.press/v235/woo24b.html , https://arxiv.org/abs/2402.05876
- Comms: local Q functions; importance averaging plus pessimistic penalty (FedLCB-Q). Requirement: local datasets collectively cover the optimal policy; each agent may cover only part of the space. Tabular. Code: none.
- Baseline fit: the theory statement for "four quadrants suffice".

3.3 Nan Qiao, Sheng Yue, Ju Ren, Yaoxue Zhang. FOVA: Offline Federated Reinforcement Learning with Mixed-Quality Data. IEEE/ACM ToN (accepted); arXiv 2512.02350. https://arxiv.org/abs/2512.02350 . Vote mechanism plus advantage-weighted regression. Code: none.

3.4 Nan Qiao, Sheng Yue. FORLER: Federated Offline Reinforcement Learning with Q-Ensemble and Actor Rectification. IEEE ICC 2026; arXiv 2602.02055. https://arxiv.org/abs/2602.02055 . Q-ensemble aggregation at server; benchmarks unverified. Code: none.

3.5 Haowen Lan, Nan Yang, Dong Yuan. A Structural Theory of Actor-Critic Decoupling in Federated Offline Reinforcement Learning. AAAI-27; arXiv 2612.08702. https://arxiv.org/abs/2612.08702 . Actor and critic should use different aggregation weights. Theory.

3.6 Yongjie Fu, Lingyun Zhong, Zifan Li, Xuan Di. Federated Hierarchical Reinforcement Learning for Adaptive Traffic Signal Control. arXiv 2504.05553. https://arxiv.org/abs/2504.05553 . "Hierarchical" = clustering for FedAvg; not HRL.

3.7 Saurabh Kumar, Pararth Shah, Dilek Hakkani-Tur, Larry Heck. Federated Control with Hierarchical Multi-Agent Deep Reinforcement Learning. NeurIPS 2017 HRL workshop; arXiv 1712.08266. https://arxiv.org/abs/1712.08266 . Not FedAvg; not a baseline.

## 4. Disjoint state-space coverage per client; federated navigation and map sharing

4.1 Hao Jin, Yang Peng, Liangyu Zhang, Zhihua Zhang. Federated Control in Markov Decision Processes. arXiv 2405.04026 (May 2024, no venue). https://arxiv.org/abs/2405.04026
- Setting: each agent is restricted to its own region of one state space. FedQ: agents send Q functions learned on augmented local MDPs; server averages over each agent's region and broadcasts V(s); agents treat out-of-region states as absorbing with terminal reward V. Variants FedQ-X, FedQ-SynQ with sample complexity and linear speedup. RandomMDP and WindyCliff with the state space split. Tabular; same body. Code: none.
- Baseline fit: the exact "quadrant per client" structure. The boundary-value broadcast is body-agnostic if values are indexed by maze position. Reimplement tabular on a discretised maze first, then port the boundary bootstrap into the deep offline learner.

4.2 Sreejeet Maity, Aritra Mitra. Learning from Unreliable Trajectories: Adversarially-Robust Federated Q-Learning. arXiv 2610.06918 (Oct 2026). https://arxiv.org/abs/2610.06918 . Robust aggregation; extension to heterogeneous partial coverage. Tabular. Code: none.

4.3 Boyi Liu, Lujia Wang, Ming Liu. Lifelong Federated Reinforcement Learning: A Learning Architecture for Navigation in Cloud Robotic Systems. IEEE RA-L 4(4):4555-4562, 2019; arXiv 1901.06455. https://arxiv.org/abs/1901.06455 . Robots upload navigation models; cloud knowledge fusion. Used as baseline name LFRL in 1.8. Code: none found.

4.4 Ye Lin Tun, Chu Myaet Thwal, Eui-Nam Huh, Choong Seon Hong. Beyond Easy Clients: Difficulty- and Improvement-Aware Aggregation for Federated Reinforcement Learning in Robot Navigation (FedDIA). arXiv 2611.25637 (Nov 2026). https://arxiv.org/abs/2611.25637 . Aggregation weights by improvement and difficulty; eight navigation clients; same robot. Code: none.

4.5 Shunyu Tian, Changyun Wei, Yajun Li, Ze Ji. FGRL: Federated Growing Reinforcement Learning for Resilient Mapless Navigation in Unfamiliar Environments. Applied Sciences 14(23):11336, 2024. https://www.mdpi.com/2076-3417/14/23/11336 . TD3 parameters weighted by growth rate; four UGVs, same LiDAR. Code: none.

4.6 Zhenyuan Yuan, Siyuan Xu, Minghui Zhu. Federated reinforcement learning for robot motion planning with zero-shot generalization. arXiv 2403.13245 (2024). https://arxiv.org/abs/2403.13245 . Cloud selects the best uploaded policy and broadcasts; learners adopt or keep. "Best-of-N" server rule.

4.7 Seongin Na, Tomas Roucek, Jiri Ulrich, Jan Pikman, Tomas Krajnik, Barry Lennox, Farshad Arvin. Federated Reinforcement Learning for Collective Navigation of Robotic Swarms (FLDDPG). arXiv 2202.01141 (2022; publication status unverified). https://arxiv.org/abs/2202.01141

4.8 Tiberiu-Ioan Szatmari, Abhishek Cauligi. Federated Multi-Agent Mapping for Planetary Exploration. arXiv 2404.02289 (v4 Mar 2026). https://arxiv.org/abs/2404.02289 . Implicit neural map trained federatedly; parameters, not raw maps. Map sharing, not policy learning.

## Agent's ranking of candidate baselines for our setting

1. FEDORA (3.1): only offline federated RL with public code and per-client static datasets. Needs identical nets; shared trunk with per-body adapters.
2. QAvg / PAvg / DDPGAvg (1.1) plus FedKL (1.2): the default naive-averaging comparators. Offline conversion = our fedavg_high and qavg arms.
3. FedQ, Federated Control in MDPs (4.1): the only method whose problem is "one region per agent". Body-agnostic if values are indexed by position. Pair with FedLCB-Q (3.2) for the coverage claim.
4. FedHPD (1.9): tolerates different networks; needs a shared abstraction to survive different action spaces; natural comparator for abstraction sharing.
5. FedGuide (1.12): strongest recent heterogeneous-FRL method on MuJoCo with four comparators in one codebase; online; shared dims.

Alternates: PFedRL shared trunk and personal head (1.8); CAESAR (1.6) for a tabular maze abstraction; FedDIA (4.4) and best-of-N selection (4.6) as cheap server rules.

## Flagged as not fully verified

FedKL's JSAC volume and pages; FORLER's benchmark list; existence of the FedGuide and FedHPD repos (URLs from paper text, not opened); FLDDPG's publication status.
