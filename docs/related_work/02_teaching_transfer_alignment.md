# Related work search 2: teaching, transfer across bodies, map merging, representation alignment

Gathered 2026-12-15 by a search agent; items checked on arXiv, PMLR, AAAI, IEEE/ACM listings, Crossref, PMC or GitHub by the agent. Not yet checked by a person (rule 5). Caveats at the end.

"Overlap" = what shared experience two agents must have for the method to work. "Baseline fit" is for our setting: four agents, offline data from one maze quadrant each, bodies point / ant / humanoid, server only.

## 1. Teacher-student, action advising, policy distillation

1. Torrey, L., Taylor, M. E. Teaching on a budget: agents advising agents in reinforcement learning. AAMAS 2013, pp. 1053-1060. https://dl.acm.org/doi/10.5555/2484920.2485086 (listing confirmed; abstract page returned 403). Action advice under a budget; teacher is expert on the student's task and sees its state; same action set. Baseline fit: no.
2. da Silva, F. L., Glatt, R., Costa, A. H. R. Simultaneously learning and advising in multiagent reinforcement learning. AAMAS 2017, pp. 1100-1108. https://ifmas.csc.liv.ac.uk/Proceedings/aamas2017/pdfs/p1100.pdf . Code: https://github.com/f-leno/AdHoc_AAMAS-17 . Peer advice while learning; same task and spaces; advisor must have visited the queried state. Baseline fit: weak unless advice is lifted to subgoals.
3. Omidshafiei, S., Kim, D.-K., Liu, M., Tesauro, G., Riemer, M., Amato, C., Campbell, M., How, J. P. Learning to teach in cooperative multiagent reinforcement learning. AAAI 2019. https://arxiv.org/abs/1805.07830 , https://ojs.aaai.org/index.php/AAAI/article/view/4570 . Learned when-and-what to advise; agents act together online. Baseline fit: no (online, co-present).
4. Fachantidis, A., Taylor, M. E., Vlahavas, I. Learning to teach reinforcement learning agents. arXiv 2017; DOI 10.3390/make1010002. https://arxiv.org/abs/1707.09079 . Budgeted advice to heterogeneous students; same action set. Baseline fit: no.
5. Kim, D.-K., Liu, M., Omidshafiei, S., Lopez-Cot, S., Riemer, M., Habibi, G., Tesauro, G., Mourad, S., Campbell, M., How, J. P. Learning hierarchical teaching policies for cooperative agents. AAMAS 2020. https://arxiv.org/abs/1903.03216 . Temporally extended advice; abstract says it transfers to teammates with different tasks and heterogeneous action spaces. Online, co-present. Baseline fit: closest advising method; inspiration for "subgoal advice via server".
6. Ilhan, E., Gow, J., Perez-Liebana, D. Teaching on a budget in multi-agent deep reinforcement learning. IEEE CoG 2019. https://arxiv.org/abs/1905.01357 ; and Action advising with advice imitation in deep reinforcement learning. arXiv 2021 (venue unverified). https://arxiv.org/abs/2104.08441 . Decentralised peers, novelty-based roles, 2021 adds cloning of received advice. Same body. Baseline fit: no.
7. Guo, Y., Campbell, J., Stepputtis, S., Li, R., Hughes, D., Fang, F., Sycara, K. Explainable action advising for multi-agent reinforcement learning. ICRA 2023. https://arxiv.org/abs/2211.07882 . Baseline fit: no.
8. Sivakumar, K. P., Zhang, Y., Bell, Z., Nivison, S., Zavlanos, M. M. Transfer reinforcement learning in heterogeneous action spaces using subgoal mapping. arXiv Oct 2024, preprint. https://arxiv.org/abs/2410.14484 . Learned mapping from expert subgoal sequences to learner subgoal sequences, trained over a task distribution; different action spaces. Needs paired task experience. Baseline fit: yes, as "subgoal-level transfer across bodies", but the quadrant split denies the paired experience it needs.
9. Clark, E., Ryu, K., Mehr, N. Adaptive teaching in heterogeneous agents: balancing surprise in sparse reward scenarios. L4DC 2024. https://arxiv.org/abs/2405.14199 . Demonstrations shaped to student capability. Baseline fit: weak.
10. Rusu, A. A., et al. Policy distillation. ICLR 2016. https://arxiv.org/abs/1511.06295 . Parisotto, E., Ba, J. L., Salakhutdinov, R. Actor-Mimic. ICLR 2016. https://arxiv.org/abs/1511.06342 . Teacher action distributions on teacher states; same action set implicit. Baseline fit: only at a body-agnostic subgoal layer.
11. Surveys: da Silva, F. L., Costa, A. H. R. A survey on transfer learning for multiagent reinforcement learning systems. JAIR 64 (2019) 645-703. https://jair.org/index.php/jair/article/view/11396 . da Silva, F. L., Warnell, G., Costa, A. H. R., Stone, P. Agents teaching agents: a survey on inter-agent transfer learning. JAAMAS 2020, DOI 10.1007/s10458-019-09430-0.

## 2. Skill, option or subgoal sharing between agents

12. Yang, J., Borovikov, I., Zha, H. Hierarchical cooperative multi-agent reinforcement learning with skill discovery. AAMAS 2020. https://arxiv.org/abs/1912.03558 . Per-agent skills, online, homogeneous. Baseline fit: no.
13. Jeon, J., Kim, W., Jung, W., Sung, Y. MASER: multi-agent RL with subgoals generated from experience replay buffer. ICML 2022. https://arxiv.org/abs/2206.10607 . Subgoals from a shared replay buffer (raw pooling), homogeneous SMAC. Baseline fit: no.
14. Yang, M., Yang, Y., Lu, Z., Zhou, W., Li, H. Hierarchical multi-agent skill discovery. NeurIPS 2023. https://neurips.cc/virtual/2023/poster/70014 . Online. Baseline fit: no.
15. Zhang, F., et al. Discovering generalizable multi-agent coordination skills from multi-task offline data (ODIS). ICLR 2023. https://iclr.cc/virtual/2023/poster/11262 . Code: https://github.com/LAMDA-RL/ODIS . Offline skills from pooled data; homogeneous. Baseline fit: partial (offline skill reference).
16. Ge, Y., et al. Lightweight learner for shared knowledge lifelong learning. TMLR 2023. https://arxiv.org/abs/2305.15591 . Code: https://github.com/gyhandy/Shared-Knowledge-Lifelong-Learning . Task modules plus anchors in a shared latent space; disjoint tasks; supervised, not RL. Template only.
17. Fan, F. X., Ma, Y., Dai, Z., Tan, C., Low, B. K. H., Wattenhofer, R. FedHQL: federated heterogeneous Q-learning. arXiv 2023, preprint. https://arxiv.org/abs/2301.11135 . Black-box agents with different architectures, no raw trajectories; same environment and action space. Baseline fit: federated-heterogeneous-model reference after swapping the shared environment for a shared subgoal space.
18. Zhuo, H. H., Feng, W., Lin, Y., Xu, Q., Yang, Q. Federated deep reinforcement learning. arXiv 2019. https://arxiv.org/abs/1901.08277 . Noised model-update sharing; same task. Weak.
19. Fu, Y., Zhong, L., Li, Z., Di, X. Federated hierarchical RL for adaptive traffic signal control. arXiv 2025. https://arxiv.org/abs/2504.05553 . Grouping plus FedAvg, not HRL. Recent "federated skill" arXiv hits (2606.03143, 2610.21348, 2611.33707) are about LLM-agent skill documents; unverified.

## 3. Cross-morphology transfer of high-level knowledge

20. Hejna, D. J., Abbeel, P., Pinto, L. Hierarchically decoupled imitation for morphological transfer. ICML 2020. https://arxiv.org/abs/2003.01709 , https://proceedings.mlr.press/v119/hejna20a.html . Site: https://sites.google.com/berkeley.edu/morphology-transfer . High-level policy transfers across morphologies; low level per body, complex body's low level imitates the simple body's; KL-regularised high-level fine-tuning. Both bodies train on the same waypoint task in the same xy goal space (PointMass to Ant maze, from PDF snippet). Online. Baseline fit: strongest conceptual match; needs an offline variant.
21. Tirumala, D., et al. Exploiting hierarchy for learning and transfer in KL-regularized RL. arXiv 2019. https://arxiv.org/abs/1903.07438 . High-level and default policies transfer across bodies by hiding body info from the high level. Secondary.
22. Devin, C., Gupta, A., Darrell, T., Abbeel, P., Levine, S. Learning modular neural network policies for multi-task and multi-robot transfer. ICRA 2017. https://arxiv.org/abs/1609.07088 . Task module shared across robots, robot module shared across tasks; zero-shot to unseen pairs; needs a robot-task training grid. Baseline fit: yes; server aggregates the task module. Fails by design with no shared quadrant: a clean negative control.
23. Christen, S., Jendele, L., Aksan, E., Hilliges, O. Learning functionally decomposed hierarchies for continuous control tasks with path planning (HiDe). IEEE RA-L 6(2), 2021. https://arxiv.org/abs/2002.05954 . Planner layer transfers across agents of different hierarchies; ball, ant, 17-DoF humanoid in mazes (from PDF snippets). Baseline fit: yes; closest published setup with our three bodies.
24. Abe, H., Osa, T., Mukuta, Y., Harada, T. Cross-embodiment offline RL for heterogeneous robot datasets. ICLR 2026. https://arxiv.org/abs/2602.18025 . Pooled offline data from 16 platforms. Centralised reference.
25. Wang, T., Bhatt, D., Wang, X., Atanasov, N. Cross-embodiment robot manipulation skill transfer using latent space alignment. arXiv 2024. https://arxiv.org/abs/2406.01968 . Code: https://github.com/ExistentialRobotics/cross_embodiment_transfer . Latent-space policy; target trains encoders and decoders with adversarial, cycle and latent-dynamics losses. Possible for aligning body encoders to a shared latent goal space.
26. Xu, M., Xu, Z., Chi, C., Veloso, M., Song, S. XSkill: cross embodiment skill discovery. CoRL 2023. https://proceedings.mlr.press/v229/xu23a.html . Vision, manipulation. Weak.

Data: Park, S., Frans, K., Eysenbach, B., Levine, S. OGBench: benchmarking offline goal-conditioned RL. ICLR 2025. https://arxiv.org/abs/2410.20092 , https://github.com/seohongpark/ogbench (MIT).

## 4. Multi-robot map merging and shared topological maps

27. Huang, W. H., Beevers, K. R. Topological map merging. IJRR 24(8), 601-613, 2005. DOI 10.1177/0278364905056348. Merges topological maps on overlapping areas via common subgraphs (described by item 29; abstract not read directly). The classical statement that map sharing needs overlap.
28. Chang, H. J., Lee, C. S. G., Hu, Y. C., Lu, Y.-H. Multi-robot SLAM with topological/metric maps. IROS 2007, pp. 1467-1472. Maps fuse by one edge when robots meet.
29. Yu, S., Fu, C., Gostar, A. K., Hu, M. A review on map-merging methods for typical map types in multiple-ground-robot SLAM solutions. Sensors 20(23), 6988, 2020. https://pmc.ncbi.nlm.nih.gov/articles/PMC7730201 . Overlap is essential for most methods; relative poses measured at rendezvous or estimated from the maps.
30. Saeedi, S., Trentini, M., Seto, M. L., Li, H. Multiple-robot simultaneous localization and mapping: a review. J. Field Robotics 33(1), 3-46, 2016 (listing only).
31. Lajoie, P.-Y., Ramtoula, B., Chang, Y., Carlone, L., Beltrame, G. DOOR-SLAM. IEEE RA-L 5(2), 2020. https://arxiv.org/abs/1909.12198 . Code: https://github.com/MISTLab/DOOR-SLAM .
32. Tian, Y., Chang, Y., Herrera Arias, F., Nieto-Granda, C., How, J. P., Carlone, L. Kimera-Multi. IEEE T-RO 2022. https://arxiv.org/abs/2106.14386 .
33. Lajoie, P.-Y., Beltrame, G. Swarm-SLAM. IEEE RA-L 9(1), 2024. https://arxiv.org/abs/2301.06230 . Code: https://github.com/MISTLab/Swarm-SLAM .
34. Chang, Y., Hughes, N., Ray, A., Carlone, L. Hydra-Multi: collaborative online construction of 3D scene graphs with multi-robot teams. IROS 2023. https://arxiv.org/abs/2304.13487 . Central station fuses partial scene graphs; heterogeneous sensors; needs inter-robot loop closures.

All require spatial overlap (loop closures or rendezvous). With four quadrants the only overlap is the boundary margin. This is the classical reason a shared map cannot be stitched without boundary data, and it is why our merge works in the shared x-y channel: the channel supplies the correspondence that SLAM must otherwise measure.

## 5. Representation alignment between agents with different observation spaces

35. Gupta, A., Devin, C., Liu, Y., Abbeel, P., Levine, S. Learning invariant feature spaces to transfer skills with reinforcement learning. ICLR 2017. https://arxiv.org/abs/1703.02949 . Invariant feature space between bodies; both must have learned common proxy skills; states paired by time or DTW. Baseline fit: the baseline that shows failure without overlap.
36. Wulfmeier, M., Posner, I., Abbeel, P. Mutual alignment transfer learning. CoRL 2017. https://arxiv.org/abs/1707.07907 . Same task in both domains. No.
37. Kim, K., Gu, Y., Song, J., Zhao, S., Ermon, S. Domain adaptive imitation learning (DAIL, GAMA). ICML 2020. https://arxiv.org/abs/1910.00105 . Needs an alignment task set in both domains; identifiability needs alignability. Partial.
38. Raychaudhuri, D. S., Paul, S., van Baar, J., Roy-Chowdhury, A. K. Cross-domain imitation from observations. ICML 2021. https://arxiv.org/abs/2105.10037 . Same task in both domains. Partial.
39. Zhu, R., Dai, T., Celiktutan, O. Cross domain policy transfer with effect cycle-consistency. ICRA 2024. https://arxiv.org/abs/2403.02018 .
40. Watahiki, H., Iwase, R., Unno, R., Tsuruoka, Y. Cross-domain policy transfer by representation alignment via multi-domain behavioral cloning. CoLLAs 2024 (oral). https://arxiv.org/abs/2407.16912 . Code: https://github.com/hwatahiki/portable-latent-policy . Shared latent state and abstract policy; MMD alignment on proxy tasks from each domain; cross-morphology shown. Baseline fit: yes; the modern Gupta 2017 with code; needs proxy tasks in all domains.
41. Moschella, L., Maiorca, V., Fumero, M., Norelli, A., Locatello, F., Rodola, E. Relative representations enable zero-shot latent space communication. ICLR 2023. https://arxiv.org/abs/2209.15430 . Samples represented by similarity to an anchor set; across domains needs parallel anchors. Cheap way to compare per-body encoders given corresponding anchor states (boundary cells).
42. Jha, R., Zhang, C., Shmatikov, V., Morris, J. X. Harnessing the universal geometry of embeddings (vec2vec). NeurIPS 2025. https://arxiv.org/abs/2505.12540 . Code: https://github.com/rjha18/vec2vec . Unsupervised translation between embedding spaces, assumes both embed the same data distribution. The counter-position; the quadrant split breaks its assumption.
43. Serrano, S. A., Martinez-Carranza, J., Sucar, L. E. Knowledge transfer for cross-domain reinforcement learning: a systematic review. IEEE Access 12, 2024. https://arxiv.org/abs/2404.17687 .

## Agent's five strongest candidate baselines

1. Hejna et al. 2020 (HDI): shared high level, body-specific low level in point-to-ant mazes. Needs an offline variant: per-client HIQL low level, server-side high level over x-y subgoals.
2. Devin et al. 2017 (modular policies): server aggregates the task module, body module local. Built-in negative control for disjoint quadrants.
3. Christen et al. 2021 (HiDe): planner-layer transfer with ball, ant, humanoid. Adapt by training the planner from pooled subgoal transitions only.
4. Watahiki et al. 2024 (multi-domain BC alignment, code): shared latent state via proxy tasks; use the quadrant-boundary corridor as the proxy task; measures how much overlap alignment needs.
5. Sivakumar et al. 2024 (subgoal mapping across action spaces): the only advising method at subgoal level between action spaces; needs expert demos of shared tasks.
Also FedHQL (17) and ODIS (15) as references.

## Three clearest statements that alignment needs overlapping experience

1. Gupta et al. 2017, Sec. 3.2 and 3.3.1: agents must both have learned the proxy task; states paired by time step in the two proxy domains.
2. Kim et al. 2020 (DAIL), Sec. 2 to 4: assumes an alignment task set with demonstrations from both domains; MDPs alignable only if reductions exist; identifiability of the map requires alignability.
3. Moschella et al. 2023, Sec. 3.1: relative representations need a fixed anchor set and, across domains, parallel anchors via a partial correspondence.
Robotics analogue: Yu et al. 2020, map merging relies on overlapping areas or a measured relative pose.

## Gaps and caveats

- No paper combines server-mediated sharing, offline per-agent data, heterogeneous bodies and a shared subgoal space. Closest pieces: 20, 22, 23 (bodies and hierarchy, online, co-located) and 17 (federated, heterogeneous models, same environment).
- "Subgoal sharing" and "goal-space sharing" in MARL returned only homogeneous online work (13, 14).
- Torrey and Taylor 2013 and Huang and Beevers 2005 confirmed by listings and secondary descriptions only. Venue of Ilhan 2021 unverified. Items 18, 19, 36, 42 abstract-level only. Environments for Hejna 2020 and agents for Christen 2021 from PDF snippets.
