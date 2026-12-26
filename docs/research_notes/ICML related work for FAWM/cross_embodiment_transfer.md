# Cross-embodiment and cross-morphology transfer at ICML 2025 and ICML 2026

Scope: main-conference ICML 2025 (PMLR v267) and ICML 2026 (PMLR v306) papers that move knowledge between agents with different bodies, plus a few marked papers from other 2025/2026 venues that the ICML papers build on or that a reviewer will expect. Every paper below was verified on an official page (icml.cc poster page, proceedings.mlr.press, or arXiv abstract with venue cross-check). Where I could only confirm a paper from a community list or a reference list, I say so.

Research date: 2026-12-18. OpenReview forum pages were behind a browser check and could not be read; ICML poster pages, PMLR pages and arXiv abstracts were used instead. The PMLR v267 index could only be scanned for first authors A to Hu (the page is truncated by the fetch tool at about 480k characters); the rest of ICML 2025 was covered by targeted searches on icml.cc.

Frame of reference for "relates to our paper": a federated abstract world model (FAWM). Agents with different bodies (point and ant in OGBench mazes; a robot arm later) and disjoint experience each build an abstract graph over a shared situation channel (x-y position or object configuration), send only the graph, a server merges, and each agent plans on the merged graph and executes edges with its own private goal-conditioned controller. Mixed point+ant fleet: 0.86 success on medium maze vs 0.10 to 0.15 alone.

## Key question 1: Which ICML 2025 and 2026 papers transfer skills or plans between robot morphologies, and what shared space do they use?

### Takeaway
ICML 2026 has a real cluster of cross-embodiment papers (at least nine, two of them spotlights and one oral); every one bridges bodies with a learned shared representation (latent action space, unified vision-motion codes, morphology-conditioned Transformer or GNN weights, semantically aligned observation/action vectors) and shares data or parameters. ICML 2025 has no main-conference paper whose stated problem is transfer between robot morphologies; its closest papers transfer from human video to robots through latent actions or 3D point tracks, or transfer across dynamics shifts of one agent. No ICML paper in either year shares a discrete plan graph or goal graph between embodiments.

### Cited Findings

#### ICML 2026 (PMLR v306) cross-embodiment papers

**1. Cross-Embodiment Robot Foundation World Models with Latent Actions (LAC-WM)**
- First author and year: Huang Huang (Meta FAIR, Stanford), 2026. ICML 2026 poster. — [icml.cc poster 63978](https://icml.cc/virtual/2026/poster/63978); [arXiv 2610.10846](https://arxiv.org/abs/2610.10846)
- Claim as stated: "explicit action conditioning leads to disjoint action representations across embodiments"; LAC-WM, a world model conditioned on a learned latent action space shared across embodiments, fixes this and "scales positively with the number of pretraining embodiments, while EAC-WM's declines." — [arXiv 2610.10846](https://arxiv.org/abs/2610.10846)
- Method: learn one latent action space from videos of humans and several robots manipulating objects; train an action-conditioned video world model on that latent space instead of on each robot's motion labels; adapt to a new robot by mapping its actions into the latent space. — [icml.cc poster 63978](https://icml.cc/virtual/2026/poster/63978)
- Bridge: shared latent action space (learned). Shared across embodiments: pretraining data and world-model parameters.
- Benchmarks and baselines: dexterous manipulation tasks and a modified LIBERO; baseline is EAC-WM (explicit action-conditioned world model, same architecture). Up to +46.7 percent on dexterous manipulation and +11.7 percent on LIBERO over EAC-WM; pick-and-place success 82.4 to 92.0 percent in the lay summary. — [icml.cc poster 63978](https://icml.cc/virtual/2026/poster/63978)
- Claim phrasing and protocol: relative improvement over a matched baseline, plus a scaling curve over number of pretraining embodiments (the positive-vs-negative slope is the headline). No held-out-embodiment zero-shot number on the poster page.
- Relation to FAWM: must cite. Closest ICML paper to "shared world model across bodies." Differs: shared space is a learned latent action; ours is an explicit situation channel; they share parameters and video data, we share a graph. Their scaling-with-embodiments protocol is worth borrowing (success vs number of agents in the fleet).
- Note: the icml.cc page lists OpenReview id S30Y1sBz34; the community Robotics@ICML list gives nfxxgHgWiL for the same title. Check before citing the OpenReview link. — [Robotics @ ICML 2026](https://parvkpr.github.io/robotics-at-icml/)

**2. Per-Link Attention for Cross-Embodiment Graph-Conditioned Diffusion Policies (PLA-D)**
- First author and year: Oliver Y Chen (single author), 2026. ICML 2026. — [icml.cc 67520](https://icml.cc/virtual/2026/67520)
- Claim as stated: pooling a GNN's per-link embeddings into one morphology vector "discards node-level information"; a "seven-intervention conditioning audit" on two pipelines (5/5 seeds, p about 0.031 each) shows the pooled embedding does not act as a structured morphology code, defaulting to something that tracks actuation magnitude. — [icml.cc 67520](https://icml.cc/virtual/2026/67520)
- Method: encode each robot's kinematic tree with a GNN; feed per-node embeddings as a variable-length key/value sequence into the Transformer denoiser's cross-attention, with node-position embeddings and a padding mask. Reaches the pooled baseline's validation loss in under half the optimisation budget. — [icml.cc 67520](https://icml.cc/virtual/2026/67520)
- Bridge: kinematic graph of joints and links (GNN over joints) feeding a diffusion policy. Shared: policy parameters and data.
- Benchmarks and baselines: not named on the poster page; the main comparison is the pooled graph-embedding baseline. Gap: I could not read the paper PDF.
- Relation to FAWM: cite as the GNN-over-joints family and for its negative finding that a pooled morphology code does not encode morphology. Differs completely in mechanism.

**3. Knowledge Diversion for Efficient Morphology Control and Policy Transfer (DivMorph)**
- First author and year: Fu Feng, 2026. ICML 2026 poster. — [icml.cc poster 61886](https://icml.cc/virtual/2026/poster/61886); [arXiv 2512.09796](https://arxiv.org/abs/2512.09796)
- Claim as stated: "DivMorph enables scalable and efficient policy deployment while supporting effective policy transfer to novel tasks." — [arXiv 2512.09796](https://arxiv.org/abs/2512.09796)
- Method: factorise randomly initialised Transformer weights into units by SVD before training; a soft gate conditioned on task and morphology embeddings combines the units into shared "learngenes" and morphology- or task-specific "tailors." About 3.3x sample efficiency for cross-task transfer and about 16.7x smaller single-agent model. — [icml.cc poster 61886](https://icml.cc/virtual/2026/poster/61886)
- Bridge: morphology embedding gating shared Transformer weights (universal morphology control lineage: MetaMorph, ModuMorph). Shared: parameters.
- Benchmarks and baselines: "a wide range of robotic control benchmarks," baselines unnamed on the poster page and arXiv abstract. Gap.
- Relation to FAWM: cite as the universal-morphology-control line. Differs: one policy for all bodies with parameter sharing; we keep controllers private and share only the graph.

**4. Scalable and General Whole-Body Control for Cross-Humanoid Locomotion (XHugWBC)**
- First author and year: Yufei Xue (Shanghai AI Lab, SJTU), 2026. ICML 2026 poster. — [icml.cc poster 62003](https://icml.cc/virtual/2026/poster/62003); [arXiv 2602.05791](https://arxiv.org/abs/2602.05791); [project page](https://xhugwbc.github.io/)
- Claim as stated: "a single policy can robustly generalize across a wide range of humanoid robot designs with one-time training." — [arXiv 2602.05791](https://arxiv.org/abs/2602.05791)
- Method: physics-consistent morphological randomisation to generate humanoids; semantically aligned observation and action spaces across robots; a graph-based policy that models morphological and dynamical properties. Twelve simulated humanoids, seven real robots; generalist reaches about 85 percent of specialist return at convergence and about +10 percent after fine-tuning. — [project page](https://xhugwbc.github.io/)
- Bridge: aligned observation/action vectors plus morphology-aware architecture. Shared: parameters and training distribution.
- Benchmarks and baselines: per-robot specialist policies; command-tracking error and survival rate aggregated over robots. — [project page](https://xhugwbc.github.io/)
- Relation to FAWM: cite as the "one generalist policy" alternative. Differs: within one body class (humanoids) with aligned action spaces; our fleet mixes a point and a quadruped whose action spaces cannot be aligned.

**5. OXE-AugE: A Large-Scale Robot Augmentation of OXE for Scaling Cross-Embodiment Policy Learning**
- First author and year: Guanhua Ji (UC Berkeley), 2026. ICML 2026 spotlight poster. — [icml.cc 2026 spotlight posters](https://icml.cc/virtual/2026/events/2026SpotlightPosters); [arXiv 2512.13100](https://arxiv.org/abs/2512.13100)
- Claim as stated: "augmenting datasets with diverse arms and grippers improves policy performance not only on the augmented robots" but also on unseen robots and on the original robots under distribution shift. — [arXiv 2512.13100](https://arxiv.org/abs/2512.13100)
- Method: the top four robot types are over 85 percent of OXE's real data; AugE-Toolkit re-renders OXE demonstrations with 9 other arm-gripper embodiments, giving over 4.4M trajectories; fine-tune OpenVLA and pi0 on the augmented set. +24 to 45 percent success on unseen robot-gripper combinations across four real tasks. — [arXiv 2512.13100](https://arxiv.org/abs/2512.13100)
- Bridge: visual re-rendering of the same trajectory on other bodies (end-effector trajectory kept, body swapped). Shared: data.
- Benchmarks and baselines: four real-world manipulation tasks; OpenVLA and pi0 fine-tuned with and without augmentation.
- Relation to FAWM: cite. Differs: data-level sharing at scale. Implicitly uses the end-effector trajectory as the invariant across bodies, which is the closest ICML analogue to our situation channel in manipulation.

**6. XR-1: Towards Versatile Vision-Language-Action Models via Learning Unified Vision-Motion Representations**
- First author and year: Shichao Fan, 2026. ICML 2026 oral; PMLR 306:28838-28882. — [PMLR v306 fan26f](https://proceedings.mlr.press/v306/fan26f.html); [icml.cc oral 71118](https://icml.cc/virtual/2026/oral/71118); [arXiv 2511.02776](https://arxiv.org/abs/2511.02776)
- Claim as stated: "XR-1 consistently outperforms state-of-the-art baselines such as pi0 and GR00T-N1.5," with over 12,000 real rollouts across six embodiments and over 120 tasks. — [PMLR v306 fan26f](https://proceedings.mlr.press/v306/fan26f.html)
- Method: Unified Vision-Motion Codes (UVMC), discrete latents from a dual-branch VQ-VAE that jointly encodes visual dynamics and robot motion, with an alignment loss pulling visual codes to motion codes; three stages: self-supervised UVMC learning, UVMC-guided pretraining on cross-embodiment data (OXE, RoboMIND, XR-D, Ego4D), task post-training. — [PMLR v306 fan26f](https://proceedings.mlr.press/v306/fan26f.html)
- Bridge: shared discrete vision-motion code. Shared: data and parameters.
- Relation to FAWM: cite as the ICML 2026 oral in this area. Differs: foundation-model scale, parameter sharing.

**7. WestWorld: A Knowledge-Encoded Scalable Trajectory World Model for Diverse Robotic Systems**
- First author and year: Yuchen Wang, 2026. ICML 2026 spotlight. — [icml.cc poster 61703](https://icml.cc/virtual/2026/poster/61703); [icml.cc spotlight 84646](https://icml.cc/virtual/2026/spotlight/84646); [arXiv 2603.14392](https://arxiv.org/abs/2603.14392)
- Claim as stated: a trajectory world model pretrained on 89 environments gives "large gains over baselines in zero-shot and few-shot trajectory prediction" on unseen robots and improves downstream model-based control; deployed on a Unitree Go1. — [arXiv 2603.14392](https://arxiv.org/abs/2603.14392)
- Method: system-aware Mixture-of-Experts routed by a learnable system embedding, plus a structural embedding of robot morphology as inductive bias. — [arXiv 2603.14392](https://arxiv.org/abs/2603.14392)
- Bridge: morphology embedding and system embedding. Shared: parameters and data across 89 environments.
- Relation to FAWM: cite as "one dynamics model for many bodies." Differs: predicts low-level trajectories; ours is an abstract graph over a shared channel.

**8. ECo-MoE: Embodiment-Conditioned Mixture of Experts Increases the Evolvability of Robots**
- First author and year: Yibin Wang (Northwestern), 2026. ICML 2026 (listed on Robotics@ICML 2026; arXiv abstract lists no venue). — [arXiv 2605.24225](https://arxiv.org/abs/2605.24225); [Robotics @ ICML 2026](https://parvkpr.github.io/robotics-at-icml/)
- Claim as stated: "a model of evolution and learning in robots that co-optimizes a distribution of latent design vectors (genotypes)" and a set of control experts gated by the decoded body. — [arXiv 2605.24225](https://arxiv.org/abs/2605.24225)
- Method: latent design vector decodes to a body; the same latent gates a mixture of expert controllers (community list says four Graph Transformers), so different bodies reuse shared sensorimotor modules; pretrained experts can be plugged in ("evo by demo"). — [arXiv 2605.24225](https://arxiv.org/abs/2605.24225)
- Bridge: body latent gating shared experts. Shared: parameters.
- Relation to FAWM: cite briefly in the morphology-control paragraph. Differs.
- Caveat: venue confirmed only via the community list and a search summary, not via an icml.cc page I read. Verify before citing as ICML.

**9. RDT2: Exploring the Scaling Limit of UMI Data Towards Zero-Shot Cross-Embodiment Generalization**
- First author and year: Songming Liu (Tsinghua), 2026. ICML 2026 poster; PMLR v306 liu26bx. — [icml.cc poster 65782](https://icml.cc/virtual/2026/poster/65782); [PMLR v306 liu26bx](https://proceedings.mlr.press/v306/liu26bx.html); [arXiv 2602.03310](https://arxiv.org/abs/2602.03310)
- Claim as stated: RDT2 "zero-shot generalizes to unseen objects, scenes, instructions, and even robotic platforms." — [arXiv 2602.03310](https://arxiv.org/abs/2602.03310)
- Method: over 10,000 hours of demonstrations collected with an enhanced Universal Manipulation Interface (a handheld gripper with wrist camera, "embodiment-agnostic"); 7B VLM backbone; RVQ action tokens, flow matching, distillation. — [arXiv 2602.03310](https://arxiv.org/abs/2602.03310)
- Bridge: the UMI end-effector interface (data recorded in end-effector space, so any arm that can track an end-effector pose can execute it). Shared: data and parameters.
- Relation to FAWM: must cite for key question 2. It is the clearest ICML case of an explicit task-space interface (end-effector pose and gripper) decoupling demonstration from body. Differs: still parameter sharing; the abstract does not name platforms or numbers (gap).

**10. DexMachina: Functional Retargeting for Bimanual Dexterous Manipulation**
- First author and year: Zhao Mandi (Stanford, NVIDIA), 2026. ICML 2026; PMLR v306 mandi26a. — [icml.cc poster 63277](https://icml.cc/virtual/2026/poster/63277); [PMLR v306 mandi26a](https://proceedings.mlr.press/v306/mandi26a.html); [arXiv 2505.24853](https://arxiv.org/abs/2505.24853)
- Claim as stated: "retarget human hand demonstrations into functional dexterous robot policies that manipulate an object to follow the demonstrated trajectory," and the benchmark lets one compare hand designs. — [arXiv 2505.24853](https://arxiv.org/abs/2505.24853)
- Method: RL with a curriculum of virtual object controllers that hold the object on the demonstrated trajectory and are faded out, plus motion and contact guidance from collision-aware kinematic retargeting. — [arXiv 2505.24853](https://arxiv.org/abs/2505.24853)
- Bridge: the object trajectory (object configuration over time) is the shared target across human hand and several robot hands. Shared: the object-space goal trajectory; each hand learns its own policy.
- Relation to FAWM: must cite for key question 2 and 3. This is the ICML paper closest to our "object configuration as the situation channel": the object path is the only thing transferred, and each embodiment learns its own controller to realise it. Differs: single demonstration, RL per hand, no fleet or merging.

**11. Hierarchical Goal Abstractions via Learned Subset Relations**
- First author and year: Fabian Wurzberger (Ulm), 2026. ICML 2026 poster. — [icml.cc poster 64108](https://icml.cc/virtual/2026/poster/64108)
- Claim as stated: "Agents trained with the hierarchical goal space achieve higher task success and greater generalization to novel tasks compared to agents limited to purely observational goals." — [icml.cc poster 64108](https://icml.cc/virtual/2026/poster/64108)
- Method: an energy function learns a partially ordered latent goal space in which a subset relation between observations gives a concrete-to-abstract hierarchy; evaluated on navigation and robotic manipulation. — [icml.cc poster 64108](https://icml.cc/virtual/2026/poster/64108)
- Bridge: not cross-embodiment. Relevant as an ICML 2026 paper on abstract goal spaces for goal-conditioned RL.
- Relation to FAWM: cite in the goal-abstraction paragraph. Differs: single agent; goal abstraction is learned, ours is a fixed channel.

**12. Learning Latent Action World Models In The Wild**
- First author and year: Quentin Garrido (Meta FAIR), 2026. ICML 2026; PMLR 306:34113-34150. — [PMLR v306 garrido26a](https://proceedings.mlr.press/v306/garrido26a.html); [icml.cc poster 65056](https://icml.cc/virtual/2026/poster/65056); [arXiv 2601.05230](https://arxiv.org/abs/2601.05230)
- Claim as stated: "Constrained continuous latent actions are better suited for complex in-the-wild videos, compared to vector quantization"; a controller mapping known actions onto latent ones lets latent actions "serve as a universal interface," with planning on DROID (manipulation) and RECON (navigation) matching action-conditioned baselines. — [arXiv 2601.05230](https://arxiv.org/abs/2601.05230)
- Bridge: latent action as a universal interface between any actuator and a video world model. Shared: world-model parameters.
- Relation to FAWM: cite with LAC-WM. Differs.

**13. Efficient Skill Grounding via Code Refactoring with Small Language Models (RECENT)**
- First author and year: Sera Choi (Sungkyunkwan), 2026. ICML 2026; PMLR v306 choi26c. — [icml.cc poster 65138](https://icml.cc/virtual/2026/poster/65138); [PMLR v306 choi26c](https://proceedings.mlr.press/v306/choi26c.html); [arXiv 2606.07999](https://arxiv.org/abs/2606.07999)
- Claim as stated: a small language model adapts reusable code skills "across skill grounding scenarios spanning multiple robot embodiments" by refactoring only the parts a skill ontology marks as embodiment-dependent; beats sLM Code-as-Policies and matches LLM Code-as-Policies, 6.6 points below CaP-Codex under deployment constraints, about 1.1k vs 3k tokens per task. — [ICML slides](https://icml.cc/media/icml-2026/Slides/65138.pdf)
- Bridge: symbolic code skill with an ontology separating body-independent logic from execution bindings. Shared: code (abstract skill), not parameters.
- Relation to FAWM: cite for key question 3. It is the one ICML paper that shares an abstract, non-parametric artefact across embodiments. Differs: language-model edits, no fleet, no merging.

**14. DF-ExpEnse: Diffusion Filtered Exploration for Sample Efficient Finetuning**
- First author and year: Calvin Luo (Brown, Stanford), 2026. ICML 2026 poster. — [icml.cc poster 63694](https://icml.cc/virtual/2026/poster/63694); [arXiv 2606.19656](https://arxiv.org/abs/2606.19656); [project page](https://df-expense.github.io/)
- Claim as stated: in a fleet, agents share critic-ensemble predictions and normalise exploration scores with fleet statistics so robots avoid redundant data; beats vanilla DSRL and Max-Q at every fleet size, with a drop below fleet size 4. — [project page](https://df-expense.github.io/)
- Bridge: none; same embodiment across the fleet (Robomimic, Gym, DexMimicGen). Shared: critic statistics.
- Relation to FAWM: cite as the ICML 2026 fleet-learning paper and as a contrast (homogeneous fleet, shares value statistics; ours is heterogeneous and shares a graph).

**15. Social Hippocampus Memory Learning (SoHip)**
- First author and year: Liping Yi (Tianjin), 2026. ICML 2026 poster. — [icml.cc poster 63764](https://icml.cc/virtual/2026/poster/63764); [arXiv 2603.25614](https://arxiv.org/abs/2603.25614)
- Claim as stated: SoHip "enables collaboration among heterogeneous agents via memory sharing rather than model sharing"; up to +8.78 percent accuracy over seven baselines on two datasets; convergence and privacy analysis. — [arXiv 2603.25614](https://arxiv.org/abs/2603.25614)
- Bridge: each agent abstracts local representations into short-term then long-term memory; a server aggregates long-term memories and each agent fuses the collective memory locally. Shared: memory abstractions, not data or parameters. Agents are heterogeneous federated learners on prediction tasks, not robots. — [arXiv 2603.25614](https://arxiv.org/abs/2603.25614)
- Relation to FAWM: must cite for key question 3. Same motivation sentence as ours (heterogeneous FL shares parameters or representations; share an abstraction instead), different domain. A reviewer may ask why our graph differs from their memory.

**Also ICML 2026, verified on the community list only (not read on icml.cc):** From Pixels to Tokens: A Systematic Study of Latent Action Supervision for VLAs (Yihan Lin; spotlight; compares four latent-action supervision schemes across heterogeneous datasets); DreamDojo (Shenyuan Gao; spotlight; continuous latent actions as proxy actions to learn a robot world model from human video); Vision-Language-Action Pretraining from Large-Scale Human Videos (Hao Luo; human hand as a manipulator template); Factored Latent Action World Models (Zizhao Wang); Learning Human-Robot Collaboration via Heterogeneous-Agent Lyapunov Policy Optimization (Hao Zhang; oral; heterogeneous human and robot agents, multi-agent RL, not knowledge transfer). — [Robotics @ ICML 2026](https://parvkpr.github.io/robotics-at-icml/); [icml.cc oral 71075](https://icml.cc/virtual/2026/oral/71075)

#### ICML 2025 (PMLR v267) papers nearest to cross-embodiment transfer

**16. Pre-training Auto-regressive Robotic Models with 4D Representations (ARM4R)**
- First author and year: Dantong Niu (Berkeley), 2025. ICML 2025 poster. — [icml.cc poster 46596](https://icml.cc/virtual/2025/poster/46596)
- Claim as stated: 3D point tracks lifted from human video over time "share geometric structure with robot states" up to a linear transformation, so pretraining on them transfers "across various robot environments and configurations." — [icml.cc poster 46596](https://icml.cc/virtual/2025/poster/46596)
- Bridge: 4D point tracks (human to robot). Shared: pretrained parameters. Benchmarks and baselines not on the poster page (gap).
- Relation to FAWM: cite as the ICML 2025 human-to-robot bridge via a geometric shared space. Differs.

**17. Video Prediction Policy: A Generalist Robot Policy with Predictive Visual Representations (VPP)**
- First author and year: Yucheng Hu (Tsinghua), 2025. ICML 2025; PMLR 267:24328-24346. — [PMLR v267 hu25g](https://proceedings.mlr.press/v267/hu25g.html)
- Claim as stated: a video diffusion model fine-tuned on robot data and internet human manipulation video gives predictive representations; an implicit inverse dynamics model maps them to actions; +18.6 percent relative on CALVIN ABC-D and +31.6 percent real-world dexterous success over prior state of the art. — [PMLR v267 hu25g](https://proceedings.mlr.press/v267/hu25g.html)
- Bridge: predicted future video frames as embodiment-neutral representation. Shared: parameters, data. Relation: cite as ICML 2025 generalist policy; differs.

**18. AdaWorld: Learning Adaptable World Models with Latent Actions**
- First author and year: Shenyuan Gao, 2025. ICML 2025; PMLR 267:18744-18771. — [PMLR v267 gao25u](https://proceedings.mlr.press/v267/gao25u.html)
- Claim as stated: self-supervised latent actions from video let an autoregressive world model adapt "to novel environments with heterogeneous actions" with limited interaction and fine-tuning. — [PMLR v267 gao25u](https://proceedings.mlr.press/v267/gao25u.html)
- Bridge: latent action. Shared: world-model parameters. Relation: cite as the ICML 2025 ancestor of LAC-WM; differs. The page does not say whether transfer across robot embodiments was measured (gap).

**19. Latent Action Learning Requires Supervision in the Presence of Distractors (LAOM)**
- First author and year: Alexander Nikulin, 2025. ICML 2025; PMLR 267:46427-46447. — [PMLR v267 nikulin25a](https://proceedings.mlr.press/v267/nikulin25a.html); [icml.cc poster 46574](https://icml.cc/virtual/2025/poster/46574)
- Claim as stated: action-correlated distractors break latent action learning; LAOM plus ground-truth action supervision on as little as 2.5 percent of data improves downstream performance. — [icml.cc poster 46574](https://icml.cc/virtual/2025/poster/46574)
- Relation: cite only if we discuss latent actions as a bridge; it is a negative result about that bridge.

**20. Policy Regularization on Globally Accessible States in Cross-Dynamics Reinforcement Learning (ASOR)**
- First author and year: Zhenghai Xue (NTU), 2025. ICML 2025 spotlight poster. — [icml.cc poster 45810](https://icml.cc/virtual/2025/poster/45810)
- Claim as stated: imitation-from-observation across dynamics fails when expert states become unreachable; regularise only on "globally accessible states," states with nonzero visitation under all considered dynamics; plug-in for offline and off-policy RL; gains on offline MuJoCo, online robot control, grid-world navigation and a Fall-Guys-style game. — [icml.cc poster 45810](https://icml.cc/virtual/2025/poster/45810)
- Bridge: the set of states reachable under every dynamics. Shared: expert state distribution (data). Framed as dynamics shift of one agent, not morphology change.
- Relation to FAWM: cite. Its "globally accessible states" is the same idea as our requirement that a shared situation node be reachable by every body; it supplies the ICML 2025 vocabulary for why edges reachable by only one body must not be imposed on another.

**21. Hierarchical Equivariant Policy via Frame Transfer (HEP)**
- First author and year: Haibo Zhao (Northeastern), 2025. ICML 2025 poster. — [icml.cc poster 44116](https://icml.cc/virtual/2025/poster/44116)
- Claim as stated: passing the high-level agent's output to the low-level agent "as a coordinate frame" adds a strong inductive bias while staying flexible; whole system equivariant; state of the art on complex manipulation in simulation and the real world, demonstrations drop "from hundreds to a few dozen" (lay summary). — [icml.cc poster 44116](https://icml.cc/virtual/2025/poster/44116)
- Bridge: not cross-embodiment; the interface between planning and control levels is an explicit spatial frame.
- Relation to FAWM: cite for key question 2 as the ICML 2025 precedent for an explicit spatial interface between a planner and a controller.

**22. Goal-Oriented Skill Abstraction for Offline Multi-Task Reinforcement Learning (GO-Skill)**
- First author and year: Jinmin He, 2025. ICML 2025; PMLR 267:22566-22579. — [PMLR v267 he25l](https://proceedings.mlr.press/v267/he25l.html)
- Claim: goal-oriented skill extraction into a vector-quantised discrete library, skill enhancement, and a hierarchical high-level policy over discrete skills; MetaWorld. No cross-embodiment aspect. — [PMLR v267 he25l](https://proceedings.mlr.press/v267/he25l.html)
- Relation: cite only in a goal-abstraction sentence.

#### Marked other venues that ICML papers build on or reviewers will expect

- **Latent Action Pretraining from Videos (LAPA)**, Seonghyeon Ye, ICLR 2025 (arXiv comment links the ICLR 2025 site): discrete latent actions between frames by VQ-VAE, pretrain a VLA to predict them, fine-tune on small robot data; "positive transfer" from human videos alone. Parent of LAC-WM, XR-1 codes, DreamDojo. — [arXiv 2410.11758](https://arxiv.org/abs/2410.11758)
- **Towards Embodiment Scaling Laws in Robot Locomotion**, Bo Ai, CoRL 2025, PMLR 305:3483-3515: about 1,000 procedurally generated humanoids, quadrupeds and hexapods; per-embodiment RL experts distilled into one policy; generalisation to unseen bodies improves with number of training embodiments; zero-shot sim and real; authors call it "preliminary empirical evidence." — [PMLR v305 ai25a](https://proceedings.mlr.press/v305/ai25a.html)
- **One Policy to Run Them All (URMA)**, Nico Bohlinger, CoRL 2024, PMLR v270: single end-to-end policy for quadrupeds, humanoids and hexapods with zero or few-shot transfer to unseen bodies. — [PMLR v270 bohlinger25a](https://proceedings.mlr.press/v270/bohlinger25a.html)
- **UniSkill: Imitating Human Videos via Cross-Embodiment Skill Representations**, Hanjung Kim, CoRL 2025, PMLR 305:4269-4294: "learns embodiment-agnostic skill representations from large-scale cross-embodiment video data without any labels"; skills from human video prompts steer robot policies trained on robot data only. — [PMLR v305 kim25d](https://proceedings.mlr.press/v305/kim25d.html)
- **Efficient Morphology-Aware Policy Transfer to New Embodiments**, Michael Przystupa, RLJ vol. 6 / RLC 2025: parameter-efficient fine-tuning (under 1 percent of parameters) of a pretrained morphology-aware policy beats its zero-shot performance on a new body. — [RLJ 2025 Paper172](https://rlj.cs.umass.edu/2025/papers/Paper172.html)
- **Shared Modular Recurrence in Contextual MDPs for Universal Morphology Control**, Engwegen (TU Delft), NeurIPS 2026 poster (arXiv June 2025): shared per-limb RNN on top of MetaMorph and ModuMorph. — [neurips.cc poster 154044](https://neurips.cc/virtual/2026/poster/154044); [arXiv 2506.08630](https://arxiv.org/abs/2506.08630)
- **Instant Policy** (ICLR 2025) reports cross-embodiment transfer from human-hand demonstrations to robot policies via in-context graph diffusion. — [ICLR 2025 PDF](https://proceedings.iclr.cc/paper_files/paper/2025/file/5692c7dbc4abcaa50f9ce609819212e5-Paper-Conference.pdf)
- **AnyBody: A Benchmark Suite for Cross-Embodiment Manipulation**, Meenal Parakh (Princeton), arXiv May 2025, no venue found: reach and push across diverse morphologies with interpolation, extrapolation and composition splits; concludes "multi-embodiment learning still has clear limitations." — [arXiv 2505.14986](https://arxiv.org/abs/2505.14986)

### Inferences
- Every ICML 2025 and 2026 paper in this area bridges bodies by learning the bridge (latent action, code, embedding, pooled graph) and then sharing parameters or data through it. None uses a fixed, interpretable shared coordinate as the only thing exchanged, and none keeps controllers private. That is the open position FAWM occupies; the related-work paragraph can say this with the list above as evidence.
- ICML 2026 shows a shift from "one policy for all bodies" (DivMorph, XHugWBC, ECo-MoE) to "one latent interface for all bodies" (LAC-WM, XR-1, Garrido, Pixels-to-Tokens). Our situation channel is an interface paper, so position it against the second group.
- ICML 2025 did not publish a morphology-transfer paper; the 2025 work in that line went to CoRL (Embodiment Scaling Laws, UniSkill), RLC (Przystupa) and ICLR (LAPA, Instant Policy). Reviewers at ICML 2027 will therefore mostly know the 2026 cluster.

### Gaps
- PMLR v267 index was scanned only through first authors A to Hu because the fetch tool truncates the page; targeted icml.cc searches for "cross-embodiment," "morphology," "different embodiments," "fleet," "multi-robot," "quadruped," "humanoid," "modular robots" found no ICML 2025 morphology-transfer paper, but a paper with none of these words in its title could have been missed.
- OpenReview pages were unreadable (browser check), so reviewer discussions, exact baselines for PLA-D and DivMorph, and robot lists for LAC-WM, XR-1, RDT2 and XHugWBC could not be confirmed. Numbers above come from icml.cc pages, PMLR abstracts and arXiv abstracts only.
- ECo-MoE's ICML 2026 status rests on the community list and a search summary, not on a page I read.

## Key question 2: Which papers use an explicit shared task or goal space (end-effector or object position) as the interface between bodies?

### Takeaway
At ICML, explicit task-space interfaces appear in three forms: the UMI end-effector interface that makes RDT2's 10,000 hours "embodiment-agnostic"; the object trajectory that DexMachina transfers from a human hand to several robot hands; and the end-effector trajectory that OXE-AugE preserves while re-rendering other arms. None of them uses that space for planning or for merging knowledge across agents; they use it to make demonstrations reusable.

### Cited Findings
- RDT2 collects "over 10,000 hours of demonstrations using an enhanced, embodiment-agnostic Universal Manipulation Interface (UMI)" and claims zero-shot generalisation "even [to] robotic platforms." The abstract does not spell out the interface variables (end-effector pose, gripper width, wrist camera). — [arXiv 2602.03310](https://arxiv.org/abs/2602.03310)
- DexMachina's target is a policy that "manipulate[s] an object to follow the demonstrated trajectory"; a virtual object controller curriculum holds the object on that trajectory while each robot hand learns; the benchmark is used "to compare different dexterous hand designs." — [arXiv 2505.24853](https://arxiv.org/abs/2505.24853); [PMLR v306 mandi26a](https://proceedings.mlr.press/v306/mandi26a.html)
- OXE-AugE re-renders existing OXE demonstrations onto 9 other arm-gripper embodiments, which only makes sense if the end-effector trajectory is kept fixed and the body is swapped; fine-tuned OpenVLA and pi0 gain 24 to 45 percent on unseen robot-gripper combinations. — [arXiv 2512.13100](https://arxiv.org/abs/2512.13100)
- XHugWBC uses "semantically aligned observation and action spaces" across humanoids as one of its three components, which is an explicit shared space at the joint level rather than the task level. — [arXiv 2602.05791](https://arxiv.org/abs/2602.05791)
- Hierarchical Equivariant Policy (ICML 2025) passes "a coordinate frame" from the high-level to the low-level policy as the interface, an explicit spatial interface inside one robot. — [icml.cc poster 44116](https://icml.cc/virtual/2025/poster/44116)
- ARM4R (ICML 2025) uses 3D point tracks from human video that "share geometric structure with robot states" up to a linear transform as the human-to-robot interface. — [icml.cc poster 46596](https://icml.cc/virtual/2025/poster/46596)
- Hide, Erase, or Replace (arXiv Dec 2026, no venue): across six experiments with UMI-family grippers, human hand to dexterous hand, and different wrist cameras, unmodified source data matched or beat hiding, erasing or replacing the end-effector in images, in both zero-shot and fine-tuning. — [arXiv 2612.17795](https://arxiv.org/abs/2612.17795)
- INSIDE (arXiv Dec 2026, no venue): even "when all robots share a common action representation," knowledge stays tied to each robot's observation and dynamics; conditioning a shared generative policy on inferred dynamics and observation contexts raises five-embodiment simulation success from 40.0 to 52.0 percent and real three-platform bimanual success from 42.6 to 60.7 percent over pooled training. — [arXiv 2612.24804](https://arxiv.org/abs/2612.24804)

### Inferences
- The field treats the task-space interface as a data-collection convenience (record once in end-effector or object space, replay on many arms). FAWM treats it as a planning and communication substrate (abstract graph over that space, merged across agents). This is a different use of the same interface and should be said in one sentence in the paper.
- INSIDE's finding that a shared action representation is not enough, because observation and dynamics still differ, supports FAWM's design choice to keep the controller private per body and share only the situation graph.

### Gaps
- I could not read RDT2's or OXE-AugE's experiments to confirm how the end-effector interface is represented (pose and gripper width vs tokens) or which platforms received zero-shot transfer.
- No ICML paper was found that plans in an explicit shared task space and executes with per-body controllers; the closest is DexMachina at the single-demonstration level.

## Key question 3: Which papers share only abstract knowledge (plans, graphs, goals) rather than data or parameters?

### Takeaway
Two ICML 2026 papers share something other than data or parameters: SoHip shares consolidated memories between heterogeneous federated agents, and RECENT shares code skills across robot embodiments. DF-ExpEnse shares critic statistics within a homogeneous fleet. No ICML 2025 or 2026 paper shares plan graphs, goal graphs or abstract world-model graphs between embodied agents.

### Cited Findings
- SoHip: "enables collaboration among heterogeneous agents via memory sharing rather than model sharing"; motivated by heterogeneous FL methods that "rely on sharing model parameters or intermediate representations"; each agent abstracts local representations into short-term then long-term memory, a collective long-term memory is aggregated, and each agent fuses it locally; convergence and privacy analysis; up to +8.78 percent accuracy over seven baselines on two datasets. Agents are prediction models, not robots. — [arXiv 2603.25614](https://arxiv.org/abs/2603.25614); [icml.cc poster 63764](https://icml.cc/virtual/2026/poster/63764)
- RECENT: skills are executable code; a skill ontology marks which parts depend on embodiment or environment; a small language model refactors only those parts; evaluated "across skill grounding scenarios spanning multiple robot embodiments in dynamic environments." — [arXiv 2606.07999](https://arxiv.org/abs/2606.07999); [PMLR v306 choi26c](https://proceedings.mlr.press/v306/choi26c.html)
- DF-ExpEnse: "Agents share their critic-ensemble predictions across the fleet, and each agent normalizes its exploration estimates using fleet-wide statistics"; performance drops below fleet size 4 but beats vanilla DSRL and Max-Q at every size tested. — [project page](https://df-expense.github.io/); [arXiv 2606.19656](https://arxiv.org/abs/2606.19656)
- ASOR (ICML 2025) shares the expert state distribution but constrains only "globally accessible states, meaning states with nonzero visitation under all considered dynamics." — [icml.cc poster 45810](https://icml.cc/virtual/2025/poster/45810)
- Hierarchical Goal Abstractions (ICML 2026) builds a learned partially ordered goal space from concrete to abstract goals for one agent; no sharing. — [icml.cc poster 64108](https://icml.cc/virtual/2026/poster/64108)
- GO-Skill (ICML 2025) builds a vector-quantised discrete skill library shared across tasks for one agent on MetaWorld; no cross-embodiment aspect. — [PMLR v267 he25l](https://proceedings.mlr.press/v267/he25l.html)
- Community list entries at ICML 2026 that coordinate heterogeneous embodied agents by shared memory rather than shared models: Mosaic (shared semantic memory plus integer programming for multi-agent embodied planning) and "Great Minds Think Alike" (shared memory of cooperation rules, no explicit messages). These are coordination, not knowledge transfer across bodies. — [Robotics @ ICML 2026](https://parvkpr.github.io/robotics-at-icml/)

### Inferences
- The "share an abstraction, not parameters" argument has an ICML 2026 precedent in SoHip. FAWM should cite it and state the difference in one line: SoHip's memory is a learned representation for prediction; our graph is a discrete, interpretable, planable structure over a physical channel, and our agents have different bodies and action spaces.
- RECENT shows ICML accepts "share an abstract skill artefact across embodiments" as a contribution when the artefact is code. A graph over a situation channel is the RL analogue.

### Gaps
- No ICML paper was found that merges graphs or plans from several embodied agents on a server. The federated-planning literature (not searched here) may hold the nearest comparisons.
- SoHip's datasets and baselines are not named in the abstract; whether any are sequential-decision tasks is unknown.

## Key question 4: What do these papers report about the limits of transfer when the interface space does not determine the action (configuration-like goals)?

### Takeaway
The 2025 and 2026 literature contains several negative or cautionary results that a FAWM paper can lean on: explicit per-robot action conditioning yields disjoint representations that get worse as embodiments are added (LAC-WM); pooled morphology codes do not encode morphology (PLA-D); a common action representation is not enough when observation and dynamics differ (INSIDE); image-editing remedies for gripper mismatch do not help (Hide, Erase, or Replace); multi-embodiment manipulation learning "still has clear limitations" (AnyBody); and a TMLR 2026 survey argues success rate hides adaptation effort. None of them states the specific limit FAWM found, that a shared channel works only when the channel determines what the controller must do.

### Cited Findings
- LAC-WM: "explicit action conditioning leads to disjoint action representations across embodiments," and the explicit baseline's performance "declines" as pretraining embodiments increase. — [arXiv 2610.10846](https://arxiv.org/abs/2610.10846)
- PLA-D: the pooled per-link embedding "does not work as a structured morphology code" and defaults to a signal reflecting actuation magnitude (5/5 seeds, p about 0.031, two pipelines). — [icml.cc 67520](https://icml.cc/virtual/2026/67520)
- INSIDE: transfer is hard "even when all robots share a common action representation," because knowledge is tied to observation and dynamics; fix is explicit per-robot context. — [arXiv 2612.24804](https://arxiv.org/abs/2612.24804)
- Hide, Erase, or Replace: "for large embodiment gaps, zero-shot transfer is simply not viable" (search summary of the paper); unmodified data matched or beat all three editing strategies in six experiments. — [arXiv 2612.17795](https://arxiv.org/abs/2612.17795)
- AnyBody: evaluates interpolation (same link structure), extrapolation (different link structure) and composition; concludes "multi-embodiment learning still has clear limitations" and that architecture and training choices change generalisation. — [arXiv 2505.14986](https://arxiv.org/abs/2505.14986)
- The Embodiment Gap in Robot Foundation Models (TMLR, Aug 2026, survey): a model "can generalize and still need substantial work before it runs on a given robot"; proposes reporting adaptation effort alongside success rate; organises methods by type of shared structure (semantics and perception; robot data and interfaces; learned correspondence) and stage of adaptation. — [arXiv 2608.18433](https://arxiv.org/abs/2608.18433)
- Embodiment Scaling Laws (CoRL 2025): generalisation to unseen bodies improves with number of training embodiments, but the authors call it "preliminary empirical evidence." — [PMLR v305 ai25a](https://proceedings.mlr.press/v305/ai25a.html)
- LAOM (ICML 2025): latent actions learned from video degrade under action-correlated distractors; 2.5 percent ground-truth action supervision repairs them. — [icml.cc poster 46574](https://icml.cc/virtual/2025/poster/46574)
- ASOR (ICML 2025): imitation across dynamics "breaks down when some expert states become unreachable after dynamics change," so constraints must be limited to globally accessible states. — [icml.cc poster 45810](https://icml.cc/virtual/2025/poster/45810)
- XHugWBC: generalist reaches about 85 percent of specialist return at convergence; fine-tuning needed to exceed specialists. — [project page](https://xhugwbc.github.io/)
- DF-ExpEnse: fleet-sharing benefit drops below fleet size 4. — [project page](https://df-expense.github.io/)

### Inferences
- The field's negative results are about learned bridges collapsing (disjoint latents, uninformative pooled codes, image edits that destroy contact detail). FAWM's limit is different in kind: a fixed channel that is reachable by all bodies but does not pin down the controller's job. The nearest published statement is ASOR's accessible-states condition (a shared node must be reachable under every body's dynamics). FAWM can cite ASOR for the reachability half and present the "channel must determine the sub-task" half as its own finding.
- The Embodiment Gap survey's request to report adaptation effort, not just success, maps onto FAWM's protocol of reporting per-agent results with the worst agent and the no-join control. Citing it justifies that reporting choice.

### Gaps
- No paper found states or measures the condition "interface determines the action" directly. If FAWM claims this as a contribution, the literature above supports its novelty but does not confirm it.
- Full-text limitations sections of LAC-WM, XR-1, RDT2 and XHugWBC were not read; their stated limitations may be narrower or broader than the abstracts suggest.
- Instant Policy (ICLR 2025) and LAPA (ICLR 2025) cross-embodiment numbers were not extracted; only the qualitative claims from abstracts are recorded here.
