# Cross-team transfer of coordination knowledge: related work (2026-12-20)

Scope: several separate multi-agent teams, each in its own layout, with its own agents, bodies and private offline data. Can coordination knowledge move between teams through a server, without raw data, policies or weights, when team sizes or bodies differ? Candidate message: a small role-based graph of joint situations, merged across teams.

Search: web search, standard and extended modes, 2026-12-20. Prior work cutoff: arXiv posted on or before 2026-06-30. Later preprints are listed as concurrent.

## Verdict

Yes, this looks open. No paper found does all four things at once: separate teams in separate places, no pooled data and no shared weights, teams of different size or body, and a transferred object that is coordination knowledge rather than a policy. The work splits into three islands. Federated RL (QAvg, FedHPD, Fleet-Merge) keeps data private but shares weights or action distributions, and treats each client as one agent or one robot, not a team. Offline multi-task MARL (ODIS, HiSSD, BiKT, STAIRS-Former) learns reusable coordination skills and even team "tactics", and handles different agent counts, but pools every task's data in one place. Zero-shot coordination and ad hoc teamwork (Other-Play, conventions, cross-environment cooperation) transfer to new partners or layouts inside one agent's training, not between teams. The single nearest work on what is transferred is **BiKT (NeurIPS 2025)**: it builds a codebook of team-level "tactics" from offline multi-agent data and reuses them on unseen tasks. It is centralised: one learner, pooled data, one shared model. The nearest on the setting is **Fleet-Merge (ICLR 2024)**: separate robots with private data, merged at a server, but it merges weights of single-robot policies. The nearest on the message format is **RELIC (arXiv July 2026, AAAI 2027 per its comments)**, which shares textual "principles" and keeps executable skills local. It is concurrent, not prior work, and it is LLM planning, not RL teams in separate layouts.

## Table

Columns: (1) knowledge moves between separate teams; (2) no pooled data, no shared policy or weights; (3) teams may differ in size or bodies; (4) what is transferred; (5) offline or online; (6) venue, year.

| Paper | (1) Between teams | (2) No pooled data, no shared weights | (3) Size or body differ | (4) What moves | (5) Off/online | (6) Venue |
| --- | --- | --- | --- | --- | --- | --- |
| Stone, Kaminka, Kraus, Rosenschein. Ad hoc autonomous agent teams | No. One agent joins unknown teammates. | Not applicable. Position paper. | Teammates vary by type. | Nothing. Defines the challenge. | n/a | AAAI 2010 |
| Mirsky et al. Survey of ad hoc teamwork | No. Single learner joins a team. | n/a | Teammate types vary. | Survey. Teammate models, type inference. | Both | EUMAS 2022 (LNCS 13442). Not IJCAI. |
| Hu, Lerer, Peysakhovich, Foerster. Other-Play | No. Agent meets new partners. | Partners never share data; but no transfer channel at all. | Same game, same sizes. | Nothing between teams. Symmetry-robust policy. | Online | ICML 2020 |
| Shih, Sawhney, Kondic, Ermon, Sadigh. Conventions | No. Splits task rules from partner conventions; reuses with new partner or new task. | Single learner holds all data. | Same sizes. | Rule module vs convention module. | Online | ICLR 2021 |
| Carroll et al. Learning about humans (Overcooked) | No. Human-AI pairs. | Human data pooled for BC model. | 2 agents. | Human behaviour model. | Offline human data + online RL | NeurIPS 2019 |
| Jha et al. Cross-environment cooperation (CEC) | No. One agent trained over many Overcooked layouts. | Single learner. | 2 agents. | General cooperative policy. | Online | ICML 2025 (also CogSci 2025) |
| Gessler et al. OvercookedV2 | No. Benchmark. | n/a | 2 agents. | n/a | Online | ICLR 2025 |
| Ruhdorfer et al. Overcooked Generalisation Challenge | No. Benchmark with UED layouts. | n/a | 2 agents. | n/a | Online | arXiv 2406.17949. Venue not verified. |
| Zhang et al. ODIS | No. Tasks, not teams. | Pooled multi-task offline data, one model. | Different unit counts across SMAC tasks. | Task-invariant coordination skills. | Offline | ICLR 2023 |
| Liu et al. HiSSD | No. Tasks, not teams. | Pooled. | Different agent and target counts. | Common skills + task-specific skills. | Offline | ICLR 2025 |
| Zhang et al. BiKT, Bi-level knowledge transfer | No. Tasks, not teams. | Pooled offline trajectories, one bi-level decision transformer. | Unseen SMAC/MPE tasks (count change implied; not checked in full text). | Individual skill embeddings + team "tactic" codebook. | Offline | NeurIPS 2025 |
| Jeon, Cho, Sung. STAIRS-Former | No. Tasks. | Pooled. | Yes, token dropout for varying agent counts. | One transformer policy. | Offline | ICLR 2026 |
| Meng et al. MADT | No. Tasks. | Pooled. | Claims transfer across agent types; count change not verified. | Pretrained sequence model. | Offline pretrain, online finetune | Machine Intelligence Research 2023 |
| Formanek et al. Oryx | No. | Pooled. | Up to 50 agents. | Policy. | Offline | NeurIPS 2025 |
| Wang et al. ROMA | No. Within one team. | Shared model. | Same team. | Emergent roles. | Online | ICML 2020 |
| Wang et al. RODE | No. Task-to-task (more agents). | Shared model. | Yes, transfer to 3x agents. | Role action spaces + role selector. | Online | ICLR 2021 |
| Learning to transfer role assignment across team sizes | No. Same environment, bigger team. | Reuses trained model. | Yes, size. | Role assignment, mixer. | Online | AAMAS 2022 |
| Hu, Zhu, Chang, Liang. UPDeT | No. Scenario-to-scenario. | Weights reused. | Yes, size. | Transformer weights. | Online | ICLR 2021 |
| Agarwal, Kumar, Sycara, Lewis. Transferable cooperative behaviour | No. Scenario-to-scenario. | Weights reused. | Yes, size (agent-entity graph). | GNN policy. | Online | AAMAS 2020 (extended abstract) |
| Zhou et al. Level-adaptive credit assignment (LA-Transformer, PIT) | No. Scenario-to-scenario. | Weights reused. | Population-invariant agent net. | "Coordination patterns" in a transformer. | Online | arXiv 2106.00517. No venue found. |
| Bettini et al. HetGPPO | No. One team. | Not federated. | Yes, heterogeneous bodies in one team. | n/a (training method). | Online | AAMAS 2023 |
| Fu, Jain, Howell, Ravichandar. CASH hypernetworks | No. New team compositions of one system. | Shared hypernetwork. | Yes, capability-aware. | Hypernetwork weights. | Online and IL | CoRL 2025 |
| Peng et al. TACTIC sparse coordination graphs | No. Multi-task within one learner. | Pooled. | Task settings vary. | Task-aware coordination graph. | Online | ICML 2026 (PMLR 306) |
| Jin et al. FedRL with environment heterogeneity (QAvg, PAvg) | Clients are single agents in different environments. | No data shared. Weights averaged. | Same spaces required. | Q-values or policy weights. | Online | AISTATS 2022 |
| Jiang et al. FedHPD | Clients are single agents. | No data, no weights. Shares action distributions on a public state set. | Different architectures allowed. Same task. | Action probability distributions. | Online | AAMAS 2025 (extended abstract) |
| Wang, Zhang, Zhou, Simchowitz, Tedrake. Fleet-Merge | Clients are robots with private datasets. Not teams. | No data pooled. Weights merged (permutation-aligned). | Same architecture. Different tasks. | RNN policy weights. | Offline (IL) | ICLR 2024 |
| Waibel et al. RoboEarth | Robots share via a cloud database. Not teams. | Knowledge, not raw data or weights. | Yes, hardware-independent format. | Maps, object models, action recipes. No learning of coordination. | n/a | IEEE Robotics and Automation Magazine 2011 |
| Fed-MADRL (dynamic spectrum access) | No. One system, users are agents. | Weights shared. | No. | Weights. | Online | NSF PAR record; venue not verified. |
| Li et al. LIET (LLM agents) | No. One team. | Shared "cooperation tips" list inside the team. | 3 to 4 agents (aggregator claim, unverified). | Text tips. | Online | arXiv 2506.07232. No venue found. |
| Omidshafiei et al. Learning to teach (LeCTR) | No. Peers in one team. | Advice, not weights. | No. | Action advice. | Online | AAAI 2019 (from memory; not re-verified in this search) |
| EC-HFRL, hierarchical FRL for UAV clusters | Clusters inside one fleet. No inter-cluster sharing. | Weights aggregated. | No. | Weights. | Online | arXiv 2605.02165. No venue. Pre-cutoff preprint. |

### Concurrent (arXiv after 2026-06-30; not prior work)

| Paper | Relevance |
| --- | --- |
| RELIC, arXiv 2607.16745 (v1 18 Jul 2026; comments say AAAI 2027) | Closest message format. Shared memory of textual "principles"; executable skills stay local; heterogeneous roles. LLM planning (routing, scheduling). Separate environments and server not stated in the abstract. |
| Post-training policy replication across team sizes, arXiv 2611.34035 | Size transfer (4 to 3, 4, 5 agents). Within one task. ID not verified. |
| Unifying partner and environment diversity for human-AI coordination, arXiv 2611.32031 (NeurIPS 2026 poster page exists) | Extends CEC line. Single learner. |
| What and where: conventions in humans and AI agents, arXiv 2610.20205 | Measures conventions. No transfer between teams. |
| Collective experience learning across 96 robots, arXiv 2610.25736 | Fleet-scale shared policy. Weights shared. Single-robot tasks. |
| OOD generalisation with sequence models in offline MARL, arXiv 2609.03667 | Finds diversity in agent counts matters most. Pooled data. Builds RWARE datasets. |
| FedGuide, arXiv 2609.18964 | Heterogeneous federated RL. Single-agent clients (abstract not read). |
| Mapless coordination of heterogeneous robot teams, arXiv 2612.17761 | One heterogeneous team. Not federated. |

## Gaps that remain

1. No work treats a whole team as the federated client. Federated RL clients are single agents or single robots.
2. No work moves coordination knowledge between teams that keep both data and weights private. FedHPD hides weights but needs a shared state set and same task.
3. Offline team-tactic learning (ODIS, HiSSD, BiKT) exists but always pools all tasks' data in one learner. No private, per-team version.
4. Size and body heterogeneity is solved inside one learner (UPDeT, RODE, CASH, STAIRS-Former), not across separate learners that never see each other's agents.
5. Roles are learned per team (ROMA, RODE) but never aligned across teams. No method matches "role A" in team 1 to "role A" in team 2.
6. No shared, inspectable coordination message (graph of role-based joint situations) exists in RL. Closest are text tips (LIET, inside one team) and text principles (RELIC, concurrent, LLM planning).
7. No noise control in this literature for "did the received knowledge help, or would local training have done the same". Worth stating as a protocol contribution.

## Candidate benchmarks (non-military)

| Benchmark | Why it fits | Offline datasets? |
| --- | --- | --- |
| Overcooked-AI (classic 5 layouts) | Kitchen work splitting, layout variation per team. | Yes: human-human and human-AI gameplay in the `overcooked_ai` repo (`human_aware_rl/static/human_data`). Layout names from memory: cramped room, asymmetric advantages, coordination ring, forced coordination, counter circuit. 2 agents only. |
| OvercookedV2 (ICLR 2025) and Overcooked Generalisation Challenge (JAX, procedural layouts) | Many layouts, layout generator for one team per layout. | No released offline datasets found. Must generate. |
| VMAS (DARS 2022): `give_way`, `multi_give_way`, `passage`, `joint_passage` | Exactly the doorway case: one robot yields in a narrow corridor. Heterogeneous bodies and team sizes are easy to set. | No public offline datasets found. Must generate. |
| Multi-Robot Warehouse (RWARE) | Shelf delivery, aisle congestion, varying sizes (tiny/small, 2 to 4+ agents). | Partly: RWARE datasets used by Oryx (NeurIPS 2025) and a 2026 OOD paper (release promised). Not listed on the OG-MARL docs page. Verify before use. |
| Level-Based Foraging (LBF) | Joint pickup needs coordination; easy size changes. | Unclear. A TIB record (DOI 10.57702/kwzxhm92) is titled "Level-based Foraging"; contents not checked. |
| POGEMA (ICLR 2025) | Multi-agent pathfinding, corridors and doorways, procedural maps, varying agent counts. | Expert data from centralised solvers mentioned; release not verified. |
| Multi-Agent MuJoCo (via OG-MARL) | Different body partitions (2x3 HalfCheetah, 2x4 and 4x2 Ant) give body heterogeneity. | Yes, OG-MARL. But coordination is inside one robot body, weak fit. |
| Flatland (trains) | Rail passing and waiting at junctions; 3 and 5 trains. | Yes, OG-MARL. |
| MPE simple_spread | Simple sanity check. | Yes, OG-MARL. |
| ThreeDWorld Multi-Agent Transport, Communicative Watch-And-Help | Household embodied teamwork. | No offline RL datasets; LLM-agent setting. |

Excluded as combat themed: SMAC, SMACv2 (most offline MARL datasets live here; note that reviewers will expect at least a mention).

## Sources

- Stone et al. AAAI 2010: https://ojs.aaai.org/index.php/AAAI/article/view/7529
- Mirsky et al. EUMAS 2022: https://arxiv.org/abs/2202.10450
- Other-Play: https://proceedings.mlr.press/v119/hu20a.html
- Shih et al. ICLR 2021: https://iclr.cc/virtual/2021/poster/2573
- Carroll et al. NeurIPS 2019: https://proceedings.neurips.cc/paper/2019/hash/f5b1b89d98b7286673128a5fb112cb9a-Abstract.html
- CEC: https://icml.cc/virtual/2025/poster/43490
- OvercookedV2: https://iclr.cc/virtual/2025/poster/28745
- OGC: https://arxiv.org/abs/2406.17949
- ODIS: https://iclr.cc/virtual/2023/poster/11262
- HiSSD: https://iclr.cc/virtual/2025/poster/30225
- BiKT: https://papers.neurips.cc/paper_files/paper/2025/hash/b7a55b1fa8f2500299e1af3562a1191d-Abstract-Conference.html
- STAIRS-Former: https://arxiv.org/abs/2603.11691
- MADT: https://link.springer.com/article/10.1007/s11633-022-1383-7
- Oryx: https://neurips.cc/virtual/2025/poster/117458
- ROMA: https://proceedings.mlr.press/v119/wang20f.html
- RODE: https://iclr.cc/virtual/2021/poster/2717
- Role assignment across team sizes: https://arxiv.org/abs/2204.12937
- UPDeT: https://arxiv.org/abs/2101.08001
- Agarwal et al.: https://arxiv.org/abs/1906.01202
- LA-Transformer: https://arxiv.org/abs/2106.00517
- HetGPPO: https://www.ifaamas.org/Proceedings/aamas2023/pdfs/p1485.pdf
- CASH: https://proceedings.mlr.press/v305/fu25a.html
- TACTIC: https://proceedings.mlr.press/v306/peng26f.html
- Jin et al.: https://proceedings.mlr.press/v151/jin22a.html
- FedHPD: https://arxiv.org/abs/2502.00870
- Fleet-Merge: https://arxiv.org/abs/2310.01362
- RoboEarth: https://ai.uni-bremen.de/research/roboearth
- LIET: https://arxiv.org/abs/2506.07232
- EC-HFRL: https://arxiv.org/abs/2605.02165
- RELIC (concurrent): https://arxiv.org/abs/2607.16745
- OG-MARL: https://instadeepai.github.io/og-marl
- VMAS: https://arxiv.org/abs/2207.03530
- POGEMA: https://arxiv.org/abs/2407.14931
