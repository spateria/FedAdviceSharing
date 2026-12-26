# Handover: Federated Subgoal Teaching

Written 14 December 2026 for a new Claude session on the GPU server.
Owner: Shubham Pateria, Senior Research Scientist, SMU Singapore.
Companion document: `HANDOVER_federation_growth.md`. Both projects run in parallel on the same server.

Read section 11 (rules) before writing anything for the owner.

---

## 1. Target and status

| Item | Value |
| --- | --- |
| Target venue | ICML 2027 as the stretch target. IJCAI as the planned target. The owner decides. Confirm deadlines on the official sites. None were verified in the session that wrote this. |
| Status | Idea validated only in tabular gridworlds on CPU. No neural-network result exists. |
| Next action | The gate experiment in section 7. It decides go or stop. |
| Honest odds | Unknown until the gate is run. Do not present this as an ICML paper yet. |

## 2. The idea

**One line.** Agents that learn different tasks in different bodies teach each other what to aim for, through a server, while each keeps its data and policies private.

**Motivation, as the owner wants it stated.** Agents learning to solve different tasks can help each other by sharing and teaching. A senior nurse tells a new nurse: when the patient is agitated in the evening, lower the lights and play familiar music. The advice names a situation, a goal and an approximate way forward. The new nurse works out the details with her own patient.

**A teaching** has three parts:

| Part | Caregiver example | In control terms |
| --- | --- | --- |
| Situation | She is agitated at dusk | An abstract state |
| Goal | Calm her down | The agent's task goal. Each agent knows its own. |
| How, approximately | Lower the lights, play familiar music | A subgoal: an intermediate state to bring about |

The exact how (which song, what timing) is the private low-level policy.

**Why not share something else.**

| Shared object | Carries | Limit |
| --- | --- | --- |
| Policy weights | How to act | Tied to one body. Measured: agents with different dynamics fell to 0.06 success. |
| Value network | How good a state is for one task | Tied to that task's reward |
| Representation or prototypes | How to perceive | Says nothing about what to do. Main rival. Untested. |
| Action distributions | What to do in given states | Needs shared states. Actions belong to the teacher's body. |
| Low-level world model | How the world responds to actions | Depends on body and action space. Strong when bodies match. |
| Subgoal teachings | What to aim for, in which situation | Needs a shared space for situations and subgoals |

**Where each approach should win** (reasoning, not yet measured beyond row 2 and 3 in a gridworld):

| Fleet | Best thing to share |
| --- | --- |
| Same body, same task | Policy |
| Same body, different tasks | World model or skill layer |
| Different bodies, related tasks | Subgoal teachings |
| Different bodies, unrelated tasks | Little |

## 3. Architecture

Two variants are on the table. The owner accepted a small shared encoder on 12 December, then proposed the abstract world model on 13 December. Treat variant B as the current design and variant A as the fallback.

**Variant A: small shared encoder plus teaching pool**

| Part | Shared? |
| --- | --- |
| Subgoal encoder: maps an agent's state into a common space | Yes, aggregated by the server. Small. |
| Teaching pool: (situation, goal, subgoal) triples | Yes, matched and merged by the server |
| High-level policy: which teaching to use for this agent | Private |
| Low-level policy: how this body reaches a subgoal | Private |
| Experience | Private |

**Variant B: private encoders, shared abstract world model (current)**

- Each agent keeps a private encoder built for its own sensors. It is never sent.
- The shared object is a transition model in the subgoal space: given a situation and a chosen subgoal, predict the next situation. It contains no actions and no body states.
- Each agent trains its encoder so that the shared abstract model predicts its own experience. All encoders are pulled toward the one space in which a single abstract model is correct for everyone. Agreement comes from fitting the same dynamics.
- A teaching is an answer read out of the abstract model by planning.
- Each agent keeps a private estimate of which subgoals its body can reach and at what cost.

**In both variants:** an acceptance test. An agent drops a teaching that repeatedly fails on its own task.

**Why this is defensible against "a centralised abstract world model plus averaging".** Centralised cross-body methods align bodies by pooling data. Here no data leaves an agent and sensors differ, so encoders cannot even be averaged. The paper's contribution must be agreement without pooled data. If plain averaging of a known method does as well, the defence fails. That comparison must be in the paper.

## 4. Claims the paper must prove

1. Policy sharing breaks when bodies differ. Subgoal teaching does not.
2. Agents with different bodies and sensors can reach one shared abstract space through aggregation, without exchanging data.
3. A few numbers of teaching buy a measurable speed-up, and the benefit grows with the size of the world.
4. A new agent with a new body learns faster from day one, and existing agents are unharmed.
5. Teaching adds value on top of a shared representation alone. (Key ablation.)

Status: claim 1 shown in a gridworld. Claim 3 shown in a gridworld. Claim 2 shown only for discrete region statistics in an asymmetric gridworld. Claims 4 and 5 not shown beyond one gridworld joining test.

## 5. Experiments done (all tabular, NumPy, CPU)

Code and raw results are in the archive `subgoal_teaching_code_results.tar.gz` (folder `fhrl/`). Success rate is the fraction of episodes completed. All agents in a run have different tasks unless stated.

### g1.py: flat sharing against skill sharing (four rooms, 8 agents, 10 seeds)

Task: visit two landmarks in order. "Flat" shares one value table. "Skills" shares a reach-the-landmark layer and keeps a private high level. After 30,000 steps per client:

| Distinct tasks among 8 clients | Flat alone | Flat shared | Skills alone | Skills shared |
| --- | --- | --- | --- | --- |
| 1 | 0.71 | 1.00 | 1.00 | 1.00 |
| 2 | 0.76 | 0.54 | 1.00 | 1.00 |
| 4 | 0.47 | 0.31 | 1.00 | 0.99 |
| 8 | 0.65 | 0.21 | 1.00 | 1.00 |

With 8 tasks, skills shared reached 0.96 at 2,000 steps against 0.46 alone. Alone catches up by 4,000 steps. Caveat: landmarks were given to the method for free, and most of the win over flat comes from hierarchy, with or without federation.

### g2.py: joining and different dynamics

- A new client with a new task joined 7 trained clients: 0.96 success after 500 own steps, against 0.06 from scratch. Existing clients unchanged (0.990 against 0.991).
- Different dynamics (actions rotated) with shared skill policy: 2 of 8 rotated clients fell to 0.01. With 4 of 8, everyone fell to 0.43 to 0.52. Alone: 0.97.

### g3.py: subgoal sharing against policy sharing (agents must discover subgoals)

Message is a list of useful cells, at most 2 numbers per agent, against 43,264 numbers for the skill table. Success after 8,000 steps:

| Shared | All same dynamics | 2 of 8 differ: those 2 | 2 of 8 differ: other 6 |
| --- | --- | --- | --- |
| Nothing | 0.75 | 0.60 | 0.81 |
| Subgoals only | 0.95 | 0.91 | 0.95 |
| Skill policy only | 0.68 | 0.06 | 0.71 |
| Both | 0.99 | 0.01 | 0.94 |

24 useless subgoals in the pool cut success from 0.95 to 0.80. Caveat: all tasks are built from the same 8 places.

### g4.py: teachings with a situation (room, goal label, subgoal)

| Shared | 2,000 steps | 4,000 | 8,000 | Worst agent at 8,000 |
| --- | --- | --- | --- | --- |
| Nothing | 0.25 | 0.56 | 0.78 | 0.01 |
| Subgoals only | 0.34 | 0.90 | 0.97 | 0.73 |
| Situation and subgoal teachings | 0.34 | 0.84 | 1.00 | 0.99 |
| Skill policy | 0.53 | 0.60 | 0.76 | 0.10 |

With 2 of 8 agents rotated: those agents reach 1.00 with teachings, 0.08 with policy sharing. Wrong teachings injected for every context: 1.00 falls to 0.85. About 525 teachings per run, three numbers each.

### g5.py: agreement under private scrambled observations

Each agent sees cells through a private permutation, builds a private 4-region abstraction by spectral clustering of its own transitions, and sends only a 4 by 4 table of region statistics plus region sizes.

| World | Method | Agents correctly aligned |
| --- | --- | --- |
| Asymmetric rooms | Shared abstract statistics | 99% |
| Symmetric rooms | Shared abstract statistics | 10% (chance 12.5%) |
| Symmetric rooms | Statistics plus shared goal labels as anchors | 16 to 19% |

Downstream (symmetric world): perfect alignment 0.43 at 250 steps against 0.36 alone, equal by 2,000. Wrong alignment without an acceptance test: 0.82 at 2,000, worst agent 0.21. With the acceptance test: 0.96, worst agent 0.73. Caveats: the anchor mechanism failed. The four-room world is too easy to show a benefit.

### g6.py: benefit against world size (agreement given)

Worlds of 4, 9, 16, 25 rooms. Eight places of interest. Success in the second half of training:

| Rooms | Alone | Shared | Worst agent alone | Worst agent shared | Wrong agreement, no test | Wrong agreement, with test |
| --- | --- | --- | --- | --- | --- | --- |
| 4 | 0.94 | 0.95 | 0.71 | 0.77 | 0.76 | 0.92 |
| 9 | 0.85 | 0.95 | 0.23 | 0.73 | 0.47 | 0.83 |
| 16 | 0.83 | 0.95 | 0.29 | 0.70 | 0.27 | 0.69 |
| 25 | 0.80 | 0.92 | 0.15 | 0.51 | 0.15 | 0.56 |

Almost all gain comes from sharing where things are. Sharing only the abstract map (room adjacency) added little, because agents learn adjacency quickly themselves. The abstract world model should matter more where connections are hard to find (locked doors, one-way routes). That was not tested.

### What has never been done

- Any neural network.
- The shared encoder (variant A) or encoder training through a shared abstract model (variant B).
- Any standard benchmark.
- Any baseline beyond alone and policy or skill sharing.

## 6. Literature position

Basis: about 27 keyword searches over 12 and 13 December. OpenReview was not searched. "Opened" means a page summary was read, not the full paper.

| Paper | Relation | Read |
| --- | --- | --- |
| Hejna, Abbeel, Pinto, ICML 2020, Hierarchically Decoupled Imitation for Morphological Transfer, arxiv.org/abs/2003.01709 | Transfers the subgoal-choosing level from a simple robot to a complex one. Two agents, one direction, no server. The work we could be accused of adding a server to. | Summary |
| Xiong et al., ICLR 2025, Linear Speedup of Personalized Federated RL with Shared Representations, arxiv.org/abs/2411.15014 | Shares a feature representation with personal weights. Proves speedup for linear features. Main rival. | Summary |
| Jin et al., 2022, Federated RL with Environment Heterogeneity, arxiv.org/abs/2204.02634 | Shows a flat shared policy suits no client when environments differ. | Title and prior knowledge |
| Zhu, Heath, Mitra, 2024, Towards Fast Rates for Federated and Multi-Task RL, arxiv.org/abs/2409.05291 | One policy for clients with different rewards. Names personalised policies as future work. | Summary |
| FederatedSkill (arxiv 2606.03143), P-FedSkill (arxiv 2611.33707), FedSkillGit (arxiv 2610.21348), FedAgentKE (alphaxiv 2607.21361), all 2026 | Language-model agents share text skills or knowledge units through a server. Same architecture as ours, for text. Must be cited as the nearest work. | Two opened, two titles |
| Fickinger et al., Cross-Domain Imitation Learning via Optimal Transport, arxiv.org/abs/2110.03684 | Aligns two control domains with different state spaces. Theorem: recovery up to an isometry. Same ambiguity we measured. Pairwise. | Summary |
| Zhang et al., Learning Cross-Domain Correspondence for Control with Dynamics Cycle-Consistency, arxiv.org/abs/2012.09811 | Alignment through a dynamics model. Two domains, both datasets in one place. | Summary |
| Zhang et al. (Meta), 2026, Hierarchical Planning with Latent World Models, arxiv.org/abs/2604.03208 | A coarse world model whose predictions serve as subgoals. Single agent. | Summary |
| Huang et al., ICML 2026, Cross-Embodiment Robot Foundation World Models with Latent Actions | Centralised latent-action world model across bodies. | Abstract |
| Eklund, 2026, Federated learning for unpaired multimodal data, arxiv.org/abs/2601.17986 | Clients with different data types align through a small public anchor set and similarity matrices. Closest federated alignment mechanism. No identifiability proof. | Summary |
| Omidshafiei et al., AAAI 2019, Learning to Teach in Cooperative Multiagent RL, arxiv.org/abs/1805.07830 | Action-level advising between agents. | Title |
| F-DRL (MDPI Information 17(3) 232), FedVLA (arxiv 2508.02190), FedHPD (arxiv 2502.00870) | Federated RL sharing a dynamics encoder, a robot model trunk, or distilled policies. | Summaries or titles |

Not found: many agents with private data and different observations agreeing on an abstract space through a shared model, for learned control. Not found: federated options or skills with learned low-level policies and theory.

**Before any novelty claim goes into a paper:** read Hejna et al. and Xiong et al. in full. Search OpenReview for ICLR 2027 submissions on federated skills, subgoal sharing, and cross-embodiment federated RL.

## 7. Gate experiment (run first)

**Purpose.** Test whether teaching through a learned shared space helps agents with different bodies. This is the make-or-break step.

Run in this order. Stop at the first failure and report.

| Stage | Setup | Runs | Rough cost |
| --- | --- | --- | --- |
| Pilot | Point body only. Two to four agents in a small maze with different action mappings (for example permuted or rescaled actions) and different goals. Teaching against alone. | 4 | 2 to 5 GPU-hours |
| Lean gate | Point and ant in the same medium maze, each with its own goals. Teaching against alone. 2 seeds. | 4 | about 20 GPU-hours |
| Careful gate | 2 mazes, 3 methods (alone, policy averaging where shapes allow, teaching), 3 seeds. | 18 | about 110 GPU-hours |

Cost figures are guesses from memory (about 3 hours per million gradient steps for one agent). **Time one run first and replace them.**

**Pass.** Agents learn faster with teaching than alone, per agent, beyond seed noise. Report every agent, not only the mean.

**Fail.** No gain over alone after two different encoder designs. Then the ICML version closes. A smaller paper remains: agents with the same sensors and different dynamics, where no encoder is needed.

**Implementation sketch for the lean gate**

1. Base learner: a hierarchical goal-conditioned offline method. HIQL is the natural choice because OGBench reports it. This is from memory. Check the OGBench repository for the reference implementations and use one of them unchanged as the "alone" arm.
2. Each agent trains on its own body's dataset in the same maze layout.
3. Shared space for subgoals: start with the simplest option that is honest. In maze tasks the x-y position is common to all bodies. Use it first as an oracle shared space to get an upper bound on what teaching can give. Then replace it with a learned space (variant A or B) and measure the loss.
4. Teaching: agents exchange subgoals (and, in the second step, an abstract transition model) in the shared space. Low-level policies are never exchanged.
5. Acceptance test: an agent drops a teaching that fails repeatedly.

The oracle-space run is important. If teaching does not help even with a perfect shared space, stop there.

## 8. Full experiment plan (only after the gate passes)

| Experiment | Must show |
| --- | --- |
| Three bodies (point, ant, humanoid), three maze sizes | Teaching helps across bodies |
| Body-difference sweep | The crossover point where world-model or policy sharing falls below teaching |
| New agent with a new body joins | Faster start, existing agents unharmed, per agent, against a noise floor |
| Message-size curve | Bits of teaching against learning speed |
| Symmetric layouts | Whether agreement survives symmetry, and what breaks the tie |
| Harder knowledge | Tasks where connections are costly to discover (the abstract world model should pay here) |

**Baselines**

| Group | Methods |
| --- | --- |
| Bounds | Each agent alone. Pooled training as upper bound where bodies allow. |
| Federated RL | Policy averaging. Shared representation with personal heads (a neural version of Xiong et al., built by us, and the paper must say so). Skill-policy averaging. |
| Transfer and teaching | Hejna et al. high-level transfer. Policy distillation on shared states. Action advising. |
| Ablations | Subgoals without situations. No acceptance test. Private encoders with no aggregation. Shared encoder with no teachings (tests claim 5). |

Estimated total: 2,000 to 3,000 GPU-hours. Three seeds and two maze sizes cut that to about 1,000.

## 9. Environments and data to set up

**OGBench** (offline goal-conditioned RL benchmark, Park et al., ICLR 2025). Repository: https://github.com/seohongpark/ogbench . Paper: https://arxiv.org/abs/2410.20092 .

- Why: the same mazes are recorded with a point, an ant and a humanoid. Same world, different bodies.
- Install and dataset names: **read the repository README. Do not trust this document for exact commands.** From memory, installation is `pip install ogbench`, datasets download on first use through a helper such as `ogbench.make_env_and_datasets(<name>)`, and names look like `pointmaze-medium-navigate-v0`, `antmaze-large-navigate-v0`, `humanoidmaze-giant-navigate-v0`. All of this is unverified.
- Needs MuJoCo. Evaluation means rolling out policies in the simulator on CPU. Humanoid episodes are long, so CPU cores can limit throughput before GPUs do.
- Check disk needs on the README before downloading the giant and humanoid sets.

**Optional later:** D4RL or Minari (AntMaze, Maze2D, Franka Kitchen), MiniGrid key-and-door tasks, Crafter. Not needed for the gate.

**No dataset from the federation-growth project is needed here.**

## 10. Running in parallel with the federation-growth project

| Topic | Arrangement |
| --- | --- |
| Directories | `~/work/subgoal_teaching/` and `~/work/fed_growth/`. Separate git repositories. Separate `results/` folders. |
| Python environments | Two separate environments. This project needs the OGBench stack and MuJoCo. Growth needs PyTorch and scientific Python only. Keeping them apart avoids version conflicts. |
| GPUs | Growth runs are small classifiers. One GPU, or a share of one, is enough for it. Give the rest to this project. Pin with `CUDA_VISIBLE_DEVICES`. |
| Packing | Networks here are small. Several runs can share one GPU. Measure memory for one run, then pack. |
| CPU | Reserve cores for MuJoCo evaluation. Growth data preprocessing is CPU-heavy once and then cheap. Do the growth preprocessing first, while this project's datasets download. |
| Sessions | One tmux session per project. Log every run to a file with the command line, git commit, seed and start time. |
| Order of work | Day 1: time one OGBench run and start growth preprocessing. Then run the growth gate (cheap, decides fast) on one GPU while the pilot and lean gate run on the others. |
| Reporting | One short status file per project, updated after every batch: what ran, numbers per agent or per site, what failed. |

## 11. Rules for this work

1. **Never fabricate results.** Report only numbers produced by code that ran. Mark anything reimplemented from a paper as a reimplementation.
2. **Report per agent**, with the worst agent, and against a noise floor obtained by repeating the same run with another seed. A constant learning rate once produced a false 61% "harmed" between identical runs in the growth project. Use learning-rate decay and always run the noise control.
3. **State limits with every result.** The owner wants the verdict first and directly: is it a go or a stop, is it an ICML paper or not.
4. **Writing style for anything the owner reads:** short sentences. No em dashes. No lead-in or sign-off around a deliverable. Say what something is, avoid "not X, but Y" framing. Define every term. Keep answers brief. The owner has said "too verbose" several times.
5. **Motivation text:** state the opportunity positively. Do not open by negating something.
6. **This is SMU research.** Keep it separate from NexusOcean. No maritime framing.
7. **Check novelty claims** against section 6 and the two full reads before they enter a paper.
8. **Ask before large spends.** Anything above the careful gate needs the owner's go.

## 12. Files in the archive

`subgoal_teaching_code_results.tar.gz`

| File | Content |
| --- | --- |
| `fhrl/g1.py`, `g1_T2000.json`, `g1_T8000.json`, `g1_T30000.json`, logs | Flat against skills |
| `fhrl/g2.py`, `g2.json` | Joining and different dynamics |
| `fhrl/g3.py`, `g3.json`, `g3.log` | Subgoal sharing against policy sharing |
| `fhrl/g4.py`, `g4.json` | Teachings with situations |
| `fhrl/g5.py`, `g5.json`, `g5.log` | Agreement under scrambled observations |
| `fhrl/g6.py`, `g6.json` | Benefit against world size |

Run any script with `python3 gN.py` from inside `fhrl/`. `g1.py` takes steps and seeds as arguments, for example `python3 g1.py 8000 10`. `g6.py` takes the number of seeds. NumPy only.

**Slides.** A 10-slide deck, "Federated Subgoal Teaching", exists as a private artifact owned by the owner: https://claude.ai/artifact/JxrG9v2Nc5nhvu8Y3Hq2k5 . It predates the abstract world model idea and the g5 and g6 results.
