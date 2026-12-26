# Team-of-Teams MARL: implementation plan

Dec 15, 2026 · @Shubham Pateria

## Summary

We build Team-of-Teams Q-learning (working name **ToT-Q**): a two-level cooperative MARL method where both levels are teams. It is tested online and offline on non-military benchmarks. The go/stop gate is a toy coupling sweep in week 2.

**Claims the paper must support**

1. Nested value factorization makes the top level learn faster than a flat or single-commander hierarchy.
2. Coupling terms between sub-teams beat methods that assume independent sub-teams once sub-teams interact.
3. Joint training with cross-level credit beats frozen two-stage training, and the gap grows with coupling strength.
4. The same structure transfers to offline MARL, where hierarchy and factorization reduce extrapolation error over a large joint action space.

**Theory:** T1 (nested consistency) and T2 (cost of freezing under coupling).

**Venue:** ICML 2027 with a reduced online scope (full paper due January 22, 2027). The full version, with offline results and released datasets, goes to NeurIPS 2027.

**Origin:** the iCGF brigade, battalion and company hierarchy. No military data or environments appear in the paper.

## Problem setup

The setting is a two-level cooperative Dec-POMDP. N low-level agents are partitioned into K sub-teams. M commander agents form the top-level team.

- Each commander m controls a set of sub-teams C(m). Every sub-team has exactly one commander.
- Every c steps (the decision interval), commanders pick goals g\_k for their sub-teams from a finite goal set G. Examples: a target region, an enemy group, a zone or a role.
- Low-level agent i in sub-team k acts every step on its observation o\_i and its sub-team's goal g\_k.
- The team reward r is shared. Each sub-team also has a goal-conditioned reward r\_k(s, a\_k, g\_k), defined by the environment wrapper (for example, progress toward the target region).
- The partition into sub-teams is fixed per episode in the main experiments. Variable partitions are an extension.

**Coupling strength.** For sub-teams k and l, ε\_kl is the largest change in sub-team l's goal-conditioned value caused by sub-team k's actions, with goals held fixed. ε = max over pairs. ε = 0 means independent sub-teams, which is the ALMA assumption.

```latex
\varepsilon_{kl} = \max_{s, g, a_k, a_k'} \left| Q_l(s, g_l \mid a_k) - Q_l(s, g_l \mid a_k') \right|
```

The three-level iCGF case (brigade, battalion, company) is the same structure applied twice. The paper presents two levels and states the recursive extension.

## Method

ToT-Q has four networks: agent utilities, sub-team mixers, a top mixer with coupling terms, and commander goal utilities. All train together from one replay buffer.

### Networks

1. **Agent utility** Q\_i(o\_i, g\_k, a\_i). A GRU agent network as in PyMARL, with the sub-team goal embedded and concatenated. Parameters are shared within a sub-team type.
2. **Sub-team mixer** Q\_k(s, g\_k, a\_k) = Mix\_k(Q\_i for i in k; s, g\_k). A QMIX hypernetwork conditioned on state and goal, with non-negative weights. Sub-team mixers share parameters, with a sub-team ID embedding.
3. **Commander utility** U\_m(o\_m, g\_C(m)). Scores the goals commander m assigns. It factorizes per sub-team to keep the goal space linear: U\_m = sum over k in C(m) of u\_m(o\_m, k, g\_k).
4. **Top mixer with coupling.** Combines commander utilities, the sub-team values evaluated at greedy actions, and the pairwise terms.

```latex
Q_{\text{tot}}(s, \mathbf{g}) = \textstyle\sum_m \alpha_m(s)\, U_m + \sum_k w_k(s)\, \bar Q_k(s, g_k) + \sum_{(k,l) \in \mathcal{E}} f_{kl}(\bar Q_k, \bar Q_l; s) + r_\theta(s)
```

Here α\_m, w\_k ≥ 0 come from hypernetworks on s. Q̄\_k is the sub-team value at its greedy joint action. f\_kl is an MLP with non-negative weights on its Q inputs, so it is monotonic in both. The edge set E holds sub-team pairs within an interaction radius, or all pairs when K ≤ 4. The residual r\_θ(s) depends on state only, so it cannot change any argmax.

### Losses

- **Top TD loss** on semi-MDP transitions (s\_t, g\_t, R\_t:t+c, s\_t+c). The target uses greedy goals per commander and a target network, as in QMIX.
- **Sub-team TD loss** per step on the goal-conditioned reward r\_k plus λ times the team reward. λ starts at 0.1 and is swept.
- **Joint gradient.** The top loss back-propagates into the sub-team mixers and agent networks with weight β. β = 0 is a stop-gradient, which reproduces frozen-style training and serves as an ablation.

### Cross-level credit

At the end of each decision interval, two errors are computed per sub-team.

```latex
\delta^{\text{sub}}_k = G_k - Q_k(s_t, g_k) \qquad \delta^{\text{cmd}} = R_{t:t+c} + \gamma^c \max_{\mathbf{g}'} Q_{\text{tot}}(s_{t+c}, \mathbf{g}') - Q_{\text{tot}}(s_t, \mathbf{g}_t)
```

G\_k is sub-team k's goal-conditioned return over the interval. Two ways to use the split are tested:

- **Variant A, weighting.** Sub-team k's TD loss is weighted up when |δ\_sub\_k| is large. The commander loss is weighted up when δ\_cmd is large and every δ\_sub\_k is small, meaning the sub-teams did as predicted and the goals were wrong.
- **Variant B, credit reward.** Sub-team k receives an extra reward w\_k(s) · δ\_cmd spread over the interval. This passes top-level outcomes down to the sub-team that the mixer holds responsible.

Variant A is the default. B is kept if it wins on the toy sweep.

### Online training loop

1. Roll out episodes. Commanders act every c steps with ε-greedy over goals. Agents act every step with ε-greedy over actions.
2. Store step transitions and the interval boundaries in one episode buffer.
3. Each update samples episodes and computes both TD losses and both credit errors in one pass.
4. Warm start: the first 10% of steps train sub-teams on random goals with the top level fixed. Joint training follows. The top learning rate is half the low-level rate.

### Offline variant (ToT-CQL)

Offline datasets carry no goals, so goals are relabeled in hindsight.

1. **Goal relabeling.** Split each trajectory into windows of c steps. The goal for sub-team k in a window is what it achieved by the window's end: its region, its target enemy group, or its zone. This follows HIRO-style relabeling, applied per sub-team.
2. **Sub-team assignment.** Fixed partitions come from the environment (squads, zones, units). Where there are none, agents are clustered by position at episode start.
3. **Conservative losses at both levels.** A CQL penalty over actions in each sub-team mixer and over goals in the top mixer. An OMIGA-style implicit variant is the backup if CQL is unstable on the large goal space.
4. **Claim tested offline:** factorization over goals and sub-teams shrinks the space the conservative penalty must cover, so ToT-CQL beats flat offline methods most on large teams and low-quality data.

## Theory plan

The paper needs two results. T1 is short and should be written in week 1. T2 carries the novelty argument and needs the toy sweep to confirm its shape.

**T1, nested consistency (two-level IGM).** Assume each sub-team mixer is monotonic in its agent utilities, and the top mixer is monotonic in every U\_m and every Q̄\_k, with a state-only residual. Then decentralized greedy choice is globally greedy: each commander maximizes its own U\_m, each agent maximizes its own Q\_i given its goal, and the result maximizes Q\_tot.

- Proof sketch: monotonicity at each level plus composition of monotonic functions. The coupling terms are monotonic in both arguments, so they preserve the argmax. The residual does not depend on goals or actions.
- Point to state clearly: this holds for the factorized class only, as with QMIX. Representational limits carry over and are discussed, not hidden.

**T2, cost of freezing under coupling.** Compare two procedures: (a) train sub-teams on goal-conditioned rewards, freeze them, then train commanders; (b) joint training with coupling terms.

- Target statement: the value lost by (a) relative to the best two-level policy has a lower bound that grows with coupling strength ε on a constructed family of games. On the same family, (b) reaches the optimum.
- Construction: a two-sub-team game where sub-team 1 can take a costly support action that raises sub-team 2's reward by ε. Frozen sub-team 1 never learns the support action, because its own goal reward penalizes it.
- Upper bound side: the frozen gap is at most a constant times K·ε·c/(1−γ), using the coupling definition and a standard simulation-lemma argument.
- Fallback if a clean lower bound is hard: prove the construction result only, and show the general trend empirically with the coupling sweep.

**Out of scope for this paper:** convergence of joint training, and sample-complexity bounds. Both are named as limitations.

## Environments for online experiments

Four environments, ordered by priority. The toy and SMACv2 are required for any submission. RWARE and SaveTheCity complete the full paper. Google Research Football is a stretch goal.

| Priority | Environment | Agents | Sub-teams and commanders | Goal set G | Coupling source | Role in paper |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | Coupled Zones (new toy, JAX) | 8 to 32 | 2 to 8 zone teams, 1 to 2 commanders | Target cell per zone team | Tunable ε: one team's support action raises a neighbour's reward | T2 check, coupling sweep, ablations |
| 2 | SMACv2 via JaxMARL SMAX, final runs on SMACv2 | 10, 20 per side | 2 to 4 squads, 1 commander team | Enemy group or map sector per squad | Shared enemies, focus fire, drawing fire | Main online benchmark |
| 3 | RWARE (multi-robot warehouse), zoned | 8 to 20 | 2 to 5 zone teams | Shelf column or delivery lane | Aisle congestion, shared goal stations | Non-combat benchmark, offline link |
| 4 | ALMA SaveTheCity | As in ALMA | Agent groups per building | Building to protect | Shared resources across buildings | Direct comparison with ALMA |
| 5 (stretch) | Google Research Football, 5v5 or 11v11 | 4 to 10 | Defence, midfield, attack units | Field zone or opponent to mark | Passing chains across units | Shows generality |

### Coupled Zones toy (build in week 1)

- Grid split into K zones, one zone team per zone, each with a target to capture.
- Each team can spend steps on a support action (clearing a shared corridor). Support costs the team ε\_cost and raises the neighbour's capture reward by ε.
- ε is the single knob, swept over {0, 0.25, 0.5, 1, 2} times the base reward.
- Written in JAX so a full sweep (5 values × 6 methods × 5 seeds) runs in hours on one GPU.

### Wrappers needed

1. **Sub-team partition and goal API.** One wrapper interface, `partition()`, `goal_space()`, and `goal_reward(k, g)`, shared by all environments.
2. **SMACv2:** squads by unit index at spawn. Goals are enemy cluster IDs, computed by k-means on enemy positions every c steps, or map sectors. Goal reward is damage dealt to the target cluster, or progress into the sector.
3. **RWARE:** zones are fixed column bands. Goals are requested shelves within the zone. Goal reward is delivery of a goal shelf.
4. **SaveTheCity:** reuse ALMA's subtask definitions as goals.

## Offline RL datasets

Use OG-MARL for public datasets and generate our own sub-team datasets where none exist. All OG-MARL datasets are stored as Flashbax Vaults, hosted on Hugging Face (InstaDeepAI/og-marl), with tools to profile and subsample them ([OG-MARL](https://github.com/instadeepai/og-marl), [Formanek et al. 2024](https://arxiv.org/html/2409.12001v1)).

| Dataset | Source | Scenarios | Quality levels | Sub-team structure | Use |
| --- | --- | --- | --- | --- | --- |
| SMACv2 | OG-MARL | terran\_5\_vs\_5, zerg\_5\_vs\_5, terran\_10\_vs\_10 | Replay | Squads by unit index | Main offline benchmark; 10v10 for team-of-teams |
| SMACv1 | OG-MARL | 3s5z\_vs\_3s6z, 27m\_vs\_30m, 2c\_vs\_64zg, 5m\_vs\_6m | Good, Medium, Poor | Squads by unit type or index | Large-team cases, comparison with published numbers |
| SMACv1 | OMIGA, CFCQL (converted in OG-MARL) | corridor, 6h\_vs\_8z, 3s\_vs\_5z | Expert, medium, medium-replay, mixed | Squads by index | Match baselines on their own data |
| RWARE | AlberDICE (converted in OG-MARL) | tiny and small, 2 to 6 agents | Expert | Zones | Small sanity check only; too few agents for sub-teams |
| Coupled Zones | Ours | ε ∈ {0, 0.5, 1, 2} | Expert, medium, random, mixed | Zones | Offline coupling sweep |
| RWARE zoned | Ours | medium and large, 8 to 20 agents | Expert, medium, mixed | Zones | Non-combat offline result |
| SMACv2 20v20 | Ours | protoss, terran, zerg 20\_vs\_20 | Medium, mixed | 4 squads | Scale result |

### Generating our own datasets

1. Train QMIX and MAPPO policies online. Save checkpoints at about 30%, 60% and 100% of final return for poor, medium and expert data.
2. Roll out 1M transitions per level per scenario. Mixed = equal parts of the three levels.
3. Write to Flashbax Vaults in the OG-MARL format, so OG-MARL baselines run on them unchanged.
4. Run the OG-MARL profiling tools (return distribution, joint state-action coverage) and report them in the appendix.
5. Release the datasets with the paper. This is a contribution reviewers value.

### Goal relabeling for offline data

No dataset has goals. Relabel every dataset with the same wrapper used online (window length c, achieved goal at window end). Report the relabeling rule in the paper and ablate c ∈ {4, 8, 16}.

## Methods to compare

Each baseline answers one reviewer question. Official code is used where it is released; otherwise the method is reimplemented in our codebase and that is stated in the paper.

### Online baselines

| Group | Method | Venue | Question it answers |
| --- | --- | --- | --- |
| Flat | VDN, QMIX | ICML 2018 (QMIX) | Does hierarchy help at all? |
| Flat | QPLEX | ICLR 2021 | Does a stronger flat mixer close the gap? |
| Flat | MAPPO | NeurIPS 2022 | Does a strong policy-gradient method close the gap? |
| Grouping | VAST | NeurIPS 2021 | Is sub-team value grouping without commanders enough? |
| Grouping | GoMARL | NeurIPS 2023 | Is learned grouping without commanders enough? |
| Grouping | QSCAN | NeurIPS 2022 | Is sub-team coordination inside one mixer enough? |
| Hierarchical | ALMA | NeurIPS 2022 | Single allocator, independent subtasks |
| Hierarchical | HAVEN | AAAI 2023 | Two-level value decomposition without sub-teams |
| Hierarchical | HMASD | NeurIPS 2023 | One team skill for the whole team |
| Hierarchical | Feudal MARL (Ahilan and Dayan) | 2019 | Manager-worker hierarchy |
| Applied recipe | Frozen two-stage (iCGF style) | ours | Cost of freezing under coupling |

### Offline baselines

| Group | Method | Venue | Question it answers |
| --- | --- | --- | --- |
| Conservative | IQL+CQL, MADDPG+CQL (OG-MARL) | OG-MARL | Standard offline baselines |
| Conservative | MAICQ | NeurIPS 2021 | Implicit constraint, value factorization |
| Conservative | CFCQL | NeurIPS 2023 | Counterfactual conservatism per agent |
| Implicit | OMIGA | NeurIPS 2023 | Global-to-local implicit regularization |
| Policy | OMAR | ICML 2022 | Actor regularization |
| DICE | AlberDICE | NeurIPS 2023 | Strongest on RWARE data |
| Sequence | Oryx | NeurIPS 2025 | Current many-agent offline method in OG-MARL |
| Skills | ODIS, HiSSD | ICLR 2023, ICLR 2025 | Offline skill hierarchies without sub-team teams |
| Ours, flat | ToT-CQL with K = 1 | ours | Effect of sub-team structure alone |

### Ablations of ToT-Q and ToT-CQL

1. No coupling terms (f\_kl = 0).
2. No residual.
3. No cross-level credit (plain joint TD).
4. Stop-gradient, β = 0.
5. Frozen two-stage.
6. Single commander instead of a commander team (M = 1).
7. Decision interval c ∈ {4, 8, 16}.
8. Credit variant A versus B.
9. Dense versus sparse coupling graph E.

## Experiments

Six research questions map one-to-one to figures. RQ1 is the go/stop gate.

| RQ | Question | Setup | Figure or table |
| --- | --- | --- | --- |
| RQ1 | Does frozen training fail as coupling grows, and does ToT-Q hold? | Coupled Zones, ε sweep, ToT-Q versus frozen, ALMA, QMIX | Final return against ε, one line per method |
| RQ2 | Does ToT-Q beat flat, grouping and hierarchical baselines? | SMACv2 10v10 and 20v20, RWARE zoned, SaveTheCity | Learning curves plus a win-rate table |
| RQ3 | Does the gain grow with the number of sub-teams? | K ∈ {2, 4, 8} in Coupled Zones and SMACv2 20v20 | Return against K |
| RQ4 | Which piece matters? | All 9 ablations on Coupled Zones (ε = 1) and SMACv2 10v10 | Ablation table |
| RQ5 | Does the structure help offline? | OG-MARL SMACv1/v2 plus our datasets, all quality levels | Offline score table per dataset and quality |
| RQ6 | Does cross-level credit blame the right level? | Inject a faulty sub-team (random actions) or faulty commander (random goals) | Share of credit to the faulty unit over training |

### Protocol

- **Seeds:** 10 per online configuration and 5 per offline configuration.
- **Statistics:** interquartile mean with 95% stratified bootstrap intervals and performance profiles, as recommended by Agarwal et al. (2021) and Gorsane et al. (2022).
- **Budgets:** 10M environment steps on SMACv2 and 5M on the other online environments. 300k gradient steps for offline methods.
- **Tuning:** the same hyperparameter budget for every method (20 trials on one scenario per environment), then frozen across scenarios.
- **Offline evaluation:** 32 evaluation episodes per checkpoint. Report the final checkpoint, not the best.

### Metrics

- Win rate (SMACv2), deliveries per episode (RWARE), task success (SaveTheCity, Coupled Zones), normalized score (offline).
- Sample efficiency: steps to reach 80% of the best final return.
- Wall-clock time per update, to show the coupling terms stay cheap.

## Codebase and compute

Run almost everything in JAX. Real SMACv2 is reserved for the final table, because full sweeps on StarCraft II are too slow.

### Stack

| Part | Base | Why |
| --- | --- | --- |
| ToT-Q online, Coupled Zones, SMAX | JaxMARL | Vectorized environments; sweeps run on one GPU |
| Final SMACv2 runs, PyTorch baselines (VAST, GoMARL, ALMA, QPLEX) | EPyMARL or PyMARL2 | Baselines are released on this stack |
| ToT-CQL offline, offline baselines | OG-MARL | Vault loaders, baselines and profiling tools in one place |
| RWARE, SaveTheCity | Original environments behind the shared wrapper | One goal API for all environments |
| Logging | Weights and Biases, one project per RQ | Every figure regenerated from logged runs |

### Repository layout

1. `tot/networks`: agent, sub-team mixer, commander, top mixer with coupling.
2. `tot/losses`: top TD, sub-team TD, credit variants A and B, CQL terms.
3. `envs/wrappers`: partition and goal API, goal relabeling for offline data.
4. `envs/coupled_zones`: the toy.
5. `data`: dataset generation and Vault export.
6. `experiments`: one config per RQ.
7. `analysis`: IQM, bootstrap intervals, all paper figures.

### Run counts

| Block | Runs |
| --- | --- |
| RQ1 coupling sweep | 5 ε × 6 methods × 10 seeds = 300 short JAX runs |
| RQ2 on SMAX | 6 scenarios × 12 methods × 10 seeds = 720 runs |
| RQ2 on real SMACv2 | 2 scenarios × 4 methods (ToT-Q and the best 3) × 5 seeds = 40 runs |
| RQ4 ablations | 9 ablations × 2 environments × 10 seeds = 180 runs |
| RQ5 offline | About 20 datasets × 10 methods × 5 seeds = 1,000 runs |

Open item: GPU hours depend on the cluster. Measure one SMAX run and one OG-MARL run in week 1 and rescale these counts before committing to the full grid.

## Timeline

The full plan does not fit ICML 2027. The ICML deadline is Jan 22, 2027, five weeks from now, with abstracts due Jan 14, 2027. Submit a reduced scope to ICML and the full version to NeurIPS 2027.

*Chart: The Dec 28 coupling gate decides whether the ICML sprint continues (ICML 2027 sprint · 5 weeks, 1 gate)*

The gate on Dec 28, 2026 checks RQ1: if frozen training shows no gap against ToT-Q at ε ≥ 1, the online paper stops and effort moves to the offline track.

| Track | Scope | Target |
| --- | --- | --- |
| ICML 2027, reduced | Method, T1, T2 construction, Coupled Zones sweep, SMAX RQ2 and RQ4, small real SMACv2 table | Full paper January 22, 2027 |
| NeurIPS 2027, full | Everything above plus RWARE, SaveTheCity, offline ToT-CQL, released datasets, RQ3 and RQ6 | Deadline not yet confirmed; typically May |

### Week-by-week for the ICML sprint

1. **Week 1 (Dec 15 to 21):** shared wrapper, Coupled Zones in JAX, ToT-Q networks and losses, T1 written. Time one SMAX run.
2. **Week 2 (Dec 22 to 28):** RQ1 coupling sweep against frozen, ALMA, QMIX. Gate decision on December 28.
3. **Weeks 3 to 4 (Dec 29 to Jan 11):** SMAX baselines and ablations. T2 construction proof. Start real SMACv2 runs for the final table.
4. **Week 5 (Jan 12 to 21):** abstract on January 14, figures, writing, appendix. Freeze results on January 18.
5. **January 22:** submit.

### After ICML submission (toward NeurIPS)

1. Generate and release offline datasets (Coupled Zones, RWARE zoned, SMACv2 20v20).
2. Implement ToT-CQL in OG-MARL and run RQ5.
3. Add RWARE and SaveTheCity online, RQ3 scale and RQ6 credit tests.

## Risks and mitigations

| Risk | Effect | Mitigation |
| --- | --- | --- |
| Coupling sweep shows no gap | No core result | Stop at the week 2 gate. Fall back to an offline-only paper on hierarchy for large-team offline MARL |
| Reviewers read it as ALMA plus VAST | Novelty rejection | Lead with T2 and the coupling sweep; RQ6 shows credit goes to the right level |
| Joint training is unstable | Noisy curves, weak baselines comparison | Warm start, slower top learning rate, target networks at both levels, gradient clipping on β path |
| Hand-made goals and partitions look engineered | Generality questioned | One wrapper rule per environment, stated up front; ablate partition by clustering instead of fixed squads |
| Goal relabeling biases offline results | Unfair offline comparison | Give flat baselines the same relabeled goals as extra input in one control run |
| Baseline code is missing or broken | Missing rows | Reimplement in our stack and label it; drop a baseline only with a stated reason |
| Compute runs short | Thin grid | Cut real SMACv2 to the final table; keep the full grid on SMAX |
| ICML deadline too close | Rushed paper | Submit the reduced scope below; full version to NeurIPS 2027 |

## References

- [ICML 2027 dates](https://icml.cc/Conferences/2027/Dates): abstracts January 14, 2027; full papers January 22, 2027 (AoE).
- [OG-MARL repository](https://github.com/instadeepai/og-marl): datasets, Vaults, baselines including Oryx.
- [Putting Data at the Centre of Offline MARL (Formanek et al., 2024)](https://arxiv.org/html/2409.12001v1): 88 converted datasets, including OMIGA, CFCQL, OMAR and AlberDICE data.
- [VAST (NeurIPS 2021)](https://proceedings.neurips.cc/paper/2021/file/c97e7a5153badb6576d8939469f58336-Paper.pdf)
- [QSCAN, Multiagent Q-learning with Sub-Team Coordination (NeurIPS 2022)](https://proceedings.neurips.cc/paper_files/paper/2022/file/bd31bfd4caa85bffe07a35568182cdfa-Paper-Conference.pdf)
- [HMASD (NeurIPS 2023)](https://proceedings.neurips.cc/paper_files/paper/2023/file/c276c3303c0723c83a43b95a44a1fcbf-Paper-Conference.pdf)
- [ALMA (NeurIPS 2022)](https://arxiv.org/pdf/2205.14205)
- [Reachability-Certified Subteam Decomposition (2026)](https://arxiv.org/abs/2609.08366)
- [COMAD, offline multi-agent continual cooperation (2026)](https://arxiv.org/abs/2606.25389): uses ODIS and HiSSD as offline skill baselines.
- Other cited methods (QMIX, QPLEX, MAPPO, GoMARL, HAVEN, feudal MARL, MAICQ, CFCQL, OMIGA, OMAR, AlberDICE, ODIS, HiSSD): add BibTeX from their papers during writing.
