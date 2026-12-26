# Research Directions Explored, and Why Two Remain

Written 14 December 2026. Covers the search for a publishable federated-learning paper between 6 and 14 December 2026.
Owner: Shubham Pateria, Senior Research Scientist, SMU Singapore.
Companion documents: `HANDOVER_subgoal_teaching.md` and `HANDOVER_federation_growth.md`.

---

## 1. Starting point

- Two rejected papers on federated time-series learning: FedTKL (ICML 2026) and FedTLR (NeurIPS 2026). Five of six reviewers accepted the problem. Rejections were about method novelty and evidence.
- Goal: a paper deep enough for ICML or IJCAI. Non-incremental, with novelty in the shared federated learning itself, strong experiments, and a problem a reader understands at once.
- Wider context: the group is pursuing a larger funded project on caregiver AI. This paper search is separate research. Caregiver AI appears below only as a motivating application for one of the two final directions.

## 2. The final two directions

| Direction | One line | State |
| --- | --- | --- |
| **Safe admission in a growing federation** | When new clients join a trained federation, a guard filters their updates so that no existing site gets worse, whether the newcomer is honest, unlabelled or adversarial. | Pilot evidence on four real datasets. Small models, CPU. |
| **Federated subgoal teaching** | Agents with different bodies and tasks teach each other what to aim for, through a server, while data and policies stay private. | Gridworld evidence only. The core experiment has not been run. |

Neither is an ICML paper today. Safe admission is closer to a paper. Subgoal teaching has the deeper problem and the weaker evidence.

## 3. Every direction examined, in order

| # | Direction | How it was tested | Verdict | Deciding reason |
| --- | --- | --- | --- | --- |
| 1 | Clients exchange a time-scale ("speed") parameter | Design review | Dropped | The owner judged it too thin: averaging on top of a local learner. |
| 2 | Heterogeneity breaks federated averaging (the FedTKL premise) | Federated against pooled and local training on Electricity, Traffic, wearables | Not supported | Federated averaging matched pooled training within about 1%. |
| 3 | Averaging distortion as the core problem | Same experiments | Not supported | Same result as row 2. |
| 4 | Label-free federated model testing | Framing only | Dropped | The owner found it unrealistic. Sites have labels and nobody deploys on a proxy score. |
| 5 | Regression when a group joins ("continual federation") | Joining tests on six datasets with a noise control | Real effect, then judged occupied, then reopened as safe admission | See section 4. |
| 6 | Federated mixture of experts | Literature search | Not a headline | Crowded since 2021. Usable as a tool. |
| 7 | Federated LoRA | Literature search | Not a headline | Very crowded. Usable as a tool. |
| 8 | Growth with unlabelled clients | Literature search, then experiments | Closed as a method direction | Unlabelled newcomers harmed existing sites and gained nothing under pseudo-labels, entropy minimisation and a confidence gate. |
| 9 | Hopping: gradual adaptation across a chain of unlabelled clients | Literature search, then experiments on three real chains and one synthetic | Not supported | Hopping never beat doing nothing on real chains. Two chains had almost no shift. The third was a class-mix shift. |
| 10 | Two-way transfer between a federation and new groups | Literature search | Taken in plain form | pFedDSH (CVPR 2026 Findings) already defines forward and backward transfer for batches of joining clients. |
| 11 | FedART for growth | Abstract only (PDF not reachable) | Set aside | The owner judged it a method looking for a problem. |
| 12 | Safe model releases (a site decides whether to deploy a new version) | Reasoning | Dropped | The owner's objection: a site evaluating a model locally is simple. The remaining difficulty leads into crowded Pareto and personalisation work. |
| 13 | Label budgeting across a federation | Literature search | Occupied | Federated active learning is an established field. A 2026 paper asks almost the same question. |
| 14 | Federated patient models, with tunable sharing | Reasoning and dataset check | Not an ICML paper | Close to personalised federated learning. Learned sharing weights exist. Real home-sensor data is small (TIHM, 56 homes). Better suited to the funded project than to ICML. |
| 15 | Federated hierarchical reinforcement learning | Literature search and gridworld tests | Kept, and refined into subgoal teaching | See section 5. |
| 16 | More unlabelled sensors give better learning (scaling idea) | Not tested | Not disproved, low priority | Accepted for centralised training. The federated curve would likely trace the centralised one, since federated matched pooled on this data. Needs raw signals and a GPU. |
| 17 | Heterogeneity unique to time series (sampling rate, channels, time scale) | Literature search | Not closed by prior work, but no demonstrated problem | A few preprints with simulated heterogeneity. Downsampling to a common rate was competitive in one. One real effect in our data: a model trained at one bearing speed fails at another. |
| 18 | Federated domain adaptation in general | Prior knowledge and searches | Too crowded | Many papers since 2020, mostly on images. |
| 19 | A findings paper on per-site evaluation | Existing results | Viable at TMLR or a workshop | Not ICML level alone, in the owner's judgement and mine. |

## 4. How safe admission emerged

1. **The finding.** When a group joins a trained federation, the average often stays flat while a fixed set of existing sites gets worse. The same sites lose on a rerun. A noise control is needed to see it: a constant learning rate once produced a false 61% "harmed" between identical runs.
2. **The mechanism.** A site's change in loss is approximately its gradient times the model's displacement. Rank correlation 0.99 on wearables.
3. **Why it was closed.** Gains (NeurIPS 2025), pFedDSH (CVPR 2026 Findings) and Wang et al. (CVPR 2026) already address clients joining. I judged the remaining measurement gap too thin for a top venue.
4. **Why it reopened.** Two corrections from the owner on 13 December. First, a findings paper with a method can go to ICML. Second, the existing protection tools were built for tasks changing at fixed clients, and nobody had applied them per site to clients joining. All three competing papers report averages only.
5. **The method.** A guard that removes from the newcomers' update every component along an existing site's gradient. It follows directly from the mechanism. A size limit on updates covers the first-order weakness.
6. **The evidence.** For honest labelled newcomers the guard wins clearly on bearings and does not beat simple weight blending on wearables and ECG. For adversarial newcomers the guard with size limit held existing sites at the noise floor under three attacks on two datasets, where coordinate median left 35 to 51% harmed and a Gains-style penalty gave no protection.
7. **The unifying claim.** One mechanism for three kinds of newcomer. That is a stronger paper than any single case.

What it still lacks: the real baselines on standard models, adaptive attacks, a fix for the many-sites case, a proved bound, and a standard robust-learning benchmark.

## 5. How subgoal teaching emerged

1. **Federated hierarchical reinforcement learning** was raised by the owner. It fits his expertise in hierarchical and multi-agent reinforcement learning. Searches found shared policies, shared representations, shared dynamics and shared text skills for language-model agents, and no federation of learned skills or options.
2. **First test.** Sharing one flat policy degrades as client tasks diverge. Sharing a skill layer holds. Most of the gain came from hierarchy itself, and the federated gain was an early speed-up.
3. **The owner's objection.** Different agents' skill policies cannot be averaged. Correct in general. This moved the design from sharing skills to sharing subgoals.
4. **The owner's stated aim.** Agents teaching each other how to do something without sending data or full policy networks.
5. **Key result.** Sharing the skill policy destroyed agents with different dynamics (0.06 success). Sharing subgoals lifted them (0.91).
6. **The owner's correction on content.** A teaching must carry the approximate how: in this situation, for this goal, do roughly this. A bare goal is not a teaching.
7. **The role of the server.** Agents with different sensors need a common space for situations and subgoals. Building it jointly from private experience is the federated problem.
8. **The owner's refinement.** Share a world model in the subgoal space instead of a low-level world model. It contains no actions and no body states, so it is common to different bodies.
9. **Defence against "known method plus averaging".** Centralised methods align bodies by pooling data. Here the shared abstract model itself is the anchor: each agent trains a private encoder so that the shared model predicts its own experience.
10. **Evidence so far.** Agents with private scrambled observations agreed on an abstract space 99% of the time in an asymmetric world and at chance in a symmetric one. The benefit of shared knowledge grew with world size. Wrong agreement was costly and grew worse with size.

What it still lacks: any neural-network result, the shared encoder or abstract model with learned encoders, a symmetry-breaking rule, and every baseline beyond learning alone and policy sharing.

## 6. Why these two and not the others

| Criterion | Safe admission | Subgoal teaching | The closed directions |
| --- | --- | --- | --- |
| A failure that simple fixes do not remove | Yes for adversarial newcomers and for bearings. Partly for wearables, where blending is as good. | Yes. Policy sharing collapses across bodies. | Usually no. Plain averaging or a simple baseline absorbed the effect. |
| A principle | Loss change equals gradient times move | Share what to aim for, keep how private | Mostly borrowed |
| Federation does real work | Existing sites supply the directions to protect | The shared space can only be built jointly | Often an add-on |
| Evidence | Four real datasets | Gridworld | Negative or thin |
| Prior work | Occupied at the level of averages. Per-site protection not found. | Pieces exist pairwise and pooled. The federated many-agent version not found. | Occupied |

## 7. Patterns worth remembering

1. **Every direction with a ready dataset and an obvious setting already had occupants.** Searching for an empty problem in federated learning did not work. The two survivors came from a measured effect and from the owner's own aim.
2. **Federation is the cause only of the gap to centralised training.** On the sensor data tested, that gap was about 1%. Report the centralised number first.
3. **Averages hide who loses.** Per-site results with a noise floor changed the picture more than once.
4. **Simple baselines are strong.** Weight blending, downsampling and learning alone matched purpose-built methods several times. Any method must be compared with them.
5. **My verdicts moved more than once.** I closed federation growth and structural heterogeneity too firmly and reopened both after the owner pushed. Verdicts that rest on searches or on small experiments should be read as provisional.
6. **The owner's standing judgements:** a strong problem is understood instantly. A framing built by adding qualifiers until no prior paper matches lacks taste. Motivation should state the opportunity positively.

## 8. Limits of all of the above

- Experiments used small one-hidden-layer NumPy models on hand-built features, or tabular gridworlds, on a two-core CPU.
- Baselines from other papers were cut-down reimplementations.
- Literature verdicts rest on keyword searches and page summaries. OpenReview was never searched. Several close papers were not read in full.
- Odds quoted for acceptance are judgements with no data behind them.
