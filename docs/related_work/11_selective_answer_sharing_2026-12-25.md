# Selective answer sharing: literature check (25 Dec 2026)

Question (owner): agents share answers, not data and not weights, and may decline to answer. Does this exist?
Source: one subagent web search. Abstracts and search snippets only, no full reads. Venues marked (unverified) are from memory.

**Verdict.** No paper found combines answer sharing, a sender's own choice to refuse, and a planner that copes with the gaps. Each part exists alone. Partial sharing as such is common in federated learning and must not be claimed.

## Prior work (arXiv on or before 2026-06-30)
| Paper | Shares | Sender withholds? | Receiver copes with gaps? |
| --- | --- | --- | --- |
| Selective-FD, Shao, Wu, Zhang, Nature Communications 2024, arXiv 2304.01731 | predictions on proxy samples | yes, on samples it judges out of distribution (quality, not privacy) | yes, classification only, no planning |
| Cronus, Chang et al., arXiv 1912.11279 | predictions on public data | no | robust to poisoned answers |
| FedMD, FedDF (ids not retrieved) | outputs on public data | no | no |
| FedQHD, Hou et al., arXiv 2605.29002 | Q-values on shared anchor states, averaged | no, every client answers | no |
| FedHPD, arXiv 2502.00870, AAMAS 2025 | action distributions on public states | no | no |
| FedHQL, Fan et al., arXiv 2301.11135 | black-box heterogeneous Q-learners | no | no |
| Cha et al., arXiv 1907.06536 | averaged policies on proxy states | no | no |
| Torrey and Taylor, AAMAS 2013 (not retrieved) | actions at states | by budget only | n/a |
| Omidshafiei et al., arXiv 1805.07830 | advice, learns when to advise | no privacy refusal | n/a |
| Ilhan et al., arXiv 2104.08440, 2104.08441 | budgeted advice | teacher may refuse, for competence | n/a |
| Lehman, Stern, Shani, arXiv 2605.14119 | multi-agent path finding that hides locations | hides plans, not learned knowledge | n/a |
| arXiv 2502.08001 | shows a server can infer membership from clients' answers in federated distillation | motivation for refusal | n/a |

Also known from memory, not searched: layer-wise partial sharing (FedPer, FedRep, LG-FedAvg, FedBN), selective gradient sharing (Shokri and Shmatikov 2015), split learning, federated unlearning. A client can also keep private data out of the shared model's training.

## Concurrent (after 2026-06-30; listed, no weight in the verdict, not cited unless accepted)
TRACE, arXiv 2610.00822 (robots keep maps private with masked zones). PiSAs, arXiv 2607.05318. "Escaping Path Mirages in Offline Goal-Conditioned RL", arXiv 2610.40130 (single agent, landmark graphs; relevant to dead ends).

## To cite if the withholding result enters the paper
Selective-FD, FedQHD, FedHPD, Cronus or FedMD, Torrey and Taylor 2013, Omidshafiei et al. 2019.

## Not searched
Machine unlearning in federated learning.
