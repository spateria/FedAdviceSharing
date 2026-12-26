# Team-of-Teams MARL (ToT-Q): evaluation of the plan, 2026-12-15

Owner instruction: evaluate as a separate track. Do not start any work on it yet. Plan copy: `PLAN_team_of_teams_marl.md`.
Separation: iCGF-derived. If started, it lives in its own folder and repo outside the FL tracks, with no military data, environments or framing in write-ups.

## Verdict

The idea is sound and the week-2 gate (Coupled Zones coupling sweep) is the right first test. The ICML 2027 sprint is not credible on this server
(4x A5000, one person, two FL tracks running): the plan's own run counts are about 1,200 online runs plus 12 baselines, 7 of them PyTorch reimplementations.
Realistic path: toy gate as a cheap probe (about 3 days build + 2 GPU-days), paper to NeurIPS 2027.

## Novelty

- Strong: claim 2 (coupling terms between sub-teams against ALMA's independence assumption) and RQ6 (credit to the right level). Neither is tested in the literature.
- Weak as written: T2 (cost of freezing). Frozen two-stage is an applied recipe, not a published method; the construction makes it fail by design. Reframe as
  "cost of ignoring coupling" with ALMA as the baseline; keep frozen as an ablation.
- Named risk is real: ALMA + VAST + QMIX hypernetworks + QPLEX-style pairwise terms. T1 is a composition of known IGM arguments. The paper lives on RQ1 and RQ2 margins.

## Feasibility on this server

| Item | Plan | Here |
| --- | --- | --- |
| Coupled Zones sweep, 300 JAX runs | week 2 | feasible, 1-2 GPU-days |
| SMAX 6 scenarios x 12 methods x 10 seeds | weeks 3-4 | only JaxMARL-native methods (QMIX, VDN, MAPPO, IPPO); ALMA, VAST, GoMARL, HAVEN, HMASD, QSCAN, feudal need JAX ports (weeks each) or non-vectorised PyTorch runs |
| Real SMACv2, 40 runs at 10M steps | weeks 3-5 | SC2 is CPU-bound, about 1-2 days per run; does not fit |
| 10 seeds, IQM, 20-trial tuning per method | all | right protocol, multiplies compute 10-20x |

## Conflicts

- Compute: subgoal teaching has priority (owner, 2026-12-15). Three tracks on four GPUs finish none well.
- Person-time: ToT-Q week 1 is a full build; same week as the subgoal learned-space gate.
- Framing: SMACv2 "enemy group" and "commander" read military; RWARE and SaveTheCity are the clean benchmarks for the write-up.

## Recommendation

1. Do not start this week. Finish the subgoal gate first.
2. Cheapest useful signal: Coupled Zones toy with ToT-Q, frozen, ALMA-style independent, QMIX: 4 methods x 5 epsilon x 5 seeds in JAX. Answers RQ1.
3. Target NeurIPS 2027 with the full baseline table and released offline datasets. Keep ICML 2027 for whichever FL track is ready.
4. If ICML is still attempted: toy sweep + SMAX with JaxMARL-native baselines + one small real SMACv2 table; lead with the coupling result.

Honest odds: ICML 2027 under 15% with this compute; NeurIPS 2027 reasonable if RQ1 shows a clear gap at epsilon >= 1.
