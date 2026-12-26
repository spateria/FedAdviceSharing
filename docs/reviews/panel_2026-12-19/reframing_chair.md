AREA CHAIR SUMMARY: reframed paper, 20 reviewers

Verdict. The reframing moved the panel from weak reject to weak accept. Fifteen of twenty now say the reframed paper is enough for ICML. Nobody says the problem is new in kind. Everybody says the measured finding is new. Two 3-seed rows carry the new headline and are the main obstacle to a secure accept.

1. Novelty (question a)

Count: 0 say nothing is novel. 0 say the problem class is new. 7 say "yes, modest or narrow" (R7, R11, R13, R16, R17, R18, R19). 4 say "partly" (R1, R4, R12, R20). 9 say "not a new problem, a new measurement" (R2, R3, R5, R6, R8, R9, R10, R14, R15). All 20 agree on the content of the novelty.

What is novel, in the panel's words. The problem is heterogeneous multi-robot topological map merging in a shared frame (Saeedi 2016; Huang and Beevers 2005), which the paper's own Sec. 5 calls settled, plus FedLCB-Q's premise that disjoint coverage suffices collectively. What no prior work measured is the executor. In robotics the local planner is engineered and works everywhere by construction. Here it is an offline-RL controller trained on one region and one body. Sharpest statement (R8): "The finding is the controller's carry, not the merge." R13 adds why it matters: merged equals pooled equals oracle, "so the controller, not the map, is the bottleneck." Three reviewers (R7, R9, R12, R17) name an uncited ICML 2020 precedent, Hejna, Abbeel and Pinto, which decouples an x-y high level from per-body low levels.

Sharpest statement of why it is not novel (R3): the result is "close to by-construction: the controller's input (body state plus channel displacement) carries no region information, so transfer is expected wherever the controller can act at all." Several reviewers note the technical report itself predicts the outcome ("a union suffices").

2. Score for the reframed paper (question b)

Round 2: 11 at 3, 9 at 4, mean 3.45. Now: 5 at 3 (R1, R2, R3, R5, R9), 15 at 4, mean 3.75. Six reviewers moved up (R4, R6, R7, R8, R10, R14). None moved down. Nobody gives 5. Every reviewer who moved says the same thing: the reframing removed their stated objection (contribution iii overbilled, the falsified "exactly where" sentence, 3-seed differences over-read) and added no evidence, so 4 is the ceiling. The five holding at 3 accept that the reframing fixes the honesty defects but judge a well-measured predictable result below the ICML bar. R9 calls it a strong CoRL or RLC paper.

The panel's shared reservation about the reframing itself: the new headline has two clauses that rest on 3 seeds x 10 episodes, which violates the reframing's own rule 4. "Different bodies" rests on the mixed point-plus-ant fleet (Table 1 dagger rows, 0.86 and 0.72); the 8-seed bodies differ only by a signed action permutation. "Equal to pooled and oracle" rests on Table rev (0.89/0.89/0.88; 0.96/0.94/0.96) where per-seed swings reach 0.08 to 0.20. Until rerun, several reviewers say it may only be stated as "indistinguishable at this protocol".

3. Additions ranked by how many asked

1. Mixed point-plus-ant fleet at 8 seeds x 50 episodes, with centralised-plus-planner reference, worst agent and Wilcoxon, moved into Table 1 proper. 19 reviewers (all but R14, who asks for a point/ant/humanoid fleet instead).
2. Pooled-channel map and oracle-graph rows at 8 seeds x 50 episodes with paired test. 18 reviewers (all but R5, R8). Evaluation only, CPU, cheap.
3. Graded controller-generalisation ablation (absolute instead of relative subgoal input, or shrinking training regions), which Sec. 6 admits is missing. 15 reviewers (R1, R3, R4, R5, R6, R9, R11, R12, R13, R14, R15, R16, R17, R18, R19).
4. A third body or a positive setting beyond two mazes and the 512-state puzzle (humanoidmaze most often). About 15 reviewers.
5. Related work: cite the robotics map-merging line properly, Hejna et al. 2020, and action advising (Torrey and Taylor 2013), stating the exact difference. 13 reviewers.
6. Fix stale text even under "nothing else changes": App. B "is running", App. D collusion sentence and jitter count, 0.24 vs 0.25, 0.87 vs 0.85, abstract "above pooled". 13 reviewers.
7. A channel-respecting federated baseline (averaged channel-only high-level policy, fedavg_high_xy) in the bytes table. 5 reviewers (R1, R2, R3, R8, R13).
8. Scene isolation runs separating controller failure from map fragmentation. 4 (R5, R8, R10, R20).
9. Tuning disclosure or held-out goal set. 3 (R2, R7, R12). Estimated or noisy channel: 2 (R1, R3). Centralised per-seed values: 2 (R7, R17).

4. Most cited rejection risk

All 20 give the same risk in different words: a reviewer reads the paper as settled shared-frame map merging plus a relative-subgoal controller plus Dijkstra, with the result the authors themselves predict, measured on two OGBench mazes and one puzzle, where the only genuine body difference sits at 3 seeds x 10 episodes. Limited novelty, not a method, measurement note.

5. What I checked

Confirmed from the files:
- gen/table_perseed.tex: 8 seeds, 50 episodes, every control arm p = 0.00781, merged point per-seed 0.79 to 0.99, no overlap with any control. Centralised rows (table1.tex: 1.00/0.94/0.90/1.00) have no per-seed values or sd (R7, R17 correct).
- gen/table_rev.tex: merged/pooled/oracle 0.89/0.89/0.88 and 0.96/0.94/0.96; strict 0.62 vs plain 0.71 at 5 percent false edges. main.tex line 117 to 120 marks the mixed fleet rows as 3 seeds, 10 episodes. main.tex line 56 confirms the 8-seed bodies differ by action permutation.
- Abstract (main.tex line 38) still says "above a map built from everyone's pooled channel trajectories". Table rev shows equal. R2, R16, R20 correct.
- appendix.tex line 21 still says the per-band stock GCIQL run "is running at the time of this draft" while gen/numbers.tex line 78 holds 0.19/0.44/0.45/0.16. R3, R5, R6, R7, R16, R17, R18, R20 correct.
- appendix.tex line 30 still has the "two in one quadrant confirmed each other's false edges" sentence; line 32 has "flagged 3, 3, 2 of 3". I did not check the logs, so R6 and R9's claim about what the logs show stands as PLAUSIBLE, not confirmed.
- main.tex line 139 says direct 0.00 to 0.24; table1.tex says 0.25. Lines 157 and 161 say large ant + bridge 0.87; table1.tex says 0.85. Line 125 says own map 0.03 to 0.46 and single map 0.00 to 0.45; table1.tex says 0.49 and 0.47. R11 and R18 correct.
- gen/report_data.md (5492 lines) contains no bases_ or graph_bases tags, although the technical report Sec. 14 says the Sec. 7a runs were inserted. R7 and R12 correct.
- main.tex line 98 states honest violation rates 0.00 to 0.12. R14's claim that logs show 0.25 to 0.34 is unverified by me.

No reviewer claim I checked was contradicted by the files.

Recommendation. Run additions 1 and 2 before the ICML deadline. Both are evaluation-only on existing checkpoints. With them the headline is supported at the Table 1 protocol and the paper is a secure weak accept. Without them the headline must be softened to "indistinguishable at 3 seeds" and "bodies differ by action permutation at full protocol". Fix the stale text in item 6 regardless. Addition 3 is the one that would turn the finding into a mechanism and is the best use of any remaining GPU time.