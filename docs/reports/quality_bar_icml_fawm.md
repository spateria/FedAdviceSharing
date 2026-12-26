# Quality bar for ICML 2027: FAWM against the closest ICML 2025 and 2026 papers

Written 2026-12-18 from the six notes in `docs/research_notes/ICML related work for FAWM/`, `docs/reports/related_work_synthesis_fawm.md`, and sections 0 and 4 of `docs/PAPER_OUTLINE_fawm.md`. "Not in notes" means the notes do not record it, not that the paper lacks it. Unchecked by a person (rule 5).

Terms. OGBench protocol: 8 seeds, 5 goals, 50 rollouts per goal, averaged over the 800K, 900K and 1M checkpoints. Standard set: GCBC, GCIVL, GCIQL, QRL, CRL, HIQL; 2026 papers add OTA and SAW.

## 1. The fifteen closest ICML papers

| Paper | Venue | Environments or domains | Seeds | Baselines | Theory | Ablations | Negative result or limitation with numbers | Spotlight or oral |
|---|---|---|---|---|---|---|---|---|
| GAS (Baek et al.) | ICML 2025 | OGBench antmaze navigate, stitch, explore; scene-play; D4RL kitchen; visual variants: 3 domains | 4 | 7 (GCBC, GCIQL, QRL, CRL, HGCBC, HHILP, HIQL) | None in notes | Yes: TE filter (75.3 to 88.3 on giant-stitch), node selection, subgoal sampling, H_TD | No limitation section; H_TD sensitivity 70.7 to 73.6 on scene-play; weaker on pixels | Poster |
| TTGS (Opryshko et al.) | ICML 2026 | OGBench antmaze, humanoidmaze, scene, cube, puzzle: 5 families | 8 | 5 base agents (HIQL, GCIQL, QRL, SAW, OTA), each with and without the wrapper | None in notes | Random against clustered nodes (no gain); trust region T | Yes: manipulation gains 0 to 2 points; cube-triple 4 to 4; puzzle-4x5 12 to 13 | Poster |
| ALPS (Shehmar et al.) | ICML 2026 | Maze2D; OGBench pointmaze, antmaze, humanoidmaze, cube, scene: 6 families, state and pixel | 8 state, 4 pixel; Wilcoxon with Holm-Bonferroni | 6 (standard set) | None in notes | BC prior effect reported; full list not in notes | Yes: cube-double 2 ± 1; scene 26 against GCIQL 51; teleport mazes | Poster |
| AQM (Kobanda et al.) | ICML 2026 | 2 (a navigation benchmark, a video-game-like environment) | Not in notes | Not in notes | Not in notes (no theorem recorded) | Not in notes | Not in notes | Poster |
| BGSS (Liang et al.) | ICML 2026 | D4RL and OGBench navigation and manipulation (AntMaze 96.5, Kitchen 84.7) | Not in notes | Not in notes | Yes: bottleneck routing near optimal in hitting time | Not in notes | Not in notes | Poster |
| CoGHP (Choi et al.) | ICML 2026 | OGBench pointmaze, antmaze, cube, scene, plus visual: 4 families | 8 (4 pixel and sensitivity) | 8 (standard set plus OTA, SAW) | None in notes | Yes: Mixer against Transformer (42 against 2 on cube-triple); causal mixer (42 to 27); subgoal count H; generation order | Yes: H sensitivity; "excessive hierarchical decomposition can interfere with precise control" | Poster |
| LAVL (Kang et al.) | ICML 2026 | 22 OGBench datasets over antmaze, humanoidmaze, cube, scene | 8 (5 in appendix) | HIQL, OTA, CGCIVL, GCIQL named; reproduced rows marked with a dagger; full list not in notes | None in notes | Not in notes | Partial: "policy extraction ... remains challenging"; cube-triple 11 ± 2 not framed as a limitation | Poster |
| CGCIVL (Ke et al.) | ICML 2025 | OGBench pointmaze, antmaze, humanoidmaze, cube, scene, puzzle: 6 families | 8 | 6 (standard set) | None in notes | Not in notes | None in notes; its cube and scene numbers fall to 23 and 56 in LAVL's reproduction | Poster |
| HIDI (Wang et al.) | ICML 2025 | Reacher, Pusher, Point Maze, Ant Maze U and W, Ant Fall, Ant FourRooms, stochastic and image variants: 7 or more | 10 trials, 95 percent CI | 5 (HIRO, HRAC, HIGL, SAGA, HLPS) | None in notes | Yes: HIDI-A, HIDI-B, diffusion steps, selection probability, GP weight | Not in notes | Poster |
| Offline federated deep RL (Xu et al.) | ICML 2026 | D4RL: 1 domain | Not in notes | 7 offline FDRL base methods it improves | None in notes | Not in notes | Not in notes | Poster |
| LAC-WM (Huang et al.) | ICML 2026 | Dexterous manipulation; modified LIBERO: 2 | Not in notes | 1 (EAC-WM) | None in notes | Scaling curve over number of pretraining embodiments | Yes: the explicit-action model declines as embodiments are added; gains +46.7 and +11.7 | Poster |
| Byzantine robust gossip (Gaucher et al.) | ICML 2025 | MNIST, CIFAR-10 on Two World and Erdos-Renyi graphs: 2 datasets | Not in notes | 3 (ClippedGossip, NNA, IOS) plus a new attack | Yes: contraction theorem plus impossibility theorem; breakdown 2b < mu_min | Not in notes | Impossibility theorem (negative result in theorem form) | Poster |
| Robustness against no-attack accuracy (Yang et al.) | ICML 2025 | Theory only | n/a | CWTM, CM, GM, Krum, NNM discussed | Yes: lower bound epsilon >= f/(n-f), tight for CWTM | n/a | The paper is a negative result: a clean-case cost is unavoidable | Spotlight poster |
| Fed-CAW (Xu J. et al.) | ICML 2026 | Synthetic and real time series | Not in notes | Not in notes | Yes: DP guarantee; time-scale mapping justified | Not in notes | Not in notes (no faulty clients) | Regular |
| FedCDnv (Wang Y. et al.) | ICML 2025 | Synthetic, benchmark and real networks | Not in notes | 5 (FedCDnv-vote, NOTEARS-ADMM, FedPC, FedCDH, CD-MiNi) | Yes: Theorem 3.1, correctness of spurious-dependency detection | Yes: plain-vote variant | Not in notes; 8 to 12 percent F1 gain | Poster |

Spotlights or orals the notes record elsewhere: ASOR (2025 spotlight), HSR (2026 spotlight), XR-1 (2026 oral), OXE-AugE and WestWorld (2026 spotlights).

## 2. The typical bar

For an OGBench paper: 4 to 6 task families, 8 seeds for state tasks (4 for pixels; GAS at 4 is the outlier), 5 goals times 50 rollouts over three checkpoints, 6 to 8 published baselines from the public OGBench code at default hyperparameters, reproduced numbers marked with a dagger. Ablations are component removal, a horizon or count sweep, and a representation or architecture swap. Limitations are sentences with numbers inside the results, rarely a section. Theory is absent in the empirical GCRL papers (BGSS excepted) and mandatory in robust aggregation, as a sufficient condition paired with an impossibility statement and a clean-case cost. Federated deep RL at ICML runs one domain (D4RL). Claims read "consistently outperforms" or "matches or surpasses on N of M datasets", with one hard task carrying the headline.

## 3. Where FAWM stands

Above the bar.
- Noise control and worst-agent reporting: no paper in the notes does either.
- Negative results with numbers: scene (0.00 to 0.04 against 0.50 to 0.70 centralised), four learned latents (at most 0.49 against 0.89), cube (direct 0.31 = merged 0.29). More than any row.
- Bytes against success: no ICML 2025 or 2026 paper reports it.
- A fault sweep that flags exactly the faulty senders at every count, plus the clean-case row that Yang et al. make mandatory.
- The setting: no paper combines a federated setting with different bodies.

At the bar.
- Task families: point and ant mazes (medium, large), puzzle, cube, scene. Four to five OGBench families matches the field.
- Baseline count: 7 to 9 rows in Table 4.5 matches 6 to 8. But every row is a reimplemented design, not a published method.
- Ablations: margin, bridge, radius and cost rules, tau. Component removals and sweeps, the accepted kind.

Below the bar, with the fix.
- 3 seeds against 8, and 10 episodes per task against 250 per goal set. Fix: rerun the four Table 1 rows (medium point, medium ant, large ant, puzzle) at 8 seeds with 5 goals times 50 rollouts; per-seed values; the Wilcoxon test ALPS uses.
- No published single-agent graph planner. The graph note says the comparison must be against GAS or TTGS style graphs on each agent's own data, which reach 90 or more on stitch tasks. Fix: the TTGS wrapper (training-free, 35 to 100 s per graph) on each agent's own HIQL and data as a Table 4.5 row.
- No stock OGBench baseline. Fix: HIQL from the public OGBench code at defaults on the pooled data as the centralised reference; OTA on the mazes.
- Merge-rule baselines missing from Table 3. Robust-aggregation reviewers expect majority vote per edge (FedCDnv-vote), median cost, Krum-like sender selection, and a continuous credibility weight (Fed-CAW). Fix: four CPU runs on the existing fake-sender setup.
- No formal statement for the rule. Fix: the Gaucher-form pair (sufficient condition: at most f of n faulty and every true edge confirmed by two honest senders; impossibility: f at or above n/2, or a true edge with one reporter), the honest contradiction rate (0.00 to 0.12) next to tau = 0.35, checked by a person.
- Message size is an estimate. Fix: measure `AbstractGraph.message` once.
- No scaling curve. Fix: success against fleet size (2, 4, 6 agents) on medium point, LAC-WM's protocol.

## 4. The three likeliest reviewer attacks

1. "Three seeds and ten episodes is below the OGBench protocol; the worst-agent spread (0.56 to 0.80 on medium point) could be noise." Answer: the 8-seed, 5 by 50 rerun of Table 1 with per-seed values and the Wilcoxon test, plus the sentence "no paper in our comparison set reports a noise control or a worst-agent number; we report both".

2. "A single-agent graph planner on each agent's own data already solves stitching. The gain is the planner, not the federation." Answer: the own-map column (0.45, 0.32, 0.03) shows a per-agent graph fails cross-region; the TTGS-on-own-data row makes that graph a published design; then "the honest ceiling is the centralised agent with the same planner, and the fleet reaches 0.93 to 0.95 of it without pooling".

3. "The reliability rule is a voting heuristic with a hand-set tau. Where are the median, Krum and majority-vote baselines, the breakdown statement, and the clean-case cost?" Answer: the four merge-rule rows, the Gaucher-form statement marked unchecked, the 0-faulty row (plain 0.96 against strict 0.93 on point), and Boudou et al.'s distinction that invented edges are poisoning, not Byzantine messaging, so the threat model is stated narrowly.

A fourth, "why a given channel and not a learned latent", is answered by Appendix B (at most 0.49 against 0.89) with ASGR and ALPS as support.
