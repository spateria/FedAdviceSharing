# next_work: SMU research tracks (federated learning, subgoal teaching; ToT-Q MARL evaluated, not started)

Owner: Shubham Pateria, Senior Research Scientist, SMU Singapore. SMU research only. Keep it separate from NexusOcean and ICGF work. No maritime or military framing. The folder was `~/fl_work` until 2026-12-15; `~/fl_work` is now a symlink, remove it once all jobs started before then are DONE.

A new session starts here. Read in this order:
1. `STATUS.md`: what has been done, what is running, the next step. Update it after every batch of work.
2. `docs/RESEARCH_DIRECTIONS_reasoning.md`: why these two projects survived from the 6 to 14 December 2026 search.
3. `docs/HANDOVER_federation_growth.md` and `docs/HANDOVER_subgoal_teaching.md`: protocol, results so far, gate experiments, rules.

## Layout

| Path | Content |
| --- | --- |
| `fed_growth/` | Safe admission in a growing federation. Git repo. `fl/code/` original NumPy scripts, `fl/out/` original results and processed features, `results/` new runs. |
| `subgoal_teaching/` | Federated abstract world model (owner's name since 2026-12-17; earlier "federated subgoal teaching"). Git repo. `st/` OGBench maze and scene scripts, `results/` runs, `fhrl/` old gridworld scripts. |
| `FL_TS/` | FedTKL / FedTLR code (rejected at ICML 2026 and NeurIPS 2026). Includes rebuttals, logs (37 GB `experiments_logs`), datasets. |
| `FL_TS_bkp/` | Older backup of FL_TS. |
| `docs/` | Handovers and the research-directions note. `docs/tot_marl/`: the owner's Team-of-Teams MARL plan and its evaluation (2026-12-15). Evaluated only; not started. If started, it gets its own folder and repo outside this one. |
| `archives/` | The original uploaded tarballs. Untouched. |

`~/FL_TS` and `~/FL_TS_bkp` are symlinks to the folders here, because four FL_TS scripts hard-code `/home/shubhamp/FL_TS`.

## Data already on disk (saves downloads)

- PTB-XL 1.0.3 raw with `records100`: `FL_TS/physionet.org/files/ptb-xl/1.0.3/` (3.2 GB).
- ADATIME and variants: `FL_TS/TS_Datasets/` (`ADATIME_data`, `HetADATIME`, `HetADATIME2`, `OutADATIME*`, `Out25ADATIME`, `HUST_raw`). The handover says ADATIME was "not obtained". It is here.
- Growth features (wearables, bearings, ECG): `fed_growth/fl/out/{c24,pad}/`, `ptb_X.npy`.

## Server

4× RTX A5000 (24 GB), 32 cores, 125 GB RAM, 16 TB free on /home. Base Python: anaconda3, Python 3.9.7, NumPy 1.26.4, SciPy 1.13.1. Separate environments per project still to be created.

## Rules (from the handovers, short form)

1. Never fabricate results. Mark reimplemented baselines as reimplementations.
2. Always run the noise control (no-join A against B) and report per site or per agent, with the worst one.
3. Report the centralised number first.
4. For the owner: verdict first. Short sentences. No em dashes. Define terms. Be brief.
5. Theory is unchecked until a person checks it.
6. Ask before large compute spends (above the careful gate in subgoal teaching).
7. Run scripts as `python3 -I <script> <root> ...` from outside the data folders.
8. Log every run: command, git commit, seed, start time, outputs to JSON. Then update `STATUS.md`.
