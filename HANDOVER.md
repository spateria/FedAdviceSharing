# Handover: Federation Growth and Safe Admission

Written 14 December 2026 for a new Claude session on the GPU server.
Owner: Shubham Pateria, Senior Research Scientist, SMU Singapore.
Companion document: `HANDOVER_subgoal_teaching.md`. Both projects run in parallel on the same server.

Read section 12 (rules) before writing anything for the owner.

---

## 1. Target and status

| Item | Value |
| --- | --- |
| Paper idea | Safe admission: when new clients join a trained federation, existing sites are protected whatever the newcomer sends (honest and labelled, honest and unlabelled, or adversarial). |
| Target venue | ICML 2027 if the five items in section 8 come out well. IJCAI or TMLR otherwise. The owner decides. Confirm deadlines on the official sites. None were verified. |
| Status | A promising pilot. Small one-hidden-layer NumPy models on hand-built features, CPU only, two or three seeds. Baselines are cut-down reimplementations. |
| Next action | Section 8, item 1: real baselines on standard models. It is the gate. |
| Honest odds | Not an ICML paper today. Closer to a paper than the companion project. |

## 2. Background

The owner has two rejected papers on federated time-series learning: FedTKL (ICML 2026, submission 17488) and FedTLR (NeurIPS 2026, submission 33341), with Budhitama Subagdja and Ah-Hwee Tan. Five of six reviewers accepted the problem. Rejections were about method novelty and evidence. Reviewers asked for the baselines Time-FFM and FFTS and for datasets beyond ADATIME.

A week of data work (10 to 13 December 2026) tested the premise and several follow-up directions. Summary:

| Direction | Verdict | Evidence |
| --- | --- | --- |
| Heterogeneity breaks federated averaging (the FedTKL premise) | Not supported | FedAvg within about 1% of pooled training on Electricity (0.1506 against 0.1495), Traffic (0.3739 against 0.3721), CAPTURE-24 (22.9% against 22.7% error) |
| One shared model serves every site | Often false for forecasting | Local training beat FedAvg by more than 2% at 52% of households and 69% of traffic sensors |
| A group joining harms some existing sites | Supported on six datasets | Section 4 |
| Unlabelled sensors training a labelled federation | Cost without benefit | Section 6 |
| Hopping (gradual adaptation across clients) | Not supported on real chains | Section 7 |
| Guard against harmful updates from newcomers | Promising | Sections 5 and 6 |

Rule learned: federation is the cause only of the gap between federated and centralised training. Always report the centralised number first.

## 3. Protocol (keep this exactly)

**Joining test**

1. Train M1 on existing sites (incumbents, set I) with FedAvg.
2. No-join arm: continue M1 on I only. Run twice with different seeds (A and B). The difference between A and B is the noise floor.
3. Join arm: continue M1 on I plus newcomers (set G), with rounds scaled by (|I|+|G|)/|I| so each incumbent takes part equally often.
4. Per-site change = error(join) minus error(no-join A), on each incumbent's own test data.

**Settings used:** 600 rounds for M1, 300 base rounds for continuation, 10 local steps, batch 64, cosine learning-rate decay to zero within each phase, gradient-norm clip 5, 20 clients per round (8 to 10 for small federations).

**Pitfall.** A constant learning rate gave a false 61% "harmed" between two identical no-join runs. Cosine decay reduced it to 0 to 8%. Always run the noise control.

**Metrics**

| Metric | Definition |
| --- | --- |
| Share harmed | Share of incumbents whose error rose by more than the threshold (1 point for bearings and wearables, 2 points for ECG and images) |
| Noise floor | Same share between no-join A and no-join B |
| Newcomer gain kept | (error before minus error with method) divided by (error before minus error with plain joining), on newcomers |
| Rerun correlation | Correlation of per-site changes between two join runs |
| Worst site | Largest per-site increase |

Unit-free metrics also computed earlier (in `metrics.py`): regression rate (worse by more than 2 times RMS noise), gain rate, net shift, churn.

## 4. Findings on joining (labelled newcomers, plain FedAvg)

Share of existing sites harmed / noise floor / reproducibility:

| Dataset | Scenario | Harmed | Noise | Notes |
| --- | --- | --- | --- | --- |
| Electricity (forecasting) | Same kind joins | 1.3% | 0% | Average 0.59% better |
| Electricity | Different load shape joins | 11.6% | 0% | Rerun correlation 0.99 |
| Electricity | Traffic sensors join | 87.9% | 0% | Average 7.36% worse. Retrain from scratch was worse still. |
| Traffic | Different weekly shape joins | 38.6% | 0% | Average change 0.09% |
| CAPTURE-24 wearables | Random half, older or younger group, later recordings | 9 to 19% | 2 to 4% | Average within 0.16 points. Rerun correlation 0.88 to 0.95. |
| Paderborn bearings | New machines join | 69% | 0% | Average +5.84 points |
| Paderborn | Random half | 56% | 0 to 11% | |
| Paderborn | 900 rpm joins 1,500 rpm | 42 to 48% | 7% | |
| PTB-XL ECG | Two later devices, random half | 6 to 12% | about 1% | Weak, varies by seed |
| Fashion-MNIST | Rotated images, different classes | 34%, 51% | low | Average also worse by 1.4 to 2.1 points |

**Core observations**

1. The average often stays flat while a fixed set of sites loses. The same sites lose on a rerun.
2. Mechanism: change in a site's loss is approximately its gradient times the model's displacement. Rank correlation 0.99 on wearables, 0.73 on bearings, 0.57 to 0.94 on images.
3. Data similarity between sites does not predict who loses (correlations 0.24 or less for eight site properties). A 30-round preview run does: AUC 0.71 on wearables, 0.86 on bearings.
4. Refitting only a per-site threshold removes part of the harm (16.8% to 13.2% on wearables, 57.7% to 37.7% on bearings). Most harm sits in the shared representation.
5. Weight blending (average of the no-join and join models) trades harm for newcomer gain roughly along a line.
6. A larger hidden layer (512) did not shrink the harm.

## 5. The guard

**Definition.** Before the newcomers' update reaches the shared model, the server removes the part that would raise any existing site's error.

1. Each existing site computes the gradient of its own labelled loss at the current model and sends it. No data is sent.
2. Newcomers train and send their update as usual.
3. The server projects the newcomers' mean update onto the space orthogonal to all existing sites' gradients (solve a small linear system of size number-of-sites).
4. Only the remainder is applied. To first order it changes no existing site's loss.

**Size limit (guard_clip).** Each newcomer's update is first scaled down to the median update norm of the existing clients in that round. Needed against scaled attacks.

**Known weakness.** Each site adds one forbidden direction. With 12 to 18 sites, 38 to 62% of the newcomers' update survives. With 75 sites, about 21%. Then plain blending does as well for honest newcomers.

**Novelty status.** Gradient projection is a known tool in continual learning (orthogonal gradient methods), and the survey "Federated Continual Learning: Concepts, Challenges, and Solutions" (arxiv 2502.07059) lists orthogonal gradient aggregation. FLTrust and Zeno score updates against trusted data. What is ours: a per-site guarantee when clients join, derived from the gradient-times-move formula, across three newcomer types. This must be argued and backed by a theorem.

## 6. Results with the guard and its competitors

All from `u1.py` to `u4.py`. Cells show share of existing sites harmed.

### 6.1 Honest labelled newcomers (u3.py)

Harmed / newcomer gain kept. "Penalty" is the stay-near-old-model term in the style of Gains (weights 0.1 and 1.0). "Mask" freezes the 50% of parameters most important to existing sites, a loose stand-in for mask-based protection as in pFedDSH.

| Dataset and scenario | Plain | Penalty weak | Penalty strong | Mask | Blend 0.5 | Guard |
| --- | --- | --- | --- | --- | --- | --- |
| Bearings, new machines (3 seeds) | 69% / 100% | 64% / 81% | 44% / 24% | 25% / 6% | 11% / 25% | 6% / 73% |
| Bearings, slow speed (3) | 48% / 100% | 43% / 84% | 46% / 57% | 13% / 2% | 19% / 41% | 11% / 93% |
| Bearings, random half (3) | 56% / 100% | 50% / 71% | 42% / 32% | 0% / 1% | 19% / 49% | 25% / 86% |
| Images, different classes (1) | 40% / 100% | 36% / 89% | 36% / 64% | 0% / 3% | 4% / 54% | 4% / 64% |
| Wearables, random half (2) | 20% / 100% | 19% / 60% | 20% / 23% | 2% / 7% | 5% / 56% | 11% / 53% |
| Wearables, older join younger (2) | 12% / 100% | 10% / 67% | 9% / 36% | 1% / 9% | 1% / 61% | 6% / 59% |
| ECG, new devices (3) | 6% / 100% | 4% / 79% | 8% / 43% | 2% / 6% | 4% / 65% | 3% / 54% |
| ECG, random half (2) | 9% / 100% | 4% / 89% | 2% / 51% | 2% / -27% | 2% / 70% | 7% / 79% |

Reading: the penalty leaves most harm in place. The mask protects by learning nothing. The guard wins clearly on bearings, slightly on images, and does not beat blending on wearables and ECG. The image runs were stopped after one run to free the CPU.

### 6.2 Honest unlabelled newcomers (u1.py, u2.py)

Bearings (3 seeds). Newcomer error before joining in brackets.

| How newcomers join | Random half | New machines | Slow speed |
| --- | --- | --- | --- |
| No join (noise) | 3% | 0% | 7% |
| With labels | 56% | 70% | 48% |
| Pseudo-labels (confidence 0.7) | 22% | 8% | 15% |
| Entropy minimisation | 30% | 17% | 15% |
| Entropy with confidence gate and proximal pull | 28% | 17% | 15% |
| Entropy with guard | 5% | 3% | 15% |
| Pseudo-labels with guard | 11% | 0% | 13% |

Newcomers gain almost nothing without labels (new machines: 0.48 to 0.46, against 0.12 with labels).

Wearables (only seed 0 of `u1.py` finished, three scenarios, plus two runs of `u2.py`): noise 0 to 8%. Labelled 10 to 19%. Pseudo-labels 28 to 39%. Entropy 51 to 53%. Gated 34 to 48%. Entropy with guard 26 to 37%. Pseudo-labels with guard 10 to 17%. Self-prediction of the next window: 0 to 3% harmed and no newcomer gain. Newcomer error did not improve under any unlabelled method (about 0.245).

The "confidence gate" arm is a simplified version in the style of Wang et al. (CVPR 2026). It is not their implementation.

**Private alignment (newcomer uses its own input normalisation, model frozen):** helps only under an operating-condition shift (bearings slow speed: 0.67 to 0.29, and 0.24 with a guarded entropy update, with 4% of existing sites harmed). It hurts for new machines (0.48 to 0.52) and for wearers (0.25 to 0.28).

### 6.3 Adversarial newcomers (u4.py)

Attackers are about 20% of clients. Bearings: 12 existing, 3 attackers, 3 seeds. Wearables: 75 existing, 18 attackers, 2 seeds. Guard gradients refreshed every 5 rounds.

Bearings (noise floor 3%):

| Attack | No defence | Blend | Penalty | Coordinate median | Guard | Guard with size limit |
| --- | --- | --- | --- | --- | --- | --- |
| Flipped labels | 61% | 14% | 69% | 47% | 17% | 6% |
| Reversed updates scaled by 3 | 100% (+30.5 pt) | 97% | 95% | 45% (+3.2 pt) | 97% (+5.2 pt) | 19% (+0.2 pt) |
| Random updates at 10 times honest norm | 42% | 17% | 31% | 42% | 28% | 0% |

Wearables (noise floor 6%):

| Attack | No defence | Blend | Penalty | Coordinate median | Guard | Guard with size limit |
| --- | --- | --- | --- | --- | --- | --- |
| Flipped labels | 47% | 19% | 52% | 36% | 10% | 8% |
| Reversed updates scaled by 3 | 98% (+20 pt) | 96% | 96% | 51% (+1.4 pt) | 17% | 4% |
| Random updates at 10 times honest norm | 8% | 2% | 9% | 37% | 8% | 2% |

Reading: guard with size limit holds existing sites at or near the noise floor in all six cases. Coordinate median leaves 35 to 51% harmed. The plain guard fails against scaled attacks on bearings (first-order limit). With 75 sites the plain guard already blocks most of the attack.

**Limits.** Attacks do not adapt to the defence. Median is the only robust baseline. The cost of the size limit for honest labelled newcomers was not measured.

## 7. Closed sub-directions (do not reopen without new evidence)

| Direction | Result | File |
| --- | --- | --- |
| Hopping across a chain of unlabelled client groups | On ECG by age, ECG by year and wearables by age, hopping never beat no adaptation (for example ECG by age: 0.305 none, 0.317 direct, 0.381 hop, 0.182 with target labels). On rotated Fashion-MNIST it beat the direct jump (about 0.78 against 0.83 to 0.91) and stayed far from useful. Two real chains had almost no input shift. The third looks like a class-mix shift, which self-training cannot fix. | `h1.py` |
| Unlabelled clients training the shared model | Cost without benefit under pseudo-labels, entropy and the simplified gate | `u1.py` |
| Structural heterogeneity (sampling rate, channels) as a method paper | Touched by several preprints with simulated heterogeneity. Downsampling to a common rate was competitive in one of them. Untested by us. | none |
| Label budgeting (federated active learning) | Occupied. Mohr and Weinshall 2026 ask almost the same question. | none |

Not disproved and not tested: self-supervised pretraining on raw signals from many unlabelled sensors, followed by few labels. Our tests used plentiful labels and hand-built features, so they do not speak to it.

## 8. Path to an ICML-level paper (in order)

| # | Item | What to do | Stop rule |
| --- | --- | --- | --- |
| 1 | **Real baselines on standard models (the gate)** | Re-run sections 6.1 and 6.3 with standard networks on raw signals and the authors' own code or faithful implementations: Gains, pFedDSH, Wang et al. (unlabelled case), Krum, trimmed mean, FLTrust, Zeno, plus FedAvg, blending and the noise control. | If the guard with size limit loses per site to the real baselines, the method claim ends. The findings paper remains. |
| 2 | Adaptive attacks | Design two or three attacks that know the guard. Examples: updates built to lie in the allowed subspace while maximising second-order damage, slow drift under the size limit, attackers that first behave honestly. Report where the guard breaks. | A paper that hides a break will be rejected. Report it. |
| 3 | Many-sites fix | Guard only the sites that a 30-round preview flags as at risk. Measure harm at flagged and unflagged sites and newcomer gain on wearables. This is one experiment on the existing code. | If unflagged sites become harmed, try a soft weighting instead of a hard flag. |
| 4 | Theory | A bound on each existing site's loss change in terms of update size and curvature, with the guard and the size limit. | Needs a person to check the proof. Do not present an unchecked proof as established. |
| 5 | Breadth | At least one benchmark the robust-learning community uses (for example CIFAR-10 with Dirichlet clients), plus the sensor datasets. Five seeds. | |

Estimated compute: tens to a few hundred GPU-hours. These are classifiers.

**Second deliverable regardless of the gate:** the findings (section 4) on standard models. They support a findings paper at TMLR or a workshop.

## 9. Baseline papers

"Summary" means a page summary was read. Run the authors' code where it exists. Search for each repository. None was located in the earlier session unless noted.

| Paper | Role | Read |
| --- | --- | --- |
| Zhong et al., NeurIPS 2025, Gains: Fine-grained Federated Domain Adaptation in Open Set, arxiv.org/abs/2510.15967 | Closest work on a new client joining. Detects the type of new knowledge, weights the newcomer, adds an anti-forgetting term. Reports average source accuracy only. Newcomer is labelled. 50 source clients, DigitFive and Amazon Review. | Full text read |
| Nguyen et al., CVPR 2026 Findings, pFedDSH: Onboarding Without Forgetting, arxiv.org/abs/2508.05157 | Batches of clients join. Hypernetwork gives a personalised model per client, masks freeze parts used by earlier batches. Defines forward and backward transfer between batches. FedAvg backward transfer reported as -18.6 points on CIFAR-10. | Summary |
| Wang et al., CVPR 2026, Towards Stable Federated Continual Test-Time Adaptation in Wild World | Unlabelled clients arrive one at a time. Entropy minimisation with a Bayesian prior, server merges by confidence. Evaluates only the arriving client. Source clients are never re-tested. "Forgetting" appears once, undefined. Code said to be public. | Full PDF read |
| Shao et al., 2024, federated unlearning stability and fairness | The mirror case (clients leaving) with per-client caps. | Earlier pass |
| Schumann et al., 2023, backward-compatible weight interpolation | The blending baseline. | Earlier pass |
| Xu and Li, ICML 2026, arxiv.org/abs/2601.22274 | Proved bound on backward transfer when domains arrive as tasks. | Summary |
| Bao et al., ICML 2023, FedCollab | Who should collaborate with whom. Static membership. | Earlier pass |
| FedMGDA+, FedFV | Pareto-style updates. | Titles |
| Krum (Blanchard et al.), trimmed mean and median (Yin et al.), FLTrust (Cao et al.), Zeno (Xie et al.) | Robust aggregation baselines. Not run yet. | Known from the field, not re-read |
| Time-FFM (arxiv 2405.14252), FFTS (arxiv 2412.08906) | Federated time-series foundation models. Reviewers of the earlier papers asked for them. | Summaries |

Unread and worth opening: a 2026 paper in IJCARS on lesion detection under federated learning with sequential institution addition, arxiv 2209.12307, arxiv 2401.13236.

## 10. Datasets

**Processed features are in `fed_growth_features.tar.gz`.** They reproduce every result in this document without downloading anything. Raw data is needed only for item 1 of section 8 (standard models on raw signals).

Exact download URLs were not kept in the session log. The sources below are correct by name. Verify each link before use.

| Dataset | Source | Raw size | What we used |
| --- | --- | --- | --- |
| CAPTURE-24 | Oxford University Research Archive (search "CAPTURE-24" at ora.ox.ac.uk). One zip. | 6.9 GB | 151 wearers, wrist accelerometer at 100 Hz, about one day each. 10 s windows, 4 classes from the `label:Walmsley2020` column of `annotation-label-dictionary.csv`: sleep, sedentary, light, moderate-vigorous. 909,536 labelled windows. |
| PTB-XL | PhysioNet, physionet.org/content/ptb-xl/ (version 1.0.3). Also in the open bucket `physionet-open` on S3. | about 2.4 GB with both sampling rates. We used `records100` only. | 12-lead ECG, 10 s at 100 Hz. Binary label: normal against any abnormal diagnostic superclass. 21,388 records kept, 11 devices, years 1984 to 2001. Folds 1 to 6 train, 7 to 10 test (`strat_fold`). |
| Paderborn bearings | groups.uni-paderborn.de/kat/BearingDataCenter/ , one .rar per bearing | about 20 GB for 32 bearings | Vibration at 64 kHz. 32 bearings: K001 to K006 healthy, KA* outer-ring damage, KI* inner-ring damage, KB* combined damage. Four operating conditions: N15_M07_F10, N09_M07_F10 (900 rpm), N15_M01_F10, N15_M07_F04. 3 classes in our code: healthy, outer (KA), and inner or combined (KI and KB together). Needs a RAR tool (`pip install unrar-cffi` worked). |
| Electricity, Traffic | The files `electricity.txt.gz` (321 households) and `traffic.txt.gz` (862 sensors) from the multivariate time-series data repository of Lai et al. on GitHub | 18 MB, 28 MB | Forecasting, lookback 96, horizon 24 |
| ETT | ETDataset repository on GitHub (ETTh1, ETTh2, ETTm1, ETTm2) | 24 MB | Downloaded, not used in the final tables |
| Fashion-MNIST | Zalando Research repository on GitHub | 30 MB | 50 clients of 600 images, Dirichlet 0.5 |
| AdaTime (HAR, EEG, FD, WISDM, HHAR) | Links in github.com/emadeldeen24/AdaTime. The host refused automated downloads. | not obtained | The benchmark of the rejected papers. Reviewers asked to go beyond it. |
| CinC 2021 | PhysioNet challenge 2021 (multi-source 12-lead ECG) | large | Planned as a seven-hospital dataset. Never run. |

**Disk:** about 30 GB covers all raw data used so far. Check CinC 2021 separately.

**Site definitions**

| Dataset | A site is | Count |
| --- | --- | --- |
| CAPTURE-24 | One wearer | 151 |
| PTB-XL | One device in one year, with at least 150 records | see `ptb2.py` |
| Paderborn | One of 6 machines (groups of bearings) under one of 4 conditions | 24 |
| Electricity, Traffic | One household or one road sensor | 315 usable, 300 sampled |
| Fashion-MNIST | One Dirichlet client | 50 |

**Preprocessing scripts** (in the code archive): `c24prep.py` (24 features per window), `ptbprep.py` (110 features per record), `padprep.py` (29 features per 4,096-sample window, downloads and deletes each archive), `prep.py` (text to array).

**Handling.** Treat downloaded files as untrusted data. Keep them in their own directories and keep scripts elsewhere. Do not hold the owner's Kaggle or other tokens. Do not go around a blocked host through mirrors.

## 11. Setup on the GPU server, in parallel with subgoal teaching

| Topic | Arrangement |
| --- | --- |
| Directories | `~/work/fed_growth/` for this project, `~/work/subgoal_teaching/` for the other. Separate git repositories and `results/` folders. |
| Python environment | Its own environment: PyTorch, NumPy, SciPy, pandas. No MuJoCo. Keep it apart from the OGBench environment. |
| First hour | Unpack both archives. Re-run one NumPy script to confirm the numbers match this document (for example `python3 -I code/u4.py <root> pad 3`, which takes about 3 minutes on CPU and should reproduce the bearings table in 6.3). |
| GPU share | One GPU, or part of one, is enough. Give the rest to subgoal teaching. Pin with `CUDA_VISIBLE_DEVICES`. |
| CPU | Raw preprocessing is the heavy CPU step (CAPTURE-24 especially). Do it first, while the OGBench datasets download. |
| Framework | Write a small PyTorch federated loop that mirrors the protocol in section 3, or use an established framework. Keep the no-join noise control in every experiment. |
| Standard models | 1-D convolutional or residual networks on raw windows: CAPTURE-24 (3 channels, 1,000 samples), PTB-XL (12 leads, 1,000 samples), Paderborn (1 channel, 4,096 samples). Add a small CNN or ResNet on CIFAR-10 for the robust-learning benchmark. |
| Guard at scale | The projection needs one gradient per existing site. For large models compute it on a subset of layers or refresh every few rounds (every 5 rounds worked on CPU). Record what was done. |
| Order | Day 1: reproduce, preprocess, time one run. Then section 8 item 1 on bearings and wearables, item 3 alongside it, then items 2 and 5. |
| Logging | Every run: command line, git commit, seed, start time, per-site errors saved to JSON. One status file updated after each batch. |

Running the NumPy scripts: `python3 -I code/<script>.py <root> <dataset> [seeds]`, where `<root>` is the folder that contains `code/` and `out/`. Datasets: `pad`, `c24`, `ptb`, `img`. `u2.py`, `u3.py` and `u4.py` read `u1.py` (and `u3.py`) as source, so keep all files in `code/`. Image scripts need the Fashion-MNIST files under `<root>/data/fmnist/`.

## 12. Rules for this work

1. **Never fabricate results.** Report only numbers produced by code that ran. Mark every reimplemented baseline as a reimplementation and say what was left out.
2. **Always run the noise control** and report harm against it, per site, with the worst site.
3. **Centralised number first.** A federated problem exists only where federated falls well below centralised.
4. **Verdict first.** The owner wants a direct answer: go or stop, ICML paper or not. Then the evidence, then the limits.
5. **Writing style for anything the owner reads:** short sentences. No em dashes. No lead-in or sign-off around a deliverable. Say what something is, avoid "not X, but Y" framing. Define every term. Be brief. The owner has said "too verbose" several times.
6. **This is SMU research.** Keep it separate from NexusOcean. No maritime framing.
7. **Paper requirements the owner set:** non-incremental, novelty in the shared federated learning itself, strong experiments, baselines including Time-FFM and FFTS where the paper is about time series, datasets beyond ADATIME.
8. **Do not claim security.** The claim is a per-site safety property for existing sites. It is not a general defence against attacks.
9. **Theory must be checked by a person** before it is called a result.

## 13. Files

`fed_growth_code_results.tar.gz` (folder `fl/`)

| Path | Content |
| --- | --- |
| `code/fedlib.py`, `e0.py` to `e4.py`, `prep.py`, `tune.py` | Forecasting library and tests on Electricity and Traffic |
| `code/c24lib.py`, `c0.py`, `c1.py`, `c24prep.py` | Wearables classifier library, joining tests, preprocessing |
| `code/ptbprep.py`, `ptb1.py`, `ptb2.py` | ECG preprocessing and joining tests |
| `code/padprep.py`, `pad1.py`, `pad2.py` | Bearings preprocessing and joining tests |
| `code/img1.py`, `img2.py` | Fashion-MNIST joining tests |
| `code/pred.py`, `why.py`, `why2.py`, `metrics.py` | Preview predictors, site properties, mechanism test, key metrics |
| `code/interp_tab.py`, `interp_img.py` | Weight blending |
| `code/u1.py` | Unlabelled joining (pseudo-labels, entropy, gate, self-prediction). Also the shared model class used by u2 to u4 and h1. |
| `code/u2.py` | Private alignment and guard for unlabelled newcomers |
| `code/u3.py` | Labelled joining: plain, blend, penalty, mask, guard |
| `code/u4.py` | Adversarial newcomers |
| `code/h1.py` | Hopping test |
| `out/*.json`, `out/*.log`, `out/*.csv` | Every result file and log |

`fed_growth_features.tar.gz` (unpack into the same `fl/` folder)

| Path | Content |
| --- | --- |
| `out/c24/P###.npz` | Wearables features: `X` (windows by 24), `y`, `t` (window index) |
| `out/c24_sites.csv` | Wearer metadata: age band, sex, date, class counts |
| `out/pad/*.npz` | Bearings features: `X` (windows by 29), `cond`, `meas`, and speed |
| `out/ptb_X.npy`, `out/ptb_meta.csv` | ECG features (21,388 by 110) and metadata |

Electricity and Traffic arrays are not in the archive. Rebuild them with `prep.py` from the two small source files.

**Earlier written reports** (private artifacts owned by the owner; a new session cannot open them unless shared):

- Data investigation and problem identification report: https://claude.ai/artifact/JEVV5FUamet7e1LyKFtwyb
- What causes regression when a group joins, all datasets: https://claude.ai/artifact/HoVUhPYdBNXh4TBMv7KJvx
- Literature pass on regression under federation growth: https://claude.ai/artifact/AeL5AWXAwN2Y3DSv2ZbDf1
- Prior work search on four federated topics: https://claude.ai/artifact/K2EqiiRoGiynfDwUdZvyYR
- Joining-group validation results (sheet): https://claude.ai/artifact/SyMzKB3vjYSk4cXGtx4jLL
