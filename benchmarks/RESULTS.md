# Benchmark results (CSC Roihu, November 2026)

The CPU benchmark compares 14 systems at 300 s and the top three at 1800 s on 55 OpenML classification tasks (suite 271, up to 110k rows, 2000 features and 100 classes). The report also covers the [foundation models on a GPU](#foundation-models-on-a-gpu-gh200-55-tasks) (all 55 tasks, and the earlier [five-task pilot](#gh200-foundation-model-pilot)), the changes from the earlier six-dataset pilot, and the meta-learning warm-start evaluation on 52 held-out datasets.

Raw results: `results/amlb_roihu_2026-11.tgz` (main run) and `results/amlb_roihu_v2_variants.tgz` (automl_v2 variants), one JSON per run. The tables below use the current automl_v2 (`results/summary_current.csv`, rebuilt by `python benchmarks/current_results.py`); the first run's summary is `results/summary.csv`. Re-aggregate any results folder with `python benchmarks/aggregate.py <results dir>`.

**Protocol** (details in `README.md`):
- OpenML task folds as the outer split; 300 s budget × 3 folds; 1800 s × 2 folds.
- 8 cores and 16 GB per run. That's half of AMLB's 32 GB, which mostly matters for AutoGluon and the foundation models.
- Each system optimised ROC-AUC (binary tasks) or log loss (multiclass tasks).
- Failures (errors, timeouts beyond 2 × budget + 600 s, out of memory) are scored as the constant class-prior predictor.
- Ranks are computed per task after averaging folds.
- Each system is compared with automl_v2 by a Wilcoxon signed-rank test on per-task normalised scores, Holm-corrected within each budget.
- The 2 640 runs plus the meta-learning study used about 2 500 CPU BU.

## 300 s, 55 tasks

| Rank | System | Mean rank (95% CI) | Best of all systems on (tasks) | Failures / 165 | Tasks won by it / by automl_v2 | Holm p | Head-to-head winner | Saved model, median | One row, median |
|---|---|---|---|---|---|---|---|---|---|
| 1 | AutoGluon 1.6.3 best_quality | **2.65** (2.27–3.04) | 14 | 0 | 40 / 15 | **2×10⁻⁴** | AutoGluon | 364 MB | 522 ms |
| 2 | **automl_v2** | **4.08** (3.49–4.71) | 5 | 0 | *reference* |  | *reference* | 173 MB | 350 ms |
| 3 | FLAML 2.8 | 6.00 (5.36–6.69) | 0 | 0 | 14 / 41 | **0.004** | automl_v2 | 3.1 MB | 17 ms |
| 4 | LightAutoML 0.4 | 6.16 (5.40–6.93) | 3 | 0 | 16 / 39 | **0.01** | automl_v2 | 27 MB | 46 ms |
| 5 | H2O AutoML 3.46 | 6.47 (5.73–7.22) | 2 | 7 | 9 / 46 | **2×10⁻⁶** | automl_v2 | 5.1 MB | 436 ms |
| 6 | auto-sklearn 0.15 | 6.48 (5.68–7.34) | 4 | 0 | 16 / 39 | **0.01** | automl_v2 | 45 MB | 82 ms |
| 7 | mljar-supervised 1.3 (Compete) | 6.65 (5.76–7.61) | 0 | 7 | 14 / 41 | **0.009** | automl_v2 | 99 MB | 159 ms |
| 8 | CatBoost defaults (no tuning) | 6.98 (6.22–7.78) | 2 | 0 | 11 / 44 | **3×10⁻⁴** | automl_v2 | 2.2 MB | 0.9 ms |
| 9 | TabICL (CPU) | 7.52 (5.99–9.05) | 18 | 81 | 25 / 30 | **0.006** | automl_v2 | 1.2 MB | 17.6 s |
| 10 | LightGBM defaults | 9.55 (8.82–10.25) | 1 | 0 | 3 / 52 | **4×10⁻⁹** | automl_v2 | 0.5 MB | 4.0 ms |
| 11 | TabPFN v2 (CPU) | 10.06 (8.69–11.38) | 5 | 107 | 15 / 40 | **2×10⁻⁶** | automl_v2 | 33 MB | 17.9 s |
| 12 | Random forest defaults | 10.22 (9.51–10.80) | 1 | 0 | 2 / 53 | **5×10⁻⁹** | automl_v2 | 7.0 MB | 17 ms |
| 13 | TPOT 1.1 | 10.77 (10.19–11.31) | 0 | 5 | 2 / 53 | **3×10⁻⁹** | automl_v2 | 2.0 MB | 9.9 ms |
| 14 | original auto_ml (GUI backend) | 11.40 (10.80–11.93) | 0 | 42 | 2 / 53 | **3×10⁻⁹** | automl_v2 | 1.5 MB | 3.8 ms |

**Columns**
- **Best of all systems on:** the number of tasks where this system had the single best score. A tie for first splits the task.
- **Tasks won by it / by automl_v2, Holm p, head-to-head winner:** a paired comparison with automl_v2 on every task (Wilcoxon signed-rank on normalised scores, Holm-corrected). The automl_v2 row is the reference the others are compared with, so it has no entry.

**How to read it**
- **AutoGluon** is clearly best at 5 minutes: it beats automl_v2 on 40 of 55 tasks.
- **automl_v2** is a clear second, and **significantly better than every other system**: FLAML, LightAutoML, H2O, auto-sklearn, mljar, CatBoost, the foundation models, the plain library defaults, TPOT and the original `auto_ml`. Stacking moved it from 4.52 (the first run, before stacking) to 4.08 and made the FLAML, LightAutoML, auto-sklearn and mljar differences significant.
- **Foundation models:** TabPFN and TabICL failed mostly by timing out. They are in-context models, and CPU inference on test folds of up to 11k rows didn't finish within 20 minutes. TabPFN also can't run on 27 runs (>500 features or >10 classes). Where they finish, they are very strong: **TabICL has the single best score on 18 of the 55 tasks**, more than any other system, despite failing 81 of its 165 runs. On a GPU they finish every run they support, and TabICL then ranks first: see [Foundation models on a GPU](#foundation-models-on-a-gpu-gh200-55-tasks).
- **The original `auto_ml`:** it overran the time limit on 42 of 165 runs. Its `duration` is only checked between trials, so the median fit took 1.9 × the budget. Even where it finished, it ranks last.
- **automl_v2 cost:** stacking doubles the single-row latency (350 ms median), and 14.5% of runs exceed the budget by more than 10%, mostly from measuring the final ensemble on large data. Its 5-fold bags make models large next to FLAML's single refitted model. Refit and distillation are tracked in #79.

## 1800 s, 55 tasks

| Rank | System | Mean rank (95% CI) | Best of all systems on (tasks) | Failures / 110 | Tasks won by it / by automl_v2 | Holm p | Head-to-head winner | Saved model, median | One row, median |
|---|---|---|---|---|---|---|---|---|---|
| 1 | AutoGluon 1.6.3 best_quality | **1.40** (1.24–1.56) | 39 | 1 | 42 / 13 | **4×10⁻⁵** | AutoGluon | 1.5 GB | 858 ms |
| 2 | **automl_v2** | **2.08** (1.92–2.26) | 9.5 | 0 | *reference* |  | *reference* | 173 MB | 379 ms |
| 3 | FLAML 2.8 | 2.52 (2.33–2.69) | 6.5 | 2 | 16 / 39 | **0.001** | automl_v2 | 5.2 MB | 22 ms |

With 30 minutes, automl_v2 (now with the learned portfolio) is significantly better than FLAML and significantly worse than AutoGluon, which has the best score on 39 of the 55 tasks.

The automl_v2 rows are the current default (`portfolio="auto"`, stacking on): the variant runs with stacking and library defaults at 300 s, and with the learned anytime portfolio at 1800 s. All other systems are unchanged from the main run, on the same tasks, folds, seeds and resources. `python benchmarks/current_results.py OUT_DIR` rebuilds these tables from the two archives (`results/summary_current.csv`). The first run's automl_v2 is the "old v2" row in the improvements section below.

## Foundation models on a GPU (GH200), 55 tasks

On December 3, 2026, TabICL and TabPFN v2 were run on all 55 tasks and 3 folds on one NVIDIA GH200 GPU, with the same code, folds and seeds as the CPU campaign (`FM_DEVICE=cuda`). The table is the 300 s comparison above with these GPU runs in place of the CPU runs of the two models. The other 12 systems are unchanged, on 8 CPU cores.

| Rank | System | Mean rank (95% CI) | Best of all systems on (tasks) | Failures / 165 | Tasks won by it / by automl_v2 | Holm p | Fit + predict, median | One row, median |
|---|---|---|---|---|---|---|---|---|
| 1 | **TabICL (GH200)** | **2.87** (2.15–3.65) | **30** | 0 | 44 / 11 | **4×10⁻⁴** | 8 s | 0.8 s |
| 2 | AutoGluon 1.6.3 best_quality | 3.03 (2.61–3.44) | 8 | 0 | 40 / 15 | **3×10⁻⁴** | 300 s budget | 0.5 s |
| 3 | automl_v2 | 4.57 (4.00–5.17) | 2 | 0 | *reference* |  | 300 s budget | 0.35 s |
| 9 | TabPFN v2 (GH200) | 7.20 (5.93–8.43) | 6 | 27 | 23 / 32 | **0.02** | 9 s | 0.9 s |

Ranks 4 to 8 and 10 to 14 keep their order (FLAML 6.53 … auto_ml 12.35); every row is in [`results/summary_gh200.csv`](results/summary_gh200.csv), and every run in [`results/summary_gh200_runs.csv`](results/summary_gh200_runs.csv).

**What this shows**

- **On a GPU, TabICL is the best single system here.** It finished all 165 runs (81 failed on CPU) and has the best score of all 14 systems on 30 of 55 tasks. Against AutoGluon it is better on 37 tasks and worse on 18 (Wilcoxon p = 0.02); against automl_v2, 44 to 11.
- **It does this in seconds.** Fit and prediction together took 8 s at the median, 35 s at the 90th percentile and 125 s at most, against a 300 s search for the AutoML systems.
- **The lead is largest on small tables.** Up to 10,000 training rows (37 tasks) TabICL beats automl_v2 on 32 and AutoGluon on 28. Above that (18 tasks, up to 91,589 rows) it is 12 to 6 and 10 to 8.
- **TabPFN v2 is limited by its design, not by speed.** It cannot run the 9 tasks with more than 500 features or 10 classes (27 runs, scored as the class-prior predictor). On the tasks it supports it is close to TabICL, and it is the best system on 6.
- **A foundation model beats every other system on 36 of 55 tasks.** That is the case for adding one to automl_v2's ensemble (item 5 under *Where automl_v2 should improve*).
- **The GPU changes the speed, not the answers.** On the 142 runs that finished on both devices, CPU and GPU scores differ by 0.0003 at the median and 0.006 at most.

**Limits of this comparison**

- **Different hardware.** The two models used a GH200 GPU and 8 CPU cores, with far more memory than the 16 GB of the CPU runs. The other systems had no GPU. This shows what the models can do, not what they do on the same machine.
- **Sharing the GPU cost four runs.** Two runs at a time shared the GPU. Four TabICL runs failed that way (two with CUDA out of memory, two killed for host memory while Fashion-MNIST used 58 GB) and were rerun alone, where all four finished. Their first records are in the archive under `failed_while_sharing/`.
- **Subsampling.** TabPFN v2 uses at most 10,000 training rows. TabICL's 100,000-row cap was never reached.
- **Prediction is slow for one row** (0.8 s on the GPU, 17.6 s on CPU), because the model reads the training table at prediction time.
- **Pretraining data.** TabICL is pretrained on synthetic tables. TabPFN v2's checkpoint is the one pinned in the pilot archive.

**Reproducing it**

- `python benchmarks/current_results.py OUT_DIR --gh200` rebuilds the table from the archives.
- [`results/amlb_roihu_gh200_full.tgz`](results/amlb_roihu_gh200_full.tgz) has the 320 result JSONs, logs, job lists, the job script (`slurm/fm_gpu.sbatch`), GPU memory traces, Slurm accounting and `SHA256SUMS`. The other 10 runs (fold 0 of five tasks) are the pilot below, and its archive documents the environment and the pretrained checkpoints.
- Cost: 2 h 38 min of one GH200 (about 530 GPU BU).

## GH200 foundation-model pilot

On November 29, 2026, TabICL and TabPFN v2 used the same five OpenML tasks and fold 0 as the 300-second CPU campaign. Two runs at a time shared one NVIDIA GH200, with eight CPU cores per run. Slurm job `3555732` completed all ten attempts in 7 min 1 s. The eight supported GPU runs produced scores. Their CPU counterparts all ended with `timeout_or_oom`. TabPFN reported the same two unsupported tasks on both devices.

| OpenML task | Primary test metric | TabICL | TabPFN v2 |
|---|---|---:|---:|
| [philippine](https://www.openml.org/t/190410) | ROC AUC ↑ | 0.9525 | 0.9516 |
| [Diabetes130US](https://www.openml.org/t/211986) | Log loss ↓ | 0.8323 | 0.8555 |
| [Bioresponse](https://www.openml.org/t/359967) | ROC AUC ↑ | 0.8570 | Unsupported (1,776 features) |
| [adult](https://www.openml.org/t/359983) | ROC AUC ↑ | 0.9288 | 0.9168 |
| [helena](https://www.openml.org/t/359984) | Log loss ↓ | 2.3579 | Unsupported (100 classes) |

TabPFN used its 10,000-row training cap on adult and Diabetes130US. The scores above cover one fold per task. The [per-run CSV](results/summary_gh200_pilot.csv) includes full-precision scores, CPU outcomes, timing and model sizes.

- The [run archive](results/amlb_roihu_gh200_pilot.tgz) contains the original result JSONs, logs, job list, scripts, source bundle, Slurm accounting, package inventory and links to the two pretrained checkpoints pinned by revision and SHA-256. The environment build log records a failed version check after installation. The pilot used that installed environment.
- The inputs are five public OpenML tables and their task splits. They are not stored here. [`results/gh200_pilot_inputs.json`](results/gh200_pilot_inputs.json) lists each dataset, version and task with its download links, and the SHA-256 of the table and split file the pilot used. The run archive contains a `SHA256SUMS` file for checking its contents after extraction.

## Correction to the earlier pilot

The 6-dataset pilot in the review (and in #70) reported automl_v2 slightly ahead of AutoGluon: mean rank 1.33 vs 1.83, "within noise". On 55 tasks with 3 folds, **AutoGluon is clearly better** at both budgets. The pilot was too small to rank them. What holds up: automl_v2 is far better than the original `auto_ml`, and it is in the top group of open-source AutoML systems at short budgets.

**Where automl_v2 should improve, in order of likely payoff:**
1. **Stacking.** AutoGluon's multi-layer stack ensembling is the main gap.
2. **A portfolio learned across datasets** instead of library defaults (AutoGluon's "zeroshot" configs, TabRepo).
3. **Hard per-trial deadlines and out-of-bag forests** (#79).
4. **Refit-on-full-data or distillation** for deployment size and latency.
5. **Foundation models as ensemble members** for small data. The [GPU run](#foundation-models-on-a-gpu-gh200-55-tasks) shows the headroom: one of them beats every other system on 36 of 55 tasks.

## automl_v2 improvements: stacking, parallel trials, learned portfolio

**Setup:** the same 55 tasks, folds, seeds and resources as above. Each variant is the previous automl_v2 plus
the listed changes. Ranks are among all systems in the comparison: 12 at 300 s, 7 at 1800 s. "vs old v2" is
tasks won / lost and the two-sided Wilcoxon p on normalised scores. Raw results:
`results/amlb_roihu_v2_variants.tgz`; summary: `results/summary_v2_variants.csv`.

| Variant | 300 s rank | 300 s vs old v2 | 1800 s rank | 1800 s vs old v2 | Median model / latency (300 s) | Runs >10% over budget (300 s) |
|---|---|---|---|---|---|---|
| old v2 | 5.77 | n/a | 4.12 | n/a | 158 MB / 222 ms | 12.8% |
| + parallel trials, time and memory fixes (no stacking) | 5.99 | 25 / 28, p = 0.37 | 4.45 | 22 / 31, p = 0.32 | **104 MB / 163 ms** | **7.9%** |
| + stacking, library-default portfolio | **4.86** | 33 / 20, p = 0.084 | 4.44 | 25 / 30, p = 0.95 | 173 MB / 350 ms | 14.5% |
| + stacking, learned portfolio (accuracy order) | 5.96 | 28 / 27, p = 0.64 | 3.69 | 32 / 23, p = 0.035 | 161 MB / 287 ms | 13.3% |
| + stacking, learned portfolio (anytime order) | 5.64 | 34 / 21, p = 0.95 | **3.66** | **35 / 20, p = 0.013** | 102 MB / 299 ms | 17.0% |

AutoGluon ranks 2.86 at 300 s and 2.44 at 1800 s in the same comparison.

**Paired tests between variants**
- Stacking vs no stacking (both with library defaults), 300 s: 33 / 20, **p = 0.039**.
- Learned portfolio (anytime order) vs library defaults (both with stacking):
  - 1800 s: 37 / 16, **p = 0.005**;
  - 300 s: 25 / 30, p = 0.10.

**Decisions shipped**
- **Stacking on.** It helps at short budgets and is neutral at long ones. It costs latency, and ensemble
  selection drops it when it doesn't help.
- **Parallel trials plus the time and memory fixes.** Same accuracy, with smaller and faster models and fewer
  overruns. They also removed the out-of-memory kills and "no model" failures found during these runs.
- **`portfolio="auto"`:** the learned portfolio from 15 minutes up, library defaults below.
  - The portfolio is significantly better at 1800 s and slightly worse at 300 s.
  - The switch point between those two measured budgets is a judgement, not a measured optimum.

**Learned portfolio:** 25 configurations, selected from 161 candidates evaluated by 3-fold CV on 100 OpenML
datasets, none of them a dataset of this suite ([`benchmarks/portfolio`](portfolio/README.md)). Leave-one-dataset-out
on those training datasets: 69 wins, 14 losses against library defaults.

**Training datasets related to the suite.** Seven of the 100 are the same data as five tasks of this suite under
another name: three other feature sets of the mfeat-factors digits, KDDCup09_churn (the customers and columns of
KDDCup09_appetency with another label), credit-approval (Australian before recoding), splice (dna before binary
coding) and a synthetic copy of cmc. The suite was excluded by dataset id and name, which does not catch these.
No benchmark model was trained on a test row because of it; the question is whether the selected configurations
were tilted towards those five tasks. `python benchmarks/portfolio/sensitivity.py` reproduces the answer:
- **The result holds without the five tasks.** Learned portfolio vs library defaults at 1800 s on the other 50
  tasks: 33 / 15, **p = 0.009** (all 55: 37 / 16, p = 0.005). On the five related tasks alone the portfolio's
  advantage is smaller than elsewhere (+0.005 against +0.016 in mean normalised score). At 300 s: 23 / 27,
  p = 0.12 without them (all 55: 25 / 30, p = 0.10).
- **The selection barely depends on the seven datasets.** Selecting without them keeps 20 of the 25
  configurations; leaving out seven unrelated datasets at random keeps a median of 20 (18 to 23 in 90% of 200 draws).
- The shipped portfolio and the tables above are unchanged. A future portfolio is selected without the related
  datasets (`related.json`).

**Still open**
- **Budget overruns:** 300 s runs still exceed the budget by more than 10% in 13–17% of cases with stacking, mostly
  from the final ensemble measurement on large data.
- **Latency:** stacking roughly doubles single-row latency.
- Both are tracked in #79.

## Meta-learning warm start (52 held-out OpenML datasets)

`metalearning_eval.py` holds out 25% of each dataset and computes meta-features on the rest only. The dataset itself and same-name versions are excluded from the neighbours. Values below are test-accuracy differences (Wilcoxon, Holm across 17 comparisons).

| Comparison | Mean difference | Wins / ties / losses | Holm p |
|---|---|---|---|
| RandomForest: best config of nearest datasets vs scikit-learn defaults | +0.31 pp | 20 / 16 / 16 | 1.0 |
| RandomForest: nearest datasets vs **random** datasets | −0.08 pp | 16 / 16 / 20 | 1.0 |
| SVM: nearest vs defaults | −2.44 pp | 0 / 47 / 5 | 0.81 |
| SVM: nearest vs random | −1.88 pp | 3 / 44 / 5 | 1.0 |
| MLP: nearest vs defaults | +0.16 pp | 18 / 6 / 28 | 1.0 |
| MLP: nearest vs random | +0.44 pp | 20 / 10 / 22 | 1.0 |
| AdaBoost: nearest vs defaults | 0 | 0 / 52 / 0 | n/a (identical configs) |
| Best of top 5 (by inner CV) vs defaults, RF / SVM / MLP | +0.36 / −0.16 / +0.69 pp | | 1.0 |
| **End to end: `ModelSelection(metalearning=True)` vs `False`, same budget** | +0.58 pp | 17 / 18 / 17 | 1.0 (raw p 0.49) |

**Conclusion:** the meta-learned warm start, as built, gives no detectable benefit.
- Configs from the most similar datasets are no better than configs from random datasets, so the similarity search adds nothing.
- The AdaBoost configs are the library default.
- In the end-to-end search, a meta-learned config ended up as the best model in only 5 of 52 runs.
- 8 further datasets timed out (45 min), because the legacy search's `duration` is not a hard limit.

**Recommendation:** don't advertise meta-learning as a feature in its current form. If warm starting is wanted, use a portfolio of configurations selected for average performance across many datasets, evaluated before the search (as automl_v2's `portfolio` already does with defaults). That is what AutoGluon and auto-sklearn 2.0 found to work.
