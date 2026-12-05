# Benchmark results (CSC Roihu, November 2026)

The CPU benchmark compares 14 systems at 300 s and the top three at 1800 s on 55 OpenML classification tasks (suite 271, up to 110k rows, 2000 features and 100 classes). The report also covers the [foundation models on a GPU](#foundation-models-on-a-gpu-gh200-55-tasks) (all 55 tasks, and the earlier [five-task pilot](#gh200-foundation-model-pilot)), the [Rashomon sets](#rashomon-sets) (how many systems, and how many models inside one automl_v2 search, are about as good as the best), the changes from the earlier six-dataset pilot, and the meta-learning warm-start evaluation on 52 held-out datasets.

Raw results: `results/amlb_roihu_2026-11.tgz` (main run) and `results/amlb_roihu_v2_variants.tgz` (automl_v2 variants), one JSON per run. The tables below use the current automl_v2 (`results/summary_current.csv`, rebuilt by `python benchmarks/current_results.py`); the first run's summary is `results/summary.csv` (it predates the [December correction](#checks-of-the-foundation-model-runs-december-4) of the two foundation-model rows, whose corrected CPU runs are in `results/amlb_roihu_fm_checks_2026-12.tgz`). Re-aggregate any results folder with `python benchmarks/aggregate.py <results dir>`.

**Protocol** (details in `README.md`):
- OpenML task folds as the outer split; 300 s budget × 3 folds; 1800 s × 2 folds.
- 8 cores and 16 GB per run. That's half of AMLB's 32 GB, which mostly matters for AutoGluon and the foundation models.
- Each system optimised ROC-AUC (binary tasks) or log loss (multiclass tasks).
- Failures (errors, timeouts beyond 2 × budget + 600 s, out of memory) are scored as the constant class-prior predictor.
- Ranks are computed per task after averaging folds.
- Each system is compared with automl_v2 by a Wilcoxon signed-rank test on per-task normalised scores, Holm-corrected within each budget.
- The 2 640 runs plus the meta-learning study used about 2 500 CPU BU.
- The foundation models are **TabICL v2** (package `tabicl` 2.2.0, checkpoint `tabicl-classifier-v2-20260212.ckpt`) and **TabPFN v2** (package `tabpfn` 10.3.0, checkpoint `tabpfn-v2-classifier-finetuned-zk73skhh.ckpt`), the same on CPU and GPU. "TabICL" below always means TabICL v2. That TabPFN checkpoint is the package's default, and it was trained further on real datasets, six of which are tasks of this benchmark: see [Has TabPFN v2 seen the test data?](#has-tabpfn-v2-seen-the-test-data-december-4).

## 300 s, 55 tasks

| Rank | System | Mean rank (95% CI) | Best of all systems on (tasks) | Failures / 165 | Tasks won by it / by automl_v2 | Holm p | Head-to-head winner | Saved model, median | One row, median |
|---|---|---|---|---|---|---|---|---|---|
| 1 | AutoGluon 1.6.3 best_quality | **2.75** (2.35–3.15) | 14 | 0 | 40 / 15 | **3×10⁻⁴** | AutoGluon | 364 MB | 522 ms |
| 2 | **automl_v2** | **4.21** (3.61–4.84) | 5 | 0 | *reference* |  | *reference* | 173 MB | 350 ms |
| 3 | FLAML 2.8 | 6.20 (5.55–6.89) | 0 | 0 | 14 / 41 | **0.005** | automl_v2 | 3.1 MB | 17 ms |
| 4 | LightAutoML 0.4 | 6.35 (5.56–7.15) | 3 | 0 | 16 / 39 | **0.01** | automl_v2 | 27 MB | 46 ms |
| 5 | H2O AutoML 3.46 | 6.64 (5.91–7.36) | 2 | 7 | 9 / 46 | **2×10⁻⁶** | automl_v2 | 5.1 MB | 436 ms |
| 6 | auto-sklearn 0.15 | 6.68 (5.87–7.53) | 3 | 0 | 16 / 39 | **0.01** | automl_v2 | 45 MB | 82 ms |
| 7 | mljar-supervised 1.3 (Compete) | 6.79 (5.88–7.77) | 0 | 7 | 14 / 41 | **0.01** | automl_v2 | 99 MB | 159 ms |
| 8 | CatBoost defaults (no tuning) | 7.18 (6.39–7.98) | 2 | 0 | 11 / 44 | **3×10⁻⁴** | automl_v2 | 2.2 MB | 0.9 ms |
| 9 | TabICL v2 (CPU) | 7.25 (5.69–8.75) | 18 | 72 | 26 / 29 | **0.01** | automl_v2 | 1.2 MB | 18.3 s |
| 10 | TabPFN v2 (CPU) | 7.53 (6.25–8.79) | 6 | 48 | 21 / 34 | **0.007** | automl_v2 | 42 MB | 86.3 s |
| 11 | LightGBM defaults | 9.87 (9.11–10.60) | 1 | 0 | 3 / 52 | **4×10⁻⁹** | automl_v2 | 0.5 MB | 4.0 ms |
| 12 | Random forest defaults | 10.56 (9.85–11.20) | 1 | 0 | 2 / 53 | **5×10⁻⁹** | automl_v2 | 7.0 MB | 17 ms |
| 13 | TPOT 1.1 | 11.17 (10.58–11.74) | 0 | 5 | 2 / 53 | **3×10⁻⁹** | automl_v2 | 2.0 MB | 9.9 ms |
| 14 | original auto_ml (GUI backend) | 11.82 (11.20–12.36) | 0 | 42 | 2 / 53 | **3×10⁻⁹** | automl_v2 | 1.5 MB | 3.8 ms |

**Columns**
- **Best of all systems on:** the number of tasks where this system had the single best score. A tie for first splits the task.
- **Tasks won by it / by automl_v2, Holm p, head-to-head winner:** a paired comparison with automl_v2 on every task (Wilcoxon signed-rank on normalised scores, Holm-corrected). The automl_v2 row is the reference the others are compared with, so it has no entry.

**How to read it**
- **AutoGluon** is clearly best at 5 minutes: it beats automl_v2 on 40 of 55 tasks.
- **automl_v2** is a clear second, and **significantly better than every other system**: FLAML, LightAutoML, H2O, auto-sklearn, mljar, CatBoost, the foundation models, the plain library defaults, TPOT and the original `auto_ml`. Stacking moved it from 4.65 (the first run, before stacking) to 4.21 and made the FLAML, LightAutoML, auto-sklearn and mljar differences significant.
- **Foundation models:** the two fail on CPU for different reasons. Their rows were corrected on December 4: 89 finished runs had been recorded as timeouts ([what was wrong](#checks-of-the-foundation-model-runs-december-4)).
  - **TabPFN v2 runs out of time or is unsupported.** 21 runs don't finish within 20 minutes, and 27 are unsupported (>500 features or >10 classes).
  - **TabICL runs out of memory.** All 72 of its failures were killed for exceeding the 16 GB limit, after 15 s at the median. Those are the tasks with more than about 40,000 training rows or 250 features. With 32 GB, 19 of the 72 finish.
  - **Where they finish, they are very strong:** TabICL has the single best score on 18 of the 55 tasks, more than any other system, despite failing 72 of its 165 runs.
  - **One row is slow:** 18 s for TabICL and 86 s for TabPFN v2 at the median, because the model reads the training table for every prediction.
  - On a GPU they finish every run they support, and TabICL then ranks first: see [Foundation models on a GPU](#foundation-models-on-a-gpu-gh200-55-tasks).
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
| 1 | **TabICL v2 (GH200)** | **2.87** (2.15–3.65) | **30** | 0 | 44 / 11 | **4×10⁻⁴** | 8 s | 0.8 s |
| 2 | AutoGluon 1.6.3 best_quality | 3.03 (2.61–3.44) | 8 | 0 | 40 / 15 | **3×10⁻⁴** | 300 s budget | 0.5 s |
| 3 | automl_v2 | 4.57 (4.00–5.17) | 2 | 0 | *reference* |  | 300 s budget | 0.35 s |
| 9 | TabPFN v2 (GH200) | 7.20 (5.93–8.43) | 6 | 27 | 23 / 32 | **0.02** | 9 s | 0.9 s |

Ranks 4 to 8 and 10 to 14 keep their order (FLAML 6.53 … auto_ml 12.35); every row is in [`results/summary_gh200.csv`](results/summary_gh200.csv), and every run in [`results/summary_gh200_runs.csv`](results/summary_gh200_runs.csv).

**What this shows**

- **On a GPU, TabICL is the best single system here.** It finished all 165 runs (72 failed on CPU) and has the best score of all 14 systems on 30 of 55 tasks. Against AutoGluon it is better on 37 tasks and worse on 18 (Wilcoxon p = 0.02); against automl_v2, 44 to 11.
- **It does this in seconds.** Fit and prediction together took 8 s at the median, 35 s at the 90th percentile and 125 s at most, against a 300 s search for the AutoML systems.
- **The lead is largest on small tables.** Up to 10,000 training rows (37 tasks) TabICL beats automl_v2 on 32 and AutoGluon on 28. Above that (18 tasks, up to 91,589 rows) it is 12 to 6 and 10 to 8.
- **TabPFN v2 is limited by its design, not by speed.** It cannot run the 9 tasks with more than 500 features or 10 classes (27 runs, scored as the class-prior predictor). On the tasks it supports it is close to TabICL, and it is the best system on 6.
- **A foundation model beats every other system on 36 of 55 tasks.** That is the case for adding one to automl_v2's ensemble (item 5 under *Where automl_v2 should improve*).
- **The GPU changes the speed, not the answers.** On the 210 runs that finished on both devices, CPU and GPU scores differ by 0.0003 at the median. The largest differences are two TabPFN v2 runs on `kick` (0.03 and 0.04 ROC-AUC, one in each direction); every other run is within 0.007.

**Limits of this comparison**

- **Different hardware.** The two models used a GH200 GPU (96 GB) and 8 CPU cores, with 217 GB of host memory against the 16 GB of the CPU runs. The other systems had no GPU. This shows what the models can do, not what they do on the same machine. TabICL uses what it is given: up to 90 GiB of GPU memory, and 137 GiB of host memory on Fashion-MNIST ([measured below](#checks-of-the-foundation-model-runs-december-4)).
- **Sharing the GPU cost four runs.** Two runs at a time shared the GPU. Four TabICL runs failed that way: two with CUDA out of memory, and two killed for host memory when two Fashion-MNIST runs overlapped. They were rerun alone, where all four finished. Their first records are in the archive under `failed_while_sharing/`.
- **Subsampling.** TabPFN v2 uses at most 10,000 training rows. TabICL's 100,000-row cap was never reached.
- **Prediction is slow for one row** (0.8 s on the GPU; on CPU 18 s for TabICL and 86 s for TabPFN v2), because the model reads the training table at prediction time.
- **Pretraining data.** TabICL v2 is pretrained on synthetic tables only. TabPFN v2's default checkpoint was trained further on real datasets, and six of the 55 tasks are among them. Its gain over the original synthetic-only checkpoint is no larger on those six than on other tasks; with the original, TabPFN v2 would be 10th (7.60) instead of 9th ([details](#has-tabpfn-v2-seen-the-test-data-december-4)).

**Reproducing it**

- `python benchmarks/current_results.py OUT_DIR --gh200` rebuilds the table from the archives.
- [`results/amlb_roihu_gh200_full.tgz`](results/amlb_roihu_gh200_full.tgz) has the 320 result JSONs, logs, job lists, the job script (`slurm/fm_gpu.sbatch`), GPU memory traces, Slurm accounting and `SHA256SUMS`. The other 10 runs (fold 0 of five tasks) are the pilot below, and its archive documents the environment and the pretrained checkpoints.
- Cost: 2 h 38 min of one GH200 (about 530 GPU BU).

### Checks of the foundation-model runs (December 4)

A review of the foundation-model runs found one error in the benchmark and three open questions. Each was settled with a small run. `python benchmarks/fm_checks.py` rebuilds the numbers below from [`results/amlb_roihu_fm_checks_2026-12.tgz`](results/amlb_roihu_fm_checks_2026-12.tgz).

**1. An error: finished runs were recorded as timeouts.** The hard limit of a run (20 minutes at this budget) also covered the single-row timing, which predicted one row eleven times. An in-context model reads the whole training table for every prediction, so one row cost about as much as the whole test set, and that timing took 87% of a run at the median. A run that needed more than about two minutes for fit and test prediction was cut off in the timing and scored as a failure, with its predictions already made. This affected only the two foundation models on CPU.

The 89 runs recorded as timeouts were run again on the same 8 cores and 16 GB, with the result saved before the timing:

| CPU, 8 cores, 16 GB | Recorded first | Corrected |
|---|---|---|
| TabPFN v2 timed out | 80 | 21 (the other 59 finish in 1.7 to 16 minutes) |
| TabICL v2 timed out | 9 | 0 (all finish in 7.6 to 13.3 minutes) |
| TabPFN v2 failures of 165, with the 27 unsupported runs | 107 | 48 |
| TabICL v2 failures of 165 | 81 | 72 |
| TabPFN v2 mean rank of 14 | 10.06 (11th) | 7.53 (10th) |
| TabICL v2 mean rank of 14 | 7.52 (9th) | 7.25 (9th) |

The [300 s table](#300-s-55-tasks) above uses the corrected records. Every other system's rank moved by 0.1 to 0.4 because the two models now beat them on more tasks; their order, every head-to-head count against automl_v2 and every significance result are unchanged (automl_v2 was 4.08, AutoGluon 2.65). The GPU table and the 1800 s table are not affected.

**2. Why TabICL fails on CPU: memory.** The first records said `timeout_or_oom`; the run logs tell the two apart by exit code and duration. 72 runs were killed for exceeding 16 GB, after 15 s at the median and 112 s at most. They are the tasks with more than about 40,000 training rows or 250 features, and nomao (31,018 × 118).

A probe on `adult` (43,957 × 14) shows the mechanism: fitting takes 3.6 s and 0.5 GB, then memory jumps to 19 GB when prediction starts, and the run is killed there. TabICL saw the limit correctly (its own check reported about 15 GB of headroom), so this is not a container artefact.

**3. Would the AutoML Benchmark's 32 GB have saved it? Partly.** The 72 killed runs were repeated with 32 GB:

| With 32 GB | Runs | Tasks |
|---|---|---|
| Finished in 1.4 to 2.3 minutes, 16.6–20.0 GiB | 9 | micro-mass, cnae-9, madeline |
| Finished in 15 to 19 minutes, 16.5–25.2 GiB | 10 | bank-marketing, adult, okcupid-stem, one fold of shuttle |
| Timed out at 20 minutes | 2 | two folds of shuttle |
| Still killed for memory, within 40 s | 51 | the other 17, from gina (2,837 × 970) to Diabetes130US (91,589 × 49) |

TabICL would fail 53 of 165 runs with 32 GB instead of 72 with 16 GB. Every run: [`results/summary_fm_checks_tabicl_cpu_32gb.csv`](results/summary_fm_checks_tabicl_cpu_32gb.csv).

**4. Did sharing the GPU change the scores or the timings? No for the scores, slightly for TabPFN's slowest runs.** Fold 0 of all 55 tasks was run again, one run at a time (110 runs, 1 h 2 min of one GH200, about 210 GPU BU).

| | TabICL v2 | TabPFN v2 |
|---|---|---|
| Runs finished | 55 of 55 | 46 of 55 (9 unsupported) |
| Score identical to the shared run | 50 of 55, largest difference 6×10⁻⁵ | 46 of 46 |
| Fit + predict alone: median / 90th percentile / max | 8.3 / 31.8 / 124 s | 9.0 / 16.5 / 29 s |
| Fit + predict while sharing | 8.2 / 32.3 / 125 s | 9.1 / 21.4 / 44 s |
| Host memory: median / max | 1.9 / 137.5 GiB | 2.2 / 2.6 GiB |
| GPU memory: median / 90th percentile / max | 8.2 / 82 / 90.5 GiB | 1.5 / 11 / 27.9 GiB |
| One row: median / max | 0.53 / 42 s | 0.64 / 10 s |

- TabICL needs little host memory (3.1 GiB at most) on every task but one: Fashion-MNIST (63,000 × 784) takes 137.5 GiB.
- TabICL fills the GPU when the table is large: 11 of 55 tasks used more than 60 GiB. A smaller GPU will be slower or fail on those; this was not tested.
- Every run: [`results/summary_fm_checks_gpu.csv`](results/summary_fm_checks_gpu.csv).

**What this means for automl_v2.** On a CPU with 16 GB, TabICL v2 ran every task up to 10,000 rows and 216 features, in 4 s to 2 minutes. Above that it ran only narrow tables, in 8 to 13 minutes: 40,337 × 6 finished, 40,690 × 16 and 31,018 × 118 were killed. A foundation model in the ensemble (item 5 below) needs a gate on rows, features and memory, and a hard time limit.

**What changed in the benchmark code**
- The result is saved before the single-row timing, and a model that needs more than 10 s for one row is timed once, not eleven times.
- Every record stores package versions, the machine, peak host memory and, on a GPU, the GPU and its peak memory.
- A failed run is recorded as `timeout` or `killed_out_of_memory`, with how long it lasted, no longer as `timeout_or_oom`.
- GPU runs go one at a time by default.
- Cost of the checks: about 210 GPU BU and 320 CPU BU.

### Has TabPFN v2 seen the test data? (December 4)

A pretrained model can have seen a benchmark's datasets during its own training. We checked both models. The background and the papers are in the wiki article [Tabular foundation models](../docs/wiki/foundation-models.md).

**TabICL v2: no.** Its paper states that the pre-training data is entirely synthetic. Its design choices were compared on the 60 real development datasets of TabPFN v2; we have not compared that list with our tasks.

**TabPFN v2: six tasks are in the training list of the checkpoint we ran.**

- **The checkpoint.** `tabpfn-v2-classifier-finetuned-zk73skhh.ckpt` has been the package's default TabPFN v2 classifier since `tabpfn` 2.1.0 (July 4, 2025), whose release notes call it "a new finetuned version". It is not the model of the Nature paper, which was trained on synthetic data only and is still published as `tabpfn-v2-classifier.ckpt`.
- **What it was trained on.** Neither the release notes nor the model page say. The Real-TabPFN paper ([arXiv 2507.03971](https://arxiv.org/abs/2507.03971)), posted the next day by an overlapping group of authors, describes TabPFN v2 trained further on 71 real datasets as "a stronger default model" with public weights. We treat the default checkpoint as that model. This is an inference.
- **Its leakage check does not cover this benchmark.** The paper's authors compared the 71 datasets with the 29 small AutoML Benchmark tasks they evaluate on (up to 10,000 rows). All 71 have more than 10,000 rows, and this benchmark also has 26 larger tasks.

| Task | Training rows | In the Real-TabPFN training list (Appendix A, with the OpenML id it links to) |
|---|---|---|
| PhishingWebsites | 9,949 | the same dataset, OpenML 4534 |
| Amazon_employee_access | 29,492 | the same dataset, OpenML 4135 |
| bank-marketing | 40,689 | the same dataset, OpenML 1461; also a second OpenML copy and two Kaggle copies |
| connect-4 | 60,801 | the same dataset, OpenML 40668 |
| Click_prediction_small | 35,953 | the same data under another id (41434; the task uses 42733) |
| okcupid-stem | 45,710 | another version of the same source (45067, 26,677 rows; the task uses 42734, 50,789 rows) |

**The measurement.** The original synthetic-only checkpoint (`tabpfn-v2-classifier.ckpt`) was run on the same GH200, the same 46 tasks TabPFN v2 supports, the same 3 folds and seeds, two runs at a time as before (138 runs, chosen with `FM_TABPFN_CHECKPOINT`). If the default checkpoint had memorised the six datasets, its gain over the original would be larger on them than on comparable tasks it has not seen.

The error is 1 − ROC-AUC (binary tasks) or the log loss (multiclass), averaged over the 3 folds. The error reduction is how much smaller the default checkpoint's error is than the original's, so a positive value means the default is better.

| Task | Original (synthetic only) | Default (real data) | Error reduction | Folds won by the default |
|---|---|---|---|---|
| PhishingWebsites (ROC-AUC) | 0.9958 | 0.9969 | +26.9% | 3 of 3 |
| Amazon_employee_access (ROC-AUC) | 0.7950 | 0.8052 | +5.0% | 3 of 3 |
| Click_prediction_small (ROC-AUC) | 0.6488 | 0.6472 | −0.5% | 2 of 3 |
| bank-marketing (ROC-AUC) | 0.9365 | 0.9381 | +2.4% | 3 of 3 |
| okcupid-stem (log loss) | 0.5901 | 0.5896 | +0.1% | 2 of 3 |
| connect-4 (log loss) | 0.5601 | 0.5360 | +4.3% | 3 of 3 |
| **The six in the training list** | | | median +3.3% (mean +6.4%) | 5 of 6 tasks, 16 of 18 folds |
| The 11 other large tasks (31,018 to 91,589 rows) | | | median +1.7% (mean +5.9%) | 10 of 11 tasks, 28 of 33 folds |
| The 29 small tasks (not in the list) | | | median +2.5% (mean +5.0%) | 25 of 29 tasks, 64 of 87 folds |

- **The gain is not larger on the six.** One-sided Mann-Whitney test of whether the error reduction is larger on the six: p = 0.48 against the 11 other large tasks, p = 0.49 against all 40 tasks not in the list.
- **The default checkpoint is better almost everywhere.** Its error is lower on 40 of the 46 tasks (Wilcoxon signed-rank test on the error reduction, p = 9×10⁻⁹). That holds on the 29 small tasks, which are not in its training list (25 of 29, p = 2×10⁻⁵), and on the 11 other large tasks (10 of 11, p = 0.002). On the six alone it is 5 of 6 (p = 0.09).
- **What this comparison could detect.** With six tasks, an extra error reduction of about 8 percentage points on each of them would be found 80% of the time (against the other large tasks; about 6 points against all 40). That is several times the typical gain (median +1.7% to +3.3% per group). A smaller effect, or a large effect on one or two of the six, could go unnoticed.
- **In the GPU table.** With the original checkpoint, TabPFN v2's mean rank is 7.60 (6.35–8.84) instead of 7.20, and it is 10th instead of 9th: it changes places with CatBoost (7.49). It is the best system on 5 tasks instead of 6, and the tasks won by it / by automl_v2 are 20 / 35 instead of 23 / 32 (Holm p = 0.009 instead of 0.02). No other system's mean rank moves by more than 0.05, and the other 13 keep their order.

**What we conclude.** The data show no sign that the default checkpoint's scores on the six tasks are inflated by having trained on them: its advantage over the original is about the same on tasks it has not seen. Its training on real data seems to make it better in general, not on these datasets in particular. We keep the default checkpoint in the tables, with the note on the six tasks.

**What stays open.**

- **A small effect.** No larger gain on six tasks is not proof that nothing was memorised. An effect of a few points, or one confined to one or two datasets, would not show here.
- **A difference would not have been proof either.** The default checkpoint was also trained on other large real tables, so it may simply be better on large tables. Large gains occur on tasks outside the list too: PhishingWebsites' +26.9% is matched by shuttle (+32.8%) and nomao (+15.1%). That is why the comparison is with the other large tasks.
- **Which model the default checkpoint is.** That it is the Real-TabPFN model is still an inference (see above).

**Cost and reproduction.**

- Cost: 30 min 31 s of one GH200 (Slurm job 3715561, about 100 GPU BU).
- `python benchmarks/fm_training_overlap.py` prints every number above, including the GPU table with each checkpoint, and writes [`results/summary_tabpfn_v2_checkpoints.csv`](results/summary_tabpfn_v2_checkpoints.csv).
- [`results/amlb_roihu_tabpfn_v2_original_2026-12.tgz`](results/amlb_roihu_tabpfn_v2_original_2026-12.tgz) has the 138 result JSONs, logs, job list, job script, GPU usage log, Slurm accounting, the SHA-256 of both checkpoints and `SHA256SUMS`.

**Other models.** TabDPT, which this benchmark has not run, lists its 123 training datasets: 17 of the 55 tasks are among them with the same OpenML dataset id, and 3 more under the same name with another id.

## Rashomon sets

A **Rashomon set** is every model whose error is close to the best model's error. Here "close" is relative: at tolerance ε a member's error is at most (1 + ε) times the best error, with ε = 5% as the headline and 1%, 2% and 10% beside it. Error is 1 − ROC-AUC on the 31 binary tasks and log loss on the 24 multiclass tasks. Two questions, both answered by [`rashomon.py`](rashomon.py): how many of the 14 systems are about as good as the best one on each task, and how many near-best models one automl_v2 search finds. The wiki article [Rashomon sets](../docs/wiki/rashomon-sets.md) puts the numbers next to the literature.

### Among the 14 systems (no new runs)

**Method.**
- **Data:** the 300 s table (all 14 systems on CPU) and the GPU table (the same with TabICL and TabPFN v2 on a GH200), as rebuilt by `current_results.py`.
- **Error per system and task:** the mean over the three test folds. A failed run is scored as the class-prior predictor, as in the tables above.
- **"1se":** the systems whose paired fold-by-fold difference to the best system is, on average, at most one standard error of that difference. With 3 folds the standard error rests on two degrees of freedom, so this set is rough.
- **Simple members:** an *untuned default* is CatBoost, LightGBM or random forest with library defaults; a *one-model system* is one of those three, or FLAML (its best estimator), TPOT (its best pipeline, which can chain several steps) or the original auto_ml (its best model). The ensembles are automl_v2, AutoGluon, LightAutoML, auto-sklearn, mljar and H2O; the foundation models are TabICL and TabPFN v2.
- **Cheap member:** a member whose recorded fit and predict time is at most 10% of the best system's.

| ε | Table | Set size: median, mean, max | Only the best system | Untuned default in the set | One-model system in the set | Foundation model in the set | Cheap member in the set |
|---|---|---|---|---|---|---|---|
| 1% | CPU | 1, 1.49, 7 | 43 | 5 | 7 | 26 | 2 |
| 2% | CPU | 1, 2.00, 10 | 39 | 9 | 12 | 27 | 7 |
| **5%** | **CPU** | **2, 3.38, 13** | **24** | **18** | **23** | **28** | **14** |
| 10% | CPU | 4, 4.69, 14 | 17 | 24 | 29 | 30 | 18 |
| 1se | CPU | 1, 2.15, 8 | 31 | 10 | 12 | 27 | 7 |
| 1% | GPU | 1, 1.49, 7 | 44 | 5 | 7 | 38 | 2 |
| 2% | GPU | 1, 2.02, 10 | 36 | 7 | 11 | 39 | 5 |
| **5%** | **GPU** | **2, 3.20, 13** | **23** | **15** | **20** | **43** | **11** |
| 10% | GPU | 3, 4.65, 14 | 17 | 22 | 26 | 45 | 16 |
| 1se | GPU | 1, 2.25, 8 | 31 | 10 | 12 | 41 | 7 |

The counts are tasks out of 55; every row per task is in [`results/summary_rashomon_systems.csv`](results/summary_rashomon_systems.csv).

**What this shows (5%, CPU unless stated)**
- **The best system usually has company.** On 31 of 55 tasks at least one other system is within 5%. The set sizes are 1 on 24 tasks, 2 on 6, 3 on 5, and 4 to 13 on the other 20.
- **Systems in the set:** AutoGluon on 34 tasks, TabICL 24, LightAutoML 16, TabPFN v2 16, automl_v2 16, mljar 15, CatBoost defaults 14, FLAML 13, H2O 13, auto-sklearn 11, LightGBM defaults 8, random forest defaults 3, TPOT 2, auto_ml 1. On the GPU, TabICL is in the set on 42 tasks and AutoGluon on 29.
- **Cheap members** (14 tasks) are mostly the untuned defaults: CatBoost on 9 tasks, LightGBM on 7, random forest on 2, TabICL and TabPFN v2 on 1 each.
- **Single-system sets have small errors.** The median best error is 0.039 on the 24 tasks with one system and 0.20 on the other 31; 9 of the 12 tasks with a best error below 0.02 have one system. A relative tolerance of a small error is small, so these sets are strict by construction.
- **Two single-system sets hold an untuned default:** LightGBM on kr-vs-kp and random forest on Internet-Advertisements are better than every other system by more than 5%.
- **The 1se sets are smaller than the 5% sets** (median 1, mean 2.15): on 31 tasks every other system's mean paired difference from the best is larger than one standard error. With three folds this is a rough check.

### Inside one automl_v2 search

**Method.**
- **Tasks:** fold 0 of every third task with at most 10,000 training rows, smallest first: 13 of the 37 such tasks (513 to 9,949 training rows; 8 binary, 5 multiclass). They are loaded and called as in `run_benchmark.py`: `AutoMLClassifier(time_budget=300, metric=..., n_jobs=8, random_state=0)`, all other settings at their defaults.
- **Machine:** a local Windows PC with 12 logical cores, one search at a time; 70.8 minutes for all 13. The times are not comparable with the Roihu runs above.
- **Candidates:** every model the search scored: portfolio configurations, tuned trials and the two stackers. A candidate's error is the engine's own 5-fold cross-validated score on its pooled out-of-fold predictions.
- **What the engine keeps:** out-of-fold predictions only for its best 25 candidates. Set sizes count every candidate. The measures that need predictions (ambiguity, discrepancy, probability spread, and the paired "1se" rule on the 5 folds) use only the members whose predictions were kept.
- **Measures:**
  - *Ambiguity:* the share of training rows on which at least one member predicts another class than the best candidate.
  - *Discrepancy:* the largest share of rows on which one member does.
  - *Probability spread of a row:* the largest difference, over the classes, between the highest and the lowest predicted probability of that class among the members. The table gives its median over rows and its 90th percentile.
- **Families:** a stacker counts as the family "stack". A *simple family* is logistic regression, k-nearest neighbours, naive Bayes, a decision tree, LDA or nearest centroid; of these, the default search uses only logistic regression and k-nearest neighbours.
- **Fit time:** a member's fit time is compared with the best base candidate's (the best candidate that is not a stacker), because a stacker's recorded time covers only its level-2 model.
- **Ensemble weight:** the weight that automl_v2's final ensemble gives to members of the set.

| ε | Set size, median (range) | Share of candidates | Families, median (range) | Simple family in the set | Fastest member's fit time / best's | Ambiguity, median (max) | Discrepancy, median (max) | Probability spread: median row, 90th pct (medians over tasks) | Ensemble weight on the set, median |
|---|---|---|---|---|---|---|---|---|---|
| 1% | 3 (1–20) | 0.11 | 1 (1–3) | 0 of 13 | 1 | 0 (0.30) | 0 (0.13) | 0, 0 | 0.63 |
| 2% | 4 (1–27) | 0.12 | 1 (1–3) | 0 | 1 | 0.006 (0.37) | 0.006 (0.18) | 0.003, 0.04 | 0.67 |
| **5%** | **5 (1–91)** | **0.29** | **3 (1–6)** | **1** | **0.92** | **0.040 (0.37)** | **0.025 (0.20)** | **0.044, 0.18** | **0.68** |
| 10% | 7 (1–192) | 0.42 | 3 (1–9) | 2 | 0.48 | 0.058 (0.39) | 0.025 (0.23) | 0.053, 0.18 | 0.88 |
| 1se | 3 (1–22) | 0.11 | 2 (1–5) | 0 | 1 | 0.009 (0.23) | 0.006 (0.13) | 0.002, 0.06 | 0.63 |

The searches scored 31 candidates at the median (2 to 314) and kept predictions for 25 (2 to 27). Per task, at 5%:

| Task | Training rows | Metric | Candidates | Best candidate | Best error | Set size | Families | Ambiguity | Discrepancy | Spread, median row | Spread, 90th pct | Ensemble weight on the set |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| micro-mass | 513 | log loss | 2 | lightgbm | 0.443 | 1 | 1 | 0 | 0 | 0 | 0 | 0.68 |
| blood-transfusion | 673 | 1 − AUC | 314 | stack | 0.236 | 91 | 3 | 0.144 | 0.058 | 0.131 | 0.230 | 1 |
| qsar-biodeg | 949 | 1 − AUC | 85 | extra_trees | 0.0691 | 28 | 3 | 0.069 | 0.039 | 0.091 | 0.181 | 1 |
| cmc | 1,325 | log loss | 62 | stack | 0.902 | 37 | 6 | 0.368 | 0.182 | 0.173 | 0.265 | 1 |
| steel-plates-fault | 1,746 | log loss | 31 | xgboost | 0.528 | 5 | 3 | 0.206 | 0.127 | 0.202 | 0.465 | 0.45 |
| segment | 2,079 | log loss | 31 | extra_trees | 0.158 | 4 | 1 | 0.006 | 0.006 | 0.003 | 0.040 | 0.63 |
| madeline | 2,826 | 1 − AUC | 27 | extra_trees | 0.0547 | 2 | 1 | 0.025 | 0.025 | 0.022 | 0.056 | 0.92 |
| kr-vs-kp | 2,876 | 1 − AUC | 58 | hist_gb | 0.00018 | 2 | 1 | 0.003 | 0.003 | 0.0001 | 0.009 | 0.02 |
| ada | 3,732 | 1 − AUC | 59 | xgboost | 0.0825 | 20 | 3 | 0.110 | 0.052 | 0.082 | 0.255 | 0.98 |
| churn | 4,500 | 1 − AUC | 52 | lightgbm | 0.0697 | 17 | 5 | 0.040 | 0.020 | 0.044 | 0.253 | 0.23 |
| phoneme | 4,863 | 1 − AUC | 28 | extra_trees | 0.0331 | 4 | 1 | 0.013 | 0.013 | 0.010 | 0.057 | 0.86 |
| first-order-theorem-proving | 5,506 | log loss | 24 | xgboost | 1.10 | 7 | 3 | 0.340 | 0.199 | 0.271 | 0.471 | 0.61 |
| PhishingWebsites | 9,949 | 1 − AUC | 28 | lightgbm | 0.00258 | 1 | 1 | 0 | 0 | 0 | 0 | 0.49 |

Every row, for every tolerance, is in [`results/summary_rashomon_search.csv`](results/summary_rashomon_search.csv); every candidate is in [`results/rashomon_search_candidates.csv.gz`](results/rashomon_search_candidates.csv.gz).

**What this shows (5%)**
- **Most searches end with several near-best candidates.** The set has a median of 5 members, from 1 (micro-mass, PhishingWebsites) to 91 of 314 candidates (blood-transfusion).
- **Often of more than one family, but rarely a simple one.** The set has one family on 6 of the 13 tasks and up to 6 on cmc. A simple family is a member only on blood-transfusion, where logistic regression is 4.55% worse than the best (a stacker). At 10% a simple family is in the set on 2 tasks.
- **Near-best does not mean the same predictions.** On cmc, first-order-theorem-proving and steel-plates-fault, the members of the 5% set predict another class than the best candidate for 21% to 37% of the training rows (ambiguity). For one row in ten, the predicted probability of some class differs by 0.47 or more between members on first-order-theorem-proving. On the tasks with tiny errors (kr-vs-kp, PhishingWebsites, segment) the members barely differ.
- **A cheaper member is uncommon.** The fastest member took at least 92% of the best base candidate's fit time at the median; on 4 tasks one took at most 25% (blood-transfusion, cmc, steel-plates-fault, ada).
- **Stackers are in the set on 4 tasks** and are the best candidate on 2 (blood-transfusion, cmc).
- **The ensemble does not stay inside the set.** All its weight is on set members on 3 tasks and less than half on 4 (steel-plates-fault, kr-vs-kp, churn, PhishingWebsites). On kr-vs-kp the best error is 0.00018, 5% of it is 0.00001, and 98% of the weight goes to models outside the set. The ensemble's out-of-fold error is below the best candidate's on all 13 tasks, measured on the predictions it was selected on.
- **Budget:** the search took 308 s at the median (257 to 525 s). micro-mass (513 rows, 20 classes) ran 525 s on a 300 s budget, one trial at a time, and of its 11 trials only 2 became scored candidates: two portfolio LightGBM configurations that took 65 s and 155 s to fit. A CatBoost trial was stopped at the budget. Three more searches (steel-plates-fault 402 s, phoneme 344 s, first-order-theorem-proving 330 s) overran by more than 10%, as already noted for the benchmark runs above.

> **Note, 2026-12-05: the time budget now covers the whole fit (#165).** Every benchmark table in this file was
> produced with the engine before this fix, and its numbers are unchanged. The search now plans from the budget's end
> backwards: the end game and stacking are estimated from its own measurements, a trial starts only when it is
> projected to finish before the trials' deadline, LightGBM, XGBoost and CatBoost are stopped inside a fold,
> configurations too slow for the time left are skipped without being counted as poor, and with parallel trials a
> configuration that only fits with all the cores runs alone (see `automl_v2/README.md`, section 9). It was checked
> on 8 of the 13 searches above (the 4 that overran by more than 10%, and 4 that an earlier version of the fix made
> worse), each with seeds 0, 1 and 2, on the same machine with the same settings (300 s, 8 threads, fold 0). All 24
> searches ended within their budget plus 10%: 275 to 309 s, median 297 s. Before the fix, 12 of the 24 overran by
> more than 10%, up to 565 s. Five ended 2 to 9 s late and say why in `stop_reason_` and `over_budget_`: the end game
> took longer than estimated, or a fold that cannot be interrupted ran past the trials' deadline. The test error moved
> by less than its spread between seeds before the fix on 7 of the 8 tasks. On micro-mass (513 rows, 20 classes) it
> rose from 0.229 to 0.248 (spread 0.013). The search before the fix ran 509 to 553 s for 2 candidates, both
> LightGBM configurations that the search after it also finishes, with the same best cross-validated error (0.431).
> The ensemble over the 11 candidates fits the out-of-fold predictions of the 513 rows more closely (0.327 against
> 0.412) without doing better on the test rows. An earlier version of the fix, described here on 2026-12-04, stopped
> its searches early (median 282 s on these 8 tasks, seed 0), and scored 0.352 on micro-mass and 0.091 on madeline.
> Per run: [`results/budget_fix_runs.csv`](results/budget_fix_runs.csv); per task, mean and range over seeds:
> [`results/budget_fix_before_after.csv`](results/budget_fix_before_after.csv) (`benchmarks/budget_fix_runs.py`).
>
> | Task (mean of 3 seeds) | Seconds before → after | Scored candidates | Test error (log loss / 1 − ROC AUC) | Spread between seeds before (SD) |
> |---|---|---|---|---|
> | micro-mass | 529 → 282 | 2 → 11.3 | 0.229 → 0.248 | 0.013 |
> | steel-plates-fault | 349 → 305 | 23.7 → 29.0 | 0.451 → 0.465 | 0.014 |
> | phoneme | 360 → 287 | 28.0 → 34.3 | 0.0287 → 0.0285 | 0.0002 |
> | first-order-theorem-proving | 408 → 303 | 12.0 → 23.7 | 1.048 → 1.049 | 0.017 |
> | madeline | 321 → 297 | 20.3 → 19.7 | 0.072 → 0.079 | 0.009 |
> | churn | 300 → 296 | 44.0 → 64.3 | 0.119 → 0.126 | 0.009 |
> | qsar-biodeg | 323 → 284 | 63.0 → 67.0 | 0.053 → 0.053 | 0.005 |
> | cmc | 306 → 299 | 54.0 → 139.7 | 0.847 → 0.842 | 0.008 |

### Limits

- **Systems, not candidate models.** The systems table compares the final models of 14 systems on their test scores. It says how many systems are about as good, not which one a user could have picked in advance, and test scores from three folds are noisy.
- **The search sets are lower bounds** of the set of good models: they hold only what one search with one seed evaluated, on one fold per task, and a search spends its time near the best region it has found.
- **Predictions of the best 25 only.** On 3 tasks at 5% (blood-transfusion 91 members with 26 kept, qsar-biodeg 28 with 25, cmc 37 with 26) the measures that need predictions cover only part of the set, so they are lower bounds there.
- **Training-data errors.** The search errors are cross-validated on the training part of fold 0 and were used to select the candidates; the best candidate's error is therefore optimistic, and so is the ensemble's, which was fitted on the same predictions.
- **Stackers' fit times** cover only the level-2 model; the base models they read are counted separately.
- **Relative tolerance:** strict where the best error is near zero, and 1 − AUC and log loss are on different scales, so one ε is not equally strict on binary and multiclass tasks.

### Reproducing it

- `python benchmarks/rashomon.py systems WORK_DIR` rebuilds the systems tables into `WORK_DIR` with `current_results.py` (reused when present), writes `results/summary_rashomon_systems.csv` and prints every number quoted above.
- `python benchmarks/rashomon.py search --run RUN_DIR --cache CACHE` runs the 13 searches (70.8 minutes on 12 logical cores) and saves each to `RUN_DIR/<task>.pkl`; `python benchmarks/rashomon.py search RUN_DIR` summarises saved runs into `results/summary_rashomon_search.csv` and `results/rashomon_search_candidates.csv.gz` (every candidate: family, parameters, cross-validated and per-fold error, fit time, ensemble weight, set membership; no predictions).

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
5. **Foundation models as ensemble members** for small data. The [GPU run](#foundation-models-on-a-gpu-gh200-55-tasks) shows the headroom: one of them beats every other system on 36 of 55 tasks. On CPU the limits are memory and time: see the [December checks](#checks-of-the-foundation-model-runs-december-4).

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
