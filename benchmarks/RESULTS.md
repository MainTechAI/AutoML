# Benchmark results (CSC Roihu, November 2026)

This report has three parts:
- 55 AutoML Benchmark classification tasks (OpenML suite 271, up to 110k rows, 2000 features and 100 classes), comparing 14 systems at 300 s and the top 3 at 1800 s;
- what it changed relative to the earlier pilot;
- the meta-learning warm-start evaluation on 52 held-out datasets.

Raw results: `results/amlb_roihu_2026-11.tgz`, one JSON per run. Summary table: `results/summary.csv`. Re-aggregate with `python benchmarks/aggregate.py <results dir>`.

**Protocol** (details in `README.md`):
- OpenML task folds as the outer split; 300 s budget × 3 folds; 1800 s × 2 folds.
- 8 cores and 16 GB per run. That's half of AMLB's 32 GB, which mostly matters for AutoGluon and the foundation models.
- Each system optimised ROC-AUC (binary tasks) or log loss (multiclass tasks).
- Failures (errors, timeouts beyond 2 × budget + 600 s, out of memory) are scored as the constant class-prior predictor.
- Ranks are computed per task after averaging folds.
- Each system is compared with automl_v2 by a Wilcoxon signed-rank test on per-task normalised scores, Holm-corrected within each budget.
- The 2 640 runs plus the meta-learning study used about 2 500 CPU BU.

## 300 s, 55 tasks

| Rank | System | Mean rank (95% CI) | Failures / 165 | Tasks won by it / by automl_v2, Holm p | Saved model, median | One row, median |
|---|---|---|---|---|---|---|
| 1 | AutoGluon 1.6.3 best_quality | **2.62** (2.22–3.04) | 0 | 43 / 12, **3×10⁻⁵** | 364 MB | 522 ms |
| 2 | **automl_v2** | **4.52** (3.87–5.26) | 1 | n/a | 158 MB | 222 ms |
| 3 | FLAML 2.8 | 5.91 (5.25–6.58) | 0 | 19 / 36, 0.068 | 3 MB | 17 ms |
| 4 | LightAutoML 0.4 | 6.16 (5.38–6.95) | 0 | 16 / 39, 0.071 | 27 MB | 46 ms |
| 5 | H2O AutoML 3.46 | 6.36 (5.62–7.11) | 7 | 14 / 41, **0.0002** | 5 MB | 436 ms |
| 6 | auto-sklearn 0.15 | 6.46 (5.67–7.29) | 0 | 18 / 37, 0.071 | 45 MB | 82 ms |
| 7 | mljar-supervised 1.3 (Compete) | 6.56 (5.66–7.51) | 7 | 19 / 36, 0.071 | 99 MB | 159 ms |
| 8 | CatBoost defaults (no tuning) | 6.97 (6.22–7.76) | 0 | 12 / 43, **0.002** | 2 MB | 0.9 ms |
| 9 | TabICL (CPU) | 7.52 (5.99–9.05) | 81 | 24 / 31, **0.006** | 1 MB | 17.6 s |
| 10 | LightGBM defaults | 9.53 (8.80–10.24) | 0 | 4 / 51, **3×10⁻⁸** | 0.5 MB | 4 ms |
| 11 | TabPFN v2 (CPU) | 10.06 (8.69–11.38) | 107 | 14 / 41, **2×10⁻⁶** | 33 MB | 17.9 s |
| 12 | Random forest defaults | 10.20 (9.49–10.80) | 0 | 3 / 52, **5×10⁻⁸** | 7 MB | 17 ms |
| 13 | TPOT 1.1 | 10.75 (10.18–11.30) | 5 | 2 / 53, **2×10⁻⁸** | 2 MB | 10 ms |
| 14 | original auto_ml (GUI backend) | 11.38 (10.76–11.91) | 42 | 3 / 52, **2×10⁻⁸** | 1.5 MB | 4 ms |

**How to read it**
- **AutoGluon** is clearly best at 5 minutes.
- **automl_v2** is a clear second. It beats H2O, CatBoost defaults, TabICL, TabPFN, TPOT, the plain library defaults and the original `auto_ml` with significance after correction.
- **FLAML, LightAutoML, auto-sklearn and mljar:** automl_v2 wins on about two thirds of the tasks, but those differences are *not* significant after Holm correction (p ≈ 0.07). Treat these five as one group behind AutoGluon.
- **Foundation models:** TabPFN and TabICL failed mostly by timing out. They are in-context models, and CPU inference on test folds of up to 11k rows didn't finish within 20 minutes. TabPFN also can't run on 27 runs (>500 features or >10 classes). Where they finish, their scores are strong: TabICL has the highest mean binary AUC over its completed runs, 0.932, but those are mostly small datasets. They need GPU runs (Roihu GH200 nodes) before they can be judged.
- **The original `auto_ml`:** it overran the time limit on 42 of 165 runs. Its `duration` is only checked between trials, so the median fit took 1.9 × the budget. Even where it finished, it ranks last.
- **automl_v2 cost:** it exceeded its budget by more than 10% in 13% of runs (the same between-trial check) and keeps 5-fold bags, which makes its models large and slow next to FLAML's single refitted model. Both are tracked in #79.

## 1800 s, 55 tasks

| System | Mean rank (95% CI) | Failures / 110 | Tasks won by it / by automl_v2, Holm p | Saved model | One row |
|---|---|---|---|---|---|
| AutoGluon best_quality | **1.44** (1.27–1.60) | 1 | 40 / 15, **6×10⁻⁵** | 1.5 GB | 858 ms |
| **automl_v2** | **2.02** (1.84–2.20) | 1 | n/a | 129 MB | 139 ms |
| FLAML | 2.55 (2.36–2.71) | 2 | 16 / 39, **0.0007** | 5 MB | 22 ms |

With 30 minutes, automl_v2 is significantly better than FLAML and significantly worse than AutoGluon.

## Correction to the earlier pilot

The 6-dataset pilot in the review (and in #70) reported automl_v2 slightly ahead of AutoGluon: mean rank 1.33 vs 1.83, "within noise". On 55 tasks with 3 folds, **AutoGluon is clearly better** at both budgets. The pilot was too small to rank them. What holds up: automl_v2 is far better than the original `auto_ml`, and it is in the top group of open-source AutoML systems at short budgets.

**Where automl_v2 should improve, in order of likely payoff:**
1. **Stacking.** AutoGluon's multi-layer stack ensembling is the main gap.
2. **A portfolio learned across datasets** instead of library defaults (AutoGluon's "zeroshot" configs, TabRepo).
3. **Hard per-trial deadlines and out-of-bag forests** (#79).
4. **Refit-on-full-data or distillation** for deployment size and latency.
5. **GPU foundation models as ensemble members** for small data.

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
datasets that are disjoint from this suite ([`benchmarks/portfolio`](portfolio/README.md)). Leave-one-dataset-out
on those training datasets: 69 wins, 14 losses against library defaults.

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
