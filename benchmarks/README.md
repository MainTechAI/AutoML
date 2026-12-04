# Benchmarks

Scripts that compare `automl_v2`, the original `auto_ml` backend, AutoGluon, FLAML and untuned
library defaults on the AutoML Benchmark (AMLB) classification tasks, and that test whether the
meta-learned warm start helps.

| Script | What it does |
|---|---|
| `run_benchmark.py` | One system on one OpenML task fold. Writes a JSON result. |
| `make_jobs.py` | Writes the job list for a campaign (`system task fold budget` per line). |
| `prefetch.py` | Downloads every task in a job list into the OpenML cache. |
| `aggregate.py` | Ranks, normalised scores, Wilcoxon tests and cost summary. |
| `metalearning_eval.py` | Meta-learned warm start against defaults and a random-neighbour control, on one dataset. |
| `slurm/run_pool.sbatch`, `slurm/one_run.sh`, `slurm/meta_pool.sbatch` | Run job lists on a Slurm cluster (written for CSC Roihu). |
| `slurm/fm_gpu.sbatch` | The foundation models on one GPU (`FM_DEVICE=cuda`), one run at a time. |
| `current_results.py` | Rebuilds the published tables from the archives in `results/`. |
| `fm_checks.py` | The December 2026 checks of the foundation-model runs: tables and the numbers quoted in `RESULTS.md`. |
| `rashomon.py` | Rashomon sets: `systems` finds the systems within a tolerance of the best on each task of the published tables; `search` runs automl_v2 on 13 small tasks and measures the near-best candidates of each search. |
| `fm_training_overlap.py` | TabPFN v2's default checkpoint against the original synthetic-only one, on the tasks that are and are not in the default's training list. |

## Protocol

- **Tasks:** OpenML suite 271 (AMLB classification, 71 tasks), limited to ≤ 110k rows, ≤ 2000
  features and ≤ 100 classes, which leaves 55 tasks. The outer split is the task's own 10-fold CV
  split, and the test fold is never shown to the system.
- **Metric:** ROC-AUC for binary tasks, log loss for multiclass tasks. Every system optimises that
  metric. Accuracy and balanced accuracy are recorded as well.
- **Resources:** 8 CPU cores and 16 GB per run (AMLB uses 8 cores and 32 GB). Each run's seed
  equals the fold number.
- **Failures:** a run that errors, runs out of memory, or takes longer than `2 × budget + 600 s`
  to fit and predict the test fold is a failure, recorded as `error`, `killed_out_of_memory` or
  `timeout`. It is scored as the constant class-prior predictor (AMLB convention), and
  failures are counted separately.
- **Also recorded:** actual fit wall time, saved model size (bytes on disk), median
  single-row `predict_proba` latency, package versions, and peak memory (host, and GPU when one is used).
- **The single-row timing can't fail a run.** The result is saved before it, and a model that needs
  more than 10 s for one row is timed once. (Until December 2026 it ran inside the hard limit and
  cut off finished runs of the foundation models: see `RESULTS.md`.)
- **Systems and settings:**
  - `automl_v2`: `AutoMLClassifier(time_budget, metric, n_jobs=8, random_state=fold)`
  - `autogluon`: `best_quality` preset, `time_limit=budget`, Ray limited to the job's memory
  - `flaml`: `AutoML.fit(task="classification", metric, time_budget, n_jobs=8)`
  - `auto_ml`: the GUI backend with the GUI's default algorithm set, 5-fold CV, no model requirements
  - `catboost`, `lightgbm`, `random_forest`: library defaults, no tuning
  - `h2o`: H2O AutoML 3.46, `max_runtime_secs=budget`, 5-fold CV. Version 3.48 refuses to start without a commercial license key.
  - `lightautoml`: LightAutoML 0.4 `TabularAutoML`, `timeout=budget`
  - `mljar`: mljar-supervised 1.3, `mode="Compete"`, `total_time_limit=budget`
  - `tpot`: TPOT 1.1, `max_time_mins=budget/60`, 5-fold CV, on ordinal-encoded features
  - `autosklearn`: auto-sklearn 0.15. Unmaintained since 2023, it needs scikit-learn 0.24, hence Python 3.9.
  - `tabpfn`, `tabicl`: tabular foundation models (TabPFN v2, TabICL v2) with no search. The budget doesn't apply. TabPFN gets at most 10k training rows, 500 features and 10 classes; larger tasks are recorded as `unsupported`. `FM_DEVICE=cpu` (default), `cuda` or `auto` chooses the device, and the result records it. `FM_TABPFN_CHECKPOINT=<file>` runs another TabPFN v2 checkpoint than the package default, which was trained further on real datasets (six of this benchmark's tasks among them: see `RESULTS.md`). The checkpoint file is recorded in `info.checkpoint`.

The frameworks have conflicting dependency pins, so each gets its own container. `benchmarks/envs/` holds the conda + pip specs used:

| Container | Systems |
|---|---|
| `env.yml` + `requirements-bench.txt` | automl_v2, AutoGluon, FLAML, auto_ml, baselines |
| `envs/h2o.*` | H2O (with OpenJDK 17) |
| `envs/py312.yml` + `lama.txt` | LightAutoML |
| `envs/py312.yml` + `mljar.txt` | mljar |
| `envs/py312.yml` + `tpot.txt` | TPOT (`setuptools<81`, it imports `pkg_resources`) |
| `envs/py312.yml` + `tabfm.txt` | TabPFN, TabICL |
| `envs/askl.*` | auto-sklearn |

## Running on CSC Roihu

```bash
# environment: a tykky container (~4 min to build)
module load tykky
conda-containerize new -r benchmarks/requirements-bench.txt --prefix /projappl/$PROJECT/automl_env     benchmarks/env.yml

python benchmarks/make_jobs.py --budget 300 --folds 3 \
    --systems automl_v2 autogluon flaml auto_ml catboost lightgbm random_forest > jobs_300.txt
python benchmarks/prefetch.py jobs_300.txt          # once, on a login node
for k in $(seq 0 19); do
  sbatch -A $PROJECT --time=05:00:00 --export=ALL,JOBS=$PWD/jobs_300.txt,POOL=$k,POOLS=20,\
ENV_BIN=/projappl/$PROJECT/automl_env/bin,RESULTS=$PWD/results,WORK=$PWD/tmp,LOGDIR=$PWD/logs/runs \
    benchmarks/slurm/run_pool.sbatch
done
python benchmarks/aggregate.py results --csv summary.csv
```

Each pool job runs 8 runs at a time as separate 8-core / 16 GB job steps. CSC limits how many jobs a
project can queue, so job arrays with one element per run don't fit. Resubmitting is safe, because
finished runs are skipped.

Things that bit us on Roihu, now handled in the code:

- **Thread oversubscription.** BLAS/OpenMP default to all 384 cores of a node. `one_run.sh` sets the
  `*_NUM_THREADS` variables, and `automl_v2` caps its thread pools itself.
- **Memory detection.** psutil inside Apptainer containers and Slurm job steps reports the whole
  node. AutoGluon then sized Ray's object store for ~800 GB and was killed within seconds. The
  runner starts Ray inside the job's limit and passes `memory_limit` explicitly.
- **OpenML paging.** The OpenML server rejects listing pages over 1000 rows.

## Meta-learning evaluation

`metalearning_eval.py --did <id>` holds out 25% of an OpenML dataset from the meta-learning
training table. It computes meta-features on the remaining 75% only, and removes the dataset (and
other versions with the same name) from the neighbours. It then compares on the held-out rows:

- **Zero-shot**, for each family (RandomForest, SVM, MLP, AdaBoost):
  - scikit-learn defaults;
  - the best OpenML configuration of the nearest datasets (`meta_top1`), and the best of the
    top 5 by inner CV (`meta_top5_cv`);
  - the same two with a *random* ordering of the training datasets, which controls for whether
    dataset similarity matters at all.
- **End to end:** `ModelSelection` with `metalearning=True` against `False`, with the same
  budget and iteration cap.
