# Learned portfolio for automl_v2

automl_v2 evaluates a *portfolio* of configurations before Bayesian optimisation starts. Rather than library
defaults, it ships a portfolio selected across many datasets, the "zero-shot" approach of auto-sklearn 2.0 and
AutoGluon/TabRepo. The meta-learning experiment (`benchmarks/RESULTS.md`) showed that sparse OpenML run logs were
not enough to pick good configurations. Here every candidate is evaluated the same way on every training dataset.

| Step | Script | Output |
|---|---|---|
| 1. Training datasets | `select_datasets.py` | `datasets.json`: OpenML classification datasets, **excluding every dataset of the AMLB suite** (by id and by name), so the AMLB benchmark stays a held-out test |
| 2. Candidates | `configs.py` | `configs.json`: random configurations from automl_v2's own search spaces (per family) plus the current defaults |
| 3. Dense evaluation | `collect.py --did D` | `results/D.json`: 3-fold CV score of every candidate with automl_v2's pipeline (`evaluate_config`), ROC AUC for binary and log loss for multiclass |
| 4. Selection | `build.py` | `automl_v2/portfolio.json`: greedy selection maximising the mean over datasets of the best normalised score in the portfolio, with a leave-one-dataset-out check against the defaults |

```bash
python benchmarks/portfolio/select_datasets.py
python benchmarks/portfolio/configs.py
sbatch --export=ALL,ENV_BIN=...,POOL=0,POOLS=4 benchmarks/portfolio/collect_pool.sbatch   # CSC Roihu; or loop collect.py
python benchmarks/portfolio/build.py --k 25
```

`AutoMLClassifier(portfolio="auto")`, the default, uses this portfolio from a 15-minute budget up and the library
defaults below it (the learned one was better at 1800 s and slightly worse at 300 s). `portfolio="learned"` or
`"defaults"` forces either, and a list of `{"model", "params"}` sets a custom portfolio. With `models=[...]`, families
the learned portfolio has no entry for start from their defaults.
