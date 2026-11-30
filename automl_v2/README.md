# automl_v2: the search core

The AutoML engine behind AutoML Studio, usable directly from Python. It replaces the 2020 engine
(`auto_ml/auto.py` + `models.py` + `utility/util.py`); the PyQt GUI still uses the old one.

```python
from automl_v2 import AutoMLClassifier

clf = AutoMLClassifier(time_budget=300, metric="roc_auc",       # or accuracy, balanced_accuracy, f1, f1_macro, mcc, log_loss
                       max_model_bytes=5_000_000, max_predict_ms=50,  # real constraints, not loss penalties
                       imbalance=None,                            # or "class_weight", "threshold", "oversample", "undersample", "smote"
                       n_jobs=8)                                  # cores; trials run in parallel when they are cheap
clf.fit(X_train_df, y_train)                                      # categoricals detected from dtypes, NaN allowed
clf.predict(X_test_df); clf.predict_proba(X_test_df)
clf.leaderboard_                                                  # every trial and stacker: score, cost, feasibility, ensemble weight
clf.save("model.joblib")                                          # predictor only; joblib.load() it anywhere
```

Neural networks in PyTorch are opt-in families (`pip install "automl-studio[torch]"`; an NVIDIA or Apple GPU is
used automatically):

```python
clf = AutoMLClassifier(time_budget=600, models=["lightgbm", "torch_mlp", "resnet", "ft_transformer"])
# also "lstm", "gru" and "cnn1d", which read the columns as a sequence; or use automl_v2.neural directly:
from automl_v2.neural import TorchClassifier, TorchRegressor   # scikit-learn estimators, arch="mlp" | "resnet" | ...
```

For a numeric target, `AutoMLRegressor` runs the same search with regression models:

```python
from automl_v2 import AutoMLRegressor

reg = AutoMLRegressor(time_budget=300, metric="rmse")             # or "mae", "r2"
reg.fit(X_train_df, y_train)                                      # y: numbers
reg.predict(X_test_df)                                            # numbers; there is no predict_proba
```

What differs from classification:
- **Models** (`automl_v2.spaces.regression_registry`): LightGBM, CatBoost, XGBoost, histogram boosting, random
  forest, extra trees, ridge, SVR, kNN and MLP by default. Lasso, elastic net, Huber, decision tree, AdaBoost,
  bagging, Gaussian process, SGD, linear SVR and a mean baseline are opt-in with `models=`. SVR, MLP and the
  scale-sensitive linear models are fitted on a standardised target.
- **Folds** are stratified on ten quantile bins of the target, so every fold sees the whole range of values.
- **Scores** are greater-is-better inside the search, so RMSE and MAE appear negated in `leaderboard_` and
  `min_score`.
- **Ensembling and stacking** average predicted numbers. The level-2 models are ridge on the base predictions,
  and LightGBM on the columns plus predictions.
- **The learned portfolio** was selected on classification data, so the search starts from each family's
  defaults. There is no threshold tuning or imbalance handling.

## How it works

1. **Leak-free pipelines.** Encoding, imputation, scaling and resampling are steps of an imblearn
   `Pipeline` fitted inside each fold.
2. **Stratified, shuffled K-fold with out-of-fold (OOF) predictions.** The K fold models of a trial form a
   bagged predictor, so the returned model is exactly the model that was validated.
3. **Zero-shot portfolio, then TPE.** The search first evaluates a portfolio of configurations, then Optuna
   TPE with feasibility-aware constraints continues from there.
   - From a 15-minute budget up, it uses the 25 configurations learned across 100 OpenML datasets (see
     [Learned portfolio](#learned-portfolio)), cheap and strong ones first.
   - Below 15 minutes, it uses each family's library defaults, which measured slightly better at 5 minutes.

   `warm_start=` adds your own configurations.
4. **Parallel trials** (`n_parallel="auto"`). Up to 4 trials run at once when single trials are cheap, splitting
   cores and memory between them. On big or many-class data one trial gets all the cores.
5. **Stacking** (`stacking=True`). After the search, level-2 models are cross-fitted on the same folds over the
   best trials' OOF predictions: logistic regression on their logits, and LightGBM on the columns plus logits.
   Inputs are diverse, best of each family first. A stacker is just another candidate, so ensemble selection
   decides whether it is used. It is skipped above 20 classes.
6. **Greedy ensemble selection** (Caruana 2004) over all candidates' OOF predictions.
7. **Threshold tuning** for binary label metrics (on by default for balanced accuracy / F1 / MCC).
8. **Limits apply to what you deploy.** Ensemble selection only adds members while their summed size and latency
   fit the limits. Then the saved predictor itself is serialized and timed end to end on one raw row, falling
   back to the best single model that fits (`final_size_bytes_`, `final_latency_ms_`).
9. **Time and memory safety.**
   - A configuration whose family's history says it can't finish in time is skipped.
   - A running trial stops between folds at the deadline, but only once a model exists, so a fit always returns
     one.
   - Kept models are pruned to a memory budget (`memory_limit_bytes`, default a quarter of the memory the
     process may use, read from cgroups or Slurm), and freed memory is returned to the OS.
   - BLAS/OpenMP pools are capped at `n_jobs`.
10. **Columns are matched by name.** A model trained on a DataFrame looks columns up by label at prediction
    time; missing or duplicate columns raise a `ValueError`.

## Learned portfolio

`automl_v2/portfolio.json` is built by [`benchmarks/portfolio`](../benchmarks/portfolio/README.md):
1. 161 candidate configurations (random draws from the spaces in `spaces.py`, plus each family's defaults) are
   scored by 3-fold CV on 100 OpenML classification datasets. None of them is in the AutoML Benchmark suite used
   for evaluation.
2. 25 configurations are selected greedily, for the best normalised score across datasets.
3. They are ordered by gain per unit of run time.

**Results**
- **Training datasets:** leaving each one out of the selection, the portfolio beats the library defaults on 69
  datasets and loses on 14.
- **Held-out AMLB benchmark, 30 minutes:** better than the previous automl_v2 on 35 tasks and worse on 20
  (p = 0.013).
- **Held-out AMLB benchmark, 5 minutes:** slightly worse than library defaults (p = 0.10).

So `portfolio="auto"` switches at 15 minutes. `"learned"` and `"defaults"` force either; a list of
`{"model": ..., "params": ...}` sets your own. With `models=[...]`, a family the learned portfolio has no entry for
(such as `xgboost`) starts from its library defaults.

`evaluate_config(X, y, model, params, metric, n_folds)` scores one configuration with the same pipeline and folds
the search uses.

## Options at a glance

| Option | Default | Meaning |
|---|---|---|
| `time_budget` | 300 | seconds for search, stacking and ensembling |
| `metric` | `"roc_auc"` | optimised metric (greater is better internally; `log_loss` is negated) |
| `models` | the 10 benchmarked families | restrict to model families, e.g. `["lightgbm", "logreg"]`; the 12 extra families (`lda`, `qda`, `naive_bayes`, `decision_tree`, `adaboost`, `bagging`, `gaussian_process`, `sgd`, `linear_svc`, `ridge`, `nearest_centroid`, `dummy`) are searched only when named here |
| `max_model_bytes`, `max_predict_ms` | none | limits on the saved predictor |
| `portfolio` | `"auto"` | learned from 15 min up, else defaults; or `"learned"`, `"defaults"`, a list of configurations |
| `stacking` | `True` | level-2 stackers as ensemble candidates |
| `n_parallel` | `"auto"` | trials at once |
| `memory_limit_bytes` | ¼ of available | memory for kept models |
| `callback` | none | called with each trial record (AutoML Studio uses it for live progress) |
| `text_features` | `"auto"` | free-text columns: detected (long, mostly distinct strings), a list, or `None` to treat them as categories |
| `text_method` | `"tfidf"` | `"tfidf"` (word and character TF-IDF + SVD) or `"embedding"` (pretrained sentence embeddings, then PCA) |
| `text_embedder` | `"balanced"` | `"fast"`, `"balanced"`, `"best"` (fastembed, local), `"sentence-transformers:<model>"`, `"ollama:<model>"`, `"lmstudio:<model>"` |
| `text_dims` | 32 | features per text column |
| `high_cardinality` | `"target"` | categoricals with more than 64 levels: frequency + cross-fitted target encoding; `"ordinal"` for codes |
| `feature_steps` | none | fitted `transform(DataFrame)` steps applied to raw rows, saved inside the predictor (e.g. `automl_v2.text.TextCategorizer`) |

Run the tests with `pytest -q tests/test_automl_v2.py` (needs scikit-learn, optuna, imbalanced-learn;
lightgbm, xgboost and catboost are used when installed).
