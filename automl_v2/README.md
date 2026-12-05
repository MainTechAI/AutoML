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

## Models about as good as the best (Rashomon sets)

A search usually finds several models whose cross-validated scores are nearly the same. Two read-only methods of a
fitted `AutoMLClassifier` or `AutoMLRegressor` show them; neither refits anything:

```python
clf.rashomon_set(eps=0.05)          # DataFrame, one row per member, best first: family, config, score, error,
                                    # gap_pct, fit_seconds, ensemble_weight, is_best, is_simple, has_predictions
report = clf.rashomon_report()      # plain dict (JSON-serialisable) for eps = 1%, 2%, 5% and 10%
five = report["tolerances"][2]
print(f"{five['set_size']} of {five['candidates']} models have ROC AUC {five['threshold']['direction']} "
      f"{five['threshold']['score']:.3f} (best {five['threshold']['best_score']:.3f})")
five["disagreement"]                # classification: ambiguity, discrepancy, probability spread and the rows where
                                    # the members disagree most; regression: the range of their predictions
```

**The tolerance.** A candidate is a member when its error is at most (1 + `eps`) × the best candidate's error. The
error is lower-is-better and comes from the search's metric:
- for ROC AUC, accuracy, balanced accuracy, F1, F1 macro, Matthews correlation and R² (best value 1):
  error = 1 − score. At 5% and a best ROC AUC of 0.900, members have a ROC AUC of at least 0.895;
- for log loss, RMSE and MAE: error = the loss. At 5% and a best log loss of 0.40, members have at most 0.42.

A best error of exactly 0 admits only equally perfect candidates. The candidates are the trials and stackers that
meet the limits (`max_model_bytes`, `max_predict_ms`, `min_score`), scored on the search's out-of-fold predictions.

**What the report covers.** Per tolerance: the number of candidates and members, the families, the threshold in the
metric's own terms, the members, the fastest member that fits faster than the best one (stackers are not compared:
their fit time leaves out their bases) and the best member from a simple family (linear models, nearest neighbours,
naive Bayes, a single tree) when the best one is not from such a family. Then where the members disagree:
- classification: the share of rows where at least one member predicts another class than the best one
  (ambiguity), the largest such share for a single member (discrepancy), the per-row range of predicted
  probabilities (median and 90th percentile) and the `top_rows` rows where that range is widest;
- regression: the per-row range of predicted values, in the target's units and in standard deviations of the
  target (median and 90th percentile), and the `top_rows` rows where it is widest.

Rows are positions in the training data given to `fit`. The search keeps the out-of-fold predictions only of its best
`top_k` trials (25 by default, fewer if they exceed the memory budget) and of its stackers, so these measures cover
`members_with_predictions` of `set_size` members.
Adding members can only add disagreement, so when part of the set is covered, the numbers are lower bounds.
[docs/wiki/rashomon-sets.md](../docs/wiki/rashomon-sets.md) explains the idea and its literature.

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
   cores and memory between them. On big or many-class data one trial gets all the cores. A configuration that
   only fits in time with all the cores runs alone (see 9).
5. **Stacking** (`stacking=True`). After the search, level-2 models are cross-fitted on the same folds over the
   best trials' OOF predictions: logistic regression on their logits, and LightGBM on the columns plus logits.
   Inputs are diverse, best of each family first. A stacker is just another candidate, so ensemble selection
   decides whether it is used. It is skipped above 20 classes.
6. **Greedy ensemble selection** (Caruana 2004) over all candidates' OOF predictions.
7. **Threshold tuning** for binary label metrics (on by default for balanced accuracy / F1 / MCC).
8. **Limits apply to what you deploy.** Ensemble selection only adds members while their summed size and latency
   fit the limits. Then the saved predictor itself is serialized and timed end to end on one raw row, falling
   back to the best single model that fits (`final_size_bytes_`, `final_latency_ms_`).
9. **Time and memory safety.** `time_budget` covers the whole `fit`, the final model included, and the search
   plans it from the end backwards with estimates it updates from its own measurements ([`budget.py`](budget.py)).
   - The end game (ensemble selection and measuring the final model) is estimated from the trials' own scoring and
     measuring times (at half where other trials ran beside them), with a quarter on top and a second; stacking as
     twice the refits of the bases it would take (they get half of its time, the level-2 fits the other half), at
     most 10% of the budget. Trials may start until the budget's end less both; stacking may run until the end
     game, and the time it does not use goes back to the trials. If time is still short at the end, ensemble
     selection takes only the best candidates it can process in time.
   - First a floor of 4 scored candidates: when the portfolio could take more than a quarter of the time for
     trials, it runs cheapest first (by a cost prior fitted on the portfolio's own timings: rows, columns, classes
     and trees per family). Until the floor is reached, a trial takes only its share of the time.
   - After the floor, a trial may run as long as it is projected to end in time. Before it starts, its time is
     projected from the trials of its family so far (scaled by the cost prior between the configurations); a
     configuration that cannot finish is not started. LightGBM, XGBoost and CatBoost are then stopped inside a fold,
     after a boosting round, when they pass the deadline or are projected to (from the latest tenth of the rounds,
     or the previous fold's course: rounds get cheaper as the trees shrink); other models are stopped between
     folds, so they can overrun by at most one fold. A family whose folds cannot be interrupted starts without a
     trial of its own only when the prior, calibrated on the other such families, says its trial fits.
   - Too slow is not poor: a configuration skipped or stopped for lack of time is recorded with the reason and told
     to the sampler as failed, which TPE ignores, not as pruned, which TPE counts among the poor configurations.
     When the sampler keeps proposing configurations that cannot finish, the next trial is a family that can.
   - With parallel trials, a configuration that would not finish beside the others but would alone, with all the
     cores, runs alone once the running trials are done (no other trial starts meanwhile). A trial stopped beside
     the others for time is run again alone, once, when its own pace says it would finish. How much faster a trial
     runs alone is measured on configurations run both ways.
   - Until a model is scored, a trial may start until the budget's end, and the first model is always finished,
     even past the budget, so a fit returns one when any model can be trained. A fit that ends more than a second
     late says why: `stop_reason_ == "over_budget"` and `over_budget_`. `stop_reason_ == "too_slow"` means the
     trials stopped a tenth of the budget or more before their deadline, because nothing the search could still
     try would have finished. `phase_seconds_` gives the time of each phase and `schedule_` the estimates.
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
| `time_budget` | 300 | seconds for the whole fit: search, stacking, ensembling and the final model |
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
