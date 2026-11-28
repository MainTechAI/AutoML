# automl_v2: reference core

A compact replacement for `auto_ml/auto.py` + `models.py` + `utility/util.py`, written
during the review to show the recommended design and to back the benchmark numbers in
the review. It is a reference, not a drop-in for the GUI yet.

```python
from automl_v2 import AutoMLClassifier

clf = AutoMLClassifier(time_budget=300, metric="roc_auc",       # or accuracy, balanced_accuracy, f1, f1_macro, mcc, log_loss
                       max_model_bytes=5_000_000, max_predict_ms=20,  # real constraints, not loss penalties
                       imbalance=None)                            # or "class_weight", "threshold", "oversample", "undersample", "smote"
clf.fit(X_train_df, y_train)                                      # categoricals detected from dtypes, NaN allowed
clf.predict(X_test_df); clf.predict_proba(X_test_df)
clf.leaderboard_                                                  # every trial, its cost, feasibility and ensemble weight
clf.save("model.joblib")                                          # predictor only; joblib.load() it anywhere
```

How it works:

1. **Leak-free pipelines.** Encoding, imputation, scaling and resampling are steps of an
   imblearn `Pipeline` fitted inside each fold.
2. **Stratified, shuffled K-fold with OOF predictions.** The K fold models of a trial form a
   bagged predictor, so the returned model is exactly the model that was validated.
3. **Zero-shot portfolio, then TPE.** Library defaults (and any `warm_start=[{"model": ..., "params": ...}]`
   configs, e.g. from meta-learning) are evaluated first; Optuna TPE with feasibility-aware
   constraints continues from there.
4. **Greedy ensemble selection** (Caruana 2004) over the OOF predictions of the top trials.
5. **Threshold tuning** for binary label metrics (on by default for balanced accuracy / F1 / MCC).
6. **Limits apply to what you deploy.** Ensemble selection only adds members while their summed
   size and latency fit the limits. Then the saved predictor itself is serialized and timed end
   to end on one raw row, falling back to the best single model that fits
   (`final_size_bytes_`, `final_latency_ms_`).
7. **Columns are matched by name.** A model trained on a DataFrame looks columns up by label at
   prediction time, so reordered columns give the same predictions; missing or duplicate
   columns raise a `ValueError`.

Run the tests with `pytest -q tests` (needs scikit-learn, optuna, imbalanced-learn; lightgbm,
xgboost and catboost are used when installed).
