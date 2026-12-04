"""Regression tests for the bugs found in the review (run: pytest -q tests)."""
import os
import time

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import load_breast_cancer, make_classification

from automl_v2 import AutoMLClassifier, caruana_selection, score_proba
import automl_v2.search as search_mod

FAST = dict(time_budget=20, n_folds=3, models=["hist_gb", "logreg", "random_forest"], random_state=0)


def test_returned_model_is_fitted_and_keeps_original_labels():
    X, y = load_breast_cancer(return_X_y=True)
    labels = np.where(y == 1, "benign", "malignant")
    clf = AutoMLClassifier(**FAST).fit(X, labels)
    pred = clf.predict(X[:10])
    assert set(pred) <= {"benign", "malignant"}
    assert clf.predict_proba(X[:10]).shape == (10, 2)


def test_label_noise_is_not_hidden_by_the_cv_estimate():
    # 20% flipped labels -> the honest accuracy ceiling is ~0.8; the old GUI path reported 1.0
    X, y = load_breast_cancer(return_X_y=True)
    rng = np.random.RandomState(0)
    y = np.where(rng.rand(len(y)) < 0.2, 1 - y, y)
    clf = AutoMLClassifier(metric="accuracy", **FAST).fit(X, y)
    assert clf.ensemble_oof_score_ < 0.88


SEEN = []


class SpySampler:
    def fit_resample(self, X, y):
        SEEN.append(len(y))
        return X, y


def test_resampling_only_sees_training_folds(monkeypatch):
    seen = SEEN
    seen.clear()
    monkeypatch.setattr(search_mod, "make_sampler", lambda s, r: SpySampler())
    X, y = make_classification(300, 8, weights=[0.85], random_state=0)
    AutoMLClassifier(imbalance="oversample", time_budget=5, n_folds=3, models=["logreg"]).fit(X, y)
    assert seen and max(seen) <= 200  # 2/3 of 300 rows; never the full dataset


def test_categoricals_missing_values_and_unseen_categories():
    rng = np.random.RandomState(0)
    n = 400
    df = pd.DataFrame({"num": rng.randn(n), "cat": rng.choice(["a", "b", "c"], n)})
    y = ((df.num > 0) ^ (df.cat == "a")).astype(int)
    df.loc[::17, "num"] = np.nan
    df.loc[::23, "cat"] = None
    clf = AutoMLClassifier(**FAST).fit(df, y)
    test = pd.DataFrame({"num": [0.5, np.nan], "cat": ["zzz_unseen", None]})
    assert clf.predict(test).shape == (2,)
    assert clf.ensemble_oof_score_ > 0.9


def test_constraints_are_enforced_not_scored_as_999():
    X, y = load_breast_cancer(return_X_y=True)
    with pytest.raises(RuntimeError, match="no feasible model"):
        AutoMLClassifier(max_model_bytes=10, time_budget=5, n_folds=3, models=["logreg"]).fit(X, y)
    clf = AutoMLClassifier(max_model_bytes=300_000, **FAST).fit(X, y)
    assert all(r.size_bytes <= 300_000 for _, r in clf.ensemble_)


def test_caruana_weights_and_monotone_oof_score():
    rng = np.random.RandomState(0)
    y = rng.randint(0, 2, 500)
    cands = []
    for s in range(5):
        p1 = np.clip(y * 0.6 + rng.rand(500) * 0.5 - 0.05 * s, 0, 1)
        cands.append(np.c_[1 - p1, p1])
    fn = lambda yy, pp: score_proba("roc_auc", yy, pp)  # noqa: E731
    w = caruana_selection(cands, y, fn, n_iter=30)
    assert np.isclose(w.sum(), 1.0) and (w >= 0).all()
    ens = sum(wi * c for wi, c in zip(w, cands))
    assert fn(y, ens) >= max(fn(y, c) for c in cands) - 1e-12


def test_save_writes_a_predictor_that_reloads_in_a_fresh_process(tmp_path):
    import json
    import subprocess
    import sys
    X, y = load_breast_cancer(return_X_y=True, as_frame=True)
    clf = AutoMLClassifier(**FAST).fit(X.iloc[:400], np.where(y[:400] == 1, "benign", "malignant"))
    path = tmp_path / "model.joblib"
    clf.save(path)
    assert path.exists() and not list(tmp_path.glob("*.tmp*"))
    X.iloc[400:].to_csv(tmp_path / "x.csv", index=False)
    code = ("import sys, json, joblib, pandas as pd; m = joblib.load(sys.argv[1]); "
            "print(json.dumps(m.predict(pd.read_csv(sys.argv[2])).tolist()))")
    out = subprocess.run([sys.executable, "-c", code, str(path), str(tmp_path / "x.csv")],
                         capture_output=True, text=True, check=True).stdout
    assert json.loads(out) == clf.predict(X.iloc[400:]).tolist()


def test_saved_predictor_respects_the_size_limit(tmp_path):
    X, y = load_breast_cancer(return_X_y=True)
    y = np.where(np.random.RandomState(0).rand(len(y)) < 0.2, 1 - y, y)  # noise -> multi-model ensembles
    free = AutoMLClassifier(**FAST).fit(X, y)
    limit = max(r.size_bytes for _, r in free.ensemble_) + 1  # every member fits alone
    assert free.final_size_bytes_ > limit  # ...but the ensemble the old selection kept does not
    clf = AutoMLClassifier(max_model_bytes=limit, **FAST).fit(X, y)
    path = clf.save(tmp_path / "model.joblib")
    assert os.path.getsize(path) == clf.final_size_bytes_ <= limit
    for _, r in clf.ensemble_:  # trial sizes are measured the way the saved file is
        assert r.size_bytes <= limit


def test_reordered_dataframe_columns_give_identical_predictions():
    X, y = make_classification(400, 3, n_informative=3, n_redundant=0, random_state=0)
    df = pd.DataFrame(X, columns=[0, 1, 2])  # integer labels: the case that was matched by position
    clf = AutoMLClassifier(**FAST).fit(df.iloc[:300], y[:300])
    test = df.iloc[300:]
    assert (clf.predict(test[[2, 0, 1]]) == clf.predict(test)).all()
    with pytest.raises(ValueError, match="missing"):
        clf.predict(test[[0, 1]])
    with pytest.raises(ValueError, match="duplicate"):
        clf.predict(pd.concat([test, test[[0]]], axis=1))


def test_memory_limit_stops_oversized_trials_and_bounds_kept_models():
    X, y = load_breast_cancer(return_X_y=True)
    limit = 300_000  # a 3-fold logistic regression is ~10 kB, a 300-tree forest several MB
    clf = AutoMLClassifier(time_budget=15, n_folds=3, models=["logreg", "random_forest"], random_state=0,
                           memory_limit_bytes=limit).fit(X, y)
    assert {r.model for r in clf.records_} == {"logreg"}  # forest trials were stopped, not kept
    kept = [r for r in clf.records_ if r.bagged is not None]
    assert sum(r.size_bytes for r in kept) <= limit
    errors = [t.user_attrs.get("error", "") for t in clf.study_.trials]
    assert any("TrialTooLarge" in e for e in errors)

def test_stacking_adds_cross_fitted_level2_candidates():
    X, y = make_classification(600, 12, n_informative=6, flip_y=0.05, random_state=1)
    # Families that fit in milliseconds. Stacking refits its bases in the last 15% of the budget and takes a base
    # only while that refit fits in half of the time left, so with boosting and a forest (about a second per fit on
    # a fast machine) a slow CI runner had no time for two bases and built no stack: the test failed at random.
    clf = AutoMLClassifier(time_budget=25, n_folds=3, models=["logreg", "naive_bayes", "decision_tree"],
                           random_state=0, n_jobs=2).fit(X, y)
    stacks = {r.model for r in clf.stack_records_}
    assert "stack_logreg" in stacks
    assert all(r.oof is not None and r.oof.shape == (600, 2) for r in clf.stack_records_)
    assert clf.ensemble_oof_score_ >= clf.best_single_score_ - 1e-9  # selection never makes OOF worse
    assert clf.predict_proba(X[:5]).shape == (5, 2)
    no_stack = AutoMLClassifier(time_budget=10, n_folds=3, models=["logreg"], stacking=False).fit(X, y)
    assert no_stack.stack_records_ == []


def test_parallel_trials_are_consistent():
    X, y = load_breast_cancer(return_X_y=True)
    clf = AutoMLClassifier(time_budget=20, n_folds=3, models=["hist_gb", "logreg", "random_forest"],
                           n_jobs=4, n_parallel=2, random_state=0).fit(X, y)
    numbers = [r.number for r in clf.records_]
    assert clf.parallel_ == 2 and len(numbers) == len(set(numbers)) and len(numbers) >= 3


def test_time_budget_is_respected_by_slow_models():
    X, y = make_classification(4000, 30, random_state=0)
    t0 = time.perf_counter()
    clf = AutoMLClassifier(time_budget=15, n_folds=5, models=["svm", "random_forest"], random_state=0).fit(X, y)
    assert time.perf_counter() - t0 < 15 * 1.6  # trials stop at the deadline instead of overrunning it
    assert clf.records_

def test_evaluate_config_scores_one_configuration():
    from automl_v2 import evaluate_config
    X, y = load_breast_cancer(return_X_y=True, as_frame=True)
    r = evaluate_config(X, y, "logreg", {"C": 0.5}, metric="roc_auc", n_folds=3)
    assert 0.9 < r["score"] <= 1 and r["fit_seconds"] > 0 and r["oof"].shape == (len(y), 2)
    with pytest.raises(ValueError):
        evaluate_config(X, y, "no_such_model")


def test_portfolio_option_controls_the_first_trials():
    X, y = load_breast_cancer(return_X_y=True)
    custom = [dict(model="logreg", params={"C": 0.1}), dict(model="hist_gb", params={"max_iter": 50})]
    clf = AutoMLClassifier(time_budget=8, n_folds=3, models=["logreg", "hist_gb"], portfolio=custom,
                           stacking=False, random_state=0).fit(X, y)
    first = sorted(clf.records_, key=lambda r: r.number)[:2]
    assert [(r.model, r.params, r.source) for r in first] == [("logreg", {"C": 0.1}, "portfolio"),
                                                              ("hist_gb", {"max_iter": 50}, "portfolio")]
    defaults = AutoMLClassifier(time_budget=5, n_folds=3, models=["logreg"], portfolio="defaults",
                                stacking=False).fit(X, y)
    assert sorted(defaults.records_, key=lambda r: r.number)[0].params == {}

def test_auto_portfolio_switches_with_the_budget():
    from automl_v2.spaces import default_registry
    reg = {k: v for k, v in default_registry().items() if k in ("logreg", "lightgbm")}
    short, long = AutoMLClassifier(time_budget=300), AutoMLClassifier(time_budget=1800)
    for clf in (short, long):
        clf.registry_ = reg
    assert short._portfolio(list(reg)) == [(n, p) for n in reg for p in reg[n].portfolio]  # library defaults
    learned = long._portfolio(list(reg))
    assert learned and all(n in reg for n, _ in learned) and learned != short._portfolio(list(reg))



def test_hist_gb_survives_a_column_missing_in_every_training_row():
    """scikit-learn 1.9's HistGradientBoosting crashes when binning an all-missing column (KDDCup09_appetency)."""
    rng = np.random.RandomState(0)
    X = pd.DataFrame(dict(a=rng.randn(200), empty=np.full(200, np.nan), b=rng.randn(200)))
    y = (X.a + rng.randn(200) * 0.3 > 0).astype(int)
    from automl_v2 import evaluate_config
    r = evaluate_config(X, y, "hist_gb", {}, metric="roc_auc", n_folds=3)
    assert r["score"] > 0.8
