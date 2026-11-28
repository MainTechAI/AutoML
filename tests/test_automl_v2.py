"""Regression tests for the bugs found in the review (run: pytest -q tests)."""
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
