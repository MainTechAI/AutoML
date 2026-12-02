"""AutoMLRegressor: the same leak-free search, ensembling and stacking for a numeric target."""
import warnings

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import r2_score

from automl_v2 import AutoMLClassifier, AutoMLRegressor
from automl_v2.search import regression_folds, score_matrix
from automl_v2.spaces import default_registry, neural_families, regression_registry

warnings.filterwarnings("ignore")


def _data(n=600, seed=0):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(dict(a=rng.normal(size=n), b=rng.normal(size=n), c=rng.choice(["x", "y", "z"], n),
                          noise=rng.normal(size=n)))
    y = 3 * X.a - 2 * X.b ** 2 + np.where(X.c == "x", 4.0, 0.0) + rng.normal(scale=0.5, size=n)
    X.loc[rng.choice(n, 30, replace=False), "a"] = np.nan  # missing values are handled per family
    return X, pd.Series(y, name="y")


def test_search_ensemble_and_saved_model():
    X, y = _data()
    tr, te = slice(0, 450), slice(450, None)
    m = AutoMLRegressor(time_budget=25, n_jobs=2, random_state=0).fit(X.iloc[tr], y.iloc[tr])
    pred = m.predict(X.iloc[te])
    assert pred.shape == (150,) and np.issubdtype(pred.dtype, np.floating)
    assert r2_score(y.iloc[te], pred) > 0.85
    lb = m.leaderboard_
    assert (lb.score < 0).all()  # RMSE is negated inside the search (greater is better)
    assert set(lb.model) <= set(regression_registry()) | {"stack_ridge", "stack_lgbm"}
    assert abs(sum(w for w, _ in m.ensemble_) - 1) < 1e-9
    with pytest.raises(AttributeError):
        m.predict_proba(X.iloc[te])


def test_saved_model_predicts_the_same_and_has_no_classes(tmp_path):
    X, y = _data(300)
    m = AutoMLRegressor(time_budget=8, models=["ridge", "lightgbm"], stacking=False, n_jobs=1).fit(X, y)
    loaded = joblib.load(m.save(tmp_path / "m.joblib"))
    assert np.allclose(loaded.predict(X), m.predict(X))
    for attr in ("predict_proba", "classes_"):
        with pytest.raises(AttributeError):
            getattr(loaded, attr)(X) if attr == "predict_proba" else getattr(loaded, attr)


@pytest.mark.parametrize("metric", ["mae", "r2"])
def test_other_metrics(metric):
    X, y = _data(300)
    m = AutoMLRegressor(time_budget=6, metric=metric, models=["ridge", "hist_gb"], stacking=False).fit(X, y)
    assert m.metric == metric and np.isfinite(m.ensemble_oof_score_)
    if metric == "r2":
        assert 0 < m.ensemble_oof_score_ <= 1


def test_wrong_metric_text_target_and_imbalance_are_refused():
    X, y = _data(100)
    with pytest.raises(ValueError, match="metric"):
        AutoMLRegressor(time_budget=5, metric="roc_auc").fit(X, y)
    with pytest.raises(ValueError, match="numbers"):
        AutoMLRegressor(time_budget=5).fit(X, y.astype(str).where(y > 0, "high"))
    with pytest.raises(ValueError, match="metric"):
        AutoMLClassifier(time_budget=5, metric="rmse").fit(X, (y > 0).astype(int))


def test_folds_cover_the_whole_range_of_the_target():
    y = np.exp(np.random.default_rng(0).normal(size=500))  # skewed: plain K-fold can miss the tail in a fold
    folds = regression_folds(np.zeros((500, 1)), y, 5, 0)
    top = set(np.argsort(y)[-50:])
    for _, va in folds:
        assert len(va) == 100 and 6 <= len(top & set(va)) <= 14  # each fold gets its share of the largest values
    assert sorted(np.concatenate([va for _, va in folds]).tolist()) == list(range(500))


def test_every_regression_family_fits():
    X, y = _data(250)
    reg = regression_registry()
    assert {"ridge", "lasso", "elastic_net", "huber", "linear_svr", "dummy"} <= set(reg)
    assert {k for k, v in reg.items() if v.default} == {"lightgbm", "catboost", "xgboost", "hist_gb", "random_forest",
                                                          "extra_trees", "ridge", "svm", "knn", "mlp"} & set(reg)
    m = AutoMLRegressor(time_budget=60, models=list(reg), n_parallel=1, stacking=False)
    Xp, yp, folds = m._prepare(X, y, None)
    for name in m.registry_:
        rec = m._evaluate(name, {}, Xp, yp, folds, 0, "test")
        assert rec.oof.shape == (len(y), 1) and np.isfinite(rec.oof).all(), name
    dummy = -m._evaluate("dummy", {}, Xp, yp, folds, 0, "t").score
    ridge = -m._evaluate("ridge", {}, Xp, yp, folds, 0, "t").score
    assert ridge < 0.8 * dummy  # a real model beats predicting the mean


def test_score_matrix_and_registries():
    y = np.array([1.0, 2.0, 3.0])
    assert score_matrix("rmse", y, np.array([[1.0], [2.0], [4.0]])) == pytest.approx(-np.sqrt(1 / 3))
    assert score_matrix("mae", y, np.array([1.0, 2.0, 4.0])) == pytest.approx(-1 / 3)
    # the PyTorch families join the registry when PyTorch is installed
    assert default_registry("regression").keys() - neural_families("regression").keys() == regression_registry().keys()
    assert "logreg" in default_registry() and "logreg" not in default_registry("regression")
    with pytest.raises(ValueError):
        default_registry("ranking")
