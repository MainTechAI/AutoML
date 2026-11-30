"""The extra (opt-in) model families: each one trains inside a real search, and the default search leaves them out."""
import numpy as np
import pandas as pd
import pytest

from automl_v2 import AutoMLClassifier
from automl_v2.spaces import default_registry

EXTRA = [k for k, v in default_registry().items() if not v.default and v.requires is None]  # the networks: test_neural.py


def _data(n=240, classes=2, seed=0):
    rng = np.random.RandomState(seed)
    X = pd.DataFrame(dict(a=rng.randn(n), b=rng.randn(n), c=rng.choice(["x", "y", "z"], n)))
    score = X.a + 0.5 * X.b + (X.c == "x")
    y = pd.Series(pd.qcut(score, classes, labels=[f"k{i}" for i in range(classes)]).astype(str))
    return X, y


def test_the_extra_families_are_the_classic_models_of_the_original_auto_ml():
    assert set(EXTRA) == {"lda", "qda", "naive_bayes", "decision_tree", "adaboost", "bagging", "gaussian_process",
                          "sgd", "linear_svc", "ridge", "nearest_centroid", "dummy"}
    defaults = [k for k, v in default_registry().items() if v.default]
    assert len(defaults) == 10 and "logreg" in defaults and not set(defaults) & set(EXTRA)


@pytest.mark.parametrize("family", EXTRA)
@pytest.mark.parametrize("classes", [2, 3])
def test_each_extra_family_trains_in_a_search(family, classes):
    X, y = _data(classes=classes)
    clf = AutoMLClassifier(time_budget=6, models=[family], n_parallel=1, stacking=False, n_folds=3, random_state=0)
    clf.fit(X, y)
    ok = [r for r in clf.records_ if r.model == family and r.feasible]
    assert ok, f"no {family} trial succeeded"
    p = clf.predict_proba(X.head(5))
    assert p.shape == (5, classes) and np.allclose(p.sum(axis=1), 1)
    if family != "dummy":  # the class-frequency baseline is the floor everything else should beat
        assert max(r.score for r in ok) > 0.6


def test_the_default_search_does_not_use_extra_families():
    X, y = _data()
    clf = AutoMLClassifier(time_budget=6, n_parallel=1, stacking=False, n_folds=3)
    clf.fit(X, y)
    assert not set(clf.registry_) & set(EXTRA)
    assert not {r.model for r in clf.records_} & set(EXTRA)
