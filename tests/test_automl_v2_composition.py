"""automl_v2.composition and AutoMLClassifier/AutoMLRegressor.composition: what the final model is built from (the
blend's members and weights, and the trials each stacked member reads), on hand-made searches checked by hand and
on real searches of every task."""
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from automl_v2 import AutoMLClassifier, AutoMLRegressor
from automl_v2 import composition as C
from automl_v2.search import TrialRecord

# ----------------------------------------------------------------------------- hand-made searches


def search(task, metric, cands, ensemble, blend_score=0.9):
    """A finished search as composition() reads it. cands: dicts (number, model, score, source, params);
    ensemble: {number: weight}."""
    recs = [TrialRecord(number=c["number"], model=c["model"], params=c.get("params", {}), score=c["score"],
                        fit_seconds=1.0, size_bytes=1, latency_ms=1.0, feasible=c.get("feasible", True),
                        source=c.get("source", "tpe")) for c in cands]
    by = {r.number: r for r in recs}
    return SimpleNamespace(task=task, metric=metric, records_=[r for r in recs if r.source != "stack"],
                           stack_records_=[r for r in recs if r.source == "stack"],
                           ensemble_=[(w, by[n]) for n, w in ensemble.items()], ensemble_oof_score_=blend_score)


def test_a_blend_with_a_stacked_member_lists_its_bases_and_nothing_else():
    clf = search("classification", "roc_auc", [
        dict(number=0, model="lightgbm", score=0.90, params={"learning_rate": 0.05}),
        dict(number=1, model="logreg", score=0.88, params={"C": 1.0}),
        dict(number=2, model="xgboost", score=0.89),
        dict(number=3, model="knn", score=0.70),          # takes part in nothing: left out
        dict(number=-1, model="stack_logreg", score=0.91, source="stack", params={"bases": [0, 1, 2]}),
        dict(number=-2, model="stack_lgbm", score=0.905, source="stack", params={"bases": [0, 1]}),  # weight 0
    ], {-1: 0.5, 0: 0.3, 1: 0.2}, blend_score=0.912)
    out = C.composition(clf)
    json.dumps(out, allow_nan=False)
    assert out["task"] == "classification" and out["metric"] == "roc_auc" and out["kind"] == "ensemble"
    assert out["score"] == pytest.approx(0.912)
    assert out["final"] == [dict(trial=-1, weight=0.5), dict(trial=0, weight=0.3), dict(trial=1, weight=0.2)]
    models = {m["trial"]: m for m in out["models"]}
    assert set(models) == {-1, 0, 1, 2}  # knn (3) and the unused stacked model (-2) take part in nothing
    assert [m["trial"] for m in out["models"]] == [0, 1, 2, -1]  # trials (members by weight, then the rest), stacks
    s = models[-1]
    assert s["stacked"] and s["reads"] == [0, 1, 2] and s["level2"] == "logreg" and not s["with_columns"]
    assert s["family"] == "stack_logreg" and s["config"] == "level-2 model on 3 models" and s["weight"] == 0.5
    assert models[2]["weight"] == 0.0 and not models[2]["stacked"] and models[2]["reads"] == []
    assert models[2]["level2"] is None and models[0]["config"] == "learning_rate=0.05"
    assert models[1]["score"] == pytest.approx(0.88)


def test_a_single_model_is_a_single_and_a_lone_stack_is_not():
    one = C.composition(search("classification", "accuracy", [dict(number=4, model="xgboost", score=0.8)], {4: 1.0}))
    assert one["kind"] == "single" and one["final"] == [dict(trial=4, weight=1.0)] and len(one["models"]) == 1
    lone = C.composition(search("classification", "roc_auc", [
        dict(number=0, model="lightgbm", score=0.9), dict(number=1, model="catboost", score=0.89),
        dict(number=-2, model="stack_lgbm", score=0.92, source="stack", params={"bases": [0, 1]})], {-2: 1.0}))
    assert lone["kind"] == "ensemble"  # one member, but built from two trials: worth drawing
    s = lone["models"][-1]
    assert s["level2"] == "lightgbm" and s["with_columns"] and s["reads"] == [0, 1]
    assert {m["trial"] for m in lone["models"]} == {0, 1, -2}


def test_losses_are_shown_as_losses_and_regression_stacks_are_ridge():
    clf = search("regression", "rmse", [
        dict(number=0, model="ridge", score=-12.0), dict(number=1, model="knn", score=-11.0),
        dict(number=-1, model="stack_ridge", score=-10.0, source="stack", params={"bases": [0, 1]})],
        {-1: 0.6, 1: 0.4}, blend_score=-9.5)
    out = C.composition(clf)
    assert out["score"] == pytest.approx(9.5)  # in the metric's own terms: a positive error
    models = {m["trial"]: m for m in out["models"]}
    assert models[0]["score"] == pytest.approx(12.0) and models[-1]["level2"] == "ridge"
    assert [m["trial"] for m in out["models"]] == [1, 0, -1]  # the member first, then the trial only the stack reads


def test_an_unfitted_search_has_no_composition():
    with pytest.raises(AttributeError):
        AutoMLClassifier().composition()
    with pytest.raises(AttributeError):
        AutoMLRegressor().composition()

# ----------------------------------------------------------------------------- real searches


def _check(est):
    before = [(w, r.number) for w, r in est.ensemble_]
    out = est.composition()
    json.dumps(out, allow_nan=False)
    assert [(w, r.number) for w, r in est.ensemble_] == before  # read-only
    assert sum(m["weight"] for m in out["final"]) == pytest.approx(1.0)
    models = {m["trial"]: m for m in out["models"]}
    members = {m["trial"] for m in out["final"]}
    assert members <= set(models)
    read = {b for m in out["models"] if m["stacked"] and m["trial"] in members for b in m["reads"]}
    assert set(models) == members | read  # every model drawn takes part, and every part is drawn
    numbers = {r.number for r in est.records_}
    for m in out["models"]:
        assert m["stacked"] == (m["source"] == "stack") and m["weight"] == pytest.approx(
            dict((r.number, w) for w, r in est.ensemble_).get(m["trial"], 0.0))
        assert set(m["reads"]) <= numbers and (m["level2"] is not None) == m["stacked"]
    assert out["kind"] == ("single" if len(members) == 1 and not models[next(iter(members))]["stacked"] else "ensemble")
    assert out["score"] == pytest.approx(abs(est.ensemble_oof_score_))
    return out


def test_binary_search():
    from sklearn.datasets import load_breast_cancer
    X, y = load_breast_cancer(return_X_y=True, as_frame=True)
    clf = AutoMLClassifier(time_budget=6, models=["logreg", "knn"], n_parallel=1, random_state=0).fit(
        X.iloc[:240, :8], y.iloc[:240])
    assert _check(clf)["task"] == "classification"


def test_multiclass_search():
    from sklearn.datasets import load_iris
    X, y = load_iris(return_X_y=True, as_frame=True)
    clf = AutoMLClassifier(time_budget=6, metric="log_loss", models=["logreg", "knn"], n_parallel=1,
                           random_state=0).fit(X, y.map({0: "a", 1: "b", 2: "c"}))
    assert _check(clf)["metric"] == "log_loss"


def test_regression_search():
    from sklearn.datasets import load_diabetes
    X, y = load_diabetes(return_X_y=True, as_frame=True)
    reg = AutoMLRegressor(time_budget=6, models=["ridge", "knn"], n_parallel=1, random_state=0).fit(
        X.iloc[:240], y.iloc[:240])
    assert _check(reg)["task"] == "regression"


def test_why_the_search_stopped_is_recorded():
    rng = np.random.RandomState(0)
    X = pd.DataFrame(rng.randn(150, 3), columns=list("abc"))
    y = (X.a + 0.5 * rng.randn(150) > 0).astype(int)
    clf = AutoMLClassifier(time_budget=4, models=["logreg"], n_parallel=1, random_state=0).fit(X, y)
    assert clf.stop_reason_ in ("time", "too_slow")
