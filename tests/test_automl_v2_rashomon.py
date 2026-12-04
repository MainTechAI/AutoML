"""automl_v2.rashomon and AutoMLClassifier/AutoMLRegressor.rashomon_set / rashomon_report: membership and
disagreement measures on small cases checked by hand, every metric direction, edge cases, and real searches."""
import json
from types import SimpleNamespace

import joblib
import numpy as np
import pandas as pd
import pytest

from automl_v2 import AutoMLClassifier, AutoMLRegressor
from automl_v2 import rashomon as R
from automl_v2.search import LABEL_METRICS, PROBA_METRICS, REGRESSION_METRICS, TrialRecord

# ----------------------------------------------------------------------------- pure functions


def test_rashomon_set_is_relative_to_the_best_error():
    errors = [0.10, 0.104, 0.106, 0.20, np.nan]
    # 5%: threshold 1.05 * 0.10 = 0.105
    assert R.rashomon_set(errors, 0.05).tolist() == [True, True, False, False, False]
    assert R.rashomon_set(errors, 0.10).tolist() == [True, True, True, False, False]
    assert R.rashomon_set([0.3, 0.3, 0.31], 0.0).tolist() == [True, True, False]  # ties with the best are members
    assert R.rashomon_set([np.nan, np.nan], 0.05).tolist() == [False, False]
    # an error of zero leaves room for nothing else, however large the tolerance
    assert R.rashomon_set([0.0, 1e-6], 0.10).tolist() == [True, False]


def test_one_se_set_uses_paired_fold_differences():
    folds = np.array([[0.10, 0.12, 0.11],   # best: lowest mean
                      [0.11, 0.12, 0.13],   # differences 0.01, 0, 0.02: mean 0.01 > se 0.01/sqrt(3) = 0.0058
                      [0.12, 0.10, 0.11],   # differences 0.02, -0.02, 0: mean 0 <= se 0.02/sqrt(3)
                      [0.10, np.nan, 0.10]])  # a missing fold: never a member
    assert R.one_se_set(folds).tolist() == [True, False, True, False]
    assert R.one_se_set(folds, best=2).tolist()[2] is True
    # one fold: no standard error, only models at least as good as the best
    assert R.one_se_set([[0.2], [0.2], [0.3]]).tolist() == [True, True, False]


def test_ambiguity_and_discrepancy_follow_marx_et_al():
    reference = np.array([0, 1, 1, 0])
    members = np.array([[0, 1, 1, 0],    # the reference itself
                        [1, 1, 1, 0],    # differs on row 0
                        [0, 0, 1, 1]])   # differs on rows 1 and 3
    assert R.ambiguity(members, reference) == pytest.approx(3 / 4)
    assert R.discrepancy(members, reference) == pytest.approx(2 / 4)
    assert R.ambiguity(members[:1], reference) == 0.0
    assert R.ambiguity(np.empty((0, 4), dtype=int), reference) == 0.0


def test_probability_spread_is_the_widest_class_range_per_row():
    probas = np.array([[[0.9, 0.1], [0.5, 0.5], [0.2, 0.8]],
                       [[0.7, 0.3], [0.5, 0.5], [0.6, 0.4]]])
    assert R.probability_spread(probas) == pytest.approx([0.2, 0.0, 0.4])
    three = np.array([[[0.6, 0.3, 0.1]], [[0.5, 0.2, 0.3]]])
    assert R.probability_spread(three) == pytest.approx([0.2])


def test_error_is_defined_for_every_metric_the_engine_supports():
    # scores whose best value is 1: error = 1 - score
    for m in ["roc_auc", "accuracy", "balanced_accuracy", "f1", "f1_macro", "mcc", "r2"]:
        assert R.error_from_score(m, 0.9) == pytest.approx(0.1)
    assert R.error_from_score("mcc", -0.2) == pytest.approx(1.2)
    assert R.error_from_score("r2", -0.5) == pytest.approx(1.5)
    # losses are negated inside the search: error = the loss
    for m in ["log_loss", "rmse", "mae"]:
        assert R.error_from_score(m, -0.35) == pytest.approx(0.35)
        assert R.score_from_error(m, 0.35) == pytest.approx(0.35) and R.display_score(m, -0.35) == 0.35
    assert R.score_from_error("roc_auc", 0.105) == pytest.approx(0.895)
    for m in LABEL_METRICS | PROBA_METRICS | REGRESSION_METRICS:  # no metric left without a definition
        assert np.isfinite(R.error_from_score(m, -0.5))
    with pytest.raises(ValueError):
        R.error_from_score("brier", 0.1)


def test_describe_configurations():
    assert R.describe({}, "portfolio") == "library defaults"
    assert R.describe({"bases": [3, 1, 4]}, "stack") == "level-2 model on 3 models"
    assert R.describe({"C": 0.123456, "penalty": "l2"}, "tpe") == "C=0.123, penalty=l2"
    assert R.describe({"a": 1, "b": 2, "c": 3, "d": 4}, "tpe") == "a=1, b=2, c=3, …"

# ----------------------------------------------------------------------------- reports on hand-made searches


def search(task, metric, cands, classes=(0, 1), target_std=None):
    """A finished search as rashomon_report reads it. cands: (model, score, oof or None) or dicts with more."""
    recs = []
    for i, c in enumerate(cands):
        c = c if isinstance(c, dict) else dict(zip(["model", "score", "oof"], c))
        recs.append(TrialRecord(number=c.get("number", i), model=c["model"], params=c.get("params", {}),
                                score=c["score"], fit_seconds=c.get("fit", 1.0), size_bytes=1, latency_ms=1.0,
                                feasible=c.get("feasible", True), source=c.get("source", "tpe"), oof=c.get("oof")))
    base = [r for r in recs if r.source != "stack"]
    stacks = [r for r in recs if r.source == "stack"]
    weights = [c.get("weight", 0.0) if isinstance(c, dict) else 0.0 for c in cands]
    ens = [(w, r) for w, r in zip(weights, recs) if w > 0] or [(1.0, recs[0])]
    obj = SimpleNamespace(task=task, metric=metric, records_=base, stack_records_=stacks, ensemble_=ens)
    if task != "regression":
        obj.classes_ = np.array(classes)
    if target_std is not None:
        obj.target_std_ = target_std
    return obj


def probas(p1):
    p1 = np.asarray(p1, dtype=float)
    return np.column_stack([1 - p1, p1])


def tol(report, eps):
    return next(t for t in report["tolerances"] if t["eps"] == eps)


def test_report_binary_roc_auc_threshold_members_and_disagreement():
    best = probas([0.9, 0.2, 0.7, 0.1])
    near = probas([0.6, 0.4, 0.3, 0.1])   # predicts another class on row 2 (0.3 < 0.5): one row of four
    clf = search("classification", "roc_auc", [
        dict(model="lightgbm", score=0.900, oof=best, fit=10.0, weight=0.6),
        dict(model="logreg", score=0.897, oof=near, fit=0.5, weight=0.4),     # error 0.103: within 5%, not 1%
        dict(model="knn", score=0.80, oof=None)], classes=["no", "yes"])
    rep = R.rashomon_report(clf)
    json.dumps(rep, allow_nan=False)  # plain JSON
    assert rep["metric"] == "roc_auc" and rep["higher_is_better"] and rep["error"] == "1 - score"
    assert rep["candidates"] == 3 and rep["classes"] == ["no", "yes"]
    assert [t["eps"] for t in rep["tolerances"]] == [0.01, 0.02, 0.05, 0.10]
    one = tol(rep, 0.01)
    assert one["set_size"] == 1 and one["disagreement"] is None and one["fastest"] is None
    five = tol(rep, 0.05)
    th = five["threshold"]
    assert th["best_score"] == pytest.approx(0.9) and th["score"] == pytest.approx(0.895)
    assert th["error"] == pytest.approx(0.105) and th["direction"] == "at least"
    assert five["set_size"] == 2 and five["members_with_predictions"] == 2 and five["families"] == 2
    m = five["members"]
    assert [x["family"] for x in m] == ["lightgbm", "logreg"] and m[0]["is_best"] and not m[1]["is_best"]
    assert m[1]["gap_pct"] == pytest.approx(3.0) and m[1]["score"] == pytest.approx(0.897)
    assert m[0]["ensemble_weight"] == pytest.approx(0.6) and m[1]["is_simple"] and not m[0]["is_simple"]
    assert five["fastest"]["family"] == "logreg" and five["simplest"]["family"] == "logreg"
    d = five["disagreement"]
    assert d["ambiguity"] == pytest.approx(0.25) and d["discrepancy"] == pytest.approx(0.25)
    assert d["most_different"]["family"] == "logreg"
    spread = [0.3, 0.2, 0.4, 0.0]
    assert d["spread_median"] == pytest.approx(np.median(spread))
    assert d["spread_p90"] == pytest.approx(np.quantile(spread, 0.9))
    rows = d["rows"]
    assert [r["row"] for r in rows] == [2, 0, 1]  # widest first; a row where all agree exactly is not listed
    assert rows[0]["low"] == pytest.approx(0.3) and rows[0]["high"] == pytest.approx(0.7)
    assert rows[0]["best_class"] == "yes" and rows[0]["other_class"] == "no" and rows[0]["other_family"] == "logreg"
    assert rows[0]["best_probability"] == pytest.approx(0.7) and rows[0]["other_probability"] == pytest.approx(0.3)
    assert R.rashomon_report(clf, top_rows=1)["tolerances"][2]["disagreement"]["rows"][0]["row"] == 2


def test_report_multiclass_log_loss_is_a_loss():
    a = np.array([[0.7, 0.2, 0.1], [0.1, 0.8, 0.1], [0.2, 0.2, 0.6]])
    b = np.array([[0.4, 0.5, 0.1], [0.1, 0.8, 0.1], [0.2, 0.2, 0.6]])
    clf = search("classification", "log_loss", [("xgboost", -0.40, a), ("mlp", -0.41, b), ("svm", -0.50, b)],
                 classes=["a", "b", "c"])
    rep = R.rashomon_report(clf, eps=0.05)
    assert rep["higher_is_better"] is False and rep["error"] == "the loss itself"
    five = rep["tolerances"][0]
    assert five["threshold"]["score"] == pytest.approx(0.42) and five["threshold"]["direction"] == "at most"
    assert [x["family"] for x in five["members"]] == ["xgboost", "mlp"]   # 0.50 > 1.05 * 0.40
    assert five["members"][0]["score"] == pytest.approx(0.40) and five["members"][1]["gap_pct"] == pytest.approx(2.5)
    d = five["disagreement"]
    assert d["ambiguity"] == pytest.approx(1 / 3) and d["rows"][0]["row"] == 0
    assert d["rows"][0]["class"] in ("a", "b") and d["rows"][0]["high"] - d["rows"][0]["low"] == pytest.approx(0.3)
    assert d["rows"][0]["best_class"] == "a" and d["rows"][0]["other_class"] == "b"


@pytest.mark.parametrize("metric,scores,threshold,direction", [
    ("accuracy", [0.80, 0.79, 0.70], 0.79, "at least"),          # error 0.2 -> 0.21
    ("balanced_accuracy", [0.80, 0.79, 0.70], 0.79, "at least"),
    ("f1", [0.80, 0.79, 0.70], 0.79, "at least"),
    ("f1_macro", [0.80, 0.79, 0.70], 0.79, "at least"),
    ("mcc", [0.60, 0.585, 0.40], 0.58, "at least"),              # error 0.4 -> 0.42
    ("roc_auc", [0.80, 0.79, 0.70], 0.79, "at least"),
    ("log_loss", [-0.40, -0.41, -0.50], 0.42, "at most"),
])
def test_every_classification_metric_direction(metric, scores, threshold, direction):
    oof = probas([0.8, 0.3])
    clf = search("classification", metric, [("lightgbm", s, oof) for s in scores])
    five = R.rashomon_report(clf, eps=0.05)["tolerances"][0]
    assert five["set_size"] == 2 and five["threshold"]["direction"] == direction
    assert five["threshold"]["score"] == pytest.approx(threshold)


@pytest.mark.parametrize("metric,scores,threshold,direction", [
    ("rmse", [-10.0, -10.4, -12.0], 10.5, "at most"),
    ("mae", [-10.0, -10.4, -12.0], 10.5, "at most"),
    ("r2", [0.80, 0.79, 0.70], 0.79, "at least"),
])
def test_every_regression_metric_direction(metric, scores, threshold, direction):
    clf = search("regression", metric, [("ridge", s, np.array([[1.0], [2.0]])) for s in scores])
    five = R.rashomon_report(clf, eps=0.05)["tolerances"][0]
    assert five["set_size"] == 2 and five["threshold"]["direction"] == direction
    assert five["threshold"]["score"] == pytest.approx(threshold)
    assert "classes" not in R.rashomon_report(clf)


def test_report_regression_ranges_in_target_units_and_standard_deviations():
    best = np.array([[10.0], [20.0], [30.0]])
    other = np.array([[12.0], [20.0], [25.0]])
    clf = search("regression", "rmse", [dict(model="lightgbm", score=-5.0, oof=best, fit=4.0),
                                        dict(model="ridge", score=-5.1, oof=other, fit=0.1)], target_std=10.0)
    five = R.rashomon_report(clf, eps=0.05)["tolerances"][0]
    d = five["disagreement"]
    assert d["range_median"] == pytest.approx(2.0) and d["range_p90"] == pytest.approx(np.quantile([2, 0, 5], 0.9))
    assert d["target_std"] == 10.0 and d["range_median_sd"] == pytest.approx(0.2)
    assert [r["row"] for r in d["rows"]] == [2, 0]
    r0 = d["rows"][0]
    assert (r0["low"], r0["high"], r0["best_prediction"], r0["other_prediction"]) == (25.0, 30.0, 30.0, 25.0)
    assert r0["range_sd"] == pytest.approx(0.5) and r0["other_family"] == "ridge"
    assert five["simplest"]["family"] == "ridge" and five["fastest"]["family"] == "ridge"
    # a model fitted before target_std_ existed: ranges in the target's units only
    del clf.target_std_
    d = R.rashomon_report(clf, eps=0.05)["tolerances"][0]["disagreement"]
    assert d["target_std"] is None and d["range_median_sd"] is None and d["rows"][0]["range_sd"] is None


def test_one_candidate():
    clf = search("classification", "roc_auc", [("lightgbm", 0.9, probas([0.9, 0.1]))])
    rep = R.rashomon_report(clf)
    for t in rep["tolerances"]:
        assert t["set_size"] == 1 and t["candidates"] == 1 and t["members_with_predictions"] == 1
        assert t["fastest"] is None and t["simplest"] is None and t["disagreement"] is None
        assert t["members"][0]["is_best"] and t["members"][0]["gap_pct"] == 0
    frame = R.rashomon_frame(clf, 0.10)
    assert len(frame) == 1 and list(frame.columns) == R.MEMBER_COLUMNS


def test_best_error_zero_admits_only_equally_perfect_candidates():
    oof = probas([1.0, 0.0])
    clf = search("classification", "accuracy", [("lightgbm", 1.0, oof), ("logreg", 1.0, oof),
                                                ("knn", 0.999999, oof)])
    rep = R.rashomon_report(clf)
    for t in rep["tolerances"]:
        assert t["set_size"] == 2 and t["threshold"]["score"] == pytest.approx(1.0)
        assert [m["gap_pct"] for m in t["members"]] == [0.0, 0.0]
        assert t["disagreement"]["ambiguity"] == 0.0 and t["disagreement"]["rows"] == []


def test_members_without_kept_predictions_and_infeasible_candidates():
    clf = search("classification", "roc_auc", [
        dict(model="lightgbm", score=0.90, oof=probas([0.9, 0.2])),
        dict(model="catboost", score=0.899, oof=None),             # a member, its predictions were not kept
        dict(model="logreg", score=0.898, oof=probas([0.4, 0.2])),
        dict(model="xgboost", score=0.95, oof=probas([0.9, 0.1]), feasible=False)])  # breaks a limit: left out
    rep = R.rashomon_report(clf, eps=0.05)
    assert rep["candidates"] == 3 and rep["infeasible"] == 1
    five = rep["tolerances"][0]
    assert five["set_size"] == 3 and five["members_with_predictions"] == 2
    assert [m["has_predictions"] for m in five["members"]] == [True, False, True]
    assert five["members"][0]["family"] == "lightgbm"            # the best feasible candidate
    assert five["disagreement"]["ambiguity"] == pytest.approx(0.5)  # over the two with predictions: a lower bound
    # only the best kept its predictions: nothing to compare
    clf2 = search("classification", "roc_auc", [("lightgbm", 0.90, probas([0.9, 0.2])), ("catboost", 0.899, None)])
    t = R.rashomon_report(clf2, eps=0.05)["tolerances"][0]
    assert t["set_size"] == 2 and t["members_with_predictions"] == 1 and t["disagreement"] is None


def test_fastest_skips_stackers_and_must_be_faster_than_the_best():
    oof = probas([0.9, 0.2])
    rows = R.rashomon_report(search("classification", "roc_auc", [
        dict(model="logreg", score=0.90, oof=oof, fit=0.2),
        dict(model="lightgbm", score=0.899, oof=oof, fit=5.0)]), eps=0.05)["tolerances"][0]
    assert rows["fastest"] is None and rows["simplest"] is None  # the best is the fastest and the simple one
    both = R.rashomon_report(search("classification", "roc_auc", [
        dict(model="logreg", score=0.90, oof=oof, fit=2.0), dict(model="knn", score=0.899, oof=oof, fit=0.1)]),
        eps=0.05)["tolerances"][0]
    assert both["simplest"] is None and both["fastest"]["family"] == "knn"  # no simpler one than a simple best
    st = R.rashomon_report(search("classification", "roc_auc", [
        dict(model="stack_logreg", score=0.90, oof=oof, fit=0.1, source="stack", params={"bases": [1, 2]}),
        dict(model="lightgbm", score=0.899, oof=oof, fit=5.0),
        dict(model="stack_lgbm", score=0.899, oof=oof, fit=0.05, source="stack", params={"bases": [1, 2]})]),
        eps=0.05)["tolerances"][0]
    assert st["fastest"]["family"] == "lightgbm"   # a stacker's own fit time leaves out its bases
    assert st["members"][0]["config"] == "level-2 model on 2 models"


def test_a_stacked_member_names_the_trials_it_reads():
    oof = probas([0.9, 0.2])
    t = R.rashomon_report(search("classification", "roc_auc", [
        dict(number=4, model="lightgbm", score=0.899, oof=oof),
        dict(number=7, model="logreg", score=0.80, oof=None),         # read by the stack, not in the set
        dict(number=-1, model="stack_logreg", score=0.90, oof=oof, source="stack", params={"bases": [4, 7, 99]})]),
        eps=0.05)["tolerances"][0]
    by = {m["trial"]: m for m in t["members"]}
    assert by[-1]["reads"] == [dict(trial=4, family="lightgbm"), dict(trial=7, family="logreg")]  # 99: not a trial
    assert by[4]["reads"] == []


def test_bad_tolerance_and_unfitted_search():
    clf = search("classification", "roc_auc", [("lightgbm", 0.9, probas([0.9, 0.1]))])
    for bad in (-0.1, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            R.rashomon_report(clf, eps=bad)
    with pytest.raises(AttributeError):
        AutoMLClassifier().rashomon_set()
    with pytest.raises(AttributeError):
        AutoMLRegressor().rashomon_report()

# ----------------------------------------------------------------------------- real searches


def _state(est) -> str:
    """Everything a report could change: the candidates (predictions included), the ensemble and the attributes."""
    recs = [(r.number, r.model, r.params, r.score, r.fit_seconds, r.feasible, r.source, r.oof)
            for r in est.records_ + est.stack_records_]
    return joblib.hash((sorted(vars(est)), recs, [(w, r.number) for w, r in est.ensemble_], est.threshold_,
                        est.ensemble_oof_score_))


def _check(est, X, n_rows, task):
    before, pred = _state(est), est.predict(X)
    frame = est.rashomon_set()
    rep = est.rashomon_report(top_rows=5)
    json.dumps(rep, allow_nan=False)
    assert _state(est) == before and np.array_equal(est.predict(X), pred)  # read-only
    assert list(frame.columns) == R.MEMBER_COLUMNS and frame.is_best.iloc[0] and frame.is_best.sum() == 1
    assert frame.error.is_monotonic_increasing and (frame.gap_pct <= 5 + 1e-9).all()
    lb = est.leaderboard_
    assert rep["candidates"] == int(lb.feasible.sum()) and rep["task"] == task
    best = frame.iloc[0]
    assert best.score == pytest.approx(R.display_score(est.metric, lb[lb.feasible].score.max()))
    sizes = [t["set_size"] for t in rep["tolerances"]]
    assert sizes == sorted(sizes) and sizes[2] == len(frame)  # nested sets; the 5% set is rashomon_set()
    for t in rep["tolerances"]:
        assert t["members_with_predictions"] <= t["set_size"] <= t["candidates"]
        d = t["disagreement"]
        if d is not None:
            assert len(d["rows"]) <= 5 and all(0 <= r["row"] < n_rows for r in d["rows"])
    return rep


def test_binary_search():
    from sklearn.datasets import load_breast_cancer
    X, y = load_breast_cancer(return_X_y=True, as_frame=True)
    X, y = X.iloc[:240, :8], y.iloc[:240]
    clf = AutoMLClassifier(time_budget=6, models=["logreg", "knn"], n_parallel=1, random_state=0).fit(X, y)
    rep = _check(clf, X, len(X), "classification")
    assert rep["classes"] == [0, 1]


def test_multiclass_search():
    from sklearn.datasets import load_iris
    X, y = load_iris(return_X_y=True, as_frame=True)
    y = y.map({0: "setosa", 1: "versicolor", 2: "virginica"})
    clf = AutoMLClassifier(time_budget=6, metric="log_loss", models=["logreg", "knn"], n_parallel=1,
                           random_state=0).fit(X, y)
    rep = _check(clf, X, len(X), "classification")
    assert rep["classes"] == ["setosa", "versicolor", "virginica"] and not rep["higher_is_better"]
    for t in rep["tolerances"]:
        for r in (t["disagreement"] or {}).get("rows", []):
            assert r["class"] in rep["classes"] and r["best_class"] in rep["classes"]


def test_regression_search():
    from sklearn.datasets import load_diabetes
    X, y = load_diabetes(return_X_y=True, as_frame=True)
    X, y = X.iloc[:240], y.iloc[:240]
    reg = AutoMLRegressor(time_budget=6, models=["ridge", "knn"], n_parallel=1, random_state=0).fit(X, y)
    assert reg.target_std_ == pytest.approx(float(np.std(y)))
    rep = _check(reg, X, len(X), "regression")
    for t in rep["tolerances"]:
        if t["disagreement"] is not None:
            assert t["disagreement"]["target_std"] == pytest.approx(float(np.std(y)))


def test_search_with_few_kept_predictions():
    rng = np.random.RandomState(0)
    X = pd.DataFrame(rng.randn(200, 4), columns=list("abcd"))
    y = (X.a + 0.5 * rng.randn(200) > 0).astype(int)
    clf = AutoMLClassifier(time_budget=6, models=["logreg"], top_k=2, stacking=False, n_parallel=1,
                           random_state=0).fit(X, y)
    rep = clf.rashomon_report(eps=0.5)
    t = rep["tolerances"][0]
    assert t["members_with_predictions"] <= 2 and t["set_size"] >= t["members_with_predictions"]
    assert clf.rashomon_set(0.5).has_predictions.sum() == t["members_with_predictions"]
