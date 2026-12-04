"""benchmarks/rashomon.py: Rashomon-set membership and multiplicity measures on small cases checked by hand."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).parents[1]


def _rashomon():
    spec = importlib.util.spec_from_file_location("rashomon", ROOT / "benchmarks" / "rashomon.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


R = _rashomon()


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


def test_error_of_turns_scores_into_lower_is_better_errors():
    assert R.error_of("roc_auc", 0.9) == pytest.approx(0.1)
    assert R.error_of("log_loss", 0.35) == 0.35


def _records(system_scores, metric="roc_auc", seconds=None):
    rows = []
    for system, scores in system_scores.items():
        for fold, s in enumerate(scores):
            rows.append(dict(system=system, task=1, fold=fold, dataset="toy", metric=metric, score=s, constant=0.5,
                             seconds=(seconds or {}).get(system, 10.0)))
    return pd.DataFrame(rows)


def test_systems_table_sets_failures_and_cheap_members():
    df = _records({"autogluon": [0.90, 0.92, 0.91],        # error 0.09 (best)
                   "catboost": [0.905, 0.91, 0.91],        # error 0.0917 <= 1.05 * 0.09 = 0.0945
                   "tabpfn": [0.80, 0.80, 0.80],           # error 0.20
                   "flaml": [None, 0.90, 0.90]},           # failed fold scored as the constant 0.5: error 0.233
                  seconds={"autogluon": 300.0, "catboost": 20.0, "tabpfn": 5.0, "flaml": 300.0})
    t = R.systems_table(df, "toy").set_index("tolerance")
    row = t.loc["0.05"]
    assert row.best == "autogluon" and row.best_error == pytest.approx(0.09)
    assert row.members == "autogluon catboost" and row.set_size == 2
    assert bool(row.has_untuned_default) and bool(row.has_single_model) and not bool(row.has_foundation_model)
    assert row.cheap_members == "catboost"  # 20 s <= 10% of 300 s
    assert t.loc["0.01"].members == "autogluon"  # 0.0917 > 1.01 * 0.09
    assert set(t.index) == {"0.01", "0.02", "0.05", "0.1", "1se"}


def _candidate(model, score, oof, weight=0.0, source="search", fit=1.0):
    return dict(trial=0, source=source, model=model, params={"a": 1}, score=score, fit_seconds=fit, size_bytes=1,
                latency_ms=1.0, feasible=True, ensemble_weight=weight, oof=oof)


def test_summarise_run_counts_members_and_marks_missing_predictions():
    y = np.array([0, 1] * 10)
    good = np.column_stack([1 - (0.2 + 0.6 * y), 0.2 + 0.6 * y])  # ranks every row correctly: AUC 1
    flip = good.copy()
    flip[[0, 1]] = flip[[1, 0]]  # two rows swapped
    cands = [_candidate("lightgbm", 0.99, good, weight=0.7, fit=10.0),
             _candidate("logreg", 0.985, flip, weight=0.3, fit=0.5),
             _candidate("knn", 0.80, None)]                    # score kept, predictions dropped
    rec = dict(task=7, dataset="toy", n_train=20, n_classes=2, metric="roc_auc", y=y, classes=[0, 1],
               candidates=cands, failed_trials=0, ensemble_oof_score=0.99, test={"roc_auc": 0.95})
    rows, cand_rows = R.summarise_run(rec)
    by = {r["tolerance"]: r for r in rows}
    five = by["0.05"]  # errors 0.01, 0.015, 0.2: 1.05 * 0.01 leaves only the best
    assert five["set_size"] == 1 and five["ambiguity"] == 0.0 and five["ensemble_weight_in_set"] == pytest.approx(0.7)
    ten = by["0.1"]
    assert ten["set_size"] == 1
    assert len(cand_rows) == 3 and cand_rows[2]["predictions_kept"] is False
    assert all(np.isnan(cand_rows[2][f"fold_error_{k}"]) for k in range(5))
    assert five["candidates"] == 3 and five["candidates_kept"] == 2
    # logreg 3% behind the best is in the 5% set: the simple family, its fit time and the swapped rows count
    closer = {**rec, "candidates": [cands[0], {**cands[1], "score": 0.9897}, cands[2]]}
    rows_wide = [r for r in R.summarise_run(closer)[0] if r["tolerance"] == "0.05"][0]
    assert rows_wide["set_size"] == 2 and rows_wide["has_simple"] and rows_wide["families"] == 2
    assert rows_wide["fastest_fit_rel"] == pytest.approx(0.05)
    assert rows_wide["ambiguity"] == pytest.approx(2 / 20) and rows_wide["discrepancy"] == pytest.approx(2 / 20)
    assert rows_wide["ensemble_weight_in_set"] == pytest.approx(1.0)
    # a stacker as the best: it is a member and a family, but fit times compare base candidates only
    stack = _candidate("stack_logreg", 0.9901, good, source="stack", fit=0.1)  # error 0.0099
    with_stack = {**closer, "candidates": closer["candidates"] + [stack]}
    rows_stack = {r["tolerance"]: r for r in R.summarise_run(with_stack)[0]}
    assert rows_stack["0.05"]["best_model"] == "stack" and rows_stack["0.05"]["set_size"] == 3
    assert rows_stack["0.05"]["fastest_fit_rel"] == pytest.approx(0.05)
    assert np.isnan(rows_stack["0.01"]["fastest_fit_rel"])  # 1.01 * 0.0099 < 0.01: the best base model is out
    with pytest.raises(RuntimeError):
        R.summarise_run({**rec, "candidates": [{**cands[0], "oof": None}, cands[1]]})


def test_search_tasks_are_every_third_small_task():
    t = R.search_tasks()
    assert len(t) == 13 and (t.n_train <= 10_000).all() and t.n_train.is_monotonic_increasing
    assert t.dataset.iloc[0] == "micro-mass"


def test_engine_folds_are_the_folds_of_the_out_of_fold_predictions():
    from sklearn.datasets import load_breast_cancer
    from automl_v2 import AutoMLClassifier
    X, y = load_breast_cancer(return_X_y=True, as_frame=True)
    X, y = X.iloc[:200], y.iloc[:200]
    clf = AutoMLClassifier(time_budget=10, models=["logreg"], stacking=False, random_state=0).fit(X, y)
    rec = next(r for r in clf.records_ if r.oof is not None)
    Xi = clf._to_frame(X, None)[0]
    folds = R.engine_folds(y.to_numpy())
    assert len(folds) == len(rec.bagged.models) == 5
    for model, (_, va) in zip(rec.bagged.models, folds):
        assert np.allclose(model.predict_proba(Xi.iloc[va]), rec.oof[va])
    errs = R.fold_errors("roc_auc", clf.label_encoder_.transform(y), rec.oof, folds)
    assert errs.shape == (5,) and np.all((errs >= 0) & (errs <= 1))
