"""The stack candidates are validated without label leakage, and never at the cost of the time budget.

A level-2 model that is scored on a fold must not have been trained on base predictions that were themselves
produced with that fold's labels: its out-of-fold score competes with the single models' in ensemble selection.
"""
import warnings

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from automl_v2 import AutoMLClassifier, AutoMLRegressor
from automl_v2.spaces import ModelSpec

warnings.filterwarnings("ignore")

BASES = {"classification": [("lightgbm", {}), ("logreg", {})], "regression": [("lightgbm", {}), ("ridge", {})]}


def _data(task, n=240, seed=0):
    """A target the boosted trees learn and the linear model does not, so the two bases never swap rank."""
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.normal(size=(n, 4)), columns=list("abcd"))
    signal = X.a * X.b + 0.1 * rng.normal(size=n)
    return X, (signal > 0).astype(int).to_numpy() if task == "classification" else signal.to_numpy() * 3


def _stacked(task, X, y, folds=None, n_folds=3, bases=None, **options):
    """Fixed folds and base configurations, then the search's own stacking step with no time limit."""
    cls = AutoMLClassifier if task == "classification" else AutoMLRegressor
    automl = cls(**{**dict(n_folds=n_folds, random_state=0, n_jobs=1), **options})
    Xi, yi, own_folds = automl._prepare(X, y, None)
    folds = own_folds if folds is None else folds
    automl.stack_records_ = []
    automl.end_ = automl.hard_deadline_ = float("inf")
    for number, (name, params) in enumerate(bases or BASES[task]):
        automl.records_.append(automl._evaluate(name, params, Xi, yi, folds, number, "test"))
    automl._stack(Xi, yi, folds)
    return automl, folds, yi


def _changed_labels(task, y, rows):
    """Other labels on every fourth of ``rows``: enough to move every model trained on them, and few enough
    that the trees stay ahead of the linear model (the stack's inputs keep their order)."""
    y, rows = np.array(y, copy=True), rows[::4]
    y[rows] = 1 - y[rows] if task == "classification" else y[rows] + 2.0
    return y


@pytest.mark.parametrize("task", ["classification", "regression"])
@pytest.mark.parametrize("n_folds", [3, 2])
def test_stack_predictions_on_a_fold_do_not_depend_on_its_labels(task, n_folds):
    X, y = _data(task)
    a, folds, _ = _stacked(task, X, y, n_folds=n_folds)
    va = folds[0][1]
    b, _, _ = _stacked(task, X, _changed_labels(task, y, va), folds=folds, n_folds=n_folds)

    for ra, rb in zip(a.records_, b.records_):  # the bases were always clean: fold 0's model never saw `va`
        np.testing.assert_allclose(ra.oof[va], rb.oof[va], rtol=0, atol=1e-12)
    linear = "stack_logreg" if task == "classification" else "stack_ridge"
    assert [r.model for r in a.stack_records_] == [r.model for r in b.stack_records_] == [linear, "stack_lgbm"]
    for ra, rb in zip(a.stack_records_, b.stack_records_):
        assert ra.params == rb.params == {"bases": [0, 1]}  # same bases in the same order
        np.testing.assert_allclose(ra.oof[va], rb.oof[va], rtol=0, atol=1e-12, err_msg=ra.model)
        other = np.setdiff1d(np.arange(len(y)), va)
        assert not np.allclose(ra.oof[other], rb.oof[other])  # the labels do matter where they may


def test_nested_fits_never_train_on_the_fold_they_serve_or_the_rows_they_predict():
    from automl_v2.search import nested_fits
    rng = np.random.default_rng(0)
    for k, expected in [(2, 4), (3, 3), (5, 10)]:
        parts = np.array_split(rng.permutation(61), k)
        folds = [(np.sort(np.concatenate(parts[:i] + parts[i + 1:])), np.sort(parts[i])) for i in range(k)]
        fits = nested_fits(folds)
        assert len(fits) == expected  # K(K-1)/2: one model serves two outer folds (two folds: quarters)
        served = {i: [] for i in range(k)}
        for train, predict in fits:
            for outer, rows in predict:
                assert not np.intersect1d(train, folds[outer][1]).size  # no label of the outer validation fold
                assert not np.intersect1d(train, rows).size             # out-of-fold for the level-2 training rows
                served[outer].append(rows)
        for i, (tr, _) in enumerate(folds):  # every level-2 training row gets exactly one prediction
            assert np.array_equal(np.sort(np.concatenate(served[i])), tr)


def test_the_stack_that_ships_is_fitted_on_all_rows_and_survives_saving(tmp_path):
    X, y = _data("classification")
    automl, folds, yi = _stacked("classification", X, y)
    rec = automl.stack_records_[-1]
    assert rec.model == "stack_lgbm" and rec.source == "stack" and rec.number < 0
    assert len(rec.bagged.l2_models) == len(folds) and len(rec.bagged.bases) == 2
    assert rec.size_bytes > 0 and rec.latency_ms > 0 and rec.feasible
    assert rec.oof.shape == (len(y), 2) and np.allclose(rec.oof.sum(axis=1), 1)
    automl.ensemble_ = [(1.0, rec)]
    automl._set_predictor(yi)
    loaded = joblib.load(automl.save(tmp_path / "stack.joblib"))
    assert np.allclose(loaded.predict_proba(X), automl.predict_proba(X))
    assert (loaded.predict(X) == y).mean() > 0.9  # it has seen every row, unlike the models behind `rec.oof`
    again, _, _ = _stacked("classification", X, y)  # same seed, same candidates
    assert all(np.array_equal(p.oof, q.oof) for p, q in zip(automl.stack_records_, again.stack_records_))


def test_models_argument_still_limits_the_stackers_and_callback_sees_them():
    X, y = _data("classification")
    seen = []
    automl, _, _ = _stacked("classification", X, y, bases=[("logreg", {}), ("logreg", {"C": 0.01})],
                            models=["logreg"], callback=seen.append)
    assert [r.model for r in automl.stack_records_] == ["stack_logreg"] and seen == automl.stack_records_


def test_bases_refitted_in_parallel_give_the_same_candidate():
    X, y = _data("classification")
    two = dict(bases=[("logreg", {}), ("logreg", {"C": 0.01})], models=["logreg"])
    one_by_one, _, _ = _stacked("classification", X, y, **two)
    together, _, _ = _stacked("classification", X, y, n_jobs=4, n_parallel=2, **two)
    assert (one_by_one.parallel_, together.parallel_) == (1, 2) and len(together.stack_records_) == 1
    assert np.allclose(one_by_one.stack_records_[0].oof, together.stack_records_[0].oof, atol=1e-6)


class Clock:
    """Time that only passes when a ``Ticking`` model is fitted (one second per fit)."""
    t = 0.0

    def __call__(self):
        return self.t


CLOCK = Clock()


class Ticking(LogisticRegression):
    def fit(self, X, y, sample_weight=None):
        CLOCK.t += 1.0
        return super().fit(X, y, sample_weight)


def _timed(n_bases, estimate, hard_deadline, end, stackers=True):
    """Stacking over ``n_bases`` trials that took 3 s each (3 folds), told they took ``estimate`` seconds."""
    CLOCK.t = 0.0
    X, y = _data("classification")
    automl = AutoMLClassifier(n_folds=3, random_state=0, n_jobs=1, models=["logreg"], clock=CLOCK)
    Xi, yi, folds = automl._prepare(X, y, None)
    automl.registry_["ticking"] = ModelSpec("ticking", "dense", lambda p, ctx: Ticking(C=p["C"]), lambda t: {})
    automl.stack_records_ = []
    for number in range(n_bases):
        automl.records_.append(automl._evaluate("ticking", {"C": 10.0 ** -number}, Xi, yi, folds, number, "test"))
        assert automl.records_[-1].fit_seconds == 3.0
        automl.records_[-1].fit_seconds = estimate
    if not stackers:
        del automl.registry_["logreg"]  # as with models=["svm"]: no family a level-2 model may be built from
    start = CLOCK.t
    automl.hard_deadline_, automl.end_ = start + hard_deadline, start + end
    automl._stack(Xi, yi, folds)
    return automl, CLOCK.t - start


def test_enough_budget_stacks_every_base():
    automl, spent = _timed(n_bases=3, estimate=3.0, hard_deadline=57.0, end=60.0)
    assert [sorted(r.params["bases"]) for r in automl.stack_records_] == [[0, 1, 2]]
    assert spent == 9.0  # three refits per base at three folds, not six: one model serves two outer folds


def test_no_base_is_refitted_when_no_stacker_is_allowed():
    automl, spent = _timed(n_bases=3, estimate=3.0, hard_deadline=57.0, end=60.0, stackers=False)
    assert automl.stack_records_ == [] and spent == 0.0


def test_a_smaller_budget_stacks_fewer_bases():
    automl, spent = _timed(n_bases=3, estimate=3.0, hard_deadline=13.3, end=14.0)
    assert [len(r.params["bases"]) for r in automl.stack_records_] == [2]  # the two best; the third cannot finish
    assert spent == 6.0


def test_a_tight_budget_gives_no_stack_candidate_and_no_overrun():
    automl, spent = _timed(n_bases=3, estimate=3.0, hard_deadline=3.8, end=4.0)
    assert automl.stack_records_ == [] and spent == 0.0  # nothing is started that cannot finish


def test_refits_slower_than_estimated_are_stopped_at_the_deadline():
    # Told 0.3 s per trial, all four bases are planned; they really take 3 s each and the budget ends at 8.5 s.
    automl, spent = _timed(n_bases=4, estimate=0.3, hard_deadline=7.5, end=8.5)
    assert automl.stack_records_ == []  # out of time: no candidate, rather than a leaky or a late one
    assert spent <= 8.5


class Ticker:
    """A clock that moves a fixed step every time it is read, so a whole search takes the same course on any machine."""

    def __init__(self, step):
        self.t, self.step = 0.0, step

    def __call__(self):
        self.t += self.step
        return self.t


def test_fit_still_builds_a_stack_within_its_budget(monkeypatch):
    # The search keeps time for ensemble selection from how long scoring took in real seconds, which mean nothing to
    # this clock: counted as free here, so the search takes the same course on a slow and on a fast machine.
    monkeypatch.setattr(AutoMLClassifier, "_score_seconds", lambda self: 0.0)
    X, y = _data("classification")
    automl = AutoMLClassifier(time_budget=20, n_folds=3, models=["logreg"], random_state=0, clock=Ticker(0.05))
    automl.fit(X, y)
    assert [r.model for r in automl.stack_records_] == ["stack_logreg"]
    assert len(automl.stack_records_[0].params["bases"]) >= 2
    assert automl.fit_seconds_ <= 20  # everything, with a clock that charges for each time it is read
    assert "stack_logreg" in set(automl.leaderboard_.model) and automl.predict_proba(X).shape == (len(y), 2)
