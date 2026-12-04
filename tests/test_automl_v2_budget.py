"""The time budget covers the whole fit (issue #165): per-trial limits, cheap configurations first, the end game.

Time is never measured here: every test that involves it runs on a clock the test moves itself (a fit "takes" as
many seconds as the test says), so the outcome is the same on any machine.
"""
import pickle
import warnings

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

import automl_v2.search as search_mod
from automl_v2 import AutoMLClassifier
from automl_v2.budget import (AFTER_TRIALS_SHARE, MIN_TRIAL_SHARE, ORDER_SHARE, SLACK, TARGET_CANDIDATES, TrialGuard,
                              TrialTooSlow, order_by_cost, prior_seconds, trial_limit)
from automl_v2.spaces import ModelSpec, default_registry

warnings.filterwarnings("ignore")


class Clock:
    """Time moves only when a test (or a model below) moves it."""

    def __init__(self, t=0.0, step=0.0):
        self.t, self.step = t, step

    def __call__(self):
        self.t += self.step
        return self.t


def _data(n=120, seed=0):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.normal(size=(n, 3)), columns=list("abc"))
    return X, (X.a + 0.3 * rng.normal(size=n) > 0).astype(int).to_numpy()


# ----------------------------------------------------------------------------- the per-trial limit
def test_trial_limit_shares_the_time_left_among_the_trials_still_wanted():
    budget, remaining = 300.0, 240.0
    assert trial_limit(remaining, budget, parallel=1, attempts=0, running=0) == remaining / TARGET_CANDIDATES
    # four at a time: two rounds of four
    assert trial_limit(remaining, budget, parallel=4, attempts=0, running=0) == remaining / 2
    # every finished or running trial is one fewer wanted, so the limit grows as the search goes on
    assert trial_limit(remaining, budget, 1, attempts=5, running=0) == remaining / 3
    assert trial_limit(remaining, budget, 1, attempts=5, running=2) == remaining
    # once the target is reached, a trial may use the whole time left for trials
    assert trial_limit(remaining, budget, 1, attempts=20, running=0) == remaining


def test_trial_limit_has_a_floor_even_when_the_time_for_trials_is_used_up():
    assert trial_limit(10.0, 300.0, 1, 0, 0) == MIN_TRIAL_SHARE * 300.0
    assert trial_limit(-5.0, 300.0, 1, 0, 0) == MIN_TRIAL_SHARE * 300.0


# ----------------------------------------------------------------------------- the guard
def test_guard_stops_before_a_fold_that_cannot_finish():
    clock = Clock()
    guard = TrialGuard(clock, end=30.0, n_folds=5, start=0.0)
    assert guard.stop_at == 30.0 * (1 + SLACK)
    for seconds in (6.0, 14.0):   # after 6 s, five folds look like 30 s; after 6 + 14 s, like 20 + 3 x 10 = 50 s
        guard.begin_fold()
        clock.t += seconds
        guard.end_fold()
    with pytest.raises(TrialTooSlow, match="after 2 of 5 folds"):
        guard.begin_fold()


def test_guard_never_lets_the_slack_pass_the_hard_deadline():
    assert TrialGuard(Clock(), end=30.0, n_folds=5, start=0.0, latest=32.0).stop_at == 32.0


def test_guard_lets_a_trial_finish_within_its_slack():
    clock = Clock()
    guard = TrialGuard(clock, end=30.0, n_folds=5, start=0.0)
    for _ in range(5):            # 5 x 7 s = 35 s: past the end, within the slack of a quarter of the limit
        guard.begin_fold()
        clock.t += 7.0
        guard.end_fold()
    assert len(guard.fold_seconds) == 5


def test_guard_never_stops_the_first_model():
    clock = Clock()
    guard = TrialGuard(clock, end=10.0, n_folds=3, exempt=lambda: True, start=0.0)
    for _ in range(3):
        guard.begin_fold()
        clock.t += 100.0
        guard.end_fold()
        assert guard.progress(0.5) is None


def _guard_at_first_round(clock, setup):
    """A guard (limit 100 s plus 25 s of slack, 5 folds) whose first fold reached its first boosting round after
    ``setup`` seconds of preprocessing."""
    guard = TrialGuard(clock, end=100.0, n_folds=5, start=0.0)
    guard.begin_fold()
    clock.t = setup
    assert guard.progress(0.01) is None  # the first round: the pace is measured from here
    return guard


def test_progress_stops_a_boosting_fit_projected_to_overrun_and_one_past_its_end():
    clock = Clock()
    guard = _guard_at_first_round(clock, setup=2.0)
    clock.t = 4.0
    assert guard.progress(0.06) is None            # too few rounds to project from
    clock.t = 6.0                                   # 10% of the rounds in 4 s: 40 s a fold, about 210 s in all
    assert "would not finish" in guard.progress(0.11)
    assert guard.fold_estimate == pytest.approx(6.0 + 40 * 0.89)  # remembered for the family's next trials
    guard = _guard_at_first_round(clock, setup=2.0)
    clock.t = 4.0                                   # 20 s a fold, about 110 s in all: on time
    assert guard.progress(0.11) is None
    clock.t = 126.0                                 # past the end and its slack (125 s)
    assert guard.progress(0.99) == "stopped at its time limit"


def test_setup_time_is_not_taken_for_slow_rounds():
    # 10 s of preprocessing and binning, then 10% of the rounds in 1 s: 20 s a fold, about 100 s in all.
    clock = Clock()
    guard = _guard_at_first_round(clock, setup=10.0)
    clock.t = 11.0
    assert guard.progress(0.11) is None


@pytest.mark.parametrize("pace, stopped", [(60.0, False), (100.0, True)])
def test_one_slow_fold_does_not_condemn_the_folds_after_it(pace, stopped):
    # Two folds of 9 s; the third runs at `pace` seconds a fold (other trials beside it slow it down). At 30% of its
    # rounds, its rest takes 0.7 x pace, and the two folds after it are expected to take 9 s each again:
    # pace 60: 36 + 42 + 18 = 96 s, within 125 (from this fold's pace alone it would look like 36 + 42 + 120 = 198 s);
    # pace 100: 48 + 70 + 18 = 136 s, past it.
    clock = Clock()
    guard = TrialGuard(clock, end=100.0, n_folds=5, start=0.0)
    for _ in range(2):
        guard.begin_fold()
        clock.t += 9.0
        guard.end_fold()
    guard.begin_fold()
    assert guard.progress(0.0) is None
    clock.t += 0.3 * pace
    assert (guard.progress(0.3) is not None) == stopped


@pytest.mark.parametrize("family", ["lightgbm", "xgboost", "catboost"])
def test_boosting_fits_are_stopped_by_the_callback_and_saved_without_it(family):
    X, y = _data()
    automl = AutoMLClassifier(models=[family], n_folds=3, random_state=0, n_jobs=1)
    Xi, yi, folds = automl._prepare(X, y, None)
    automl.records_.append(object())  # the search has a model already: the limit applies
    clock = Clock(step=1.0)           # every look at the clock costs a second: a fit of 300 rounds "takes" 300 s
    params = {"catboost": dict(iterations=300)}.get(family, dict(n_estimators=300))
    pipe = automl._pipeline(automl.registry_[family], params)
    guard = TrialGuard(clock, end=20.0, n_folds=3, exempt=lambda: not automl.records_, start=0.0)
    with pytest.raises(TrialTooSlow):
        guard.fit(pipe, Xi.iloc[folds[0][0]], yi[folds[0][0]])
    assert clock.t < 60  # stopped within a few rounds of the projection, not after 300

    # Without a limit the same fit runs to the end, and the model keeps no callback (it is pickled as it is saved).
    free = TrialGuard(Clock(), end=float("inf"), n_folds=3, start=0.0)
    pipe = automl._pipeline(automl.registry_[family], dict(params, **({"iterations": 20} if family == "catboost"
                                                                       else {"n_estimators": 20})))
    free.fit(pipe, Xi, yi)
    model = pipe.steps[-1][1]
    if family == "xgboost":
        assert not model.get_params().get("callbacks")
    restored = pickle.loads(pickle.dumps(pipe))
    assert np.allclose(restored.predict_proba(Xi.iloc[:5]), pipe.predict_proba(Xi.iloc[:5]))


# ----------------------------------------------------------------------------- cheap before expensive
def test_prior_makes_many_classes_and_features_expensive_for_boosting_only():
    wide = dict(n_rows=513, n_features=1300, n_classes=20)
    small = dict(n_rows=513, n_features=10, n_classes=2)
    ratio = lambda m: prior_seconds(m, {}, **wide) / prior_seconds(m, {}, **small)  # noqa: E731
    assert ratio("catboost") > ratio("random_forest") and ratio("lightgbm") > ratio("knn")
    assert prior_seconds("lightgbm", dict(n_estimators=600), **wide) > prior_seconds("lightgbm", {}, **wide)
    assert prior_seconds("naive_bayes", {}, **wide) is None  # no prior: an extra family


def test_order_by_cost_keeps_the_curated_order_when_everything_fits():
    configs = ["a", "b", "c"]
    assert order_by_cost(configs, [5.0, 1.0, 2.0], available=10.0) == (configs, False)
    assert order_by_cost(configs, [5.0, 1.0, 2.0], available=7.0) == (["b", "c", "a"], True)
    # a config without a prior counts as the median one; equal costs keep their order
    assert order_by_cost(["a", "b", "c", "d"], [9.0, None, 1.0, 1.0], 1.0) == (["b", "c", "d", "a"], True)
    assert order_by_cost(["a", "b", "c", "d"], [9.0, None, 1.0, 6.0], 1.0) == (["c", "b", "d", "a"], True)
    assert order_by_cost(configs, [None, None, None], 0.0) == (configs, False)


def _default_portfolio(n_rows, n_features, n_classes, parallel, n_folds=5, available=240.0):
    reg = default_registry()
    configs = [(m, p) for m, s in reg.items() if s.default for p in s.portfolio]
    costs = [prior_seconds(m, p, n_rows, n_features, n_classes) * n_folds / 3 / parallel for m, p in configs]
    return order_by_cost(configs, costs, ORDER_SHARE * available)


def test_wide_multiclass_data_runs_the_cheap_families_first():
    order, reordered = _default_portfolio(513, 1300, 20, parallel=4)  # the shape of micro-mass
    names = [m for m, _ in order]
    assert reordered and names[-1] == "catboost"
    assert max(names.index(m) for m in ("logreg", "knn", "svm", "mlp")) < names.index("lightgbm")


def test_small_data_keeps_the_curated_order():
    order, reordered = _default_portfolio(1746, 27, 7, parallel=4)  # the shape of steel-plates-fault
    assert not reordered and order[0][0] == "lightgbm"


# ----------------------------------------------------------------------------- trials in a whole search
class Ticking(LogisticRegression):
    """A model whose every fit takes ``seconds`` by the test's clock (CLOCK)."""

    def __init__(self, seconds=1.0, C=1.0):
        super().__init__(C=C)
        self.seconds = seconds

    def fit(self, X, y, sample_weight=None):
        CLOCK.t += self.seconds
        return super().fit(X, y, sample_weight)


CLOCK = Clock()


def _ticking_search(monkeypatch, seconds: dict, portfolio, **options):
    """A search over families whose folds take ``seconds[family]`` by CLOCK, and whose size and latency are
    measured at no cost."""
    CLOCK.t = 0.0
    registry = {name: ModelSpec(name, "dense", (lambda s: lambda p, ctx: Ticking(s))(s), lambda t: {})
                for name, s in seconds.items()}
    monkeypatch.setattr(search_mod, "default_registry", lambda task: registry)
    monkeypatch.setattr(search_mod.AutoMLClassifier, "_measure", lambda self, bagged: (1000, 0.1))
    X, y = _data()
    automl = AutoMLClassifier(n_folds=3, random_state=0, n_jobs=1, n_parallel=1, clock=CLOCK,
                              portfolio=portfolio, models=list(seconds), **options)
    return automl.fit(X, y)


def test_a_slow_trial_is_stopped_at_its_limit_and_the_search_goes_on(monkeypatch):
    # A trial of "slow" takes 3 x 30 s = 90 s of a 100 s budget. Its limit is its share of the time for trials:
    # (90 - 3) / 7 = 12.4 s; its first fold cannot be interrupted, so it ends after that fold, at 33 s.
    automl = _ticking_search(monkeypatch, {"fast": 1.0, "slow": 30.0},
                             [{"model": "fast"}, {"model": "slow"}, {"model": "fast", "params": {}}],
                             time_budget=100, stacking=False)
    errors = [t.user_attrs.get("error", "") for t in automl.study_.trials]
    assert any("slow stopped after 1 of 3 folds" in e for e in errors)
    assert len(automl.records_) >= 5 and {r.model for r in automl.records_} == {"fast"}
    assert automl.fit_seconds_ <= 100 and automl.stop_reason_ in ("time", "too_slow")


def test_the_first_model_is_finished_and_the_overrun_is_reported(monkeypatch):
    # Nothing has been scored when the only trial outlasts the whole budget: it is finished (a search always returns
    # a model when one can be trained), and the search says why it ended late.
    automl = _ticking_search(monkeypatch, {"slow": 40.0}, [{"model": "slow"}], time_budget=60, stacking=False)
    assert len(automl.records_) == 1 and automl.fit_seconds_ == 120
    assert automl.stop_reason_ == "over_budget" and "first model" in automl.over_budget_


def test_phases_add_up_to_the_fit(monkeypatch):
    automl = _ticking_search(monkeypatch, {"fast": 1.0}, "defaults", time_budget=50)
    phases = automl.phase_seconds_
    assert set(phases) == {"prepare", "trials", "stacking", "final"}
    assert sum(phases.values()) == pytest.approx(automl.fit_seconds_)
    assert automl.fit_seconds_ <= 50 and automl.over_budget_ is None


# ----------------------------------------------------------------------------- the end game
def test_stacking_leaves_the_time_to_measure_the_final_model(monkeypatch):
    # Measuring a trial "takes" 4 s here, and the final model is measured the same way: stacking must end early
    # enough for that, so the fit ends within its budget.
    def slow_measure(self, bagged):
        CLOCK.t += 4.0
        return 1000, 0.1

    def slow_artifact(obj, row, repeats=5):
        CLOCK.t += 4.0
        return 1000, 0.1

    monkeypatch.setattr(search_mod, "measure_artifact", slow_artifact)
    CLOCK.t = 0.0
    registry = {"fast": ModelSpec("fast", "dense", lambda p, ctx: Ticking(1.0), lambda t: {})}
    monkeypatch.setattr(search_mod, "default_registry", lambda task: registry)
    monkeypatch.setattr(search_mod.AutoMLClassifier, "_measure", slow_measure)
    X, y = _data()
    automl = AutoMLClassifier(n_folds=3, random_state=0, n_jobs=1, n_parallel=1, clock=CLOCK, models=["fast"],
                              time_budget=60).fit(X, y)
    assert all(r.measure_seconds == 4.0 for r in automl.records_)
    assert automl.hard_deadline_ <= 60 - (0.5 + 4.0)  # the largest measurement, kept for the end
    assert automl.fit_seconds_ <= 60


def test_trials_end_early_enough_for_an_expensive_end_game(monkeypatch):
    # Ensemble selection scores every kept candidate in every round. When that is estimated to take a good part of
    # the budget (here 50 ms a score: 18 s for three candidates and two stackers), the trials stop early enough to
    # leave it, and a tenth of the budget for stacking, instead of running to their usual deadline at 80%.
    monkeypatch.setattr(search_mod.AutoMLClassifier, "_score_seconds", lambda self: 0.05)
    automl = _ticking_search(monkeypatch, {"fast": 1.0}, "defaults", time_budget=60)
    kept = sum(r.oof is not None for r in automl.records_)
    trials_end = 60 - automl._final_seconds(kept + 2) - AFTER_TRIALS_SHARE[True] * 60
    started_by = automl.phase_seconds_["prepare"] + automl.phase_seconds_["trials"] - 3.0  # a trial takes 3 s
    assert trials_end < 0.8 * 60 and started_by <= trials_end
    assert automl.fit_seconds_ <= 60
