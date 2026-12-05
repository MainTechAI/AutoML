"""The time budget covers the whole fit and is used up (issue #165): the floor of cheap candidates, trials that may
run as long as they can finish, the end game and stacking planned from what the search measures.

Time is never measured here: every test that involves it runs on a clock the test moves itself (a fit "takes" as
many seconds as the test says), so the outcome is the same on any machine.
"""
import pickle
import warnings

import numpy as np
import optuna
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

import automl_v2.search as search_mod
from automl_v2 import AutoMLClassifier
from automl_v2.budget import (END_GAME_MARGIN, FLOOR, ORDER_SHARE, Pace, TrialGuard, TrialTooSlow, floor_share,
                              cheapest_first, prior_seconds)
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


# ----------------------------------------------------------------------------- the floor and its share of time
def test_floor_share_divides_the_time_among_the_rounds_still_needed():
    assert floor_share(240.0, wanted=4, width=1) == 60.0
    assert floor_share(240.0, wanted=4, width=4) == 240.0   # one round of four
    assert floor_share(240.0, wanted=0, width=1) == 240.0   # the floor is reached: everything that is left
    assert floor_share(-5.0, wanted=2, width=1) == 0.0


def test_cheapest_first_reorders_only_when_the_portfolio_takes_a_good_part_of_the_time():
    configs = ["a", "b", "c", "d", "e", "f"]
    costs = [9.0, 1.0, 8.0, 2.0, 7.0, 3.0]
    assert cheapest_first(configs, costs, available=100.0) == (configs, False)  # everything fits: unchanged
    order, moved = cheapest_first(configs, costs, available=10.0)
    assert moved and order == ["b", "d", "f", "e", "c", "a"]
    # a config without a prior counts as the median one; equal costs keep their order
    assert cheapest_first(["a", "b", "c", "d"], [9.0, None, 1.0, 5.0], 1.0) == (["c", "b", "d", "a"], True)
    assert cheapest_first(configs, [None] * 6, 0.0) == (configs, False)


def test_wide_multiclass_data_runs_cheap_families_first():
    reg = default_registry()
    configs = [(m, p) for m, s in reg.items() if s.default for p in s.portfolio]
    costs = [prior_seconds(m, p, 513, 1300, 20) * 5 / 3 for m, p in configs]  # the shape of micro-mass
    order, moved = cheapest_first(configs, costs, ORDER_SHARE * 240.0)
    names = [m for m, _ in order]
    assert moved and set(names[:FLOOR]) <= {"knn", "logreg", "svm", "mlp", "extra_trees"}
    assert names.index("random_forest") < names.index("catboost") and names[-1] == "catboost"


# ----------------------------------------------------------------------------- what trials cost
def test_pace_projects_a_configuration_from_its_family_scaled_by_the_prior():
    pace = Pace(n_folds=5)
    assert pace.trial_seconds("lightgbm", 10.0) is None
    pace.add("lightgbm", prior=10.0, fold=4.0, measure=2.0)
    pace.add("lightgbm", prior=20.0, fold=6.0, measure=None)  # a stopped trial: its pace, no measurement
    # median ratio of measured to prior: (0.4 + 0.3) / 2; a configuration with a prior of 40 s: 14 s a fold
    assert pace.fold_seconds("lightgbm", 40.0) == pytest.approx(14.0)
    assert pace.trial_seconds("lightgbm", 40.0) == pytest.approx(5 * 14.0 + 2.0)
    assert pace.least_trial_seconds("lightgbm") == 20.0
    # a family without a prior: the median of its folds
    pace.add("tabnet", prior=None, fold=3.0)
    assert pace.fold_seconds("tabnet", None) == 3.0
    # an unseen family: only a calibrated guess, from three measured trials or more
    assert pace.trial_seconds("catboost", 50.0) is None
    assert pace.calibrated_fold(50.0) is None or pace.calibrated_fold(50.0) > 0
    pace.add("xgboost", prior=1.0, fold=0.35)
    assert pace.calibrated_fold(50.0) == pytest.approx(50.0 * 0.35)
    assert pace.calibrated_fold(50.0, ["lightgbm"]) is None  # only two trials of the families asked for
    pace.add("lightgbm", prior=10.0, fold=5.0)
    assert pace.calibrated_fold(50.0, ["lightgbm"]) == pytest.approx(50.0 * 0.4)  # ratios 0.4, 0.3, 0.5


# ----------------------------------------------------------------------------- the guard
def test_guard_stops_before_a_fold_that_cannot_finish():
    clock = Clock()
    guard = TrialGuard(clock, deadline=40.0, n_folds=5, start=0.0)
    for seconds in (6.0, 14.0):   # after 6 + 14 s, the three folds left look like 3 x 10 s: 50 s in all
        guard.begin_fold()
        clock.t += seconds
        guard.end_fold()
    with pytest.raises(TrialTooSlow, match="after 2 of 5 folds"):
        guard.begin_fold()
    assert guard.pace() == 10.0


def test_guard_lets_a_trial_run_up_to_its_deadline():
    clock = Clock()
    guard = TrialGuard(clock, deadline=35.0, n_folds=5, start=0.0)
    for _ in range(5):            # 5 x 7 s = 35 s: exactly on time
        guard.begin_fold()
        clock.t += 7.0
        guard.end_fold()
    assert len(guard.fold_seconds) == 5


def test_guard_follows_a_deadline_that_moves():
    clock, deadline = Clock(), [100.0]
    guard = TrialGuard(clock, lambda: deadline[0], n_folds=3, start=0.0)
    guard.begin_fold()
    clock.t = 10.0
    guard.end_fold()
    guard.begin_fold()            # 10 + 2 x 10 s = 30 s: on time
    clock.t = 20.0
    guard.end_fold()
    deadline[0] = 25.0            # the end game turned out to need more time
    with pytest.raises(TrialTooSlow):
        guard.begin_fold()


def test_guard_never_stops_the_first_model():
    clock = Clock()
    guard = TrialGuard(clock, deadline=10.0, n_folds=3, exempt=lambda: True, start=0.0)
    for _ in range(3):
        guard.begin_fold()
        clock.t += 100.0
        guard.end_fold()
        assert guard.progress(0.5) is None


def _guard_at_first_round(clock, setup):
    """A guard (deadline 125 s, 5 folds) whose first fold reached its first boosting round after ``setup`` seconds
    of preprocessing."""
    guard = TrialGuard(clock, deadline=125.0, n_folds=5, start=0.0)
    guard.begin_fold()
    clock.t = setup
    assert guard.progress(0.01) is None  # the first round: the pace is measured from here
    return guard


def test_progress_stops_a_first_fold_that_cannot_finish_and_one_past_its_deadline():
    clock = Clock()
    guard = _guard_at_first_round(clock, setup=2.0)
    clock.t = 4.0
    assert guard.progress(0.06) is None            # too few rounds to project from
    clock.t = 16.0                                  # 10% of the rounds in 14 s: this fold alone ends at about 141 s
    assert "would not finish" in guard.progress(0.11)
    assert guard.fold_estimate == pytest.approx(16.0 + 140 * 0.89)  # the family's pace for its next trials
    assert guard.pace() == guard.fold_estimate
    guard = _guard_at_first_round(clock, setup=2.0)
    clock.t = 6.0                                   # 40 s a fold at this pace: the fold ends in time, and the rounds
    assert guard.progress(0.11) is None             # so far do not condemn the later folds (they get cheaper)
    clock.t = 126.0                                 # past the deadline
    assert guard.progress(0.99) == "stopped at the deadline"


def test_progress_stops_a_first_fold_when_later_folds_as_long_could_not_finish():
    # 30 s into the first of 5 folds: four more folds of at least 30 s end after the deadline (125 s), whatever the
    # projection of this one says.
    clock = Clock()
    guard = _guard_at_first_round(clock, setup=2.0)
    clock.t = 20.0
    assert guard.progress(0.85) is None
    clock.t = 30.0
    assert "would not finish" in guard.progress(0.95)


def test_a_boosting_fit_whose_rounds_get_cheaper_is_finished():
    # Like a strong LightGBM on micro-mass: the first two tenths of the rounds of a fold take 12 s and 10 s, the next
    # 3 s, the others 0.4 s each: 27.8 s a fold, 139 s for 5 folds, within the deadline (150 s). Projected from its
    # first tenth (120 s a fold), it would have been stopped at 12 s.
    clock = Clock()
    guard = TrialGuard(clock, deadline=150.0, n_folds=5, start=0.0)
    tenths = [12.0, 10.0, 3.0] + [0.4] * 7
    for _ in range(5):
        guard.begin_fold()
        assert guard.progress(0.0) is None
        for k, seconds in enumerate(tenths):
            for half in (1, 2):
                clock.t += seconds / 2
                assert guard.progress((k + half / 2) / 10) is None
        guard.end_fold()
    assert clock.t == pytest.approx(139.0) and guard.stopped is None


def test_after_a_boosting_fold_the_rest_of_the_next_follows_its_curve():
    # The first fold took 12 + 10 + 3 + 7 x 0.4 = 27.8 s; the second has reached 20% of its rounds in 44 s, twice as
    # slow: its rest is projected as twice the 5.8 s the first fold's rest took.
    clock = Clock()
    guard = TrialGuard(clock, deadline=1000.0, n_folds=5, start=0.0)
    guard.begin_fold()
    guard.progress(0.0)
    for k, seconds in enumerate([12.0, 10.0, 3.0] + [0.4] * 7):
        clock.t += seconds
        guard.progress((k + 1) / 10)
    guard.end_fold()
    guard.begin_fold()
    guard.progress(0.0)
    clock.t += 44.0
    assert guard.progress(0.2) is None
    assert guard._fold_projection == pytest.approx(44.0 + 2 * 5.8)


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
    guard = TrialGuard(clock, deadline=125.0, n_folds=5, start=0.0)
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
    automl.records_.append(object())  # the search has a model already: the deadline applies
    clock = Clock(step=1.0)           # every look at the clock costs a second: a fit of 300 rounds "takes" 300 s
    params = {"catboost": dict(iterations=300)}.get(family, dict(n_estimators=300))
    pipe = automl._pipeline(automl.registry_[family], params)
    guard = TrialGuard(clock, deadline=25.0, n_folds=3, exempt=lambda: not automl.records_, start=0.0)
    with pytest.raises(TrialTooSlow):
        guard.fit(pipe, Xi.iloc[folds[0][0]], yi[folds[0][0]])
    assert clock.t < 60  # stopped within a few rounds of the projection, not after 300

    # Without a deadline the same fit runs to the end, and the model keeps no callback (it is pickled as it is saved).
    free = TrialGuard(Clock(), deadline=float("inf"), n_folds=3, start=0.0)
    pipe = automl._pipeline(automl.registry_[family], dict(params, **({"iterations": 20} if family == "catboost"
                                                                       else {"n_estimators": 20})))
    free.fit(pipe, Xi, yi)
    model = pipe.steps[-1][1]
    if family == "xgboost":
        assert not model.get_params().get("callbacks")
    restored = pickle.loads(pickle.dumps(pipe))
    assert np.allclose(restored.predict_proba(Xi.iloc[:5]), pipe.predict_proba(Xi.iloc[:5]))


def test_prior_makes_many_classes_and_features_expensive_for_boosting_only():
    wide = dict(n_rows=513, n_features=1300, n_classes=20)
    small = dict(n_rows=513, n_features=10, n_classes=2)
    ratio = lambda m: prior_seconds(m, {}, **wide) / prior_seconds(m, {}, **small)  # noqa: E731
    assert ratio("catboost") > ratio("random_forest") and ratio("lightgbm") > ratio("knn")
    assert prior_seconds("lightgbm", dict(n_estimators=600), **wide) > prior_seconds("lightgbm", {}, **wide)
    assert prior_seconds("naive_bayes", {}, **wide) is None  # no prior: an extra family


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


def _ticking_search(monkeypatch, seconds: dict, portfolio, measure=0.0, fit=True, **options):
    """A search over families whose folds take ``seconds[family]`` by CLOCK, and whose size and latency are
    measured in ``measure`` seconds; fitted, or with ``fit=False`` (automl, X, y) to fit."""
    CLOCK.t = 0.0
    registry = {name: ModelSpec(name, "dense", (lambda s: lambda p, ctx: Ticking(s))(s), lambda t: {})
                for name, s in seconds.items()}

    def measured(self, bagged):
        CLOCK.t += measure
        return 1000, 0.1

    monkeypatch.setattr(search_mod, "default_registry", lambda task: registry)
    monkeypatch.setattr(search_mod.AutoMLClassifier, "_measure", measured)
    monkeypatch.setattr(search_mod, "work_clock", CLOCK)  # scoring is timed in real time; here, by the test's clock
    X, y = _data()
    options = dict(dict(n_folds=3, random_state=0, n_jobs=1, n_parallel=1), **options)
    automl = AutoMLClassifier(clock=CLOCK, portfolio=portfolio, models=list(seconds), **options)
    return automl.fit(X, y) if fit else (automl, X, y)


def _states(automl):
    return [t.state for t in automl.study_.trials]


def test_an_expensive_configuration_that_fits_is_finished(monkeypatch):
    # After four cheap candidates (the floor), a trial of "big" takes 3 x 12 s = 36 s of a 100 s budget. It fits, so
    # it runs to the end (the first fix stopped it at a share of the time for trials: about 17 s), and the search
    # goes on with whatever fits until its budget is used.
    automl = _ticking_search(monkeypatch, {"fast": 1.0, "big": 12.0},
                             [{"model": "fast"}] * FLOOR + [{"model": "big"}], time_budget=100, stacking=False)
    assert "big" in {r.model for r in automl.records_}
    assert not any("error" in t.user_attrs for t in automl.study_.trials)
    assert 95 <= automl.fit_seconds_ <= 100 and automl.stop_reason_ == "time"


def test_a_configuration_that_cannot_finish_is_not_started_and_not_counted_as_poor(monkeypatch):
    # "slow" takes 30 s a trial: it runs while it fits; once less than that is left, the sampler's proposals of it are
    # skipped and told to the sampler as failed (which TPE ignores), never as pruned (which it counts as poor).
    automl = _ticking_search(monkeypatch, {"fast": 1.0, "slow": 10.0},
                             [{"model": "fast"}, {"model": "slow"}] + [{"model": "slow"}] * 8,
                             time_budget=100, stacking=False)
    skipped = [t for t in automl.study_.trials if "skipped" in t.user_attrs]
    assert skipped and all(t.state == optuna.trial.TrialState.FAIL for t in skipped)
    assert optuna.trial.TrialState.PRUNED not in _states(automl)
    assert [r.model for r in automl.records_].count("slow") == 3  # at 3, 33 and 63 s; not at 93 s
    # the sampler's next trials (here the remaining portfolio) did not fit: a family that does runs instead
    last_skip = max(t.number for t in skipped)
    assert any(r.model == "fast" and r.number > last_skip for r in automl.records_)
    assert 95 <= automl.fit_seconds_ <= 100


def test_a_trial_stopped_for_time_is_not_counted_as_poor(monkeypatch):
    # The first "slow" trial is not projected (no trial of its family yet) and ends at its deadline: recorded with
    # its reason, told to the sampler as failed.
    automl = _ticking_search(monkeypatch, {"fast": 1.0, "slow": 30.0},
                             [{"model": "fast"}] * 6 + [{"model": "slow"}], time_budget=60, stacking=False)
    errors = [t for t in automl.study_.trials if "error" in t.user_attrs]
    assert any("slow stopped after 1 of 3 folds" in t.user_attrs["error"] for t in errors)
    assert all(t.state == optuna.trial.TrialState.FAIL for t in errors)
    assert optuna.trial.TrialState.PRUNED not in _states(automl)
    assert automl.fit_seconds_ <= 60


def test_until_the_floor_a_trial_takes_its_share_of_the_time(monkeypatch):
    # One trial at a time and one cheap candidate so far: the next trial may take a third of the time for trials
    # (three more candidates wanted), so "slow" (3 x 30 s) is stopped after its first fold.
    automl = _ticking_search(monkeypatch, {"fast": 1.0, "slow": 30.0},
                             [{"model": "fast"}, {"model": "slow"}, {"model": "fast"}], time_budget=200,
                             stacking=False)
    errors = [t.user_attrs.get("error", "") for t in automl.study_.trials]
    assert any("slow stopped after 1 of 3 folds" in e for e in errors)
    assert len(automl.records_) >= FLOOR and automl.fit_seconds_ <= 200


def test_the_first_model_is_finished_and_the_overrun_is_reported(monkeypatch):
    # Nothing has been scored when the only trial outlasts the whole budget: it is finished (a search always returns
    # a model when one can be trained), and the search says why it ended late.
    automl = _ticking_search(monkeypatch, {"slow": 40.0}, [{"model": "slow"}], time_budget=60, stacking=False)
    assert len(automl.records_) == 1 and automl.fit_seconds_ == 120
    assert automl.stop_reason_ == "over_budget" and "first model" in automl.over_budget_


def test_the_first_model_starts_even_when_the_plan_leaves_no_time_for_trials(monkeypatch):
    # A 1 s budget: the end game's 1 s pad and stacking's share leave nothing for trials, yet a first model is trained.
    automl = _ticking_search(monkeypatch, {"fast": 0.1}, [{"model": "fast"}], time_budget=1)
    assert len(automl.records_) >= 1 and automl.fit_seconds_ <= 1.1


def test_phases_add_up_to_the_fit_and_use_the_budget(monkeypatch):
    automl = _ticking_search(monkeypatch, {"fast": 1.0}, "defaults", time_budget=50)
    phases = automl.phase_seconds_
    assert set(phases) == {"prepare", "trials", "stacking", "final"}
    assert sum(phases.values()) == pytest.approx(automl.fit_seconds_)
    assert 0.95 * 50 <= automl.fit_seconds_ <= 50 and automl.over_budget_ is None


def test_the_time_stacking_does_not_use_goes_back_to_the_trials(monkeypatch):
    # Stacking refits its bases (1 s a fit here: two bases fit in half of its 12 s) and fits its level-2 models
    # (free on this clock): it ends before its reserve is used up, and the trials go on until the end game.
    automl, X, y = _ticking_search(monkeypatch, {"logreg": 1.0}, "defaults", time_budget=120, fit=False)
    after_stacking = []
    automl.callback = lambda rec: after_stacking.append(automl._stacked)
    automl.fit(X, y)
    assert [r.model for r in automl.stack_records_] == ["stack_logreg"]
    assert automl.phase_seconds_["stacking"] < automl.schedule_["stacking_estimate"]
    assert any(after_stacking) and 0.95 * 120 <= automl.fit_seconds_ <= 120


# ----------------------------------------------------------------------------- the end game
def test_a_stacker_counts_in_the_end_game_with_what_measuring_it_took(monkeypatch):
    # Measuring takes 2 s a model here; a stacker is measured the same way, and a final model with it costs as much.
    automl = _ticking_search(monkeypatch, {"logreg": 1.0}, "defaults", measure=2.0, time_budget=200)
    assert [r.measure_seconds for r in automl.stack_records_] == [2.0]


def test_the_end_game_is_kept_from_what_measuring_the_candidates_took(monkeypatch):
    # Measuring a trial "takes" 4 s here, and the final model is measured the same way: the trials and stacking end
    # early enough for measuring the best few candidates (and the margin), so the fit ends within its budget.
    def slow_artifact(obj, row, repeats=5):
        CLOCK.t += 4.0
        return 1000, 0.1

    monkeypatch.setattr(search_mod, "measure_artifact", slow_artifact)
    automl = _ticking_search(monkeypatch, {"fast": 1.0}, "defaults", measure=4.0, time_budget=60)
    assert all(r.measure_seconds == 4.0 for r in automl.records_)
    factor, pad = END_GAME_MARGIN
    assert automl.hard_deadline_ <= 60 - (factor * 4.0 * min(5, len(automl.records_)) + pad)
    assert automl.fit_seconds_ <= 60 and automl.stop_reason_ == "time"


def test_an_expensive_end_game_ends_the_trials_earlier(monkeypatch):
    # Ensemble selection scores every kept candidate in every round; when scoring "takes" 20 ms here, that is 1 s per
    # candidate, and the trials stop early enough to leave it.
    original = AutoMLClassifier._score

    def slow_score(self, y, m, threshold=None):
        CLOCK.t += 0.02
        return original(self, y, m, threshold)

    monkeypatch.setattr(AutoMLClassifier, "_score", slow_score)
    automl = _ticking_search(monkeypatch, {"fast": 1.0}, "defaults", time_budget=60, stacking=False)
    kept = sum(r.oof is not None for r in automl.records_)
    assert automl._final_seconds(kept) > 10
    assert automl.fit_seconds_ <= 60


def test_the_end_game_counts_what_was_measured_beside_other_trials_as_it_takes_alone():
    # Measuring and scoring beside three other trials was slower than the end game will be, which runs alone: those
    # times count at half, however much faster the trials themselves run alone (one thread does this work).
    automl = AutoMLClassifier(ensemble_size=0)
    automl.pace_, automl.stack_records_ = Pace(n_folds=5), []
    rec = lambda measure, beside: search_mod.TrialRecord(0, "m", {}, 0.5, 1.0, 1, 0.1, True, "t", np.zeros((2, 1)),
                                                         None, measure, beside)  # noqa: E731
    automl.records_ = [rec(10.0, True), rec(4.0, False)]
    automl.score_seconds_, automl._score_beside = [0.02, 0.02, 0.01], [True, True, False]
    assert automl._score_seconds() == pytest.approx(0.01)
    assert automl._final_seconds(2) == pytest.approx(10.0 / 2 + 4.0 + (1 * 2 + 100) * 0.01)
    automl.pace_.add_speedup(shared_fold=50.0, solo_fold=10.0)  # trials run five times as fast alone
    assert automl._final_seconds(2) == pytest.approx(10.0 / 2 + 4.0 + (1 * 2 + 100) * 0.01)


# ----------------------------------------------------------------------------- alone or beside the others
def _admitting(parallel):
    automl = AutoMLClassifier(n_parallel=parallel)
    automl.records_, automl.parallel_, automl.pace_, automl._active = [object()], parallel, Pace(n_folds=5), []
    return automl


def test_a_configuration_that_fits_only_alone_runs_alone():
    automl = _admitting(parallel=4)
    automl.pace_.add("lightgbm", prior=None, fold=40.0)   # beside the others: 200 s a trial
    assert automl._admit("lightgbm", None, now=0.0, end=250.0) == (None, False)
    assert automl._admit("lightgbm", None, now=0.0, end=150.0) == (None, True)  # alone: 100 s (twice as fast)
    why, alone = automl._admit("lightgbm", None, now=0.0, end=90.0)
    assert why is not None and "100 s alone" in why and not alone
    automl.pace_.add_speedup(shared_fold=40.0, solo_fold=10.0)  # measured: four times as fast alone
    assert automl._admit("lightgbm", None, now=0.0, end=90.0) == (None, True)
    # a configuration seen alone is projected beside the others by the same factor
    automl.pace_.add("xgboost", prior=None, fold=5.0, solo=True)
    assert automl.pace_.trial_seconds("xgboost", None) == pytest.approx(5 * 5.0 * 4)


def test_one_trial_at_a_time_never_runs_alone():
    automl = _admitting(parallel=1)
    automl.pace_.add("lightgbm", prior=None, fold=40.0)
    why, alone = automl._admit("lightgbm", None, now=0.0, end=150.0)
    assert why is not None and not alone


def test_the_first_model_is_always_admitted():
    automl = _admitting(parallel=4)
    automl.records_ = []
    automl.pace_.add("lightgbm", prior=None, fold=400.0)
    assert automl._admit("lightgbm", None, now=0.0, end=10.0) == (None, False)


def test_an_unseen_family_that_cannot_be_interrupted_needs_its_trial_to_fit():
    automl = _admitting(parallel=4)
    for family in ("knn", "logreg", "svm"):        # measured at ten times the prior's seconds
        automl.pace_.add(family, prior=1.0, fold=10.0)
    why, _ = automl._admit("random_forest", 5.0, now=0.0, end=100.0)  # one fold (50 s) fits, five (250 s) do not
    assert why is not None and "projected 250 s" in why
    assert automl._admit("random_forest", 5.0, now=0.0, end=300.0) == (None, False)
    assert automl._admit("lightgbm", 5.0, now=0.0, end=40.0) == (None, False)  # stopped inside a fold if need be


def test_a_trial_runs_alone_only_if_it_fits_after_the_trials_running_now():
    automl = _admitting(parallel=4)
    automl.pace_.add("lightgbm", prior=None, fold=40.0)      # alone: 100 s
    clock = Clock()
    busy = TrialGuard(clock, deadline=1000.0, n_folds=5, start=0.0)
    for _ in range(2):                                         # 2 folds of 10 s done: 30 s to go
        busy.begin_fold()
        clock.t += 10.0
        busy.end_fold()
    automl._active = [busy]
    assert automl._drain(now=20.0, end=150.0) == pytest.approx(30.0)
    assert automl._admit("lightgbm", None, now=20.0, end=150.0) == (None, True)   # 20 + 30 + 100 = 150
    why, alone = automl._admit("lightgbm", None, now=20.0, end=140.0)
    assert why is not None and not alone
    # a trial that says nothing about its pace yet, or that is about to be stopped, is not waited for
    silent = TrialGuard(clock, deadline=1000.0, n_folds=5, start=20.0)
    other = Clock()
    doomed = TrialGuard(other, deadline=25.0, n_folds=5, start=0.0)  # 5 folds of 10 s from 0 s: stopped soon
    doomed.begin_fold()
    other.t += 10.0
    doomed.end_fold()
    automl._active = [busy, silent, doomed]
    assert automl._drain(now=20.0, end=150.0) == pytest.approx(30.0)


def test_projected_end_uses_the_folds_and_the_rounds_of_the_current_fold():
    clock = Clock()
    guard = TrialGuard(clock, deadline=1000.0, n_folds=3, start=0.0)
    assert guard.projected_end() is None
    guard.begin_fold()
    assert guard.progress(0.0) is None
    clock.t = 2.0
    assert guard.progress(0.2) is None                        # 20% of the rounds in 2 s: a fold of 10 s
    assert guard.projected_end() == pytest.approx(10.0 + 2 * 10.0)
