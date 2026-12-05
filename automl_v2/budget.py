"""How a search spends its time budget (issue #165).

The budget covers the whole ``fit``: the trials, stacking, and the end game (ensemble selection and measuring the
final model). The search plans backwards from the budget's end, with estimates it updates from its own measurements:

* **The end game** is estimated from the trials' own scoring and measuring times (``AutoMLClassifier._final_seconds``)
  with ``END_GAME_MARGIN`` on top, and **stacking** from the refits of the bases it would take (``_stack_seconds``),
  at most ``STACK_SHARE`` of the budget. The trials' deadline is the budget's end minus both. Stacking may use the time
  left until the end game; whatever it does not use goes back to trials, which then run until the end game.
* **A floor of cheap candidates first.** ``cheapest_first``: when the portfolio could take a good part of the time,
  its configurations run cheapest first (by ``prior_seconds``, a per-family prior fitted on the portfolio's own
  timings, see benchmarks/portfolio/cost_prior.py), so that cheap families are not left behind expensive ones when
  the time runs out. Until the search has ``FLOOR`` scored candidates, a trial may take only its share of the time
  for trials (``floor_share``).
* **After the floor, a trial may run as long as it is projected to end before the trials' deadline.** ``Pace``
  projects a configuration's time from the trials of its family so far (finished or stopped, per fold, relative to
  the prior's estimate for each configuration) before it starts: one that cannot finish is not started. Once it
  runs, ``TrialGuard`` projects from its own folds and boosting rounds and stops it when it can no longer finish.
  Boosting rounds get cheaper as the trees shrink (one fold of a strong LightGBM on micro-mass: 12.9 s and 10.6 s for
  the first two tenths of its rounds, 0.4 s for each later one), so a fold is projected from its latest tenth of
  rounds, and until a fold is done that projection only decides whether the fold itself can finish.
* **Too slow is not poor.** A configuration skipped or stopped for lack of time is told to the sampler as failed,
  which TPE ignores, never as pruned, which TPE counts among the poor configurations: a family is not avoided late in
  the search for being slower than the time left. When the sampler keeps proposing configurations that cannot
  finish, the next trial is a family that can (``AutoMLClassifier._steer``).
* **Enforced where it can be.** Before every fold, a trial whose remaining folds cannot finish in time is stopped;
  inside a fold, the boosting libraries (LightGBM, XGBoost, CatBoost) are stopped by a callback after the round that
  passes the deadline or is projected to. Every other model fits a fold in one call that cannot be interrupted from a
  thread, so its overrun is bounded by one fold; such a family is started without a measurement of its own only when
  its trial, by the prior calibrated on the other families, fits.
"""
from __future__ import annotations

import math
import time
from bisect import bisect_right
from dataclasses import dataclass

FLOOR = 4                  # scored candidates the search reaches first, with its cheapest configurations
MIN_PROGRESS = 0.1         # a boosting fit is projected from the pace of its latest tenth of rounds, once it has one
ORDER_SHARE = 0.25         # the portfolio runs cheapest first when it would take more than this share of the
                           # time for trials (the prior is rough, and the order costs nothing when all of them fit)
END_GAME_MARGIN = (1.25, 1.0)  # the end game's estimate times this, plus this many seconds
ENSEMBLE_MEMBERS = 5       # measuring the final model is estimated as measuring this many of the best candidates
STACK_SHARE = 0.1          # stacking's reserve is its estimate, at most this share of the budget
STEER_AFTER = 3            # proposals in a row that cannot finish before the next trial is a family that can
MAX_PROPOSALS = 30         # ... and no trial starts after this many in a row (nothing that fits is proposed)
INTERRUPTIBLE = ("lightgbm", "xgboost", "catboost")
SPEEDUP = 2.0              # how many times faster a trial is assumed to run alone than beside the others, until the
                           # search has measured it
BESIDE_SLOWDOWN = 2.0      # measuring and scoring a candidate run on one thread: beside other trials they are slowed
                           # by contention, not by having fewer threads, so the end game (no trial beside it) counts
                           # them divided by this, not by the trials' own speedup alone (on phoneme, with a measured
                           # speedup of 5.4, the end game was estimated at 19 s and took 46 s, #165)

# Per family: log(seconds of a 3-fold cross-validation with one thread) =
#   c + a_rows log(rows) + a_features log(features) + a_classes log(classes if > 2 else 1) + a_trees log(trees/default)
# fitted on 100 datasets x 161 configurations (benchmarks/portfolio/cost_prior.py; residual factor 1.5 to 2.2).
COST_PRIOR = {
    "catboost": (-0.63, 0.12, 0.49, 0.36, 0.45), "extra_trees": (-2.94, 0.39, 0.29, 0.04, 1.0),
    "hist_gb": (-3.22, 0.30, 0.33, 0.79, 0.65), "knn": (-5.82, 0.43, 0.31, 0.05, 0.0),
    "lightgbm": (-2.91, 0.33, 0.27, 0.54, 0.59), "logreg": (-4.85, 0.21, 0.45, 0.32, 0.0),
    "mlp": (-6.53, 0.76, 0.17, 0.19, 0.0), "random_forest": (-3.77, 0.53, 0.42, 0.05, 1.0),
    "svm": (-9.01, 1.01, 0.31, 0.30, 0.0), "xgboost": (-4.77, 0.38, 0.52, 0.63, 0.66),
}
COST_PRIOR["ridge"] = COST_PRIOR["logreg"]  # the regression zoo's linear model
TREES = {"lightgbm": ("n_estimators", 300), "xgboost": ("n_estimators", 300), "catboost": ("iterations", 500),
         "hist_gb": ("max_iter", 200), "random_forest": ("n_estimators", 300), "extra_trees": ("n_estimators", 300)}


def prior_seconds(model: str, params: dict, n_rows: int, n_features: int, n_classes: int) -> float | None:
    """Expected seconds of a 3-fold cross-validation of one configuration with one thread, or None for a family
    without a prior (the extra and neural families). Only its ratios are used: between configurations, and against
    what the search measures."""
    coef = COST_PRIOR.get(model)
    if coef is None:
        return None
    key, default = TREES.get(model, (None, 1))
    trees = float((params or {}).get(key, default) or default) / default if key else 1.0
    groups = n_classes if n_classes > 2 else 1
    c, a_rows, a_feat, a_cls, a_trees = coef
    return math.exp(c + a_rows * math.log(max(n_rows, 1)) + a_feat * math.log(max(n_features, 1))
                    + a_cls * math.log(groups) + a_trees * math.log(max(trees, 1e-3)))


def cheapest_first(configs: list, costs: list, available: float) -> tuple[list, bool]:
    """``configs`` cheapest first (by ``costs``; a config without a cost counts as the median one, equal costs keep
    their curated order) when their summed cost exceeds ``available``; else unchanged. Returns (configs, whether they
    were reordered)."""
    known = sorted(c for c in costs if c is not None)
    if not known:
        return list(configs), False
    fill = known[len(known) // 2]
    costs = [fill if c is None else c for c in costs]
    if sum(costs) <= available:
        return list(configs), False
    order = sorted(range(len(configs)), key=lambda i: costs[i])  # stable: equal costs keep their order
    return [configs[i] for i in order], order != list(range(len(configs)))


def floor_share(time_left: float, wanted: int, width: int) -> float:
    """Seconds a trial that starts now may take while the search has fewer than ``FLOOR`` scored candidates: the time
    left for trials shared among the ``wanted`` trials still needed for the floor, ``width`` at a time."""
    return max(time_left, 0.0) / math.ceil(max(1, wanted) / max(1, width))


def _median(values: list[float]) -> float:
    v = sorted(values)
    n = len(v)
    return v[n // 2] if n % 2 else (v[n // 2 - 1] + v[n // 2]) / 2


@dataclass
class _Seen:
    prior: float | None  # the prior's seconds for the configuration
    fold: float          # seconds of one of its folds (mean of those done, or a stopped fold's projection)
    measure: float | None  # seconds to measure the finished trial; None when it was stopped
    solo: bool = False   # run alone with all the threads, rather than beside other trials with its share of them


class Pace:
    """What the trials of each family have cost so far, to project the time of a configuration before it starts.

    A configuration's fold is projected from the folds of its family, each scaled by the prior's ratio between the
    two configurations (the median over the family's trials), and its measurement (size and latency) by the median
    of the family's. A trial runs beside the others with its share of the threads, or alone with all of them
    (``solo``): a fold seen one way is converted to the other by ``speedup``, how many times faster a configuration
    ran alone than beside the others, measured on configurations run both ways (``SPEEDUP`` until there is one).
    ``calibrated_fold`` scales the prior by the median ratio between measured and prior seconds over other families:
    a rough guess for a family not seen yet, used only to keep a trial whose folds cannot be interrupted from starting
    when it would not fit."""

    def __init__(self, n_folds: int, speedup: float = SPEEDUP):
        self.n_folds, self.default_speedup = n_folds, speedup
        self.seen: dict[str, list[_Seen]] = {}
        self.speedups: list[float] = []

    @property
    def speedup(self) -> float:
        return _median(self.speedups) if self.speedups else self.default_speedup

    def add(self, family: str, prior: float | None, fold: float, measure: float | None = None,
            solo: bool = False) -> None:
        if fold > 0:
            self.seen.setdefault(family, []).append(_Seen(prior, fold, measure, solo))

    def add_speedup(self, shared_fold: float, solo_fold: float) -> None:
        """The same configuration's fold beside the others and alone."""
        if shared_fold > 0 and solo_fold > 0:
            self.speedups.append(shared_fold / solo_fold)

    def fold_seconds(self, family: str, prior: float | None, solo: bool = False) -> float | None:
        seen = self.seen.get(family)
        if not seen:
            return None
        scale = lambda s: 1.0 if s.solo == solo else (1 / self.speedup if solo else self.speedup)  # noqa: E731
        if prior and all(s.prior for s in seen):
            return prior * _median([s.fold * scale(s) / s.prior for s in seen])
        return _median([s.fold * scale(s) for s in seen])

    def trial_seconds(self, family: str, prior: float | None, solo: bool = False) -> float | None:
        """Projected seconds of a whole trial: its folds and its measurement; None for a family not seen yet."""
        fold = self.fold_seconds(family, prior, solo)
        if fold is None:
            return None
        measures = [s.measure for s in self.seen[family] if s.measure is not None]
        return self.n_folds * fold + (_median(measures) if measures else 0.0)

    def least_trial_seconds(self, family: str) -> float | None:
        """The family's cheapest trial so far beside the others (its fastest fold): what one more trial of it costs
        at the least."""
        seen = self.seen.get(family)
        if not seen:
            return None
        return min(s.fold * (self.speedup if s.solo else 1.0) for s in seen) * self.n_folds

    def calibrated_fold(self, prior: float | None, families=None) -> float | None:
        """``prior`` scaled by the median ratio of measured to prior seconds over the trials of ``families`` (all
        families when None); None with fewer than three such trials."""
        ratios = [s.fold * (self.speedup if s.solo else 1.0) / s.prior
                  for family, seen in self.seen.items() if families is None or family in families
                  for s in seen if s.prior]
        if not prior or len(ratios) < 3:
            return None
        return prior * _median(ratios)


class TrialTooSlow(RuntimeError):
    """A trial (or a stacking step) stopped because it would not finish within its time."""


class TrialGuard:
    """The deadline of one trial: checked before every fold and, for boosting libraries, after every round.

    ``deadline``: the clock time by which the trial must be done, or a function returning it (the trials' deadline
    moves as the search learns what its end game will cost). The trial is stopped once it passes the deadline, or as
    soon as it is projected to. ``exempt``: a function that is true while the deadline does not apply (the search has
    no scored trial yet: the first model is always finished).
    """

    def __init__(self, clock, deadline, n_folds: int, exempt=lambda: False, start: float | None = None):
        self.clock, self.n_folds, self.exempt = clock or time.perf_counter, n_folds, exempt
        self._deadline = deadline
        self.start = self.clock() if start is None else start
        self.fold_seconds: list[float] = []
        self.fold_start = self.start
        self.stopped: str | None = None
        self.fold_estimate: float | None = None  # projected seconds of the fold a boosting callback stopped
        self._marks: list[tuple[float, float]] = []  # (time, share of rounds) at the fold's latest callbacks
        self._curve: list[tuple[float, float]] = []  # (share of rounds, seconds into the fold) at all of them
        self._profile: list[tuple[float, float]] = []  # the same for the last fold done
        self._fold_projection: float | None = None  # the current fold's projected seconds, from its rounds
        self._in_fold = False

    def deadline(self) -> float:
        return self._deadline() if callable(self._deadline) else self._deadline

    def begin_fold(self) -> None:
        """Before a fold: stop if the remaining folds, at the mean time of those done, cannot finish in time."""
        now = self.clock()
        if self.fold_seconds and not self.exempt():
            left = self.n_folds - len(self.fold_seconds)
            if now + left * sum(self.fold_seconds) / len(self.fold_seconds) > self.deadline():
                raise TrialTooSlow(f"stopped after {len(self.fold_seconds)} of {self.n_folds} folds: the rest "
                                   "would not finish in the time left")
        self.fold_start, self._marks, self._curve, self._fold_projection, self._in_fold = now, [], [], None, True

    def end_fold(self) -> None:
        self.fold_seconds.append(self.clock() - self.fold_start)
        self._profile, self._in_fold = self._curve, False

    def pace(self) -> float | None:
        """Seconds of one fold, as far as this trial has measured it: the mean of its folds, or the projection of the
        fold a boosting callback stopped."""
        if self.fold_seconds:
            return sum(self.fold_seconds) / len(self.fold_seconds)
        return self.fold_estimate

    def projected_end(self) -> float | None:
        """When the trial is projected to end, from its folds and the current fold's rounds; None before either
        says anything (no fold done, and not a boosting fit with a tenth of its rounds done)."""
        now = self.clock()
        done = len(self.fold_seconds)
        per = sum(self.fold_seconds) / done if done else self._fold_projection
        if per is None:
            return None
        if not self._in_fold:
            return now + per * (self.n_folds - done)
        current = self._fold_projection if self._fold_projection is not None else per
        return now + max(current - (now - self.fold_start), 0.0) + per * max(self.n_folds - done - 1, 0)

    def progress(self, fraction: float) -> str | None:
        """Called by a boosting callback with the share of this fold's rounds done; a reason to stop, or None.

        The rest of the fold is projected at the pace of its latest ``MIN_PROGRESS`` of rounds: rounds get cheaper as
        the trees shrink, so the pace since the first round overstates them (and the time before the first callback,
        preprocessing and binning the columns, is not taken for slow rounds). With folds done, the later folds are
        expected to take their mean time (a fold slowed down by the trials beside it does not condemn the others).
        Before any fold is done, the projection is an upper bound that only decides whether this fold can finish;
        the trial is also stopped when later folds no longer than this one so far could not finish in time. With a
        boosting fold done, the rest of this one is expected to take what the rest of that one did, scaled by how
        this fold's pace compares with it so far."""
        if self.stopped is not None:
            return self.stopped
        now = self.clock()
        elapsed = now - self.fold_start
        marks = self._marks
        marks.append((now, fraction))
        self._curve.append((fraction, elapsed))
        fold = left = None
        before = self._profile_at(fraction)
        if before is not None and before[0] > 0:
            left = elapsed / before[0] * before[1]
            fold = self._fold_projection = elapsed + left
        elif fraction - marks[0][1] >= MIN_PROGRESS:
            i = max(bisect_right([f for _, f in marks], fraction - MIN_PROGRESS) - 1, 0)
            t0, f0 = marks[i]  # the latest mark at least MIN_PROGRESS of the rounds ago
            left = (now - t0) / (fraction - f0) * (1 - fraction)
            fold = self._fold_projection = elapsed + left
            del marks[:i]  # earlier marks are not needed again
        if self.exempt():
            return None
        deadline = self.deadline()
        rest = self.n_folds - len(self.fold_seconds) - 1
        if now > deadline:
            self.stopped = "stopped at the deadline"
        elif self.fold_seconds:
            later = sum(self.fold_seconds) / len(self.fold_seconds)
            if fold is not None and now + left + later * rest > deadline:
                self.stopped = "stopped early: it would not finish in the time left"
        elif (fold is not None and now + left > deadline) or now + elapsed * rest > deadline:
            self.stopped = "stopped early: it would not finish in the time left"
        if self.stopped and not self.fold_seconds:  # with no pace yet, at least what the fold took so far
            self.fold_estimate = fold if fold is not None else now - self.fold_start
        return self.stopped

    def _profile_at(self, fraction: float) -> tuple[float, float] | None:
        """(seconds the last fold done took to reach ``fraction`` of its rounds, seconds it took after that), or None
        without such a fold (none done, or not a boosting fit)."""
        curve = self._profile
        if len(curve) < 2 or not curve[0][0] <= fraction <= curve[-1][0]:
            return None
        i = bisect_right([f for f, _ in curve], fraction)
        (f0, t0), (f1, t1) = curve[max(i - 1, 0)], curve[min(i, len(curve) - 1)]
        at = t0 if f1 == f0 else t0 + (t1 - t0) * (fraction - f0) / (f1 - f0)
        return at, self.fold_seconds[-1] - at

    # ------------------------------------------------------------------ boosting callbacks
    def fit_params(self, pipeline) -> dict:
        """Fit parameters that make the pipeline's last step (a LightGBM, XGBoost or CatBoost model) check this
        guard after every boosting round; {} for any other model. Call ``release`` after the fit."""
        name, est = _last_step(pipeline)
        prefix = f"{name}__" if name else ""
        module = type(est).__module__
        if module.startswith("lightgbm"):
            return {f"{prefix}callbacks": [_LightGBMStop(self)]}
        if module.startswith("catboost"):
            return {f"{prefix}callbacks": [_CatBoostStop(self, est.get_param("iterations") or 1000)]}
        if module.startswith("xgboost"):
            est.set_params(callbacks=[_xgboost_stop(self, est.get_params().get("n_estimators") or 100)])
        return {}

    def release(self, pipeline) -> None:
        """Remove what ``fit_params`` attached: a fitted XGBoost model keeps its callbacks, and must not be saved
        with them. Call it whether or not the fit succeeded."""
        est = _last_step(pipeline)[1]
        if type(est).__module__.startswith("xgboost") and est.get_params().get("callbacks"):
            est.set_params(callbacks=None)

    def check(self) -> None:
        """After a fit: raise TrialTooSlow if a callback stopped it (a model cut short is not the configuration
        that was asked for, so it is never scored)."""
        if self.stopped:
            raise TrialTooSlow(self.stopped)

    def fit(self, pipeline, X, y) -> None:
        """One guarded fit of ``pipeline`` (one fold): ``begin_fold``, the fit with the boosting callbacks,
        ``release``, ``check`` and ``end_fold``."""
        self.begin_fold()
        params = self.fit_params(pipeline)
        try:
            pipeline.fit(X, y, **params)
        finally:
            self.release(pipeline)
        self.check()
        self.end_fold()


def _last_step(model) -> tuple[str, object]:
    """(step name, estimator) of a pipeline's last step; ("", model) for a bare estimator."""
    steps = getattr(model, "steps", None)
    return tuple(steps[-1]) if steps else ("", model)


class _LightGBMStop:
    order = 30  # after LightGBM's own callbacks

    def __init__(self, guard: TrialGuard):
        self.guard = guard

    def __call__(self, env) -> None:
        total = max(1, env.end_iteration - env.begin_iteration)
        why = self.guard.progress((env.iteration - env.begin_iteration + 1) / total)
        if why:
            raise TrialTooSlow(why)

    def __deepcopy__(self, memo):
        return self


class _CatBoostStop:
    def __init__(self, guard: TrialGuard, rounds: int):
        self.guard, self.rounds = guard, rounds

    def after_iteration(self, info) -> bool:  # False stops the training
        return self.guard.progress((info.iteration + 1) / self.rounds) is None

    def __deepcopy__(self, memo):
        return self


def _xgboost_stop(guard: TrialGuard, rounds: int):
    from xgboost.callback import TrainingCallback

    class _XGBoostStop(TrainingCallback):
        def after_iteration(self, model, epoch, evals_log) -> bool:  # True stops the training
            return guard.progress((epoch + 1) / rounds) is not None

        def __deepcopy__(self, memo):  # XGBoost copies its callbacks; the copy must report to the same guard
            return self

    return _XGBoostStop()
