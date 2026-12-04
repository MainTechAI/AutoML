"""How a search divides its time budget (issue #165).

The budget covers the whole ``fit``. Before this module, a trial was only checked between its cross-validation folds
against a deadline at 95% of the budget, so one slow fold could run far past it (micro-mass: a single CatBoost fold
ended four minutes after the budget), and the search could spend most of its time on two expensive configurations.

* **Cheap before expensive.** ``order_by_cost``: when the first configurations would take more than
  ``ORDER_SHARE`` of the time for trials, they run cheapest first, by ``prior_seconds`` (a per-family prior fitted
  on the portfolio's own timings, see benchmarks/portfolio/cost_prior.py). Otherwise their curated order is kept.
* **A time limit per trial.** ``trial_limit``: the time left for trials, shared among the attempts still wanted
  (``TARGET_CANDIDATES`` minus those finished or running), never below ``MIN_TRIAL_SHARE`` of the budget.
* **Enforced where it can be.** ``TrialGuard``: before every fold, a trial whose remaining folds cannot finish by
  its limit (plus ``SLACK`` of it, never past the hard deadline) is stopped; inside a fold, the boosting libraries
  (LightGBM, XGBoost, CatBoost) are stopped by a callback after the round that passes it or is projected to. Every
  other model fits a fold in one call that cannot be interrupted from a thread, so its overrun is bounded by one
  fold. A process per trial would make that a hard bound too, at the cost of copying the data to it and of
  pausing (AutoML Studio suspends the search's process); it was not done.
"""
from __future__ import annotations

import math
import time

TARGET_CANDIDATES = 8      # scored trials a search should end with; the per-trial limit shares the time among them
MIN_TRIAL_SHARE = 0.05     # a trial's limit is never below this share of the budget (15 s of 300 s)
SLACK = 0.25               # a trial is stopped early only when projected to pass its limit by this share of it
MIN_PROGRESS = 0.1         # ... and only once a tenth of a fold's boosting rounds have run since its first round
AFTER_TRIALS_SHARE = {True: 0.1, False: 0.05}  # no trial starts later than this share of the budget (with
                           # stacking, without) plus the end game's estimate before the budget's end
ORDER_SHARE = 0.25         # cheapest first when the first configurations would take more than this share of the
                           # time for trials (the prior is rough, and the order costs nothing when all of them fit)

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
    without a prior (the extra and neural families). Only its ratios between configurations are used."""
    coef = COST_PRIOR.get(model)
    if coef is None:
        return None
    key, default = TREES.get(model, (None, 1))
    trees = float((params or {}).get(key, default) or default) / default if key else 1.0
    groups = n_classes if n_classes > 2 else 1
    c, a_rows, a_feat, a_cls, a_trees = coef
    return math.exp(c + a_rows * math.log(max(n_rows, 1)) + a_feat * math.log(max(n_features, 1))
                    + a_cls * math.log(groups) + a_trees * math.log(max(trees, 1e-3)))


def order_by_cost(configs: list, costs: list, available: float) -> tuple[list, bool]:
    """``configs`` cheapest first (a stable sort; a config without a cost keeps the median cost) when their summed
    cost exceeds ``available``, else unchanged. Returns (configs, whether they were reordered)."""
    known = sorted(c for c in costs if c is not None)
    if not known:
        return list(configs), False
    fill = known[len(known) // 2]
    costs = [fill if c is None else c for c in costs]
    if sum(costs) <= available:
        return list(configs), False
    order = sorted(range(len(configs)), key=lambda i: costs[i])
    return [configs[i] for i in order], order != list(range(len(configs)))


def trial_limit(remaining: float, budget: float, parallel: int, attempts: int, running: int) -> float:
    """Seconds a trial that starts now may take: the time left for trials (``remaining``) shared among the trials
    still wanted, ``TARGET_CANDIDATES`` minus the ``attempts`` already finished (scored or not) and the trials
    ``running`` beside it, ``parallel`` at a time; at least ``MIN_TRIAL_SHARE`` of the budget."""
    wanted = max(1, TARGET_CANDIDATES - attempts - running)
    rounds = math.ceil(wanted / max(1, parallel))
    return max(max(remaining, 0.0) / rounds, MIN_TRIAL_SHARE * budget)


class TrialTooSlow(RuntimeError):
    """A trial (or a stacking step) stopped because it would not finish within its time."""


class TrialGuard:
    """The time limit of one trial: checked before every fold and, for boosting libraries, after every round.

    ``end``: the clock time by which the trial should be done; it is stopped once it passes ``end`` by more than
    ``SLACK`` of its limit, or ``latest`` (the search's hard deadline), whichever is first (``stop_at``), or as soon
    as it is projected to pass that. ``exempt``: a function that is true while the limit does not apply (the search
    has no scored trial yet: the first model is always finished, as before).
    """

    def __init__(self, clock, end: float, n_folds: int, exempt=lambda: False, start: float | None = None,
                 latest: float = float("inf")):
        self.clock, self.end, self.n_folds, self.exempt = clock or time.perf_counter, end, n_folds, exempt
        self.start = self.clock() if start is None else start
        self.stop_at = min(end + SLACK * max(end - self.start, 0.0), latest)
        self.fold_seconds: list[float] = []
        self.fold_start = self.start
        self.stopped: str | None = None
        self.fold_estimate: float | None = None  # projected seconds of the fold a boosting callback stopped
        self._mark: tuple[float, float] | None = None  # (time, share of rounds) at the fold's first callback

    def begin_fold(self) -> None:
        """Before a fold: stop if the remaining folds, at the mean time of those done, cannot finish in time."""
        now = self.clock()
        if self.fold_seconds and not self.exempt():
            left = self.n_folds - len(self.fold_seconds)
            if now + left * sum(self.fold_seconds) / len(self.fold_seconds) > self.stop_at:
                raise TrialTooSlow(f"stopped after {len(self.fold_seconds)} of {self.n_folds} folds: the rest "
                                   "would not finish within its time limit")
        self.fold_start, self._mark = now, None

    def end_fold(self) -> None:
        self.fold_seconds.append(self.clock() - self.fold_start)

    def progress(self, fraction: float) -> str | None:
        """Called by a boosting callback with the share of this fold's rounds done; a reason to stop, or None.

        The pace of the rounds is measured from the first callback of the fold, so the time spent before it
        (preprocessing, binning the columns) is not taken for slow rounds. The folds after this one are expected to
        take the mean time of the folds already done, when there are any: a fold slowed down by the trials
        running beside it does not condemn the others."""
        if self.stopped is None and not self.exempt():
            now = self.clock()
            if self._mark is None:
                self._mark = (now, fraction)
            t0, f0 = self._mark
            fold = None
            if now > self.stop_at:
                self.stopped = "stopped at its time limit"
            elif fraction - f0 >= MIN_PROGRESS:
                left = (now - t0) / (fraction - f0) * (1 - fraction)
                fold = now - self.fold_start + left
                later = sum(self.fold_seconds) / len(self.fold_seconds) if self.fold_seconds else fold
                if now + left + later * (self.n_folds - len(self.fold_seconds) - 1) > self.stop_at:
                    self.stopped = "stopped early: it would not finish within its time limit"
            if self.stopped and not self.fold_seconds:  # with no pace yet, at least what the fold took so far
                self.fold_estimate = fold if fold is not None else now - self.fold_start
        return self.stopped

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
