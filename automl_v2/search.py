"""AutoMLClassifier and AutoMLRegressor: a compact reference design for the model-selection core.

What changed vs. ``auto_ml/auto.py`` and why:

* Every preprocessing step (encoding, imputation, scaling, *resampling*) lives in a
  Pipeline fitted inside each CV fold. The old code resampled the full dataset first
  and then cross-validated, so CV scores were measured on synthetic / cleaned rows.
* Stratified, shuffled K-fold. Each trial keeps its out-of-fold (OOF) probabilities
  and its K fold models. The fold models form a bagged predictor, so what is
  returned is *fitted* and is exactly what was validated (the old code returned
  unfitted estimators in CV mode).
* Optuna TPE over a conditional space, warm-started with a default portfolio
  (zero-shot configs evaluated first) plus optional user/meta-learned configs.
* Model requirements (size, latency, minimum score) are real constraints for the
  sampler and are never mixed into the loss with a magic 999.
* Greedy ensemble selection on OOF predictions instead of re-cross-validating
  Voting/Stacking over every trial.
* Optional decision-threshold tuning for binary label metrics.
* Regression (``AutoMLRegressor``) uses the same search, ensembling and stacking: every prediction matrix
  then has one column (the predicted number) instead of one per class, the folds are stratified on quantile
  bins of the target, and the metrics are RMSE, MAE or R^2.
"""
from __future__ import annotations

import contextlib
import io
import json
import os
import threading
import time
import warnings
from dataclasses import dataclass, field, replace

import joblib
import numpy as np
import optuna
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score, log_loss, matthews_corrcoef,
                             mean_absolute_error, mean_squared_error, r2_score, roc_auc_score)
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import LabelEncoder
from threadpoolctl import threadpool_limits

from .budget import (BESIDE_SLOWDOWN, END_GAME_MARGIN, ENSEMBLE_MEMBERS, FLOOR, INTERRUPTIBLE, MAX_PROPOSALS,
                     ORDER_SHARE, STACK_SHARE, STEER_AFTER, Pace, TrialGuard, TrialTooSlow, cheapest_first,
                     floor_share, prior_seconds)
from .ensemble import caruana_selection
from .preprocessing import (category_labels, high_cardinality_columns, make_preprocessor, make_sampler,
                            native_categorical_mask, plain_numbers, split_columns, without_infinite)
from .spaces import Context, default_registry

AUTO_PORTFOLIO_SECONDS = 900  # portfolio="auto": learned portfolio from this budget up
LABEL_METRICS = {"accuracy", "balanced_accuracy", "f1", "f1_macro", "mcc"}
PROBA_METRICS = {"roc_auc", "log_loss"}
REGRESSION_METRICS = {"rmse", "mae", "r2"}
# Scores are greater-is-better inside the search (errors are negated); these are lower-is-better when shown.
LOWER_IS_BETTER = {"log_loss", "rmse", "mae"}
THRESHOLD_BYTES = 8  # a saved model grows by this when its threshold_ goes from None to a float (pickle: 1 -> 9 bytes)
# Times scoring an out-of-fold matrix: real time even when the search runs on an injected clock, as ensemble selection
# scores every candidate in every round without reading the search's clock (tests replace it).
work_clock = time.perf_counter


def score_regression(metric: str, y: np.ndarray, pred: np.ndarray) -> float:
    """Greater-is-better score of predicted numbers (an (n,) vector or an (n, 1) matrix): RMSE and MAE negated."""
    pred = np.asarray(pred, dtype=float).reshape(len(y), -1)[:, 0]
    if not np.isfinite(pred).all():
        raise ValueError("predictions contain NaN or infinite values")
    if metric == "rmse":
        return -float(np.sqrt(mean_squared_error(y, pred)))
    if metric == "mae":
        return -float(mean_absolute_error(y, pred))
    if metric == "r2":
        return float(r2_score(y, pred))
    raise ValueError(f"unsupported metric {metric!r}")


def score_matrix(metric: str, y: np.ndarray, m: np.ndarray, threshold: float | None = None) -> float:
    """Greater-is-better score of a prediction matrix: class probabilities, or one column of numbers."""
    if metric in REGRESSION_METRICS:
        return score_regression(metric, y, m)
    return score_proba(metric, y, m, threshold)


def regression_folds(X, y: np.ndarray, k: int, random_state: int) -> list:
    """K-fold for a numeric target, stratified on quantile bins so every fold sees the whole range of values
    (plain shuffled K-fold when the data are too small for that)."""
    n_bins = int(min(10, len(y) // max(k, 1)))
    if n_bins >= 2:
        bins = pd.qcut(pd.Series(y).rank(method="first"), n_bins, labels=False)
        if np.bincount(bins).min() >= k:
            return list(StratifiedKFold(k, shuffle=True, random_state=random_state).split(X, bins))
    return list(KFold(k, shuffle=True, random_state=random_state).split(X))


def score_proba(metric: str, y: np.ndarray, proba: np.ndarray, threshold: float | None = None) -> float:
    """Greater-is-better score from a probability matrix."""
    if not np.isfinite(proba).all():  # argmax and >= would read NaN as a decision and give it a normal score
        raise ValueError("predicted probabilities contain NaN or infinite values")
    if metric == "roc_auc":
        return roc_auc_score(y, proba[:, 1]) if proba.shape[1] == 2 else \
            roc_auc_score(y, proba, multi_class="ovr", labels=np.arange(proba.shape[1]))
    if metric == "log_loss":
        return -log_loss(y, np.clip(proba, 1e-15, 1), labels=np.arange(proba.shape[1]))
    pred = (proba[:, 1] >= threshold).astype(int) if threshold is not None else proba.argmax(1)
    if metric == "accuracy":
        return accuracy_score(y, pred)
    if metric == "balanced_accuracy":
        return balanced_accuracy_score(y, pred)
    if metric == "f1":
        return f1_score(y, pred)
    if metric == "f1_macro":
        return f1_score(y, pred, average="macro")
    if metric == "mcc":
        return matthews_corrcoef(y, pred)
    raise ValueError(f"unsupported metric {metric!r}")


def _predictions(model, X, n_classes: int, regression: bool = False) -> np.ndarray:
    """Class probabilities (see ``_proba``), or for regression the predicted numbers as one column."""
    if regression:
        return np.asarray(model.predict(X), dtype=float).reshape(-1, 1)
    return _proba(model, X, n_classes)


def _proba(model, X, n_classes: int) -> np.ndarray:
    """predict_proba with columns aligned to 0..n_classes-1 even if a fold missed a class."""
    p = model.predict_proba(X)
    if p.shape[1] == n_classes:
        return p
    out = np.zeros((p.shape[0], n_classes))
    out[:, np.asarray(model.classes_, dtype=int)] = p
    return out


class BaggedModel:
    """Average of the K fold models of one configuration. ``predict_proba`` returns the prediction matrix:
    class probabilities, or for regression one column of predicted numbers."""

    def __init__(self, models, n_classes, regression: bool = False):
        self.models, self.n_classes, self.regression = models, n_classes, regression

    def predict_proba(self, X):
        reg = getattr(self, "regression", False)  # models saved before regression existed
        return np.mean([_predictions(m, X, self.n_classes, reg) for m in self.models], axis=0)


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def stack_features(probas: list[np.ndarray], regression: bool = False) -> np.ndarray:
    """Level-2 inputs: the logits of each base model's probabilities (one column per class; binary: class 1),
    or for regression each base model's predicted numbers."""
    if regression:
        return np.hstack(probas)
    return np.hstack([_logit(p[:, 1:] if p.shape[1] == 2 else p) for p in probas])


def nested_fits(folds: list) -> list[tuple[np.ndarray, list[tuple[int, np.ndarray]]]]:
    """The base-model refits behind leak-free level-2 inputs: [(training rows, [(outer fold, rows to predict)])].

    The level-2 model that is scored on outer fold k may only be trained on base predictions made without the
    labels of fold k's validation rows. The trials' own out-of-fold predictions are not: the model that predicted
    a training row of fold k was fitted on the other folds, fold k's validation rows included. So each base is
    cross-fitted again inside the training rows of every outer fold. The inner folds are the other outer folds:
    the model fitted without folds j and k serves both (it predicts fold j for outer fold k and fold k for outer
    fold j), which makes K(K-1)/2 refits per base instead of K(K-1). With two folds there is no third one to
    train on, so each validation half is split in two (four refits, each on a quarter of the rows).
    """
    blocks = [(k, va) for k, (_, va) in enumerate(folds)]
    if len(folds) == 2:
        blocks = [(k, part) for k, va in blocks for part in (va[0::2], va[1::2])]
    fits: dict[tuple, list] = {}
    for k in range(len(folds)):
        inner = [i for i, (f, _) in enumerate(blocks) if f != k]
        for b in inner:
            fits.setdefault(tuple(i for i in inner if i != b), []).append((k, blocks[b][1]))
    return [(np.sort(np.concatenate([blocks[i][1] for i in train])), predict) for train, predict in fits.items()]


class StackedModel:
    """A level-2 model trained on the out-of-fold predictions of level-1 bagged models.

    ``with_features``: the level-2 model also sees the original columns (the logits are added as extra
    columns of the frame it receives); otherwise it sees only the level-1 logits.
    """

    def __init__(self, bases, l2_models, n_classes, with_features, regression: bool = False):
        self.bases, self.l2_models, self.n_classes, self.with_features = bases, l2_models, n_classes, with_features
        self.regression = regression

    def l2_input(self, X: pd.DataFrame, Z: np.ndarray):
        if not self.with_features:
            return Z
        zcols = [f"z{i}" for i in range(Z.shape[1])]
        return pd.concat([X.reset_index(drop=True), pd.DataFrame(Z, columns=zcols)], axis=1)

    def predict_proba(self, X):
        reg = getattr(self, "regression", False)
        Z = stack_features([b.predict_proba(X) for b in self.bases], reg)
        inp = self.l2_input(X, Z)
        return np.mean([_predictions(m, inp, self.n_classes, reg) for m in self.l2_models], axis=0)


def release_memory() -> None:
    """Return freed heap memory to the OS (glibc). Threads each get a malloc arena, and without this a
    search that repeatedly allocates and frees large models grows its resident size until it is killed."""
    try:
        import ctypes
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except (OSError, AttributeError):
        pass


def _internal_names(n: int) -> list[str]:
    return [f"f{i}" for i in range(n)]


def threshold_candidates(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    """The decision thresholds worth trying for the probabilities ``p`` of class 1.

    Quantiles of all rows alone stop at the most confident 1%: with fewer positive rows than that, even a perfect
    ranking got a threshold that called most of its positives wrong. So also quantiles of the positive rows, and 0.5."""
    grids = [np.quantile(p, np.linspace(0.01, 0.99, 99)), [0.5]]
    if (y == 1).any():
        grids.append(np.quantile(p[y == 1], np.linspace(0, 1, 101)))
    return np.unique(np.concatenate(grids))


def best_threshold(y: np.ndarray, p: np.ndarray, score) -> float:
    """The candidate with the best ``score(threshold)``; of equally good ones the one nearest to 0.5."""
    return float(max(threshold_candidates(y, p), key=lambda t: (score(t), -abs(t - 0.5))))


class FittedPredictor:
    """Everything prediction needs and nothing else: this is the object ``save()`` writes.

    It holds no Optuna study, search registry or OOF matrices, so it pickles, and it is
    also the object whose size and single-row latency are checked against the limits.
    Columns are matched by name when the model was trained on a DataFrame.
    """

    def __init__(self, feature_names, num, cat, members, label_encoder, threshold, steps=(), regression=False):
        self.regression = regression                     # predict() returns numbers; no classes or probabilities
        self.steps = list(steps)                         # feature steps applied to raw rows first (e.g. TextCategorizer)
        self.feature_names_in_ = feature_names          # original DataFrame labels, or None for arrays
        self.n_features_in_ = len(num) + len(cat)
        self.num_, self.cat_ = num, cat                  # internal names f0..f{n-1}
        self.members = members                           # [(weight, BaggedModel)]
        self.label_encoder_ = label_encoder
        self.threshold_ = threshold
        self.plain_inputs = True                         # trained on plain_numbers / category_labels, see _align

    @property
    def classes_(self):
        if getattr(self, "regression", False):
            raise AttributeError("a regression model has no classes")
        return self.label_encoder_.classes_

    def _align(self, X) -> pd.DataFrame:
        if isinstance(X, pd.DataFrame) and self.feature_names_in_ is not None:
            dup = X.columns[X.columns.duplicated()].unique().tolist()
            if dup:
                raise ValueError(f"duplicate columns in X: {dup}")
            missing = [c for c in self.feature_names_in_ if c not in X.columns]
            if missing:
                raise ValueError(f"X is missing columns the model was trained on: {missing}")
            X = X.loc[:, self.feature_names_in_]         # by label, so column order does not matter
        plain = getattr(self, "plain_inputs", False)     # models saved by 2.8.0 and earlier have no such mark
        if plain and isinstance(X, pd.DataFrame):
            X = plain_numbers(X)
        values = X.to_numpy(dtype=object) if isinstance(X, pd.DataFrame) else np.asarray(X, dtype=object)
        if values.ndim != 2 or values.shape[1] != self.n_features_in_:
            raise ValueError(f"X has {values.shape[-1]} columns, the model expects {self.n_features_in_}")
        X = pd.DataFrame(values, columns=_internal_names(self.n_features_in_))
        for c in self.num_:
            X[c] = pd.to_numeric(X[c], errors="coerce")
        for c in self.cat_:
            X[c] = category_labels(X[c]) if plain else X[c].astype("object").where(X[c].notna(), None)
        return without_infinite(X, self.num_) if plain else X

    def _raw(self, X) -> np.ndarray:
        """The ensemble's prediction matrix (probabilities, or one column of numbers for regression)."""
        for step in getattr(self, "steps", ()):  # models saved before feature steps existed have none
            X = step.transform(X)
        X = self._align(X)
        return sum(w * b.predict_proba(X) for w, b in self.members)

    def predict_proba(self, X):
        if getattr(self, "regression", False):
            raise AttributeError("a regression model predicts numbers: use predict()")
        return self._raw(X)

    def predict(self, X):
        p = self._raw(X)
        if getattr(self, "regression", False):
            return p[:, 0]
        idx = (p[:, 1] >= self.threshold_).astype(int) if self.threshold_ is not None else p.argmax(1)
        return self.label_encoder_.inverse_transform(idx)


class _ByteCounter(io.RawIOBase):
    """Write-only sink that only counts bytes, so measuring a model's size needs no second copy of it."""

    def __init__(self):
        self.n = 0

    def writable(self):
        return True

    def write(self, b):
        self.n += len(b)
        return len(b)

    def tell(self):  # joblib pads arrays to aligned offsets, so it must see the position a file would have
        return self.n


def serialized_bytes(obj) -> int:
    sink = _ByteCounter()
    joblib.dump(obj, sink)
    return sink.n


def available_memory_bytes() -> int:
    """Memory this process may use: cgroup limit, then the Slurm allocation, then free system memory.

    Inside containers and Slurm job steps psutil reports the whole node (e.g. 800 GB for a 16 GB step).
    """
    for path in ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"):
        try:
            v = open(path).read().strip()
            if v.isdigit() and int(v) < 1 << 50:
                return int(v)
        except OSError:
            pass
    if int(os.environ.get("SLURM_MEM_PER_NODE") or 0) > 0:  # 0 is Slurm's "all the memory of the node"
        return int(os.environ["SLURM_MEM_PER_NODE"]) * 1024 ** 2
    if int(os.environ.get("SLURM_MEM_PER_CPU") or 0) > 0:
        cpus = int(os.environ.get("SLURM_CPUS_PER_TASK") or os.environ.get("SLURM_CPUS_ON_NODE") or 1)
        return int(os.environ["SLURM_MEM_PER_CPU"]) * cpus * 1024 ** 2
    try:
        import psutil
        return int(psutil.virtual_memory().available)
    except ImportError:
        return 8 * 1024 ** 3


class TrialTooLarge(RuntimeError):
    pass


def measure_artifact(obj, X_row, repeats: int = 5) -> tuple[int, float]:
    """(bytes as written by joblib.dump, median end-to-end single-row prediction ms)."""
    size = serialized_bytes(obj)
    run = getattr(obj, "_raw", None) or obj.predict_proba
    run(X_row)  # warm-up
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        run(X_row)
        times.append((time.perf_counter() - t0) * 1000)
    return size, float(np.median(times))


@dataclass
class TrialRecord:
    number: int
    model: str
    params: dict
    score: float
    fit_seconds: float
    size_bytes: int
    latency_ms: float
    feasible: bool
    source: str
    oof: np.ndarray | None = field(default=None, repr=False)
    bagged: BaggedModel | None = field(default=None, repr=False)
    measure_seconds: float = 0.0  # time to measure its size and latency; the final model is measured the same way
    beside: bool = False  # measured and scored while other trials ran beside it (slower than in the end game)


class AutoMLClassifier:
    task = "classification"

    def __init__(self, time_budget: float = 300, metric: str = "roc_auc", n_folds: int = 5,
                 models: list[str] | None = None, imbalance: str | None = None,
                 max_model_bytes: int | None = None, max_predict_ms: float | None = None,
                 min_score: float | None = None, warm_start: list[dict] | None = None,
                 ensemble_size: int = 50, top_k: int = 25, tune_threshold: bool | str = "auto",
                 memory_limit_bytes: int | None = None, callback=None, n_parallel: int | str = "auto",
                 stacking: bool = True, portfolio: str | list = "auto",
                 text_features="auto", text_method: str = "tfidf", text_embedder=None, text_dims: int = 32,
                 high_cardinality: str = "target", feature_steps=None, clock=None,
                 random_state: int = 0, n_jobs: int = 1, verbose: bool = False):
        """memory_limit_bytes: memory for fitted models during the search; default a quarter of the memory
        available to the process. A trial whose fold models exceed it is stopped and recorded as failed,
        and only the best models that fit in it together are kept as ensemble candidates.
        n_parallel: trials run at the same time ("auto": up to 4 when n_jobs >= 4); cores are split between them.
        stacking: also fit level-2 models on the best trials' out-of-fold predictions; ensemble selection
        decides whether they are used.
        text_features: free-text columns ("auto": detected, see automl_v2.text; a list of column labels or
        positions; None: treat them as categories). text_method: "tfidf" (TF-IDF + SVD) or "embedding" (a
        pretrained sentence-embedding model run locally, ``text_embedder``: "fast", "balanced", "best" or a
        spec, see automl_v2.text.make_embedder). text_dims: features per text column.
        high_cardinality: "target" (categoricals with more than 64 levels get frequency + target encoding) or
        "ordinal" (integer codes / capped one-hot like the other categoricals).
        feature_steps: fitted objects with ``transform(DataFrame) -> DataFrame`` applied to the raw rows before
        everything else, in training and in the saved predictor (e.g. automl_v2.text.TextCategorizer).
        clock: a function returning seconds, used for the time budget and trial times instead of
        time.perf_counter. An app that can pause a search passes a clock that stands still while it is paused,
        so a pause does not use up the budget (AutoML Studio does)."""
        self.time_budget, self.metric, self.n_folds = time_budget, metric, n_folds
        self.models, self.imbalance = models, imbalance
        self.max_model_bytes, self.max_predict_ms, self.min_score = max_model_bytes, max_predict_ms, min_score
        self.warm_start = warm_start or []
        self.ensemble_size, self.top_k, self.tune_threshold = ensemble_size, top_k, tune_threshold
        self.random_state, self.n_jobs, self.verbose = random_state, n_jobs, verbose
        self.memory_limit_bytes = memory_limit_bytes
        self.callback = callback  # called with each TrialRecord, e.g. to stream progress to a UI
        self.n_parallel, self.stacking, self.portfolio = n_parallel, stacking, portfolio
        self.text_features, self.text_method, self.text_embedder = text_features, text_method, text_embedder
        self.text_dims, self.high_cardinality = text_dims, high_cardinality
        self.feature_steps = list(feature_steps or [])
        self.clock = clock

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _to_frame(X, cat_features) -> tuple[pd.DataFrame, list | None, list[int]]:
        """Copy X with internal column names f0..f{n-1}.

        Returns (frame, original DataFrame labels or None, categorical positions).
        ``cat_features`` entries that are ints are positions; others are column labels.
        """
        feature_names = None
        if isinstance(X, pd.DataFrame):
            if X.columns.duplicated().any():
                raise ValueError(f"duplicate columns in X: {X.columns[X.columns.duplicated()].unique().tolist()}")
            feature_names = list(X.columns)
            X = plain_numbers(X).copy()
        else:
            X = pd.DataFrame(np.asarray(X))
        cat_pos = sorted({int(c) if isinstance(c, (int, np.integer)) else feature_names.index(c)
                          for c in (cat_features or [])})
        X.columns = _internal_names(X.shape[1])
        cat_names = {X.columns[i] for i in cat_pos}
        for c in X.columns:  # object columns that are really numeric (e.g. numpy object arrays)
            if c not in cat_names and pd.api.types.is_object_dtype(X[c]):
                conv = pd.to_numeric(X[c], errors="coerce")
                if conv.notna().sum() == X[c].notna().sum():
                    X[c] = conv
        for c in cat_names:
            X[c] = X[c].astype("object").where(X[c].notna(), None)
        return X, feature_names, cat_pos

    def _pipeline(self, spec, params, ctx: Context | None = None):
        from imblearn.pipeline import Pipeline
        steps = [("prep", self._preprocessor(spec.kind))]
        sampler = make_sampler(self.imbalance, self.random_state)
        if sampler is not None:
            steps.append(("sampler", sampler))
        steps.append(("model", spec.build(params, ctx or self.ctx_)))
        return Pipeline(steps)

    def _preprocessor(self, kind: str, extra_num=()):
        return make_preprocessor(kind, self.num_ + list(extra_num), self.cat_, self.high_, self.text_,
                                 self.text_params_, self.random_state, self.task)

    @property
    def object_columns_(self) -> list[str]:
        """Every non-numeric input column (the predictor aligns these as objects)."""
        return self.cat_ + self.high_ + self.text_

    def _measure(self, bagged: BaggedModel) -> tuple[int, float]:
        """Size and latency of this trial saved on its own, measured like the final predictor."""
        alone = FittedPredictor(self.feature_names_in_, self.num_, self.object_columns_, [(1.0, bagged)],
                                self.label_encoder_, None, self.feature_steps, self.regression_)
        return measure_artifact(alone, self.raw_row_)

    @property
    def regression_(self) -> bool:
        return self.task == "regression"

    def _score(self, y, m, threshold=None) -> float:
        return score_matrix(self.metric, y, m, threshold)

    def _now(self) -> float:
        return self.clock() if self.clock is not None else time.perf_counter()

    def _evaluate(self, name, params, X, y, folds, number, source, guard: TrialGuard | None = None,
                  ctx: Context | None = None) -> TrialRecord:
        """Cross-validate one configuration. ``guard`` holds the trial's deadline (see automl_v2.budget); without
        one the trial may run until the hard deadline, and the first trial of a search is always finished. ``ctx``:
        the context to build the model with (its thread count), if not the search's."""
        spec = self.registry_[name]
        pipe = self._pipeline(spec, params, ctx)
        oof = np.zeros((len(y), self.n_out_))
        fold_models = []
        t0 = self._now()
        if guard is None:
            guard = TrialGuard(self._now, self.hard_deadline_, len(folds), exempt=lambda: not self.records_, start=t0)
        held = 0
        for tr, va in folds:
            m = clone(pipe)
            try:
                guard.fit(m, X.iloc[tr], y[tr])
            except TrialTooSlow as e:
                raise TrialTooSlow(f"{name} {e}") from None
            oof[va] = _predictions(m, X.iloc[va], self.n_classes_, self.regression_)
            fold_models.append(m)
            held += serialized_bytes(m)
            share = self.memory_budget_ / self.parallel_
            if held > share:  # e.g. a fully grown forest on 100k rows, times 5 folds
                raise TrialTooLarge(f"{name} fold models need more than {share / 1e9:.2f} GB")
        fit_s = self._now() - t0
        bagged = BaggedModel(fold_models, self.n_classes_, self.regression_)
        t1 = self._now()
        size, latency = self._measure(bagged)
        t2 = self._now()
        measure_s = t2 - t1
        w = work_clock()
        score = self._score(y, oof)
        beside = ctx is None and self.parallel_ > 1  # a trial that runs alone is given its own context
        self.score_seconds_.append(work_clock() - w)  # what ensemble selection pays per candidate and round
        self._score_beside.append(beside)
        feasible = ((self.max_model_bytes is None or size <= self.max_model_bytes)
                    and (self.max_predict_ms is None or latency <= self.max_predict_ms)
                    and (self.min_score is None or score >= self.min_score))
        return TrialRecord(number, name, params, score, fit_s, size, latency, feasible, source, oof, bagged, measure_s,
                           beside)

    def _prune_memory(self):
        keep, used = [], 0
        for r in sorted((r for r in self.records_ if r.feasible and r.bagged is not None), key=lambda r: -r.score):
            if len(keep) < self.top_k and (not keep or used + r.size_bytes <= self.memory_budget_):
                keep.append(r)
                used += r.size_bytes
        keep_ids = {id(r) for r in keep}
        dropped = False
        for r in self.records_:
            if id(r) not in keep_ids and r.bagged is not None:
                r.oof, r.bagged = None, None
                dropped = True
        if dropped:
            release_memory()

    # ------------------------------------------------------------------ public API
    def _prepare(self, X, y, cat_features):
        """Shared by fit() and evaluate_config(): frame, labels, column types, context, registry and folds."""
        self.memory_budget_ = self.memory_limit_bytes or available_memory_bytes() // 4
        for name in ("max_model_bytes", "max_predict_ms"):
            limit = getattr(self, name)
            if limit is not None and not limit > 0:
                raise ValueError(f"{name} must be greater than 0 (None: no limit)")
        self.raw_row_ = X.iloc[:1] if isinstance(X, pd.DataFrame) else np.asarray(X)[:1]
        if self.feature_steps:
            if not isinstance(X, pd.DataFrame):
                raise ValueError("feature_steps need X as a DataFrame")
            for step in self.feature_steps:
                X = step.transform(X)
        X, self.feature_names_in_, cat_features = self._to_frame(X, cat_features)
        self.n_features_in_ = X.shape[1]
        if self.regression_:
            y = pd.to_numeric(pd.Series(np.asarray(y).ravel()), errors="coerce").to_numpy(dtype=float)
            if not np.isfinite(y).all():
                raise ValueError("y must be numbers (no missing, infinite or text values) for regression")
            self.label_encoder_ = None
            self.n_classes_, self.n_out_ = 0, 1
            self.target_std_ = float(np.std(y))  # only for reports (rashomon_report); the search does not use it
            if self.metric not in REGRESSION_METRICS:
                raise ValueError(f"metric must be one of {sorted(REGRESSION_METRICS)}")
            if self.imbalance is not None:
                raise ValueError("imbalance strategies are for classification")
        else:
            if pd.isna(np.asarray(y, dtype=object)).any():
                raise ValueError("y has missing values; leave those rows out")  # LabelEncoder makes NaN a class
            self.label_encoder_ = LabelEncoder().fit(y)
            y = self.label_encoder_.transform(y)
            self.classes_ = self.label_encoder_.classes_
            self.n_classes_ = self.n_out_ = len(self.classes_)
            if self.metric not in LABEL_METRICS | PROBA_METRICS:
                raise ValueError(f"metric must be one of {sorted(LABEL_METRICS | PROBA_METRICS)}")
            # Every trial would fail on these: say so now, not after the whole time budget.
            if self.n_classes_ < 2:
                raise ValueError("y needs at least two different classes")
            if self.metric == "f1" and self.n_classes_ > 2:
                raise ValueError("metric 'f1' is for two classes; use 'f1_macro'")
        self.num_, self.cat_ = split_columns(X, cat_features)
        self.text_ = self._text_columns(X)
        X = without_infinite(X, self.num_)
        self.cat_ = [c for c in self.cat_ if c not in self.text_]
        for c in self.cat_:
            X[c] = category_labels(X[c])
        self.high_ = [] if self.high_cardinality == "ordinal" else high_cardinality_columns(X, self.cat_)
        if self.high_cardinality not in ("target", "ordinal"):
            raise ValueError("high_cardinality must be 'target' or 'ordinal'")
        self.cat_ = [c for c in self.cat_ if c not in self.high_]
        self.text_params_ = dict(method=self.text_method, n_components=self.text_dims,
                                 embedder=self.text_embedder if self.text_method == "embedding" else None)
        n_jobs = self.n_jobs if self.n_jobs > 0 else (os.cpu_count() or 1)
        if self.n_parallel == "auto":
            # Parallel trials pay off when single trials are cheap; on big or many-class data one trial with all
            # cores reaches a first model sooner (Fashion-MNIST, helena never finished a trial in 300 s otherwise).
            # On micro-mass (513 rows, 1,300 columns, 20 classes) four LightGBM trials of 2 threads fit more folds
            # per minute than one of 8, but each boosting trial beside three others took 2.6 to 3.4 times as long as
            # alone, so the strong LightGBM configuration (about 125 s alone) never finished in 300 s (issue #165).
            work = len(X) * X.shape[1] * max(1.0, self.n_out_ / 2)
            self.parallel_ = 1 if n_jobs < 4 or work > 5e6 else min(4, n_jobs // 2)
        else:
            self.parallel_ = max(1, min(int(self.n_parallel), n_jobs))
        self.ctx_ = Context(n_rows=len(X), n_features=X.shape[1], n_classes=self.n_classes_,
                            cat_mask=native_categorical_mask(X, self.num_, self.cat_),
                            random_state=self.random_state, n_jobs=max(1, n_jobs // self.parallel_),
                            class_weight="balanced" if self.imbalance == "class_weight" else None,
                            task=self.task)
        reg = default_registry(self.task)
        if self.models is not None:
            reg = {k: v for k, v in reg.items() if k in self.models}
        else:  # the default search: the benchmarked families; extra families only when named
            reg = {k: v for k, v in reg.items() if v.default}
        self.registry_ = {k: v for k, v in reg.items() if v.applicable(self.ctx_)}
        if not self.registry_:
            raise ValueError("no applicable models")
        if self.regression_:
            folds = regression_folds(X, y, int(min(self.n_folds, max(2, len(y) // 2))), self.random_state)
        else:
            min_class = np.bincount(y).min()
            k = int(min(self.n_folds, max(2, min_class)))
            folds = list(StratifiedKFold(k, shuffle=True, random_state=self.random_state).split(X, y))
        self.records_: list[TrialRecord] = []
        self.score_seconds_: list[float] = []
        self._score_beside: list[bool] = []
        self.hard_deadline_ = float("inf")
        return X, y, folds

    def _text_columns(self, X: pd.DataFrame) -> list[str]:
        """Internal names of the free-text columns (X already has internal names f0..)."""
        from .text import detect_text_columns
        if self.text_features in (None, False):
            return []
        if self.text_features == "auto":
            return detect_text_columns(X, [c for c in X.columns if c not in self.num_])
        out = []
        for c in self.text_features:
            pos = int(c) if isinstance(c, (int, np.integer)) else (self.feature_names_in_ or []).index(c) \
                if c in (self.feature_names_in_ or []) else None
            if pos is None:
                raise ValueError(f"text_features: no column {c!r}")
            out.append(X.columns[pos])
        out = list(dict.fromkeys(out))  # a column named twice (or by label and position) is one column
        self.num_ = [c for c in self.num_ if c not in out]
        return out

    @property
    def text_columns_(self) -> list:
        """The free-text columns, by their original labels."""
        names = self.feature_names_in_
        return [names[int(c[1:])] if names else int(c[1:]) for c in self.text_]

    @property
    def high_cardinality_columns_(self) -> list:
        names = self.feature_names_in_
        return [names[int(c[1:])] if names else int(c[1:]) for c in self.high_]

    def fit(self, X, y, cat_features=None):
        try:
            return self._fit(X, y, cat_features)
        finally:
            if getattr(self, "text_", None):
                from .text import clear_caches
                clear_caches()  # fitted text steps live on in the models; cached outputs and vectors do not

    def _no_model_message(self) -> str:
        """Why the search ended without a usable model: the limits that excluded the finished trials, and the
        trials' own errors. Advice about limits is only given when a limit is what excluded a trial."""
        from collections import Counter
        errors = [t.user_attrs["error"] for t in self.study_.trials if "error" in t.user_attrs]
        failed = ""
        if errors:
            top, n = Counter(errors).most_common(1)[0]
            failed = f"{len(errors)} trial(s) failed, most often ({n} of them) with {top}"
        done = self.records_ + self.stack_records_
        limits = [("max_model_bytes", self.max_model_bytes, lambda r: r.size_bytes > self.max_model_bytes),
                  ("max_predict_ms", self.max_predict_ms, lambda r: r.latency_ms > self.max_predict_ms),
                  ("min_score", self.min_score, lambda r: r.score < self.min_score)]
        over = [name for name, lim, broken in limits if lim is not None and any(map(broken, done))]
        if over:
            return (f"no feasible model found: none of the {len(done)} trained model(s) met {' / '.join(over)}; "
                    f"relax {'it' if len(over) == 1 else 'them'}" + (f" ({failed})" if failed else ""))
        if failed:
            return f"no model could be trained: {failed}"
        return "no model could be trained: no trial finished within the time budget; increase time_budget"

    def _fit(self, X, y, cat_features=None):
        t_start = self._now()
        X, y, folds = self._prepare(X, y, cat_features)
        self.stack_records_: list[TrialRecord] = []
        names = list(self.registry_)
        # The budget covers the whole fit (automl_v2/budget.py), planned from its end backwards: the end game
        # (ensemble selection and measuring the final model) and stacking are estimated from what the search measures,
        # trials may start until the time left for them, and stacking returns the time it does not use to the trials.
        self.end_ = t_start + self.time_budget
        # Why the trials stopped, for a progress display: "time" (their deadline), or "too_slow" (no configuration the
        # search could still try would have finished in time, with a tenth of the budget or more left for trials).
        # "over_budget" replaces either when the whole fit ended more than a second after its budget; over_budget_
        # then says which step could not be stopped in time.
        self.stop_reason_ = "time"
        self.over_budget_: str | None = None
        self.phase_seconds_: dict[str, float] = {"prepare": self._now() - t_start}
        self._late: list[str] = []
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)  # a trial that runs alone keeps the others from starting
        self._solo = False      # a trial runs alone
        self._alone: list[dict] = []  # trials to run alone once the running ones are done
        self._active: list[TrialGuard] = []  # the guards of the trials running
        self._running = 0
        self._folds_ = folds
        self._plan_key = None
        self._stacked = not self.stacking
        self._rng = np.random.default_rng(self.random_state)
        self.pace_ = Pace(len(folds))
        # The estimates when each phase began, for reports and benchmarks: seconds of the end game and of stacking.
        self.schedule_: dict[str, float] = {}
        self.hard_deadline_ = self._end_game_start()

        optuna.logging.set_verbosity(optuna.logging.WARNING)
        sampler = optuna.samplers.TPESampler(  # constant liar: parallel workers avoid proposing the same point
            seed=self.random_state, multivariate=True, group=True, n_startup_trials=10,
            constant_liar=self.parallel_ > 1)
        self.study_ = optuna.create_study(direction="maximize", sampler=sampler)
        portfolio = self._portfolio(names)
        self.portfolio_reordered_ = False
        if not isinstance(self.portfolio, list):  # an explicit list is run in the order it is given
            # Cheapest first when the portfolio could take a good part of the time for trials:
            # prior seconds for 3 folds with one thread, scaled to this search's folds and parallel trials (threads
            # within a trial are not counted on: on small data they help little).
            scale = len(folds) / 3 / self.parallel_
            costs = [prior_seconds(n, p, len(y), X.shape[1], self.n_classes_) for n, p in portfolio]
            portfolio, self.portfolio_reordered_ = cheapest_first(
                portfolio, [None if c is None else c * scale for c in costs],
                ORDER_SHARE * (self._trials_deadline() - self._now()))
        for name, p in portfolio:  # zero-shot portfolio first
            self.study_.enqueue_trial({"model": name}, user_attrs={"fixed_params": p, "source": "portfolio"})
        for cfg in self.warm_start:  # e.g. meta-learned configs from similar OpenML datasets
            if cfg.get("model") in self.registry_:
                self.study_.enqueue_trial({"model": cfg["model"]},
                                          user_attrs={"fixed_params": cfg.get("params", {}), "source": "warmstart"})
        # BLAS/OpenMP pools default to every core of the machine, not the cores this process may use;
        # on a 384-core node with 8 allotted that oversubscription made one trial take ~50x longer.
        with warnings.catch_warnings(), threadpool_limits(limits=self.ctx_.n_jobs):
            warnings.simplefilter("ignore")
            self.schedule_.update(end_game=self._end_game_seconds(), stacking=self._stack_seconds(folds))
            reason = self._run_trials(X, y, folds, names, self._trials_deadline)
            self._prune_memory()
            t_trials = self._now()
            self.phase_seconds_["trials"] = t_trials - t_start - self.phase_seconds_["prepare"]
            if self.stacking:
                # Stacking must leave the time the end game is estimated to take (with the two stackers it may add).
                self.hard_deadline_ = self._end_game_start()
                self.schedule_.update(stacking_start=t_trials - t_start, stacking_estimate=self._stack_seconds(folds),
                                      end_game_at_stacking=self._end_game_seconds())
                self._stack(X, y, folds)
                self._stacked = True
                over = self._now() - self.hard_deadline_
                if over > 1.0:
                    self._late.append(f"stacking ended {over:.0f} s after its deadline: a level-2 fit cannot be "
                                      "interrupted")
                self.phase_seconds_["stacking"] = self._now() - t_trials
                # The time stacking did not use goes back to the trials, until the end game.
                t_more = self._now()
                reason = self._run_trials(X, y, folds, names, self._trials_deadline)
                self._prune_memory()
                self.phase_seconds_["trials"] += self._now() - t_more
            else:
                self.phase_seconds_["stacking"] = 0.0
            self.stop_reason_ = reason

        t_final = self._now()
        self.schedule_.update(final_start=t_final - t_start, end_game_estimate=self._end_game_seconds())
        cands = [r for r in self.records_ + self.stack_records_ if r.feasible and r.oof is not None]
        if not cands:
            raise RuntimeError(self._no_model_message())
        cands.sort(key=lambda r: -r.score)
        # Admission to the final blend: ensemble selection scores every candidate in every round, so when the time
        # left cannot pay for all of them, only the best that it can pay for take part. (The blend's members are the
        # trials' own fold models, so no member is refitted at the end.)
        best_single = cands[0].score
        per_candidate = (self.ensemble_size + 1) * self._score_seconds()
        if per_candidate > 0:
            affordable = max(1, int((self.end_ - self._now() - self._final_seconds(0)) // per_candidate))
            cands = cands[:affordable]
        self.final_candidates_ = len(cands)
        fn = lambda yy, pp: self._score(yy, pp)  # noqa: E731
        limits = [(lim, attr) for lim, attr in [(self.max_model_bytes, "size_bytes"),
                                                (self.max_predict_ms, "latency_ms")] if lim is not None]
        cost = np.array([[getattr(r, a) for _, a in limits] for r in cands]) if limits else None
        budget = np.array([lim for lim, _ in limits]) if limits else None
        w = caruana_selection([r.oof for r in cands], y, fn, n_iter=self.ensemble_size, cost=cost, budget=budget)
        # The members' summed cost is only an estimate: check the object that is actually saved and
        # fall back to the best single model that passes when the ensemble does not.
        options = [[(wi, r) for wi, r in zip(w, cands) if wi > 0]] + [[(1.0, r)] for r in cands]
        for members in options:
            self.ensemble_ = members
            self._set_predictor(y)
            size, latency = measure_artifact(self.predictor_, self.raw_row_)
            # A two-class model saved without a decision threshold can be given one afterwards (AutoML Studio does
            # for probability metrics). The float is saved in more bytes than None: the limit must hold then too.
            room = THRESHOLD_BYTES if self.threshold_ is None and not self.regression_ and self.n_classes_ == 2 else 0
            if ((self.max_model_bytes is None or size + room <= self.max_model_bytes)
                    and (self.max_predict_ms is None or latency <= self.max_predict_ms)):
                break
        else:
            raise RuntimeError(f"no saved predictor fits the limits (smallest tried: {size} bytes, {latency:.2f} ms); "
                               "relax max_model_bytes / max_predict_ms")
        self.final_size_bytes_, self.final_latency_ms_ = size, latency
        self.best_single_score_ = best_single
        self.fit_seconds_ = self._now() - t_start
        self.phase_seconds_["final"] = self._now() - t_final
        self.schedule_.update(speedup=self.pace_.speedup, measured_speedups=len(self.pace_.speedups),
                              alone=sum(bool(t.user_attrs.get("solo")) for t in self.study_.trials))
        if self.fit_seconds_ > self.time_budget + 1.0:
            self.stop_reason_ = "over_budget"
            self.over_budget_ = "; ".join(self._late) or "the end game took longer than estimated"
        return self

    # ------------------------------------------------------------------ the plan of the budget (automl_v2/budget.py)
    @staticmethod
    def _as_alone(seconds: float, beside: bool) -> float:
        """Seconds of measuring or scoring a candidate during the trials, as the end game would take them: it runs
        with no trial beside it, so what was measured beside others counts at ``1 / BESIDE_SLOWDOWN``."""
        return seconds / BESIDE_SLOWDOWN if beside else seconds

    def _score_seconds(self) -> float:
        """Median seconds of scoring one out-of-fold matrix, as the trials did it (see ``_as_alone``)."""
        times = getattr(self, "score_seconds_", None)
        if not times:
            return 0.0
        beside = getattr(self, "_score_beside", [])
        return float(np.median([self._as_alone(t, i < len(beside) and beside[i]) for i, t in enumerate(times)]))

    def _final_seconds(self, n_candidates: int) -> float:
        """Estimated seconds of the end game: ensemble selection over ``n_candidates`` (every candidate is scored in
        every round), tuning a decision threshold (99 scores), and measuring the final model, which costs what
        measuring its members did during the search (a blend of 50 rounds rarely has more than ``ENSEMBLE_MEMBERS``
        distinct members, and the best candidates are the likeliest). What was measured beside other trials counts as
        it would take alone (``_as_alone``)."""
        kept = sorted((r for r in self.records_ + getattr(self, "stack_records_", []) if r.oof is not None),
                      key=lambda r: -r.score)
        measure = sum(self._as_alone(r.measure_seconds, r.beside) for r in kept[:ENSEMBLE_MEMBERS])
        return measure + ((self.ensemble_size + 1) * n_candidates + 100) * self._score_seconds()

    def _end_game_seconds(self) -> float:
        """The end game's estimate with its margin, for the candidates it will see (two stackers to come)."""
        kept = sum(r.oof is not None for r in self.records_ + self.stack_records_)
        factor, pad = END_GAME_MARGIN
        return factor * self._final_seconds(kept + (0 if self._stacked else 2)) + pad

    def _plan(self) -> tuple[float, float]:
        """(the end game's estimate with its margin, stacking's estimate), computed again only when what they depend
        on has changed: the guards of running trials ask for the deadline after every boosting round."""
        key = (len(self.records_), len(self.stack_records_), self._stacked, len(self.score_seconds_))
        if getattr(self, "_plan_key", None) != key:
            self._plan_value = (self._end_game_seconds(), self._stack_seconds(self._folds_))
            self._plan_key = key
        return self._plan_value

    def _end_game_start(self) -> float:
        return self.end_ - self._plan()[0]

    def _stack_bases(self, folds, seconds: float) -> list[TrialRecord]:
        """The trials stacking takes as bases when it has ``seconds`` for their refits: the best trial of each family
        first, then the next best, within a size cap, a memory cap and that time (``parallel_`` refits at a time)."""
        ranked = sorted((r for r in self.records_ if r.feasible and r.oof is not None), key=lambda r: -r.score)
        cap = min(self.memory_budget_ / 2, self.max_model_bytes or float("inf"))
        firsts = [r for i, r in enumerate(ranked) if r.model not in {q.model for q in ranked[:i]}]
        n_fits = len(nested_fits(folds))
        n_rows = sum(len(va) for _, va in folds)
        max_bases = min(10, int(self.memory_budget_ / 2 // (len(folds) * n_rows * self.n_out_ * 8)))
        bases, used, spent = [], 0, 0.0
        for r in firsts + [r for r in ranked if r not in firsts]:
            refit = r.fit_seconds * n_fits / len(folds)  # an upper estimate, see _nested_oof
            in_time = max(refit, (spent + refit) / self.parallel_) <= seconds
            if len(bases) < max_bases and used + r.size_bytes <= cap and in_time:
                bases.append(r)
                used += r.size_bytes
                spent += refit
        return bases

    def _stack_seconds(self, folds) -> float:
        """Stacking's estimate: twice the refits of the bases it would take within half of STACK_SHARE of the
        budget, as ``_stack`` gives its bases half of its time (the other half is for the level-2 fits), plus 1 s;
        0 when there will be no stack."""
        stackers = {"ridge" if self.regression_ else "logreg", "lightgbm"} & set(self.registry_)
        if self._stacked or self.n_classes_ > 20 or not stackers:
            return 0.0  # no stack to come (see _stack)
        cap = STACK_SHARE * self.time_budget
        if not self.records_:
            return cap
        bases = self._stack_bases(folds, cap / 2)
        if len(bases) < 2:
            return 0.0 if len(self.records_) >= 2 else cap
        n_fits = len(nested_fits(folds))
        refits = sum(r.fit_seconds * n_fits / len(folds) for r in bases)
        longest = max(r.fit_seconds * n_fits / len(folds) for r in bases)
        return min(cap, 2.0 * max(longest, refits / self.parallel_) + 1.0)

    def _trials_deadline(self) -> float:
        """When the trials must end: the end game's start, less stacking's estimate while stacking is to come."""
        end_game, stacking = self._plan()
        return self.end_ - end_game - stacking

    def _run_trials(self, X, y, folds, names, until) -> str:
        """Run trials, ``parallel_`` at a time, until no trial can start before ``until()``; why they stopped."""
        out = {"reason": "time"}

        def worker():
            while True:
                job = self._next_trial(names, until, out, X.shape[1], len(y))
                if job is None:
                    return
                self._run_trial(job, X, y, folds, until)

        if self.parallel_ == 1:
            worker()
        else:
            threads = [threading.Thread(target=worker, daemon=True) for _ in range(self.parallel_)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
        for job in self._alone:  # queued to run alone, and the time ran out first
            if job["trial"] is not None:
                job["trial"].set_user_attr("skipped", "the time for trials ended before it could run alone")
                self.study_.tell(job["trial"], state=optuna.trial.TrialState.FAIL)
        self._alone.clear()
        return out["reason"]

    def _drain(self, now: float, end: float) -> float:
        """Seconds until the trials running now are projected to be done, each by ``end`` at the latest. A trial
        projected past its own deadline is about to be stopped, and one that has said nothing about its pace yet is
        not counted: a trial queued to run alone checks again that it fits when it is about to start."""
        out = 0.0
        for g in self._active:
            e = g.projected_end()
            if e is not None and (g.exempt() or e <= g.deadline()):
                out = max(out, min(e, end) - now)
        return out

    def _admit(self, name: str, prior: float | None, now: float, end: float) -> tuple[str | None, bool]:
        """(why a configuration should not start now, or None; whether it runs alone). It starts beside the others
        when it is projected to end by ``end`` with its share of the threads, else alone with all of them when the
        trials running now are projected to be done, and it after them, in time; else it does not start."""
        if not self.records_:
            return None, False  # the first model is always finished
        shared = self.pace_.trial_seconds(name, prior)
        if shared is not None:
            if now + shared <= end:
                return None, False
            alone = self.pace_.trial_seconds(name, prior, solo=True) if self.parallel_ > 1 else None
            if alone is not None and now + self._drain(now, end) + alone <= end:
                return None, True
            return (f"projected {shared:.0f} s" + (f" ({alone:.0f} s alone)" if alone is not None else "")
                    + f", {end - now:.0f} s left"), False
        if name not in INTERRUPTIBLE:  # folds that cannot be interrupted, of a family not seen yet: they must fit
            # by the prior calibrated on the other families whose folds cannot be interrupted (a boosting library's
            # cost relative to its prior depends on its threads and on the trials beside it in other ways)
            others = [f for f in self.pace_.seen if f not in INTERRUPTIBLE]
            fold = self.pace_.calibrated_fold(prior, others)
            if fold is not None and now + self.pace_.n_folds * fold > end:
                return (f"projected {self.pace_.n_folds * fold:.0f} s by the prior calibrated on other families, "
                        f"{end - now:.0f} s left"), False
        return None, False

    def _alone_seconds(self, job: dict) -> float | None:
        """Projected seconds of a trial run alone: from its own fold beside the others when it was stopped there,
        else from its family."""
        if job.get("shared_fold"):
            measures = [s.measure for s in self.pace_.seen.get(job["name"], []) if s.measure is not None]
            return (len(self._folds_) * job["shared_fold"] / self.pace_.speedup
                    + (float(np.median(measures)) if measures else 0.0))
        return self.pace_.trial_seconds(job["name"], job["prior"], solo=True)

    def _steer(self, names, now: float, end: float) -> str | None:
        """A family, other than those the sampler keeps proposing, whose cheapest trial so far can still finish."""
        fits = [n for n in names if (s := self.pace_.least_trial_seconds(n)) is not None and now + s <= end]
        return str(self._rng.choice(fits)) if fits else None

    def _start(self, job: dict, deadline, now: float) -> dict:
        """Mark ``job`` as running (call with the lock held)."""
        job["guard"] = TrialGuard(self._now, deadline, len(self._folds_), exempt=lambda: not self.records_,
                                  start=now)
        self._active.append(job["guard"])
        self._running += 1
        self._solo = job["solo"]
        return job

    def _next_trial(self, names, until, out, n_features, n_rows):
        """The next trial to run: a configuration the sampler proposes that can finish before ``until()``, beside
        the others or alone; or None when there is none (the time is up, or nothing that is proposed fits). A trial
        that runs alone starts once the trials running are done, and no other starts until it is done."""
        with self._cond:
            misses = 0
            while True:
                now, end = self._now(), until()
                # Until a model is scored, one trial at a time may start until the budget's end, whatever the plan
                # keeps for later: a search returns a model whenever one can be trained in its budget.
                first = not self.records_ and not self._running and now < self.end_
                if now >= end and not first:
                    return None
                if first:
                    end = max(end, self.end_)
                if self._solo or (self._alone and self._running):
                    self._cond.wait(timeout=0.5)
                    continue
                if self._alone:
                    job = self._alone.pop(0)
                    alone = self._alone_seconds(job)
                    if alone is not None and now + alone > end:  # no longer fits
                        if job["trial"] is not None:
                            job["trial"].set_user_attr("skipped", f"alone {alone:.0f} s, {end - now:.0f} s left")
                            self.study_.tell(job["trial"], state=optuna.trial.TrialState.FAIL)
                        continue
                    return self._start(job, until, now)
                if misses >= STEER_AFTER:
                    family = self._steer(names, now, end) if misses < MAX_PROPOSALS else None
                    if family is None:
                        if end - now > 0.1 * self.time_budget:
                            out["reason"] = "too_slow"
                        return None
                    waiting = self.study_.get_trials(deepcopy=False, states=(optuna.trial.TrialState.WAITING,))
                    if not waiting:  # the sampler proposes the rest of the configuration of this family
                        self.study_.enqueue_trial({"model": family}, user_attrs={"source": "tpe"})
                trial = self.study_.ask()
                try:
                    name = trial.suggest_categorical("model", names)
                    fixed = trial.user_attrs.get("fixed_params")
                    params = dict(fixed) if fixed is not None else self.registry_[name].suggest(trial)
                except Exception as e:  # noqa: BLE001 - e.g. a warm-start family that is not in the registry
                    trial.set_user_attr("error", f"{type(e).__name__}: {e}"[:300])
                    self.study_.tell(trial, state=optuna.trial.TrialState.FAIL)
                    misses += 1
                    continue
                prior = prior_seconds(name, params, n_rows, n_features, self.n_classes_)
                why, solo = self._admit(name, prior, now, end)
                job = dict(trial=trial, name=name, params=params, prior=prior, solo=solo, number=trial.number,
                           source=trial.user_attrs.get("source", "tpe"))
                if why is None and solo:
                    self._alone.append(job)  # after the trials running now
                    misses = 0
                    continue
                if why is None:
                    break
                # Not run, and told to the sampler as failed, which TPE ignores: too slow for the time left is not
                # poor, and the family stays as likely as it was for the next proposal.
                trial.set_user_attr("skipped", why)
                self.study_.tell(trial, state=optuna.trial.TrialState.FAIL)
                misses += 1
            deadline = until
            scored = len(self.records_)
            if 0 < scored < FLOOR:  # until the floor is reached, a trial takes its share of the time for trials
                limit = now + floor_share(end - now, FLOOR - scored - self._running, self.parallel_)
                deadline = lambda: min(limit, until())  # noqa: E731
            return self._start(job, deadline, now)

    def _run_trial(self, job, X, y, folds, until) -> None:
        """Run one trial (see ``_next_trial``), record it, and tell the sampler. A trial stopped beside the others
        that its own pace says would finish alone after the trials running now is run again alone, once."""
        trial, name, params, prior, solo, guard = (job[k] for k in ("trial", "name", "params", "prior", "solo",
                                                                    "guard"))
        ctx = replace(self.ctx_, n_jobs=self.ctx_.n_jobs * self.parallel_) if solo else None
        rec, error = None, None
        try:
            with threadpool_limits(limits=ctx.n_jobs) if solo else contextlib.nullcontext():
                rec = self._evaluate(name, params, X, y, folds, job["number"], job["source"], guard, ctx)
        except Exception as e:  # recorded, never silently scored as 999
            # A trial stopped for time is told to the sampler as failed too (see _next_trial).
            error = f"{type(e).__name__}: {e}"[:300]
        with self._cond:
            self._running -= 1
            self._active.remove(guard)
            if solo:
                self._solo = False
            pace = guard.pace()
            if pace is not None:
                self.pace_.add(name, prior, pace, rec.measure_seconds if rec is not None else None, solo)
                if solo and job.get("shared_fold"):  # the same configuration beside the others and alone
                    self.pace_.add_speedup(job["shared_fold"], pace)
            now, end = self._now(), until()
            over = now - self._trials_deadline()
            if over > 1.0:
                self._late.append(f"trial {job['number']} ({name}) ended {over:.0f} s after the trials' deadline"
                                  + (": it was the first model and is always finished" if guard.exempt() else
                                     ": a fold of it cannot be interrupted" if not guard.stopped else ""))
            if error is not None and error.startswith("TrialTooSlow") and not solo and self.parallel_ > 1 \
                    and pace is not None:
                # Its own pace is the evidence: it is queued when it fits from now, and checked again when the trials
                # running now are done (beside fewer trials they speed up, so their projections are no guide).
                if now + self._alone_seconds(dict(name=name, shared_fold=pace)) <= end:
                    self._alone.append(dict(trial=None, name=name, params=params, prior=prior, solo=True,
                                            source=job["source"], number=job["number"], shared_fold=pace,
                                            optuna=(dict(trial.params), dict(trial.distributions))))
            self._cond.notify_all()
        if trial is None:  # run again alone: the sampler is told what it scored, as a trial of its own
            tp, dist = job["optuna"]
            with self._lock:
                self.study_.add_trial(optuna.trial.create_trial(
                    state=optuna.trial.TrialState.COMPLETE if rec is not None else optuna.trial.TrialState.FAIL,
                    value=rec.score if rec is not None else None, params=tp, distributions=dist,
                    user_attrs=dict(source=job["source"], solo=True, again_of=job["number"],
                                    **({"error": error} if error else {})),
                    constraints=self._constraints(rec) if rec is not None else None))
                number = self.study_.trials[-1].number
            if rec is None:
                return
            rec.number = number
        else:
            if error:
                trial.set_user_attr("error", error)
            if solo:
                trial.set_user_attr("solo", True)
            if rec is None:
                self.study_.tell(trial, state=optuna.trial.TrialState.FAIL)
                return
            for key, value in (self._constraints(rec) or {}).items():  # feasibility-aware TPE: > 0 is "violated"
                trial.set_constraint(key, value)
        with self._lock:
            self.records_.append(rec)
            self._prune_memory()
            if trial is not None:
                self.study_.tell(trial, rec.score)
            if self.callback is not None:
                try:
                    self.callback(rec)
                except Exception:  # a broken progress reporter must not stop the search
                    pass
        if self.verbose:
            print(f"[{rec.number:3d}] {job['source']:9s} {name:14s} {self.metric}={rec.score:.4f} "
                  f"fit={rec.fit_seconds:.1f}s feasible={rec.feasible}" + (" alone" if solo else ""))

    def _constraints(self, rec) -> dict | None:
        """The limits a trial's model breaks, for feasibility-aware TPE: values > 0 mean "violated"."""
        out = {}
        if self.max_model_bytes is not None:
            out["size"] = (rec.size_bytes - self.max_model_bytes) / self.max_model_bytes
        if self.max_predict_ms is not None:
            out["latency"] = (rec.latency_ms - self.max_predict_ms) / self.max_predict_ms
        if self.min_score is not None:
            out["score"] = self.min_score - rec.score
        return out or None

    def _set_predictor(self, y):
        ens_oof = sum(wi * r.oof for wi, r in self.ensemble_)
        self.threshold_ = None
        tune = self.tune_threshold
        if tune == "auto":
            tune = self.metric in LABEL_METRICS - {"accuracy"} or self.imbalance == "threshold"
        if tune and not self.regression_ and self.n_classes_ == 2 and self.metric in LABEL_METRICS:
            self.threshold_ = best_threshold(y, ens_oof[:, 1], lambda t: score_proba(self.metric, y, ens_oof, t))
        self.ensemble_oof_score_ = self._score(y, ens_oof, self.threshold_)
        self.predictor_ = FittedPredictor(self.feature_names_in_, self.num_, self.object_columns_,
                                          [(w, r.bagged) for w, r in self.ensemble_], self.label_encoder_,
                                          self.threshold_, self.feature_steps, self.regression_)

    def _portfolio(self, names):
        """Configurations evaluated before TPE starts, best first.

        "learned": the portfolio selected across many OpenML datasets (automl_v2/portfolio.json, built by
        benchmarks/portfolio); "defaults": each family's library defaults; or an explicit list of
        {"model", "params"} dicts. "auto" (default) uses the learned portfolio from 15 minutes up: on the AMLB
        benchmark it was significantly better at 1800 s and slightly worse at 300 s (benchmarks/RESULTS.md); the
        switch point between those two measured budgets is a judgement call.
        """
        choice = self.portfolio
        if choice == "auto":
            choice = "learned" if self.time_budget >= AUTO_PORTFOLIO_SECONDS else "defaults"
        if choice == "learned" and self.regression_:
            choice = "defaults"  # the learned portfolio was selected on classification datasets
        defaults = [(n, p) for n in names for p in self.registry_[n].portfolio]
        if choice == "defaults":
            return defaults
        learned = choice == "learned"
        if learned:
            path = os.path.join(os.path.dirname(__file__), "portfolio.json")
            if not os.path.exists(path):
                return defaults
            with open(path) as f:
                choice = json.load(f)["portfolio"]
        out = [(c["model"], dict(c.get("params", {}))) for c in choice if c.get("model") in self.registry_]
        if learned and self.models is not None:
            # A family the user asked for that the learned portfolio has no entry for (e.g. models=["xgboost"])
            # starts from its defaults. Without `models=` the benchmarked portfolio is used as it is.
            covered = {m for m, _ in out}
            out += [(n, p) for n, p in defaults if n not in covered]
        return out

    def _nested_oof(self, rec: TrialRecord, X, y, folds, fits) -> np.ndarray:
        """``out[k]``: one base's predictions as the level-2 model of outer fold k may see them. The rows outside
        fold k come from refits that saw neither them nor fold k (``nested_fits``); the rows of fold k keep the
        trial's own out-of-fold predictions, whose model was fitted without them."""
        pipe = self._pipeline(self.registry_[rec.model], rec.params)
        out = np.empty((len(folds),) + rec.oof.shape)
        for k, (_, va) in enumerate(folds):
            out[k, va] = rec.oof[va]
        for tr, predict in fits:
            # A refit sees fewer rows than the trial's fold models did, so their mean time is an upper estimate.
            now = self._now()
            if now + rec.fit_seconds / len(folds) > self.hard_deadline_:
                raise TrialTooSlow(f"{rec.model} stopped at the time budget")
            m = clone(pipe)
            # Boosting is stopped at the deadline by the trials' callback.
            guard = TrialGuard(self._now, self.hard_deadline_, 1, start=now)
            try:
                m.fit(X.iloc[tr], y[tr], **guard.fit_params(m))
            finally:
                guard.release(m)
            guard.check()
            for k, rows in predict:
                out[k, rows] = _predictions(m, X.iloc[rows], self.n_classes_, self.regression_)
        return out

    def _stack(self, X, y, folds, max_bases: int = 10):
        """Level-2 models on the best trials' predictions, cross-fitted on the same folds without label leakage.

        A logistic regression on the base logits, and LightGBM on the original columns plus those logits
        (regression: a ridge regression on the base predictions, and LightGBM on the columns plus those).
        Each becomes a candidate with its own OOF predictions; ensemble selection decides if it is used.

        Those OOF predictions come from level-2 models trained on nested out-of-fold base predictions
        (``nested_fits``), so like every other candidate's they do not depend on the labels of the rows they
        score. That costs K(K-1)/2 refits of every base, and like the trials all of it stops at the hard deadline:
        bases are only taken while their refits fit in half of the time left until then, a refit that would pass
        it drops its base, the level-2 fits are given up once they cannot all finish by it, and with fewer than
        two bases there is no stack candidate. The level-2 models that ship are fitted as before, on the trials'
        own out-of-fold predictions: those are closest to what they are given to predict from, and nothing is
        scored with them.
        """
        from concurrent.futures import ThreadPoolExecutor

        from sklearn.linear_model import LogisticRegression, Ridge
        # Diverse inputs: the best trial of each model family first, then the next best, within a size cap
        # (near-identical configurations add size, not information), a time cap and a memory cap.
        fits = nested_fits(folds)
        now = self._now()
        seconds = (self.hard_deadline_ - now) / 2  # the other half is for the level-2 fits
        bases = self._stack_bases(folds, seconds)[:max_bases]
        if len(bases) < 2 or self.n_classes_ > 20 or now > self.hard_deadline_:
            return  # with many classes the logit features explode (classes x bases)
        if not {"ridge" if self.regression_ else "logreg", "lightgbm"} & set(self.registry_):
            return  # `models=` allows no stacker (see below): nothing to refit the bases for

        def refit_base(r):
            try:
                return self._nested_oof(r, X, y, folds, fits)
            except Exception:  # noqa: BLE001 - out of time, or it cannot be fitted on fewer rows: not a base
                return None

        with ThreadPoolExecutor(self.parallel_) as pool:  # like the trials: one at a time, or `parallel_` in threads
            nested = list((pool.map if self.parallel_ > 1 else map)(refit_base, bases))
        bases, nested = [r for r, z in zip(bases, nested) if z is not None], [z for z in nested if z is not None]
        if len(bases) < 2:
            return
        Z = stack_features([r.oof for r in bases], self.regression_)
        # Stackers are models too: `models=` limits them like any family (logreg or ridge / lightgbm must be allowed).
        configs = []
        if self.regression_ and "ridge" in self.registry_:
            configs.append(("stack_ridge", False, lambda: Ridge(alpha=1.0)))
        elif not self.regression_ and "logreg" in self.registry_:
            configs.append(("stack_logreg", False, lambda: LogisticRegression(C=0.5, max_iter=2000)))
        if "lightgbm" in self.registry_:
            from lightgbm import LGBMClassifier, LGBMRegressor
            zcols = [f"z{i}" for i in range(Z.shape[1])]
            lgbm = LGBMRegressor if self.regression_ else LGBMClassifier
            configs.append(("stack_lgbm", True, lambda: make_pipeline(
                self._preprocessor("native", extra_num=zcols),
                lgbm(n_estimators=200, learning_rate=0.05, num_leaves=15, min_child_samples=20,
                     colsample_bytree=0.8, random_state=self.random_state,
                     n_jobs=self.n_jobs if self.n_jobs > 0 else -1, verbose=-1))))
        for name, with_features, make in configs:
            if self._now() > self.hard_deadline_:
                break
            t0 = self._now()
            holder = StackedModel([r.bagged for r in bases], [], self.n_classes_, with_features, self.regression_)
            inp = holder.l2_input(X, Z)
            oof = np.zeros((len(y), self.n_out_))
            rows = lambda part, idx: part.iloc[idx] if with_features else part[idx]  # noqa: E731
            try:
                slowest = 0.0
                for k, (tr, va) in enumerate(folds):
                    # Two fits per fold: the model that is scored (no label of `va` is in its inputs) and the
                    # model that ships (fitted on the trials' out-of-fold predictions, as it predicts from them).
                    clean = holder.l2_input(X, stack_features([z[k] for z in nested], self.regression_))
                    for part, scored in ((clean, True), (inp, False)):
                        left = 2 * (len(folds) - k) - (not scored)  # fits to go; given up once they cannot all fit
                        if self._now() + slowest * left > self.hard_deadline_:
                            raise TrialTooSlow("stacking reached the time budget")
                        t1 = self._now()
                        m = make()
                        # A LightGBM stacker is stopped at the deadline (or once it is projected to pass it) by
                        # the same callback as the trials; the logistic and ridge stackers fit in moments.
                        guard = TrialGuard(self._now, self.hard_deadline_, 1, start=t1)
                        try:
                            m.fit(rows(part, tr), y[tr], **guard.fit_params(m))
                        finally:
                            guard.release(m)
                        guard.check()
                        if scored:
                            oof[va] = _predictions(m, rows(part, va), self.n_classes_, self.regression_)
                        else:
                            holder.l2_models.append(m)
                        slowest = max(slowest, self._now() - t1)
            except Exception:  # noqa: BLE001 - a failed stacker is simply not a candidate
                continue
            # Measuring a stacker predicts through all of its bases: about what measuring them took.
            if self._now() + sum(r.measure_seconds for r in bases) > self.hard_deadline_:
                continue
            t2 = self._now()
            size, latency = self._measure(holder)
            measure_s = self._now() - t2  # the end game measures a final model with this stacker the same way
            score = self._score(y, oof)
            feasible = ((self.max_model_bytes is None or size <= self.max_model_bytes)
                        and (self.max_predict_ms is None or latency <= self.max_predict_ms)
                        and (self.min_score is None or score >= self.min_score))
            rec = TrialRecord(-1 - len(self.stack_records_), name, dict(bases=[r.number for r in bases]), score,
                              t2 - t0, size, latency, feasible, "stack", oof, holder, measure_s)
            self.stack_records_.append(rec)
            if self.callback is not None:
                try:
                    self.callback(rec)
                except Exception:  # noqa: BLE001
                    pass

    def predict_proba(self, X):
        return self.predictor_.predict_proba(X)

    def predict(self, X):
        return self.predictor_.predict(X)

    def predict_matrix(self, X) -> np.ndarray:
        """Probabilities, or for regression an (n, 1) matrix of predicted numbers (what the metrics score)."""
        return self.predictor_._raw(X)

    @property
    def leaderboard_(self) -> pd.DataFrame:
        weights = {id(r): w for w, r in getattr(self, "ensemble_", [])}
        rows = [dict(trial=r.number, source=r.source, model=r.model, score=r.score, fit_s=r.fit_seconds,
                     size_kb=r.size_bytes / 1024, latency_ms=r.latency_ms, feasible=r.feasible,
                     ensemble_weight=weights.get(id(r), 0.0), params=r.params)
                for r in self.records_ + getattr(self, "stack_records_", [])]
        return pd.DataFrame(rows).sort_values("score", ascending=False, ignore_index=True)

    def rashomon_set(self, eps: float = 0.05) -> pd.DataFrame:
        """The candidates about as good as the best one (a Rashomon set): every trial or stacker that meets the
        limits and whose cross-validated error is at most (1 + eps) times the best one's. Read-only.

        Error is lower-is-better: 1 - score for ROC AUC, accuracy, balanced accuracy, F1, F1 macro, Matthews
        correlation and R² (their best value is 1), and the loss itself for log loss, RMSE and MAE. A best error of
        0 admits only equally perfect candidates. One row per member, best first: ``trial``, ``source``,
        ``family``, ``config`` (a short description), ``score`` (in the metric's own terms), ``error``,
        ``gap_pct`` (how much larger its error is than the best one's, in percent), ``fit_seconds`` (a stacker's
        counts its level-2 models only), ``ensemble_weight``, ``is_best``, ``is_simple`` (a linear model, nearest
        neighbours, naive Bayes or a single tree) and ``has_predictions`` (its out-of-fold predictions were kept:
        the best ``top_k`` trials within the memory budget, and the stackers). See automl_v2.rashomon.
        """
        from .rashomon import rashomon_frame
        return rashomon_frame(self, eps)

    def rashomon_report(self, eps=(0.01, 0.02, 0.05, 0.10), top_rows: int = 20) -> dict:
        """A JSON-serialisable summary of the Rashomon set at each tolerance in ``eps``: its size and members (as in
        ``rashomon_set``), the threshold in the metric's own terms, the fastest member other than the best, the
        best member from a simple family when the best is not from one, and where the members whose predictions were kept disagree (classification: ambiguity,
        discrepancy and the spread of predicted probabilities; regression: the range of predictions), with the
        ``top_rows`` rows where they disagree most. Read-only; see automl_v2.rashomon.rashomon_report.
        """
        from .rashomon import rashomon_report
        return rashomon_report(self, eps, top_rows)

    def composition(self) -> dict:
        """What the final model is built from, as plain JSON: the blend's members and their weights, and for every
        stacked member the trials it reads and its level-2 model. Read-only; see automl_v2.composition."""
        from .composition import composition
        return composition(self)

    def save(self, path):
        """Write the fitted predictor (see ``FittedPredictor``); load it with ``joblib.load(path)``.

        The file is written to a temporary name first, so a failure never leaves a partial model.
        """
        path = os.fspath(path)
        tmp = f"{path}.tmp{os.getpid()}"
        try:
            joblib.dump(self.predictor_, tmp)
            os.replace(tmp, path)
        finally:
            if os.path.exists(tmp):
                os.remove(tmp)
        return path


class AutoMLRegressor(AutoMLClassifier):
    """AutoML for a numeric target: the same leak-free search, portfolio, ensembling and stacking as
    ``AutoMLClassifier``, with regression models (``automl_v2.spaces.regression_registry``).

    metric: "rmse" (default), "mae" or "r2". Inside the search every score is greater-is-better, so RMSE and
    MAE appear negated in ``leaderboard_`` and in ``min_score``. The folds are stratified on ten quantile bins
    of the target. The learned portfolio was selected on classification data, so the search starts from each
    family's defaults. ``predict`` returns numbers; there is no ``predict_proba``.
    """
    task = "regression"

    def __init__(self, time_budget: float = 300, metric: str = "rmse", n_folds: int = 5,
                 models: list[str] | None = None, max_model_bytes: int | None = None,
                 max_predict_ms: float | None = None, min_score: float | None = None,
                 warm_start: list[dict] | None = None, ensemble_size: int = 50, top_k: int = 25,
                 memory_limit_bytes: int | None = None, callback=None, n_parallel: int | str = "auto",
                 stacking: bool = True, portfolio: str | list = "auto",
                 text_features="auto", text_method: str = "tfidf", text_embedder=None, text_dims: int = 32,
                 high_cardinality: str = "target", feature_steps=None, clock=None,
                 random_state: int = 0, n_jobs: int = 1, verbose: bool = False):
        super().__init__(time_budget=time_budget, metric=metric, n_folds=n_folds, models=models, imbalance=None,
                         max_model_bytes=max_model_bytes, max_predict_ms=max_predict_ms, min_score=min_score,
                         warm_start=warm_start, ensemble_size=ensemble_size, top_k=top_k, tune_threshold=False,
                         memory_limit_bytes=memory_limit_bytes, callback=callback, n_parallel=n_parallel,
                         stacking=stacking, portfolio=portfolio, text_features=text_features,
                         text_method=text_method, text_embedder=text_embedder, text_dims=text_dims,
                         high_cardinality=high_cardinality, feature_steps=feature_steps, clock=clock,
                         random_state=random_state, n_jobs=n_jobs, verbose=verbose)

    def predict_proba(self, X):
        raise AttributeError("a regression model predicts numbers: use predict()")


def evaluate_config(X, y, model: str, params: dict | None = None, metric: str = "roc_auc", n_folds: int = 3,
                    cat_features=None, random_state: int = 0, n_jobs: int = 1, **options) -> dict:
    """Cross-validated score of one configuration with the search's own leak-free pipeline and folds.

    Used to build the learned portfolio (benchmarks/portfolio); returns
    {"score": greater-is-better OOF score, "fit_seconds", "size_bytes", "oof"}.
    """
    clf = AutoMLClassifier(models=[model], metric=metric, n_folds=n_folds, random_state=random_state,
                           n_jobs=n_jobs, n_parallel=1, stacking=False, memory_limit_bytes=1 << 62, **options)
    X, y, folds = clf._prepare(X, y, cat_features)
    if model not in clf.registry_:
        raise ValueError(f"{model} is not available or not applicable to this data")
    rec = clf._evaluate(model, dict(params or {}), X, y, folds, 0, "eval")
    return dict(score=rec.score, fit_seconds=rec.fit_seconds, size_bytes=rec.size_bytes, oof=rec.oof)
