"""AutoMLClassifier: a compact reference design for the model-selection core.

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
"""
from __future__ import annotations

import io
import pickle
import time
import warnings
from dataclasses import dataclass, field

import joblib
import numpy as np
import optuna
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score, log_loss, matthews_corrcoef,
                             roc_auc_score)
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder

from .ensemble import caruana_selection
from .preprocessing import make_preprocessor, make_sampler, native_categorical_mask, split_columns
from .spaces import Context, default_registry

LABEL_METRICS = {"accuracy", "balanced_accuracy", "f1", "f1_macro", "mcc"}
PROBA_METRICS = {"roc_auc", "log_loss"}


def score_proba(metric: str, y: np.ndarray, proba: np.ndarray, threshold: float | None = None) -> float:
    """Greater-is-better score from a probability matrix."""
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


def _proba(model, X, n_classes: int) -> np.ndarray:
    """predict_proba with columns aligned to 0..n_classes-1 even if a fold missed a class."""
    p = model.predict_proba(X)
    if p.shape[1] == n_classes:
        return p
    out = np.zeros((p.shape[0], n_classes))
    out[:, np.asarray(model.classes_, dtype=int)] = p
    return out


class BaggedModel:
    """Average of the K fold models of one configuration."""

    def __init__(self, models, n_classes):
        self.models, self.n_classes = models, n_classes

    def predict_proba(self, X):
        return np.mean([_proba(m, X, self.n_classes) for m in self.models], axis=0)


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


class AutoMLClassifier:
    def __init__(self, time_budget: float = 300, metric: str = "roc_auc", n_folds: int = 5,
                 models: list[str] | None = None, imbalance: str | None = None,
                 max_model_bytes: int | None = None, max_predict_ms: float | None = None,
                 min_score: float | None = None, warm_start: list[dict] | None = None,
                 ensemble_size: int = 50, top_k: int = 25, tune_threshold: bool | str = "auto",
                 random_state: int = 0, n_jobs: int = 1, verbose: bool = False):
        self.time_budget, self.metric, self.n_folds = time_budget, metric, n_folds
        self.models, self.imbalance = models, imbalance
        self.max_model_bytes, self.max_predict_ms, self.min_score = max_model_bytes, max_predict_ms, min_score
        self.warm_start = warm_start or []
        self.ensemble_size, self.top_k, self.tune_threshold = ensemble_size, top_k, tune_threshold
        self.random_state, self.n_jobs, self.verbose = random_state, n_jobs, verbose

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _to_frame(X, cat_features) -> pd.DataFrame:
        if not isinstance(X, pd.DataFrame):
            X = pd.DataFrame(np.asarray(X), columns=[f"f{i}" for i in range(np.asarray(X).shape[1])])
        X = X.copy()
        cat_names = {X.columns[c] if isinstance(c, (int, np.integer)) else c for c in (cat_features or [])}
        for c in X.columns:  # object columns that are really numeric (e.g. numpy object arrays)
            if c not in cat_names and pd.api.types.is_object_dtype(X[c]):
                conv = pd.to_numeric(X[c], errors="coerce")
                if conv.notna().sum() == X[c].notna().sum():
                    X[c] = conv
        for c in cat_names:
            X[c] = X[c].astype("object").where(X[c].notna(), None)
        return X

    def _pipeline(self, spec, params):
        from imblearn.pipeline import Pipeline
        steps = [("prep", make_preprocessor(spec.kind, self.num_, self.cat_))]
        sampler = make_sampler(self.imbalance, self.random_state)
        if sampler is not None:
            steps.append(("sampler", sampler))
        steps.append(("model", spec.build(params, self.ctx_)))
        return Pipeline(steps)

    def _measure(self, bagged: BaggedModel, X_row) -> tuple[int, float]:
        buf = io.BytesIO()
        pickle.dump(bagged, buf, protocol=pickle.HIGHEST_PROTOCOL)
        times = []
        for _ in range(5):
            t0 = time.perf_counter()
            bagged.predict_proba(X_row)
            times.append((time.perf_counter() - t0) * 1000)
        return buf.getbuffer().nbytes, float(np.median(times))

    def _evaluate(self, name, params, X, y, folds, number, source) -> TrialRecord:
        spec = self.registry_[name]
        pipe = self._pipeline(spec, params)
        oof = np.zeros((len(y), self.n_classes_))
        fold_models = []
        t0 = time.perf_counter()
        for tr, va in folds:
            m = clone(pipe).fit(X.iloc[tr], y[tr])
            oof[va] = _proba(m, X.iloc[va], self.n_classes_)
            fold_models.append(m)
        fit_s = time.perf_counter() - t0
        bagged = BaggedModel(fold_models, self.n_classes_)
        size, latency = self._measure(bagged, X.iloc[:1])
        score = score_proba(self.metric, y, oof)
        feasible = ((self.max_model_bytes is None or size <= self.max_model_bytes)
                    and (self.max_predict_ms is None or latency <= self.max_predict_ms)
                    and (self.min_score is None or score >= self.min_score))
        return TrialRecord(number, name, params, score, fit_s, size, latency, feasible, source, oof, bagged)

    def _prune_memory(self):
        keep = sorted((r for r in self.records_ if r.feasible and r.bagged is not None),
                      key=lambda r: -r.score)[: self.top_k]
        keep_ids = {id(r) for r in keep}
        for r in self.records_:
            if id(r) not in keep_ids:
                r.oof, r.bagged = None, None

    # ------------------------------------------------------------------ public API
    def fit(self, X, y, cat_features=None):
        t_start = time.perf_counter()
        X = self._to_frame(X, cat_features)
        self.label_encoder_ = LabelEncoder().fit(y)
        y = self.label_encoder_.transform(y)
        self.classes_ = self.label_encoder_.classes_
        self.n_classes_ = len(self.classes_)
        if self.metric not in LABEL_METRICS | PROBA_METRICS:
            raise ValueError(f"metric must be one of {sorted(LABEL_METRICS | PROBA_METRICS)}")
        self.num_, self.cat_ = split_columns(X, cat_features)
        self.ctx_ = Context(n_rows=len(X), n_features=X.shape[1], n_classes=self.n_classes_,
                            cat_mask=native_categorical_mask(X, self.num_, self.cat_),
                            random_state=self.random_state, n_jobs=self.n_jobs,
                            class_weight="balanced" if self.imbalance == "class_weight" else None)
        reg = default_registry()
        if self.models is not None:
            reg = {k: v for k, v in reg.items() if k in self.models}
        self.registry_ = {k: v for k, v in reg.items() if v.applicable(self.ctx_)}
        if not self.registry_:
            raise ValueError("no applicable models")
        min_class = np.bincount(y).min()
        k = int(min(self.n_folds, max(2, min_class)))
        folds = list(StratifiedKFold(k, shuffle=True, random_state=self.random_state).split(X, y))
        self.records_: list[TrialRecord] = []
        names = list(self.registry_)

        def objective(trial: optuna.Trial):
            name = trial.suggest_categorical("model", names)
            fixed = trial.user_attrs.get("fixed_params")
            params = dict(fixed) if fixed is not None else self.registry_[name].suggest(trial)
            source = trial.user_attrs.get("source", "tpe")
            try:
                rec = self._evaluate(name, params, X, y, folds, trial.number, source)
            except Exception as e:  # recorded, never silently scored as 999
                trial.set_user_attr("error", f"{type(e).__name__}: {e}"[:300])
                raise
            self.records_.append(rec)
            # feasibility-aware TPE: values > 0 mean "violated"
            if self.max_model_bytes is not None:
                trial.set_constraint("size", (rec.size_bytes - self.max_model_bytes) / self.max_model_bytes)
            if self.max_predict_ms is not None:
                trial.set_constraint("latency", (rec.latency_ms - self.max_predict_ms) / self.max_predict_ms)
            if self.min_score is not None:
                trial.set_constraint("score", self.min_score - rec.score)
            if len(self.records_) % 10 == 0:
                self._prune_memory()
            if self.verbose:
                print(f"[{trial.number:3d}] {source:9s} {name:14s} {self.metric}={rec.score:.4f} "
                      f"fit={rec.fit_seconds:.1f}s feasible={rec.feasible}")
            return rec.score

        optuna.logging.set_verbosity(optuna.logging.WARNING)
        sampler = optuna.samplers.TPESampler(
            seed=self.random_state, multivariate=True, group=True, n_startup_trials=10)
        self.study_ = optuna.create_study(direction="maximize", sampler=sampler)
        for name in names:  # zero-shot portfolio first
            for p in self.registry_[name].portfolio:
                self.study_.enqueue_trial({"model": name}, user_attrs={"fixed_params": p, "source": "portfolio"})
        for cfg in self.warm_start:  # e.g. meta-learned configs from similar OpenML datasets
            if cfg.get("model") in self.registry_:
                self.study_.enqueue_trial({"model": cfg["model"]},
                                          user_attrs={"fixed_params": cfg.get("params", {}), "source": "warmstart"})
        reserve = 0.1 * self.time_budget  # keep time for ensembling
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.study_.optimize(objective, timeout=max(1.0, self.time_budget - reserve), catch=(Exception,),
                                 n_jobs=1)
        self._prune_memory()

        cands = [r for r in self.records_ if r.feasible and r.oof is not None]
        if not cands:
            raise RuntimeError("no feasible model found; relax max_model_bytes / max_predict_ms / min_score")
        cands.sort(key=lambda r: -r.score)
        fn = lambda yy, pp: score_proba(self.metric, yy, pp)  # noqa: E731
        w = caruana_selection([r.oof for r in cands], y, fn, n_iter=self.ensemble_size)
        self.ensemble_ = [(wi, r) for wi, r in zip(w, cands) if wi > 0]
        ens_oof = sum(wi * r.oof for wi, r in self.ensemble_)
        self.threshold_ = None
        tune = self.tune_threshold
        if tune == "auto":
            tune = self.metric in LABEL_METRICS - {"accuracy"} or self.imbalance == "threshold"
        if tune and self.n_classes_ == 2 and self.metric in LABEL_METRICS:
            grid = np.unique(np.quantile(ens_oof[:, 1], np.linspace(0.01, 0.99, 99)))
            self.threshold_ = float(max(grid, key=lambda t: score_proba(self.metric, y, ens_oof, t)))
        self.best_single_score_ = cands[0].score
        self.ensemble_oof_score_ = score_proba(self.metric, y, ens_oof, self.threshold_)
        self.fit_seconds_ = time.perf_counter() - t_start
        return self

    def predict_proba(self, X):
        X = self._align(X)
        return sum(w * r.bagged.predict_proba(X) for w, r in self.ensemble_)

    def _align(self, X):
        if not isinstance(X, pd.DataFrame):
            X = pd.DataFrame(np.asarray(X), columns=[f"f{i}" for i in range(np.asarray(X).shape[1])])
        X = X.copy()
        for c in self.num_:
            X[c] = pd.to_numeric(X[c], errors="coerce")
        for c in self.cat_:
            X[c] = X[c].astype("object").where(X[c].notna(), None)
        return X

    def predict(self, X):
        p = self.predict_proba(X)
        idx = (p[:, 1] >= self.threshold_).astype(int) if self.threshold_ is not None else p.argmax(1)
        return self.label_encoder_.inverse_transform(idx)

    @property
    def leaderboard_(self) -> pd.DataFrame:
        weights = {id(r): w for w, r in getattr(self, "ensemble_", [])}
        rows = [dict(trial=r.number, source=r.source, model=r.model, score=r.score, fit_s=r.fit_seconds,
                     size_kb=r.size_bytes / 1024, latency_ms=r.latency_ms, feasible=r.feasible,
                     ensemble_weight=weights.get(id(r), 0.0), params=r.params) for r in self.records_]
        return pd.DataFrame(rows).sort_values("score", ascending=False, ignore_index=True)

    def save(self, path):
        for r in self.records_:
            if id(r) not in {id(x) for _, x in self.ensemble_}:
                r.oof, r.bagged = None, None
        joblib.dump(self, path)
