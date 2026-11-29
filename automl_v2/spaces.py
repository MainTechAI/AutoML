"""Model zoo: estimator factories, Optuna search spaces and a zero-shot default portfolio.

Every model is a ``ModelSpec``. Search spaces are written as plain functions of an
Optuna trial, so conditional spaces need no ``hp.choice`` nesting and every
hyperparameter that is declared is actually used (the old ``models.py`` declared
XGBoost ranges as tuples that were never sampled).

``portfolio`` holds configurations that are evaluated *before* TPE starts. Today it
is library defaults plus a few robust settings; this is also where meta-learned
warm-start configurations belong (see ``AutoMLClassifier(warm_start=...)``).
"""
from __future__ import annotations

import importlib.util
from dataclasses import dataclass, field
from typing import Any, Callable

from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC


@dataclass
class Context:
    n_rows: int
    n_features: int
    n_classes: int
    cat_mask: list[bool]
    random_state: int = 0
    n_jobs: int = 1
    class_weight: str | None = None  # "balanced" or None


@dataclass
class ModelSpec:
    name: str
    kind: str                                   # preprocessor family, see preprocessing.make_preprocessor
    build: Callable[[dict, Context], Any]
    suggest: Callable[[Any], dict]
    portfolio: list[dict] = field(default_factory=lambda: [{}])
    applicable: Callable[[Context], bool] = lambda ctx: True


def _has(mod: str) -> bool:
    return importlib.util.find_spec(mod) is not None


# --------------------------------------------------------------------------- GBDTs
def _lgbm_build(p, ctx):
    from lightgbm import LGBMClassifier
    return LGBMClassifier(n_estimators=p.get("n_estimators", 300), learning_rate=p.get("learning_rate", 0.05),
                          num_leaves=p.get("num_leaves", 31), min_child_samples=p.get("min_child_samples", 20),
                          colsample_bytree=p.get("colsample_bytree", 1.0), subsample=p.get("subsample", 1.0),
                          subsample_freq=1 if p.get("subsample", 1.0) < 1.0 else 0,
                          reg_lambda=p.get("reg_lambda", 0.0), class_weight=ctx.class_weight,
                          random_state=ctx.random_state, n_jobs=ctx.n_jobs, verbose=-1)


def _lgbm_suggest(t):
    return dict(n_estimators=t.suggest_int("lgbm_n_estimators", 50, 1000, log=True),
                learning_rate=t.suggest_float("lgbm_learning_rate", 5e-3, 0.3, log=True),
                num_leaves=t.suggest_int("lgbm_num_leaves", 4, 256, log=True),
                min_child_samples=t.suggest_int("lgbm_min_child_samples", 2, 100, log=True),
                colsample_bytree=t.suggest_float("lgbm_colsample_bytree", 0.4, 1.0),
                subsample=t.suggest_float("lgbm_subsample", 0.5, 1.0),
                reg_lambda=t.suggest_float("lgbm_reg_lambda", 1e-3, 10.0, log=True))


def _xgb_build(p, ctx):
    from xgboost import XGBClassifier
    return XGBClassifier(n_estimators=p.get("n_estimators", 300), learning_rate=p.get("learning_rate", 0.05),
                         max_depth=p.get("max_depth", 6), min_child_weight=p.get("min_child_weight", 1.0),
                         subsample=p.get("subsample", 1.0), colsample_bytree=p.get("colsample_bytree", 1.0),
                         reg_lambda=p.get("reg_lambda", 1.0), reg_alpha=p.get("reg_alpha", 0.0),
                         tree_method="hist", random_state=ctx.random_state, n_jobs=ctx.n_jobs, verbosity=0)


def _xgb_suggest(t):
    return dict(n_estimators=t.suggest_int("xgb_n_estimators", 50, 1000, log=True),
                learning_rate=t.suggest_float("xgb_learning_rate", 5e-3, 0.3, log=True),
                max_depth=t.suggest_int("xgb_max_depth", 2, 10),
                min_child_weight=t.suggest_float("xgb_min_child_weight", 1.0, 20.0, log=True),
                subsample=t.suggest_float("xgb_subsample", 0.5, 1.0),
                colsample_bytree=t.suggest_float("xgb_colsample_bytree", 0.4, 1.0),
                reg_lambda=t.suggest_float("xgb_reg_lambda", 1e-3, 10.0, log=True),
                reg_alpha=t.suggest_float("xgb_reg_alpha", 1e-3, 10.0, log=True))


def _cat_build(p, ctx):
    from catboost import CatBoostClassifier
    return CatBoostClassifier(iterations=p.get("iterations", 500), learning_rate=p.get("learning_rate", None),
                              depth=p.get("depth", 6), l2_leaf_reg=p.get("l2_leaf_reg", 3.0),
                              auto_class_weights="Balanced" if ctx.class_weight else None,
                              random_seed=ctx.random_state, thread_count=ctx.n_jobs, verbose=0,
                              allow_writing_files=False)


def _cat_suggest(t):
    return dict(iterations=t.suggest_int("cat_iterations", 100, 1000, log=True),
                learning_rate=t.suggest_float("cat_learning_rate", 1e-2, 0.3, log=True),
                depth=t.suggest_int("cat_depth", 3, 8),
                l2_leaf_reg=t.suggest_float("cat_l2_leaf_reg", 1.0, 10.0, log=True))


def _hgb_build(p, ctx):
    return HistGradientBoostingClassifier(
        learning_rate=p.get("learning_rate", 0.1), max_iter=p.get("max_iter", 200),
        max_leaf_nodes=p.get("max_leaf_nodes", 31), min_samples_leaf=p.get("min_samples_leaf", 20),
        l2_regularization=p.get("l2_regularization", 0.0), max_features=p.get("max_features", 1.0),
        categorical_features=[i for i, m in enumerate(ctx.cat_mask) if m] or None,  # positions, see native_categorical_mask
        class_weight=ctx.class_weight, early_stopping=False, random_state=ctx.random_state)


def _hgb_suggest(t):
    return dict(learning_rate=t.suggest_float("hgb_learning_rate", 1e-2, 0.3, log=True),
                max_iter=t.suggest_int("hgb_max_iter", 50, 500, log=True),
                max_leaf_nodes=t.suggest_int("hgb_max_leaf_nodes", 4, 128, log=True),
                min_samples_leaf=t.suggest_int("hgb_min_samples_leaf", 2, 100, log=True),
                l2_regularization=t.suggest_float("hgb_l2_regularization", 1e-4, 10.0, log=True),
                max_features=t.suggest_float("hgb_max_features", 0.4, 1.0))


# --------------------------------------------------------------------------- bagged trees
def _forest_build(cls):
    def build(p, ctx):
        return cls(n_estimators=p.get("n_estimators", 300), max_features=p.get("max_features", "sqrt"),
                   min_samples_leaf=p.get("min_samples_leaf", 1), criterion=p.get("criterion", "gini"),
                   class_weight=ctx.class_weight, n_jobs=ctx.n_jobs, random_state=ctx.random_state)
    return build


def _forest_suggest(prefix):
    def suggest(t):
        return dict(max_features=t.suggest_float(f"{prefix}_max_features", 0.05, 1.0),
                    min_samples_leaf=t.suggest_int(f"{prefix}_min_samples_leaf", 1, 32, log=True),
                    criterion=t.suggest_categorical(f"{prefix}_criterion", ["gini", "entropy"]))
    return suggest


# --------------------------------------------------------------------------- dense models
def _lr_build(p, ctx):
    return LogisticRegression(C=p.get("C", 1.0), max_iter=2000, class_weight=ctx.class_weight)


def _svm_build(p, ctx):
    return SVC(C=p.get("C", 1.0), gamma=p.get("gamma", "scale"), probability=True,
               class_weight=ctx.class_weight, random_state=ctx.random_state)


def _knn_build(p, ctx):
    return KNeighborsClassifier(n_neighbors=p.get("n_neighbors", 15), weights=p.get("weights", "distance"),
                                n_jobs=ctx.n_jobs)


def _mlp_build(p, ctx):
    width, depth = p.get("width", 128), p.get("depth", 2)
    return MLPClassifier(hidden_layer_sizes=(width,) * depth, alpha=p.get("alpha", 1e-4),
                         learning_rate_init=p.get("learning_rate_init", 1e-3), early_stopping=True,
                         max_iter=500, random_state=ctx.random_state)


def default_registry() -> dict[str, ModelSpec]:
    reg: list[ModelSpec] = []
    if _has("lightgbm"):
        reg.append(ModelSpec("lightgbm", "native", _lgbm_build, _lgbm_suggest,
                             portfolio=[{}, dict(learning_rate=0.03, num_leaves=128, min_child_samples=5,
                                                 colsample_bytree=0.7, n_estimators=600)]))
    if _has("catboost"):
        reg.append(ModelSpec("catboost", "native", _cat_build, _cat_suggest,
                             applicable=lambda c: c.n_rows * c.n_features <= 5_000_000))
    if _has("xgboost"):
        reg.append(ModelSpec("xgboost", "native", _xgb_build, _xgb_suggest))
    reg += [
        ModelSpec("hist_gb", "native", _hgb_build, _hgb_suggest),
        ModelSpec("random_forest", "tree", _forest_build(RandomForestClassifier), _forest_suggest("rf")),
        ModelSpec("extra_trees", "tree", _forest_build(ExtraTreesClassifier), _forest_suggest("et")),
        ModelSpec("logreg", "dense", _lr_build,
                  lambda t: dict(C=t.suggest_float("lr_C", 1e-4, 1e2, log=True))),
        ModelSpec("svm", "dense", _svm_build,
                  lambda t: dict(C=t.suggest_float("svm_C", 1e-2, 1e3, log=True),
                                 gamma=t.suggest_float("svm_gamma", 1e-4, 1.0, log=True)),
                  applicable=lambda c: c.n_rows <= 5_000),
        ModelSpec("knn", "dense", _knn_build,
                  lambda t: dict(n_neighbors=t.suggest_int("knn_n_neighbors", 1, 100, log=True),
                                 weights=t.suggest_categorical("knn_weights", ["uniform", "distance"])),
                  applicable=lambda c: c.n_rows <= 50_000),
        ModelSpec("mlp", "dense", _mlp_build,
                  lambda t: dict(width=t.suggest_int("mlp_width", 16, 512, log=True),
                                 depth=t.suggest_int("mlp_depth", 1, 3),
                                 alpha=t.suggest_float("mlp_alpha", 1e-6, 1e-1, log=True),
                                 learning_rate_init=t.suggest_float("mlp_lr", 1e-4, 1e-2, log=True)),
                  applicable=lambda c: c.n_rows >= 200),
    ]
    return {m.name: m for m in reg}
