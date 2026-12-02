"""Model zoo: estimator factories, Optuna search spaces and a zero-shot default portfolio.

Every model is a ``ModelSpec``. Search spaces are written as plain functions of an
Optuna trial, so conditional spaces need no ``hp.choice`` nesting and every
hyperparameter that is declared is actually used (the old ``models.py`` declared
XGBoost ranges as tuples that were never sampled).

``portfolio`` holds configurations that are evaluated *before* TPE starts. Today it
is library defaults plus a few robust settings; this is also where meta-learned
warm-start configurations belong (see ``AutoMLClassifier(warm_start=...)``).

``default=False`` marks an *extra* family: searched only when asked for by name
(``models=[...]``). The default search (``models=None``) is the ten families the
benchmark measured; the extras are the classic models of the original auto_ml
(discriminant analysis, naive Bayes, single trees, AdaBoost, bagging, Gaussian
processes, linear models, nearest centroid and a class-frequency baseline).

``default_registry("regression")`` is the regression zoo (``regression_registry``): the same
boosting, forest, kNN, SVM and MLP families as regressors, ridge regression in place of
logistic regression, and as extras lasso, elastic net, Huber, single trees, AdaBoost,
bagging, Gaussian processes, SGD, linear SVR and a mean baseline. Families shared by name
with classification keep the same search-space parameter names.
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
    task: str = "classification"     # or "regression"


@dataclass
class ModelSpec:
    name: str
    kind: str                                   # preprocessor family, see preprocessing.make_preprocessor
    build: Callable[[dict, Context], Any]
    suggest: Callable[[Any], dict]
    portfolio: list[dict] = field(default_factory=lambda: [{}])
    applicable: Callable[[Context], bool] = lambda ctx: True
    default: bool = True                        # False: an extra family, searched only when named in models=
    requires: str | None = None                 # a module that must be installed (e.g. "torch"); else the family is skipped

    def installed(self) -> bool:
        return self.requires is None or _has(self.requires)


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


# --------------------------------------------------------------------------- extra (opt-in) families
def _lda_build(p, ctx):
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    return LinearDiscriminantAnalysis(solver="lsqr", shrinkage=p.get("shrinkage", "auto"))


def _qda_build(p, ctx):
    from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis
    return QuadraticDiscriminantAnalysis(reg_param=p.get("reg_param", 0.1))  # 0 is singular with one-hot columns


def _nb_build(p, ctx):
    from sklearn.naive_bayes import GaussianNB
    return GaussianNB(var_smoothing=p.get("var_smoothing", 1e-9))


def _tree_build(p, ctx):
    from sklearn.tree import DecisionTreeClassifier
    return DecisionTreeClassifier(max_depth=p.get("max_depth"), min_samples_leaf=p.get("min_samples_leaf", 1),
                                  criterion=p.get("criterion", "gini"), class_weight=ctx.class_weight,
                                  random_state=ctx.random_state)


def _ada_build(p, ctx):
    from sklearn.ensemble import AdaBoostClassifier
    from sklearn.tree import DecisionTreeClassifier
    return AdaBoostClassifier(DecisionTreeClassifier(max_depth=p.get("max_depth", 1), class_weight=ctx.class_weight),
                              n_estimators=p.get("n_estimators", 50), learning_rate=p.get("learning_rate", 1.0),
                              random_state=ctx.random_state)


def _bagging_build(p, ctx):
    from sklearn.ensemble import BaggingClassifier
    from sklearn.tree import DecisionTreeClassifier
    return BaggingClassifier(DecisionTreeClassifier(class_weight=ctx.class_weight), n_estimators=p.get("n_estimators", 10),
                             max_samples=p.get("max_samples", 1.0), max_features=p.get("max_features", 1.0),
                             n_jobs=ctx.n_jobs, random_state=ctx.random_state)


def _gp_build(p, ctx):
    from sklearn.gaussian_process import GaussianProcessClassifier
    from sklearn.gaussian_process.kernels import RBF, Matern
    kernel = {"rbf": RBF(), "matern15": Matern(nu=1.5), "matern25": Matern(nu=2.5)}[p.get("kernel", "rbf")]
    return GaussianProcessClassifier(1.0 * kernel, n_jobs=ctx.n_jobs, random_state=ctx.random_state)


def _sgd_build(p, ctx):
    from sklearn.linear_model import SGDClassifier
    return SGDClassifier(loss=p.get("loss", "log_loss"), alpha=p.get("alpha", 1e-4), penalty=p.get("penalty", "l2"),
                         class_weight=ctx.class_weight, random_state=ctx.random_state)


def _calibrated(make):
    """For models without probabilities (linear SVM, ridge): Platt scaling over 3 internal folds."""
    def build(p, ctx):
        from sklearn.calibration import CalibratedClassifierCV
        return CalibratedClassifierCV(make(p, ctx), cv=3)
    return build


def _linear_svc(p, ctx):
    from sklearn.svm import LinearSVC
    return LinearSVC(C=p.get("C", 1.0), class_weight=ctx.class_weight, random_state=ctx.random_state)


def _ridge(p, ctx):
    from sklearn.linear_model import RidgeClassifier
    return RidgeClassifier(alpha=p.get("alpha", 1.0), class_weight=ctx.class_weight)


def _centroid_build(p, ctx):
    from sklearn.neighbors import NearestCentroid
    return NearestCentroid(shrink_threshold=p.get("shrink_threshold"))


def _dummy_build(p, ctx):
    from sklearn.dummy import DummyClassifier
    return DummyClassifier(strategy="prior")


def extra_families() -> list[ModelSpec]:
    return [
        ModelSpec("lda", "dense", _lda_build,
                  lambda t: dict(shrinkage=t.suggest_float("lda_shrinkage", 1e-4, 1.0, log=True)), default=False),
        ModelSpec("qda", "dense", _qda_build,
                  lambda t: dict(reg_param=t.suggest_float("qda_reg_param", 1e-3, 1.0, log=True)),
                  applicable=lambda c: c.n_features <= 300, default=False),
        ModelSpec("naive_bayes", "dense", _nb_build,
                  lambda t: dict(var_smoothing=t.suggest_float("nb_var_smoothing", 1e-12, 1.0, log=True)), default=False),
        ModelSpec("decision_tree", "tree", _tree_build,
                  lambda t: dict(max_depth=t.suggest_int("dt_max_depth", 2, 30),
                                 min_samples_leaf=t.suggest_int("dt_min_samples_leaf", 1, 100, log=True),
                                 criterion=t.suggest_categorical("dt_criterion", ["gini", "entropy"])), default=False),
        ModelSpec("adaboost", "tree", _ada_build,
                  lambda t: dict(n_estimators=t.suggest_int("ada_n_estimators", 25, 500, log=True),
                                 learning_rate=t.suggest_float("ada_learning_rate", 0.01, 2.0, log=True),
                                 max_depth=t.suggest_int("ada_max_depth", 1, 4)), default=False),
        ModelSpec("bagging", "tree", _bagging_build,
                  lambda t: dict(n_estimators=t.suggest_int("bag_n_estimators", 10, 200, log=True),
                                 max_samples=t.suggest_float("bag_max_samples", 0.3, 1.0),
                                 max_features=t.suggest_float("bag_max_features", 0.3, 1.0)), default=False),
        ModelSpec("gaussian_process", "dense", _gp_build,
                  lambda t: dict(kernel=t.suggest_categorical("gp_kernel", ["rbf", "matern15", "matern25"])),
                  applicable=lambda c: c.n_rows <= 2_000, default=False),  # fitting is cubic in the rows
        ModelSpec("sgd", "dense", _sgd_build,
                  lambda t: dict(loss=t.suggest_categorical("sgd_loss", ["log_loss", "modified_huber"]),
                                 alpha=t.suggest_float("sgd_alpha", 1e-6, 1e-1, log=True),
                                 penalty=t.suggest_categorical("sgd_penalty", ["l2", "l1", "elasticnet"])), default=False),
        ModelSpec("linear_svc", "dense", _calibrated(_linear_svc),
                  lambda t: dict(C=t.suggest_float("lsvc_C", 1e-3, 1e2, log=True)), default=False),
        ModelSpec("ridge", "dense", _calibrated(_ridge),
                  lambda t: dict(alpha=t.suggest_float("ridge_alpha", 1e-3, 1e3, log=True)), default=False),
        ModelSpec("nearest_centroid", "dense", _centroid_build,
                  lambda t: dict(shrink_threshold=t.suggest_categorical("nc_shrink", [None, 0.1, 0.3, 1.0])),
                  default=False),
        ModelSpec("dummy", "dense", _dummy_build, lambda t: {}, default=False),
    ]


def default_registry(task: str = "classification", include_unavailable: bool = False) -> dict[str, ModelSpec]:
    """The model families for a task. Families whose optional library is missing (``requires``) are left out
    unless ``include_unavailable`` (the model guide describes every family)."""
    if task not in ("classification", "regression"):
        raise ValueError(f"unknown task {task!r}")
    reg = (regression_registry() if task == "regression" else _classification_registry()) | neural_families(task)
    return reg if include_unavailable else {k: v for k, v in reg.items() if v.installed()}


def _classification_registry() -> dict[str, ModelSpec]:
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
    return {m.name: m for m in reg + extra_families()}


# =========================================================================== regression
def _scaled_target(model):
    """Standardise the target for models whose fit depends on its scale (SVR's epsilon and C, MLP, SGD)."""
    from sklearn.compose import TransformedTargetRegressor
    from sklearn.preprocessing import StandardScaler
    return TransformedTargetRegressor(regressor=model, transformer=StandardScaler())


def _lgbm_reg(p, ctx):
    from lightgbm import LGBMRegressor
    return LGBMRegressor(n_estimators=p.get("n_estimators", 300), learning_rate=p.get("learning_rate", 0.05),
                         num_leaves=p.get("num_leaves", 31), min_child_samples=p.get("min_child_samples", 20),
                         colsample_bytree=p.get("colsample_bytree", 1.0), subsample=p.get("subsample", 1.0),
                         subsample_freq=1 if p.get("subsample", 1.0) < 1.0 else 0,
                         reg_lambda=p.get("reg_lambda", 0.0), random_state=ctx.random_state, n_jobs=ctx.n_jobs,
                         verbose=-1)


def _xgb_reg(p, ctx):
    from xgboost import XGBRegressor
    return XGBRegressor(n_estimators=p.get("n_estimators", 300), learning_rate=p.get("learning_rate", 0.05),
                        max_depth=p.get("max_depth", 6), min_child_weight=p.get("min_child_weight", 1.0),
                        subsample=p.get("subsample", 1.0), colsample_bytree=p.get("colsample_bytree", 1.0),
                        reg_lambda=p.get("reg_lambda", 1.0), reg_alpha=p.get("reg_alpha", 0.0),
                        tree_method="hist", random_state=ctx.random_state, n_jobs=ctx.n_jobs, verbosity=0)


def _cat_reg(p, ctx):
    from catboost import CatBoostRegressor
    return CatBoostRegressor(iterations=p.get("iterations", 500), learning_rate=p.get("learning_rate", None),
                             depth=p.get("depth", 6), l2_leaf_reg=p.get("l2_leaf_reg", 3.0), loss_function="RMSE",
                             random_seed=ctx.random_state, thread_count=ctx.n_jobs, verbose=0,
                             allow_writing_files=False)


def _hgb_reg(p, ctx):
    from sklearn.ensemble import HistGradientBoostingRegressor
    return HistGradientBoostingRegressor(
        learning_rate=p.get("learning_rate", 0.1), max_iter=p.get("max_iter", 200),
        max_leaf_nodes=p.get("max_leaf_nodes", 31), min_samples_leaf=p.get("min_samples_leaf", 20),
        l2_regularization=p.get("l2_regularization", 0.0), max_features=p.get("max_features", 1.0),
        categorical_features=[i for i, m in enumerate(ctx.cat_mask) if m] or None,
        early_stopping=False, random_state=ctx.random_state)


def _forest_reg(cls_name):
    def build(p, ctx):
        from sklearn import ensemble
        cls = getattr(ensemble, cls_name)
        return cls(n_estimators=p.get("n_estimators", 300), max_features=p.get("max_features", 1.0),
                   min_samples_leaf=p.get("min_samples_leaf", 1), n_jobs=ctx.n_jobs, random_state=ctx.random_state)
    return build


def _forest_reg_suggest(prefix):
    def suggest(t):
        return dict(max_features=t.suggest_float(f"{prefix}_max_features", 0.05, 1.0),
                    min_samples_leaf=t.suggest_int(f"{prefix}_min_samples_leaf", 1, 32, log=True))
    return suggest


def _ridge_reg(p, ctx):
    from sklearn.linear_model import Ridge
    return Ridge(alpha=p.get("alpha", 1.0))


def _svr(p, ctx):
    from sklearn.svm import SVR
    return _scaled_target(SVR(C=p.get("C", 1.0), gamma=p.get("gamma", "scale"), epsilon=p.get("epsilon", 0.1)))


def _knn_reg(p, ctx):
    from sklearn.neighbors import KNeighborsRegressor
    return KNeighborsRegressor(n_neighbors=p.get("n_neighbors", 15), weights=p.get("weights", "distance"),
                               n_jobs=ctx.n_jobs)


def _mlp_reg(p, ctx):
    from sklearn.neural_network import MLPRegressor
    width, depth = p.get("width", 128), p.get("depth", 2)
    return _scaled_target(MLPRegressor(hidden_layer_sizes=(width,) * depth, alpha=p.get("alpha", 1e-4),
                                       learning_rate_init=p.get("learning_rate_init", 1e-3), early_stopping=True,
                                       max_iter=500, random_state=ctx.random_state))


def _lasso(p, ctx):
    from sklearn.linear_model import Lasso
    return _scaled_target(Lasso(alpha=p.get("alpha", 0.01), max_iter=5000))


def _elastic_net(p, ctx):
    from sklearn.linear_model import ElasticNet
    return _scaled_target(ElasticNet(alpha=p.get("alpha", 0.01), l1_ratio=p.get("l1_ratio", 0.5), max_iter=5000))


def _huber(p, ctx):
    from sklearn.linear_model import HuberRegressor
    return _scaled_target(HuberRegressor(epsilon=p.get("epsilon", 1.35), alpha=p.get("alpha", 1e-4), max_iter=1000))


def _tree_reg(p, ctx):
    from sklearn.tree import DecisionTreeRegressor
    return DecisionTreeRegressor(max_depth=p.get("max_depth"), min_samples_leaf=p.get("min_samples_leaf", 1),
                                 random_state=ctx.random_state)


def _ada_reg(p, ctx):
    from sklearn.ensemble import AdaBoostRegressor
    from sklearn.tree import DecisionTreeRegressor
    return AdaBoostRegressor(DecisionTreeRegressor(max_depth=p.get("max_depth", 3)),
                             n_estimators=p.get("n_estimators", 50), learning_rate=p.get("learning_rate", 1.0),
                             loss=p.get("loss", "linear"), random_state=ctx.random_state)


def _bagging_reg(p, ctx):
    from sklearn.ensemble import BaggingRegressor
    from sklearn.tree import DecisionTreeRegressor
    return BaggingRegressor(DecisionTreeRegressor(), n_estimators=p.get("n_estimators", 10),
                            max_samples=p.get("max_samples", 1.0), max_features=p.get("max_features", 1.0),
                            n_jobs=ctx.n_jobs, random_state=ctx.random_state)


def _gp_reg(p, ctx):
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import RBF, Matern, WhiteKernel
    kernel = {"rbf": RBF(), "matern15": Matern(nu=1.5), "matern25": Matern(nu=2.5)}[p.get("kernel", "rbf")]
    return GaussianProcessRegressor(1.0 * kernel + WhiteKernel(), normalize_y=True, random_state=ctx.random_state)


def _sgd_reg(p, ctx):
    from sklearn.linear_model import SGDRegressor
    return _scaled_target(SGDRegressor(loss=p.get("loss", "squared_error"), alpha=p.get("alpha", 1e-4),
                                       penalty=p.get("penalty", "l2"), random_state=ctx.random_state))


def _linear_svr(p, ctx):
    from sklearn.svm import LinearSVR
    return _scaled_target(LinearSVR(C=p.get("C", 1.0), epsilon=p.get("epsilon", 0.0), max_iter=5000,
                                    random_state=ctx.random_state))


def _dummy_reg(p, ctx):
    from sklearn.dummy import DummyRegressor
    return DummyRegressor(strategy="mean")


def regression_registry() -> dict[str, ModelSpec]:
    reg: list[ModelSpec] = []
    if _has("lightgbm"):
        reg.append(ModelSpec("lightgbm", "native", _lgbm_reg, _lgbm_suggest,
                             portfolio=[{}, dict(learning_rate=0.03, num_leaves=128, min_child_samples=5,
                                                 colsample_bytree=0.7, n_estimators=600)]))
    if _has("catboost"):
        reg.append(ModelSpec("catboost", "native", _cat_reg, _cat_suggest,
                             applicable=lambda c: c.n_rows * c.n_features <= 5_000_000))
    if _has("xgboost"):
        reg.append(ModelSpec("xgboost", "native", _xgb_reg, _xgb_suggest))
    reg += [
        ModelSpec("hist_gb", "native", _hgb_reg, _hgb_suggest),
        ModelSpec("random_forest", "tree", _forest_reg("RandomForestRegressor"), _forest_reg_suggest("rf")),
        ModelSpec("extra_trees", "tree", _forest_reg("ExtraTreesRegressor"), _forest_reg_suggest("et")),
        ModelSpec("ridge", "dense", _ridge_reg,
                  lambda t: dict(alpha=t.suggest_float("ridge_alpha", 1e-3, 1e3, log=True))),
        ModelSpec("svm", "dense", _svr,
                  lambda t: dict(C=t.suggest_float("svm_C", 1e-2, 1e3, log=True),
                                 gamma=t.suggest_float("svm_gamma", 1e-4, 1.0, log=True),
                                 epsilon=t.suggest_float("svm_epsilon", 1e-3, 1.0, log=True)),
                  applicable=lambda c: c.n_rows <= 5_000),
        ModelSpec("knn", "dense", _knn_reg,
                  lambda t: dict(n_neighbors=t.suggest_int("knn_n_neighbors", 1, 100, log=True),
                                 weights=t.suggest_categorical("knn_weights", ["uniform", "distance"])),
                  applicable=lambda c: c.n_rows <= 50_000),
        ModelSpec("mlp", "dense", _mlp_reg,
                  lambda t: dict(width=t.suggest_int("mlp_width", 16, 512, log=True),
                                 depth=t.suggest_int("mlp_depth", 1, 3),
                                 alpha=t.suggest_float("mlp_alpha", 1e-6, 1e-1, log=True),
                                 learning_rate_init=t.suggest_float("mlp_lr", 1e-4, 1e-2, log=True)),
                  applicable=lambda c: c.n_rows >= 200),
        # extra (opt-in) families
        ModelSpec("lasso", "dense", _lasso,
                  lambda t: dict(alpha=t.suggest_float("lasso_alpha", 1e-5, 1.0, log=True)), default=False),
        ModelSpec("elastic_net", "dense", _elastic_net,
                  lambda t: dict(alpha=t.suggest_float("enet_alpha", 1e-5, 1.0, log=True),
                                 l1_ratio=t.suggest_float("enet_l1_ratio", 0.05, 0.95)), default=False),
        ModelSpec("huber", "dense", _huber,
                  lambda t: dict(epsilon=t.suggest_float("huber_epsilon", 1.05, 3.0),
                                 alpha=t.suggest_float("huber_alpha", 1e-6, 1.0, log=True)), default=False),
        ModelSpec("decision_tree", "tree", _tree_reg,
                  lambda t: dict(max_depth=t.suggest_int("dt_max_depth", 2, 30),
                                 min_samples_leaf=t.suggest_int("dt_min_samples_leaf", 1, 100, log=True)),
                  default=False),
        ModelSpec("adaboost", "tree", _ada_reg,
                  lambda t: dict(n_estimators=t.suggest_int("ada_n_estimators", 25, 500, log=True),
                                 learning_rate=t.suggest_float("ada_learning_rate", 0.01, 2.0, log=True),
                                 max_depth=t.suggest_int("ada_max_depth", 1, 6),
                                 loss=t.suggest_categorical("ada_loss", ["linear", "square", "exponential"])),
                  default=False),
        ModelSpec("bagging", "tree", _bagging_reg,
                  lambda t: dict(n_estimators=t.suggest_int("bag_n_estimators", 10, 200, log=True),
                                 max_samples=t.suggest_float("bag_max_samples", 0.3, 1.0),
                                 max_features=t.suggest_float("bag_max_features", 0.3, 1.0)), default=False),
        ModelSpec("gaussian_process", "dense", _gp_reg,
                  lambda t: dict(kernel=t.suggest_categorical("gp_kernel", ["rbf", "matern15", "matern25"])),
                  applicable=lambda c: c.n_rows <= 2_000, default=False),
        ModelSpec("sgd", "dense", _sgd_reg,
                  lambda t: dict(loss=t.suggest_categorical("sgd_loss", ["squared_error", "huber"]),
                                 alpha=t.suggest_float("sgd_alpha", 1e-6, 1e-1, log=True),
                                 penalty=t.suggest_categorical("sgd_penalty", ["l2", "l1", "elasticnet"])),
                  default=False),
        ModelSpec("linear_svr", "dense", _linear_svr,
                  lambda t: dict(C=t.suggest_float("lsvr_C", 1e-3, 1e2, log=True),
                                 epsilon=t.suggest_float("lsvr_epsilon", 1e-4, 1.0, log=True)), default=False),
        ModelSpec("dummy", "dense", _dummy_reg, lambda t: {}, default=False),
    ]
    return {m.name: m for m in reg}


# =========================================================================== neural networks (PyTorch, optional)
MAX_TOKENS = 100  # token networks: input columns after encoding (the largest FT-Transformer then needs ~2.5 GB)


def _torch(arch: str, task: str):
    def build(p, ctx):
        from .neural import TOKEN_ARCHITECTURES, TorchClassifier, TorchRegressor
        kw = dict(arch=arch, random_state=ctx.random_state, n_jobs=ctx.n_jobs,
                  max_tokens=MAX_TOKENS if arch in TOKEN_ARCHITECTURES else None, **p)
        if task == "regression":
            return TorchRegressor(**kw)
        return TorchClassifier(class_weight=ctx.class_weight, **kw)  # weights the loss
    return build


def _train_space(t, prefix: str) -> dict:
    return dict(dropout=t.suggest_float(f"{prefix}_dropout", 0.0, 0.5),
                lr=t.suggest_float(f"{prefix}_lr", 1e-4, 3e-3, log=True),
                weight_decay=t.suggest_float(f"{prefix}_weight_decay", 1e-6, 1e-2, log=True),
                batch_size=t.suggest_categorical(f"{prefix}_batch_size", [128, 256, 512]))


def neural_families(task: str = "classification") -> dict[str, ModelSpec]:
    """MLP, ResNet, FT-Transformer, LSTM, GRU and 1-D CNN in PyTorch (automl_v2.neural), on CPU or GPU. Opt-in, and
    only when torch is installed. The token-based architectures attend to or read every column, so they are
    limited to MAX_TOKENS columns after encoding: one-hot encoding turns a categorical column into up to 32, and
    text and missing-value indicators add more. The context only knows the columns of the table, so a table with
    more of those than tokens allowed is left out here, and the estimator checks the encoded width when it is
    fitted (its error makes that trial a failed one)."""
    few_columns = lambda c: c.n_rows >= 100 and c.n_features <= MAX_TOKENS  # noqa: E731
    enough_rows = lambda c: c.n_rows >= 100  # noqa: E731
    specs = [
        ModelSpec("torch_mlp", "dense", _torch("mlp", task),
                  lambda t: dict(width=t.suggest_int("tmlp_width", 64, 1024, log=True),
                                 depth=t.suggest_int("tmlp_depth", 1, 4), **_train_space(t, "tmlp")),
                  applicable=enough_rows),
        ModelSpec("resnet", "dense", _torch("resnet", task),
                  lambda t: dict(width=t.suggest_int("resnet_width", 64, 512, log=True),
                                 depth=t.suggest_int("resnet_depth", 1, 6), **_train_space(t, "resnet")),
                  applicable=enough_rows),
        ModelSpec("ft_transformer", "dense", _torch("ft_transformer", task),
                  lambda t: dict(d_token=t.suggest_categorical("ftt_d_token", [64, 128, 192]),
                                 depth=t.suggest_int("ftt_depth", 1, 4), **_train_space(t, "ftt")),
                  applicable=few_columns),
        ModelSpec("lstm", "dense", _torch("lstm", task),
                  lambda t: dict(d_token=t.suggest_categorical("lstm_d_token", [16, 32, 64]),
                                 width=t.suggest_int("lstm_width", 32, 256, log=True),
                                 depth=t.suggest_int("lstm_depth", 1, 2),
                                 bidirectional=t.suggest_categorical("lstm_bidirectional", [False, True]),
                                 **_train_space(t, "lstm")),
                  applicable=few_columns),
        ModelSpec("gru", "dense", _torch("gru", task),
                  lambda t: dict(d_token=t.suggest_categorical("gru_d_token", [16, 32, 64]),
                                 width=t.suggest_int("gru_width", 32, 256, log=True),
                                 depth=t.suggest_int("gru_depth", 1, 2),
                                 bidirectional=t.suggest_categorical("gru_bidirectional", [False, True]),
                                 **_train_space(t, "gru")),
                  applicable=few_columns),
        ModelSpec("cnn1d", "dense", _torch("cnn", task),
                  lambda t: dict(d_token=t.suggest_categorical("cnn_d_token", [16, 32, 64]),
                                 width=t.suggest_int("cnn_width", 32, 256, log=True),
                                 depth=t.suggest_int("cnn_depth", 1, 4), **_train_space(t, "cnn")),
                  applicable=few_columns),
    ]
    for s in specs:
        s.default, s.requires = False, "torch"
    return {s.name: s for s in specs}
