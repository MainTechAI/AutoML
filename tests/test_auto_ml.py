"""Regression tests for the original ModelSelection core (run: python -m pytest -q tests)."""
import os
import sys
import warnings

import joblib
import numpy as np
import pandas as pd
import pytest
from hyperopt import fmin, rand
from sklearn.base import BaseEstimator
from sklearn.datasets import load_breast_cancer, make_classification

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'auto_ml'))

import resampling  # noqa: E402
from auto import ModelSelection, parse_hyperparameter  # noqa: E402
from models import ModelHolder, XGBoost  # noqa: E402
from utility.data import split_features_and_label  # noqa: E402

ALL_OFF = {k: False for k in [
    "AdaBoost", "XGBoost", "MLP", "HistGB", "Ridge", "LinearSVC", "PassiveAggressive", "LogisticRegression",
    "LDA", "QDA", "Perceptron", "SVM", "RandomForest", "xRandTrees", "DecisionTree", "SGD", "KNeighbors",
    "NearestCentroid", "GaussianProcess", "GaussianNB", "Bagging(SVC)", "LabelSpreading", "BernoulliNB", "DBN",
    "FactorizationMachine", "PolynomialNetwork", "ELM"]}


def algos(*names):
    d = dict(ALL_OFF)
    d.update({n: True for n in names})
    return d


def selection(names, validation="5 fold CV", iterations=6, **kw):
    args = dict(experiment_name="exp", duration=60, min_accuracy=0.0, max_model_memory=10 ** 9,
                max_prediction_time=10 ** 4, max_train_time=10 ** 4, used_algorithms=algos(*names),
                metric="accuracy", validation=validation, iterations=iterations)
    args.update(kw)
    return ModelSelection(**args)


def noisy_breast_cancer():
    X, y = load_breast_cancer(return_X_y=True)
    rng = np.random.RandomState(0)
    return X, np.where(rng.rand(len(y)) < 0.2, 1 - y, y)  # 20% flipped labels: honest ceiling ~0.8


def test_gui_split_excludes_label_and_remaps_indices():
    DS = np.array([[1.0, 'a', 'yes', 'text', 0.5],
                   [2.0, 'b', 'no', 'text', 0.7]], dtype=object)
    # columns: 0 num, 1 cat, 2 label, 3 text, 4 num
    x, y, num, cat = split_features_and_label(DS, num_cols=[0, 4], cat_cols=[1], txt_cols=[3], label_col=2)
    assert x.shape == (2, 3) and list(y) == ['yes', 'no']
    assert 'yes' not in x[:, 0] and 'yes' not in x[:, 1]
    assert num == [0, 2] and cat == [1]


def test_label_noise_is_not_hidden_on_the_gui_path():
    X, y = noisy_breast_cancer()
    DS = np.column_stack([X, y]).astype(object)  # the table the GUI loads, label in the last column
    x, yy, num, cat = split_features_and_label(DS, list(range(X.shape[1])), [], [], X.shape[1])
    ms = selection(["DecisionTree"]).fit(x, yy, num_features=num, cat_features=cat)
    assert ms.optimal_results[0][0] < 0.88  # with the label among the features this was 1.0


def test_saved_model_is_fitted_and_predicts_original_labels(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    X, y = load_breast_cancer(return_X_y=True)
    labels = np.where(y == 1, "benign", "malignant")
    ms = selection(["RandomForest", "KNeighbors"], iterations=4).fit(X, labels)
    ms.save_results(n_best="Top 5")
    files = sorted(f for f in os.listdir(tmp_path / "exp") if f.endswith(".joblib"))
    assert files and (tmp_path / "exp" / "exp_results.xlsx").exists()
    for f in files:
        model = joblib.load(tmp_path / "exp" / f)
        assert set(model.predict(X[:20])) <= {"benign", "malignant"}


def test_cv_folds_are_stratified_and_shuffled():
    X, y = make_classification(300, 5, weights=[0.8], random_state=0)
    order = np.argsort(y)  # sorted by class, the layout that broke unshuffled KFold
    ms = selection(["DecisionTree"])
    for _, test in ms.kfold.split(X[order], y[order]):
        assert len(set(y[order][test])) == 2


SEEN = []


class SpySampler(BaseEstimator):
    def fit_resample(self, X, y):
        SEEN.append(len(y))
        return X, y


def test_resampling_happens_inside_training_folds(monkeypatch):
    SEEN.clear()
    monkeypatch.setattr(resampling, "make_samplers", lambda *a, **k: [SpySampler()])
    X, y = make_classification(300, 6, weights=[0.85], random_state=0)
    selection(["DecisionTree"], iterations=2, resampling="over").fit(X, y)
    # every CV fit sees 4/5 of the rows; only the final refit of the best model sees all 300
    assert SEEN.count(300) == 1 and len(SEEN) > 1 and all(n == 240 for n in SEEN if n != 300)


def test_resampling_with_categorical_features_runs():
    rng = np.random.RandomState(0)
    n = 300
    x = np.empty((n, 3), dtype=object)
    x[:, 0] = rng.randn(n)
    x[:, 1] = rng.choice(["a", "b", "c"], n)
    x[:, 2] = rng.choice([1, 2, 3], n)
    y = np.where(rng.rand(n) < 0.15, "rare", "common")
    for mode in ["over", "under", "combined"]:
        ms = selection(["RandomForest"], iterations=2, resampling=mode).fit(x, y, num_features=[0],
                                                                         cat_features=[1, 2])
        assert ms.optimal_results


def test_requirements_are_constraints(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    X, y = load_breast_cancer(return_X_y=True)
    ms = selection(["DecisionTree"], iterations=3, max_model_memory=10).fit(X, y)
    assert ms.status == "no_solution" and ms.optimal_results == []
    ms.save_results()  # must not crash when nothing is feasible

    ms = selection(["DecisionTree"], iterations=3).fit(X, y)
    t = ms.results_excel["prediction_time_ms"]
    assert (t > 0.01).all()  # milliseconds now; the old code compared seconds with a limit in ms


def test_bagging_svc_name_is_ascii_and_selectable():
    assert [m.short_name for m in ModelHolder().get_approved_models(algos("Bagging(SVC)"))] == ["Bagging(SVC)"]


def test_xgboost_space_tunes_more_than_learning_rate():
    # Sampled through fmin, as the search does (hyperopt's stochastic.sample breaks on NumPy >= 2.5)
    draws = []
    fmin(lambda p: draws.append(p) or 0.0, XGBoost().search_space["param"], algo=rand.suggest, max_evals=20,
         rstate=np.random.default_rng(0), show_progressbar=False)
    for key in ["n_estimators", "max_depth", "subsample", "reg_alpha"]:
        assert len({d[key] for d in draws}) > 5, key


@pytest.mark.parametrize("names", [["XGBoost"], ["AdaBoost"], ["Bagging(SVC)"], ["LDA"]])
def test_models_run_on_current_libraries(names):
    rng = np.random.RandomState(0)
    df = pd.DataFrame({"num": rng.randn(200), "cat": rng.choice(["a", "b"], 200)})
    y = np.where((df.num > 0) ^ (df.cat == "a"), "pos", "neg")
    df.loc[::13, "num"] = np.nan
    ms = selection(names, validation="holdout", iterations=3).fit(df.values.astype(object), y,
                                                                  num_features=[0], cat_features=[1])
    assert ms.status == "OK" and ms.optimal_results
    assert set(ms.get_model(0).predict(df.values[:5].astype(object))) <= {"pos", "neg"}


def test_parse_hyperparameter_is_safe():
    tree = parse_hyperparameter("DecisionTreeClassifier(max_depth=3, criterion=gini, class_weight=null)")
    assert tree.max_depth == 3 and tree.criterion == "gini" and tree.class_weight is None
    assert parse_hyperparameter("(100, 50)") == (100, 50)
    assert parse_hyperparameter("rbf") == "rbf"
    assert parse_hyperparameter("null") is None
    with pytest.raises(ValueError):
        parse_hyperparameter("__import__('os').system('echo hacked')")


def test_refitted_models_are_checked_against_the_limits(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    X, y = load_breast_cancer(return_X_y=True)
    knn = selection(["KNeighbors"], iterations=3).fit(X, y)
    fold_size = int(knn.results_excel.model_memory.max())  # k-NN fold models store 4/5 of the rows
    limit = fold_size + 1
    ms = selection(["KNeighbors", "LogisticRegression"], iterations=8, max_model_memory=limit).fit(X, y)
    ms.save_results(n_best="All", save_config=False)
    files = [f for f in os.listdir(tmp_path / "exp") if f.endswith(".joblib")]
    assert files and all(os.path.getsize(tmp_path / "exp" / f) <= limit for f in files)
    assert not any("KNeighbors" in f for f in files)  # feasible in CV, too large once refitted on every row
    assert all(r[3] <= limit for r in ms.optimal_results)


def test_metalearning_features_use_training_rows_only(monkeypatch):
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
    from meta_learning.util import utils as meta_utils
    seen = []
    monkeypatch.setattr(meta_utils, "extract_meta_features", lambda x, y, cat: seen.append(len(y)) or pd.Series())
    monkeypatch.setattr(meta_utils, "get_nearest_dids", lambda mf: [])
    X, y = make_classification(200, 5, random_state=0)
    with pytest.warns(UserWarning, match="experimental"):
        selection(["DecisionTree"], validation="holdout", iterations=2, metalearning=True).fit(X, y)
    assert seen == [160]  # the 40 holdout rows never reach the meta-feature extractor


def test_tpe_runs_past_the_random_startup_trials():
    # TPE replaces the 20 random start-up trials; on NumPy >= 2.5 hyperopt 0.2.7 crashed right there
    X, y = make_classification(150, 4, random_state=0)
    ms = selection(["DecisionTree", "GaussianNB"], validation="holdout", iterations=30).fit(X, y)
    assert ms.status == "OK" and len(ms.trials.trials) == 30


def test_old_openml_parameters_are_translated():
    from sklearn.ensemble import AdaBoostClassifier, RandomForestClassifier
    from auto import _modernize
    rf = _modernize(RandomForestClassifier, {"max_features": "auto", "bootstrap": True, "presort": False})
    assert rf == {"max_features": "sqrt", "bootstrap": True}  # 'auto' was removed in scikit-learn 1.3
    RandomForestClassifier(**rf)
    assert "estimator" in _modernize(AdaBoostClassifier, {"base_estimator": None, "learning_rate": 1.0})


def test_passive_aggressive_is_the_same_model_without_the_class_scikit_learn_removed(monkeypatch):
    """scikit-learn 1.10 removed PassiveAggressiveClassifier, and every search failed while listing the models.
    Where the class still exists, its replacement must learn the same weights."""
    import models
    from sklearn import linear_model
    X, y = make_classification(300, 8, n_informative=5, n_classes=3, random_state=0)
    old = getattr(linear_model, "PassiveAggressiveClassifier", None)
    monkeypatch.delattr(linear_model, "PassiveAggressiveClassifier", raising=False)
    assert "PassiveAggressive" in [m.short_name for m in ModelHolder().all_models]
    for loss in ("hinge", "squared_hinge"):
        new = models.passive_aggressive_classifier(C=0.7, loss=loss, random_state=1).fit(X, y)
        assert type(new) is linear_model.SGDClassifier and new.score(X, y) > 0.5
        if old is not None:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")  # deprecated since 1.8
                same = old(C=0.7, loss=loss, random_state=1).fit(X, y)
            assert np.allclose(new.coef_, same.coef_) and np.allclose(new.intercept_, same.intercept_)
