"""Model evaluation helpers: score a model and measure its size and single-row latency.

Only public scikit-learn APIs are used (the previous version imported private helpers such as
``_check_fit_params`` and ``_MultimetricScorer`` that were removed or changed in later releases).
"""
import pickle
import time

import numpy as np
from joblib import Parallel, delayed
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.metrics import check_scoring
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.metaestimators import available_if

__all__ = ['cross_val_score', 'split_val_score', 'LabelDecodingClassifier', 'to_float', 'to_str']

N_LATENCY_REPEATS = 5


def to_float(X):
    """Module-level so that pipelines using it stay picklable."""
    return np.asarray(X, dtype=float)


def to_str(X):
    """Cast categorical columns to strings, so mixed int/str columns can be encoded."""
    return np.asarray(X, dtype=object).astype(str)


def _take(X, idx):
    return X.iloc[idx] if hasattr(X, 'iloc') else X[idx]


def _measure(estimator, X_test):
    """Returns (pickled size in bytes, median single-row predict latency in milliseconds)."""
    size = len(pickle.dumps(estimator))
    row = X_test.iloc[:1] if hasattr(X_test, 'iloc') else X_test[:1]
    times = []
    for _ in range(N_LATENCY_REPEATS):
        start = time.perf_counter()
        estimator.predict(row)
        times.append(time.perf_counter() - start)
    return size, 1000.0 * float(np.median(times))


def _fit_and_score(estimator, X_train, X_test, y_train, y_test, scorer):
    start = time.perf_counter()
    estimator.fit(X_train, y_train)
    fit_time = time.perf_counter() - start

    start = time.perf_counter()
    score = float(scorer(estimator, X_test, y_test))
    score_time = time.perf_counter() - start

    size, latency_ms = _measure(estimator, X_test)
    return score, fit_time, score_time, latency_ms, size, fit_time + score_time


_KEYS = ['test_score', 'fit_time', 'score_time', 'inference_time', 'memory_fited', 'total_time']


def cross_val_score(estimator, X, y, cv, scoring=None, n_jobs=None):
    """K-fold evaluation of a fresh clone of ``estimator`` per fold.

    Returns a dict of per-fold arrays: test_score, fit_time (s), score_time (s),
    inference_time (ms, single row), memory_fited (bytes, pickled), total_time (s).
    Exceptions raised while fitting are propagated to the caller.
    """
    scorer = check_scoring(estimator, scoring=scoring)
    rows = Parallel(n_jobs=n_jobs)(
        delayed(_fit_and_score)(clone(estimator), _take(X, train), _take(X, test), _take(y, train), _take(y, test),
                                scorer)
        for train, test in cv.split(X, y))
    return {key: np.array(values) for key, values in zip(_KEYS, zip(*rows))}


def split_val_score(estimator, X_train, X_test, Y_train, Y_test, scoring):
    """Hold-out evaluation. Same keys as ``cross_val_score`` but scalar values. Fits ``estimator`` in place."""
    scorer = check_scoring(estimator, scoring=scoring)
    row = _fit_and_score(estimator, X_train, X_test, Y_train, Y_test, scorer)
    return dict(zip(_KEYS, row))


def _estimator_has(attr):
    return lambda self: hasattr(self.estimator, attr)


class LabelDecodingClassifier(ClassifierMixin, BaseEstimator):
    """Fits ``estimator`` on integer-encoded labels; ``predict`` returns the original labels.

    The search runs on encoded labels (XGBoost and some scorers need 0..K-1); the models that are
    returned and saved are wrapped in this class so they predict the labels the user passed in.
    """

    def __init__(self, estimator):
        self.estimator = estimator

    def fit(self, X, y):
        self.label_encoder_ = LabelEncoder().fit(y)
        self.classes_ = self.label_encoder_.classes_
        self.estimator_ = clone(self.estimator).fit(X, self.label_encoder_.transform(y))
        return self

    def predict(self, X):
        codes = np.asarray(self.estimator_.predict(X)).astype(int)
        return self.label_encoder_.inverse_transform(codes)

    @available_if(_estimator_has('predict_proba'))
    def predict_proba(self, X):
        return self.estimator_.predict_proba(X)

    @available_if(_estimator_has('decision_function'))
    def decision_function(self, X):
        return self.estimator_.decision_function(X)
