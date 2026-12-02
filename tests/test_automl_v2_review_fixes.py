"""Regression tests for the v2.4.0 review findings in the AutoML core: target encoding for regression, the error
when no trial succeeds, text without a usable vocabulary, the text cache's locks, and baseline column types."""
import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import load_breast_cancer

from automl_v2 import AutoMLClassifier, AutoMLRegressor
from automl_v2.baselines import baseline_predictions
from automl_v2.preprocessing import HighCardinalityEncoder, make_preprocessor
from automl_v2.text import _LRU, TextCategorizer, TextEncoder, _fit_tfidf

RIDGE = dict(models=["ridge"], stacking=False, n_parallel=1)


def _ids(n=400, levels=100, seed=0):
    """One high-cardinality categorical whose levels carry the signal."""
    rng = np.random.default_rng(seed)
    codes = rng.integers(0, levels, n)
    return pd.DataFrame({"c": [f"id{v}" for v in codes]}), codes, rng


# ----------------------------------------------------------------------------- 1. target encoding for regression
def test_regression_target_encoding_is_one_column_for_whole_number_targets():
    X, codes, rng = _ids()
    y = (codes * 10 + rng.integers(0, 5, len(codes))).astype(float)  # whole numbers, hundreds of distinct values
    enc = HighCardinalityEncoder(task="regression")
    out = enc.fit_transform(X, y)
    assert out.shape == (400, 2)  # frequency + mean target; "auto" read y as multiclass: one column per value
    assert enc.te_.target_type_ == "continuous"
    assert np.corrcoef(enc.transform(X)[:, 1], y)[0, 1] > 0.9
    assert list(enc.get_feature_names_out(["c"])) == ["c__freq", "c__target"]
    for kind in ("dense", "native", "tree"):
        assert make_preprocessor(kind, [], [], high=["c"], task="regression").fit_transform(X, y).shape == (400, 2)


def test_regression_target_encoding_accepts_repeated_fractional_targets():
    X, codes, rng = _ids()
    y = rng.choice([0.5, 1.5, 2.25, 3.75], len(codes))  # every value often enough to "stratify" on: a splitter error
    assert HighCardinalityEncoder(task="regression").fit_transform(X, y).shape == (400, 2)


def test_classification_target_encoding_is_unchanged():
    X, codes, _ = _ids()
    assert HighCardinalityEncoder().fit_transform(X, codes % 2).shape == (400, 2)  # binary: one target column
    enc = HighCardinalityEncoder().fit(X, codes % 3)
    assert enc.transform(X).shape == (400, 4) and enc.te_.target_type_ == "multiclass"  # one per class
    assert make_preprocessor("dense", [], [], high=["c"]).fit_transform(X, codes % 3).shape == (400, 4)


def test_regressor_searches_with_a_high_cardinality_column():
    X, codes, rng = _ids()
    X["x"] = rng.normal(size=len(X))
    y = np.round(codes / 10) + rng.choice([0.25, 0.5, 0.75], len(X))  # repeated fractional values
    m = AutoMLRegressor(time_budget=3, **RIDGE).fit(X, y)
    assert m.high_cardinality_columns_ == ["c"]
    assert m.predict(X.iloc[:5]).shape == (5,)
    assert m.ensemble_oof_score_ > -2.0  # RMSE, negated; the target's own spread is about 2.9


# ----------------------------------------------------------------------------- 2. the error when no trial succeeds
def test_error_reports_why_the_trials_failed_not_limits_that_did_not_exclude_them(monkeypatch):
    X, codes, rng = _ids(120)

    def broken(self, *args, **kwargs):
        raise ValueError("boom: this data cannot be fitted")

    monkeypatch.setattr(AutoMLClassifier, "_evaluate", broken)
    for limits in ({}, dict(max_model_bytes=10 ** 9, min_score=-1e9)):  # limits that are set but exclude nothing
        with pytest.raises(RuntimeError) as e:
            AutoMLRegressor(time_budget=1, **RIDGE, **limits).fit(X, rng.normal(size=len(X)))
        msg = str(e.value)
        assert "ValueError: boom: this data cannot be fitted" in msg and "trial(s) failed" in msg
        assert "relax" not in msg and "max_model_bytes" not in msg and "min_score" not in msg


def test_error_names_only_the_limits_that_excluded_the_models():
    X, y = load_breast_cancer(return_X_y=True)
    with pytest.raises(RuntimeError, match="no feasible model") as e:
        AutoMLClassifier(max_model_bytes=10, max_predict_ms=1e9, time_budget=3, n_folds=3, models=["logreg"],
                         stacking=False).fit(X, y)
    msg = str(e.value)
    assert "max_model_bytes" in msg and "max_predict_ms" not in msg and "min_score" not in msg


def test_error_when_no_trial_finishes_in_the_time_budget():
    X, codes, rng = _ids(120)
    ticks = iter([0.0])  # the search starts at 0; every later look at the clock is far past the budget
    with pytest.raises(RuntimeError, match="time_budget") as e:
        AutoMLRegressor(time_budget=5, clock=lambda: next(ticks, 1e9), **RIDGE).fit(X, rng.normal(size=len(X)))
    assert "relax" not in str(e.value)


# ----------------------------------------------------------------------------- 3. TF-IDF without a vocabulary
@pytest.mark.parametrize("texts, width, vectorizers", [
    (["aaa", "bbb", "ccc", "ddd"], 1, 0),                    # no word and no character n-gram occurs twice
    (["only one row"], 1, 0),                                # min_df=2 cannot be met at all
    (["xabc", "abcz"], 1, 1),                                # one shared character n-gram: nothing to reduce
    (["alphabet", "alphanumeric", "alphabetical"], 2, 1),    # character n-grams only; at most rows - 1 components
])
def test_tfidf_text_step_survives_tiny_and_empty_vocabularies(texts, width, vectorizers):
    fitted = _fit_tfidf(pd.Series(texts), 8, 1000, 0)
    assert sum(v is not None for v in (fitted.word, fitted.char)) == vectorizers
    X = pd.DataFrame({"t": texts})
    enc = TextEncoder(n_components=8).fit(X)
    out = enc.transform(X)
    assert out.shape == (len(texts), width) and np.isfinite(out).all()
    assert len(enc.get_feature_names_out()) == width
    if fitted.reducer is None:
        assert not out.any()  # one constant column
    more = pd.DataFrame({"t": [f"unseen {i}" for i in range(20)]})  # more than 8 rows: the cached path
    assert enc.transform(more).shape == (20, width)


# ----------------------------------------------------------------------------- 4. TextCategorizer
TAXONOMY = {"a": ("Group A", "first"), "b": ("Group B", "second")}


def test_text_categorizer_fits_texts_that_share_no_character_ngram():
    cat = TextCategorizer("t", TAXONOMY).fit(["alpha", "bingo", "cursed", "dynamo"], ["a", "b", "a", "b"])
    ids, conf = cat.predict(["alpha", "bingo"])  # the words still tell them apart
    assert list(ids) == ["a", "b"] and (conf > 0.5).all()
    out = cat.transform(pd.DataFrame({"t": ["dynamo", None]}))
    assert out["t_group"].iloc[0] == "Group B" and pd.isna(out["t_group"].iloc[1])


def test_text_categorizer_fits_texts_without_any_vocabulary():
    cat = TextCategorizer("t", TAXONOMY).fit(["!!!", "???"], ["a", "b"])
    ids, conf = cat.predict(["!!!", "something new"])
    assert set(ids) <= {"a", "b"} and len(ids) == 2 and np.isfinite(conf).all()
    assert cat.transform(pd.DataFrame({"t": ["!!!", ""]}))["t_category_confidence"].notna().tolist() == [True, False]
    one = TextCategorizer("t", TAXONOMY).fit(["a single labelled example"], ["a"])  # min_df=2 with one text
    assert list(one.predict(["anything"])[0]) == ["a"]


# ----------------------------------------------------------------------------- 5. the text cache's per-key locks
def test_lru_drops_the_key_lock_when_compute_raises():
    cache = _LRU(4)

    def boom():
        raise RuntimeError("the embedding server is down")

    for _ in range(3):
        with pytest.raises(RuntimeError, match="server is down"):
            cache.get_or_compute("k", boom)
        assert cache.key_locks == {}
    assert cache.get_or_compute("k", lambda: 42) == 42 and cache.get_or_compute("k", boom) == 42
    assert cache.key_locks == {}


# ----------------------------------------------------------------------------- 6. baseline column types
def test_baselines_decide_column_types_on_the_training_rows():
    rng = np.random.default_rng(0)
    x = rng.normal(size=300)
    X = pd.DataFrame({"a": pd.Series([f"{v:.4f}" for v in x], dtype=object), "b": rng.normal(size=300),
                      "c": pd.Series(rng.choice(["x", "y", "7"], 300), dtype=object)})
    y = 3 * x + X.b.to_numpy() + (X.c == "x") + rng.normal(scale=0.1, size=300)
    Xtr, Xte = X.iloc[:200], X.iloc[200:].copy()
    Xte.iloc[0, 0] = "n/a"   # numbers stored as text in training, one stray string in the test rows
    Xte["c"] = "7"           # text in training; the test rows alone would parse as numbers
    b = {r["id"]: r["pred"] for r in baseline_predictions(Xtr, y[:200], Xte, "regression")}
    assert list(b) == ["random", "mean", "median", "linear", "tree"]  # the simple models are not dropped
    assert np.isfinite(b["linear"]).all()
    expected = y[200:] - (X.c[200:] == "x").to_numpy()  # what y would be with c == "7"
    assert np.corrcoef(b["linear"][1:, 0], expected[1:])[0, 1] > 0.95
