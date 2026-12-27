"""Leak-free preprocessing.

Everything here is an sklearn transformer that is *fitted inside each CV fold*,
so imputation statistics, category vocabularies, scaling and resampling never
see validation rows.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler, TargetEncoder

HGB_MAX_CATEGORIES = 250  # HistGradientBoosting native categorical limit is 255 bins
# More distinct values than this: frequency + target encoding instead of arbitrary codes or a truncated one-hot.
HIGH_CARDINALITY = 64


class HighCardinalityEncoder(BaseEstimator, TransformerMixin):
    """Frequency and target encoding for categoricals with many levels (zip codes, product or user IDs).

    Ordinal codes give such columns an arbitrary order that trees split on as if it meant something, and a
    one-hot encoding either explodes or (capped) lumps most levels together. Per column this outputs:
    * the level's share of the training rows (unseen levels: 0);
    * sklearn's ``TargetEncoder``: the level's smoothed class frequencies. ``fit_transform`` cross-fits them
      (each training row is encoded by a model that did not see it), so the encoding does not leak the row's
      own label; ``transform`` uses all training rows. One column for binary targets, one per class otherwise;
      for ``task="regression"`` one column, the level's smoothed mean target.
    It runs inside each CV fold like every other step.
    """

    def __init__(self, random_state: int = 0, task: str = "classification"):
        self.random_state = random_state
        self.task = task

    @staticmethod
    def _prep(X) -> np.ndarray:
        a = np.asarray(X, dtype=object)
        a = a.reshape(len(a), -1)
        return np.where(pd.isna(a), "__missing__", a).astype(str)

    def _freq(self, a):
        cols = [pd.Series(a[:, j]).map(m).fillna(0.0).to_numpy(dtype=float) for j, m in enumerate(self.freq_)]
        return np.column_stack(cols) if cols else np.zeros((len(a), 0))

    def fit(self, X, y):
        self.fit_transform(X, y)
        return self

    def fit_transform(self, X, y=None, **_):
        a = self._prep(X)
        self.n_features_in_ = a.shape[1]
        self.freq_ = [pd.Series(a[:, j]).value_counts(normalize=True).to_dict() for j in range(a.shape[1])]
        self.te_ = _target_encoder(self.random_state, y, self.task)
        te = self.te_.fit_transform(a, y)
        return np.hstack([self._freq(a), te]).astype(np.float64)

    def transform(self, X):
        a = self._prep(X)
        return np.hstack([self._freq(a), self.te_.transform(a)]).astype(np.float64)

    def get_feature_names_out(self, input_features=None):
        names = list(input_features) if input_features is not None else [f"x{j}" for j in range(self.n_features_in_)]
        te = self.te_.get_feature_names_out(names)
        return np.array([f"{n}__freq" for n in names] + [f"{n}__target" for n in te], dtype=object)


def _target_encoder(random_state: int, y, task: str = "classification") -> TargetEncoder:
    """Shuffled 5-fold cross-fitting (sklearn 1.9 takes a splitter; earlier versions shuffle and random_state).

    The task is given, not guessed from y: ``target_type="auto"`` reads a regression target of whole numbers as
    multiclass (one output column per distinct value), and a numeric target cannot be stratified."""
    import sklearn
    from sklearn.model_selection import KFold, StratifiedKFold
    regression = task == "regression"
    target_type = "continuous" if regression else "auto"
    if tuple(int(v) for v in sklearn.__version__.split(".")[:2]) >= (1, 9):
        counts = np.unique(y, return_counts=True)[1] if y is not None and not regression else np.array([0])
        cv = StratifiedKFold(5, shuffle=True, random_state=random_state) if counts.min() >= 5 else             KFold(5, shuffle=True, random_state=random_state)
        return TargetEncoder(target_type=target_type, cv=cv)
    return TargetEncoder(target_type=target_type, cv=5, shuffle=True, random_state=random_state)


class FillEmptyColumns(BaseEstimator, TransformerMixin):
    """Numeric columns that are entirely missing in the training rows become a constant 0 (same shape).

    They carry no information, and scikit-learn 1.9's HistGradientBoosting crashes on them while binning
    ("window shape cannot be larger than input array shape"); seen on KDDCup09_appetency. Other models ignore
    a constant column. Missing values elsewhere stay missing for the models that handle them natively.
    """

    def fit(self, X, y=None):
        a = np.asarray(X, dtype=np.float64)
        self.empty_ = np.isnan(a).all(axis=0) if a.size else np.zeros(a.shape[1], bool)
        self.n_features_in_ = a.shape[1]
        return self

    def transform(self, X):
        a = np.array(X, dtype=np.float64, copy=True)
        if self.empty_.any():
            a[:, self.empty_] = 0.0
        return a

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features if input_features is not None else
                          [f"x{j}" for j in range(self.n_features_in_)], dtype=object)


def plain_numbers(X: pd.DataFrame) -> pd.DataFrame:
    """``X`` with dates and durations (nanoseconds, for dates since 1970) and pandas' nullable numbers as ordinary
    numbers, NaN where missing.

    Training and prediction both use this. Left as they are, dates fail every model that also gets a number, and
    nullable numbers fail on their own missing value."""
    odd = [c for c, t in X.dtypes.items() if getattr(t, "kind", "O") in "mM"
           or (getattr(t, "kind", "O") in "iuf" and pd.api.types.is_extension_array_dtype(t))]
    if not odd:
        return X
    X = X.copy()  # not DataFrame.assign: column labels need not be text
    for c in odd:
        s = X[c]
        if s.dtype.kind in "mM":
            if s.dtype.kind == "M":
                s = s - pd.Timestamp(0, tz=getattr(s.dtype, "tz", None))
            X[c] = s.dt.total_seconds() * 1e9
        else:
            X[c] = s.to_numpy(dtype=float, na_value=np.nan)
    return X


def without_infinite(X: pd.DataFrame, columns: list) -> pd.DataFrame:
    """``X`` with infinite values of its numeric ``columns`` as missing: most models refuse them, so one in the new
    rows failed the whole prediction. Changes ``X`` in place."""
    if columns and np.isinf(X[columns].to_numpy(dtype=float, na_value=np.nan)).any():
        X[columns] = X[columns].replace([np.inf, -np.inf], np.nan)
    return X


def _label(v) -> str:
    return str(int(v)) if isinstance(v, (float, np.floating)) and float(v).is_integer() else str(v)


def category_labels(s: pd.Series) -> pd.Series:
    """A categorical column as text labels, with NaN for missing values.

    Training and prediction both use this, so a code is the same category whether a table holds it as the text "1",
    as 1 or as 1.0 (whole numbers turn into the last as soon as one value is missing), and a missing value is the same
    missing value: the encoders tell None from NaN."""
    a = s.to_numpy(dtype=object)
    missing = pd.isna(a)
    if pd.api.types.infer_dtype(a, skipna=True) != "string":
        a = np.array([None if m else _label(v) for v, m in zip(a, missing)], dtype=object)
    out = np.where(missing, np.nan, a) if missing.any() else a
    return pd.Series(out, index=s.index, dtype=object)


class MissingSafeSMOTE(BaseEstimator):
    """SMOTE for data that may hold missing values and rare classes, which imblearn's SMOTE refuses.

    The "native" preprocessor leaves missing values to the models, so every such trial failed. Neighbours are found,
    and synthetic rows made, on median-filled values; the real rows keep their missing values. A class with too few
    rows for five neighbours uses as many as it has; with a class of one row, rows are repeated instead.
    """

    def __init__(self, random_state: int = 0):
        self.random_state = random_state

    def fit_resample(self, X, y):
        from imblearn.over_sampling import SMOTE, RandomOverSampler
        X = np.asarray(X, dtype=np.float64)
        neighbours = min(5, int(np.unique(y, return_counts=True)[1].min()) - 1)
        if neighbours < 1:
            return RandomOverSampler(random_state=self.random_state).fit_resample(X, y)
        missing = np.isnan(X)
        filled = X
        if missing.any():
            medians = np.array([np.median(c[~m]) if not m.all() else 0.0 for c, m in zip(X.T, missing.T)])
            filled = np.where(missing, medians, X)
        out, y_out = SMOTE(random_state=self.random_state, k_neighbors=neighbours).fit_resample(filled, y)
        out[:len(X)] = X  # SMOTE puts the real rows first, the synthetic ones after them
        return out, y_out


def high_cardinality_columns(X: pd.DataFrame, cat: list[str], threshold: int = HIGH_CARDINALITY) -> list[str]:
    return [c for c in cat if X[c].nunique(dropna=True) > threshold]


def split_columns(X: pd.DataFrame, cat_features=None) -> tuple[list[str], list[str]]:
    """Return (numeric, categorical) column names.

    Categorical = explicitly listed, or object / category / bool / string dtype.
    """
    explicit = set()
    if cat_features is not None:
        for c in cat_features:
            explicit.add(X.columns[c] if isinstance(c, (int, np.integer)) else c)
    cat = [c for c in X.columns
           if c in explicit
           or isinstance(X[c].dtype, pd.CategoricalDtype)
           or pd.api.types.is_object_dtype(X[c])
           or pd.api.types.is_bool_dtype(X[c])
           or pd.api.types.is_string_dtype(X[c])]
    num = [c for c in X.columns if c not in cat]
    return num, cat


def make_preprocessor(kind: str, num: list[str], cat: list[str], high: list[str] = (), text: list[str] = (),
                      text_params: dict | None = None, random_state: int = 0,
                      task: str = "classification") -> ColumnTransformer:
    """Build a ColumnTransformer for a model family.

    kind:
      "tree"   ordinal-encoded categoricals, median-imputed numerics (no scaling)
      "native" ordinal-encoded categoricals FIRST, numerics left with NaN
               (for HistGradientBoosting / LightGBM / XGBoost, which handle NaN)
      "dense"  one-hot categoricals + imputed and standardised numerics
               (linear models, SVM, kNN, MLP)
    For every kind, ``high`` (high-cardinality categoricals) get frequency + target encoding (of the classes, or
    for ``task="regression"`` of the numeric target) and each ``text`` column becomes dense text features
    (automl_v2.text). The low-cardinality categoricals stay first, so their
    positions (0..len(cat)-1) are what native categorical support is told about.
    """
    blocks = _blocks(kind, num, cat)
    if high:
        enc = HighCardinalityEncoder(random_state, task)
        blocks.insert(1, ("high", make_pipeline(enc, StandardScaler()) if kind == "dense" else enc, list(high)))
    if text:
        from .text import TextEncoder
        params = dict(text_params or {})
        for i, c in enumerate(text):
            step = TextEncoder(name=f"text{i}", random_state=random_state, **params)
            blocks.append((f"text{i}", make_pipeline(step, StandardScaler()) if kind == "dense" else step, [c]))
    return ColumnTransformer(blocks, remainder="drop", verbose_feature_names_out=False)


def _blocks(kind: str, num: list[str], cat: list[str]) -> list:
    ordinal = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1,
                             encoded_missing_value=-1, dtype=np.float64)
    if kind == "native":
        return [("cat", ordinal, cat), ("num", FillEmptyColumns(), num)]
    if kind == "tree":
        return [("cat", ordinal, cat), ("num", SimpleImputer(strategy="median", keep_empty_features=True), num)]
    if kind == "dense":
        cat_pipe = make_pipeline(
            SimpleImputer(strategy="constant", fill_value="__missing__"),
            OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=5,
                          max_categories=32, sparse_output=False))
        num_pipe = make_pipeline(SimpleImputer(strategy="median", add_indicator=True,
                                               keep_empty_features=True),
                                 StandardScaler())
        return [("cat", cat_pipe, cat), ("num", num_pipe, num)]
    raise ValueError(f"unknown preprocessor kind {kind!r}")


def native_categorical_mask(X: pd.DataFrame, num: list[str], cat: list[str]) -> list[bool]:
    """Which leading (ordinal-encoded) columns of the "native" preprocessor are categorical: the
    low-cardinality categoricals within HistGradientBoosting's limit. Models use the positions, not the length:
    the high-cardinality and text blocks add a varying number of columns."""
    return [X[c].nunique(dropna=True) <= HGB_MAX_CATEGORIES for c in cat] + [False] * len(num)


def make_sampler(strategy: str | None, random_state: int):
    """Resampler placed *inside* an imblearn Pipeline, so it only touches training folds.

    Per Elor & Averbuch-Elor (2022), for strong learners threshold tuning or class
    weights are usually as good and cheaper; random over-sampling is as good as SMOTE.
    """
    if strategy in (None, "class_weight", "threshold"):
        return None
    if strategy == "oversample":
        from imblearn.over_sampling import RandomOverSampler
        return RandomOverSampler(random_state=random_state)
    if strategy == "undersample":
        from imblearn.under_sampling import RandomUnderSampler
        return RandomUnderSampler(random_state=random_state)
    if strategy == "smote":
        return MissingSafeSMOTE(random_state=random_state)
    raise ValueError(f"unknown imbalance strategy {strategy!r}")
