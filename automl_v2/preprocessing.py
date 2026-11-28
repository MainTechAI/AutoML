"""Leak-free preprocessing.

Everything here is an sklearn transformer that is *fitted inside each CV fold*,
so imputation statistics, category vocabularies, scaling and resampling never
see validation rows.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

HGB_MAX_CATEGORIES = 250  # HistGradientBoosting native categorical limit is 255 bins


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


def make_preprocessor(kind: str, num: list[str], cat: list[str]) -> ColumnTransformer:
    """Build a ColumnTransformer for a model family.

    kind:
      "tree"   ordinal-encoded categoricals, median-imputed numerics (no scaling)
      "native" ordinal-encoded categoricals FIRST, numerics left with NaN
               (for HistGradientBoosting / LightGBM / XGBoost, which handle NaN)
      "dense"  one-hot categoricals + imputed and standardised numerics
               (linear models, SVM, kNN, MLP)
    """
    ordinal = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1,
                             encoded_missing_value=-1, dtype=np.float64)
    if kind == "native":
        return ColumnTransformer([("cat", ordinal, cat), ("num", "passthrough", num)],
                                 remainder="drop", verbose_feature_names_out=False)
    if kind == "tree":
        return ColumnTransformer([("cat", ordinal, cat),
                                  ("num", SimpleImputer(strategy="median", keep_empty_features=True), num)],
                                 remainder="drop", verbose_feature_names_out=False)
    if kind == "dense":
        cat_pipe = make_pipeline(
            SimpleImputer(strategy="constant", fill_value="__missing__"),
            OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=5,
                          max_categories=32, sparse_output=False))
        num_pipe = make_pipeline(SimpleImputer(strategy="median", add_indicator=True,
                                               keep_empty_features=True),
                                 StandardScaler())
        return ColumnTransformer([("cat", cat_pipe, cat), ("num", num_pipe, num)],
                                 remainder="drop", verbose_feature_names_out=False)
    raise ValueError(f"unknown preprocessor kind {kind!r}")


def native_categorical_mask(X: pd.DataFrame, num: list[str], cat: list[str]) -> list[bool]:
    """Boolean mask matching the column order of the "native" preprocessor."""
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
        from imblearn.over_sampling import SMOTE
        return SMOTE(random_state=random_state)
    raise ValueError(f"unknown imbalance strategy {strategy!r}")
