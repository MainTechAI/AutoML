"""Deterministic data checks: what the studio (and the AI assistant) knows about a table before any model runs.

Every check has a stable ``id``, a severity, plain-language text, and an optional machine-readable ``fix``
that the runner can apply (see ``apply_fixes``). Nothing here needs an LLM.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

MAX_PROFILE_ROWS = 50_000   # checks run on a sample; enough for every statistic below
LEAK_SCORE = 0.98           # one column alone predicting the target this well is almost never real
FIX_ACTIONS = ("drop_column", "convert_datetime", "drop_rare_classes", "text_categories")


def _kind(s: pd.Series) -> str:
    if pd.api.types.is_bool_dtype(s):
        return "boolean"
    if pd.api.types.is_datetime64_any_dtype(s):
        return "datetime"
    if pd.api.types.is_numeric_dtype(s):
        return "numeric"
    non_null = s.dropna().astype(str)
    if len(non_null) == 0:
        return "empty"
    sample = non_null.sample(min(len(non_null), 500), random_state=0)
    if pd.to_numeric(sample, errors="coerce").notna().mean() > 0.95:
        return "numeric"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if sample.str.len().between(6, 40).mean() > 0.9 and \
                pd.to_datetime(sample, errors="coerce", format="mixed").notna().mean() > 0.9:
            return "datetime"
    from automl_v2.text import is_text
    if is_text(s):  # the engine's own test, so the studio and the search agree on what is text
        return "text"
    return "categorical"


def _check(cid, severity, title, detail, column=None, fix=None):
    return dict(id=cid, severity=severity, title=title, detail=detail, column=column, fix=fix)


def _single_column_score(x: pd.Series, y: pd.Series) -> float:
    """Balanced accuracy of a depth-3 tree on one column (3-fold CV). Fast leakage screen."""
    from sklearn.model_selection import cross_val_score
    from sklearn.tree import DecisionTreeClassifier
    if pd.api.types.is_numeric_dtype(x):
        X = x.fillna(x.median() if x.notna().any() else 0).to_numpy().reshape(-1, 1)
    else:
        X = x.astype(str).astype("category").cat.codes.to_numpy().reshape(-1, 1)
    folds = int(min(3, y.value_counts().min()))
    if folds < 2:
        return 0.0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return float(cross_val_score(DecisionTreeClassifier(max_depth=3, random_state=0), X, y, cv=folds,
                                     scoring="balanced_accuracy").mean())


def profile(df: pd.DataFrame, target: str | None = None) -> dict:
    n = len(df)
    sample = df.sample(MAX_PROFILE_ROWS, random_state=0) if n > MAX_PROFILE_ROWS else df
    columns, checks = [], []
    for c in df.columns:
        s = sample[c]
        kind = _kind(s)
        nun = int(s.nunique(dropna=True))
        col = dict(name=c, kind=kind, missing=float(s.isna().mean()), unique=nun,
                   unique_ratio=float(nun / max(1, s.notna().sum())))
        if kind == "numeric":
            v = pd.to_numeric(s, errors="coerce")
            col.update(min=float(v.min()) if v.notna().any() else None, max=float(v.max()) if v.notna().any() else None,
                       mean=float(v.mean()) if v.notna().any() else None, std=float(v.std()) if v.notna().sum() > 1 else None)
        else:
            top = s.astype(str).where(s.notna()).value_counts().head(5)
            col["top"] = [dict(value=str(k), count=int(v)) for k, v in top.items()]
        columns.append(col)
        if c == target:
            continue
        constant = kind == "empty" or nun == 0 or (nun == 1 and col["missing"] == 0)  # blank vs filled is information
        if constant:
            checks.append(_check("constant", "warning", f"“{c}” has a single value",
                                 "It carries no information for a model.", c, dict(action="drop_column", column=c)))
        elif col["missing"] > 0.6:
            checks.append(_check("mostly_missing", "warning", f"“{c}” is {col['missing']:.0%} empty",
                                 "Mostly empty columns rarely help and can hide data-collection problems.", c,
                                 dict(action="drop_column", column=c)))
        integerish = kind != "numeric" or bool((pd.to_numeric(s.dropna(), errors="coerce") % 1 == 0).all())
        if nun > 50 and col["unique_ratio"] > 0.95 and integerish and kind in ("numeric", "categorical"):
            checks.append(_check("id_like", "warning", f"“{c}” looks like an ID",
                                 "Almost every row has its own value. IDs let a model memorise rows instead of "
                                 "learning patterns.", c, dict(action="drop_column", column=c)))
        elif kind == "categorical" and nun > 64:
            checks.append(_check("high_cardinality", "info", f"“{c}” has {nun} different values",
                                 "Models get how common each value is and how often each outcome occurs with it "
                                 "(target encoding, computed inside each validation fold), instead of arbitrary "
                                 "codes.", c))
        if kind == "datetime":
            checks.append(_check("datetime", "info", f"“{c}” contains dates",
                                 "Splitting dates into year, month, weekday and hour lets models use them.", c,
                                 dict(action="convert_datetime", column=c)))
        if kind == "text":
            checks.append(_check("text", "info", f"“{c}” looks like free text",
                                 "It is turned into text features (word and character patterns, or a local "
                                 "language model's embeddings; choose in the plan). You can also let an AI sort the "
                                 "texts into categories that you review.", c))

    dup = float(sample.duplicated().mean())
    if dup > 0.01:
        checks.append(_check("duplicates", "warning", f"{dup:.0%} of rows are exact duplicates",
                             "Duplicates can leak between training and test rows and inflate scores."))
    if n < 200:
        checks.append(_check("small_data", "warning", f"Only {n} rows",
                             "Scores on small data vary a lot; the confidence intervals will be wide."))

    tgt = None
    if target is not None:
        y = sample[target]
        counts = df[target].astype(str).where(df[target].notna()).value_counts()
        kind_y = next(col["kind"] for col in columns if col["name"] == target)
        task = "binary" if len(counts) == 2 else "multiclass"
        if kind_y == "numeric" and df[target].nunique() > max(20, 0.05 * n):
            task = "regression"
        tgt = dict(name=target, task=task, classes=[dict(value=str(k), count=int(v)) for k, v in counts.head(50).items()],
                   n_classes=int(len(counts)), missing=int(df[target].isna().sum()))
        if task == "regression":
            checks.append(_check("regression", "critical", f"“{target}” is a continuous number",
                                 "This studio builds classifiers so far. Choose a column with a few categories, or "
                                 "group the numbers into ranges first.", target))
        elif len(counts) < 2:
            checks.append(_check("one_class", "critical", "The target has only one value",
                                 "A model needs at least two outcomes to learn from.", target))
        else:
            minority = counts.min() / counts.sum()
            tgt["minority_share"] = float(minority)
            if minority < 0.1:
                checks.append(_check("imbalance", "warning",
                                     f"The rarest outcome is only {minority:.1%} of rows",
                                     "Accuracy is misleading here: predicting the common outcome every time already "
                                     "scores high. Use ROC AUC or balanced accuracy, and consider class weights.",
                                     target))
            rare = counts[counts < 5]
            if len(rare):
                checks.append(_check("rare_classes", "warning", f"{len(rare)} outcome(s) have fewer than 5 rows",
                                     "Too few examples to learn or to test. Dropping those rows makes the "
                                     "remaining results reliable.", target,
                                     dict(action="drop_rare_classes", column=target, min_count=5)))
        if tgt["missing"]:
            checks.append(_check("target_missing", "info", f"{tgt['missing']} rows have no target value",
                                 "They are left out of training and testing.", target))
        if task != "regression" and len(counts) >= 2:
            yy = y.astype(str)
            ok = y.notna()
            for col in columns:
                c = col["name"]
                if c == target or col["kind"] == "empty" or (col["unique"] <= 1 and col["missing"] == 0):
                    continue
                score = _single_column_score(sample.loc[ok, c], yy[ok])
                if score >= LEAK_SCORE:
                    checks.append(_check("leakage", "critical", f"“{c}” predicts the target almost perfectly",
                                         f"On its own it reaches {score:.1%} balanced accuracy. This usually means "
                                         "it is recorded after the outcome (target leakage) and won't be available "
                                         "when you predict.", c, dict(action="drop_column", column=c)))
                    continue
                miss = sample.loc[ok, c].isna()
                if 0.02 < miss.mean() < 0.98 and _single_column_score(miss.astype(int), yy[ok]) >= 0.95:
                    checks.append(_check("missing_leak", "critical", f"Whether “{c}” is filled reveals the target",
                                         "The column is empty for one outcome and filled for another, typical for "
                                         "fields completed after the event (e.g. a cancellation date).", c,
                                         dict(action="drop_column", column=c)))
    order = {"critical": 0, "warning": 1, "info": 2}
    checks.sort(key=lambda ch: order[ch["severity"]])
    return dict(n_rows=int(n), n_cols=int(df.shape[1]), profiled_rows=int(len(sample)), columns=columns,
                target=tgt, checks=checks, duplicate_share=dup)


def llm_view(prof: dict, df: pd.DataFrame | None = None, share_samples: bool = False) -> dict:
    """What is sent to an LLM: schema and aggregate statistics; raw rows only if the user opted in."""
    view = {k: prof[k] for k in ("n_rows", "n_cols", "target", "checks", "duplicate_share")}
    view["columns"] = [{k: v for k, v in c.items() if share_samples or k != "top"} for c in prof["columns"]]
    if share_samples and df is not None:
        view["sample_rows"] = df.head(5).astype(str).to_dict("records")
    return view


def apply_fixes(df: pd.DataFrame, target: str, fixes: list[dict]) -> tuple[pd.DataFrame, list[str]]:
    """Apply fix actions; returns the new frame and a human-readable log."""
    df = df[df[target].notna()].copy()
    log = []
    for fx in fixes or []:
        action, col = fx.get("action"), fx.get("column")
        if action not in FIX_ACTIONS:
            raise ValueError(f"unknown fix action {action!r}")
        if col not in df.columns:
            continue
        if action == "text_categories":
            continue  # applied inside the model (automl_v2 feature step), see runner
        if action == "drop_column" and col != target:
            df = df.drop(columns=[col])
            log.append(f"Dropped “{col}”")
        elif action == "convert_datetime" and col != target:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                d = pd.to_datetime(df[col], errors="coerce", format="mixed")
            for part in ("year", "month", "day", "dayofweek", "hour"):
                vals = getattr(d.dt, part)
                if vals.nunique(dropna=True) > 1:
                    df[f"{col}_{part}"] = vals
            df = df.drop(columns=[col])
            log.append(f"Split “{col}” into date parts")
        elif action == "drop_rare_classes":
            counts = df[target].value_counts()
            keep = counts[counts >= int(fx.get("min_count", 5))].index
            removed = int((~df[target].isin(keep)).sum())
            df = df[df[target].isin(keep)]
            log.append(f"Removed {removed} rows of rare outcomes")
    return df, log
