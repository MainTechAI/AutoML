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
TASKS = ("classification", "regression")
FIX_ACTIONS = ("drop_column", "convert_datetime", "drop_rare_classes", "text_categories")
# The checks that look at the target. Their fixes are on by default, so a run never takes one on trust: it repeats
# the check on the rows it trains on (``tag_fixes``, ``confirmed_fixes``).
TARGET_CHECKS = ("leakage", "missing_leak")
# What a run uses unless its request says otherwise (the app never does). The checks that look at the target leave
# out the test rows of exactly this split, see ``reserved_test_rows``.
DEFAULT_TEST_SIZE, DEFAULT_SEED = 0.2, 0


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
                parse_dates(sample).notna().mean() > 0.9:
            return "datetime"
    from automl_v2.text import is_text
    if is_text(s):  # the engine's own test, so the studio and the search agree on what is text
        return "text"
    return "categorical"


def parse_dates(s: pd.Series) -> pd.Series:
    """Dates in any common form; what is none is missing. Times with a UTC offset are read as UTC: summer and winter
    time in one column have two, and pandas refuses such a mix otherwise."""
    return pd.to_datetime(s, errors="coerce", format="mixed", utc=True)


def _check(cid, severity, title, detail, column=None, fix=None):
    return dict(id=cid, severity=severity, title=title, detail=detail, column=column, fix=fix)


def _single_column_r2(x: pd.Series, y: pd.Series) -> float:
    """R^2 of a depth-6 tree on one column (3-fold CV): the leakage screen for a numeric target."""
    from sklearn.model_selection import KFold, cross_val_score
    from sklearn.tree import DecisionTreeRegressor
    if pd.api.types.is_numeric_dtype(x):
        X = x.fillna(x.median() if x.notna().any() else 0).to_numpy().reshape(-1, 1)
    else:
        X = x.astype(str).astype("category").cat.codes.to_numpy().reshape(-1, 1)
    if len(y) < 30 or y.nunique() < 2:
        return 0.0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return float(cross_val_score(DecisionTreeRegressor(max_depth=6, random_state=0), X, y,
                                     cv=KFold(3, shuffle=True, random_state=0), scoring="r2").mean())


def target_task(df: pd.DataFrame, target: str, kind: str | None = None) -> str:
    """"regression" for a numeric column with many different values, else "classification" (binary or
    multiclass). A numeric column with few values (ratings, counts) is a classification by default."""
    s = df[target]
    kind = kind or _kind(s.sample(min(len(s), MAX_PROFILE_ROWS), random_state=0) if len(s) > MAX_PROFILE_ROWS else s)
    if kind == "numeric" and s.nunique() > max(20, 0.05 * len(df)):
        return "regression"
    return "classification"


def _single_column_score(x: pd.Series, y: pd.Series) -> float:
    """Balanced accuracy of a small tree on one column (3-fold CV). Fast leakage screen."""
    from sklearn.model_selection import cross_val_score
    from sklearn.tree import DecisionTreeClassifier
    if pd.api.types.is_numeric_dtype(x):
        X = x.fillna(x.median() if x.notna().any() else 0).to_numpy().reshape(-1, 1)
    else:
        X = x.astype(str).astype("category").cat.codes.to_numpy().reshape(-1, 1)
    counts = y.value_counts()
    counts = counts[counts >= 3]  # one row of a class (a typo) must not switch the check off for the others
    if len(counts) < 2:  # and with one class every column "predicts" it perfectly
        return 0.0
    kept = y.isin(counts.index).to_numpy()
    X, y = X[kept], y[kept]
    # a depth of 3 has 8 leaves, too few to tell more classes than that apart
    size = dict(max_depth=3) if len(counts) <= 4 else dict(max_leaf_nodes=2 * len(counts))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return float(cross_val_score(DecisionTreeClassifier(**size, random_state=0), X, y, cv=3,
                                     scoring="balanced_accuracy").mean())


def usable_target(s: pd.Series, task: str) -> tuple[pd.Series, np.ndarray]:
    """The target as a run reads it, and which rows can be trained and tested on: rows with a target, and for
    regression only those whose target is a finite number (text, blanks and +-inf are left out)."""
    if task == "regression":
        y = pd.to_numeric(s, errors="coerce")
        return y, np.isfinite(y.to_numpy(dtype=float, na_value=np.nan))
    return s, s.notna().to_numpy()


def _picked(n: int) -> np.ndarray | None:
    """The positions of the rows the checks look at in a table of ``n`` rows, as ``df.sample(MAX_PROFILE_ROWS,
    random_state=0)`` takes them (None: every row)."""
    return pd.Series(np.arange(n)).sample(MAX_PROFILE_ROWS, random_state=0).to_numpy() if n > MAX_PROFILE_ROWS else None


def _target_rows(df: pd.DataFrame, target: str, task: str, rows: np.ndarray):
    """(the rows of ``df`` the checks look at, their target as the checks read it, which of them count): the
    checked rows (``_picked``) that are in the boolean mask ``rows`` and have a usable target."""
    picked = _picked(len(df))
    sample = df.iloc[picked] if picked is not None else df
    yy, ok = usable_target(sample[target], task)
    yy = yy if task == "regression" else sample[target].astype(str)
    return sample, yy, ok & (rows[picked] if picked is not None else rows)


def target_check(x: pd.Series, y: pd.Series, regression: bool) -> tuple[str, float] | None:
    """Does this column alone give the target away on these rows? ("leakage", its score) when a small tree on it
    predicts the target almost perfectly, ("missing_leak", that score) when whether it is filled does, else None."""
    score_fn = _single_column_r2 if regression else _single_column_score
    score = score_fn(x, y)
    if score >= LEAK_SCORE:
        return "leakage", score
    miss = x.isna()
    if 0.02 < miss.mean() < 0.98:
        score = score_fn(miss.astype(int), y)
        if score >= 0.95:
            return "missing_leak", score
    return None


def tag_fixes(fixes: list[dict], prof: dict) -> list[dict]:
    """The fixes of a run for the target ``prof`` describes, each ``drop_column`` that one of the ``TARGET_CHECKS``
    proposes marked with that check (``check``).

    The mark is set here and nowhere else, whoever sent the fix. It tells the runner which drops were decided by
    looking at the target: those it decides again on its own training rows (``confirmed_fixes``). Every other fix
    was decided without the target, or by the user, and is applied as it is."""
    found = {c["fix"]["column"]: c["id"] for c in prof.get("checks") or []
             if c["id"] in TARGET_CHECKS and c.get("fix")}
    out = []
    for fx in fixes or []:
        fx = {k: v for k, v in fx.items() if k != "check"}
        if fx.get("action") == "drop_column" and fx.get("column") in found:
            fx["check"] = found[fx["column"]]
        out.append(fx)
    return out


def marked_fixes(fixes: list[dict], df: pd.DataFrame, target: str) -> list[dict]:
    """The fixes that came from a check that looks at the target (``tag_fixes``) and can drop a column of ``df``."""
    return [fx for fx in fixes or [] if fx.get("check") in TARGET_CHECKS and fx.get("action") == "drop_column"
            and fx.get("column") in df.columns and fx.get("column") != target]


def confirmed_fixes(df: pd.DataFrame, target: str, task: str, fixes: list[dict],
                    train: np.ndarray) -> tuple[list[dict], list[str]]:
    """``fixes`` as a model trained on the rows ``train`` (a boolean mask over the raw table ``df``) gets them,
    and the columns whose drop was not confirmed.

    A drop proposed by a check that looks at the target is a decision made from labels. Like everything else that
    is fitted, it has to be made from the labels the model learns from: the check is repeated on the training
    rows, and the column is dropped only if it gives the target away there too. Otherwise the rows a model is
    scored on would have decided which columns it gets."""
    marked = marked_fixes(fixes, df, target)
    if not marked:
        return list(fixes or []), []
    sample, yy, ok = _target_rows(df, target, task, np.asarray(train, dtype=bool))
    kept = list(dict.fromkeys(
        fx["column"] for fx in marked
        if target_check(sample.loc[ok, fx["column"]], yy[ok], task == "regression") is None))
    return [fx for fx in fixes if not any(fx is m for m in marked) or fx["column"] not in kept], kept


def owned_columns(df: pd.DataFrame, target: str, task: str, fixes: list[dict], column: str) -> set:
    """The columns of the prepared table that are there only while the marked drop of ``column`` is left out of
    ``fixes``: the column itself, or what another fix makes of it (a date split into parts)."""
    part, names = df[[column, target]], list(df.columns)  # the parts are named as in the whole table
    mine = [fx for fx in fixes or [] if fx.get("column") in (column, target)]
    marked = marked_fixes(mine, part, target)
    return set(apply_fixes(part, target, [fx for fx in mine if not any(fx is m for m in marked)], task,
                           columns=names)[0].columns) \
        - set(apply_fixes(part, target, mine, task, columns=names)[0].columns)


def reserved_test_rows(df: pd.DataFrame, target: str, task: str = "classification",
                       test_size: float = DEFAULT_TEST_SIZE, seed: int = DEFAULT_SEED) -> np.ndarray:
    """Which rows of the raw table a run tests on: a boolean mask over the rows of ``df``.

    It depends on the raw target, ``test_size`` and ``seed`` only, never on the fixes: ``profile`` leaves these
    rows out of the checks that look at the target, and ``runner.execute`` tests on them (fixes that drop rows
    only filter both parts), so the rows a model is scored on never decided which columns it gets.

    Stratified on the classes (regression: on ten quantile bins of the target), by largest remainders, so it also
    works where a library split refuses: a class with a single row stays in the training rows, and rows without a
    usable target (see ``usable_target``) are in neither part.
    """
    y, ok = usable_target(df[target], task)
    pos = np.flatnonzero(ok)
    mask = np.zeros(len(df), dtype=bool)
    n = len(pos)
    if n < 2:
        return mask
    n_test = int(min(max(round(n * float(test_size)), 1), n - 1))
    y = y.iloc[pos]
    if task == "regression":
        bins = min(10, n // 10)
        strata = pd.qcut(y.rank(method="first"), bins, labels=False).to_numpy() if bins >= 2 else np.zeros(n, dtype=int)
    else:
        strata = pd.factorize(y.astype(str), sort=True)[0]
    rng = np.random.default_rng(seed)
    shuffled, tie = rng.permutation(n), rng.permutation(int(strata.max()) + 1)
    sizes = np.bincount(strata)
    quota = sizes * (n_test / n)
    take = np.minimum(np.floor(quota).astype(int), sizes - 1)
    # The rows still owed go to the largest remainders. First while every class keeps a row to learn from; a
    # class may go to the test rows whole only when nothing else is left (a table of single-row classes).
    for cap in (sizes - 1, sizes):
        while take.sum() < n_test:
            free = np.flatnonzero(take < cap)
            if not len(free):
                break
            free = free[np.lexsort((tie[free], -(quota - take)[free]))]
            take[free[:n_test - take.sum()]] += 1
    order = np.lexsort((shuffled, strata))  # class by class, in random order inside each
    within = np.arange(n) - np.repeat(np.cumsum(sizes) - sizes, sizes)
    mask[pos[order[within < np.repeat(take, sizes)]]] = True
    return mask


def profile(df: pd.DataFrame, target: str | None = None, task: str | None = None,
            test_size: float = DEFAULT_TEST_SIZE, seed: int = DEFAULT_SEED) -> dict:
    """``task``: None decides from the column (``target_task``); "regression" or "classification" overrides it
    (a numeric target can be predicted either as a number or as categories).

    ``test_size`` and ``seed``: the split of the run these checks are for. The checks that look at the target
    (``leakage``, ``missing_leak``) use the rows outside ``reserved_test_rows`` only; the others, and the summary
    of the target, describe the whole table."""
    if task not in (None, *TASKS):
        raise ValueError(f"task must be one of {TASKS}")
    n = len(df)
    picked = _picked(n)
    sample = df.iloc[picked] if picked is not None else df
    columns, checks = [], []
    for c in df.columns:
        s = sample[c]
        kind = _kind(s)
        nun = int(s.nunique(dropna=True))
        col = dict(name=c, kind=kind, missing=float(s.isna().mean()), unique=nun,
                   unique_ratio=float(nun / max(1, s.notna().sum())))
        if kind == "numeric":
            v = pd.to_numeric(s, errors="coerce")
            v = v[np.isfinite(v.to_numpy(dtype=float, na_value=np.nan))]  # +-inf: no statistic survives them
            col.update(min=float(v.min()) if v.notna().any() else None, max=float(v.max()) if v.notna().any() else None,
                       mean=float(v.mean()) if v.notna().any() else None, std=float(v.std()) if v.notna().sum() > 1 else None)
            stray = int((s.notna() & pd.to_numeric(s, errors="coerce").isna()).sum())
            if stray and c != target:
                checks.append(_check("mixed_numbers", "warning", f"“{c}” has {stray} value(s) that are not numbers",
                                     "Because of them models read the whole column as categories, not as numbers. "
                                     "Empty those cells in the file and import it again.", c))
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
        auto = target_task(df, target, kind_y)
        chosen = task or auto
        if chosen == "regression" and kind_y != "numeric":
            chosen = "classification"
            checks.append(_check("not_numeric", "warning", f"“{target}” is not a number",
                                 "It can only be predicted as categories.", target))
        task = "regression" if chosen == "regression" else ("binary" if len(counts) == 2 else "multiclass")
        tgt = dict(name=target, task=task, classes=[dict(value=str(k), count=int(v)) for k, v in counts.head(50).items()],
                   n_classes=int(len(counts)), missing=int(df[target].isna().sum()),
                   numeric=kind_y == "numeric", suggested_task=auto)
        if task == "regression":
            v, finite = usable_target(df[target], "regression")
            infinite = int((v.notna().to_numpy() & ~finite).sum())
            v = v[finite]  # as a run reads it: +-inf is no more a value to predict than a blank
            tgt["classes"], tgt["n_classes"] = [], 0
            skew = float(v.skew()) if len(v) > 2 else 0.0
            if len(v):  # none when every value is missing, text or infinite
                q = v.quantile([0.0, 0.25, 0.5, 0.75, 1.0]).tolist()
                hist, edges = np.histogram(v, bins=min(30, max(5, int(np.sqrt(len(v))))))
                tgt["stats"] = dict(mean=float(v.mean()), std=float(v.std()) if len(v) > 1 else 0.0, min=q[0], q1=q[1],
                                    median=q[2], q3=q[3], max=q[4], skew=skew, unique=int(v.nunique()),
                                    histogram=dict(counts=hist.tolist(), edges=[float(e) for e in edges]))
            if pd.to_numeric(df[target], errors="coerce").notna().sum() < df[target].notna().sum():
                checks.append(_check("target_not_numeric", "warning", f"Some values of “{target}” are not numbers",
                                     "Those rows are left out of training and testing.", target))
            if infinite:
                checks.append(_check("target_infinite", "warning", f"{infinite} values of “{target}” are infinite",
                                     "Those rows are left out of training and testing.", target))
            if len(v) and abs(skew) > 2 and v.min() >= 0:
                checks.append(_check("skewed_target", "info", f"“{target}” is strongly skewed (skewness {skew:.1f})",
                                     "A few very large values dominate RMSE, so the model works hardest on them. If "
                                     "typical rows matter more, judge models by MAE.", target))
            if len(v) < 2 or v.nunique() < 2:
                checks.append(_check("one_class", "critical", "The target has only one value",
                                     "A model needs the target to vary to learn from it.", target))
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
        regression = task == "regression"
        if regression or len(counts) >= 2:
            # One column predicting the target is judged on the rows a run trains on. The test rows must not
            # decide which columns the models get: the fixes of these checks are on by default. A run repeats the
            # check on its own training rows (confirmed_fixes); with the default split it finds what is found here.
            run_task = "regression" if regression else "classification"
            reserved = reserved_test_rows(df, target, run_task, test_size, seed)
            _, yy, ok = _target_rows(df, target, run_task, ~reserved)
            what = "R²" if regression else "balanced accuracy"
            for col in columns:
                c = col["name"]
                if c == target or col["kind"] == "empty" or (col["unique"] <= 1 and col["missing"] == 0):
                    continue
                found = target_check(sample.loc[ok, c], yy[ok], regression)
                if found is None:
                    continue
                if found[0] == "leakage":
                    checks.append(_check("leakage", "critical", f"“{c}” predicts the target almost perfectly",
                                         f"On its own it reaches {found[1]:.1%} {what}. This usually means "
                                         "it is recorded after the outcome (target leakage) and won't be available "
                                         "when you predict.", c, dict(action="drop_column", column=c)))
                else:
                    checks.append(_check("missing_leak", "critical", f"Whether “{c}” is filled reveals the target",
                                         "The column is empty for one outcome and filled for another, typical for "
                                         "fields completed after the event (e.g. a cancellation date).", c,
                                         dict(action="drop_column", column=c)))
    order = {"critical": 0, "warning": 1, "info": 2}
    checks.sort(key=lambda ch: order[ch["severity"]])
    return dict(n_rows=int(n), n_cols=int(df.shape[1]), profiled_rows=int(len(sample)), columns=columns,
                target=tgt, checks=checks, duplicate_share=dup)


def llm_view(prof: dict, df: pd.DataFrame | None = None, share_samples: bool = False) -> dict:
    """What is sent to an LLM: schema and aggregate statistics; raw rows (without the target) only if opted in."""
    view = {k: prof[k] for k in ("n_rows", "n_cols", "target", "checks", "duplicate_share")}
    view["columns"] = [{k: v for k, v in c.items() if share_samples or k != "top"} for c in prof["columns"]]
    if share_samples and df is not None:
        target = (prof.get("target") or {}).get("name")
        sample = df.head(5).drop(columns=[target], errors="ignore") if target is not None else df.head(5)
        view["sample_rows"] = sample.astype(str).to_dict("records")
    return view


DATE_PARTS = (("year", "year"), ("month", "month"), ("day", "day"), ("dayofweek", "day_of_week"), ("hour", "hour"))


def date_part_names(columns, column: str) -> dict[str, str]:
    """What the parts of the date ``column`` are called in a table with these ``columns``: ``<column>_<part>``, with a
    number added when the table already has a column of that name. A part must never replace a column: one that
    replaced the target was trained on and predicted in its place."""
    taken, out = {str(c) for c in columns}, {}
    for part, _ in DATE_PARTS:
        name, n = f"{column}_{part}", 2
        while name in taken:
            name, n = f"{column}_{part}_{n}", n + 1
        out[part] = name
        taken.add(name)
    return out


def apply_fixes(df: pd.DataFrame, target: str, fixes: list[dict], task: str = "classification",
                other_targets=(), columns=None) -> tuple[pd.DataFrame, list[str]]:
    """Apply fix actions; returns the new frame and a human-readable log. For regression the target becomes
    numbers and rows without a finite numeric target are dropped. Rows keep their index labels, so the caller
    can tell which rows of ``df`` are left.

    ``other_targets``: the other columns predicted from this table (one model each). They are removed before any
    fix runs, whatever the order of ``fixes``, so no fix can turn one of them into input columns. A column with a
    ``drop_column`` fix is dropped whatever the order as well: a date split into parts before its drop would
    otherwise stay in the table under other names.

    ``columns``: the columns of the uploaded table when ``df`` holds only some of them; the names of date parts
    depend on them (``date_part_names``)."""
    columns = list(df.columns if columns is None else columns)
    log = []
    dropped = {fx.get("column") for fx in fixes or [] if fx.get("action") == "drop_column"}
    y, ok = usable_target(df[target], task)
    if task == "regression":
        bad = int((y.isna() & df[target].notna()).sum())
        infinite = int((y.notna().to_numpy() & ~ok).sum())
        df = df.assign(**{target: y})
        if bad:
            log.append(f"Left out {bad} rows whose “{target}” is not a number")
        if infinite:
            log.append(f"Left out {infinite} rows whose “{target}” is infinite")
    df = df[ok].copy()
    others = [c for c in dict.fromkeys(other_targets or ()) if c != target and c in df.columns]
    if others:
        df = df.drop(columns=others)
        log += [f"Dropped “{c}”" for c in others]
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
            if col in dropped:
                continue  # its drop comes later in the list
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                d = parse_dates(df[col])
            names = date_part_names(columns, col)
            for part, attr in DATE_PARTS:
                vals = getattr(d.dt, attr)
                if vals.nunique(dropna=True) > 1:
                    df[names[part]] = vals
            df = df.drop(columns=[col])
            log.append(f"Split “{col}” into date parts")
        elif action == "drop_rare_classes" and task != "regression" and col == target:  # not another target's fix
            counts = df[target].value_counts()
            keep = counts[counts >= int(fx.get("min_count", 5))].index
            removed = int((~df[target].isin(keep)).sum())
            df = df[df[target].isin(keep)]
            log.append(f"Removed {removed} rows of rare outcomes")
    return df, log
