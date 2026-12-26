"""Groups of similar rows, for exploring a table before modelling (the Check step).

k-means on the usable columns (numbers standardised, categories one-hot), the number of groups chosen by the
silhouette score unless the user picks it, a 2-D map from PCA, and for each group what sets it apart and how
often each outcome occurs in it. The target and the other columns to predict are never inputs: the groups are
found without looking at the outcome, which is only described afterwards (how often each class occurs in a
group, or for a numeric target its average and median there). Nothing here feeds the models.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from .profiling import _kind

MAX_ROWS = 5_000        # clustering sample; enough for stable groups and a readable map
MAP_POINTS = 1_500      # points drawn on the map
MAX_CATEGORIES = 20     # per categorical column; rarer values are pooled
K_RANGE = range(2, 9)


def _features(df: pd.DataFrame, exclude: set[str]) -> tuple[list[str], list[str], list[str]]:
    """Numeric and categorical columns worth clustering on, and the ones skipped (with the reason left implicit)."""
    num, cat, skipped = [], [], []
    for c in df.columns:
        if c in exclude:
            continue
        s = df[c]
        kind = _kind(s)
        nun = s.nunique(dropna=True)
        if kind in ("empty", "text", "datetime") or nun <= 1:
            skipped.append(c)
        elif kind == "numeric":
            v = pd.to_numeric(s, errors="coerce")
            integer = bool((v.dropna() % 1 == 0).all())
            if nun > 50 and nun / max(1, v.notna().sum()) > 0.95 and integer:
                skipped.append(c)  # an ID: every row its own value
            else:
                num.append(c)
        elif kind == "boolean":
            cat.append(c)
        elif nun / max(1, s.notna().sum()) > 0.5 and nun > 50:
            skipped.append(c)  # an ID-like category
        else:
            cat.append(c)
    return num, cat, skipped


def _matrix(df: pd.DataFrame, num: list[str], cat: list[str]) -> np.ndarray:
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler
    X = df[num + cat].copy()
    for c in num:
        X[c] = pd.to_numeric(X[c], errors="coerce").replace([np.inf, -np.inf], np.nan)
        lo, hi = X[c].quantile([0.01, 0.99])
        X[c] = X[c].clip(lo, hi)  # a few extreme values shouldn't become a group of their own
    for c in cat:
        X[c] = X[c].astype(str).where(X[c].notna(), "(empty)")
    parts = []
    if num:
        parts.append(("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), num))
    if cat:
        # one-hot columns are scaled so a category weighs about as much as a standardised number
        parts.append(("cat", OneHotEncoder(max_categories=MAX_CATEGORIES, handle_unknown="infrequent_if_exist",
                                           sparse_output=False), cat))
    M = ColumnTransformer(parts).fit_transform(X)
    if cat:
        n_num = len(num)
        M[:, n_num:] *= np.sqrt(0.5)
    return M


def _separation(s: float) -> str:
    if s >= 0.5:
        return "clear"
    if s >= 0.25:
        return "moderate"
    return "weak"


def _fmt(v: float) -> str:
    a = abs(v)
    if a >= 1000:
        return f"{v:,.0f}"
    if a >= 10:
        return f"{v:.1f}".rstrip("0").rstrip(".")
    return f"{v:.3g}"


def clusters(df: pd.DataFrame, target: str | None = None, exclude: list[str] | None = None,
             k: int | None = None, seed: int = 0, task: str = "classification") -> dict:
    """``task="regression"``: describe a numeric target by its average and median per group."""
    from sklearn.cluster import KMeans
    from sklearn.decomposition import PCA
    from sklearn.metrics import silhouette_score

    exclude = set(exclude or []) | ({target} if target else set())
    sample = df.sample(MAX_ROWS, random_state=seed) if len(df) > MAX_ROWS else df
    num, cat, skipped = _features(sample, exclude)
    if not num and not cat:
        raise ValueError("No columns to group on: every column is the target, left out, an ID, text or dates.")
    if len(sample) < 20:
        raise ValueError("At least 20 rows are needed to look for groups.")
    M = _matrix(sample, num, cat)

    scores = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fits = {}
        distinct = len(np.unique(M, axis=0))  # more groups than different rows would leave some empty
        for kk in sorted({min(kk, distinct) for kk in ([k] if k else K_RANGE)}):
            if kk >= len(sample):
                continue
            km = KMeans(n_clusters=kk, n_init=4, random_state=seed).fit(M)
            if len(set(km.labels_)) < 2:
                continue
            fits[kk] = km
            try:
                scores[kk] = float(silhouette_score(M, km.labels_, sample_size=min(2000, len(M)), random_state=seed))
            except ValueError:  # the sampled rows are all of one group, or each a group of its own
                scores[kk] = 0.0
    if not fits:
        raise ValueError("The rows are too similar to split into groups.")
    best = k if k in fits else max(scores, key=scores.get)
    labels = fits[best].labels_
    # largest group first, so colours and numbering are stable and readable
    order = pd.Series(labels).value_counts().index.tolist()
    relabel = {old: new for new, old in enumerate(order)}
    labels = np.array([relabel[x] for x in labels])

    pca = PCA(n_components=min(2, M.shape[1]), random_state=seed).fit(M)
    xy = pca.transform(M)
    if xy.shape[1] < 2:  # one numeric column and nothing else: the map is a line
        xy = np.column_stack([xy, np.zeros(len(xy))])
    rng = np.random.default_rng(seed)
    shown = rng.choice(len(M), size=min(MAP_POINTS, len(M)), replace=False)
    numeric = bool(target) and task == "regression"
    y = None
    if target and not numeric:
        y = sample[target].astype(str).where(sample[target].notna())
    yn = pd.to_numeric(sample[target], errors="coerce").replace([np.inf, -np.inf], np.nan) if numeric else None
    points = [dict(x=round(float(xy[i, 0]), 3), y=round(float(xy[i, 1]), 3), c=int(labels[i]),
                   **({"t": None if pd.isna(y.iloc[i]) else y.iloc[i]} if y is not None else {})) for i in shown]

    num_vals = {c: pd.to_numeric(sample[c], errors="coerce") for c in num}
    cat_vals = {c: sample[c].astype(str).where(sample[c].notna(), "(empty)") for c in cat}
    overall_target = y.value_counts(normalize=True) if y is not None else None
    groups = []
    for g in range(best):
        m = labels == g
        traits = []
        for c, v in num_vals.items():
            sd = v.std()
            if not sd or np.isnan(sd):
                continue
            d = (v[m].mean() - v.mean()) / sd
            if not np.isnan(d):
                traits.append(dict(column=c, kind="numeric", effect=float(abs(d)), direction="higher" if d > 0 else "lower",
                                   group=float(v[m].mean()), overall=float(v.mean()),
                                   text=f"“{c}” {'higher' if d > 0 else 'lower'}: {_fmt(v[m].mean())} on average vs "
                                        f"{_fmt(v.mean())}"))
        for c, v in cat_vals.items():
            share_g, share_all = v[m].value_counts(normalize=True), v.value_counts(normalize=True)
            lift = (share_g - share_all.reindex(share_g.index)).sort_values(ascending=False)
            if len(lift):
                val = lift.index[0]
                p, q = float(share_g[val]), float(share_all[val])
                # a proportion difference on a comparable scale to a standardised mean difference
                effect = abs(p - q) / max(np.sqrt(q * (1 - q)), 1e-6)
                traits.append(dict(column=c, kind="categorical", effect=float(effect), value=str(val), group=p, overall=q,
                                   text=f"“{c}” is {val} in {p:.0%} of rows vs {q:.0%}"))
        traits.sort(key=lambda t: -t["effect"])
        out = dict(id=g, size=int(m.sum()), share=float(m.mean()), traits=traits[:4])
        if y is not None:
            yt = y[m].value_counts(normalize=True)
            out["outcomes"] = [dict(value=str(v), share=float(yt.get(v, 0.0)), overall=float(overall_target[v]))
                               for v in overall_target.index[:6]]
        if yn is not None and yn[m].notna().any():
            out["target_numbers"] = dict(mean=float(yn[m].mean()), median=float(yn[m].median()),
                                         overall_mean=float(yn.mean()), overall_median=float(yn.median()))
        groups.append(out)

    return dict(
        k=int(best), chosen="you" if k else "silhouette", rows=int(len(sample)), total_rows=int(len(df)),
        columns=num + cat, skipped=skipped,
        silhouette=round(scores[best], 3), separation=_separation(scores[best]),
        scores=[dict(k=int(kk), silhouette=round(s, 3)) for kk, s in sorted(scores.items())],
        variance_shown=round(float(pca.explained_variance_ratio_.sum()), 3),
        target=target, groups=groups, points=points,
    )
