"""Rashomon sets: the candidates of a finished search that are about as good as the best one, and where they disagree.

A Rashomon set at tolerance ``eps`` is every candidate whose cross-validated error is at most (1 + eps) times the
error of the best candidate (Semenova, Rudin and Parr 2022 use the same multiplicative form; see
docs/wiki/rashomon-sets.md). The error is lower-is-better and is taken from the search's own metric:

* for a score whose best value is 1 (ROC AUC, accuracy, balanced accuracy, F1, F1 macro, Matthews correlation, R²):
  error = 1 - score;
* for a loss (log loss, RMSE, MAE): error = the loss itself.

So at 5% and a best ROC AUC of 0.900 (error 0.100), the members have an error of at most 0.105: a ROC AUC of at least
0.895. A best error of exactly 0 leaves room only for candidates that are just as perfect, whatever the tolerance.

The candidates are the search's trials and stackers that meet the user's limits (``feasible``), scored on the
search's pooled out-of-fold predictions. The engine keeps those predictions only for its best ``top_k`` trials (25
by default; fewer when they exceed the memory budget) and for its stackers, so the disagreement measures cover the
members whose predictions were kept: ``members_with_predictions`` of ``set_size``. Since a measure over part of the
set can only grow when the rest is added, they are lower bounds ("at least") when only part of the set is covered.

The pure functions (membership, the one-standard-error set, ambiguity, discrepancy and probability spread) are
also used by benchmarks/rashomon.py.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

TOLERANCES = (0.01, 0.02, 0.05, 0.10)
# Families that are simple to explain or to run: linear models, nearest neighbours, naive Bayes and single trees.
# The classification list is the one of the benchmark study (benchmarks/rashomon.py).
SIMPLE_FAMILIES = {
    "classification": frozenset({"logreg", "knn", "naive_bayes", "decision_tree", "lda", "nearest_centroid"}),
    "regression": frozenset({"ridge", "lasso", "elastic_net", "huber", "linear_svr", "knn", "decision_tree"}),
}
MEMBER_COLUMNS = ["trial", "source", "family", "config", "score", "error", "gap_pct", "fit_seconds",
                  "ensemble_weight", "is_best", "is_simple", "has_predictions"]

# ----------------------------------------------------------------------------- pure functions


def rashomon_set(errors, eps: float) -> np.ndarray:
    """Members of the Rashomon set: error <= (1 + eps) * the smallest error. Missing errors are never members."""
    e = np.asarray(errors, dtype=float)
    if not np.isfinite(e).any():
        return np.zeros(e.shape, dtype=bool)
    best = np.nanmin(e)
    with np.errstate(invalid="ignore"):
        return np.isfinite(e) & (e <= (1 + eps) * best + 1e-12)


def one_se_set(fold_errors, best: int | None = None) -> np.ndarray:
    """Members within one standard error of the best model, on paired per-fold differences.

    fold_errors: (n_models, n_folds). best: the reference row (default: lowest mean error). A model is a member
    when the mean of its per-fold differences to the best is at most their standard error (sample standard
    deviation / sqrt(n_folds)). Rows with a missing value are not members; the best model always is.
    """
    f = np.asarray(fold_errors, dtype=float)
    ok = np.isfinite(f).all(axis=1)
    out = np.zeros(len(f), dtype=bool)
    if not ok.any():
        return out
    if best is None:
        best = int(np.argmin(np.where(ok, f.mean(axis=1) if ok.all() else np.nanmean(f, axis=1), np.inf)))
    d = f - f[best]
    k = f.shape[1]
    se = d.std(axis=1, ddof=1) / np.sqrt(k) if k > 1 else np.zeros(len(f))
    out[ok] = d[ok].mean(axis=1) <= se[ok] + 1e-12
    out[best] = True
    return out


def ambiguity(labels, reference) -> float:
    """Share of rows where at least one member predicts another class than the reference model (Marx et al. 2020).

    labels: (n_members, n_rows) predicted classes; reference: (n_rows,) predicted classes of the reference model."""
    lab = np.asarray(labels)
    if lab.size == 0:
        return 0.0
    return float((lab != np.asarray(reference)[None, :]).any(axis=0).mean())


def discrepancy(labels, reference) -> float:
    """The largest share of rows on which one member predicts another class than the reference (Marx et al. 2020)."""
    lab = np.asarray(labels)
    if lab.size == 0:
        return 0.0
    return float((lab != np.asarray(reference)[None, :]).mean(axis=1).max())


def probability_spread(probas) -> np.ndarray:
    """Per row: the largest range (max - min over members) of a class probability, over the classes.

    probas: (n_members, n_rows, n_classes). For two classes this is the width of the range of P(class 1), the
    viable prediction range of Watson-Daniels et al. (2023) over the members."""
    p = np.asarray(probas, dtype=float)
    return (p.max(axis=0) - p.min(axis=0)).max(axis=1)


def error_from_score(metric: str, score: float) -> float:
    """Lower-is-better error from a greater-is-better search score (losses are negated inside the search):
    the loss itself for log loss, RMSE and MAE; 1 - score for every other metric (their best value is 1)."""
    from .search import LABEL_METRICS, LOWER_IS_BETTER, PROBA_METRICS, REGRESSION_METRICS
    if metric not in LABEL_METRICS | PROBA_METRICS | REGRESSION_METRICS:
        raise ValueError(f"unsupported metric {metric!r}")
    return -float(score) if metric in LOWER_IS_BETTER else 1.0 - float(score)


def display_score(metric: str, score: float) -> float:
    """A search score in the metric's own terms (losses positive, lower is better)."""
    from .search import LOWER_IS_BETTER
    return -float(score) if metric in LOWER_IS_BETTER else float(score)


def score_from_error(metric: str, error: float) -> float:
    """The inverse of ``error_from_score``, in the metric's own terms (a loss, or a score whose best value is 1)."""
    from .search import LOWER_IS_BETTER
    return float(error) if metric in LOWER_IS_BETTER else 1.0 - float(error)


# ----------------------------------------------------------------------------- a fitted search


def describe(params: dict, source: str) -> str:
    """A short description of a configuration: the first settings, or what a stacker is built on."""
    if source == "stack":
        return f"level-2 model on {len(params.get('bases', []))} models"
    if not params:
        return "library defaults"

    def fmt(v):
        if isinstance(v, bool) or v is None:
            return str(v)
        if isinstance(v, (int, np.integer)):
            return str(int(v))
        if isinstance(v, (float, np.floating)):
            return f"{float(v):.3g}"
        return str(v)
    items = [f"{k}={fmt(v)}" for k, v in list(params.items())[:3]]
    return ", ".join(items) + (", …" if len(params) > 3 else "")


def _clean(v):
    """JSON-safe value: numpy scalars to Python, non-finite floats to None."""
    if isinstance(v, (np.bool_, bool)):
        return bool(v)
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (float, np.floating)):
        return float(v) if math.isfinite(float(v)) else None
    return v


def _candidates(clf):
    """The candidates of a fitted search (feasible trials and stackers), their errors and ensemble weights."""
    if not hasattr(clf, "ensemble_"):
        raise AttributeError("fit the search first: rashomon_set and rashomon_report read its candidates")
    every = list(clf.records_) + list(getattr(clf, "stack_records_", []))
    cands = [r for r in every if r.feasible]
    err = np.array([error_from_score(clf.metric, r.score) for r in cands], dtype=float)
    weights = {id(r): float(w) for w, r in clf.ensemble_}
    return cands, err, weights, len(every) - len(cands)


def _member_rows(clf, cands, err, weights, member, best: int) -> list[dict]:
    simple = SIMPLE_FAMILIES["regression" if clf.task == "regression" else "classification"]
    family_of = {r.number: r.model for r in clf.records_}
    best_err = err[best]
    rows = []
    for i in np.flatnonzero(member):
        r = cands[i]
        gap = 0.0 if best_err == 0 else 100.0 * (err[i] / best_err - 1.0)
        # a stacked model: the trials whose predictions its level-2 model reads (empty for a trial)
        reads = [dict(trial=int(b), family=family_of[b]) for b in r.params.get("bases", []) if b in family_of] \
            if r.source == "stack" else []
        rows.append(dict(trial=int(r.number), source=r.source, family=r.model, config=describe(r.params, r.source),
                         score=display_score(clf.metric, r.score), error=float(err[i]), gap_pct=float(max(gap, 0.0)),
                         fit_seconds=float(r.fit_seconds), ensemble_weight=weights.get(id(r), 0.0),
                         is_best=bool(i == best), is_simple=r.model in simple, has_predictions=r.oof is not None,
                         reads=reads))
    # best first, then by error; ties keep the search's order
    order = sorted(range(len(rows)), key=lambda k: (not rows[k]["is_best"], rows[k]["error"]))
    return [rows[k] for k in order]


def _check_eps(eps) -> float:
    e = float(eps)
    if not math.isfinite(e) or e < 0:
        raise ValueError(f"eps must be a finite number >= 0, got {eps!r}")
    return e


def rashomon_frame(clf, eps: float = 0.05) -> pd.DataFrame:
    """``AutoMLClassifier.rashomon_set``: one row per member, best first (see the module docstring)."""
    eps = _check_eps(eps)
    cands, err, weights, _ = _candidates(clf)
    if not len(cands):
        return pd.DataFrame(columns=MEMBER_COLUMNS)
    best = int(np.nanargmin(err))
    rows = _member_rows(clf, cands, err, weights, rashomon_set(err, eps), best)
    return pd.DataFrame(rows, columns=MEMBER_COLUMNS)


def _fastest(rows: list[dict]) -> dict | None:
    """The member other than the best that fits fastest, if it fits faster than the best. A stacker's fit time
    counts only its level-2 models, so stackers are not compared; a stacker that is the best cost its bases too, so
    then any base member qualifies."""
    best = rows[0]
    others = [r for r in rows[1:] if r["source"] != "stack"]
    if not others:
        return None
    f = min(others, key=lambda r: r["fit_seconds"])
    return f if best["source"] == "stack" or f["fit_seconds"] < best["fit_seconds"] else None


def _simplest(rows: list[dict]) -> dict | None:
    """The best member from a simple family (SIMPLE_FAMILIES) when the best model is not from one itself."""
    return None if rows[0]["is_simple"] else next((r for r in rows[1:] if r["is_simple"]), None)


def _classification_disagreement(clf, cands, idx: list[int], best: int, top_rows: int) -> dict:
    classes = [_clean(c) for c in clf.classes_]
    probas = np.stack([np.asarray(cands[i].oof, dtype=float) for i in idx])  # (members, rows, classes)
    labels = probas.argmax(axis=2)
    b = idx.index(best)
    ref = labels[b]
    differ = (labels != ref[None, :]).mean(axis=1)
    most = int(np.argmax(differ))
    lo, hi = probas.min(axis=0), probas.max(axis=0)
    rng = hi - lo
    spread = rng.max(axis=1)
    # two classes: both probabilities have the same range, so report that of the second class ("yes", 1, ...)
    widest_class = rng.argmax(axis=1) if len(classes) > 2 else np.ones(len(spread), dtype=int)
    out = dict(ambiguity=ambiguity(labels, ref), discrepancy=discrepancy(labels, ref),
               most_different=dict(trial=int(cands[idx[most]].number), family=cands[idx[most]].model,
                                   share=float(differ[most])),
               spread_median=float(np.median(spread)), spread_p90=float(np.quantile(spread, 0.9)), rows=[])
    for row in np.argsort(-spread, kind="stable")[:top_rows]:
        if spread[row] <= 0:
            break
        c = widest_class[row]
        far = int(np.argmax(np.abs(probas[:, row, c] - probas[b, row, c])))  # the member farthest from the best here
        out["rows"].append({"row": int(row), "class": classes[c], "low": float(lo[row, c]), "high": float(hi[row, c]),
                            "best_probability": float(probas[b, row, c]), "best_class": classes[ref[row]],
                            "other_probability": float(probas[far, row, c]), "other_class": classes[labels[far, row]],
                            "other_trial": int(cands[idx[far]].number), "other_family": cands[idx[far]].model})
    return out


def _regression_disagreement(clf, cands, idx: list[int], best: int, top_rows: int) -> dict:
    preds = np.stack([np.asarray(cands[i].oof, dtype=float)[:, 0] for i in idx])  # (members, rows)
    b = idx.index(best)
    lo, hi = preds.min(axis=0), preds.max(axis=0)
    rng = hi - lo
    sd = getattr(clf, "target_std_", None)
    scale = float(sd) if sd is not None and sd > 0 else None
    out = dict(range_median=float(np.median(rng)), range_p90=float(np.quantile(rng, 0.9)), target_std=scale,
               range_median_sd=float(np.median(rng)) / scale if scale else None,
               range_p90_sd=float(np.quantile(rng, 0.9)) / scale if scale else None, rows=[])
    for row in np.argsort(-rng, kind="stable")[:top_rows]:
        if rng[row] <= 0:
            break
        far = int(np.argmax(np.abs(preds[:, row] - preds[b, row])))
        out["rows"].append(dict(row=int(row), low=float(lo[row]), high=float(hi[row]),
                                range_sd=float(rng[row]) / scale if scale else None,
                                best_prediction=float(preds[b, row]), other_prediction=float(preds[far, row]),
                                other_trial=int(cands[idx[far]].number), other_family=cands[idx[far]].model))
    return out


def rashomon_report(clf, eps=TOLERANCES, top_rows: int = 20) -> dict:
    """``AutoMLClassifier.rashomon_report``: a JSON-serialisable summary per tolerance (see the module docstring).

    {"task", "metric", "higher_is_better", "error": how the error is defined, "candidates": candidates scored,
     "infeasible": candidates left out because they break a limit, "classes" (classification),
     "tolerances": [{"eps", "threshold": {"best_score", "score", "error", "direction"}, "candidates", "set_size",
                     "members_with_predictions", "families", "family_list", "members", "fastest", "simplest",
                     "disagreement"}]}

    Each member has the columns of ``rashomon_set`` and "reads": for a stacked model the trials its level-2 model
    reads ([{"trial", "family"}]), for a trial an empty list.

    "disagreement" is None when fewer than two members have kept predictions. For classification it holds
    "ambiguity", "discrepancy", "most_different", "spread_median", "spread_p90" and "rows": the ``top_rows`` rows
    with the widest spread ("row": position in the training data; "class": the class whose probability varies most
    there; "low"/"high": its lowest and highest probability over the members; the classes the best and the most
    different member there predict). For regression: "range_median", "range_p90" (in the target's units),
    "target_std" and the same two in standard deviations of the target, and "rows" with the widest range.
    """
    from .search import LOWER_IS_BETTER
    tolerances = [eps] if np.isscalar(eps) else list(eps)
    tolerances = [_check_eps(e) for e in tolerances]
    top_rows = max(0, int(top_rows))
    cands, err, weights, infeasible = _candidates(clf)
    regression = clf.task == "regression"
    lower = clf.metric in LOWER_IS_BETTER
    out = dict(task=clf.task, metric=clf.metric, higher_is_better=not lower,
               error="the loss itself" if lower else "1 - score", candidates=len(cands), infeasible=infeasible,
               tolerances=[])
    if not regression:
        out["classes"] = [_clean(c) for c in clf.classes_]
    if not len(cands):
        return out
    best = int(np.nanargmin(err))
    for e in tolerances:
        member = rashomon_set(err, e)
        rows = _member_rows(clf, cands, err, weights, member, best)
        bound = (1 + e) * err[best]
        idx = [best] + [i for i in np.flatnonzero(member) if i != best and cands[i].oof is not None]
        kept = len(idx) if cands[best].oof is not None else 0
        dis = None
        if kept >= 2:
            dis = (_regression_disagreement if regression else _classification_disagreement)(clf, cands, idx, best,
                                                                                             top_rows)
        out["tolerances"].append(dict(
            eps=e, threshold=dict(best_score=display_score(clf.metric, cands[best].score),
                                  score=score_from_error(clf.metric, bound), error=float(bound),
                                  direction="at most" if lower else "at least"),
            candidates=len(cands), set_size=len(rows),
            members_with_predictions=int(sum(r["has_predictions"] for r in rows)),
            families=len({r["family"] for r in rows}), family_list=sorted({r["family"] for r in rows}),
            members=rows, fastest=_fastest(rows), simplest=_simplest(rows), disagreement=dis))
    return _json(out)


def _json(o):
    if isinstance(o, dict):
        return {k: _json(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_json(v) for v in o]
    return _clean(o)
