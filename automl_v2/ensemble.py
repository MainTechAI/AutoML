"""Greedy ensemble selection (Caruana et al., ICML 2004) on out-of-fold predictions.

Used by auto-sklearn, AutoGluon and TabArena. It needs no refitting: it only
combines OOF probability matrices that the search already produced, so it is
cheap, and unlike the old Voting/Stacking code it cannot leak, because every
OOF row was predicted by a model that did not train on it.
"""
from __future__ import annotations

import numpy as np


def caruana_selection(oof: list[np.ndarray], y: np.ndarray, score_fn, n_iter: int = 50,
                      init_best: int = 1, cost: np.ndarray | None = None,
                      budget: np.ndarray | None = None) -> np.ndarray:
    """Return a weight per candidate (sums to 1).

    oof:      list of (n_rows, n_classes) OOF probability matrices
    score_fn: callable(y, proba) -> float, greater is better
    cost, budget: optional (n_candidates, d) costs and (d,) limits, e.g. bytes and
              milliseconds. The members of an ensemble are all stored and all run at
              prediction time, so a candidate is only added while the summed cost of the
              distinct members stays within the budget.
    """
    m = len(oof)
    if m == 0:
        raise ValueError("no candidates")
    if cost is not None:
        cost, budget = np.asarray(cost, dtype=float).reshape(m, -1), np.asarray(budget, dtype=float)
    single = np.array([score_fn(y, p) for p in oof])
    counts = np.zeros(m, dtype=int)
    order = np.argsort(-single)[:init_best]
    counts[order] += 1
    current = sum(oof[i] for i in order)
    best_score, best_counts = score_fn(y, current / counts.sum()), counts.copy()
    for _ in range(n_iter):
        k = counts.sum() + 1
        allowed = np.ones(m, dtype=bool)
        if cost is not None:
            used = cost[counts > 0].sum(axis=0)
            allowed = (counts > 0) | np.all(used + cost <= budget, axis=1)
        scores = [score_fn(y, (current + oof[i]) / k) if allowed[i] else -np.inf for i in range(m)]
        j = int(np.argmax(scores))  # ties -> lowest index (best single model first)
        counts[j] += 1
        current = current + oof[j]
        if scores[j] > best_score + 1e-12:
            best_score, best_counts = scores[j], counts.copy()
    return best_counts / best_counts.sum()
