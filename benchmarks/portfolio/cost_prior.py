"""Fit the search's cost prior (automl_v2/budget.py, COST_PRIOR) from the portfolio's dense evaluation.

    python benchmarks/portfolio/cost_prior.py

results/*.json holds, for 100 training datasets, the seconds of a 3-fold cross-validation of each of 161
configurations with one thread (collect.py). Per model family this fits

    log(seconds) = c + a_rows log(rows) + a_features log(features) + a_classes log(groups) + a_trees log(trees / default)

by least squares, where groups is the number of classes for multiclass data and 1 for binary (boosting fits one tree
per class and round), and trees is the configuration's number of boosting rounds or trees relative to the family's
default (only boosting configurations vary it). The search uses the prediction only to order its first
configurations when they would not all fit in the time budget; it is a prior, not a promise (the residual standard
deviation is a factor of about 1.5 to 2, see the printout), and the search replaces it by measured times as soon as
it has any.
"""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
TREES = {"lightgbm": ("n_estimators", 300), "xgboost": ("n_estimators", 300), "catboost": ("iterations", 500),
         "hist_gb": ("max_iter", 200), "random_forest": ("n_estimators", 300), "extra_trees": ("n_estimators", 300)}


def main():
    configs = {c["id"]: c for c in json.loads((HERE / "configs.json").read_text())}
    rows = []
    for f in sorted((HERE / "results").glob("*.json")):
        r = json.loads(f.read_text())
        for cid, s in r["seconds"].items():
            if r["scores"].get(cid) is None:
                continue
            c = configs[cid]
            key, default = TREES.get(c["model"], (None, 1))
            trees = c["params"].get(key, default) / default if key else 1.0
            rows.append((c["model"], r["rows"], r["features"], r["classes"] if r["classes"] > 2 else 1, trees, s))
    out = {}
    for model in sorted({r[0] for r in rows}):
        g = np.array([r[1:] for r in rows if r[0] == model], dtype=float)
        X = np.column_stack([np.ones(len(g)), np.log(g[:, 0]), np.log(g[:, 1]), np.log(g[:, 2]), np.log(g[:, 3])])
        y = np.log(np.clip(g[:, 4], 0.01, None))
        varies = np.ptp(X[:, 4]) > 0
        coef, *_ = np.linalg.lstsq(X if varies else X[:, :4], y, rcond=None)
        coef = np.append(coef, 0.0) if not varies else coef
        if not varies and model in TREES:
            coef[4] = 1.0  # forests: every configuration has the default number of trees; time is linear in it
        resid = y - X @ coef
        out[model] = [round(float(v), 2) for v in coef]
        print(f"{model:14s} n={len(g):5d} c, rows, features, classes, trees = {out[model]}  "
              f"residual sd {resid.std():.2f} (factor {np.exp(resid.std()):.1f})")
    print(json.dumps(out))


if __name__ == "__main__":
    main()
