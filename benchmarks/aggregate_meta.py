"""Summarise metalearning_eval.py results: does the meta-learned warm start beat defaults and random neighbours?

    python benchmarks/aggregate_meta.py results_meta

For each comparison: datasets with both values, mean difference in test accuracy (percentage points), wins /
ties / losses, and a two-sided Wilcoxon signed-rank p-value; Holm correction across all comparisons.
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

FAMILIES = ["RandomForest", "SVM", "MLP", "AdaBoost"]
PAIRS = [("meta_top1", "default"), ("meta_top1", "random_top1"), ("meta_top5_cv", "default"),
         ("meta_top5_cv", "random_top5_cv")]


def compare(a, b):
    a, b = np.asarray(a), np.asarray(b)
    d = a - b
    nz = np.abs(d) > 1e-12
    p = float(wilcoxon(d[nz]).pvalue) if nz.sum() >= 5 else float("nan")
    return dict(n=len(d), mean_pp=100 * float(d.mean()), wins=int((d > 1e-12).sum()), ties=int((~nz).sum()),
                losses=int((d < -1e-12).sum()), p=p)


def main(root):
    recs = [json.loads(p.read_text()) for p in Path(root).glob("*.json")]
    rows = []
    for fam in FAMILIES:
        for x, y in PAIRS:
            pairs = [(r["zero_shot"][fam][x], r["zero_shot"][fam][y]) for r in recs
                     if isinstance(r["zero_shot"].get(fam, {}).get(x), float) and isinstance(r["zero_shot"][fam].get(y), float)]
            if pairs:
                rows.append(dict(comparison=f"{fam}: {x} vs {y}", **compare(*zip(*pairs))))
    e2e = [(r["end_to_end"]["metalearning"]["test_accuracy"], r["end_to_end"]["no_metalearning"]["test_accuracy"])
           for r in recs if "test_accuracy" in r["end_to_end"].get("metalearning", {})
           and "test_accuracy" in r["end_to_end"].get("no_metalearning", {})]
    if e2e:
        rows.append(dict(comparison="End to end: metalearning=True vs False", **compare(*zip(*e2e))))
    order = sorted(range(len(rows)), key=lambda i: (np.isnan(rows[i]["p"]), rows[i]["p"]))
    m, running = sum(not np.isnan(r["p"]) for r in rows), 0.0
    for rank, i in enumerate(order):
        if np.isnan(rows[i]["p"]):
            rows[i]["p_holm"] = float("nan")
            continue
        running = max(running, min(1.0, rows[i]["p"] * (m - rank)))
        rows[i]["p_holm"] = running
    print(f"{len(recs)} datasets\n")
    print(f"{'comparison':48s} {'n':>3s} {'mean pp':>8s} {'W/T/L':>9s} {'p':>8s} {'p_holm':>8s}")
    for r in rows:
        print(f"{r['comparison']:48s} {r['n']:3d} {r['mean_pp']:+8.2f} {r['wins']:3d}/{r['ties']}/{r['losses']:<3d} "
              f"{r['p']:8.3g} {r['p_holm']:8.3g}")
    meta_trials = [r["end_to_end"]["metalearning"].get("n_meta_trials") for r in recs
                   if "n_meta_trials" in r["end_to_end"].get("metalearning", {})]
    best_meta = sum(str(r["end_to_end"]["metalearning"].get("best", "")).startswith("MetaLearning") for r in recs
                    if "best" in r["end_to_end"].get("metalearning", {}))
    if meta_trials:
        print(f"\nmeta-learned trials per run: median {np.median(meta_trials):.0f}; "
              f"best model was a meta-learned config in {best_meta}/{len(meta_trials)} runs")
    return rows


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "results_meta")
