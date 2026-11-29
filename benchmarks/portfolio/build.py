"""Select the portfolio from the dense evaluation matrix and write automl_v2/portfolio.json.

    python benchmarks/portfolio/build.py [--k 25]

Per dataset, scores are normalised to [0, 1] across configurations (best = 1, worst = 0, failed = 0).
Greedy forward selection then adds the configuration that most increases the mean over datasets of the best
normalised score already in the portfolio (as in auto-sklearn 2.0 / TabRepo). A leave-one-dataset-out check
reports how the selected portfolio and the defaults do on datasets left out of the selection.
"""
import argparse
import json
from datetime import date
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent


def matrix(results, configs):
    ids = [c["id"] for c in configs]
    rows, names = [], []
    for r in results:
        s = np.array([r["scores"].get(i) if r["scores"].get(i) is not None else np.nan for i in ids], dtype=float)
        if np.isfinite(s).sum() < 2:
            continue
        lo, hi = np.nanmin(s), np.nanmax(s)
        rows.append(np.nan_to_num((s - lo) / (hi - lo) if hi > lo else np.ones_like(s), nan=0.0))
        names.append(r["name"])
    return np.vstack(rows), names


def greedy(M, k):
    chosen, best = [], np.zeros(M.shape[0])
    for _ in range(k):
        gain = np.maximum(M, best[:, None]).mean(axis=0)
        gain[chosen] = -1
        j = int(np.argmax(gain))
        chosen.append(j)
        best = np.maximum(best, M[:, j])
    return chosen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=25)
    ap.add_argument("--out", default=str(HERE.parents[1] / "automl_v2" / "portfolio.json"))
    args = ap.parse_args()
    configs = json.loads((HERE / "configs.json").read_text())
    results = [json.loads(p.read_text()) for p in sorted((HERE / "results").glob("*.json"))]
    M, names = matrix(results, configs)
    defaults = [i for i, c in enumerate(configs) if c["source"] == "default"]

    def score(cols, rows):
        return float(M[np.ix_(rows, cols)].max(axis=1).mean())

    lodo_p, lodo_d = [], []
    for d in range(len(M)):  # leave one dataset out: select on the rest, score on the held-out dataset
        rest = [i for i in range(len(M)) if i != d]
        sel = greedy(M[rest], args.k)
        lodo_p.append(M[d, sel].max())
        lodo_d.append(M[d, defaults].max())
    chosen = greedy(M, args.k)
    curve = [score(chosen[:i + 1], list(range(len(M)))) for i in range(len(chosen))]
    portfolio = [dict(model=configs[j]["model"], params=configs[j]["params"], id=configs[j]["id"],
                      source=configs[j]["source"]) for j in chosen]
    meta = dict(built=str(date.today()), datasets=len(M), candidates=len(configs), k=args.k,
                excluded_suite="OpenML 271 (AMLB classification)",
                mean_best_normalised=dict(portfolio=curve[-1], defaults=score(defaults, list(range(len(M))))),
                leave_one_dataset_out=dict(portfolio=float(np.mean(lodo_p)), defaults=float(np.mean(lodo_d)),
                                           wins=int(np.sum(np.array(lodo_p) > np.array(lodo_d) + 1e-9)),
                                           losses=int(np.sum(np.array(lodo_p) < np.array(lodo_d) - 1e-9))),
                curve=[round(c, 4) for c in curve])
    Path(args.out).write_text(json.dumps(dict(meta=meta, portfolio=portfolio), indent=1, default=float))
    print(json.dumps(meta, indent=1))
    print("families:", {m: sum(p["model"] == m for p in portfolio) for m in {p["model"] for p in portfolio}})


if __name__ == "__main__":
    main()
