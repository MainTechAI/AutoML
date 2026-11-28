"""Summarise benchmark results written by run_benchmark.py.

    python benchmarks/aggregate.py results [--csv summary.csv]

Per budget:
* primary score: ROC-AUC (binary, higher is better) or log loss (multiclass, lower is better);
* failed runs (error, timeout, out of memory) get the constant class-prior predictor's score, as in AMLB;
* normalised score per task fold = (score - constant) / (best system - constant), so 1 = best, 0 = no better
  than predicting the class prior; averaged over folds, then over tasks;
* rank per task (folds averaged first), mean over tasks with a 95% bootstrap interval;
* Wilcoxon signed-rank test of each system against the reference system on per-task normalised scores;
* cost: fit wall time relative to the budget, saved model size, single-row latency.
Only tasks where every system has a result for every fold are compared.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def load(root: Path) -> pd.DataFrame:
    rows = []
    for f in root.glob("b*/*/*.json"):
        r = json.loads(f.read_text())
        test = r.get("test") or {}
        const = r.get("constant") or {}
        rows.append(dict(budget=r["budget"], system=r["system"], task=r["task"], fold=r["fold"],
                         dataset=r.get("dataset"), metric=r.get("metric"), status=r.get("status"),
                         score=test.get(r.get("metric")) if r.get("status") == "ok" else np.nan,
                         constant=const.get(r.get("metric")), accuracy=test.get("accuracy"),
                         fit_seconds=r.get("fit_seconds"), size_bytes=r.get("size_bytes"),
                         latency_ms=r.get("latency_ms"), n_train=r.get("n_train")))
    return pd.DataFrame(rows)


def fill_task_meta(df: pd.DataFrame) -> pd.DataFrame:
    # failure-only records (timeouts) carry no dataset/metric; take them from another system's record
    meta = df.dropna(subset=["metric"]).groupby(["task", "fold"])[["dataset", "metric", "constant"]].first()
    df = df.drop(columns=["dataset", "metric", "constant"]).join(meta, on=["task", "fold"])
    return df


def summarise(df: pd.DataFrame, reference: str, n_boot: int = 2000, seed: int = 0):
    from scipy.stats import wilcoxon
    df = fill_task_meta(df)
    systems = sorted(df.system.unique())
    n_folds = df.groupby("task").fold.nunique()
    complete = [t for t, g in df.groupby("task")
                if g.dropna(subset=["metric"]).shape[0] and len(g) == len(systems) * n_folds[t]]
    df = df[df.task.isin(complete)].copy()
    if df.empty:
        return None, None, df
    df["failed"] = df.status != "ok"
    sign = np.where(df.metric == "log_loss", -1.0, 1.0)  # higher is better after this
    df["s"] = sign * df.score.fillna(df.constant)
    df["c"] = sign * df.constant
    best = df.groupby(["task", "fold"]).s.transform("max")
    df["norm"] = ((df.s - df.c) / (best - df.c).replace(0, np.nan)).fillna(1.0)
    per_task = df.groupby(["task", "system"]).agg(norm=("norm", "mean"), s=("s", "mean")).reset_index()
    per_task["rank"] = per_task.groupby("task").s.rank(ascending=False, method="average")
    wide_rank = per_task.pivot(index="task", columns="system", values="rank")
    wide_norm = per_task.pivot(index="task", columns="system", values="norm")
    rng = np.random.default_rng(seed)
    boots = np.array([wide_rank.iloc[rng.integers(0, len(wide_rank), len(wide_rank))].mean()
                      for _ in range(n_boot)])
    out = []
    for i, sname in enumerate(wide_rank.columns):
        g = df[df.system == sname]
        ok = g[~g.failed]
        row = dict(system=sname, tasks=len(wide_rank), runs=len(g), failures=int(g.failed.sum()),
                   mean_rank=wide_rank[sname].mean(), rank_ci=f"{np.percentile(boots[:, i], 2.5):.2f}-"
                                                            f"{np.percentile(boots[:, i], 97.5):.2f}",
                   mean_norm_score=wide_norm[sname].mean(),
                   binary_auc=ok[ok.metric == "roc_auc"].score.mean(),
                   multiclass_logloss=ok[ok.metric == "log_loss"].score.mean(),
                   fit_over_budget_median=(ok.fit_seconds / ok.budget).median(),
                   overrun_10pct=float((ok.fit_seconds > 1.1 * ok.budget).mean()),
                   size_mb_median=ok.size_bytes.median() / 1e6, latency_ms_median=ok.latency_ms.median())
        if sname != reference and reference in wide_norm:
            d = wide_norm[sname] - wide_norm[reference]
            row["wins_vs_ref"] = f"{int((d > 1e-9).sum())}/{int((d.abs() <= 1e-9).sum())}/{int((d < -1e-9).sum())}"
            row["wilcoxon_p_vs_ref"] = float(wilcoxon(d).pvalue) if (d.abs() > 1e-9).any() else 1.0
        out.append(row)
    return pd.DataFrame(out).sort_values("mean_rank"), per_task, df


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results", type=Path)
    ap.add_argument("--reference", default="automl_v2")
    ap.add_argument("--systems", nargs="*", help="restrict to these systems")
    ap.add_argument("--csv", type=Path)
    args = ap.parse_args()
    df = load(args.results)
    if args.systems:
        df = df[df.system.isin(args.systems)]
    pd.set_option("display.width", 250)
    tables = []
    for budget, g in df.groupby("budget"):
        table, _, _ = summarise(g, args.reference)
        if table is None:
            print(f"\n=== budget {budget}s: no task has results from every system yet ===")
            continue
        table.insert(0, "budget", budget)
        tables.append(table)
        print(f"\n=== budget {budget}s: {table.tasks.iloc[0]} complete tasks ===")
        print(table.drop(columns=["budget"]).to_string(index=False, float_format=lambda v: f"{v:.4g}"))
    if args.csv and tables:
        pd.concat(tables).to_csv(args.csv, index=False)


if __name__ == "__main__":
    main()
