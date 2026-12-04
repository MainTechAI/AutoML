"""Rashomon sets: the systems and models that are about as good as the best one, and how much they differ.

    python benchmarks/rashomon.py systems WORK_DIR        # the 14 systems of the benchmark (no new runs)
    python benchmarks/rashomon.py search --run RUN_DIR    # automl_v2 on 13 small tasks, fold 0 (about 70 min)
    python benchmarks/rashomon.py search RUN_DIR          # summarise those runs

A Rashomon set at tolerance eps is every model whose error is at most (1 + eps) times the error of the best one.
Error is 1 - ROC-AUC for binary tasks and log loss for multiclass tasks, as in the benchmark. Tolerances: 1%, 2%,
5% (headline) and 10%, and "1se": every model whose paired per-fold difference to the best one is not larger than
one standard error of that difference.

systems: the records of the published tables (300 s on CPU, and the same with the two foundation models on a
GH200 GPU), rebuilt by current_results.py into WORK_DIR. Error per task and system is the mean over the three
test folds; a failed run is scored as the class-prior predictor, as in the published tables. Writes
results/summary_rashomon_systems.csv (one row per table, task and tolerance) and prints the numbers that
RESULTS.md quotes.

search: AutoMLClassifier with the benchmark's settings (run_benchmark.py) on fold 0 of every third task with at
most 10,000 training rows, smallest first, seed 0. --run fits and saves each search (out-of-fold predictions of the
candidates the engine keeps, the scores of all of them) to RUN_DIR/<task>.pkl; the summary reads them and writes
results/summary_rashomon_search.csv (per task and tolerance) and results/rashomon_search_candidates.csv.gz (every
candidate: family, parameters, error, fit time; no predictions). Its error is the engine's own cross-validated
score (pooled out-of-fold predictions); per-fold errors, for "1se", are computed from the out-of-fold predictions on
the engine's folds, so they exist only for the candidates whose predictions the engine kept (the best 25).
"""
from __future__ import annotations

import argparse
import json
import pickle
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
TOLERANCES = (0.01, 0.02, 0.05, 0.10)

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


def error_of(metric: str, score: float) -> float:
    """Lower-is-better error from a score as the benchmark records it: 1 - ROC-AUC, or log loss itself."""
    return 1.0 - score if metric == "roc_auc" else score


# ----------------------------------------------------------------------------- systems

# What each of the 14 systems delivers (README.md, "Systems and settings").
KIND = {"catboost": "untuned default", "lightgbm": "untuned default", "random_forest": "untuned default",
        "flaml": "one tuned model", "tpot": "one tuned model", "auto_ml": "one tuned model",
        "tabpfn": "foundation model", "tabicl": "foundation model",
        "automl_v2": "ensemble", "autogluon": "ensemble", "lightautoml": "ensemble", "autosklearn": "ensemble",
        "mljar": "ensemble", "h2o": "ensemble"}
SINGLE = {s for s, k in KIND.items() if k in ("untuned default", "one tuned model")}
CHEAP = 0.1  # "much cheaper": at most 10% of the best system's time


def load_records(results: Path) -> pd.DataFrame:
    """One row per system, task and fold, as aggregate.py reads them, plus the time to fit and predict."""
    sys.path.insert(0, str(HERE))
    from aggregate import fill_task_meta, load
    df = fill_task_meta(load(results))
    times = {}
    for f in results.glob("b*/*/*.json"):
        r = json.loads(f.read_text())
        if r.get("status") == "ok":
            times[(r["system"], r["task"], r["fold"])] = r["fit_seconds"] + (r.get("predict_seconds") or 0.0)
    df["seconds"] = [times.get(k, np.nan) for k in zip(df.system, df.task, df.fold)]
    return df


def systems_table(df: pd.DataFrame, table: str) -> pd.DataFrame:
    """Rashomon sets of systems per task and tolerance, for one table (one budget, every task complete)."""
    df = df.drop_duplicates(["system", "task", "fold"]).copy()
    systems = sorted(df.system.unique())
    folds = sorted(df.fold.unique())
    complete = [t for t, g in df.groupby("task") if len(g) == len(systems) * len(folds)]
    df = df[df.task.isin(complete)]
    df["error"] = [error_of(m, s) for m, s in zip(df.metric, df.score.fillna(df.constant))]
    rows = []
    for task, g in df.groupby("task"):
        fe = g.pivot(index="system", columns="fold", values="error").loc[systems, folds]
        mean = fe.mean(axis=1).to_numpy()
        secs = g.groupby("system").seconds.mean().reindex(systems).to_numpy()
        best = int(np.argmin(mean))
        sets = {f"{e:g}": rashomon_set(mean, e) for e in TOLERANCES}
        sets["1se"] = one_se_set(fe.to_numpy(), best)
        for tol, member in sets.items():
            names = [s for s, m in zip(systems, member) if m]
            cheap = [s for s, m, t in zip(systems, member, secs) if m and s != systems[best]
                     and np.isfinite(t) and np.isfinite(secs[best]) and t <= CHEAP * secs[best]]
            rows.append(dict(table=table, task=task, dataset=g.dataset.iloc[0], metric=g.metric.iloc[0],
                             tolerance=tol, best=systems[best], best_error=mean[best], best_seconds=secs[best],
                             set_size=len(names), members=" ".join(names),
                             has_untuned_default=any(KIND[s] == "untuned default" for s in names),
                             has_single_model=any(s in SINGLE for s in names),
                             has_foundation_model=any(KIND[s] == "foundation model" for s in names),
                             cheap_members=" ".join(cheap)))
    return pd.DataFrame(rows)


def systems_main(work: Path) -> None:
    if not (work / "results_gh200").exists():
        subprocess.run([sys.executable, str(HERE / "current_results.py"), str(work), "--gh200"], check=True)
    out = []
    for table, sub in (("cpu_300s", "results"), ("gpu_300s", "results_gh200")):
        df = load_records(work / sub)
        out.append(systems_table(df[df.budget == 300], table))
    res = pd.concat(out, ignore_index=True)
    res.to_csv(RESULTS / "summary_rashomon_systems.csv", index=False, float_format="%.6g")
    print_systems(res)


def print_systems(res: pd.DataFrame) -> None:
    from collections import Counter
    for table, t in res.groupby("table", sort=False):
        n = t.task.nunique()
        print(f"\n=== {table}: {n} tasks ===")
        for tol, g in t.groupby("tolerance", sort=False):
            size = g.set_size
            print(f"  {tol:>4}: set size median {size.median():g}, mean {size.mean():.2f}, max {size.max()}; "
                  f"only one system on {(size == 1).sum()} tasks; untuned default in set on "
                  f"{g.has_untuned_default.sum()}, one-model system on {g.has_single_model.sum()}, "
                  f"foundation model on {g.has_foundation_model.sum()}; a member at <=10% of the best's time on "
                  f"{(g.cheap_members.fillna('') != '').sum()}")
            print("        size distribution:", dict(sorted(Counter(size).items())))
        g = t[t.tolerance == "0.05"]
        counts = Counter(s for m in g.members for s in m.split())
        print("  5%: tasks in the set, by system:", dict(counts.most_common()))
        print("  5%: best system, by system:", dict(Counter(g.best).most_common()))
        cheap = Counter(s for m in g.cheap_members.fillna("") for s in m.split())
        print("  5%: in the set at <=10% of the best's time:", dict(cheap.most_common()))
        alone = g[g.set_size == 1]
        print("  5%: tasks with one system:", ", ".join(f"{d} ({b})" for d, b in zip(alone.dataset, alone.best)))
        low = g.best_error < 0.02
        print(f"  5%: best error, median: {alone.best_error.median():.3g} on tasks with one system, "
              f"{g[g.set_size > 1].best_error.median():.3g} on the others; best error below 0.02 on {low.sum()} "
              f"tasks, {(g[low].set_size == 1).sum()} of them with one system")


# ----------------------------------------------------------------------------- search

SIMPLE = {"logreg", "knn", "naive_bayes", "decision_tree", "lda", "nearest_centroid"}  # simple families
BUDGET, N_JOBS, SEED, N_FOLDS = 300, 8, 0, 5


def search_tasks() -> pd.DataFrame:
    """Every third benchmark task with at most 10,000 training rows (fold 0), smallest first."""
    runs = pd.read_csv(RESULTS / "summary_gh200_runs.csv")
    t = runs[runs.fold == 0].drop_duplicates("task")[["task", "dataset", "n_train", "n_features", "n_classes"]]
    t = t[t.n_train <= 10_000].sort_values(["n_train", "task"]).reset_index(drop=True)
    return t.iloc[::3].reset_index(drop=True)


def engine_folds(y_labels, n_folds: int = N_FOLDS, random_state: int = SEED) -> list:
    """The engine's cross-validation folds for a classification target (AutoMLClassifier._prepare)."""
    from sklearn.model_selection import StratifiedKFold
    from sklearn.preprocessing import LabelEncoder
    y = LabelEncoder().fit_transform(np.asarray(y_labels))
    k = int(min(n_folds, max(2, np.bincount(y).min())))
    return list(StratifiedKFold(k, shuffle=True, random_state=random_state).split(np.zeros(len(y)), y))


def fold_errors(metric: str, y: np.ndarray, oof: np.ndarray, folds: list) -> np.ndarray:
    """Error of out-of-fold predictions on each fold: 1 - ROC-AUC (binary) or log loss."""
    from sklearn.metrics import log_loss, roc_auc_score
    out = []
    for _, va in folds:
        if metric == "roc_auc":
            out.append(1 - roc_auc_score(y[va], oof[va, 1]))
        else:
            p = np.clip(oof[va], 1e-15, 1)  # saved as float32: renormalise the rows
            out.append(log_loss(y[va], p / p.sum(axis=1, keepdims=True), labels=np.arange(oof.shape[1])))
    return np.array(out)


def run_search(run_dir: Path, cache: Path | None) -> None:
    sys.path.insert(0, str(HERE))
    import openml
    from run_benchmark import load_task, scores
    from automl_v2 import AutoMLClassifier
    if cache:
        openml.config.set_root_cache_directory(str(cache))
    run_dir.mkdir(parents=True, exist_ok=True)
    for _, t in search_tasks().iterrows():
        path = run_dir / f"{t.task}.pkl"
        if path.exists():
            print("exists:", path)
            continue
        t0 = time.perf_counter()
        task, Xtr, ytr, Xte, yte = load_task(int(t.task), 0)
        all_classes = sorted(set(ytr) | set(yte))
        metric = "roc_auc" if len(all_classes) == 2 else "log_loss"
        t1 = time.perf_counter()
        clf = AutoMLClassifier(time_budget=BUDGET, metric=metric, n_jobs=N_JOBS, random_state=SEED)
        clf.fit(Xtr, ytr)
        fit_s = time.perf_counter() - t1
        test = scores(yte, np.asarray(clf.predict_proba(Xte), dtype=float), [str(c) for c in clf.classes_],
                      all_classes)
        weights = {id(r): w for w, r in clf.ensemble_}
        cands = []
        for r in clf.records_ + clf.stack_records_:
            cands.append(dict(trial=r.number, source=r.source, model=r.model, params=r.params, score=r.score,
                              fit_seconds=r.fit_seconds, size_bytes=r.size_bytes, latency_ms=r.latency_ms,
                              feasible=r.feasible, ensemble_weight=weights.get(id(r), 0.0),
                              oof=None if r.oof is None else r.oof.astype(np.float32)))
        failed = sum("error" in tr.user_attrs for tr in clf.study_.trials)
        rec = dict(task=int(t.task), dataset=task.get_dataset().name, n_train=len(Xtr), n_features=Xtr.shape[1],
                   n_classes=len(all_classes), metric=metric, budget=BUDGET, n_jobs=N_JOBS, seed=SEED,
                   parallel=clf.parallel_, y=clf.label_encoder_.transform(ytr), classes=list(clf.classes_),
                   candidates=cands, failed_trials=failed, optuna_trials=len(clf.study_.trials),
                   fit_seconds=fit_s, wall_seconds=time.perf_counter() - t0, test=test,
                   ensemble_oof_score=float(clf.ensemble_oof_score_))
        with open(path, "wb") as f:
            pickle.dump(rec, f)
        print(f"{t.dataset}: {len(cands)} candidates, fit {fit_s:.0f} s, test {metric} {test[metric]:.4f}",
              flush=True)


def summarise_run(rec: dict) -> tuple[list, list]:
    """Per-tolerance summary rows and per-candidate rows of one saved search."""
    metric, y = rec["metric"], np.asarray(rec["y"])
    cands = rec["candidates"]
    sign = -1.0 if metric == "log_loss" else 1.0  # the engine's scores are greater-is-better (log loss negated)
    err = np.array([error_of(metric, sign * c["score"]) for c in cands])
    folds = engine_folds(np.asarray(rec["classes"])[y])
    kept = np.array([c["oof"] is not None for c in cands])
    fe = np.full((len(cands), len(folds)), np.nan)
    for i, c in enumerate(cands):
        if c["oof"] is not None:
            fe[i] = fold_errors(metric, y, c["oof"].astype(float), folds)
    best = int(np.nanargmin(err))
    if not kept[best]:
        raise RuntimeError(f"{rec['dataset']}: the best candidate's predictions were not kept")
    sets = {f"{e:g}": rashomon_set(err, e) for e in TOLERANCES}
    sets["1se"] = one_se_set(fe, best)  # only candidates with kept predictions can be members
    ref = cands[best]["oof"].argmax(axis=1)
    fam = np.array([c["model"] if c["source"] != "stack" else "stack" for c in cands])
    fit = np.array([c["fit_seconds"] for c in cands])
    # a stacker's fit time covers only its meta-model, so fit times are compared among base candidates
    base = fam != "stack"
    best_base = int(np.flatnonzero(base)[np.nanargmin(err[base])])
    w = np.array([c["ensemble_weight"] for c in cands])
    rows = []
    for tol, member in sets.items():
        m_kept = member & kept
        probas = np.stack([cands[i]["oof"].astype(float) for i in np.flatnonzero(m_kept)])
        labels = probas.argmax(axis=2)
        spread = probability_spread(probas)
        simple = member & np.isin(fam, list(SIMPLE))
        worst_kept = np.flatnonzero(kept)[np.argmax(err[kept])]
        rows.append(dict(
            task=rec["task"], dataset=rec["dataset"], n_train=rec["n_train"], n_classes=rec["n_classes"],
            metric=metric, tolerance=tol, search_seconds=rec.get("fit_seconds", np.nan),
            parallel_trials=rec.get("parallel"), optuna_trials=rec.get("optuna_trials"),
            candidates=len(cands), candidates_kept=int(kept.sum()),
            failed_trials=rec["failed_trials"], best_model=fam[best], best_error=err[best],
            ensemble_oof_error=error_of(metric, sign * rec["ensemble_oof_score"]),
            test_error=error_of(metric, rec["test"][metric]),
            set_size=int(member.sum()), set_kept=int(m_kept.sum()),
            truncated=bool(tol == "1se" and member[worst_kept] and not kept.all()),
            families=int(len(set(fam[member]))), family_list=" ".join(sorted(set(fam[member]))),
            has_simple=bool(simple.any()),
            best_simple_rel_error=float(err[simple].min() / err[best]) if simple.any() else np.nan,
            fastest_fit_rel=(float(fit[member & base].min() / fit[best_base])
                             if member[best_base] and fit[best_base] > 0 else np.nan),
            ambiguity=ambiguity(labels, ref), discrepancy=discrepancy(labels, ref),
            spread_median=float(np.median(spread)), spread_p90=float(np.quantile(spread, 0.9)),
            ensemble_members=int((w > 0).sum()), ensemble_weight_in_set=float(w[member].sum()),
            ensemble_members_in_set=int(((w > 0) & member).sum())))
    cand_rows = [dict(task=rec["task"], dataset=rec["dataset"], trial=c["trial"], source=c["source"],
                      family=fam[i], params=json.dumps(c["params"], sort_keys=True, default=str),
                      error=err[i], **{f"fold_error_{k}": fe[i, k] for k in range(len(folds))},
                      fit_seconds=c["fit_seconds"], size_bytes=c["size_bytes"], latency_ms=c["latency_ms"],
                      feasible=c["feasible"], predictions_kept=bool(kept[i]), ensemble_weight=c["ensemble_weight"],
                      **{f"in_set_{tol}": bool(m[i]) for tol, m in sets.items()})
                 for i, c in enumerate(cands)]
    return rows, cand_rows


def search_main(run_dir: Path) -> None:
    rows, cand_rows, meta = [], [], []
    for path in sorted(run_dir.glob("*.pkl"), key=lambda p: int(p.stem)):
        with open(path, "rb") as f:
            rec = pickle.load(f)
        r, c = summarise_run(rec)
        rows += r
        cand_rows += c
        meta.append((rec["dataset"], rec["wall_seconds"], rec["fit_seconds"], rec["parallel"]))
    res = pd.DataFrame(rows).sort_values(["n_train", "task"], kind="stable")
    res.to_csv(RESULTS / "summary_rashomon_search.csv", index=False, float_format="%.6g")
    cands = pd.DataFrame(cand_rows)
    cands.to_csv(RESULTS / "rashomon_search_candidates.csv.gz", index=False, float_format="%.6g",
                 compression={"method": "gzip", "mtime": 0})
    print(f"{len(meta)} searches; wall time {sum(m[1] for m in meta) / 60:.1f} min in total "
          f"(fit {sum(m[2] for m in meta) / 60:.1f} min); parallel trials: {sorted({m[3] for m in meta})}")
    print_search(res)


def print_search(res: pd.DataFrame) -> None:
    q = lambda s: f"median {s.median():.3g} (range {s.min():.3g}-{s.max():.3g})"  # noqa: E731
    first = res[res.tolerance == "0.05"]
    print(f"candidates per search: {q(first.candidates)}; kept with predictions: {q(first.candidates_kept)}")
    over = first[first.search_seconds > 1.1 * BUDGET]
    print(f"search time: {q(first.search_seconds)} s; over the budget by more than 10%: "
          + ", ".join(f"{r.dataset} {r.search_seconds:.0f} s (parallel {r.parallel_trials}, {r.candidates} candidates)"
                      for r in over.itertuples()))
    for tol, g in res.groupby("tolerance", sort=False):
        print(f"\n  {tol:>4}: set size {q(g.set_size)}; share of candidates {q(g.set_size / g.candidates)}")
        print(f"        families {q(g.families)}; a simple family in the set on {g.has_simple.sum()} of {len(g)}; "
              f"sets larger than the kept predictions on {(g.set_size > g.set_kept).sum()}")
        print(f"        fastest member's fit time / best's: {q(g.fastest_fit_rel)}")
        print(f"        ambiguity {q(g.ambiguity)}; discrepancy {q(g.discrepancy)}")
        print(f"        probability spread: median over rows {q(g.spread_median)}; 90th percentile {q(g.spread_p90)}")
        print(f"        ensemble weight on set members {q(g.ensemble_weight_in_set)}")
    n = len(first)
    print(f"\n  5%: one family on {(first.families == 1).sum()} of {n}; a stacker in the set on "
          f"{first.family_list.str.contains('stack').sum()}; a stacker the best on {(first.best_model == 'stack').sum()}; "
          f"fastest member at <=25% of the best's fit time on {(first.fastest_fit_rel <= 0.25).sum()}")
    print(f"  5%: all ensemble weight on set members on {(first.ensemble_weight_in_set > 0.999).sum()} of {n}, "
          f"under half on {(first.ensemble_weight_in_set < 0.5).sum()}; ensemble's out-of-fold error below the best "
          f"candidate's on {(first.ensemble_oof_error < first.best_error).sum()}")
    cols = ["dataset", "n_train", "metric", "candidates", "best_model", "best_error", "set_size", "families",
            "has_simple", "ambiguity", "discrepancy", "spread_median", "spread_p90", "ensemble_weight_in_set"]
    print("\n" + first[cols].to_string(index=False, float_format=lambda v: f"{v:.3g}"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("systems", help="Rashomon sets of the 14 benchmark systems")
    s.add_argument("work", type=Path, help="folder for current_results.py's output (reused when present)")
    s = sub.add_parser("search", help="Rashomon sets inside automl_v2 searches")
    s.add_argument("run_dir", type=Path)
    s.add_argument("--run", action="store_true", help="fit the searches first (skips tasks already saved)")
    s.add_argument("--cache", type=Path, help="OpenML cache directory")
    args = ap.parse_args()
    if args.cmd == "systems":
        systems_main(args.work)
    else:
        if args.run:
            run_search(args.run_dir, args.cache)
        search_main(args.run_dir)


if __name__ == "__main__":
    main()
