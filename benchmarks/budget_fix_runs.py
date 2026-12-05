"""Repeated searches before and after the time-budget fix (issue #165), and their summary.

    python benchmarks/budget_fix_runs.py run ENGINE_DIR RUN_DIR --seeds 1 2 [--tasks 359953 ...] [--cache DIR]
    python benchmarks/budget_fix_runs.py summary before=DIR[,DIR] first_fix=DIR rework=DIR

``run``: one search per task and seed with the engine found in ENGINE_DIR (a directory holding an ``automl_v2``
package, e.g. ``git archive <commit> automl_v2 | tar -x -C ENGINE_DIR``), each in its own process, loaded and called
as ``benchmarks/rashomon.py search`` does: AutoMLClassifier(time_budget=300, metric, n_jobs=8, random_state=seed) on
fold 0 of the task, scored on that fold's test rows. Writes RUN_DIR/<task>_s<seed>.pkl (the same record as
rashomon.py, plus the seed and the engine's trials). A file that exists is not run again.

``summary``: reads the runs of each engine (a directory may also hold rashomon.py's own ``<task>.pkl``, seed 0) and
writes results/budget_fix_runs.csv (one row per run) and results/budget_fix_before_after.csv (per task and engine:
mean, minimum and maximum over seeds). Errors are lower-is-better, as in the study: 1 - ROC AUC for binary tasks,
log loss for multiclass tasks.
"""
from __future__ import annotations

import argparse
import pickle
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
BUDGET, N_JOBS = 300, 8
# The four tasks of the Rashomon study that overran their budget by more than 10% before the fix, then four that
# did not and that the first fix made worse or left with fewer candidates.
TASKS = {359953: "micro-mass", 168784: "steel-plates-fault", 168350: "phoneme", 359969: "first-order-theorem-proving",
         190392: "madeline", 359968: "churn", 359956: "qsar-biodeg", 359959: "cmc"}
OVERRAN_BEFORE = {359953, 168784, 168350, 359969}


def error_of(metric: str, score: float) -> float:
    return 1.0 - score if metric == "roc_auc" else score


def one(engine: Path, task_id: int, seed: int, out: Path, cache: str | None) -> None:
    sys.path.insert(0, str(engine))
    import automl_v2  # before run_benchmark, which puts this repository first on the path
    assert Path(automl_v2.__file__).resolve().is_relative_to(engine.resolve()), automl_v2.__file__
    from automl_v2 import AutoMLClassifier
    sys.path.insert(1, str(HERE))
    import openml
    from run_benchmark import load_task, scores
    if cache:
        openml.config.set_root_cache_directory(cache)
    t0 = time.perf_counter()
    task, Xtr, ytr, Xte, yte = load_task(task_id, 0)
    all_classes = sorted(set(ytr) | set(yte))
    metric = "roc_auc" if len(all_classes) == 2 else "log_loss"
    t1 = time.perf_counter()
    clf = AutoMLClassifier(time_budget=BUDGET, metric=metric, n_jobs=N_JOBS, random_state=seed)
    clf.fit(Xtr, ytr)
    fit_s = time.perf_counter() - t1
    test = scores(yte, np.asarray(clf.predict_proba(Xte), dtype=float), [str(c) for c in clf.classes_], all_classes)
    weights = {id(r): w for w, r in clf.ensemble_}
    cands = [dict(trial=r.number, source=r.source, model=r.model, params=r.params, score=r.score,
                  fit_seconds=r.fit_seconds, size_bytes=r.size_bytes, latency_ms=r.latency_ms, feasible=r.feasible,
                  ensemble_weight=weights.get(id(r), 0.0), oof=None if r.oof is None else r.oof.astype(np.float32))
             for r in clf.records_ + clf.stack_records_]
    trials = [dict(number=t.number, state=t.state.name, model=t.params.get("model"),
                   source=t.user_attrs.get("source", "tpe"), error=t.user_attrs.get("error"),
                   skipped=t.user_attrs.get("skipped"), alone=bool(t.user_attrs.get("solo")),
                   seconds=(t.datetime_complete - t.datetime_start).total_seconds()
                   if t.datetime_complete and t.datetime_start else None)
              for t in clf.study_.trials]
    rec = dict(task=task_id, dataset=task.get_dataset().name, n_train=len(Xtr), n_features=Xtr.shape[1],
               n_classes=len(all_classes), metric=metric, budget=BUDGET, n_jobs=N_JOBS, seed=seed,
               parallel=clf.parallel_, y=clf.label_encoder_.transform(ytr), classes=list(clf.classes_),
               candidates=cands, failed_trials=sum("error" in t.user_attrs for t in clf.study_.trials),
               optuna_trials=len(clf.study_.trials), trials=trials, fit_seconds=fit_s,
               wall_seconds=time.perf_counter() - t0, test=test, ensemble_oof_score=float(clf.ensemble_oof_score_),
               stop_reason=getattr(clf, "stop_reason_", None), over_budget=getattr(clf, "over_budget_", None),
               phase_seconds=getattr(clf, "phase_seconds_", None), schedule=getattr(clf, "schedule_", None))
    with open(out, "wb") as f:
        pickle.dump(rec, f)
    print(f"{rec['dataset']} seed {seed}: {len(cands)} candidates, fit {fit_s:.0f} s, stop {rec['stop_reason']}, "
          f"test {metric} {test[metric]:.4f}", flush=True)


def run(engine: Path, run_dir: Path, seeds: list[int], tasks: list[int], cache: str | None) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    for seed in seeds:
        for task_id in tasks:
            out = run_dir / f"{task_id}_s{seed}.pkl"
            if out.exists():
                print("exists:", out, flush=True)
                continue
            cmd = [sys.executable, __file__, "one", str(engine), str(task_id), str(seed), str(out)]
            if cache:
                cmd += ["--cache", cache]
            subprocess.run(cmd, check=False)


def load_runs(dirs: list[Path]) -> list[dict]:
    out = []
    for d in dirs:
        for p in sorted(d.glob("*.pkl")):
            rec = pickle.load(open(p, "rb"))
            rec.setdefault("seed", 0)  # rashomon.py's own searches
            if rec["task"] in TASKS:
                out.append(rec)
    return out


def run_row(engine: str, rec: dict) -> dict:
    metric, sign = rec["metric"], -1.0 if rec["metric"] == "log_loss" else 1.0
    err = [error_of(metric, sign * c["score"]) for c in rec["candidates"]]
    phases, plan = rec.get("phase_seconds") or {}, rec.get("schedule") or {}
    extra = dict(trials_seconds=phases.get("trials"), stacking_seconds=phases.get("stacking"),
                 final_seconds=phases.get("final"), stacking_estimate=plan.get("stacking_estimate"),
                 end_game_estimate=plan.get("end_game_estimate"), trials_alone=plan.get("alone"),
                 skipped_trials=sum(1 for t in rec.get("trials") or [] if t.get("skipped")))
    return dict(engine=engine, task=rec["task"], dataset=rec["dataset"], seed=rec["seed"], metric=metric, **extra,
                budget=rec["budget"], fit_seconds=rec["fit_seconds"], wall_share=rec["fit_seconds"] / rec["budget"],
                stop_reason=rec.get("stop_reason") or "not recorded", over_budget=rec.get("over_budget") or "",
                parallel=rec["parallel"], candidates=len(rec["candidates"]),
                optuna_trials=rec["optuna_trials"], failed_trials=rec["failed_trials"],
                best_cv_error=float(np.nanmin(err)),
                ensemble_oof_error=error_of(metric, sign * rec["ensemble_oof_score"]),
                test_error=error_of(metric, rec["test"][metric]))


def summary(specs: list[str]):
    import pandas as pd
    rows = []
    for spec in specs:
        engine, dirs = spec.split("=", 1)
        rows += [run_row(engine, r) for r in load_runs([Path(d) for d in dirs.split(",")])]
    runs = pd.DataFrame(rows).sort_values(["engine", "task", "seed"])
    order = {name: i for i, name in enumerate(TASKS.values())}
    runs = runs.sort_values(["dataset", "engine", "seed"], key=lambda s: s.map(order) if s.name == "dataset" else s)
    runs.to_csv(RESULTS / "budget_fix_runs.csv", index=False, float_format="%.6g")
    cols = ["fit_seconds", "candidates", "best_cv_error", "ensemble_oof_error", "test_error"]
    g = runs.groupby(["dataset", "engine"], sort=False)
    per = g[cols].agg(["mean", "min", "max"])
    per.columns = [f"{c}_{s}" for c, s in per.columns]
    per.insert(0, "seeds", g.size())
    per["test_error_sd"] = g.test_error.std(ddof=1)
    per["over_10pct_runs"] = g.fit_seconds.apply(lambda s: int((s > 1.1 * BUDGET).sum()))
    per["stop_reasons"] = g.stop_reason.apply(lambda s: " ".join(sorted(set(s))))
    per = per.reset_index()
    per.insert(1, "overran_before", per.dataset.map({TASKS[t]: t in OVERRAN_BEFORE for t in TASKS}))
    per.to_csv(RESULTS / "budget_fix_before_after.csv", index=False, float_format="%.6g")
    return runs, per


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("run")
    a.add_argument("engine", type=Path)
    a.add_argument("run_dir", type=Path)
    a.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    a.add_argument("--tasks", type=int, nargs="+", default=list(TASKS))
    a.add_argument("--cache")
    o = sub.add_parser("one")
    o.add_argument("engine", type=Path)
    o.add_argument("task", type=int)
    o.add_argument("seed", type=int)
    o.add_argument("out", type=Path)
    o.add_argument("--cache")
    s = sub.add_parser("summary")
    s.add_argument("specs", nargs="+")
    args = ap.parse_args()
    if args.cmd == "run":
        run(args.engine, args.run_dir, args.seeds, args.tasks, args.cache)
    elif args.cmd == "one":
        one(args.engine, args.task, args.seed, args.out, args.cache)
    else:
        runs, per = summary(args.specs)
        import pandas as pd
        with pd.option_context("display.width", 250, "display.max_columns", 40):
            print(per.to_string(index=False, float_format=lambda v: f"{v:.4g}"))


if __name__ == "__main__":
    main()
