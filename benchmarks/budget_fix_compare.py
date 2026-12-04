"""Before and after the time-budget fix (issue #165): the 13 searches of the Rashomon study, run twice.

    python benchmarks/budget_fix_compare.py BEFORE_RUN_DIR AFTER_RUN_DIR

Each directory holds the searches written by ``python benchmarks/rashomon.py search --run RUN_DIR`` (one pickle per
task: AutoMLClassifier(time_budget=300, n_jobs=8, random_state=0) on fold 0, with the final model's score on that
fold's test rows). Writes results/budget_fix_before_after.csv, one row per task.

Errors are lower-is-better, as in the study: 1 - ROC AUC for binary tasks, log loss for multiclass tasks.
``noise`` is the fold-to-fold standard deviation of the best candidate's cross-validated error in the search before
the fix; a test fold holds about a ninth of the rows and a validation fold a fifth, so the test error varies at
least this much from sample to sample. ``test_worse`` marks a task whose test error rose by more than that.
"""
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from rashomon import engine_folds, error_of, fold_errors  # noqa: E402


def load(run_dir: Path) -> dict:
    return {int(p.stem): pickle.load(open(p, "rb")) for p in run_dir.glob("*.pkl")}


def best_error(rec: dict) -> tuple[float, float]:
    """(cross-validated error of the best candidate, fold-to-fold SD of its error)."""
    metric, sign = rec["metric"], -1.0 if rec["metric"] == "log_loss" else 1.0
    cands = rec["candidates"]
    err = np.array([error_of(metric, sign * c["score"]) for c in cands])
    best = int(np.nanargmin(err))
    oof = cands[best]["oof"]
    spread = np.nan
    if oof is not None:
        y = np.asarray(rec["y"])
        spread = float(np.std(fold_errors(metric, y, oof.astype(float), engine_folds(np.asarray(rec["classes"])[y])),
                              ddof=1))
    return float(err[best]), spread


def main(before_dir: Path, after_dir: Path) -> pd.DataFrame:
    before, after = load(before_dir), load(after_dir)
    rows = []
    for task in sorted(before, key=lambda t: before[t]["n_train"]):
        if task not in after:
            continue
        b, a = before[task], after[task]
        metric, sign = b["metric"], -1.0 if b["metric"] == "log_loss" else 1.0
        (b_best, noise), (a_best, _) = best_error(b), best_error(a)
        b_test, a_test = error_of(metric, b["test"][metric]), error_of(metric, a["test"][metric])
        rows.append(dict(
            task=task, dataset=b["dataset"], n_train=b["n_train"], n_features=b["n_features"],
            n_classes=b["n_classes"], metric=metric, budget=b["budget"],
            seconds_before=b["fit_seconds"], seconds_after=a["fit_seconds"],
            over_10pct_before=b["fit_seconds"] > 1.1 * b["budget"], over_10pct_after=a["fit_seconds"] > 1.1 * a["budget"],
            candidates_before=len(b["candidates"]), candidates_after=len(a["candidates"]),
            parallel_before=b["parallel"], parallel_after=a["parallel"],
            best_cv_error_before=b_best, best_cv_error_after=a_best,
            ensemble_oof_error_before=error_of(metric, sign * b["ensemble_oof_score"]),
            ensemble_oof_error_after=error_of(metric, sign * a["ensemble_oof_score"]),
            test_error_before=b_test, test_error_after=a_test, test_change=a_test - b_test, noise=noise,
            test_worse=bool(a_test - b_test > noise),
            stop_reason_before=b.get("stop_reason") or "not recorded", stop_reason_after=a.get("stop_reason"),
            over_budget_after=a.get("over_budget") or ""))
    df = pd.DataFrame(rows)
    df.to_csv(HERE / "results" / "budget_fix_before_after.csv", index=False, float_format="%.6g")
    return df


if __name__ == "__main__":
    out = main(Path(sys.argv[1]), Path(sys.argv[2]))
    cols = ["dataset", "seconds_before", "seconds_after", "candidates_before", "candidates_after",
            "best_cv_error_before", "best_cv_error_after", "ensemble_oof_error_before", "ensemble_oof_error_after",
            "test_error_before", "test_error_after", "noise", "test_worse", "stop_reason_after"]
    print(out[cols].to_string(index=False, float_format=lambda v: f"{v:.4g}"))
    print(f"over budget + 10%: before {out.over_10pct_before.sum()}, after {out.over_10pct_after.sum()}; "
          f"test error worse by more than the noise on {out.test_worse.sum()} of {len(out)}")
