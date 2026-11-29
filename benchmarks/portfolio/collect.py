"""Evaluate every candidate configuration on one dataset (3-fold CV, automl_v2 pipeline).

    python benchmarks/portfolio/collect.py --did 37 [--workers 8] [--max-rows 10000]

Configurations run in parallel processes with one core each. A configuration that errors, or runs past
--config-timeout seconds, is recorded as failed (null).
"""
import argparse
import json
import os
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, wait
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parents[1]))


def load(did: int, max_rows: int, seed: int = 0):
    import openml
    from sklearn.model_selection import train_test_split
    ds = openml.datasets.get_dataset(did, download_data=True, download_qualities=False,
                                     download_features_meta_data=False)
    X, y, _, _ = ds.get_data(target=ds.default_target_attribute)
    keep = y.notna()
    X, y = X[keep].reset_index(drop=True), y[keep].astype(str).reset_index(drop=True)
    counts = y.value_counts()
    keep = y.isin(counts[counts >= 6].index)  # 3 stratified folds need a few rows per class
    X, y = X[keep].reset_index(drop=True), y[keep].reset_index(drop=True)
    if len(y) > max_rows:  # the portfolio is about relative quality; subsampling keeps the matrix affordable
        X, _, y, _ = train_test_split(X, y, train_size=max_rows, stratify=y, random_state=seed)
    return ds.name, X.reset_index(drop=True), y.reset_index(drop=True)


def _one(args):
    X, y, cfg, metric = args
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    warnings.simplefilter("ignore")
    from automl_v2 import evaluate_config
    t0 = time.perf_counter()
    try:
        r = evaluate_config(X, y, cfg["model"], cfg["params"], metric=metric, n_folds=3, n_jobs=1)
        return cfg["id"], r["score"], time.perf_counter() - t0, None
    except Exception as e:  # noqa: BLE001
        return cfg["id"], None, time.perf_counter() - t0, f"{type(e).__name__}: {e}"[:200]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--did", type=int, required=True)
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 8)))
    ap.add_argument("--max-rows", type=int, default=10_000)
    ap.add_argument("--config-timeout", type=float, default=600)
    ap.add_argument("--out", default=str(HERE / "results"))
    args = ap.parse_args()
    out = Path(args.out) / f"{args.did}.json"
    if out.exists():
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    configs = json.loads((HERE / "configs.json").read_text())
    name, X, y = load(args.did, args.max_rows)
    metric = "roc_auc" if y.nunique() == 2 else "log_loss"
    t0 = time.time()
    scores, seconds, errors = {}, {}, {}
    pool = ProcessPoolExecutor(args.workers)
    futures = {pool.submit(_one, (X, y, c, metric)): c["id"] for c in configs}
    done, pending = wait(futures, timeout=args.config_timeout * len(configs) / args.workers)
    for f in done:
        cid, score, sec, err = f.result()
        scores[cid], seconds[cid] = score, round(sec, 2)
        if err:
            errors[cid] = err
    for f in pending:  # past the overall time limit: recorded as failed
        scores[futures[f]] = None
        errors[futures[f]] = "timeout"
    pool.shutdown(wait=False, cancel_futures=True)
    out.write_text(json.dumps(dict(did=args.did, name=name, rows=len(y), features=X.shape[1], classes=int(y.nunique()),
                                   metric=metric, scores=scores, seconds=seconds, errors=errors,
                                   wall_seconds=round(time.time() - t0, 1)), indent=1))
    print(f"{name}: {sum(v is not None for v in scores.values())}/{len(configs)} configs in {time.time() - t0:.0f} s")
    os._exit(0)  # do not wait for timed-out workers


if __name__ == "__main__":
    main()
