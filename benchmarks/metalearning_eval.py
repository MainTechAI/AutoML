"""Does the meta-learned warm start help?  One held-out dataset per call.

    python benchmarks/metalearning_eval.py --did 37 --out results_meta [--budget 300]

Protocol
* Outer split: stratified 75/25, seed 0. The 25% test rows are used only for the final scores below.
* Meta-features come from the outer training rows only (pymfe, as in ModelSelection._metalearning_space).
* The dataset itself, and OpenML datasets with the same name (other versions), are removed from the
  neighbours, so a dataset never warm-starts from its own OpenML runs.

Zero-shot (per family: RandomForest, SVM, MLP, AdaBoost), test accuracy of
  default         scikit-learn defaults
  meta_top1       best OpenML config of the nearest datasets  (what meta-learning is supposed to provide)
  random_top1     the same parser on a random ordering of the training datasets (similarity ablation)
  meta_top5_cv    best of the top-5 meta configs by 3-fold CV on the training rows
  random_top5_cv  the same with the random ordering
All variants share one preprocessing pipeline (legacy imputation/encoding, plus scaling for SVM and MLP),
so only the hyperparameters differ.

End-to-end: ModelSelection on the same four families, 5-fold CV, same time budget and iteration cap, with
metalearning=True (mlr_n=5) and False; test accuracy of the refitted best model.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "auto_ml"))

FAMILIES = ["RandomForest", "SVM", "MLP", "AdaBoost"]


def load(did):
    import openml
    ds = openml.datasets.get_dataset(did, download_data=True, download_qualities=False,
                                     download_features_meta_data=False)
    X, y, _, _ = ds.get_data(target=ds.default_target_attribute)
    keep = y.notna()
    return ds.name, X[keep].reset_index(drop=True), y[keep].astype(str).reset_index(drop=True)


def same_name_dids(name, dids):
    import openml
    meta = openml.datasets.list_datasets(data_id=list(dids), output_format="dataframe")
    return {int(d) for d in meta.loc[meta.name.str.lower() == name.lower(), "did"]}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--did", type=int, required=True)
    ap.add_argument("--out", default="results_meta")
    ap.add_argument("--budget", type=int, default=300)
    ap.add_argument("--iterations", type=int, default=60)
    ap.add_argument("--n-jobs", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 8)))
    args = ap.parse_args()
    out = Path(args.out) / f"{args.did}.json"
    if out.exists():
        return
    out.parent.mkdir(parents=True, exist_ok=True)

    from sklearn.base import clone
    from sklearn.model_selection import cross_val_score, train_test_split
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import LabelEncoder, StandardScaler
    from sklearn import ensemble, neural_network, svm
    from auto import ModelSelection, meta_learned_configs
    from meta_learning.util import utils

    name, X, y = load(args.did)
    counts = y.value_counts()
    keep = y.isin(counts[counts >= 4].index)  # stratified 75/25 + 3-fold inner CV need a few rows per class
    X, y = X[keep].reset_index(drop=True), y[keep].reset_index(drop=True)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, stratify=y, random_state=0)
    cats = [c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c]) or pd.api.types.is_bool_dtype(X[c])]
    num_idx = [i for i, c in enumerate(X.columns) if c not in cats]
    cat_idx = [i for i, c in enumerate(X.columns) if c in cats]
    xtr, xte = Xtr.to_numpy(dtype=object), Xte.to_numpy(dtype=object)
    rec = dict(did=args.did, name=name, n_train=len(xtr), n_test=len(xte), n_features=X.shape[1],
               n_classes=int(y.nunique()), budget=args.budget)

    all_on = {f: True for f in FAMILIES}
    proto = ModelSelection(experiment_name="meta_eval", duration=args.budget, min_accuracy=0.0,
                           max_model_memory=np.inf, max_prediction_time=np.inf, max_train_time=np.inf,
                           used_algorithms=all_on, metric="accuracy", validation="5 fold CV", iterations=1)
    proto.num_features, proto.cat_features, proto.x = num_idx, cat_idx, xtr
    enc = LabelEncoder().fit(ytr)

    # --- neighbours from the training rows only
    t0 = time.perf_counter()
    x_encoded = proto._make_preprocessor().fit_transform(xtr)
    n_num = len(num_idx)
    mf = utils.extract_meta_features(x_encoded, enc.transform(ytr), list(range(n_num, n_num + len(cat_idx))))
    rec["metafeature_seconds"] = time.perf_counter() - t0
    train_dids = [int(d) for d in utils.load_metafeature_table("train").Dataset_ID]
    excluded = {args.did} | same_name_dids(name, train_dids)
    nearest = [d for d in utils.get_nearest_dids(mf) if d not in excluded]
    random_order = [d for d in np.random.RandomState(args.did).permutation(train_dids) if int(d) not in excluded]
    rec.update(excluded=sorted(excluded), nearest10=nearest[:10])

    classes = {"RandomForest": ensemble.RandomForestClassifier, "SVM": svm.SVC,
               "MLP": neural_network.MLPClassifier, "AdaBoost": ensemble.AdaBoostClassifier}

    def pipeline(family, params):
        clf = classes[family]().set_params(**params)
        if family in ("SVM", "MLP"):
            clf = Pipeline([("scale", StandardScaler()), ("model", clf)])
        return proto._make_pipeline(clf)

    def test_acc(pipe):
        return float(clone(pipe).fit(xtr, ytr).score(xte, yte))

    zero = {}
    for fam in FAMILIES:
        r = zero[fam] = {}
        try:
            r["default"] = test_acc(pipeline(fam, {}))
        except Exception as e:  # noqa: BLE001
            r["default_error"] = repr(e)[:300]
        for label, order in (("meta", nearest), ("random", random_order)):
            try:
                cfgs = [c[2] for c in meta_learned_configs(order, {fam: True}, n=5, verbose=False)]
            except Exception as e:  # noqa: BLE001
                r[f"{label}_error"] = repr(e)[:300]
                continue
            r[f"{label}_configs"] = [{k: repr(v) for k, v in c.items()} for c in cfgs]
            if not cfgs:
                continue
            try:
                r[f"{label}_top1"] = test_acc(pipeline(fam, cfgs[0]))
                cv = []
                for c in cfgs:
                    try:
                        cv.append(float(cross_val_score(pipeline(fam, c), xtr, ytr, cv=3, n_jobs=args.n_jobs).mean()))
                    except Exception:  # noqa: BLE001
                        cv.append(-np.inf)
                r[f"{label}_top5_cv"] = test_acc(pipeline(fam, cfgs[int(np.argmax(cv))]))
            except Exception as e:  # noqa: BLE001
                r[f"{label}_error"] = repr(e)[:300]
    rec["zero_shot"] = zero

    # --- end-to-end search with and without the warm start
    e2e = {}
    for ml in (False, True):
        key = "metalearning" if ml else "no_metalearning"
        t0 = time.perf_counter()
        try:
            cwd = os.getcwd()
            work = Path(os.environ.get("WORK", "/tmp")) / f"meta_{args.did}_{key}_{os.getpid()}"
            work.mkdir(parents=True, exist_ok=True)
            os.chdir(work)
            ms = ModelSelection(experiment_name="meta_eval", duration=args.budget, min_accuracy=0.0,
                                max_model_memory=np.inf, max_prediction_time=np.inf, max_train_time=np.inf,
                                used_algorithms=all_on, metric="accuracy", validation="5 fold CV",
                                iterations=args.iterations, metalearning=ml, mlr_n=5, max_jobs=args.n_jobs,
                                random_state=0)
            if ml:  # same neighbours as above (dataset and its other versions excluded)
                ms._metalearning_space = lambda: meta_learned_configs(nearest, all_on, 5, verbose=False)
            ms.fit(xtr, ytr.to_numpy(), num_features=num_idx, cat_features=cat_idx)
            best = ms.get_model(0)
            e2e[key] = dict(test_accuracy=float(best.score(xte, yte)), cv_accuracy=float(ms.optimal_results[0][0]),
                            best=ms.optimal_results[0][2], n_trials=len(ms.trials.trials),
                            n_meta_trials=int(sum(str(t.get("model_name", "")).startswith("MetaLearning")
                                                  for t in ms.trials.results)),
                            seconds=time.perf_counter() - t0)
        except Exception as e:  # noqa: BLE001
            e2e[key] = dict(error=f"{type(e).__name__}: {e}"[:500], traceback=traceback.format_exc()[-2000:],
                            seconds=time.perf_counter() - t0)
        finally:
            os.chdir(cwd)
    rec["end_to_end"] = e2e
    out.write_text(json.dumps(rec, indent=1, default=str))
    print(json.dumps({k: rec[k] for k in ("did", "name", "end_to_end")}, default=str)[:1500])


if __name__ == "__main__":
    main()
