"""Run one AutoML system on one OpenML task fold and write a JSON result.

    python benchmarks/run_benchmark.py --system automl_v2 --task 359955 --fold 0 --budget 300 --out results

Protocol (AMLB-style):
* outer split = the OpenML task's own 10-fold CV split ``fold``; the test rows are never shown to the system;
* metric = ROC-AUC for binary tasks, log loss for multiclass tasks; every system optimises that metric;
* recorded: test metrics, actual fit wall time, size of the saved model, median single-row predict_proba latency,
  and the constant (class-prior) predictor's score, used to impute failures when aggregating;
* also recorded, so a result can be traced and a failure explained: package versions, the machine, peak memory of
  the process (after the fit and at the end) and, for models on a GPU, the GPU and its peak memory.

Systems: automl_v2, autogluon (best_quality), flaml, auto_ml (legacy GUI backend, its default algorithm set),
catboost / lightgbm / random_forest (library defaults, no tuning).
"""
from __future__ import annotations

import argparse
import io
import json
import os
import platform
import shutil
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))


# ----------------------------------------------------------------------------- data
def load_task(task_id: int, fold: int):
    import openml
    task = openml.tasks.get_task(task_id, download_splits=True, download_data=True, download_qualities=False,
                                 download_features_meta_data=False)
    X, y, _, _ = task.get_dataset().get_data(target=task.target_name)
    train, test = task.get_train_test_split_indices(fold=fold)
    y = y.astype(str)
    return task, X.iloc[train].reset_index(drop=True), y.iloc[train].reset_index(drop=True), \
        X.iloc[test].reset_index(drop=True), y.iloc[test].reset_index(drop=True)


def cat_columns(X: pd.DataFrame) -> list:
    return [c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c]) or pd.api.types.is_bool_dtype(X[c])]


def dir_size(path) -> int:
    return sum(f.stat().st_size for f in Path(path).rglob("*") if f.is_file())


def joblib_size(obj) -> int:
    import joblib
    buf = io.BytesIO()
    joblib.dump(obj, buf)
    return buf.getbuffer().nbytes


# ----------------------------------------------------------------------------- what ran, and what it used
PACKAGES = ("autogluon.tabular", "flaml", "h2o", "lightautoml", "mljar-supervised", "tpot", "auto-sklearn", "tabpfn",
            "tabicl", "torch", "catboost", "lightgbm", "xgboost", "optuna", "hyperopt", "scikit-learn", "numpy",
            "pandas", "openml")


def versions() -> dict:
    """Versions of the packages a system may use (those installed here), Python and the CPU architecture."""
    from importlib import metadata
    out = {"python": platform.python_version(), "machine": platform.machine()}
    for name in PACKAGES:
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            pass
    return out


def peak_memory_mb() -> dict:
    """Peak resident memory so far: of this process, and of its largest finished child process.

    A run killed for memory leaves no record of its own, so this explains the runs that got close. For a system
    that works in several processes at once the two numbers are a lower bound of the total, not the total.
    """
    try:
        import resource
    except ImportError:  # Windows
        return {}
    unit = 1 / 1024 if sys.platform != "darwin" else 1 / 1024 ** 2  # Linux reports KiB, macOS bytes
    return {"peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * unit, 1),
            "peak_child_rss_mb": round(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss * unit, 1)}


def gpu_memory_mb() -> dict:
    """The GPU and its peak memory, when the system used PyTorch on one (torch is not imported for this)."""
    torch = sys.modules.get("torch")
    try:
        if torch is None or not torch.cuda.is_available() or not torch.cuda.max_memory_allocated():
            return {}
        return {"gpu": torch.cuda.get_device_name(0),
                "gpu_peak_allocated_mb": round(torch.cuda.max_memory_allocated() / 2 ** 20, 1),
                "gpu_peak_reserved_mb": round(torch.cuda.max_memory_reserved() / 2 ** 20, 1)}
    except Exception:  # noqa: BLE001 - a measurement must not fail the run
        return {}


# ----------------------------------------------------------------------------- systems
# Each returns (predict_proba(DataFrame) -> ndarray, classes in column order, saved bytes, info dict)
def run_automl_v2(Xtr, ytr, budget, metric, n_jobs, seed, work):
    from automl_v2 import AutoMLClassifier
    extra = json.loads(os.environ.get("AUTOML_V2_KWARGS", "{}"))  # ablations, e.g. {"stacking": false}
    clf = AutoMLClassifier(time_budget=budget, metric=metric, n_jobs=n_jobs, random_state=seed, **extra)
    clf.fit(Xtr, ytr)
    path = clf.save(work / "model.joblib")
    lb = clf.leaderboard_
    info = dict(n_trials=len(lb), ensemble=[r.model for _, r in clf.ensemble_],
                oof_score=float(clf.ensemble_oof_score_))
    return clf.predict_proba, list(clf.classes_), os.path.getsize(path), info


def job_memory_gb() -> float:
    """Memory granted to this run: Slurm allocation, else free memory.

    psutil inside a container or Slurm job step reports the whole node (e.g. 800 GB for a 16 GB step).
    """
    if os.environ.get("SLURM_MEM_PER_NODE"):
        return int(os.environ["SLURM_MEM_PER_NODE"]) / 1024
    if os.environ.get("SLURM_MEM_PER_CPU"):
        cpus = int(os.environ.get("SLURM_CPUS_PER_TASK") or os.environ.get("SLURM_CPUS_ON_NODE") or 1)
        return int(os.environ["SLURM_MEM_PER_CPU"]) * cpus / 1024
    import psutil
    return psutil.virtual_memory().available / 1024 ** 3


def run_autogluon(Xtr, ytr, budget, metric, n_jobs, seed, work):
    import ray
    from autogluon.tabular import TabularPredictor
    mem = job_memory_gb()
    # AutoGluon sizes itself (and Ray its object store) from the memory it detects, i.e. the whole
    # 768 GB node, and the job is OOM-killed within seconds. Start Ray inside the job's limits first.
    ray.init(num_cpus=n_jobs, object_store_memory=int(min(2.0, mem / 8) * 1024 ** 3), include_dashboard=False,
             log_to_driver=False, ignore_reinit_error=True)
    df = Xtr.copy()
    df["__label__"] = ytr.values
    pred = TabularPredictor(label="__label__", eval_metric=metric, path=str(work / "ag"), verbosity=1)
    pred.fit(df, time_limit=budget, presets="best_quality", num_cpus=n_jobs, num_gpus=0,
             memory_limit=mem * 0.85)
    pred.save_space()  # drop artifacts not needed for prediction before measuring size
    classes = list(pred.class_labels)
    info = dict(best_model=pred.model_best, n_models=len(pred.model_names()))
    return (lambda X: pred.predict_proba(X)[classes].to_numpy()), classes, dir_size(work / "ag"), info


def run_flaml(Xtr, ytr, budget, metric, n_jobs, seed, work):
    from flaml import AutoML
    automl = AutoML()
    automl.fit(Xtr, ytr, task="classification", metric=metric, time_budget=budget, n_jobs=n_jobs, seed=seed,
               verbose=0, log_file_name=str(work / "flaml.log"))
    info = dict(best_estimator=automl.best_estimator)
    return automl.predict_proba, [str(c) for c in automl.classes_], joblib_size(automl), info


def run_auto_ml(Xtr, ytr, budget, metric, n_jobs, seed, work):
    """The original GUI backend with the GUI's default algorithm set and no model requirements."""
    sys.path.insert(0, str(REPO / "auto_ml"))
    import config
    from auto import ModelSelection
    cats = set(cat_columns(Xtr))
    cols = list(Xtr.columns)
    num_idx = [i for i, c in enumerate(cols) if c not in cats]
    cat_idx = [i for i, c in enumerate(cols) if c in cats]
    ms = ModelSelection(experiment_name="legacy", duration=budget, min_accuracy=-np.inf, max_model_memory=np.inf,
                        max_prediction_time=np.inf, max_train_time=np.inf,
                        used_algorithms=dict(config.default_config["search_space"]),
                        metric="roc_auc" if metric == "roc_auc" else "neg_log_loss", validation="5 fold CV",
                        iterations=10 ** 6, max_jobs=n_jobs, random_state=seed)
    ms.fit(Xtr.to_numpy(dtype=object), ytr.to_numpy(), num_features=num_idx, cat_features=cat_idx)
    if ms.status == "no_solution":
        raise RuntimeError("auto_ml found no solution")
    model = ms.get_model(0)
    classes = [str(c) for c in model.classes_]

    def proba(X):
        x = X.to_numpy(dtype=object)
        if hasattr(model, "predict_proba"):
            return model.predict_proba(x)
        if hasattr(model, "decision_function"):  # e.g. SVC without probability=True: the scores its CV ranked
            d = np.asarray(model.decision_function(x), dtype=float)
            if d.ndim == 1:
                p1 = 1 / (1 + np.exp(-d))
                return np.c_[1 - p1, p1]
            e = np.exp(d - d.max(1, keepdims=True))
            return e / e.sum(1, keepdims=True)
        pred = model.predict(x)
        return (pred[:, None] == np.array(classes)[None, :]).astype(float)

    info = dict(best_model=ms.optimal_results[0][2], n_trials=len(ms.trials.trials))
    return proba, classes, joblib_size(model), info


def _baseline(kind):
    def run(Xtr, ytr, budget, metric, n_jobs, seed, work):
        from sklearn.pipeline import make_pipeline
        from automl_v2.preprocessing import make_preprocessor, split_columns
        cats = cat_columns(Xtr)
        if kind == "catboost":
            from catboost import CatBoostClassifier
            prep = lambda X: X.assign(**{c: X[c].astype(str) for c in cats})  # noqa: E731
            model = CatBoostClassifier(thread_count=n_jobs, random_seed=seed, verbose=0, allow_writing_files=False,
                                       cat_features=cats).fit(prep(Xtr), ytr)
            return (lambda X: model.predict_proba(prep(X))), [str(c) for c in model.classes_], \
                joblib_size(model), {}
        X = Xtr.copy()
        X.columns = [str(c) for c in X.columns]
        num, cat = split_columns(X, [str(c) for c in cats])
        if kind == "lightgbm":
            from lightgbm import LGBMClassifier
            est = make_pipeline(make_preprocessor("native", num, cat),
                                LGBMClassifier(n_jobs=n_jobs, random_state=seed, verbose=-1))
        else:
            from sklearn.ensemble import RandomForestClassifier
            est = make_pipeline(make_preprocessor("tree", num, cat),
                                RandomForestClassifier(n_jobs=n_jobs, random_state=seed))
        to_obj = lambda Z: Z.set_axis([str(c) for c in Z.columns], axis=1).astype(  # noqa: E731
            {c: object for c in cat})
        est.fit(to_obj(X), ytr)
        return (lambda Z: est.predict_proba(to_obj(Z))), [str(c) for c in est.classes_], joblib_size(est), {}
    return run


# --- frameworks from the AMLB framework list and tabular foundation models (each in its own environment) ---
def numeric_encoder(Xtr: pd.DataFrame):
    """Ordinal-encode categoricals (unknown -> -1), keep numerics with NaN; returns (fitted transformer, cat idx)."""
    from sklearn.compose import ColumnTransformer
    from sklearn.preprocessing import OrdinalEncoder
    cats = cat_columns(Xtr)
    nums = [c for c in Xtr.columns if c not in cats]
    enc = ColumnTransformer([("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1,
                                                    encoded_missing_value=np.nan), cats),
                             ("num", "passthrough", nums)], sparse_threshold=0)
    to_obj = lambda X: X.astype({c: object for c in cats})  # noqa: E731
    enc.fit(to_obj(Xtr))
    return (lambda X: enc.transform(to_obj(X)).astype(float)), list(range(len(cats)))


class Unsupported(RuntimeError):
    """The system cannot run this task by design (e.g. a foundation model's size limits)."""


def run_h2o(Xtr, ytr, budget, metric, n_jobs, seed, work):
    """H2O-3 3.46 (Apache-2.0). From 3.48 the server refuses to start without a commercial license key."""
    import h2o
    from h2o.automl import H2OAutoML
    h2o.init(nthreads=n_jobs, max_mem_size=f"{max(2, int(job_memory_gb() * 0.75))}G", port=54321 + 2 * (os.getpid() % 4000),
             ice_root=str(work), log_dir=str(work), verbose=False)
    h2o.no_progress()
    to_frame = lambda X: h2o.H2OFrame(X.astype({c: str for c in cat_columns(X)}),  # noqa: E731
                                      column_types={c: "enum" for c in cat_columns(X)})
    train = to_frame(Xtr.assign(__label__=ytr.values))
    train["__label__"] = train["__label__"].asfactor()
    aml = H2OAutoML(max_runtime_secs=budget, seed=seed, nfolds=5, sort_metric="AUC" if metric == "roc_auc" else "logloss")
    aml.train(y="__label__", training_frame=train)
    path = h2o.save_model(aml.leader, path=str(work / "h2o_model"))
    classes = [str(c) for c in aml.leader._model_json["output"]["domains"][-1]]

    def proba(X):
        out = aml.leader.predict(to_frame(X)).as_data_frame(use_multi_thread=True)
        return out[[c for c in out.columns if c != "predict"]].to_numpy()
    return proba, classes, os.path.getsize(path), dict(leader=aml.leader.model_id)


def run_lightautoml(Xtr, ytr, budget, metric, n_jobs, seed, work):
    from lightautoml.automl.presets.tabular_presets import TabularAutoML
    from lightautoml.tasks import Task
    from sklearn.preprocessing import LabelEncoder
    le = LabelEncoder().fit(ytr)
    binary = len(le.classes_) == 2
    automl = TabularAutoML(task=Task("binary" if binary else "multiclass", metric="auc" if binary else "crossentropy"),
                           timeout=budget, cpu_limit=n_jobs, memory_limit=int(job_memory_gb()),
                           reader_params={"random_state": seed, "n_jobs": n_jobs})
    automl.fit_predict(Xtr.assign(__label__=le.transform(ytr)), roles={"target": "__label__"}, verbose=0)
    mapping = getattr(automl.reader, "class_mapping", None)  # original (encoded) label -> column index

    def proba(X):
        p = np.asarray(automl.predict(X).data, dtype=float)
        if binary:
            return np.c_[1 - p[:, 0], p[:, 0]]
        if mapping:
            p = p[:, [mapping[i] for i in range(len(le.classes_))]]
        return p
    return proba, [str(c) for c in le.classes_], joblib_size(automl), {}


def run_mljar(Xtr, ytr, budget, metric, n_jobs, seed, work):
    from supervised.automl import AutoML
    binary = ytr.nunique() == 2
    a = AutoML(results_path=str(work / "mljar"), total_time_limit=budget, mode="Compete",
               ml_task="binary_classification" if binary else "multiclass_classification",
               eval_metric="auc" if binary else "logloss", n_jobs=n_jobs, random_state=seed, explain_level=0)
    a.fit(Xtr, ytr)

    def proba(X):
        out = a.predict_all(X)
        return out[[f"prediction_{c}" for c in classes]].to_numpy()
    classes = [c[len("prediction_"):] for c in a.predict_all(Xtr.iloc[:2]).columns if c.startswith("prediction_")]
    return proba, classes, dir_size(work / "mljar"), {}


def run_tpot(Xtr, ytr, budget, metric, n_jobs, seed, work):
    from sklearn.preprocessing import LabelEncoder
    from tpot import TPOTClassifier
    enc, _ = numeric_encoder(Xtr)
    le = LabelEncoder().fit(ytr)
    t = TPOTClassifier(max_time_mins=budget / 60, scorers=["roc_auc" if metric == "roc_auc" else "neg_log_loss"],
                       scorers_weights=[1], cv=5, n_jobs=n_jobs, random_state=seed, verbose=0,
                       memory_limit=f"{max(1, int(job_memory_gb() / n_jobs))}GB")
    t.fit(enc(Xtr), le.transform(ytr))
    model = t.fitted_pipeline_
    return (lambda X: model.predict_proba(enc(X))), [str(c) for c in le.classes_], joblib_size(model), \
        dict(pipeline=str(model)[:500])


def run_autosklearn(Xtr, ytr, budget, metric, n_jobs, seed, work):
    import autosklearn.classification
    import autosklearn.metrics
    to_cat = lambda X: X.astype({c: "category" for c in cat_columns(X)})  # noqa: E731
    mem_mb = int(job_memory_gb() * 1024 / n_jobs)
    a = autosklearn.classification.AutoSklearnClassifier(
        time_left_for_this_task=budget, per_run_time_limit=max(30, budget // 10), n_jobs=n_jobs, seed=seed,
        memory_limit=mem_mb, tmp_folder=str(work / "askl"),
        metric=autosklearn.metrics.roc_auc if metric == "roc_auc" else autosklearn.metrics.log_loss)
    a.fit(to_cat(Xtr), ytr)
    return (lambda X: a.predict_proba(to_cat(X))), [str(c) for c in a.classes_], joblib_size(a), {}


def _foundation(kind):
    """TabPFN v2 / TabICL: in-context learners, no search. Budget does not apply (fit is inference).

    FM_DEVICE=cpu (default), cuda, or auto (cuda when available) chooses where they run."""
    def run(Xtr, ytr, budget, metric, n_jobs, seed, work):
        from sklearn.preprocessing import LabelEncoder
        enc, cat_idx = numeric_encoder(Xtr)
        le = LabelEncoder().fit(ytr)
        device = os.environ.get("FM_DEVICE", "cpu")
        if device == "auto":
            import torch
            device = "cuda" if torch.cuda.is_available() else "cpu"
        if kind == "tabpfn":
            if device == "cpu":
                os.environ.setdefault("TABPFN_ALLOW_CPU_LARGE_DATASET", "1")  # slower on CPU, not worse
            from tabpfn import TabPFNClassifier
            if Xtr.shape[1] > 500 or len(le.classes_) > 10:
                raise Unsupported(f"TabPFN v2 supports <= 500 features and <= 10 classes "
                                  f"(task: {Xtr.shape[1]}, {len(le.classes_)})")
            # FM_TABPFN_CHECKPOINT=<file> runs another v2 checkpoint than the package default, which since tabpfn 2.1
            # is a version trained further on real datasets (see RESULTS.md, "Has TabPFN v2 seen the test data?")
            other = {"model_path": os.environ["FM_TABPFN_CHECKPOINT"]} if os.environ.get("FM_TABPFN_CHECKPOINT") else {}
            try:
                from tabpfn.constants import ModelVersion
                clf = TabPFNClassifier.create_default_for_version(ModelVersion.V2, device=device, n_jobs=n_jobs,
                                                                  random_state=seed,
                                                                  categorical_features_indices=cat_idx, **other)
            except (ImportError, AttributeError):
                clf = TabPFNClassifier(device=device, n_jobs=n_jobs, random_state=seed,
                                       categorical_features_indices=cat_idx, **other)
            limit = 10_000  # TabPFN v2 is trained for up to 10k samples: subsample larger training sets
        else:
            from tabicl import TabICLClassifier
            clf = TabICLClassifier(device=device, n_jobs=n_jobs, random_state=seed)
            limit = 100_000
        X, y = enc(Xtr), le.transform(ytr)
        info = {"device": device}
        if len(y) > limit:
            from sklearn.model_selection import train_test_split
            X, _, y, _ = train_test_split(X, y, train_size=limit, stratify=y, random_state=seed)
            info["subsampled_to"] = limit
        clf.fit(X, y)
        path = getattr(clf, "model_path", None)  # TabICL downloads its default checkpoint; its name is fixed per version
        if isinstance(path, (str, os.PathLike)):
            info["checkpoint"] = os.path.basename(path)
        return (lambda Z: clf.predict_proba(enc(Z))), [str(c) for c in le.classes_], joblib_size(clf), info
    return run


SYSTEMS = {"automl_v2": run_automl_v2, "autogluon": run_autogluon, "flaml": run_flaml, "auto_ml": run_auto_ml,
           "catboost": _baseline("catboost"), "lightgbm": _baseline("lightgbm"),
           "random_forest": _baseline("random_forest"),
           "h2o": run_h2o, "lightautoml": run_lightautoml, "mljar": run_mljar, "tpot": run_tpot,
           "autosklearn": run_autosklearn, "tabpfn": _foundation("tabpfn"), "tabicl": _foundation("tabicl")}


# ----------------------------------------------------------------------------- scoring
def scores(y_true: pd.Series, proba: np.ndarray, classes: list, all_classes: list) -> dict:
    from sklearn.metrics import accuracy_score, balanced_accuracy_score, log_loss, roc_auc_score
    P = np.zeros((len(y_true), len(all_classes)))
    for j, c in enumerate(classes):
        P[:, all_classes.index(str(c))] = proba[:, j]
    P = np.clip(P, 1e-15, 1)
    P = P / P.sum(1, keepdims=True)
    y = y_true.astype(str).to_numpy()
    pred = np.array(all_classes)[P.argmax(1)]
    out = dict(accuracy=accuracy_score(y, pred), balanced_accuracy=balanced_accuracy_score(y, pred),
               log_loss=log_loss(y, P, labels=all_classes))
    present = [c for c in all_classes if c in set(y)]
    if len(all_classes) == 2:
        out["roc_auc"] = roc_auc_score(y == all_classes[1], P[:, 1])
    elif len(present) > 1:
        idx = [all_classes.index(c) for c in present]
        Pp = P[:, idx] / P[:, idx].sum(1, keepdims=True)
        out["roc_auc"] = roc_auc_score(y, Pp, multi_class="ovr", labels=present)
    return {k: float(v) for k, v in out.items()}


def latency_ms(proba_fn, row: pd.DataFrame, repeats: int = 10, max_seconds: float = 60) -> tuple[float, int]:
    """Median time to predict one row, and how many timed calls it is the median of.

    One warm-up call first, then up to ``repeats`` timed ones, for at most ``max_seconds`` in total. An in-context
    model reads the whole training table for every prediction, so one row can cost as much as the whole test set:
    when the first call takes more than ``max_seconds / 6``, it is the measurement and there is no second call.
    (Eleven calls of such a model once took most of a run's hard limit and turned finished runs into timeouts.)
    """
    start = time.perf_counter()
    proba_fn(row)
    first = time.perf_counter() - start
    if first > max_seconds / 6:
        return first * 1000, 1
    times = []
    while len(times) < repeats and (not times or time.perf_counter() - start < max_seconds):
        t0 = time.perf_counter()
        proba_fn(row)
        times.append((time.perf_counter() - t0) * 1000)
    return float(np.median(times)), len(times)


def result_path(out, system, task, fold, budget) -> Path:
    return Path(out) / f"b{budget}" / system / f"{task}_f{fold}.json"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--system", required=True, choices=sorted(SYSTEMS))
    ap.add_argument("--task", type=int, required=True)
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--budget", type=int, default=300, help="seconds")
    ap.add_argument("--n-jobs", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 8)))
    ap.add_argument("--out", default="results")
    ap.add_argument("--work", default=os.environ.get("TMPDIR", "/tmp"))
    ap.add_argument("--mark-failed", metavar="STATUS", help="only write a failure record (e.g. after a timeout)")
    ap.add_argument("--seconds", type=float, help="with --mark-failed: how long the run lasted before it stopped")
    args = ap.parse_args()
    path = result_path(args.out, args.system, args.task, args.fold, args.budget).resolve()
    if path.exists():
        print("exists:", path)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    rec = dict(system=args.system, task=args.task, fold=args.fold, budget=args.budget, n_jobs=args.n_jobs,
               host=platform.node(), repo=str(REPO), versions=versions())
    if args.mark_failed:
        rec["status"] = args.mark_failed
        if args.seconds is not None:
            rec["seconds_until_stopped"] = args.seconds
        path.write_text(json.dumps(rec, indent=1))
        return
    task, Xtr, ytr, Xte, yte = load_task(args.task, args.fold)
    all_classes = sorted(set(ytr) | set(yte))
    metric = "roc_auc" if len(all_classes) == 2 else "log_loss"
    prior = ytr.value_counts(normalize=True).reindex(all_classes).fillna(0).to_numpy()
    rec.update(dataset=task.get_dataset().name, n_train=len(Xtr), n_test=len(Xte), n_features=Xtr.shape[1],
               n_classes=len(all_classes), metric=metric,
               constant=scores(yte, np.tile(prior, (len(yte), 1)), all_classes, all_classes))
    work = Path(args.work).resolve() / f"{args.system}_{args.task}_{args.fold}_{args.budget}_{os.getpid()}"
    work.mkdir(parents=True, exist_ok=True)
    cwd = os.getcwd()
    os.chdir(work)  # some libraries write scratch files to the working directory
    t0 = time.perf_counter()
    try:
        proba_fn, classes, size, info = SYSTEMS[args.system](Xtr, ytr, args.budget, metric, args.n_jobs,
                                                             args.fold, work)
        rec["fit_seconds"] = time.perf_counter() - t0
        rec["memory_after_fit"] = peak_memory_mb()
        t1 = time.perf_counter()
        proba = np.asarray(proba_fn(Xte), dtype=float)
        rec["predict_seconds"] = time.perf_counter() - t1
        rec.update(status="ok", test=scores(yte, proba, classes, all_classes), size_bytes=int(size), info=info,
                   memory={**peak_memory_mb(), **gpu_memory_mb()})
        # the result is on disk before the single-row timing: if that is cut off by the hard limit, the run still
        # counts as what it is, a finished one (one_run.sh leaves an existing record alone)
        path.write_text(json.dumps(rec, indent=1, default=str))
        rec["latency_ms"], rec["latency_repeats"] = latency_ms(proba_fn, Xte.iloc[[0]])
    except Exception as e:  # noqa: BLE001 - every failure is a result
        rec.update(status="unsupported" if isinstance(e, Unsupported) else "error", fit_seconds=time.perf_counter() - t0, error=f"{type(e).__name__}: {e}"[:2000],
                   traceback=traceback.format_exc()[-4000:])
    finally:
        rec["memory"] = {**peak_memory_mb(), **gpu_memory_mb()}
        os.chdir(cwd)
        shutil.rmtree(work, ignore_errors=True)
    path.write_text(json.dumps(rec, indent=1, default=str))
    print(json.dumps({k: rec.get(k) for k in ("system", "dataset", "fold", "status", "test", "fit_seconds")},
                     default=str))


if __name__ == "__main__":
    main()
