"""Runs execute in their own process so the web UI never blocks; progress is appended to ``events.jsonl``.

Protocol for every run:
* the test rows are reserved first, on the raw table: a stratified split of the rows with a target (for a numeric
  target, stratified on quantile bins of it; profiling.reserved_test_rows). The data checks that look at the target
  never see these rows, and a column they propose to drop is only dropped if the same check finds it on the
  training rows of this run (profiling.confirmed_fixes). Then the fixes are applied to both parts, and the search
  (with its own internal cross-validation) only sees the training rows;
* each *arm* (a plan) is trained on the same training rows and scored once on the same test rows;
* test scores carry 95% bootstrap confidence intervals; when a run compares arms, each arm is compared with the
  first one by a paired bootstrap on the same test rows, with Holm correction for multiple comparisons;
* every arm is also compared with simple baselines on the same test rows (random guessing, always the same answer,
  a simple linear model and a small tree; automl_v2.baselines), so its score has a reference point;
* every arm reports the models its search found about as good as its best one, and where they disagree
  (``rashomon``: the engine's rashomon_report, read from the finished search; experiments have none), and what its
  final model is built from (``composition``: the engine's composition(); experiments have none).

Progress events (events.jsonl, served by /api/runs/{id}/events): ``prepared``; per arm (and split) ``arm_start``,
one ``trial`` per finished trial or stacked model, ``arm_searched`` when the search itself is over (its time, why
it stopped, and the test that follows), then ``arm_done`` (or ``arm_failed``); finally ``done`` or ``failed``.

Experiments (``protocol: {"scheme": "repeated_cv", "repeats": R, "folds": K}``) replace the single test split by
R x K stratified cross-validation: every arm is searched and scored on each split, and arms are compared with the
first by the corrected resampled t-test (Nadeau & Bengio, 2003), Holm-corrected. CV splits share training rows,
so the plain paired t-test is overconfident; the correction inflates the variance by n_test / n_train.
Nothing that looks at the target is decided outside a split: a column a leakage check proposed to drop is checked
again on each split's training rows, and dropped for that split only if it gives the target away there. The rows
a single run tests on (the same reserved rows) take no part in an experiment, so the plan it picks can be trained
and tested afterwards on rows that had no say in picking it.
"""
from __future__ import annotations

import json
import multiprocessing as mp
import os
import signal
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

from . import storage
from .profiling import apply_fixes, confirmed_fixes, date_part_names, marked_fixes, owned_columns

N_BOOT = 1000
IMPORTANCE_BATCH_ROWS = 8000  # rows one prediction call gets when columns are shuffled (_importance)
IMPORTANCE_MIN_ROWS = 200     # a slow model's importance is measured on at least this many test rows
_PROCS: dict[str, mp.Process] = {}


def run_dir(run_id: str) -> Path:
    return storage.home() / "runs" / storage.safe_id(run_id)


def start(spec: dict) -> str:
    return start_group([spec])[0]


def _pid_create_time(pid: int) -> float | None:
    try:
        import psutil
        return float(psutil.Process(int(pid)).create_time())
    except Exception:  # noqa: BLE001 - psutil unavailable, process gone, or access denied
        return None


def _is_our_process(st: dict) -> bool:
    """True when the process recorded in ``status.json`` is still the one this run started (not gone, and not a
    later process that reused the PID). Runs without ``pid_started`` (older versions) count as not ours."""
    pid, started = st.get("pid"), st.get("pid_started")
    if not pid or started is None:
        return False
    try:
        import psutil
        proc = psutil.Process(int(pid))
        if proc.status() == psutil.STATUS_ZOMBIE:
            return False
        return abs(proc.create_time() - float(started)) <= 2.0
    except Exception:  # noqa: BLE001
        return False


def _run_age(folder: Path, st: dict) -> float:
    """Seconds since the run was created (or status.json was written, if spec.json has no timestamp)."""
    spec = storage.read_json(folder / "spec.json", {}) or {}
    ts = st.get("started") or spec.get("created")
    if ts is None:
        try:
            ts = (folder / "status.json").stat().st_mtime
        except OSError:
            return 0.0
    return time.time() - float(ts)


def start_group(specs: list[dict]) -> list[str]:
    """Start runs that execute one after another in one process (several targets of one table: one model per
    target, without competing for the CPU). Each run has its own folder, status and results; the specs of a
    group list the group's run ids and targets."""
    ids = []
    for spec in specs:
        run_id = storage.new_id("run")
        (storage.home() / "runs" / run_id).mkdir(parents=True)
        ids.append(run_id)
    for run_id, spec in zip(ids, specs):
        folder = storage.home() / "runs" / run_id
        spec = dict(spec, id=run_id, created=time.time())
        if len(ids) > 1:
            spec.update(group=ids, group_targets=[s["target"] for s in specs])
        storage.write_json(folder / "spec.json", spec)
        storage.write_json(folder / "status.json", dict(state="queued"))
    folders = [str(storage.home() / "runs" / r) for r in ids]
    proc = mp.get_context("spawn").Process(target=execute_group, args=(folders, str(storage.home())), daemon=True)
    proc.start()
    pid_started = _pid_create_time(proc.pid)
    for run_id in ids:  # the process waits for its pid in every status.json (_wait_for_pid): one writer at a time
        _PROCS[run_id] = proc
        folder = storage.home() / "runs" / run_id
        storage.write_json(folder / "status.json",
                           dict(storage.read_json(folder / "status.json", {}) or {}, pid=proc.pid, pid_started=pid_started))
    return ids


def _wait_for_pid(folders: list[str], timeout: float = 10.0) -> None:
    """For the run process: start_group() adds this process's pid to every status.json right after starting it.
    Wait for that before touching a status.json, so the two never update one at the same time (the server's
    update could put a run that had just started back to "queued")."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        if all("pid" in (storage.read_json(Path(f) / "status.json", {}) or {}) for f in folders):
            return
        time.sleep(0.01)


def execute_group(folders: list[str], home: str) -> None:
    _wait_for_pid(folders)
    for folder in folders:
        if (storage.read_json(Path(folder) / "status.json", {}) or {}).get("state") == "queued":  # not cancelled
            execute(folder, home)


# ----------------------------------------------------------------------------- pause and resume
# Pausing freezes the run process and its workers (psutil: SIGSTOP on Linux/macOS, NtSuspendProcess on Windows),
# so a paused run uses no CPU. pause.json ({"paused_total": s, "paused_since": t | null}) is written by this
# server only; the run process reads it through run_clock(), so time spent paused does not count towards the
# time budget, the trial times or the elapsed time shown in the app and the tray.

def _pause_info(folder: Path) -> dict:
    return storage.read_json(folder / "pause.json", {}) or {}


def _tree(run_id: str) -> list:
    """The run process and its worker processes."""
    import psutil
    proc = _PROCS.get(run_id)
    if proc is not None:
        pid = proc.pid if proc.is_alive() else None
    else:
        st = storage.read_json(run_dir(run_id) / "status.json", {}) or {}
        pid = st.get("pid") if _is_our_process(st) else None
    if not pid:
        return []
    try:
        parent = psutil.Process(int(pid))
        return [parent] + parent.children(recursive=True)
    except psutil.Error:
        return []


def pause(run_id: str) -> dict:
    import psutil
    folder = run_dir(run_id)
    if status(run_id).get("state") != "running":
        raise ValueError("Only a running search can be paused.")
    tree = _tree(run_id)
    if not tree:
        raise ValueError("The run process is not running.")
    info = _pause_info(folder)
    storage.write_json(folder / "pause.json", dict(paused_total=float(info.get("paused_total") or 0.0),
                                                   paused_since=time.time()))
    tree[0].suspend()  # the run process first, so it cannot start new workers meanwhile
    # each process once: Windows counts suspensions, so one suspended twice would sleep on after one resume
    for p in dict.fromkeys(tree[1:] + _tree(run_id)[1:]):
        try:
            p.suspend()
        except psutil.Error:
            pass
    _emit(folder, "paused")
    return status(run_id)


def resume(run_id: str) -> dict:
    folder = run_dir(run_id)
    info = _pause_info(folder)
    if not info.get("paused_since"):
        raise ValueError("The search is not paused.")
    total = float(info.get("paused_total") or 0.0) + time.time() - float(info["paused_since"])
    storage.write_json(folder / "pause.json", dict(paused_total=total, paused_since=None))
    _emit(folder, "resumed", paused_total=round(total, 2))  # while the run process is still frozen: one writer
    _resume_tree(run_id)
    return status(run_id)


def _resume_tree(run_id: str) -> None:
    import psutil
    for p in reversed(_tree(run_id)):
        try:
            p.resume()
        except psutil.Error:
            pass


def run_clock(folder: Path):
    """For the run process: seconds that stand still while the run is paused (see pause.json)."""
    cache = dict(at=-1.0, total=0.0, since=None)
    path = folder / "pause.json"

    def now() -> float:
        t = time.time()
        if t - cache["at"] > 0.5:
            info = storage.read_json(path, {}) or {}
            cache.update(at=t, total=float(info.get("paused_total") or 0.0), since=info.get("paused_since"))
        return t - cache["total"] - (t - float(cache["since"]) if cache["since"] else 0.0)
    return now


def cancel(run_id: str) -> None:
    """Cancel a run. The runs of a group share one process, which can only be stopped as a whole: cancelling the
    run it is working on (running or paused) stops the process and with it the runs still waiting; cancelling a
    run that waits only takes it off the list, and the process (frozen or not) goes on with the others."""
    folder = run_dir(run_id)
    status = storage.read_json(folder / "status.json", {}) or {}
    if status.get("state") not in ("queued", "running"):
        return  # it ended before the click arrived: its results stay
    group = (storage.read_json(folder / "spec.json", {}) or {}).get("group", [run_id])
    others = [r for r in group if r != run_id
              and (storage.read_json(run_dir(r) / "status.json", {}) or {}).get("state") in ("queued", "running")]
    if others and status.get("state") != "running":
        storage.write_json(folder / "status.json", dict(status, state="cancelled", finished=time.time()))
        _emit(folder, "cancelled")
        return
    for r in group:
        if _pause_info(run_dir(r)).get("paused_since"):
            resume(r)  # a frozen process does not act on SIGTERM until it runs again
    workers = _tree(run_id)[1:]  # they do not end with the run process
    proc = _PROCS.get(run_id)
    if proc is not None and proc.is_alive():
        proc.terminate()
    elif proc is None and status.get("state") in ("queued", "running") and _is_our_process(status):
        try:
            os.kill(int(status["pid"]), signal.SIGTERM)
        except OSError:
            pass
    for w in workers:
        try:
            w.kill()
        except Exception:  # noqa: BLE001 - already gone
            pass
    if (storage.read_json(folder / "status.json", {}) or {}).get("state") != "done":  # finished meanwhile
        storage.write_json(folder / "status.json", dict(status, state="cancelled", finished=time.time()))
        _emit(folder, "cancelled")
    for other in others:  # the rest of the group ran in the same process
        f = run_dir(other)
        st = storage.read_json(f / "status.json", {}) or {}
        storage.write_json(f / "status.json", dict(st, state="cancelled", finished=time.time()))
        _emit(f, "cancelled")


def status(run_id: str) -> dict:
    folder = run_dir(run_id)
    st = storage.read_json(folder / "status.json", {}) or {}
    proc = _PROCS.get(run_id)
    if st.get("state") == "running" and proc is not None and not proc.is_alive() and proc.exitcode not in (0, None):
        st = dict(st, state="failed", error=f"the run process stopped (exit code {proc.exitcode})")
        storage.write_json(folder / "status.json", st)
    elif st.get("state") == "queued" and proc is not None and not proc.is_alive():  # its group ended before it
        st = dict(st, state="failed", error="the run never started: the process of its group stopped")
        storage.write_json(folder / "status.json", st)
    elif proc is None and st.get("state") in ("queued", "running"):
        # Run left over from an earlier studio session (or crashed before pid was written): fail it once verified gone.
        stale = (not _is_our_process(st)) if st.get("pid") else (_run_age(folder, st) > 60)
        if stale:
            st = dict(st, state="failed", finished=time.time(),
                      error="the studio was closed while this run was going")
            storage.write_json(folder / "status.json", st)
    info = _pause_info(folder)
    if info:
        st = dict(st, paused_total=float(info.get("paused_total") or 0.0))
        if info.get("paused_since") and st.get("state") == "running":
            st = dict(st, state="paused", paused_since=info["paused_since"])
    return st


def list_runs() -> list[dict]:
    out = []
    for p in (storage.home() / "runs").iterdir():
        spec = storage.read_json(p / "spec.json")
        if spec:
            res = storage.read_json(p / "result.json") or {}
            out.append(dict(id=spec["id"], created=spec["created"], dataset=spec.get("dataset_name"),
                            target=spec.get("target"), arms=[a.get("title") for a in spec.get("arms", [])],
                            state=status(p.name).get("state"),
                            best=res.get("best_summary")))
    return sorted(out, key=lambda r: -r["created"])


def active_runs() -> list[dict]:
    """Runs this server started that are still queued or running, oldest first (for the tray icon).

    ``budget`` is the planned search time in seconds: the arms' time budgets, times the number of splits in an
    experiment. Fitting the final models and scoring them add a little on top."""
    out = []
    for run_id, proc in list(_PROCS.items()):
        if not proc.is_alive():
            continue
        folder = run_dir(run_id)
        st = status(run_id)
        if st.get("state") not in ("queued", "running", "paused"):
            continue
        spec = storage.read_json(folder / "spec.json", {}) or {}
        proto = spec.get("protocol") or {}
        splits = int(proto.get("repeats", 1)) * int(proto.get("folds", 1)) if proto.get("scheme") == "repeated_cv" else 1
        budget = sum(float(a.get("time_budget") or 0) for a in spec.get("arms", [])) * splits
        out.append(dict(id=run_id, dataset=spec.get("dataset_name"), target=spec.get("target"), state=st["state"],
                        started=st.get("started") or spec.get("created"), budget=budget,
                        paused=float(st.get("paused_total") or 0.0)
                        + (time.time() - float(st["paused_since"]) if st.get("paused_since") else 0.0)))
    return sorted(out, key=lambda r: r["started"] or 0)


def cancel_all() -> int:
    """Cancel every run this server started that is still going (Quit from the tray). Returns how many."""
    runs = active_runs()
    workers = []  # parallel trials run in worker processes of the run process: stop them too
    try:
        import psutil
        for r in runs:
            try:
                workers += psutil.Process(_PROCS[r["id"]].pid).children(recursive=True)
            except psutil.Error:
                pass
    except ImportError:
        pass
    for r in runs:
        cancel(r["id"])
    for r in runs:
        proc = _PROCS.get(r["id"])
        if proc is not None:
            proc.join(timeout=5)
            if proc.is_alive():
                proc.kill()
    for w in workers:
        try:
            w.kill()
        except Exception:  # noqa: BLE001 - already gone
            pass
    return len(runs)


def read_events_at(run_id: str, offset: int = 0) -> list[tuple[int, dict]]:
    """The events from byte ``offset`` of the run's event log on, each with the position just after it: reading
    from there continues exactly after that event (these positions are the ids of the event stream)."""
    path = run_dir(run_id) / "events.jsonl"
    if not path.exists():
        return []
    pos = max(0, offset - 1)
    with open(path, "rb") as f:
        f.seek(pos)
        data = f.read()
    if offset > 0:  # start after a line end; a position inside a line (not one of ours) moves on to the next line
        start = data.find(b"\n") + 1
        if not start:
            return []
        pos, data = pos + start, data[start:]
    out = []
    for line in data.split(b"\n")[:-1]:  # only complete lines: the last piece is still being written
        pos += len(line) + 1
        if line.strip():
            out.append((pos, json.loads(line)))
    return out


def read_events(run_id: str, offset: int = 0) -> tuple[list[dict], int]:
    found = read_events_at(run_id, offset)
    return [e for _, e in found], found[-1][0] if found else offset


def _emit(folder: Path, kind: str, **data) -> None:
    with open(folder / "events.jsonl", "a", encoding="utf-8") as f:
        line = json.loads(json.dumps(dict(type=kind, t=time.time(), **data), default=str))
        f.write(json.dumps(storage._finite(line)) + "\n")  # the browser's JSON.parse refuses NaN


# ----------------------------------------------------------------------------- scoring helpers
def _display(metric: str, value: float) -> float:
    from automl_v2.search import LOWER_IS_BETTER
    return -value if metric in LOWER_IS_BETTER else value  # scores are greater-is-better inside the search


def _higher_is_better(metric: str) -> bool:
    from automl_v2.search import LOWER_IS_BETTER
    return metric not in LOWER_IS_BETTER


def _model(task: str, plan: dict, **kw):
    """The AutoML estimator for a plan: AutoMLRegressor for a numeric target, else AutoMLClassifier."""
    from automl_v2 import AutoMLClassifier, AutoMLRegressor
    common = dict(time_budget=plan["time_budget"], metric=plan["metric"], models=plan.get("models"),
                  max_model_bytes=plan.get("max_model_bytes"), max_predict_ms=plan.get("max_predict_ms"),
                  warm_start=plan.get("warm_start") or [], **kw)
    if task == "regression":
        return AutoMLRegressor(**common)
    return AutoMLClassifier(imbalance=plan.get("imbalance"), **common)


def _boot_ci(fn, n: int, rng) -> tuple[float | None, float | None]:
    vals = []
    for _ in range(N_BOOT):
        idx = rng.integers(0, n, n)
        try:
            v = fn(idx)
        except ValueError:  # a resample without every class
            continue
        if np.isfinite(v):  # ROC AUC of a resample with one class is NaN, not an error
            vals.append(v)
    if len(vals) < N_BOOT // 2:  # too few rows of some class for an interval
        return None, None
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def _choose_threshold(clf, ytr) -> str | None:
    """Binary models optimised for a probability metric predict labels at 0.5, which on imbalanced data can
    mean never predicting the rare outcome. Like H2O, pick the threshold that maximises F1 on the search's
    out-of-fold predictions (never the test rows); it is saved with the model and used by predict()."""
    from sklearn.metrics import f1_score
    from automl_v2.search import PROBA_METRICS, best_threshold
    # Label metrics (accuracy, F1, ...) are the user's choice of trade-off: the search already tunes the
    # threshold for those that need it, and accuracy is maximised at 0.5. Only probability metrics get one here.
    if clf.metric not in PROBA_METRICS:
        return None
    if len(clf.classes_) != 2 or clf.threshold_ is not None or not getattr(clf, "ensemble_", None):
        return None
    if any(r.oof is None for _, r in clf.ensemble_):
        return None
    oof = sum(w * r.oof for w, r in clf.ensemble_)[:, 1]
    y = clf.label_encoder_.transform(ytr)
    t = best_threshold(y, oof, lambda g: f1_score(y, (oof >= g).astype(int), zero_division=0))
    clf.threshold_ = clf.predictor_.threshold_ = t
    from automl_v2.search import serialized_bytes
    size = serialized_bytes(clf.predictor_)  # the saved file now carries the threshold: a few bytes more
    limit = getattr(clf, "max_model_bytes", None)
    if limit is not None and size > limit:  # the search leaves room for it; if not, the size limit comes first
        clf.threshold_ = clf.predictor_.threshold_ = None
        return "not set: with it the saved model would be larger than the size limit"
    clf.final_size_bytes_ = size
    return f"chosen to maximise F1 for “{clf.classes_[1]}” on the search's validation predictions"


def _evaluate_regression(clf, Xte, yte, metric, rng):
    """Test scores of predicted numbers, a bootstrap interval of the chosen metric, and what the results page
    plots: predicted against actual values and the size of the errors."""
    from automl_v2.search import REGRESSION_METRICS, score_regression
    pred = np.asarray(clf.predict(Xte), dtype=float)
    metrics = {m: _display(m, score_regression(m, yte, pred)) for m in [metric] + sorted(REGRESSION_METRICS - {metric})}
    lo, hi = _boot_ci(lambda idx: _display(metric, score_regression(metric, yte[idx], pred[idx])), len(yte), rng)
    err = np.abs(pred - yte)
    shown = rng.choice(len(yte), size=min(800, len(yte)), replace=False)
    fit = dict(actual=[float(v) for v in yte[shown]], predicted=[float(v) for v in pred[shown]],
               errors=dict(median=float(np.median(err)), p90=float(np.percentile(err, 90)), max=float(err.max()),
                           bias=float(np.mean(pred - yte))))
    return pred.reshape(-1, 1), metrics, (lo, hi), fit


def rashomon(clf, table_rows, y_train) -> dict | None:
    """The models about as good as the best one (``rashomon_report`` of the finished search), for the results page.

    The report gives rows as positions in the training rows the search saw. ``table_rows[i]`` is the position in
    the uploaded table of training row ``i``: each listed row gets its number in the table (``table_row``, 1 = the
    first data row) and its actual value (``actual``). None when the report cannot be made; the results stand
    without it."""
    try:
        rep = clf.rashomon_report()
        y = np.asarray(y_train)
        for t in rep["tolerances"]:
            for r in (t["disagreement"] or {}).get("rows", []):
                r["table_row"] = int(table_rows[r["row"]]) + 1
                v = y[r["row"]]
                r["actual"] = float(v) if clf.task == "regression" else str(v)
        return rep
    except Exception:  # noqa: BLE001 - a report is extra information, never a reason to fail the run
        return None


def composition(clf) -> dict | None:
    """What the final model is built from (the engine's ``composition``), for the results page; None when it cannot
    be made. Read-only."""
    try:
        return clf.composition()
    except Exception:  # noqa: BLE001 - extra information, never a reason to fail the run
        return None


def _searched(folder: Path, clf, elapsed: float, **where) -> None:
    """The search of an arm is over: how long it took and why it stopped, before the model is tested."""
    _emit(folder, "arm_searched", elapsed=round(elapsed, 2), n_trials=len(clf.records_),
          n_stacked=len(getattr(clf, "stack_records_", [])), reason=getattr(clf, "stop_reason_", "time"), **where)


def _model_classes(clf, classes):
    """The classes the model learnt (those of its training rows), or None when they are the run's ``classes`` and
    its columns need no alignment (always for regression, where ``classes`` is None)."""
    if classes is None:
        return None
    own = [str(c) for c in clf.classes_]
    return None if own == list(classes) else own


def _aligned(matrix, own, classes, thr, metric):
    """A model's prediction matrix and threshold as the scoring functions need them for ``metric``.

    A model has one column per class of its training rows; the encoded test labels index the run's full class
    list. When a class is missing from the training rows (``own``, see ``_model_classes``) the columns are placed
    by class label, with zeros for the classes the model never saw. A decision threshold belongs to a two-class
    model, so over a longer class list the matrix then holds the model's decisions for the label metrics."""
    if own is None:
        return matrix, thr
    from automl_v2.search import PROBA_METRICS
    cols = np.asarray([list(classes).index(c) for c in own])
    out = np.zeros((len(matrix), len(classes)))
    if thr is not None and metric not in PROBA_METRICS:
        out[np.arange(len(matrix)), cols[(matrix[:, 1] >= thr).astype(int)]] = 1.0
    else:
        out[:, cols] = matrix
    return out, None


def _evaluate(clf, Xte, yte_enc, metric, rng, classes=None, also=()):
    """``classes``: the run's class list, which ``yte_enc`` indexes (default: the model's own). ``also``: more metrics
    to report, such as the one the run ranks its plans by. Returns the model's
    own probability matrix; score it through ``_aligned``."""
    from sklearn.metrics import confusion_matrix
    from automl_v2.search import score_proba
    proba = clf.predict_proba(Xte)
    thr = clf.threshold_
    own = _model_classes(clf, classes)
    n_classes = proba.shape[1] if own is None else len(classes)
    names = ["accuracy", "balanced_accuracy", "roc_auc", "log_loss", "f1_macro"] + (["f1", "mcc"] if n_classes == 2 else [])
    metrics = {}
    for m in dict.fromkeys([metric, *also] + names):
        try:
            p, t = _aligned(proba, own, classes, thr if m not in ("roc_auc", "log_loss") else None, m)
            v = _display(m, score_proba(m, yte_enc, p, t))
            metrics[m] = v if np.isfinite(v) else None
        except ValueError:
            metrics[m] = None
    p, t = _aligned(proba, own, classes, thr, metric)
    lo, hi = _boot_ci(lambda idx: _display(metric, score_proba(metric, yte_enc[idx], p[idx], t)), len(yte_enc), rng)
    p, t = _aligned(proba, own, classes, thr, "accuracy")  # the labels predict() gives
    pred = (p[:, 1] >= t).astype(int) if t is not None else p.argmax(1)
    cm = confusion_matrix(yte_enc, pred, labels=list(range(n_classes))).tolist()
    return proba, metrics, (lo, hi), cm


def _importance(clf, Xte, yte_enc, metric, seed, max_rows=1000, max_features=100, classes=None, max_seconds=60.0):
    """Permutation importance on the test rows: how much the score drops when a column's values are shuffled.

    Every column is shuffled in up to three rounds; ``std`` is the spread between the rounds (None after one round).
    A large final model predicts slowly, and this must not take longer than the search did, so it aims at
    ``max_seconds``: the shuffled copies of several columns go through the model in one call, a round that would
    not fit (judged by its first call) uses fewer rows, at least ``IMPORTANCE_MIN_ROWS``, and a further round starts
    only if the time left is enough for it. Under the row minimum it can take longer than ``max_seconds``.
    """
    from automl_v2.search import score_matrix
    if Xte.shape[1] > max_features:
        return None
    rng = np.random.default_rng(seed)
    X = Xte.iloc[:max_rows].reset_index(drop=True)
    y = yte_enc[:max_rows]
    thr = getattr(clf, "threshold_", None) if metric not in ("roc_auc", "log_loss") else None
    own = _model_classes(clf, classes)
    cols = list(X.columns)
    start = time.perf_counter()

    def score(matrix, labels):
        return score_matrix(metric, labels, *_aligned(matrix, own, classes, thr, metric))

    def shuffled(part, n):  # the predictions for the first n rows with each column of ``part`` shuffled: one call
        copies = []
        for c in part:
            Xp = X.iloc[:n].copy()
            Xp[c] = Xp[c].sample(frac=1.0, random_state=int(rng.integers(1 << 30))).to_numpy()
            copies.append(Xp)
        return clf.predict_matrix(pd.concat(copies, ignore_index=True))

    full = clf.predict_matrix(X)
    n = n_first = len(X)
    per_call = max(1, IMPORTANCE_BATCH_ROWS // n)
    t = time.perf_counter()
    first = shuffled(cols[:per_call], n)  # the first call tells how long the rest of the round takes
    rest = (time.perf_counter() - t) * (len(cols) - per_call) / per_call
    left = max_seconds - (time.perf_counter() - start)
    if rest > left and n > IMPORTANCE_MIN_ROWS:  # too slow: fewer rows (of the first call, the first ones count)
        n = max(IMPORTANCE_MIN_ROWS, int(n * max(left, 0.0) / rest))
    y = y[:n]
    try:
        base = score(full[:n], y)
    except ValueError:
        return None
    drops = {c: [] for c in cols}

    def add(part, matrix, block):  # ``matrix``: one block of rows per column of ``part``
        for j, c in enumerate(part):
            try:
                drops[c].append(base - score(matrix[j * block:j * block + n], y))
            except ValueError:
                pass

    add(cols[:per_call], first, n_first)
    done, per_call = per_call, max(1, IMPORTANCE_BATCH_ROWS // n)
    round_seconds = 0.0
    for r in range(3):
        if r and time.perf_counter() - start + round_seconds > max_seconds:
            break
        for i in range(done, len(cols), per_call):
            add(cols[i:i + per_call], shuffled(cols[i:i + per_call], n), n)
        done = 0
        round_seconds = (time.perf_counter() - start) / (r + 1)
    out = [dict(feature=str(c), importance=float(np.mean(d)), std=float(np.std(d)) if len(d) > 1 else None)
           for c, d in drops.items() if d]
    return sorted(out, key=lambda d: -d["importance"])[:20]


def _compare(arms_out, yte_enc, metric, rng):
    """Paired bootstrap of (arm k - arm 0) on the same test rows; Holm-corrected two-sided p-values."""
    from automl_v2.search import score_matrix as score_proba
    base = arms_out[0]
    rows = []
    n = len(yte_enc)
    for k, arm in enumerate(arms_out[1:], start=1):
        diffs = []
        for _ in range(N_BOOT):
            idx = rng.integers(0, n, n)
            try:
                d = (_display(metric, score_proba(metric, yte_enc[idx], arm["_proba"][idx], arm["_thr"]))
                     - _display(metric, score_proba(metric, yte_enc[idx], base["_proba"][idx], base["_thr"])))
            except ValueError:
                continue
            if np.isfinite(d):  # an undefined score is no difference: NaN counted as "never 0" gave p = 0
                diffs.append(d)
        diffs = np.asarray(diffs)
        tested = len(diffs) >= N_BOOT // 2  # as in _boot_ci: with fewer there is nothing to conclude from
        p = float(min(1.0, 2 * min((diffs <= 0).mean(), (diffs >= 0).mean()))) if tested else 1.0
        a, b = arm["metrics"].get(metric), base["metrics"].get(metric)
        rows.append(dict(arm=k, versus=0, difference=None if a is None or b is None else float(a - b),
                         ci=[float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))] if tested else None,
                         p_value=p))
    order = sorted(range(len(rows)), key=lambda i: rows[i]["p_value"])  # Holm step-down
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, rows[i]["p_value"] * (len(rows) - rank)))
        rows[i]["p_holm"] = running
    better_is_higher = _higher_is_better(metric)
    for r in rows:
        r["significant"] = bool(r["difference"] is not None and r["p_holm"] < 0.05)
        r["better"] = (r["difference"] > 0) == better_is_higher if r["significant"] else None
    return rows


def corrected_ttest(diffs, n_train: int, n_test: int) -> tuple[float, float, tuple[float, float]]:
    """Corrected resampled t-test (Nadeau & Bengio 2003) for paired per-split differences.

    Returns (mean difference, two-sided p-value, 95% interval of the mean difference).
    """
    from scipy import stats
    d = np.asarray(diffs, dtype=float)
    n = len(d)
    mean = float(d.mean())
    var = float(d.var(ddof=1)) if n > 1 else 0.0
    se = np.sqrt((1 / n + n_test / n_train) * var)
    if se == 0:
        return mean, (1.0 if mean == 0 else 0.0), (mean, mean)
    t = mean / se
    p = float(2 * stats.t.sf(abs(t), df=n - 1))
    half = float(stats.t.ppf(0.975, df=n - 1) * se)
    return mean, p, (mean - half, mean + half)


def _holm(rows):
    order = sorted(range(len(rows)), key=lambda i: rows[i]["p_value"])
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, rows[i]["p_value"] * (len(rows) - rank)))
        rows[i]["p_holm"] = running


def summarise_experiment(plans, scores, prior, metric, n_train, n_test):
    """Per-arm summaries, comparisons with arm 0 and the best arm from the per-split scores.

    ``scores[a][s]`` is arm a's score on split s (None when it failed); ``prior[s]`` is the class-frequency
    predictor's score on split s (the training mean for regression). Scores are in display units, so for log
    loss, RMSE and MAE lower is better.
    """
    arms = []
    for a_i, plan in enumerate(plans):
        v = np.asarray([x for x in scores[a_i] if x is not None], dtype=float)
        if len(v):
            mean, _, ci = corrected_ttest(v, n_train, n_test)  # interval of the mean score itself
            if len(v) < 2:  # one score says nothing about how much scores vary
                ci = (None, None)
        else:
            mean, ci = None, (None, None)
        filled = [x if x is not None else p for x, p in zip(scores[a_i], prior)]
        filled = [x for x in filled if x is not None]
        arms.append(dict(title=plan.get("title"), plan=plan, metric=metric, mean=mean, ci=list(ci),
                         std=float(v.std(ddof=1)) if len(v) > 1 else 0.0, scores=scores[a_i],
                         failures=sum(x is None for x in scores[a_i]),
                         mean_with_failures=float(np.mean(filled)) if filled else None))
    higher = _higher_is_better(metric)
    comparisons = []
    for a_i in range(1, len(arms)):
        pairs = [(a, b) for a, b in zip(scores[a_i], scores[0]) if a is not None and b is not None]
        if len(pairs) < 2:  # not enough splits where both plans produced a model
            comparisons.append(dict(arm=a_i, versus=0, difference=None, ci=None, p_value=None, wins=0, losses=0,
                                    n_pairs=len(pairs)))
            continue
        d = np.asarray([a - b for a, b in pairs])
        mean, p, ci = corrected_ttest(d, n_train, n_test)
        better = d > 0 if higher else d < 0  # log loss: lower is better
        worse = d < 0 if higher else d > 0
        comparisons.append(dict(arm=a_i, versus=0, difference=mean, ci=list(ci), p_value=p,
                                wins=int(better.sum()), losses=int(worse.sum()), n_pairs=len(pairs)))
    tested = [c for c in comparisons if c["p_value"] is not None]
    _holm(tested)
    for c in comparisons:
        c.setdefault("p_holm", None)
        c["significant"] = bool(c["p_holm"] is not None and c["p_holm"] < 0.05)
        c["better"] = ((c["difference"] > 0) == higher) if c["significant"] else None
    if all(a["mean"] is None for a in arms):
        raise RuntimeError("every plan failed on every split; see the run log")
    # Rank on every split, a failed one scored as the class-frequency predictor (as in benchmarks/aggregate.py):
    # a plan that failed most splits must not win on the mean of the few it finished. A plan that finished none
    # has no model at all: it cannot win, even where the class-frequency predictor beats the working plans.
    best = max((i for i in range(len(arms)) if arms[i]["mean"] is not None and arms[i]["mean_with_failures"] is not None),
               key=lambda i: arms[i]["mean_with_failures"] * (1 if higher else -1))
    return arms, comparisons, best


def plan_options(plan: dict, steps: list) -> dict:
    """AutoMLClassifier keyword arguments for a plan's text settings and the run's AI category steps."""
    text = plan.get("text") or {}
    method = text.get("method", "tfidf")
    return dict(text_features=None if method == "none" else "auto",
                text_method="embedding" if method == "embedding" else "tfidf",
                text_embedder=text.get("embedder") if method == "embedding" else None,
                feature_steps=steps if text.get("categories", True) else [])


def category_steps(fixes: list[dict], X) -> list:
    from . import text_categories
    return [text_categories.load(fx["model_id"]) for fx in fixes or []
            if fx.get("action") == "text_categories" and fx.get("column") in X.columns and fx.get("model_id")]


def _split_columns(raw, spec: dict, fixes: list[dict], X, splits) -> tuple[list[list], list[str]]:
    """For every split the columns of ``X`` its models get, and what to tell about it.

    ``X`` holds every column a marked fix (profiling.tag_fixes) would drop. Each split repeats those checks on its
    own training rows and drops what they find there, with everything made of such a column."""
    target, task = spec["target"], spec.get("task", "classification")
    marked = marked_fixes(fixes, raw, target)
    owned = {c: owned_columns(raw, target, task, fixes, c) & set(X.columns)
             for c in dict.fromkeys(fx["column"] for fx in marked)}
    owned = {c: cols for c, cols in owned.items() if cols}
    rows = X.index.to_numpy()
    columns, drops = [], {c: 0 for c in owned}
    for _, tr, _ in splits:
        train = np.zeros(len(raw), dtype=bool)
        train[rows[tr]] = True
        kept = confirmed_fixes(raw, target, task, marked, train)[1] if owned else []
        gone = set()
        for c in owned:
            if c not in kept:
                gone |= owned[c]
                drops[c] += 1
        columns.append([c for c in X.columns if c not in gone])
    log = []
    for c, n in drops.items():
        if n == len(splits):
            log.append(f"Dropped “{c}” (it gives the target away on the training rows of every split)")
        elif n:
            log.append(f"Dropped “{c}” on {n} of {len(splits)} splits: those where it gives the target away on the "
                       "training rows")
        else:
            log.append(f"Kept “{c}”: it does not give the target away on the training rows of any split")
    return columns, log


def _defined(score: float) -> float:
    """``score``, or an error when it is NaN (ROC AUC of test rows that hold one class): one NaN among the splits
    would make every mean, interval and comparison NaN."""
    if not np.isfinite(score):
        raise ValueError("the metric is undefined on this split's test rows (do they hold every class?)")
    return score


def _experiment(folder: Path, spec: dict, raw, fixes: list[dict], X, y, log, seed: int, n_jobs: int, st: dict) -> None:
    from sklearn.model_selection import StratifiedKFold
    from sklearn.preprocessing import LabelEncoder
    from automl_v2.search import regression_folds, score_matrix
    proto = spec["protocol"]
    repeats, k = int(proto.get("repeats", 3)), int(proto.get("folds", 5))
    task = spec.get("task", "classification")
    regression = task == "regression"
    if regression:
        enc, yy = None, y.to_numpy(dtype=float)
        splits = [(r, tr, te) for r in range(repeats) for tr, te in regression_folds(X, yy, k, seed + r)]
    else:
        enc = LabelEncoder().fit(y)
        yy = enc.transform(y)
        splits = [(r, tr, te) for r in range(repeats)
                  for tr, te in StratifiedKFold(k, shuffle=True, random_state=seed + r).split(X, yy)]
    clock = run_clock(folder)
    classes = None if regression else [str(c) for c in enc.classes_]
    columns, decided = _split_columns(raw, spec, fixes, X, splits)
    log = log + decided
    _emit(folder, "prepared", log=log, n_rows=len(X), n_features=max(len(c) for c in columns), n_splits=len(splits),
          classes=classes or [], task=task, experiment=True)
    metric = spec["arms"][0]["metric"]
    all_steps = category_steps(fixes, X)
    scores = [[] for _ in spec["arms"]]
    prior = []  # per split: the score of predicting the training class frequencies or mean (a failed plan's worth)
    for s_i, (r, tr, te) in enumerate(splits):
        cols = columns[s_i]
        Xtr, Xte = X.iloc[tr][cols].reset_index(drop=True), X.iloc[te][cols].reset_index(drop=True)
        steps = all_steps if len(cols) == X.shape[1] else category_steps(fixes, Xtr)
        base = np.full((len(te), 1), yy[tr].mean()) if regression else \
            np.tile(np.bincount(yy[tr], minlength=len(enc.classes_)) / len(tr), (len(te), 1))
        try:
            prior.append(_defined(_display(metric, score_matrix(metric, yy[te], base, None))))
        except ValueError:
            prior.append(None)
        for a_i, plan in enumerate(spec["arms"]):
            _emit(folder, "arm_start", arm=a_i, split=s_i, n_splits=len(splits), title=plan.get("title"),
                  time_budget=plan["time_budget"])
            t0 = clock()

            def on_trial(rec, a_i=a_i, s_i=s_i, t0=t0, plan=plan):
                _emit(folder, "trial", arm=a_i, split=s_i, number=rec.number, model=rec.model,
                      score=_display(plan["metric"], rec.score), fit_seconds=round(rec.fit_seconds, 3),
                      feasible=bool(rec.feasible), source=rec.source, elapsed=round(clock() - t0, 2))
            try:
                clf = _model(task, dict(plan, metric=metric), n_jobs=n_jobs, random_state=seed + s_i,
                             callback=on_trial, clock=clock, **plan_options(plan, steps))
                clf.fit(Xtr, y.iloc[tr].reset_index(drop=True))
                _searched(folder, clf, clock() - t0, arm=a_i, split=s_i)
                thr = clf.threshold_ if metric not in ("roc_auc", "log_loss") else None
                # a class with fewer rows than folds is missing from some training parts: align by class label
                value = _defined(_display(metric, score_matrix(metric, yy[te], *_aligned(
                    clf.predict_matrix(Xte), _model_classes(clf, classes), classes, thr, metric))))
            except Exception as e:  # noqa: BLE001 - a plan failing on one split is a result, not a crash
                scores[a_i].append(None)
                _emit(folder, "arm_failed", arm=a_i, split=s_i, error=f"{type(e).__name__}: {e}"[:300])
                continue
            scores[a_i].append(value)
            _emit(folder, "arm_done", arm=a_i, split=s_i, metric=metric, score=value, n_trials=len(clf.records_))
    n_test = len(X) / k
    n_train = len(X) - n_test
    arms, comparisons, best = summarise_experiment(spec["arms"], scores, prior, metric, n_train, n_test)
    result = dict(kind="experiment", task=task, arms=arms, comparisons=comparisons, prep_log=log, n_rows=len(X),
                  protocol=dict(scheme="repeated_cv", repeats=repeats, folds=k, n_splits=len(splits),
                                test="corrected resampled t-test (Nadeau & Bengio 2003), Holm-corrected"),
                  best_arm=best, best_summary=dict(metric=metric, score=arms[best]["mean"]))
    storage.write_json(folder / "result.json", result)
    storage.write_json(folder / "status.json", dict(st, state="done", finished=time.time()))
    _emit(folder, "done")


# ----------------------------------------------------------------------------- the worker
def execute(folder: str, home: str) -> None:
    os.environ["AUTOML_STUDIO_HOME"] = home
    folder = Path(folder)
    spec = storage.read_json(folder / "spec.json")
    st = dict(storage.read_json(folder / "status.json", {}) or {}, state="running", started=time.time(), pid=os.getpid())
    st.setdefault("pid_started", _pid_create_time(os.getpid()))
    storage.write_json(folder / "status.json", st)
    try:
        from sklearn.preprocessing import LabelEncoder
        from .profiling import DEFAULT_SEED, DEFAULT_TEST_SIZE, reserved_test_rows

        seed = int(spec.get("seed", DEFAULT_SEED))
        target = spec["target"]
        task = spec.get("task", "classification")  # runs saved before regression existed are classifications
        regression = task == "regression"
        others = spec.get("other_targets")  # the other targets of a group are never inputs
        if others is None:  # runs saved before the field existed
            others = [t for t in spec.get("group_targets") or [] if t != target]
        raw = storage.load_dataset(spec["dataset_id"]).reset_index(drop=True)
        # the other targets are dropped whatever the fixes say: a fix of one of them is no decision to take here
        fixes = [fx for fx in spec.get("fixes") or [] if fx.get("column") not in (others or [])]
        experiment = (spec.get("protocol") or {}).get("scheme") == "repeated_cv"
        # The test rows are decided on the raw table, before any fix: the rows the data checks never saw
        # (profiling.reserved_test_rows). Fixes that dropped rows have only filtered both parts.
        test = reserved_test_rows(raw, target, task, float(spec.get("test_size", DEFAULT_TEST_SIZE)), seed)
        if experiment:  # every split decides on its own training rows (_split_columns): nothing marked goes yet
            marked = marked_fixes(fixes, raw, target)
            df, log = apply_fixes(raw, target, [fx for fx in fixes if not any(fx is m for m in marked)], task, others)
            # The rows a single run tests on take no part. The plan an experiment picks is trained and tested in
            # a single run afterwards: its test rows must have had no say in picking the plan.
            aside = test[df.index.to_numpy()]
            df = df[~aside]
            log.append(f"Left out {int(aside.sum())} rows, the ones a single run tests on: the plan that wins here "
                       "can be tested on rows that had no say in choosing it")
        else:
            # A drop a check proposed after looking at the target is decided on the rows this run trains on. With
            # the default split these are the rows the check saw; a run with another seed or test size has others.
            fixes, kept = confirmed_fixes(raw, target, task, fixes, ~test)
            df, log = apply_fixes(raw, target, fixes, task, others)
            log += [f"Kept “{c}”: it does not give the target away on the training rows of this run" for c in kept]
        y = df[target].astype(float) if regression else df[target].astype(str)
        X = df.drop(columns=[target])
        if y.nunique() < 2:
            raise ValueError("the target needs at least two different values")
        n_jobs = int(spec.get("n_jobs") or max(1, (os.cpu_count() or 2) - 1))
        if experiment:
            _experiment(folder, spec, raw, fixes, X, y, log, seed, n_jobs, st)
            return
        order = np.random.default_rng(seed).permutation(len(df))  # neither part keeps the table's row order
        test = test[df.index.to_numpy()][order]
        Xtr, Xte = X.iloc[order[~test]].reset_index(drop=True), X.iloc[order[test]].reset_index(drop=True)
        ytr, yte = y.iloc[order[~test]], y.iloc[order[test]]
        if not len(yte) or ytr.nunique() < 2:
            raise ValueError("after the fixes too few rows are left to train and test on: the training rows need "
                             "at least two different target values and the test rows at least one row")
        enc = None if regression else LabelEncoder().fit(y)
        classes = None if regression else [str(c) for c in enc.classes_]
        yte_enc = yte.to_numpy(dtype=float) if regression else enc.transform(yte)
        _emit(folder, "prepared", log=log, n_train=len(Xtr), n_test=len(Xte), n_features=X.shape[1], task=task,
              classes=classes or [])
        rng = np.random.default_rng(seed)
        clock = run_clock(folder)
        try:  # the reference points every arm is compared with, fitted on the same training rows
            from automl_v2.baselines import baseline_predictions
            baselines = baseline_predictions(Xtr, ytr.to_numpy(dtype=float) if regression else enc.transform(ytr), Xte,
                                             task, classes, seed)
        except Exception:  # noqa: BLE001 - results without baselines are still results
            baselines = []
        plan_metrics = [plan["metric"] for plan in spec["arms"]]
        arms_out, failed = [], []
        for i, plan in enumerate(spec["arms"]):
            _emit(folder, "arm_start", arm=i, title=plan.get("title"), time_budget=plan["time_budget"])
            t0 = clock()

            def on_trial(rec, i=i, t0=t0):
                _emit(folder, "trial", arm=i, number=rec.number, model=rec.model, score=_display(plan["metric"], rec.score),
                      fit_seconds=round(rec.fit_seconds, 3), feasible=bool(rec.feasible), source=rec.source,
                      elapsed=round(clock() - t0, 2))
            try:
                clf = _model(task, plan, n_jobs=n_jobs, random_state=seed, callback=on_trial, clock=clock,
                             **plan_options(plan, category_steps(fixes, X)))
                clf.fit(Xtr, ytr)
                _searched(folder, clf, clock() - t0, arm=i)
                if regression:
                    threshold_note, cm = None, None
                    proba, metrics, ci, fit = _evaluate_regression(clf, Xte, yte_enc, plan["metric"], rng)
                else:
                    threshold_note, fit = _choose_threshold(clf, ytr), None
                    proba, metrics, ci, cm = _evaluate(clf, Xte, yte_enc, plan["metric"], rng, classes, plan_metrics)
                # The model's own columns are those of the classes in its training rows: wherever the test rows are
                # scored, they are placed in the run's class list first (_aligned).
                own = _model_classes(clf, classes)
                model_path = folder / f"model_{len(arms_out)}.joblib"  # by its place in the results
                clf.save(model_path)
                lb = clf.leaderboard_.head(25)
                lb = lb.assign(score=lb.score.map(lambda v: _display(plan["metric"], v)))
                arm = dict(title=plan.get("title"), plan=plan, metric=plan["metric"], metrics=metrics, ci=list(ci),
                           confusion=cm, classes=classes or [], fit=fit,
                           importance=_importance(clf, Xte, yte_enc, plan["metric"], seed, classes=classes,
                                                  max_seconds=max(30.0, plan["time_budget"] / 4)),
                           leaderboard=json.loads(lb.drop(columns=["params"]).assign(
                               params=lb["params"].map(lambda p: json.dumps(p, default=str))).to_json(orient="records")),
                           ensemble=[dict(model=r.model, weight=float(w)) for w, r in clf.ensemble_],
                           size_bytes=int(clf.final_size_bytes_), latency_ms=float(clf.final_latency_ms_),
                           cv_score=_display(plan["metric"], clf.ensemble_oof_score_), n_trials=len(clf.records_),
                           fit_seconds=round(clock() - t0, 1), threshold=clf.threshold_, threshold_note=threshold_note,
                           text_columns=[str(c) for c in clf.text_columns_],
                           high_cardinality_columns=[str(c) for c in clf.high_cardinality_columns_],
                           category_columns=[c for s in clf.feature_steps for c in getattr(s, "output_columns", [])],
                           rashomon=rashomon(clf, X.index.to_numpy()[order[~test]], ytr), composition=composition(clf),
                           model_file=model_path.name, _raw=(proba, own, clf.threshold_))
                try:
                    from automl_v2.baselines import compare as compare_baselines
                    own_proba, own_thr = _aligned(proba, own, classes, clf.threshold_, plan["metric"])
                    arm["baselines"] = compare_baselines(own_proba, yte_enc, baselines, plan["metric"], own_thr, seed)
                except Exception:  # noqa: BLE001
                    arm["baselines"] = []
            except Exception as e:  # noqa: BLE001 - the other plans' results still count
                if len(spec["arms"]) == 1:
                    raise
                failed.append(dict(title=plan.get("title"), error=f"{type(e).__name__}: {e}"[:300]))
                _emit(folder, "arm_failed", arm=i, error=failed[-1]["error"])
                continue
            arms_out.append(arm)
            _emit(folder, "arm_done", arm=i, metric=plan["metric"], score=metrics[plan["metric"]], ci=list(ci),
                  n_trials=arm["n_trials"])
        if not arms_out:
            raise RuntimeError("every plan failed: " + "; ".join(f"{f['title']}: {f['error']}" for f in failed))
        rank_metric = arms_out[0]["metric"]  # the first plan that worked
        for a in arms_out:
            proba, own, thr = a.pop("_raw")
            a["_proba"], a["_thr"] = _aligned(proba, own, classes, thr, rank_metric)
        comparisons = _compare(arms_out, yte_enc, rank_metric, rng) if len(arms_out) > 1 else []
        for a in arms_out:
            a.pop("_proba"), a.pop("_thr")
        # Arms may optimise different metrics; rank them all on the first arm's, which the comparisons use too.
        sign = 1 if _higher_is_better(rank_metric) else -1
        ranked = [sign * v if (v := a["metrics"].get(rank_metric)) is not None else -np.inf for a in arms_out]
        best = int(np.argmax(ranked))
        result = dict(task=task, arms=arms_out, failed=failed, comparisons=comparisons, prep_log=log,
                      n_train=len(Xtr), n_test=len(Xte),
                      features=[str(c) for c in X.columns], fixes=fixes, best_arm=best,
                      date_parts={fx["column"]: date_part_names(raw.columns, fx["column"]) for fx in fixes
                                  if fx.get("action") == "convert_datetime" and fx.get("column")},
                      best_summary=dict(metric=rank_metric, score=arms_out[best]["metrics"].get(rank_metric)))
        storage.write_json(folder / "result.json", result)
        storage.write_json(folder / "status.json", dict(st, state="done", finished=time.time()))
        _emit(folder, "done")
    except Exception as e:  # noqa: BLE001 - every failure is shown in the UI
        storage.write_json(folder / "status.json", dict(st, state="failed", finished=time.time(),
                                                        error=f"{type(e).__name__}: {e}"[:1000]))
        _emit(folder, "failed", error=f"{type(e).__name__}: {e}"[:1000], traceback=traceback.format_exc()[-3000:])


def model_download_name(run_id: str, arm: int) -> str:
    """The file name the app gives a downloaded model; the prediction script loads this name."""
    return f"{storage.safe_id(run_id)}_model_{int(arm)}.joblib"


def predict_script(run_id: str, arm: int = 0) -> str:
    """The script the app offers next to a model. The target's name, the fixes and the file name are data: each
    is written as a Python literal (repr), never pasted into the code, so no name can break or change it."""
    spec = storage.read_json(run_dir(run_id) / "spec.json")
    # the fixes the run applied: a drop its own check did not confirm was left out (profiling.confirmed_fixes)
    result = storage.read_json(run_dir(run_id) / "result.json") or {}
    fixes = result.get("fixes", spec.get("fixes", []))
    parts = result.get("date_parts") or {}  # runs saved before it existed used <column>_<part>
    t = str(spec["target"])
    output = ('rows[PREDICTION] = model.predict(rows)   # the predicted number'
              if spec.get("task") == "regression" else
              'rows[PREDICTION] = model.predict(rows)\n'
              'proba = model.predict_proba(rows)           # one column per class, in this order: list(model.classes_)')
    return f'''"""Predict with the model from AutoML Studio run {storage.safe_id(run_id)}.

Needs: pip install automl-studio (the automl_v2 library and the model libraries; add fastembed if the plan used
text embeddings, and torch if it used the PyTorch networks: pip install "automl-studio[torch]"). AI text
categories, if used, are inside the model file: no LLM is called.
"""
import json

import joblib
import pandas as pd

MODEL = {model_download_name(run_id, arm)!r}  # the model file as the app names it when you download it
TARGET = {t!r}  # the column the model predicts; new rows do not need it
PREDICTION = {t + "_prediction"!r}
FIXES = json.loads({json.dumps(fixes)!r})  # column fixes applied before training
DATE_PARTS = json.loads({json.dumps(parts)!r})  # date column -> the names of its parts, as in training


def transform(df):
    for fx in FIXES:
        col = fx.get("column")
        if col not in df.columns:
            continue
        if fx["action"] == "drop_column":
            df = df.drop(columns=[col])
        elif fx["action"] == "convert_datetime":
            d = pd.to_datetime(df[col], errors="coerce", format="mixed", utc={"date_parts" in result!r})
            for name, attr in (("year", "year"), ("month", "month"), ("day", "day"),
                               ("dayofweek", "day_of_week"), ("hour", "hour")):
                df[DATE_PARTS.get(col, {{}}).get(name, f"{{col}}_{{name}}")] = getattr(d.dt, attr)
            df = df.drop(columns=[col])
    return df


model = joblib.load(MODEL)
rows = transform(pd.read_csv("new_rows.csv"))  # same columns as the training table, without TARGET
{output}
rows.to_csv("predictions.csv", index=False)
'''
