"""Run integrity: what a run trains on, what it is tested on and what it reports (review findings of 2.4.0).

Runs are executed in this process (``runner.execute``) with tiny time budgets, and the API tests capture the specs
the server would start instead of starting worker processes.
"""
import io
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from automl_studio import presets, profiling, runner, storage  # noqa: E402

PLAN = dict(title="p", time_budget=2, metric="roc_auc", models=["logreg"], imbalance=None, max_model_bytes=None,
            max_predict_ms=None, warm_start=[])


@pytest.fixture(autouse=True)
def studio_home(tmp_path, monkeypatch):
    from automl_v2 import baselines
    monkeypatch.setenv("AUTOML_STUDIO_HOME", str(tmp_path / "studio"))
    monkeypatch.setattr(runner, "N_BOOT", 20)     # the intervals are not what these tests are about
    monkeypatch.setattr(baselines, "N_BOOT", 20)
    yield tmp_path / "studio"


@pytest.fixture
def api(monkeypatch):
    """(client, headers, specs): the API with ``runner.start_group`` replaced by one that only saves the specs."""
    from automl_studio import server
    specs = []

    def start_group(group):
        ids = []
        for spec in group:
            ids.append(_save_run(spec))
            specs.append(storage.read_json(runner.run_dir(ids[-1]) / "spec.json"))
        return ids
    monkeypatch.setattr(runner, "start_group", start_group)
    return TestClient(server.app), {"x-studio-token": server.TOKEN}, specs


def _save_run(spec: dict, state: str = "queued") -> str:
    run_id = storage.new_id("run")
    folder = storage.home() / "runs" / run_id
    folder.mkdir(parents=True)
    storage.write_json(folder / "spec.json", dict(spec, id=run_id, created=0.0))
    storage.write_json(folder / "status.json", dict(state=state))
    return run_id


def _execute(spec: dict) -> tuple[str, dict]:
    """Run a spec in this process; returns (run id, result) and fails with the run's error if it did not finish."""
    run_id = spec.get("id") or _save_run(spec)
    runner.execute(str(runner.run_dir(run_id)), str(storage.home()))
    status = storage.read_json(runner.run_dir(run_id) / "status.json")
    assert status["state"] == "done", status
    return run_id, storage.read_json(runner.run_dir(run_id) / "result.json")


def _spec(df: pd.DataFrame, target: str, **kw) -> dict:
    meta = storage.save_dataset(df, "d")
    return dict(dict(dataset_id=meta["id"], dataset_name="d", target=target, arms=[dict(PLAN)], fixes=[],
                     test_size=0.2, seed=0, n_jobs=1), **kw)


def _upload(client, h, df: pd.DataFrame) -> dict:
    buf = io.BytesIO()
    df.to_csv(buf, index=False)
    return client.post("/api/datasets", headers=h, files={"file": ("d.csv", buf.getvalue(), "text/csv")}).json()


def _jobs(n=300, seed=0) -> pd.DataFrame:
    """Two columns to predict: ``weekend`` is fully decided by the weekday of ``completion_date``."""
    rng = np.random.RandomState(seed)
    dates = pd.Timestamp("2024-01-01") + pd.to_timedelta(rng.randint(0, 366, n), unit="D")
    return pd.DataFrame(dict(a=rng.randn(n), b=rng.randn(n), completion_date=dates.strftime("%Y-%m-%d"),
                             weekend=np.where(dates.dayofweek >= 5, "yes", "no")))


# ----------------------------------------------------------------------------- 1. other targets are never inputs
def test_other_targets_are_dropped_before_a_fix_can_make_inputs_of_them(api):
    client, h, specs = api
    df = _jobs()
    split_date = dict(action="convert_datetime", column="completion_date")
    # whatever the order of the fixes, nothing derived from the other target survives
    for fixes in ([split_date, dict(action="drop_column", column="completion_date")], [split_date]):
        out, log = profiling.apply_fixes(df, "weekend", fixes, other_targets=["completion_date"])
        assert list(out.columns) == ["a", "b", "weekend"], fixes
    assert "Dropped “completion_date”" in log
    # the server puts the drop first and leaves out fixes of the other targets
    ds = _upload(client, h, df)
    r = client.post("/api/runs", headers=h, json=dict(dataset_id=ds["id"], target="weekend", also=["completion_date"],
                                                      arms=[PLAN], fixes=[split_date]))
    assert r.status_code == 200, r.text
    first, second = specs
    assert first["other_targets"] == ["completion_date"] and second["other_targets"] == ["weekend"]
    assert first["fixes"] == [dict(action="drop_column", column="completion_date")]
    assert second["fixes"] == [dict(action="drop_column", column="weekend"), split_date]  # its own target: ignored
    assert "weekend" not in profiling.apply_fixes(df, "completion_date", second["fixes"])[0].columns


def test_a_group_run_does_not_train_on_parts_of_another_target():
    # the spec 2.4.0 wrote: the user's fix first, the drop of the other target after it, and no "other_targets"
    spec = _spec(_jobs(), "weekend", group_targets=["weekend", "completion_date"],
                 fixes=[dict(action="convert_datetime", column="completion_date"),
                        dict(action="drop_column", column="completion_date")])
    _, result = _execute(spec)
    assert result["features"] == ["a", "b"]
    assert result["arms"][0]["metrics"]["roc_auc"] < 0.8  # a and b are noise; the weekday gave 1.00


# ----------------------------------------------------------------------------- 2. a target's fixes are its own
def test_rare_class_fix_applies_only_to_the_target_it_names():
    n = 100
    grade = np.array(["A"] * 50 + ["B"] * 47 + ["C"] * 3)  # the main target: "C" is rare
    flag = np.where(grade == "C", "yes", "no")             # the second target: its only "yes" rows are those
    df = pd.DataFrame(dict(x=np.arange(n), grade=grade, flag=flag))
    fix = dict(action="drop_rare_classes", column="grade", min_count=5)
    out, log = profiling.apply_fixes(df, "flag", [fix], other_targets=["grade"])
    assert len(out) == n and sorted(out["flag"].unique()) == ["no", "yes"] and not log[1:]
    out, log = profiling.apply_fixes(df, "grade", [fix], other_targets=["flag"])
    assert sorted(out["grade"].unique()) == ["A", "B"] and "Removed 3 rows of rare outcomes" in log


# ----------------------------------------------------------------------------- 3. the test rows are reserved first
def _labelled(n=1000, seed=0) -> pd.DataFrame:
    rng = np.random.RandomState(seed)
    y = np.where(rng.rand(n) < 0.3, "yes", "no")
    return pd.DataFrame(dict(row=np.arange(n), noise=rng.randn(n), y=y))


def test_reserved_test_rows_are_stratified_deterministic_and_tolerant():
    rng = np.random.RandomState(0)
    y = np.array(["a"] * 600 + ["b"] * 300 + ["c"] * 60 + ["once"] + [None] * 39, dtype=object)
    df = pd.DataFrame(dict(x=rng.randn(1000), y=y)).sample(frac=1.0, random_state=1).reset_index(drop=True)
    test = profiling.reserved_test_rows(df, "y")
    assert test.dtype == bool and test.shape == (1000,) and test.sum() == round(961 * 0.2)
    assert df.y[test].value_counts().to_dict() == dict(a=120, b=60, c=12)  # each class in proportion
    assert not test[df.y.isna()].any() and not test[df.y == "once"].any()  # a single row is for learning
    assert (test == profiling.reserved_test_rows(df, "y", "classification", 0.2, 0)).all()
    assert (test != profiling.reserved_test_rows(df, "y", seed=1)).any()
    assert profiling.reserved_test_rows(df, "y", test_size=0.4).sum() == round(961 * 0.4)
    # only the target decides: other columns, and so every fix, leave the split alone
    assert (test == profiling.reserved_test_rows(df.assign(x=0, extra="z"), "y")).all()
    # regression: text, blanks and infinities are in neither part, and the test rows cover the whole range
    v = pd.Series(np.arange(500, dtype=float))
    v[[3, 4]], v[5] = np.inf, np.nan
    num = pd.DataFrame(dict(v=v.astype(object)))
    num.loc[[6, 7], "v"] = "n/a"
    test = profiling.reserved_test_rows(num, "v", "regression")
    assert test.sum() == round(495 * 0.2) and not test[[3, 4, 5, 6, 7]].any()
    assert np.histogram(np.flatnonzero(test), bins=10, range=(0, 500))[0].min() >= 8
    # degenerate tables still split
    assert profiling.reserved_test_rows(pd.DataFrame(dict(y=list("abcdefghij"))), "y").sum() == 2
    assert profiling.reserved_test_rows(pd.DataFrame(dict(y=["a"])), "y").sum() == 0


@pytest.mark.parametrize("task", ["classification", "regression"])
def test_supervised_checks_only_see_rows_outside_the_reserved_test_rows(monkeypatch, task):
    df = _labelled()
    if task == "regression":
        df["y"] = np.random.RandomState(1).randn(len(df))
    reserved = set(np.flatnonzero(profiling.reserved_test_rows(df, "y", task)))
    assert len(reserved) == 200
    seen = []
    name = "_single_column_r2" if task == "regression" else "_single_column_score"
    real = getattr(profiling, name)

    def spy(x, y):
        seen.append((set(x.index), set(y.index)))
        return real(x, y)
    monkeypatch.setattr(profiling, name, spy)
    profiling.profile(df, "y", task)
    assert seen and all(not (xs & reserved) and not (ys & reserved) and len(xs) == 800 for xs, ys in seen)
    # a large table is profiled on a sample of its rows: the same holds for the sampled rows
    del seen[:]
    monkeypatch.setattr(profiling, "MAX_PROFILE_ROWS", 500)
    assert profiling.profile(df, "y", task)["profiled_rows"] == 500
    sampled = set(df.sample(500, random_state=0).index) - reserved
    assert seen and all(xs == sampled and ys == sampled for xs, ys in seen)


def test_the_reserved_rows_cannot_change_a_default_fix():
    df = _labelled()
    test = profiling.reserved_test_rows(df, "y")
    leaks = lambda frame: {c["column"] for c in profiling.profile(frame, "y")["checks"] if c["id"] == "leakage"}  # noqa: E731
    df["status"] = np.where(df.y == "yes", "closed", "open")   # the target under another name
    assert leaks(df) == {"status"}
    # the same table with different values in the reserved rows only: the default drop_column fix must not move
    scrambled = df.copy()
    scrambled.loc[test, "status"] = np.random.RandomState(2).choice(["closed", "open"], int(test.sum()))
    assert leaks(scrambled) == {"status"}
    # ...and a column that tells the target in the reserved rows only is not a leak the checks can see
    late = df.drop(columns=["status"]).assign(late=np.where(test, df.y, "unknown"))
    assert leaks(late) == set()


def test_a_run_tests_on_exactly_the_reserved_rows_whatever_the_fixes(monkeypatch):
    df = _labelled(400)
    df.loc[[0, 1, 2, 3, 4, 5], "y"] = None                      # no target: in neither part
    df.loc[[10, 11, 12], "y"] = "rare"                          # removed by a fix, from both parts
    reserved = profiling.reserved_test_rows(df, "y")
    kept = df.y.notna() & (df.y != "rare")
    tested = {}
    real = runner._evaluate

    def spy(clf, Xte, *args, **kw):
        tested["rows"] = sorted(int(r) for r in Xte["row"])
        return real(clf, Xte, *args, **kw)
    monkeypatch.setattr(runner, "_evaluate", spy)
    spec = _spec(df, "y", fixes=[dict(action="drop_rare_classes", column="y", min_count=5),
                                 dict(action="drop_column", column="noise")])
    _, result = _execute(spec)
    assert tested["rows"] == list(np.flatnonzero(reserved & kept.to_numpy()))
    assert result["n_test"] == len(tested["rows"]) and result["n_train"] == int(kept.sum()) - result["n_test"]
    assert result["arms"][0]["classes"] == ["no", "yes"]


# ----------------------------------------------------------------------------- 4. restart keeps the task
def test_restarting_a_regression_run_keeps_it_a_regression(api):
    client, h, specs = api
    rng = np.random.RandomState(0)
    df = pd.DataFrame(dict(a=rng.randn(200), b=rng.randn(200)))
    df["price"] = 3 * df.a + rng.randn(200) * 0.1
    old = _save_run(_spec(df, "price", task="regression", other_targets=[], arms=[dict(PLAN, metric="rmse", models=["ridge"])]),
                    state="failed")
    r = client.post(f"/api/runs/{old}/restart", headers=h)
    assert r.status_code == 200, r.text
    again = specs[-1]
    assert again["id"] == r.json()["id"] != old
    assert again["task"] == "regression" and again["other_targets"] == [] and again["n_jobs"] == 1
    _, result = _execute(again)  # 2.4.0: AutoMLClassifier got "rmse" and the run failed
    assert result["task"] == "regression" and result["arms"][0]["metrics"]["r2"] > 0.9


# ----------------------------------------------------------------------------- 5. classes missing from training
def _clusters(counts: dict, seed=0) -> pd.DataFrame:
    """One well separated cluster per class, so a model that saw a class predicts it without error."""
    rng = np.random.RandomState(seed)
    rows = [(i * 10 + rng.randn() * 0.1, c) for i, (c, n) in enumerate(counts.items()) for _ in range(n)]
    return pd.DataFrame(rows, columns=["x", "y"]).sample(frac=1.0, random_state=seed).reset_index(drop=True)


class _Simple:
    """Stands in for the AutoML estimator: a logistic regression that, like it, knows only its training classes."""
    threshold_, records_ = None, []

    def fit(self, X, y):
        from sklearn.linear_model import LogisticRegression
        self.model = LogisticRegression(C=100.0, max_iter=2000).fit(X[["x"]], np.asarray(y))
        self.classes_ = self.model.classes_
        return self

    def predict_matrix(self, X):
        return self.model.predict_proba(X[["x"]])


def test_scores_place_the_models_columns_by_class_label():
    classes = ["a", "b", "c"]
    clf = SimpleNamespace(classes_=np.array(["a", "c"]), threshold_=None,
                          predict_proba=lambda X: np.array([[0.9, 0.1], [0.2, 0.8], [0.3, 0.7], [0.6, 0.4]]))
    y = np.array([0, 2, 2, 1])  # a, c, c and a "b" the model has never seen
    proba, metrics, _, cm = runner._evaluate(clf, None, y, "accuracy", np.random.default_rng(0), classes)
    assert metrics["accuracy"] == 0.75 and "f1" not in metrics  # 2.4.0: 0.25, every "c" counted as a "b"
    assert cm == [[1, 0, 0], [1, 0, 0], [0, 0, 2]]
    assert metrics["log_loss"] is not None and metrics["log_loss"] > 5  # the unseen class costs what it should
    # a two-class model's threshold decides between its own two classes
    clf.threshold_ = 0.75
    _, metrics, _, cm = runner._evaluate(clf, None, y, "balanced_accuracy", np.random.default_rng(0), classes)
    assert cm == [[1, 0, 0], [1, 0, 0], [1, 0, 1]] and metrics["accuracy"] == 0.5
    matrix, thr = runner._aligned(proba, ["a", "c"], classes, 0.75, "roc_auc")
    assert thr is None and matrix.tolist() == [[0.9, 0, 0.1], [0.2, 0, 0.8], [0.3, 0, 0.7], [0.6, 0, 0.4]]
    # nothing changes when the model knows every class, or for regression
    assert runner._aligned(proba, runner._model_classes(clf, ["a", "c"]), ["a", "c"], 0.75, "accuracy") == (proba, 0.75)
    assert runner._model_classes(clf, None) is None


def test_experiment_scores_a_split_whose_training_part_misses_a_class(monkeypatch):
    monkeypatch.setattr(runner, "_model", lambda task, plan, **kw: _Simple())
    df = _clusters(dict(a=30, b=1, c=29))  # "b" has fewer rows than folds: one training part has no "b"
    spec = _spec(df, "y", arms=[dict(PLAN, metric="accuracy"), dict(PLAN, metric="accuracy", title="q")],
                 protocol=dict(scheme="repeated_cv", repeats=1, folds=3))
    _, result = _execute(spec)
    # The experiment runs on the 48 rows a single run trains on (12 are its test rows; the single "b" is never
    # one of them), in three splits of 16.
    assert result["n_rows"] == 48
    for arm in result["arms"]:  # all right except the one "b" no model could know (2.4.0: every "c" wrong there)
        assert arm["failures"] == 0 and sorted(arm["scores"]) == [15 / 16, 1.0, 1.0]


def test_run_scores_a_class_that_is_only_in_the_test_rows(monkeypatch):
    df = _clusters(dict(a=60, b=1, c=59))
    df["x2"] = np.random.RandomState(3).randn(len(df))
    only_b = int(np.flatnonzero(df.y == "b")[0])
    real = profiling.reserved_test_rows

    def with_b(*args, **kw):  # the split keeps a single-row class for training; a class can still end up here
        mask = real(*args, **kw)
        mask[only_b] = True
        return mask
    monkeypatch.setattr(profiling, "reserved_test_rows", with_b)
    spec = _spec(df, "y", arms=[dict(PLAN, metric="accuracy"), dict(PLAN, metric="log_loss", title="q")])
    run_id, result = _execute(spec)
    n = result["n_test"]
    for i, arm in enumerate(result["arms"]):
        assert arm["classes"] == ["a", "b", "c"] and np.shape(arm["confusion"]) == (3, 3)
        assert sum(arm["confusion"][1]) == 1 and arm["confusion"][1][1] == 0  # the "b" row, never predicted as "b"
        assert arm["metrics"]["accuracy"] == pytest.approx((n - 1) / n)  # 2.4.0: a crash, or "c" scored as "b"
        assert arm["importance"] and arm["importance"][0]["feature"] == "x"
        scores = {b["id"]: b["score"] for b in arm["baselines"]}
        assert {"majority", "linear"} <= set(scores)
    assert result["comparisons"] and result["comparisons"][0]["difference"] == pytest.approx(0.0, abs=1e-9)


# ----------------------------------------------------------------------------- 6. the winner has a model
def test_experiment_winner_completed_at_least_one_split():
    plans = [dict(title="Works"), dict(title="Never ran")]
    scores = [[0.45, 0.46, 0.47], [None, None, None]]  # the failed plan's splits count as the class prior: 0.50
    arms, _, best = runner.summarise_experiment(plans, scores, [0.5, 0.5, 0.5], "roc_auc", 800, 200)
    assert best == 0 and arms[1]["mean"] is None and arms[1]["mean_with_failures"] == 0.5
    # a plan still cannot win on the mean of the few splits it finished
    scores = [[0.90, 0.70, 0.70], [0.95, None, None]]
    assert runner.summarise_experiment(plans, scores, [0.5, 0.5, 0.5], "roc_auc", 800, 200)[2] == 0
    with pytest.raises(RuntimeError, match="every plan failed"):
        runner.summarise_experiment(plans, [[None] * 3, [None] * 3], [0.5] * 3, "roc_auc", 800, 200)


# ----------------------------------------------------------------------------- 7. the size limit and the threshold
def _binary(n=300, seed=0):
    rng = np.random.RandomState(seed)
    X = pd.DataFrame(dict(a=rng.randn(n), b=rng.randn(n)))
    return X, pd.Series(np.where(X.a + rng.randn(n) > 1.0, "yes", "no"))


def test_threshold_never_takes_the_saved_model_over_the_size_limit(tmp_path):
    from automl_v2.search import THRESHOLD_BYTES
    X, y = _binary()
    clf = runner._model("classification", dict(PLAN), n_jobs=1, random_state=0).fit(X, y)
    before = clf.final_size_bytes_
    assert clf.threshold_ is None and os.path.getsize(clf.save(tmp_path / "plain.joblib")) == before
    # without a limit in the way the threshold is set, and the reported size is the size of the file
    assert "maximise F1" in runner._choose_threshold(clf, y)
    assert clf.threshold_ is not None and clf.predictor_.threshold_ == clf.threshold_
    assert os.path.getsize(clf.save(tmp_path / "with.joblib")) == clf.final_size_bytes_ == before + THRESHOLD_BYTES
    # with a limit the file would pass, the model stays as the search measured it (2.4.0: 4 bytes over the limit)
    clf.threshold_ = clf.predictor_.threshold_ = None
    clf.final_size_bytes_ = before
    clf.max_model_bytes = before + 4
    assert "size limit" in runner._choose_threshold(clf, y)
    assert clf.threshold_ is None and clf.predictor_.threshold_ is None and clf.final_size_bytes_ == before
    assert os.path.getsize(clf.save(tmp_path / "capped.joblib")) <= clf.max_model_bytes


@pytest.mark.parametrize("spare", [8, 4])
def test_search_leaves_room_for_the_threshold_under_the_size_limit(tmp_path, monkeypatch, spare):
    from automl_v2 import search
    X, y = _binary()
    clf = runner._model("classification", dict(PLAN), n_jobs=1, random_state=0)
    real = search.measure_artifact

    def limit_from_first_model(obj, *args, **kw):  # a limit ``spare`` bytes above the first model the search saves
        size, ms = real(obj, *args, **kw)
        if isinstance(obj, search.FittedPredictor) and clf.max_model_bytes is None:
            clf.max_model_bytes = size + spare
        return size, ms
    monkeypatch.setattr(search, "measure_artifact", limit_from_first_model)
    try:
        clf.fit(X, y)
    except RuntimeError as e:  # no model leaves room for a threshold: refusing is right, a larger file is not
        assert spare < search.THRESHOLD_BYTES and "fits the limits" in str(e)
        return  # (2.4.0 accepted the model here, and the threshold then made the file 4 bytes too large)
    assert clf.final_size_bytes_ + search.THRESHOLD_BYTES <= clf.max_model_bytes
    assert "maximise F1" in runner._choose_threshold(clf, y)  # the threshold is kept: there is room for it
    assert os.path.getsize(clf.save(tmp_path / "m.joblib")) == clf.final_size_bytes_ <= clf.max_model_bytes


# ----------------------------------------------------------------------------- 8. the prediction script
AWKWARD = 'will "churn" \\ it\'s\n__import__("os").abort()  # {x}'


def test_prediction_script_runs_as_downloaded_for_any_target_name(api, tmp_path):
    client, h, _ = api
    df = _labelled(200).rename(columns={"y": AWKWARD}).assign(day="2024-03-05")
    fixes = [dict(action="drop_column", column="row"), dict(action="convert_datetime", column="day")]
    run_id, _ = _execute(_spec(df, AWKWARD, fixes=fixes))
    work = tmp_path / "downloads"
    work.mkdir()
    model = client.get(f"/api/runs/{run_id}/model/0", headers=h)
    name = model.headers["content-disposition"].split('filename="')[1].rstrip('"')
    assert name == f"{run_id}_model_0.joblib"
    (work / name).write_bytes(model.content)
    script = client.get(f"/api/runs/{run_id}/script/0", headers=h).text
    code = compile(script, "predict.py", "exec")  # 2.4.0: a syntax error
    consts = {c for c in code.co_consts if isinstance(c, str)}
    assert {name, AWKWARD, AWKWARD + "_prediction"} <= consts  # the names are data, exactly as they are
    (work / "predict.py").write_text(script, encoding="utf-8")
    df.drop(columns=[AWKWARD]).head(20).to_csv(work / "new_rows.csv", index=False)
    env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[1]), PYTHONIOENCODING="utf-8")
    done = subprocess.run([sys.executable, "predict.py"], cwd=work, env=env, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-2000:]
    out = pd.read_csv(work / "predictions.csv")
    assert len(out) == 20 and set(out[AWKWARD + "_prediction"]) <= {"yes", "no"}


def test_prediction_script_for_a_number_compiles():
    run_id = _save_run(dict(target=AWKWARD, task="regression", fixes=[dict(action="drop_column", column='a"b\\')]))
    script = runner.predict_script(run_id, 2)
    code = compile(script, "predict.py", "exec")
    assert f"{run_id}_model_2.joblib" in code.co_consts and "predict_proba" not in script


# ----------------------------------------------------------------------------- 9. infinite targets
def test_infinite_regression_targets_are_left_out_like_missing_ones(api):
    client, h, _ = api
    rng = np.random.RandomState(0)
    df = pd.DataFrame(dict(a=rng.randn(300)))
    df["price"] = 2 * df.a + rng.randn(300)
    df.loc[[5, 6], "price"], df.loc[7, "price"], df.loc[8, "price"] = np.inf, -np.inf, np.nan
    prof = profiling.profile(df, "price", "regression")  # 2.4.0: np.histogram raised
    json.dumps(prof, allow_nan=False)  # what the API has to send
    stats = prof["target"]["stats"]
    assert np.isfinite([stats["min"], stats["max"], stats["mean"], stats["std"]]).all()
    assert sum(stats["histogram"]["counts"]) == 296 and prof["target"]["missing"] == 1
    check = next(c for c in prof["checks"] if c["id"] == "target_infinite")
    assert check["title"].startswith("3 values") and check["severity"] == "warning"
    out, log = profiling.apply_fixes(df, "price", [], "regression")
    assert len(out) == 296 and np.isfinite(out["price"]).all()
    assert "Left out 3 rows whose “price” is infinite" in log
    assert not profiling.reserved_test_rows(df, "price", "regression")[[5, 6, 7, 8]].any()
    ds = _upload(client, h, df)
    r = client.get(f"/api/datasets/{ds['id']}/profile", headers=h, params=dict(target="price", task="regression"))
    assert r.status_code == 200 and r.json()["target"]["task"] == "regression"


# ----------------------------------------------------------------------------- 10. an embedder that does not exist
def test_unknown_embedder_is_a_note_not_a_server_error(api):
    client, h, specs = api
    notes = []
    text = presets.validate_text(dict(method="embedding", embedder="foo:bar"), notes)  # 2.4.0: ValueError
    assert text["embedder"] == "balanced" and any("'foo:bar' is not known" in n for n in notes)
    ds = _upload(client, h, _labelled(100))
    plan = dict(PLAN, text=dict(method="embedding", embedder="foo:bar"))
    r = client.post("/api/runs", headers=h, json=dict(dataset_id=ds["id"], target="y", arms=[plan]))
    assert r.status_code == 200, r.text
    assert any("'foo:bar' is not known" in n for n in r.json()["notes"])
    assert specs[0]["arms"][0]["text"]["embedder"] == "balanced"


# ----------------------------------------------------------------------------- 11. bounded caches
def test_profile_and_cluster_caches_are_small_lrus(api, monkeypatch):
    from automl_studio import clustering, server
    client, h, _ = api
    monkeypatch.setattr(server, "CACHE_SIZE", 3, raising=False)
    monkeypatch.setattr(server, "_profile_cache", {})
    monkeypatch.setattr(server, "_cluster_cache", {})
    calls = []
    monkeypatch.setattr(profiling, "profile", lambda df, target, task=None: calls.append(target) or dict(target=target))
    monkeypatch.setattr(clustering, "clusters", lambda df, target, exclude, k, task=None: dict(k=k))
    ds = _upload(client, h, pd.DataFrame({f"c{i}": range(5) for i in range(6)}))
    for i in range(5):
        assert server._profile(ds["id"], f"c{i}") == dict(target=f"c{i}")
    assert [k[1] for k in server._profile_cache] == ["c2", "c3", "c4"]
    server._profile(ds["id"], "c2")  # used again: now the newest, and not computed twice
    server._profile(ds["id"], "c5")
    assert [k[1] for k in server._profile_cache] == ["c4", "c2", "c5"] and calls == ["c0", "c1", "c2", "c3", "c4", "c5"]
    with pytest.raises(server.HTTPException):
        server._profile(ds["id"], "no such column")
    assert len(server._profile_cache) == 3  # a failed request caches nothing
    for k in (2, 3, 4, 5, 6):
        assert client.get(f"/api/datasets/{ds['id']}/clusters", headers=h, params=dict(k=k)).json() == dict(k=k)
    assert [key[3] for key in server._cluster_cache] == [4, 5, 6]
