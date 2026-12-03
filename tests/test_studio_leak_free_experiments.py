"""No decision that looks at the target is taken outside the rows a model learns from.

A leakage check proposes to drop a column after looking at the target. A run repeats that check on its own training
rows (every split of an experiment on its own), and an experiment leaves out the rows a single run tests on.
"""
import io

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from automl_studio import profiling, runner, storage  # noqa: E402

PLAN = dict(title="p", time_budget=2, metric="roc_auc", models=["logreg"], imbalance=None, max_model_bytes=None,
            max_predict_ms=None, warm_start=[])
LEAK = dict(action="drop_column", column="status", check="leakage")  # as the server marks it (profiling.tag_fixes)
CV = dict(scheme="repeated_cv", repeats=1, folds=3)


@pytest.fixture(autouse=True)
def studio_home(tmp_path, monkeypatch):
    from automl_v2 import baselines
    monkeypatch.setenv("AUTOML_STUDIO_HOME", str(tmp_path / "studio"))
    monkeypatch.setattr(runner, "N_BOOT", 20)
    monkeypatch.setattr(baselines, "N_BOOT", 20)
    yield tmp_path / "studio"


@pytest.fixture
def api(monkeypatch):
    """(client, headers, specs): the API with ``runner.start_group`` replaced by one that only saves the specs."""
    from automl_studio import server
    specs = []

    def start_group(group):
        ids = [_save_run(spec) for spec in group]
        specs.extend(storage.read_json(runner.run_dir(i) / "spec.json") for i in ids)
        return ids
    monkeypatch.setattr(runner, "start_group", start_group)
    return TestClient(server.app), {"x-studio-token": server.TOKEN}, specs


class _Recorder:
    """Stands in for the AutoML estimator and notes what every model was given."""
    threshold_, records_, feature_steps = None, [], []
    fits: list = []

    def fit(self, X, y):
        from sklearn.linear_model import LogisticRegression
        self.model = LogisticRegression().fit(X[["x"]], np.asarray(y))
        self.classes_ = self.model.classes_
        _Recorder.fits.append(dict(columns=list(X.columns), train=sorted(int(r) for r in X["row"])))
        return self

    def predict_matrix(self, X):
        _Recorder.fits[-1].update(test=sorted(int(r) for r in X["row"]), test_columns=list(X.columns))
        return self.model.predict_proba(X[["x"]])


@pytest.fixture
def fits(monkeypatch):
    """What each model of an experiment was trained and tested on, in the order they were fitted."""
    monkeypatch.setattr(_Recorder, "fits", [])
    monkeypatch.setattr(runner, "_model", lambda task, plan, **kw: _Recorder())
    return _Recorder.fits


def _save_run(spec: dict, state: str = "queued") -> str:
    run_id = storage.new_id("run")
    folder = storage.home() / "runs" / run_id
    folder.mkdir(parents=True)
    storage.write_json(folder / "spec.json", dict(spec, id=run_id, created=0.0))
    storage.write_json(folder / "status.json", dict(state=state))
    return run_id


def _execute(spec: dict) -> tuple[str, dict]:
    run_id = spec.get("id") or _save_run(spec)
    runner.execute(str(runner.run_dir(run_id)), str(storage.home()))
    status = storage.read_json(runner.run_dir(run_id) / "status.json")
    assert status["state"] == "done", status
    return run_id, storage.read_json(runner.run_dir(run_id) / "result.json")


def _spec(df: pd.DataFrame, target: str = "y", **kw) -> dict:
    meta = storage.save_dataset(df, "d")
    return dict(dict(dataset_id=meta["id"], dataset_name="d", target=target, arms=[dict(PLAN)], fixes=[],
                     test_size=0.2, seed=0, n_jobs=1), **kw)


def _experiment(df: pd.DataFrame, **kw) -> dict:
    return _spec(df, arms=[dict(PLAN), dict(PLAN, title="q")], protocol=CV, **kw)


def _upload(client, h, df: pd.DataFrame) -> dict:
    buf = io.BytesIO()
    df.to_csv(buf, index=False)
    return client.post("/api/datasets", headers=h, files={"file": ("d.csv", buf.getvalue(), "text/csv")}).json()


def _table(n=600, seed=0) -> pd.DataFrame:
    """``x`` tells something about ``y``; ``status`` is ``y`` under another name; ``row`` numbers the rows."""
    rng = np.random.RandomState(seed)
    y = np.where(rng.rand(n) < 0.5, "yes", "no")
    return pd.DataFrame(dict(row=np.arange(n), x=(y == "yes") + rng.randn(n), noise=rng.randn(n),
                             status=np.where(y == "yes", "closed", "open"), y=y))


def _scramble(df: pd.DataFrame, rows, column="status", seed=1) -> pd.DataFrame:
    """The table with values in ``rows`` of ``column`` that say nothing about the target."""
    out = df.copy()
    out.loc[rows, column] = np.random.RandomState(seed).choice(sorted(df[column].unique()), len(rows))
    return out


# ----------------------------------------------------------------------------- which fixes are decisions from labels
def test_only_the_drops_a_target_check_proposed_are_marked():
    df = _table()
    prof = profiling.profile(df, "y")
    assert {(c["id"], c["column"]) for c in prof["checks"] if c["id"] in profiling.TARGET_CHECKS} == {("leakage", "status")}
    sent = [dict(action="drop_column", column="status", check="something else"),
            dict(action="drop_column", column="noise", check="leakage"),  # no check proposed it: the user's decision
            dict(action="convert_datetime", column="status")]
    assert profiling.tag_fixes(sent, prof) == [dict(action="drop_column", column="status", check="leakage"),
                                               dict(action="drop_column", column="noise"),
                                               dict(action="convert_datetime", column="status")]
    assert "check" in sent[1]  # the fixes that came in are left as they are
    assert profiling.tag_fixes(sent, dict(checks=[])) == [{k: v for k, v in fx.items() if k != "check"} for fx in sent]


def test_the_server_marks_the_fixes_of_a_new_run_and_of_a_restarted_one(api):
    client, h, specs = api
    ds = _upload(client, h, _table())
    r = client.post("/api/runs", headers=h, json=dict(
        dataset_id=ds["id"], target="y", arms=[PLAN],
        fixes=[dict(action="drop_column", column="status"), dict(action="drop_column", column="noise", check="leakage")]))
    assert r.status_code == 200, r.text
    assert specs[-1]["fixes"] == [LEAK, dict(action="drop_column", column="noise")]
    # a run saved before the marks existed gets them when it is started again
    old = _save_run(dict(specs[-1], fixes=[dict(action="drop_column", column="status")]), state="failed")
    r = client.post(f"/api/runs/{old}/restart", headers=h)
    assert r.status_code == 200, r.text
    assert specs[-1]["fixes"] == [LEAK]


def test_a_marked_drop_is_decided_on_the_training_rows():
    df = _table()
    half = np.arange(len(df)) < 300
    late = _scramble(df, np.flatnonzero(half))  # tells the target in the second half only
    fixes = [dict(action="drop_column", column="noise"), LEAK]
    assert profiling.confirmed_fixes(late, "y", "classification", fixes, ~half) == (fixes, [])
    assert profiling.confirmed_fixes(late, "y", "classification", fixes, half) == (fixes[:1], ["status"])
    # an unmarked drop is the user's decision, whatever the rows say
    plain = [dict(action="drop_column", column="status")]
    assert profiling.confirmed_fixes(late, "y", "classification", plain, half) == (plain, [])
    # the labels of the other rows have no say: with those rows rewritten the decision is the same
    other = late.assign(y=np.where(half, late.y, "yes"), status=np.where(half, late.status, "open"))
    assert profiling.confirmed_fixes(other, "y", "classification", fixes, half) == (fixes[:1], ["status"])


def test_a_dropped_column_cannot_stay_as_date_parts_whatever_the_order():
    rng = np.random.RandomState(0)
    y = np.where(rng.rand(200) < 0.5, "yes", "no")
    dates = (pd.Timestamp("2024-01-01") + pd.to_timedelta(rng.randint(0, 366, 200), unit="D")).strftime("%Y-%m-%d")
    df = pd.DataFrame(dict(x=rng.randn(200), done_at=np.where(y == "yes", dates, None), y=y))
    drop, split = dict(action="drop_column", column="done_at"), dict(action="convert_datetime", column="done_at")
    for fixes in ([drop, split], [split, drop]):  # 2.4.0: the second order left done_at_year, done_at_month, ...
        out, log = profiling.apply_fixes(df, "y", fixes)
        assert list(out.columns) == ["x", "y"] and log == ["Dropped “done_at”"]
    assert "done_at_month" in profiling.apply_fixes(df, "y", [split])[0].columns
    marked = dict(drop, check="missing_leak")
    assert profiling.owned_columns(df, "y", "classification", [split, marked], "done_at") >= {"done_at_month", "done_at_day"}
    assert profiling.owned_columns(df, "y", "classification", [marked], "done_at") == {"done_at"}


# ----------------------------------------------------------------------------- a single run
def test_a_run_with_its_own_split_decides_on_its_own_training_rows():
    df = _table()
    default_test = profiling.reserved_test_rows(df, "y")
    # “status” tells the target on the rows the checks look at (the default split's training rows) and nothing
    # on the others, so the data checks propose to drop it
    df = _scramble(df, np.flatnonzero(default_test))
    prof = profiling.profile(df, "y")
    fixes = profiling.tag_fixes([dict(action="drop_column", column="status")], prof)
    assert fixes == [LEAK]
    # the default split trains on exactly the rows the check saw: the same decision
    run_id, result = _execute(_spec(df, fixes=fixes))
    assert "status" not in result["features"] and result["fixes"] == [LEAK]
    assert "Dropped “status”" in result["prep_log"]
    assert '"status"' in runner.predict_script(run_id)
    # another seed trains on other rows, a fifth of which say nothing: there the column is no leak to drop
    run_id, result = _execute(_spec(df, fixes=fixes, seed=5))
    assert "status" in result["features"] and result["fixes"] == []
    assert any(line.startswith("Kept “status”") for line in result["prep_log"])
    assert '"status"' not in runner.predict_script(run_id)  # the script prepares new rows as the run did


# ----------------------------------------------------------------------------- an experiment
def test_every_split_of_an_experiment_decides_on_its_own_training_rows(fits):
    df = _table()
    _, result = _execute(_experiment(df, fixes=[LEAK]))
    assert len(fits) == 6 and all("status" not in f["columns"] for f in fits)
    assert "Dropped “status” (it gives the target away on the training rows of every split)" in result["prep_log"]
    first = fits[0]["test"]  # the rows the first split is tested on

    # The same table, but “status” says nothing in the rows the first split is tested on. The first split learns
    # from none of those rows: its decision must not move. The other two train on them and see no leak.
    del fits[:]
    _, result = _execute(_experiment(_scramble(df, first), fixes=[LEAK]))
    assert [f["test"] for f in fits[::2]][0] == first  # the same splits: they depend on the target only
    dropped = ["status" not in f["columns"] for f in fits]
    assert dropped == [True, True, False, False, False, False]  # 2.4.0 and before: one decision for every split
    assert all(f["columns"] == f["test_columns"] for f in fits)
    assert any(line.startswith("Dropped “status” on 1 of 3 splits") for line in result["prep_log"])

    # ...and a column that tells the target only in the rows a split is tested on is not dropped by that split
    del fits[:]
    only_there = _scramble(df, np.setdiff1d(df.row, first))
    _, result = _execute(_experiment(only_there, fixes=[LEAK]))
    assert ["status" not in f["columns"] for f in fits][:2] == [False, False]


def test_an_unmarked_drop_is_applied_to_every_split(fits):
    df = _table()
    _, result = _execute(_experiment(_scramble(df, df.row[:300]), fixes=[dict(action="drop_column", column="status")]))
    assert len(fits) == 6 and all("status" not in f["columns"] for f in fits)
    assert result["prep_log"][0] == "Dropped “status”" and len(result["prep_log"]) == 2


@pytest.mark.parametrize("split", [dict(), dict(seed=3, test_size=0.3)])
def test_an_experiment_leaves_out_the_rows_a_single_run_tests_on(fits, split):
    df = _table()
    df.loc[[0, 1, 2], "y"] = None  # no target: in no part of anything
    reserved = set(np.flatnonzero(profiling.reserved_test_rows(df, "y", **split)))
    assert len(reserved) == round(597 * split.get("test_size", 0.2))
    _, result = _execute(_experiment(df, **split))
    used = set().union(*(set(f["train"]) | set(f["test"]) for f in fits))
    # a single run with this seed and test size tests on exactly the reserved rows (test_studio_run_integrity):
    # none of them was trained or tested on here, so none had a say in which plan won
    assert not used & reserved and used == set(range(3, 600)) - reserved
    assert result["n_rows"] == len(used)
    assert any(line.startswith(f"Left out {len(reserved)} rows") for line in result["prep_log"])


def test_an_experiment_drops_what_was_made_of_a_marked_column(fits):
    rng = np.random.RandomState(0)
    df = _table().drop(columns=["status"])
    dates = (pd.Timestamp("2024-01-01") + pd.to_timedelta(rng.randint(0, 366, len(df)), unit="D")).strftime("%Y-%m-%d")
    df["done_at"] = np.where(df.y == "yes", dates, None)  # filled for one outcome only
    drop = dict(action="drop_column", column="done_at", check="missing_leak")
    split = dict(action="convert_datetime", column="done_at")
    for fixes in ([split, drop], [drop, split]):
        del fits[:]
        _execute(_experiment(df, fixes=fixes))
        assert len(fits) == 6 and all(f["columns"] == ["row", "x", "noise"] for f in fits)
