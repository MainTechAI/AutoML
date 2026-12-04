"""The results page's "Models about as good as the best" (runner.rashomon): computed once when a search finishes,
stored with the run's results and served with them; results stored before it existed still load."""
import io
import json
import time

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from automl_studio import runner, storage  # noqa: E402


@pytest.fixture(autouse=True)
def studio_home(tmp_path, monkeypatch):
    monkeypatch.setenv("AUTOML_STUDIO_HOME", str(tmp_path / "studio"))
    yield tmp_path / "studio"


def _client():
    from automl_studio import server
    return TestClient(server.app), {"x-studio-token": server.TOKEN}


def _upload(client, h, df: pd.DataFrame, name: str) -> str:
    buf = io.BytesIO()
    df.to_csv(buf, index=False)
    return client.post("/api/datasets", headers=h, files={"file": (name, buf.getvalue(), "text/csv")}).json()["id"]


def _wait(client, h, run_id, timeout=240):
    for _ in range(int(timeout / 0.5)):
        st = client.get(f"/api/runs/{run_id}", headers=h).json()
        if st["status"].get("state") in ("done", "failed"):
            return st
        time.sleep(0.5)
    raise AssertionError(st["status"])


def _plan(metric, models, budget=8):
    return dict(title="p", time_budget=budget, metric=metric, models=models, imbalance=None, max_model_bytes=None,
                max_predict_ms=None, warm_start=[])


def _check_shape(rep, metric, task):
    assert rep["metric"] == metric and rep["task"] == task
    assert [t["eps"] for t in rep["tolerances"]] == [0.01, 0.02, 0.05, 0.10]
    for t in rep["tolerances"]:
        assert set(t) == {"eps", "threshold", "candidates", "set_size", "members_with_predictions", "families",
                          "family_list", "members", "fastest", "simplest", "disagreement"}
        assert set(t["threshold"]) == {"best_score", "score", "error", "direction"}
        assert 1 <= t["set_size"] == len(t["members"]) <= t["candidates"] == rep["candidates"]
        assert t["members"][0]["is_best"]
        assert set(t["members"][0]) == {"trial", "source", "family", "config", "score", "error", "gap_pct",
                                        "fit_seconds", "ensemble_weight", "is_best", "is_simple", "has_predictions",
                                        "reads"}


def test_a_new_classification_run_stores_and_serves_the_report():
    client, h = _client()
    rng = np.random.RandomState(0)
    n = 300
    tenure = rng.randint(1, 72, n)
    df = pd.DataFrame(dict(tenure=tenure, charges=rng.normal(60, 20, n).round(2),
                           plan=rng.choice(["basic", "plus", "pro"], n),
                           churn=np.where(rng.rand(n) < 1 / (1 + np.exp(0.08 * tenure - 2)), "yes", "no")))
    ds = _upload(client, h, df, "churn.csv")
    r = client.post("/api/runs", headers=h, json=dict(dataset_id=ds, target="churn",
                                                      arms=[_plan("roc_auc", ["logreg", "knn"])]))
    run_id = r.json()["id"]
    st = _wait(client, h, run_id)
    assert st["status"]["state"] == "done", st["status"]
    arm = st["result"]["arms"][0]
    rep = arm["rashomon"]
    _check_shape(rep, "roc_auc", "classification")
    assert rep["classes"] == ["no", "yes"]
    # every scored candidate counts (the leaderboard shows the best 25; stackers are not trials)
    assert sum(r_["feasible"] for r_ in arm["leaderboard"]) <= rep["candidates"] <= arm["n_trials"] + 2
    best = rep["tolerances"][0]["members"][0]
    assert best["score"] == pytest.approx(max(r_["score"] for r_ in arm["leaderboard"] if r_["feasible"]))
    widest = rep["tolerances"][-1]
    rows = (widest["disagreement"] or {}).get("rows", [])
    assert widest["set_size"] >= 2 and rows  # many logistic regressions differ only a little
    for row in rows:  # each listed row points at its row of the uploaded table, with that row's outcome
        assert 1 <= row["table_row"] <= n and row["actual"] == df.churn.iloc[row["table_row"] - 1]
        assert row["class"] == "yes" and 0 <= row["low"] <= row["high"] <= 1
    # served as stored, and plain JSON
    stored = storage.read_json(runner.run_dir(run_id) / "result.json")
    assert stored["arms"][0]["rashomon"] == rep
    json.dumps(rep, allow_nan=False)


def test_a_regression_run_reports_ranges_with_actual_values():
    client, h = _client()
    rng = np.random.RandomState(1)
    n = 260
    size = rng.uniform(30, 200, n).round(1)
    df = pd.DataFrame(dict(size=size, rooms=rng.randint(1, 6, n),
                           price=(2000 * size + rng.normal(0, 30000, n)).round(0)))
    ds = _upload(client, h, df, "homes.csv")
    r = client.post("/api/runs", headers=h, json=dict(dataset_id=ds, target="price",
                                                      arms=[_plan("rmse", ["ridge", "knn"])]))
    st = _wait(client, h, r.json()["id"])
    assert st["status"]["state"] == "done", st["status"]
    rep = st["result"]["arms"][0]["rashomon"]
    _check_shape(rep, "rmse", "regression")
    assert "classes" not in rep and rep["tolerances"][0]["threshold"]["direction"] == "at most"
    for t in rep["tolerances"]:
        d = t["disagreement"]
        if d is None:
            continue
        assert d["target_std"] > 0 and d["range_median"] <= d["range_p90"]
        for row in d["rows"]:
            assert row["actual"] == pytest.approx(df.price.iloc[row["table_row"] - 1])


def test_results_stored_before_the_report_still_load(studio_home):
    client, h = _client()
    folder = studio_home / "runs" / "run_20260101-000000_abcdef"
    folder.mkdir(parents=True)
    spec = dict(id=folder.name, created=1.0, dataset_id="ds_x", dataset_name="old.csv", target="y", arms=[{"title": "a"}])
    arm = dict(title="a", metric="roc_auc", metrics={"roc_auc": 0.8}, ci=[0.7, 0.9], leaderboard=[], ensemble=[])
    storage.write_json(folder / "spec.json", spec)
    storage.write_json(folder / "status.json", dict(state="done"))
    storage.write_json(folder / "result.json", dict(arms=[arm], comparisons=[], prep_log=[], best_arm=0,
                                                    best_summary=dict(metric="roc_auc", score=0.8)))
    got = client.get(f"/api/runs/{folder.name}", headers=h)
    assert got.status_code == 200 and "rashomon" not in got.json()["result"]["arms"][0]
    assert [r["id"] for r in client.get("/api/runs", headers=h).json()] == [folder.name]


def test_experiments_have_no_report():
    client, h = _client()
    rng = np.random.RandomState(2)
    df = pd.DataFrame(dict(a=rng.randn(120), b=rng.randn(120)))
    df["y"] = np.where(df.a + 0.3 * rng.randn(120) > 0, "p", "q")
    ds = _upload(client, h, df, "exp.csv")
    plan = _plan("roc_auc", ["logreg"], budget=3)
    r = client.post("/api/runs", headers=h, json=dict(dataset_id=ds, target="y", arms=[plan, dict(plan, title="q")],
                                                      protocol=dict(scheme="repeated_cv", repeats=1, folds=2)))
    st = _wait(client, h, r.json()["id"])
    assert st["status"]["state"] == "done", st["status"]
    assert st["result"]["kind"] == "experiment" and all("rashomon" not in a for a in st["result"]["arms"])


def test_a_report_that_cannot_be_made_leaves_the_results_alone():
    class Broken:
        task = "classification"

        def rashomon_report(self):
            raise RuntimeError("no candidates")
    assert runner.rashomon(Broken(), np.arange(3), ["a", "b", "c"]) is None
