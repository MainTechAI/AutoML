"""The results page's "How the final model is built" (runner.composition) and the Run page's "the search is over"
event (arm_searched): stored with the run's results and served with them; results stored before them still load."""
import io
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


def _plan(metric, models, budget=8, title="p"):
    return dict(title=title, time_budget=budget, metric=metric, models=models, imbalance=None, max_model_bytes=None,
                max_predict_ms=None, warm_start=[])


def _check(comp, metric, task, leaderboard):
    assert comp["metric"] == metric and comp["task"] == task and comp["kind"] in ("single", "ensemble")
    assert set(comp) == {"task", "metric", "kind", "score", "final", "models"}
    assert sum(m["weight"] for m in comp["final"]) == pytest.approx(1.0)
    models = {m["trial"]: m for m in comp["models"]}
    for m in comp["models"]:
        assert set(m) == {"trial", "source", "family", "config", "score", "weight", "stacked", "reads", "level2",
                          "with_columns"}
        assert set(m["reads"]) <= set(models)
    # the blend's weights are the leaderboard's "In final model" column
    weights = {r["trial"]: r["ensemble_weight"] for r in leaderboard}
    for f in comp["final"]:
        if f["trial"] in weights:
            assert weights[f["trial"]] == pytest.approx(f["weight"])


def _events(run_id):
    return runner.read_events(run_id)[0]


def test_a_two_plan_run_stores_the_composition_and_says_when_each_search_is_over():
    client, h = _client()
    rng = np.random.RandomState(0)
    n = 300
    tenure = rng.randint(1, 72, n)
    df = pd.DataFrame(dict(tenure=tenure, charges=rng.normal(60, 20, n).round(2),
                           plan=rng.choice(["basic", "plus", "pro"], n),
                           churn=np.where(rng.rand(n) < 1 / (1 + np.exp(0.08 * tenure - 2)), "yes", "no")))
    ds = _upload(client, h, df, "churn.csv")
    arms = [_plan("roc_auc", ["logreg", "knn"], budget=6, title="a"), _plan("roc_auc", ["logreg"], budget=4, title="b")]
    run_id = client.post("/api/runs", headers=h, json=dict(dataset_id=ds, target="churn", arms=arms)).json()["id"]
    st = _wait(client, h, run_id)
    assert st["status"]["state"] == "done", st["status"]
    for arm in st["result"]["arms"]:
        _check(arm["composition"], "roc_auc", "classification", arm["leaderboard"])
    # per plan: start, its trials, "searched" (after the last trial, before the test), done; in that order
    kinds = [(e["type"], e.get("arm")) for e in _events(run_id) if e["type"] != "trial"]
    assert kinds == [("prepared", None), ("arm_start", 0), ("arm_searched", 0), ("arm_done", 0),
                     ("arm_start", 1), ("arm_searched", 1), ("arm_done", 1), ("done", None)]
    events = _events(run_id)
    for i, arm in enumerate(st["result"]["arms"]):
        searched = next(e for e in events if e["type"] == "arm_searched" and e["arm"] == i)
        trials = [e for e in events if e["type"] == "trial" and e["arm"] == i]
        assert searched["n_trials"] == arm["n_trials"] and searched["reason"] in ("time", "too_slow")
        assert searched["n_stacked"] == sum(e["number"] < 0 for e in trials)
        assert max(e["elapsed"] for e in trials) <= searched["elapsed"] <= arm["fit_seconds"] + 0.1
        assert all(e["t"] <= searched["t"] for e in trials)


def test_a_regression_run_stores_the_composition():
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
    arm = st["result"]["arms"][0]
    _check(arm["composition"], "rmse", "regression", arm["leaderboard"])
    assert arm["composition"]["score"] > 0  # an error, in the target's units


def test_results_stored_before_the_composition_still_load(studio_home):
    client, h = _client()
    folder = studio_home / "runs" / "run_20260101-000000_abcdef"
    folder.mkdir(parents=True)
    spec = dict(id=folder.name, created=1.0, dataset_id="ds_x", dataset_name="old.csv", target="y", arms=[{"title": "a"}])
    arm = dict(title="a", metric="roc_auc", metrics={"roc_auc": 0.8}, ci=[0.7, 0.9], leaderboard=[],
               ensemble=[dict(model="lightgbm", weight=1.0)])
    storage.write_json(folder / "spec.json", spec)
    storage.write_json(folder / "status.json", dict(state="done"))
    storage.write_json(folder / "result.json", dict(arms=[arm], comparisons=[], prep_log=[], best_arm=0,
                                                    best_summary=dict(metric="roc_auc", score=0.8)))
    got = client.get(f"/api/runs/{folder.name}", headers=h)
    assert got.status_code == 200 and "composition" not in got.json()["result"]["arms"][0]


def test_experiments_have_no_composition_but_say_when_each_search_is_over():
    client, h = _client()
    rng = np.random.RandomState(2)
    df = pd.DataFrame(dict(a=rng.randn(120), b=rng.randn(120)))
    df["y"] = np.where(df.a + 0.3 * rng.randn(120) > 0, "p", "q")
    ds = _upload(client, h, df, "exp.csv")
    plan = _plan("roc_auc", ["logreg"], budget=3)
    r = client.post("/api/runs", headers=h, json=dict(dataset_id=ds, target="y", arms=[plan, dict(plan, title="q")],
                                                      protocol=dict(scheme="repeated_cv", repeats=1, folds=2)))
    run_id = r.json()["id"]
    st = _wait(client, h, run_id)
    assert st["status"]["state"] == "done", st["status"]
    assert all("composition" not in a for a in st["result"]["arms"])
    searched = [(e["split"], e["arm"]) for e in _events(run_id) if e["type"] == "arm_searched"]
    assert searched == [(0, 0), (0, 1), (1, 0), (1, 1)]


def test_a_composition_that_cannot_be_made_leaves_the_results_alone():
    class Broken:
        def composition(self):
            raise RuntimeError("not fitted")
    assert runner.composition(Broken()) is None
