"""Several columns to predict: one model per target, run one after another, the other targets never as inputs."""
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


def _frame(n=400, seed=0):
    rng = np.random.RandomState(seed)
    a, b = rng.randn(n), rng.randn(n)
    return pd.DataFrame(dict(a=a, b=b, c=rng.choice(["x", "y", "z"], n), amount=rng.gamma(2, 50, n).round(2),
                             churn=np.where(a + rng.randn(n) * 0.3 > 0, "yes", "no"),
                             segment=np.where(b > 0.5, "high", np.where(b < -0.5, "low", "mid"))))


def _setup():
    from automl_studio import server
    client, h = TestClient(server.app), {"x-studio-token": server.TOKEN}
    buf = io.BytesIO()
    _frame().to_csv(buf, index=False)
    ds = client.post("/api/datasets", headers=h, files={"file": ("d.csv", buf.getvalue(), "text/csv")}).json()
    plan = dict(title="p", time_budget=10, metric="roc_auc", models=["logreg", "hist_gb"], imbalance=None,
                max_model_bytes=None, max_predict_ms=None, warm_start=[])
    return client, h, ds, plan


def _wait(client, h, run_id, states, timeout=180):
    for _ in range(int(timeout / 0.25)):
        st = client.get(f"/api/runs/{run_id}", headers=h).json()
        if st["status"].get("state") in states:
            return st
        time.sleep(0.25)
    raise AssertionError(st["status"])


def test_two_targets_run_one_after_another_without_each_other_as_inputs():
    client, h, ds, plan = _setup()
    r = client.post("/api/runs", headers=h, json=dict(dataset_id=ds["id"], target="churn", also=["segment"], arms=[plan]))
    assert r.status_code == 200, r.text
    body = r.json()
    first, second = body["group"]
    assert body["id"] == first and any("one model each" in n for n in body["notes"])
    spec1 = storage.read_json(runner.run_dir(first) / "spec.json")
    spec2 = storage.read_json(runner.run_dir(second) / "spec.json")
    assert spec1["group"] == spec2["group"] == [first, second] and spec1["group_targets"] == ["churn", "segment"]
    assert dict(action="drop_column", column="segment") in spec1["fixes"]
    assert dict(action="drop_column", column="churn") in spec2["fixes"]
    assert runner._PROCS[first] is runner._PROCS[second]  # one process: they never compete for the CPU
    st1 = _wait(client, h, first, ("done", "failed"))
    assert st1["status"]["state"] == "done", st1["status"]
    st2 = _wait(client, h, second, ("done", "failed"))
    assert st2["status"]["state"] == "done", st2["status"]
    assert st2["status"]["started"] >= st1["status"]["finished"] - 1  # one after another
    assert "segment" not in st1["result"]["features"] and "churn" not in st2["result"]["features"]
    assert st1["result"]["arms"][0]["classes"] == ["no", "yes"]
    assert st2["result"]["arms"][0]["classes"] == ["high", "low", "mid"]


def test_stopping_a_group_stops_the_targets_still_waiting_and_start_again_restarts_all():
    client, h, ds, plan = _setup()
    body = client.post("/api/runs", headers=h, json=dict(dataset_id=ds["id"], target="churn", also=["segment"],
                                                         arms=[dict(plan, time_budget=60)])).json()
    first, second = body["group"]
    _wait(client, h, first, ("running",))
    client.post(f"/api/runs/{first}/cancel", headers=h)
    assert runner.status(first)["state"] == "cancelled" and runner.status(second)["state"] == "cancelled"
    runner._PROCS[first].join(timeout=15)
    again = client.post(f"/api/runs/{second}/restart", headers=h).json()
    assert len(again["group"]) == 2 and again["id"] == again["group"][0]
    targets = [storage.read_json(runner.run_dir(r) / "spec.json")["target"] for r in again["group"]]
    assert targets == ["churn", "segment"]
    runner.cancel(again["id"])


def test_a_numeric_extra_target_is_predicted_as_a_number():
    client, h, ds, plan = _setup()
    r = client.post("/api/runs", headers=h, json=dict(dataset_id=ds["id"], target="churn", also=["amount"], arms=[plan]))
    assert r.status_code == 200, r.text
    first, second = r.json()["group"]
    spec1 = storage.read_json(runner.run_dir(first) / "spec.json")
    spec2 = storage.read_json(runner.run_dir(second) / "spec.json")
    assert spec1["task"] == "classification" and spec1["arms"][0]["metric"] == "roc_auc"
    assert spec2["task"] == "regression" and spec2["arms"][0]["metric"] == "rmse"
    assert spec2["arms"][0]["models"] == ["ridge", "hist_gb"]  # logistic regression becomes ridge regression
    assert any("“amount” is predicted as a number" in n for n in r.json()["notes"])
    runner.cancel(first)


def test_experiments_and_unknown_extra_targets_are_refused():
    client, h, ds, plan = _setup()
    r = client.post("/api/runs", headers=h, json=dict(dataset_id=ds["id"], target="churn", also=["segment"],
                                                      arms=[plan, dict(plan, title="q")],
                                                      protocol=dict(scheme="repeated_cv", repeats=2, folds=2)))
    assert r.status_code == 400 and "one target" in r.json()["detail"]
    r = client.post("/api/runs", headers=h, json=dict(dataset_id=ds["id"], target="churn", also=["nope"], arms=[plan]))
    assert r.status_code == 400
