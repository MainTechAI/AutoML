"""Regression in the studio: numeric targets are checked, planned, run, scored and exported as numbers."""
import io
import time

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from automl_studio import presets, profiling, runner  # noqa: E402


@pytest.fixture(autouse=True)
def studio_home(tmp_path, monkeypatch):
    monkeypatch.setenv("AUTOML_STUDIO_HOME", str(tmp_path / "studio"))
    yield tmp_path / "studio"


def _frame(n=500, seed=0):
    rng = np.random.RandomState(seed)
    size = rng.uniform(30, 200, n).round(1)
    rooms = rng.randint(1, 6, n)
    area = rng.choice(["centre", "suburb", "village"], n)
    price = 2000 * size + 15000 * rooms + np.where(area == "centre", 80000, 0) + rng.normal(0, 20000, n)
    return pd.DataFrame(dict(size=size, rooms=rooms, area=area, price=price.round(0),
                             price_k=(price / 1000).round(1),  # a leak: the target itself, in thousands
                             listing=[f"L{i:05d}" for i in range(n)]))


def test_profile_reads_a_numeric_target_as_a_number_and_describes_it():
    prof = profiling.profile(_frame(), "price")
    t = prof["target"]
    assert t["task"] == "regression" and t["numeric"] and t["suggested_task"] == "regression"
    assert t["n_classes"] == 0 and t["classes"] == []
    s = t["stats"]
    assert s["min"] <= s["q1"] <= s["median"] <= s["q3"] <= s["max"]
    assert sum(s["histogram"]["counts"]) == 500 and len(s["histogram"]["edges"]) == len(s["histogram"]["counts"]) + 1
    assert not any(c["severity"] == "critical" and not c["fix"] for c in prof["checks"])  # nothing blocks
    leak = [c for c in prof["checks"] if c["id"] == "leakage"]
    assert [c["column"] for c in leak] == ["price_k"] and "R²" in leak[0]["detail"]


def test_task_override_both_ways():
    df = _frame()
    as_classes = profiling.profile(df, "price", "classification")["target"]
    assert as_classes["task"] == "multiclass" and as_classes["suggested_task"] == "regression"
    rooms = profiling.profile(df, "rooms")["target"]  # five values: categories by default
    assert rooms["task"] == "multiclass" and rooms["numeric"]
    assert profiling.profile(df, "rooms", "regression")["target"]["task"] == "regression"
    text = profiling.profile(df, "area", "regression")
    assert text["target"]["task"] == "multiclass" and any(c["id"] == "not_numeric" for c in text["checks"])


def test_presets_and_plan_validation_for_regression():
    prof = profiling.profile(_frame(), "price")
    plans = presets.presets(prof)
    assert all(p["metric"] == "rmse" and p["imbalance"] is None and p["task"] == "regression" for p in plans)
    quick = next(p for p in plans if p["id"] == "quick")
    assert "ridge" in quick["models"] and "logreg" not in quick["models"]
    plan, notes = presets.validate_plan(dict(quick, metric="roc_auc", imbalance="smote", models=["logreg", "ridge"]),
                                        0, "regression")
    assert plan["metric"] == "rmse" and plan["imbalance"] is None and plan["models"] == ["ridge"]
    assert len(notes) == 3
    names = {m["name"]: m["title"] for m in presets.available_models("regression")}
    assert names["ridge"] == "Ridge regression" and names["dummy"] == "Baseline (the mean)"


def _wait(client, h, run_id, timeout=240):
    for _ in range(int(timeout / 0.5)):
        st = client.get(f"/api/runs/{run_id}", headers=h).json()
        if st["status"].get("state") in ("done", "failed"):
            return st
        time.sleep(0.5)
    raise AssertionError(st["status"])


def test_a_regression_run_end_to_end():
    from automl_studio import server
    client, h = TestClient(server.app), {"x-studio-token": server.TOKEN}
    buf = io.BytesIO()
    _frame().drop(columns=["price_k"]).to_csv(buf, index=False)
    ds = client.post("/api/datasets", headers=h, files={"file": ("homes.csv", buf.getvalue(), "text/csv")}).json()
    plans = client.get("/api/presets", headers=h, params=dict(dataset_id=ds["id"], target="price")).json()
    plan = dict(next(p for p in plans if p["id"] == "quick"), time_budget=12, models=["ridge", "hist_gb"])
    r = client.post("/api/runs", headers=h, json=dict(dataset_id=ds["id"], target="price", arms=[plan, dict(plan, title="b", models=["ridge"])],
                                                      fixes=[dict(action="drop_column", column="listing")]))
    assert r.status_code == 200, r.text
    st = _wait(client, h, r.json()["id"])
    assert st["status"]["state"] == "done", st["status"]
    res = st["result"]
    assert res["task"] == "regression" and res["best_summary"]["metric"] == "rmse"
    a = res["arms"][0]
    assert set(a["metrics"]) == {"rmse", "mae", "r2"} and a["metrics"]["r2"] > 0.8
    assert 0 < a["ci"][0] <= a["metrics"]["rmse"] <= a["ci"][1]  # shown as a positive error, lower is better
    assert a["confusion"] is None and a["classes"] == [] and a["threshold"] is None
    assert len(a["fit"]["actual"]) == len(a["fit"]["predicted"]) == res["n_test"]
    assert a["fit"]["errors"]["median"] <= a["fit"]["errors"]["p90"] <= a["fit"]["errors"]["max"]
    assert all(r_["score"] > 0 for r_ in a["leaderboard"])  # RMSE shown positive
    assert a["importance"] and a["importance"][0]["feature"] in ("size", "area")
    base = {b["id"]: b for b in a["baselines"]}
    assert set(base) == {"random", "mean", "median", "linear", "tree"}
    assert base["mean"]["better"] and base["random"]["better"] and base["mean"]["score"] > a["metrics"]["rmse"]
    c = res["comparisons"][0]
    assert c["better"] in (True, False, None) and c["ci"] is not None
    script = client.get(f"/api/runs/{r.json()['id']}/script/0", headers=h).text
    assert "the predicted number" in script and "predict_proba" not in script
    import joblib
    m = joblib.load(runner.run_dir(r.json()["id"]) / "model_0.joblib")
    assert m.predict(pd.DataFrame(dict(size=[100.0], rooms=[3], area=["centre"])))[0] > 200000


def test_a_regression_experiment():
    from automl_studio import server
    client, h = TestClient(server.app), {"x-studio-token": server.TOKEN}
    buf = io.BytesIO()
    _frame(300).drop(columns=["price_k", "listing"]).to_csv(buf, index=False)
    ds = client.post("/api/datasets", headers=h, files={"file": ("homes.csv", buf.getvalue(), "text/csv")}).json()
    plan = dict(title="a", time_budget=4, metric="mae", models=["ridge"], imbalance=None, max_model_bytes=None,
                max_predict_ms=None, warm_start=[])
    r = client.post("/api/runs", headers=h, json=dict(dataset_id=ds["id"], target="price",
                                                      arms=[plan, dict(plan, title="b", models=["dummy"])],
                                                      protocol=dict(scheme="repeated_cv", repeats=1, folds=3)))
    assert r.status_code == 200, r.text
    st = _wait(client, h, r.json()["id"])
    assert st["status"]["state"] == "done", st["status"]
    res = st["result"]
    assert res["kind"] == "experiment" and res["task"] == "regression"
    ridge, dummy = res["arms"]
    assert ridge["mean"] < dummy["mean"]  # MAE: lower is better
    assert res["best_arm"] == 0 and res["comparisons"][0]["better"] is False  # the baseline is worse
