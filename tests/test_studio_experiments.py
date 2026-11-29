"""Experiments: repeated cross-validation comparison with the corrected resampled t-test."""
import io
import time

import numpy as np
import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402
from scipy import stats  # noqa: E402

from automl_studio.runner import corrected_ttest  # noqa: E402
from test_studio import churn_frame  # noqa: E402


@pytest.fixture(autouse=True)
def studio_home(tmp_path, monkeypatch):
    monkeypatch.setenv("AUTOML_STUDIO_HOME", str(tmp_path / "studio"))


def test_corrected_ttest_matches_the_formula_and_is_wider_than_the_naive_test():
    d = np.array([0.010, 0.004, 0.012, -0.002, 0.008, 0.006, 0.011, 0.001, 0.009, 0.005])
    mean, p, (lo, hi) = corrected_ttest(d, n_train=800, n_test=200)
    se = np.sqrt((1 / 10 + 200 / 800) * d.var(ddof=1))
    assert np.isclose(mean, d.mean()) and np.isclose(p, 2 * stats.t.sf(abs(d.mean() / se), 9))
    naive_p = stats.ttest_1samp(d, 0).pvalue
    assert p > naive_p  # overlapping training sets: the naive test is overconfident
    assert lo < mean < hi
    assert corrected_ttest(np.zeros(5), 80, 20)[1] == 1.0


def test_experiment_runs_every_plan_on_every_split():
    from automl_studio import server
    client = TestClient(server.app)
    h = {"x-studio-token": server.TOKEN}
    buf = io.BytesIO()
    churn_frame(300).drop(columns=["cancel_date", "customer_id"]).to_csv(buf, index=False)
    ds = client.post("/api/datasets", headers=h, files={"file": ("c.csv", buf.getvalue(), "text/csv")}).json()
    base = dict(title="A", time_budget=4, metric="roc_auc", models=["logreg"], imbalance=None,
                max_model_bytes=None, max_predict_ms=None, warm_start=[])
    one = client.post("/api/runs", headers=h, json=dict(dataset_id=ds["id"], target="churn", arms=[base],
                                                        protocol=dict(scheme="repeated_cv")))
    assert one.status_code == 400  # an experiment compares at least two plans
    arms = [base, dict(base, title="B", models=["hist_gb"], metric="accuracy")]
    run_id = client.post("/api/runs", headers=h, json=dict(dataset_id=ds["id"], target="churn", arms=arms,
                                                           protocol=dict(scheme="repeated_cv", repeats=1, folds=3))).json()["id"]
    for _ in range(300):
        st = client.get(f"/api/runs/{run_id}", headers=h).json()
        if st["status"].get("state") in ("done", "failed"):
            break
        time.sleep(0.5)
    assert st["status"]["state"] == "done", st["status"]
    res = st["result"]
    assert res["kind"] == "experiment" and res["protocol"]["n_splits"] == 3
    assert all(len(a["scores"]) == 3 and a["metric"] == "roc_auc" for a in res["arms"])  # one metric for both
    c = res["comparisons"][0]
    assert 0 <= c["p_holm"] <= 1 and c["wins"] + c["losses"] <= 3
    assert res["arms"][0]["ci"][0] <= res["arms"][0]["mean"] <= res["arms"][0]["ci"][1]


def test_a_plan_failing_on_splits_does_not_stop_the_experiment():
    from automl_studio import server
    client = TestClient(server.app)
    h = {"x-studio-token": server.TOKEN}
    buf = io.BytesIO()
    churn_frame(240).drop(columns=["cancel_date", "customer_id"]).to_csv(buf, index=False)
    ds = client.post("/api/datasets", headers=h, files={"file": ("c.csv", buf.getvalue(), "text/csv")}).json()
    ok = dict(title="OK", time_budget=4, metric="roc_auc", models=["logreg"], imbalance=None,
              max_model_bytes=None, max_predict_ms=None, warm_start=[])
    impossible = dict(ok, title="Impossible", max_predict_ms=0.1)  # no model predicts a row in 0.1 ms
    run_id = client.post("/api/runs", headers=h, json=dict(dataset_id=ds["id"], target="churn", arms=[ok, impossible],
                                                           protocol=dict(scheme="repeated_cv", repeats=1, folds=2))).json()["id"]
    for _ in range(240):
        st = client.get(f"/api/runs/{run_id}", headers=h).json()
        if st["status"].get("state") in ("done", "failed"):
            break
        time.sleep(0.5)
    assert st["status"]["state"] == "done", st["status"]
    res = st["result"]
    assert res["arms"][1]["failures"] == 2 and res["arms"][1]["mean"] is None
    assert res["arms"][0]["mean"] is not None and res["comparisons"][0]["p_value"] is None
