"""Tests for AutoML Studio's backend (run: python -m pytest -q tests/test_studio.py). No network, no LLM keys."""
import io
import json
import time

import numpy as np
import pandas as pd
import pytest

fastapi = pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from automl_studio import assistant, presets, profiling, runner  # noqa: E402
from automl_studio.llm import Provider, ProviderConfig, ask, strict_schema  # noqa: E402


@pytest.fixture(autouse=True)
def studio_home(tmp_path, monkeypatch):
    monkeypatch.setenv("AUTOML_STUDIO_HOME", str(tmp_path / "studio"))
    yield tmp_path / "studio"


def churn_frame(n=400, seed=0):
    rng = np.random.RandomState(seed)
    tenure = rng.randint(1, 72, n)
    plan = rng.choice(["basic", "plus", "pro"], n)
    charges = rng.normal(60, 20, n).round(2)
    churn = (rng.rand(n) < 1 / (1 + np.exp(0.08 * tenure - 2 + (plan == "pro") * 1.0))).astype(int)
    return pd.DataFrame({
        "customer_id": [f"C{i:05d}" for i in range(n)],
        "tenure": tenure, "plan": plan, "monthly_charges": charges,
        "signup_date": pd.date_range("2020-01-01", periods=n, freq="D").strftime("%Y-%m-%d"),
        "country": "FI",
        "cancel_date": np.where(churn == 1, "2024-05-01", None),   # filled only after churn: leakage
        "churn": np.where(churn == 1, "yes", "no"),
    })


# ----------------------------------------------------------------------------- profiling
def test_profile_finds_id_constant_dates_and_leakage():
    prof = profiling.profile(churn_frame(), "churn")
    found = {(c["id"], c["column"]) for c in prof["checks"]}
    assert ("id_like", "customer_id") in found
    assert ("constant", "country") in found
    assert ("datetime", "signup_date") in found
    assert ("missing_leak", "cancel_date") in found or ("leakage", "cancel_date") in found
    assert prof["target"]["task"] == "binary"
    assert prof["checks"][0]["severity"] == "critical"  # critical issues come first


def test_profile_flags_regression_target_and_rare_classes():
    df = churn_frame()
    assert profiling.profile(df, "monthly_charges")["target"]["task"] == "regression"
    df["segment"] = ["a"] * 390 + ["b"] * 7 + ["c"] * 3
    ids = {c["id"] for c in profiling.profile(df, "segment")["checks"]}
    assert {"rare_classes", "imbalance"} <= ids


def test_llm_view_has_no_raw_values_unless_opted_in():
    df = churn_frame()
    prof = profiling.profile(df, "churn")
    private = json.dumps(profiling.llm_view(prof, df, share_samples=False))
    assert "C00001" not in private and "basic" not in private and "sample_rows" not in private
    shared = profiling.llm_view(prof, df, share_samples=True)
    assert "sample_rows" in shared and len(shared["sample_rows"]) == 5
    assert all("churn" not in row for row in shared["sample_rows"])  # sample rows never include the target


def test_apply_fixes():
    df = churn_frame()
    out, log = profiling.apply_fixes(df, "churn", [dict(action="drop_column", column="customer_id"),
                                                   dict(action="convert_datetime", column="signup_date")])
    assert "customer_id" not in out and "signup_date" not in out and "signup_date_year" in out
    assert "signup_date_dayofweek" in out  # column name preserved even though accessed via dt.day_of_week
    with pytest.raises(ValueError):
        profiling.apply_fixes(df, "churn", [dict(action="rm -rf", column="x")])


# ----------------------------------------------------------------------------- plans
def test_validate_plan_sanitises_llm_output():
    plan, notes = presets.validate_plan(dict(
        time_budget=5, metric="wizardry", models=["lightgbm", "transformer9000"], imbalance="magic",
        max_model_bytes="lots", warm_start=[
            dict(model="lightgbm", params_json='{"learning_rate": 0.05, "num_leaves": 63}'),
            dict(model="lightgbm", params_json="__import__('os')"),
            dict(model="random_forest", params={"n_estimators": 100}),  # not among the selected models
        ]))
    assert plan["time_budget"] == 10 and plan["metric"] == "roc_auc" and plan["models"] == ["lightgbm"]
    assert plan["imbalance"] is None and plan["max_model_bytes"] is None
    assert plan["warm_start"] == [dict(model="lightgbm", params={"learning_rate": 0.05, "num_leaves": 63})]
    assert len(notes) >= 6


def test_presets_follow_the_data():
    prof = profiling.profile(churn_frame(), "churn")
    ps = presets.presets(prof)
    assert {p["id"] for p in ps} == {"quick", "balanced", "thorough", "compact"}
    assert all(p["metric"] == "roc_auc" for p in ps) and sum(p["recommended"] for p in ps) == 1


# ----------------------------------------------------------------------------- LLM layer
def test_strict_schema_is_closed_and_inlined():
    schema = strict_schema(assistant.PlanOut)
    text = json.dumps(schema)
    assert "$ref" not in text and "$defs" not in text

    def walk(node):
        if isinstance(node, dict):
            if node.get("type") == "object" and "properties" in node:
                assert node["additionalProperties"] is False and set(node["required"]) == set(node["properties"])
            for v in node.values():
                walk(v)
        elif isinstance(node, list):
            for v in node:
                walk(v)
    walk(schema)


class FakeProvider(Provider):
    name, default_model, needs_key = "fake", "fake-1", False

    def __init__(self, answers):
        super().__init__(ProviderConfig(provider="fake"))
        self.answers, self.prompts = list(answers), []

    def complete_json(self, system, prompt, schema, max_tokens, effort):
        self.prompts.append(prompt)
        return self.answers.pop(0)


def test_ask_retries_once_with_the_validation_error():
    good = json.dumps(dict(action="drop_column", column="x"))
    p = FakeProvider(['{"action": "explode"}', good])
    assert ask(p, "sys", "prompt", assistant.Fix).column == "x"
    assert "did not match" in p.prompts[1]


def test_review_and_plan_with_a_fake_model():
    df = churn_frame()
    review = dict(summary="s", metric="roc_auc", metric_reason="r", questions=[], risks=[
        dict(title="leak", severity="critical", explanation="e", evidence="v",
             fix=dict(action="drop_column", column="cancel_date")),
        dict(title="ghost", severity="info", explanation="e", evidence="v",
             fix=dict(action="drop_column", column="not_a_column"))])
    out = assistant.review(FakeProvider([json.dumps(review)]), df, "churn")
    assert out["review"]["risks"][0]["fix"]["column"] == "cancel_date"
    assert out["review"]["risks"][1]["fix"]["action"] == "none"  # fixes may only touch real columns

    plan = dict(title="Churn plan", rationale="r", time_budget=120, metric="roc_auc", models=["lightgbm", "logreg"],
                imbalance=None, max_model_bytes=None, max_predict_ms=None, risks=[],
                warm_start=[dict(model="lightgbm", params_json='{"num_leaves": 15}', reason="small data")],
                fixes=[dict(action="drop_column", column="customer_id")])
    out = assistant.propose_plan(FakeProvider([json.dumps(plan)]), df, "churn")
    assert out["plan"]["models"] == ["lightgbm", "logreg"] and out["plan"]["warm_start"][0]["params"] == {"num_leaves": 15}
    assert out["fixes"] == [dict(action="drop_column", column="customer_id")]


def test_research_drops_invented_citations(monkeypatch):
    papers = [dict(id="oa:W1", title="Imbalanced tabular learning", year=2023, venue="J", citations=10, url="u",
                   abstract="a", authors=[])]
    monkeypatch.setattr(assistant.literature, "search", lambda q: (papers, []))
    report = dict(question="q", gaps=[], findings=[dict(claim="c", papers=["oa:W1", "oa:FAKE"], strength="weak")],
                  methods=[], protocol=dict(hypotheses=["h"], baselines=["b"], validation="v", primary_metric="roc_auc",
                                            statistical_test="t", minimum_effect="m", threats_to_validity=[]))
    out = assistant.research(FakeProvider([json.dumps(report)]), "q")
    assert out["report"]["findings"][0]["papers"] == ["oa:W1"] and out["citations_removed"] == 1


# ----------------------------------------------------------------------------- API end to end
def test_api_upload_profile_run_and_results(studio_home):
    from automl_studio import server
    client = TestClient(server.app)
    assert client.get("/api/health").status_code == 401  # token required
    h = {"x-studio-token": server.TOKEN}
    assert client.get("/api/health", headers=h).json()["ok"]
    assert client.get("/api/health", headers=dict(h, host="evil.example")).status_code == 403

    buf = io.BytesIO()
    churn_frame().to_csv(buf, index=False)
    ds = client.post("/api/datasets", headers=h, files={"file": ("churn.csv", buf.getvalue(), "text/csv")}).json()
    assert ds["n_rows"] == 400
    prof = client.get(f"/api/datasets/{ds['id']}/profile", params={"target": "churn"}, headers=h).json()
    fixes = [c["fix"] for c in prof["checks"] if c["fix"]]
    plan = dict(presets.presets(prof)[0], time_budget=10, models=["logreg", "hist_gb"])
    r = client.post("/api/runs", headers=h, json=dict(dataset_id=ds["id"], target="churn", fixes=fixes,
                                                      arms=[plan, dict(plan, title="Logistic only", models=["logreg"])]))
    run_id = r.json()["id"]
    for _ in range(240):
        st = client.get(f"/api/runs/{run_id}", headers=h).json()
        if st["status"].get("state") in ("done", "failed"):
            break
        time.sleep(0.5)
    assert st["status"]["state"] == "done", st["status"]
    res = st["result"]
    arm = res["arms"][0]
    assert 0.5 < arm["metrics"]["roc_auc"] <= 1 and arm["ci"][0] <= arm["metrics"]["roc_auc"] <= arm["ci"][1]
    assert 0 < arm["threshold"] < 1 and arm["metrics"]["f1"] > 0  # labels use an F1-optimal threshold, not 0.5
    assert "cancel_date" not in res["features"] and "customer_id" not in res["features"]  # fixes applied
    assert len(res["comparisons"]) == 1 and "p_holm" in res["comparisons"][0]
    events, _ = runner.read_events(run_id)
    assert any(e["type"] == "trial" for e in events) and events[-1]["type"] == "done"
    model = client.get(f"/api/runs/{run_id}/model/0", params={"token": server.TOKEN})
    assert model.status_code == 200 and len(model.content) == arm["size_bytes"]
    assert "transform" in client.get(f"/api/runs/{run_id}/script/0", headers=h).text
