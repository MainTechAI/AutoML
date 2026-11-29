"""Regression tests for the issues found in the review of PRs #71-#93 (one test per issue)."""
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from automl_studio import connectors, runner, storage  # noqa: E402


@pytest.fixture(autouse=True)
def studio_home(tmp_path, monkeypatch):
    monkeypatch.setenv("AUTOML_STUDIO_HOME", str(tmp_path / "studio"))
    yield tmp_path / "studio"


def _client():
    from automl_studio import server
    return server, TestClient(server.app), {"x-studio-token": server.TOKEN}


# ----------------------------------------------------------------------------- static files
def test_static_route_never_serves_files_outside_static(tmp_path):
    server, client, _ = _client()
    secret = tmp_path / "secret.txt"
    secret.write_text("TOP SECRET", encoding="utf-8")
    assert server._static_file(str(secret)) is None  # absolute path (on Windows "C:/..." replaced STATIC)
    assert server._static_file(secret.as_posix()) is None
    assert server._static_file("../server.py") is None
    assert server._static_file("assets/../../server.py") is None
    for url in ("/" + secret.as_posix(), "/" + str(secret), "/..%2Fserver.py"):
        r = client.get(url)
        assert "TOP SECRET" not in r.text and "import" not in r.text[:200], url
    if (server.STATIC / "index.html").exists():
        assert server._static_file("index.html") == (server.STATIC / "index.html").resolve()


def test_invalid_run_id_is_a_400_not_a_500():
    _, client, h = _client()
    assert client.get("/api/runs/..%5Cevil", headers=h).status_code in (400, 404)
    assert client.get("/api/runs/bad$id", headers=h).status_code == 400


# ----------------------------------------------------------------------------- JSON with NaN
def test_write_json_turns_nan_into_null_and_leaves_no_temp_files(tmp_path):
    path = tmp_path / "r.json"
    storage.write_json(path, dict(ci=[float("nan"), float("inf")], ok=1.5, nested={"x": np.float64("nan")}))
    data = json.loads(path.read_text(encoding="utf-8"))  # strict parsers reject NaN
    assert data == dict(ci=[None, None], ok=1.5, nested={"x": None})
    assert [p.name for p in tmp_path.iterdir()] == ["r.json"]


def test_bootstrap_without_enough_classes_has_no_interval():
    def needs_both_classes(idx):
        raise ValueError("only one class")
    assert runner._boot_ci(needs_both_classes, 10, np.random.default_rng(0)) == (None, None)


def test_run_with_a_missing_interval_still_loads():
    _, client, h = _client()
    folder = storage.home() / "runs" / "run_nan"
    folder.mkdir(parents=True)
    storage.write_json(folder / "spec.json", dict(arms=[]))
    storage.write_json(folder / "status.json", dict(state="done"))
    storage.write_json(folder / "result.json", dict(arms=[dict(ci=[float("nan"), float("nan")])], best_arm=0))
    r = client.get("/api/runs/run_nan", headers=h)
    assert r.status_code == 200 and r.json()["result"]["arms"][0]["ci"] == [None, None]


# ----------------------------------------------------------------------------- connectors
def test_url_source_drops_credentials_and_query():
    src = connectors.UrlConnector().source(dict(url="https://alice:SuperSecret123@example.com:8443/d.csv?sig=abc#x"), None)
    assert src["url"] == "https://example.com:8443/d.csv"
    assert "SuperSecret" not in json.dumps(src) and "alice" not in json.dumps(src)
    assert connectors.public_url("http://[::1]:8000/a.csv") == "http://[::1]:8000/a.csv"
    store = connectors.CONNECTORS["object_store"]
    assert store.source(dict(path="https://bob:pw@host/x.parquet"), None)["path"] == "https://host/x.parquet"
    assert store.source(dict(path="s3://bucket/x.csv"), None)["path"] == "s3://bucket/x.csv"


# ----------------------------------------------------------------------------- thresholds
def test_studio_threshold_only_for_probability_metrics():
    clf = SimpleNamespace(metric="accuracy", classes_=np.array(["a", "b"]), threshold_=None,
                          ensemble_=[(1.0, SimpleNamespace(oof=np.array([[0.9, 0.1], [0.2, 0.8]])))])
    assert runner._choose_threshold(clf, pd.Series(["a", "b"])) is None
    assert clf.threshold_ is None  # accuracy keeps the 0.5 cut-off


# ----------------------------------------------------------------------------- experiments
def test_experiment_log_loss_counts_wins_for_the_lower_loss():
    plans = [dict(title="A"), dict(title="B")]
    scores = [[0.50, 0.52, 0.49], [0.20, 0.22, 0.21]]  # log loss: B is better on every split
    arms, comps, best = runner.summarise_experiment(plans, scores, [0.69] * 3, "log_loss", 800, 200)
    assert comps[0]["wins"] == 3 and comps[0]["losses"] == 0
    assert best == 1


def test_experiment_best_arm_counts_failed_splits():
    plans = [dict(title="Reliable"), dict(title="Flaky")]
    scores = [[0.90, 0.70, 0.70], [0.85, None, None]]  # Flaky's mean over what it finished is higher
    prior = [0.5, 0.5, 0.5]  # ROC AUC of the class-frequency predictor
    arms, comps, best = runner.summarise_experiment(plans, scores, prior, "roc_auc", 800, 200)
    assert best == 0
    assert math.isclose(arms[1]["mean_with_failures"], (0.85 + 0.5 + 0.5) / 3)
    assert arms[1]["mean"] == pytest.approx(0.85) and arms[1]["failures"] == 2


# ----------------------------------------------------------------------------- engine
def _small_binary(n=240, seed=0):
    rng = np.random.RandomState(seed)
    X = pd.DataFrame(dict(a=rng.randn(n), b=rng.randn(n), c=rng.choice(["x", "y", "z"], n)))
    y = (X.a + 0.5 * X.b + rng.randn(n) * 0.5 > 0).astype(int)
    return X, y


@pytest.mark.parametrize("models,forbidden", [(["logreg"], "stack_lgbm"), (["hist_gb", "random_forest"], "stack_")])
def test_stacking_respects_the_models_restriction(models, forbidden):
    pytest.importorskip("lightgbm")
    from automl_v2 import AutoMLClassifier
    X, y = _small_binary()
    # Long enough that the stackers are built after the search (on master, models=["logreg"] then shipped LightGBM).
    clf = AutoMLClassifier(time_budget=15, models=models, n_jobs=2, random_state=0).fit(X, y)
    used = set(clf.leaderboard_.model)
    assert not any(m.startswith(forbidden) for m in used), used
    assert all(r.model in models for _, r in clf.ensemble_)


def test_learned_portfolio_falls_back_to_defaults_for_uncovered_families():
    from automl_v2 import AutoMLClassifier
    from automl_v2.spaces import default_registry
    portfolio = json.loads((Path(__file__).parents[1] / "automl_v2" / "portfolio.json").read_text())["portfolio"]
    reg = default_registry()
    missing = [m for m in reg if m not in {p["model"] for p in portfolio}]
    if not missing:
        pytest.skip("every family is in the learned portfolio")
    fam = missing[0]
    clf = AutoMLClassifier(models=[fam], portfolio="learned")
    clf.registry_ = {fam: reg[fam]}
    assert clf._portfolio([fam]) == [(fam, p) for p in reg[fam].portfolio]
    clf_all = AutoMLClassifier(portfolio="learned")  # without models= the benchmarked portfolio is unchanged
    clf_all.registry_ = reg
    assert len(clf_all._portfolio(list(reg))) == sum(p["model"] in reg for p in portfolio)


# ----------------------------------------------------------------------------- hosted interface (CORS)
def test_hosted_origin_gets_cors_but_still_needs_the_token():
    server, client, h = _client()
    origin = server.DEFAULT_HOSTED_ORIGIN
    pre = client.options("/api/health", headers={"origin": origin, "access-control-request-method": "GET",
                                                 "access-control-request-private-network": "true"})
    assert pre.status_code == 204 and pre.headers["access-control-allow-origin"] == origin
    assert pre.headers["access-control-allow-private-network"] == "true"
    no_token = client.get("/api/health", headers={"origin": origin})
    assert no_token.status_code == 401 and no_token.headers["access-control-allow-origin"] == origin
    ok = client.get("/api/health", headers=dict(h, origin=origin))
    assert ok.status_code == 200 and ok.headers["access-control-allow-origin"] == origin


def test_other_websites_are_refused_and_get_no_cors():
    server, client, h = _client()
    r = client.get("/api/health", headers=dict(h, origin="https://evil.example"))
    assert r.status_code == 403 and "access-control-allow-origin" not in r.headers
    pre = client.options("/api/health", headers={"origin": "https://evil.example", "access-control-request-method": "GET"})
    assert pre.status_code == 403
    local = client.get("/api/health", headers=dict(h, origin="http://127.0.0.1:8765"))  # the studio's own page
    assert local.status_code == 200 and "access-control-allow-origin" not in local.headers
    link = server.hosted_link(8765)
    assert link.startswith(server.DEFAULT_HOSTED_ORIGIN + "/#connect=http://127.0.0.1:8765&token=")
