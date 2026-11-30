"""The catalogue of scientific datasets (OpenML) and importing one (no network: the download cache is filled)."""
import pandas as pd
import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from automl_studio import storage  # noqa: E402


@pytest.fixture(autouse=True)
def studio_home(tmp_path, monkeypatch):
    monkeypatch.setenv("AUTOML_STUDIO_HOME", str(tmp_path / "studio"))
    yield tmp_path / "studio"


def _client():
    from automl_studio import server
    return server, TestClient(server.app), {"x-studio-token": server.TOKEN}


def test_catalog_lists_known_datasets_most_used_first_with_benchmark_scores():
    _, client, h = _client()
    ds = client.get("/api/catalog", headers=h).json()["datasets"]
    assert len(ds) >= 90
    assert [d["runs"] for d in ds] == sorted((d["runs"] for d in ds), reverse=True)  # popular first
    names = {d["name"] for d in ds}
    assert {"iris", "credit-g", "adult", "diabetes"} <= names
    suites = {s for d in ds for s in d["suites"]}
    assert suites == {"AutoML Benchmark", "OpenML-CC18", "Classic"}
    bench = [d for d in ds if d.get("benchmark")]
    assert len(bench) == 55 and all("AutoML Benchmark" in d["suites"] for d in bench)
    for d in ds:
        assert d["classes"] >= 2 and d["rows"] > 0 and d["target"] and d["parquet_url"].startswith("https://")
    b = next(d for d in bench if d["name"] == "credit-g")["benchmark"]
    assert b["metric"] == "roc_auc" and b["systems"] >= 10 and 0.5 < b["automl_v2"] <= b["best"] <= 1


def test_import_uses_the_target_drops_ignored_columns_and_records_the_source(studio_home):
    server, client, h = _client()
    entry = dict(next(d for d in server.catalog()["datasets"] if d["ignore"]))
    cache = studio_home / "cache" / "openml" / f"{entry['id']}.parquet"
    cache.parent.mkdir(parents=True)
    pd.DataFrame({entry["target"]: ["a", "b"] * 10, "x": range(20),
                  **{c: range(20) for c in entry["ignore"]}}).to_parquet(cache)
    r = client.post(f"/api/catalog/{entry['id']}/import", headers=h)
    assert r.status_code == 200, r.text
    meta, target = r.json()["dataset"], r.json()["target"]
    assert target == entry["target"] and meta["name"] == entry["name"]
    assert set(meta["columns"]) == {entry["target"], "x"}  # ignored columns gone
    assert meta["source"] == dict(connector="openml", url=entry["url"], openml_id=str(entry["id"]))
    assert len(storage.load_dataset(meta["id"])) == 20


def test_only_datasets_in_the_catalogue_can_be_imported():
    _, client, h = _client()
    assert client.post("/api/catalog/999999999/import", headers=h).status_code == 404
    assert client.post("/api/catalog/61/import").status_code == 401  # token required
