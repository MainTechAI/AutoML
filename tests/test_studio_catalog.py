"""The catalogue of scientific datasets and importing one. No network here: downloads go through a fake transport
(tests/test_catalog_live.py checks the real links weekly)."""
import hashlib
import io
import re

import pandas as pd
import pytest

pytest.importorskip("fastapi")
import httpx  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from automl_studio import storage  # noqa: E402


@pytest.fixture(autouse=True)
def studio_home(tmp_path, monkeypatch):
    monkeypatch.setenv("AUTOML_STUDIO_HOME", str(tmp_path / "studio"))
    yield tmp_path / "studio"


def _client():
    from automl_studio import server
    return server, TestClient(server.app), {"x-studio-token": server.TOKEN}


def _parquet(df: pd.DataFrame) -> bytes:
    buf = io.BytesIO()
    df.to_parquet(buf)
    return buf.getvalue()


def _fake_web(monkeypatch, server, routes: dict, seen: list):
    """Downloads answered from `routes` ({url: bytes | Exception | json-able dict}); anything else is a 404."""
    def handler(request: httpx.Request):
        url = str(request.url)
        seen.append(url)
        answer = routes.get(url)
        if isinstance(answer, Exception):
            raise answer
        if isinstance(answer, dict):
            return httpx.Response(200, json=answer)
        return httpx.Response(200, content=answer) if answer is not None else httpx.Response(404)
    monkeypatch.setattr(server, "_http", lambda: httpx.Client(transport=httpx.MockTransport(handler), follow_redirects=True))


def _only(monkeypatch, server, entry):
    monkeypatch.setattr(server, "catalog", lambda: {"datasets": [entry]})


def test_catalog_lists_known_datasets_most_used_first_with_benchmark_scores():
    _, client, h = _client()
    ds = client.get("/api/catalog", headers=h).json()["datasets"]
    assert len(ds) >= 120
    assert [d["runs"] for d in ds] == sorted((d["runs"] for d in ds), reverse=True)  # popular first
    names = {d["name"] for d in ds}
    assert {"iris", "credit-g", "adult", "diabetes", "california_housing", "energy_efficiency"} <= names
    suites = {s for d in ds for s in d["suites"]}
    assert suites == {"AutoML Benchmark", "OpenML-CC18", "OpenML-CTR23", "Classic", "Residential energy"}
    bench = [d for d in ds if d.get("benchmark")]
    assert len(bench) == 55 and all("AutoML Benchmark" in d["suites"] for d in bench)
    for d in ds:
        assert d["task"] in ("classification", "regression") and d["rows"] > 0 and d["target"]
        assert (d["classes"] >= 2) == (d["task"] == "classification")
        url = d.get("download_url") or d["parquet_url"]
        assert url.startswith("https://") and "data.openml.org" not in url  # that host's certificate is wrong now
    assert sum("OpenML-CTR23" in d["suites"] for d in ds) >= 30
    assert all(d["task"] == "regression" for d in ds if "OpenML-CTR23" in d["suites"])
    b = next(d for d in bench if d["name"] == "credit-g")["benchmark"]
    assert b["metric"] == "roc_auc" and b["systems"] >= 10 and 0.5 < b["automl_v2"] <= b["best"] <= 1


def test_residential_energy_collection():
    server, client, h = _client()
    energy = [d for d in client.get("/api/catalog", headers=h).json()["datasets"] if "Residential energy" in d["suites"]]
    assert {d["name"] for d in energy} >= {"energy_efficiency", "appliances_energy_prediction",
                                           "RECS 2020 home electricity use", "ResStock 2024 New York homes (simulated)"}
    assert all(d["task"] == "regression" for d in energy)
    external = [d for d in energy if d.get("download_url")]
    assert {d["source"] for d in external} == {"U.S. EIA", "NREL"}
    for d in external:
        assert re.fullmatch(r"[0-9a-f]{64}", d["sha256"]) and d["licence"] and d["cite"]
    recs = next(d for d in external if d["id"] == "eia-recs-2020")
    for leak in ("DOLLAREL", "KWHSPH", "BTUEL", "TOTALBTU", "ZKWH", "NWEIGHT", "NWEIGHT12", "DOEID", "ELXBTU"):
        assert re.search(recs["ignore_regex"], leak), leak  # energy amounts, costs, flags, weights, IDs: dropped
    for kept in ("TOTSQFT_EN", "HDD65", "NHSLDMEM", "TYPEHUQ"):
        assert not re.search(recs["ignore_regex"], kept), kept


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
    assert target == entry["target"] and meta["name"] == entry["name"] and r.json()["task"] == "classification"
    assert set(meta["columns"]) == {entry["target"], "x"}  # ignored columns gone
    assert meta["source"] == dict(connector="openml", url=entry["url"], openml_id=str(entry["id"]))
    assert len(storage.load_dataset(meta["id"])) == 20


def test_old_openml_address_is_moved_to_the_current_host(monkeypatch):
    """The bug users hit: data.openml.org now presents a certificate for another name. The legacy address in an
    older catalogue is rewritten to openml.org before downloading, so the broken host is never contacted."""
    server, client, h = _client()
    df = pd.DataFrame({"class": ["good", "bad"] * 5, "x": range(10)})
    _only(monkeypatch, server, dict(id=31, name="credit-g", target="class", ignore=[], url="https://www.openml.org/d/31",
                                    parquet_url="https://data.openml.org/datasets/0000/0031/dataset_31.pq"))
    seen = []
    _fake_web(monkeypatch, server, {
        "https://data.openml.org/datasets/0000/0031/dataset_31.pq": httpx.ConnectError("CERTIFICATE_VERIFY_FAILED"),
        "https://openml.org/datasets/0000/0031/dataset_31.pq": _parquet(df)}, seen)
    r = client.post("/api/catalog/31/import", headers=h)
    assert r.status_code == 200, r.text
    assert seen == ["https://openml.org/datasets/0000/0031/dataset_31.pq"]
    assert r.json()["dataset"]["n_rows"] == 10
    client.post("/api/catalog/31/import", headers=h)  # the second import comes from the cache
    assert len(seen) == 1


def test_a_moved_file_is_found_through_the_openml_api(monkeypatch):
    server, client, h = _client()
    df = pd.DataFrame({"y": [1.5, 2.5] * 5, "x": range(10)})
    _only(monkeypatch, server, dict(id=44960, name="energy_efficiency", task="regression", target="y", ignore=[],
                                    url="https://www.openml.org/d/44960",
                                    parquet_url="https://openml.org/datasets/0004/44960/dataset_44960.pq"))
    seen = []
    _fake_web(monkeypatch, server, {
        "https://openml.org/api/v1/json/data/44960": {"data_set_description": {
            "parquet_url": "https://openml.org/files/new-place/44960.pq"}},
        "https://openml.org/files/new-place/44960.pq": _parquet(df)}, seen)
    r = client.post("/api/catalog/44960/import", headers=h)
    assert r.status_code == 200, r.text
    assert r.json()["task"] == "regression" and seen[-1] == "https://openml.org/files/new-place/44960.pq"


def test_a_failed_download_says_which_hosts_failed_and_leaves_no_partial_file(monkeypatch, studio_home):
    server, client, h = _client()
    _only(monkeypatch, server, dict(id=31, name="credit-g", target="class", ignore=[], url="https://www.openml.org/d/31",
                                    parquet_url="https://openml.org/datasets/0000/0031/dataset_31.pq"))
    _fake_web(monkeypatch, server, {"https://openml.org/datasets/0000/0031/dataset_31.pq": httpx.ConnectError("offline"),
                                    "https://openml.org/api/v1/json/data/31": httpx.ConnectError("offline")}, [])
    r = client.post("/api/catalog/31/import", headers=h)
    assert r.status_code == 502
    assert "OpenML" in r.json()["detail"] and "openml.org" in r.json()["detail"] and "offline" in r.json()["detail"]
    assert not list((studio_home / "cache" / "openml").glob("*"))


def _external(raw: bytes, **kw):
    return dict(dict(id="eia-recs-2020", name="RECS 2020 home electricity use", task="regression", target="KWH",
                     source="U.S. EIA", url="https://www.eia.gov/consumption/residential/data/2020/",
                     download_url="https://www.eia.gov/recs.csv", format="csv", ignore=[],
                     ignore_regex=r"^(DOEID|KWH.*|DOL.*)$", sha256=hashlib.sha256(raw).hexdigest()), **kw)


def test_a_dataset_from_its_publisher_is_checked_and_its_leaking_columns_dropped(monkeypatch):
    server, client, h = _client()
    raw = b"DOEID,TOTSQFT_EN,HDD65,KWHSPH,DOLLAREL,KWH\n1,1200,5000,800,900,9000\n2,2400,3000,1500,1800,15000\n"
    _only(monkeypatch, server, _external(raw))
    seen = []
    _fake_web(monkeypatch, server, {"https://www.eia.gov/recs.csv": raw}, seen)
    r = client.post("/api/catalog/eia-recs-2020/import", headers=h)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["target"] == "KWH" and body["task"] == "regression"
    assert body["dataset"]["columns"] == ["TOTSQFT_EN", "HDD65", "KWH"]  # ID, end uses and costs dropped; target kept
    assert body["dataset"]["source"] == dict(connector="catalog", url="https://www.eia.gov/consumption/residential/data/2020/",
                                             catalog_id="eia-recs-2020", name="U.S. EIA")
    assert seen == ["https://www.eia.gov/recs.csv"]  # no OpenML lookups for a publisher's file


def test_a_changed_publisher_file_is_refused(monkeypatch, studio_home):
    server, client, h = _client()
    _only(monkeypatch, server, _external(b"KWH\n1\n"))
    _fake_web(monkeypatch, server, {"https://www.eia.gov/recs.csv": b"KWH\n2\n"}, [])
    r = client.post("/api/catalog/eia-recs-2020/import", headers=h)
    assert r.status_code == 502 and "checksum" in r.json()["detail"]
    assert not list((studio_home / "cache" / "datasets").glob("*"))


def test_only_datasets_in_the_catalogue_can_be_imported():
    _, client, h = _client()
    assert client.post("/api/catalog/999999999/import", headers=h).status_code == 404
    assert client.post("/api/catalog/not-a-dataset/import", headers=h).status_code == 404
    assert client.post("/api/catalog/61/import").status_code == 401  # token required
