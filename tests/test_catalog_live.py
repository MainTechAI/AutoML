"""Live check of the scientific datasets' download links (needs the internet; run weekly by
.github/workflows/catalog-links.yml, or locally with AUTOML_LIVE_TESTS=1). It exists because OpenML moved its file
server and every "Use" button broke without any change on our side."""
import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(os.environ.get("AUTOML_LIVE_TESTS") != "1", reason="live network test")
CATALOG = json.loads((Path(__file__).parents[1] / "automl_studio" / "catalog.json").read_text(encoding="utf-8"))["datasets"]


def test_every_openml_file_answers_over_valid_https():
    import httpx
    urls = [d["parquet_url"] for d in CATALOG if not d.get("download_url")]

    def status(url):
        try:
            return url, httpx.head(url, timeout=60, follow_redirects=True).status_code
        except httpx.HTTPError as e:  # a certificate error lands here
            return url, repr(e)
    with ThreadPoolExecutor(8) as pool:
        bad = [(u, s) for u, s in pool.map(status, urls) if s != 200]
    assert not bad, bad


@pytest.mark.parametrize("entry", [d for d in CATALOG if d.get("download_url")], ids=lambda d: d["id"])
def test_publisher_files_are_unchanged(entry):
    import httpx
    raw = httpx.get(entry["download_url"], timeout=300, follow_redirects=True).raise_for_status().content
    assert hashlib.sha256(raw).hexdigest() == entry["sha256"], "the publisher changed the file: rebuild the catalogue"


@pytest.mark.parametrize("dataset_id", ["31", "44960", "eia-recs-2020"])
def test_use_button_end_to_end(dataset_id, tmp_path, monkeypatch):
    """What the button does: download, cache, drop ignored columns, save the table with its target and task."""
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient
    monkeypatch.setenv("AUTOML_STUDIO_HOME", str(tmp_path))
    from automl_studio import server
    r = TestClient(server.app).post(f"/api/catalog/{dataset_id}/import", headers={"x-studio-token": server.TOKEN})
    assert r.status_code == 200, r.text
    entry = next(d for d in CATALOG if str(d["id"]) == dataset_id)
    body = r.json()
    assert body["target"] == entry["target"] in body["dataset"]["columns"] and body["task"] == entry["task"]
    assert body["dataset"]["n_rows"] == entry["rows"]
