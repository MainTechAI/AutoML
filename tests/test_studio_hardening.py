"""Security hardening of the studio server (see SECURITY.md): host names, browser headers, SQLite read-only, settings."""
import os
import sqlite3
import subprocess
import sys

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402


@pytest.fixture()
def studio(tmp_path, monkeypatch):
    monkeypatch.setenv("AUTOML_STUDIO_HOME", str(tmp_path / "home"))
    from automl_studio import server
    return server, TestClient(server.app), {"x-studio-token": server.TOKEN}


def test_a_running_studio_answers_only_to_localhost_names():
    env = {k: v for k, v in os.environ.items() if k != "AUTOML_STUDIO_TEST_HOST"}
    out = subprocess.run([sys.executable, "-c", "from automl_studio import server; print(sorted(server.ALLOWED_HOSTS))"],
                         capture_output=True, text=True, env=env, check=True).stdout
    assert out.strip() == "['127.0.0.1', 'localhost']"  # "testserver" only exists for the tests (conftest.py)


def test_other_host_names_are_refused_and_case_does_not_matter(studio):
    server, client, h = studio
    assert client.get("/", headers={"host": "evil.example"}).status_code == 403
    assert client.get("/api/ping", headers={**h, "host": "evil.example:8765"}).status_code == 403
    assert client.get("/api/ping", headers={**h, "host": "LOCALHOST:8765"}).status_code == 200


@pytest.mark.parametrize("path", ["/", "/data", "/api/ping", "/api/nothing-here"])
def test_every_response_restricts_what_the_page_may_do(studio, path):
    server, client, h = studio
    r = client.get(path, headers=h)
    csp = r.headers["content-security-policy"]
    for rule in ("default-src 'self'", "script-src 'self'", "connect-src 'self'", "frame-ancestors 'none'",
                 "base-uri 'none'", "object-src 'none'"):
        assert rule in csp
    assert "unsafe-eval" not in csp and "script-src 'self' 'unsafe-inline'" not in csp
    assert r.headers["x-frame-options"] == "DENY"
    assert r.headers["x-content-type-options"] == "nosniff"
    assert r.headers["referrer-policy"] == "no-referrer"


def test_the_page_with_the_token_is_not_cached(studio):
    server, client, _ = studio
    r = client.get("/")
    if server.TOKEN in r.text:  # the web UI is built
        assert r.headers["cache-control"] == "no-store"


def test_a_sqlite_file_name_cannot_switch_off_read_only(tmp_path, monkeypatch):
    pytest.importorskip("sqlalchemy")
    from automl_studio import connectors
    monkeypatch.chdir(tmp_path)
    db = sqlite3.connect("real.db")
    db.execute("create table t (a, b)")
    db.execute("insert into t values (1, 2)")
    db.commit()
    db.close()
    sql = connectors.get("sql")
    assert sql.tables({"url": "sqlite:///real.db"}) == ["t"]
    assert sql.read({"url": "sqlite:///real.db"}, "t", 10).shape == (1, 2)
    # "?mode=rwc&" inside the file name used to become the URI's options: the file was opened for writing and
    # created when missing. Quoted, it is only a file that does not exist.
    with pytest.raises(connectors.ConnectorError):
        sql.tables({"url": "sqlite:///new.db%3Fmode=rwc%26x="})
    assert sorted(p.name for p in tmp_path.iterdir()) == ["real.db"]
    engine = sql._engine({"url": "sqlite:///real.db%3Fmode=rwc%26x="})
    assert engine.url.database == "file:real.db%3Fmode%3Drwc%26x%3D?mode=ro"
    engine.dispose()


def test_a_file_name_with_spaces_and_percent_signs_still_opens(tmp_path, monkeypatch):
    pytest.importorskip("sqlalchemy")
    from automl_studio import connectors
    monkeypatch.chdir(tmp_path)
    db = sqlite3.connect("my data 100%.db")
    db.execute("create table t (a, b)")
    db.commit()
    db.close()
    assert connectors.get("sql").tables({"url": "sqlite:///my data 100%25.db"}) == ["t"]


@pytest.mark.parametrize("url", ["file:///etc/passwd", "javascript:alert(1)", "localhost:11434", "http://",
                                 "http://user:secret@localhost:11434", "ftp://localhost"])
def test_a_model_server_address_must_be_plain_http(studio, url):
    server, client, h = studio
    r = client.put("/api/settings", json={"ollama_url": url}, headers=h)
    assert r.status_code == 400, r.text
    assert client.get("/api/settings", headers=h).json()["ollama_url"] == "http://localhost:11434"


def test_model_server_addresses_are_saved_tidy_and_empty_means_the_default(studio):
    server, client, h = studio
    r = client.put("/api/settings", json={"ollama_url": " http://192.168.1.20:11434/ ", "lmstudio_url": "https://lm.example"},
                   headers=h)
    assert r.status_code == 200, r.text
    assert r.json()["ollama_url"] == "http://192.168.1.20:11434" and r.json()["lmstudio_url"] == "https://lm.example"
    assert client.put("/api/settings", json={"ollama_url": ""}, headers=h).json()["ollama_url"] == "http://localhost:11434"
