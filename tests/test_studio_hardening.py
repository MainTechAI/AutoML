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
    r = client.get(f"/?token={server.TOKEN}")
    assert r.status_code == 200
    if (server.STATIC / "index.html").exists():  # the web UI is built
        assert server.TOKEN in r.text
        assert r.headers["cache-control"] == "no-store"


def test_the_page_requires_the_launch_link_and_sets_a_port_scoped_cookie(studio):
    server, client, _ = studio
    assert server.local_link(8765) == f"http://127.0.0.1:8765/?token={server.TOKEN}"

    # Plain GET / and wrong token are refused without leaking the token or embedding script.
    for url in ("/", "/runs/abc", "/?token=wrong-token"):
        r = client.get(url, follow_redirects=False)
        assert r.status_code == 403
        assert server.TOKEN not in r.text and "studio-token" not in r.text
        assert "<script" not in r.text.lower()
        assert "set-cookie" not in r.headers
        assert r.headers["cache-control"] == "no-store"

    # The launch link answers 303 without the token in Location and sets an HttpOnly session cookie.
    r = client.get(f"/?token={server.TOKEN}", follow_redirects=False)
    assert r.status_code == 303
    assert r.headers["location"] == "/"
    assert r.headers["cache-control"] == "no-store"
    cookie_header = r.headers["set-cookie"]
    assert f"studio_page_80={server.PAGE_COOKIE}" in cookie_header
    assert server.TOKEN not in cookie_header
    lower = cookie_header.lower()
    assert "httponly" in lower and "samesite=lax" in lower and "path=/" in lower
    assert "max-age" not in lower and "expires" not in lower

    # Other query parameters survive the redirect; scheme-relative paths never become external redirects.
    keep = client.get(f"/runs/42?a=1&token={server.TOKEN}&b=2", follow_redirects=False)
    assert keep.status_code == 303 and keep.headers["location"] == "/runs/42?a=1&b=2"
    slashes = client.get(f"http://testserver//evil.example/?token={server.TOKEN}", follow_redirects=False)
    assert slashes.status_code == 303 and slashes.headers["location"] == "/evil.example/"

    # With the cookie, / and deep SPA paths return the page with the token meta.
    if (server.STATIC / "index.html").exists():
        for path in ("/", "/runs/42"):
            page = client.get(path)
            assert page.status_code == 200
            assert f'<meta name="studio-token" content="{server.TOKEN}">' in page.text
            assert page.headers["cache-control"] == "no-store"

    # The page cookie alone never authorises /api/ calls.
    assert client.get("/api/health").status_code == 401

    # Even with the cookie (or ?token=), a hosted Origin still gets no page and no token.
    for path in ("/", f"/?token={server.TOKEN}"):
        blocked = client.get(path, headers={"origin": server.DEFAULT_HOSTED_ORIGIN}, follow_redirects=False)
        assert blocked.status_code == 403
        assert server.TOKEN not in blocked.text and "access-control-allow-origin" not in blocked.headers


def test_page_cookies_are_scoped_per_port(studio):
    server, client, _ = studio
    r = client.get(f"/?token={server.TOKEN}", headers={"host": "127.0.0.1:8765"}, follow_redirects=False)
    assert r.status_code == 303 and f"studio_page_8765={server.PAGE_COOKIE}" in r.headers["set-cookie"]
    # The cookie for 8765 admits 8765, not a studio running on 8766.
    assert client.get("/", headers={"host": "127.0.0.1:8765"}).status_code == 200
    assert client.get("/", headers={"host": "127.0.0.1:8766"}).status_code == 403


def test_static_assets_load_without_the_page_cookie(studio):
    server, client, _ = studio
    assets = sorted((server.STATIC / "assets").glob("*")) if (server.STATIC / "assets").exists() else []
    if not assets:
        pytest.skip("the web UI is not built")
    r = client.get(f"/assets/{assets[0].name}")
    assert r.status_code == 200 and server.TOKEN not in r.text


def test_unbuilt_web_ui_message_still_works_after_launch_link(studio, tmp_path, monkeypatch):
    server, client, _ = studio
    empty = tmp_path / "empty_static"
    empty.mkdir()
    monkeypatch.setattr(server, "STATIC", empty)
    assert client.get("/").status_code == 403
    r = client.get(f"/?token={server.TOKEN}")
    assert r.status_code == 200 and "web UI is not built" in r.text


def test_the_browser_is_opened_with_a_code_that_works_once(studio, monkeypatch):
    """The address handed to the browser shows in the process list, so it carries no token: a code, good once."""
    from automl_studio import __main__ as studio_main
    from automl_studio import tray
    server, client, _ = studio
    opened = []
    monkeypatch.setattr(studio_main.webbrowser, "open", opened.append)

    given = studio_main.open_link(server.local_link(8765))
    assert opened == [given] and server.TOKEN not in given and given.startswith("http://127.0.0.1:8765/?open=")
    path = given.removeprefix("http://127.0.0.1:8765")
    r = client.get(path, follow_redirects=False)
    assert r.status_code == 303 and r.headers["location"] == "/" and "studio_page_" in r.headers["set-cookie"]
    client.cookies.clear()
    again = client.get(path, follow_redirects=False)  # the same code a second time: somebody who read it later
    assert again.status_code == 403 and server.TOKEN not in again.text

    late = studio_main.open_link(server.local_link(8765)).removeprefix("http://127.0.0.1:8765")
    server._open_codes[late.removeprefix("/?open=")] -= server.OPEN_CODE_TTL + 1  # as if two minutes had passed
    assert client.get(late, follow_redirects=False).status_code == 403

    # The tray opens the local page the same way; the online interface gets its link as it is.
    opened.clear()
    online = "https://automl-lab.vercel.app/#connect=http://127.0.0.1:8765&token=onlinetok"
    t = tray.Tray(server.local_link(8765), online, "t")
    t.open()
    assert len(opened) == 1 and "?open=" in opened[0] and server.TOKEN not in opened[0]
    t.open_online()
    assert opened[1] == online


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
