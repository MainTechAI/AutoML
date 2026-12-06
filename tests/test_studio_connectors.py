"""Data connector tests: no network beyond a local HTTP server, no credentials."""
import http.server
import json
import sqlite3
import threading

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from automl_studio import connectors  # noqa: E402
from automl_studio.connectors import ConnectorError, check_query, sheets_csv_url  # noqa: E402


@pytest.fixture(autouse=True)
def studio_home(tmp_path, monkeypatch):
    monkeypatch.setenv("AUTOML_STUDIO_HOME", str(tmp_path / "studio"))


def table(n=60):
    rng = np.random.RandomState(0)
    return pd.DataFrame({"age": rng.randint(18, 80, n), "plan": rng.choice(["a", "b"], n),
                         "churn": rng.choice(["yes", "no"], n)})


def test_sheets_link_becomes_csv_export_with_the_tab():
    url = "https://docs.google.com/spreadsheets/d/1AbC-dEf_123/edit#gid=456"
    assert sheets_csv_url(url) == "https://docs.google.com/spreadsheets/d/1AbC-dEf_123/export?format=csv&gid=456"
    assert sheets_csv_url("https://docs.google.com/spreadsheets/d/XYZ/edit").endswith("gid=0")
    with pytest.raises(ConnectorError):
        sheets_csv_url("https://example.com/sheet")


@pytest.mark.parametrize("sql", ["SELECT * FROM t", "with x as (select 1) select * from x",
                                 "SELECT 'drop table t' AS note FROM t"])
def test_read_only_queries_pass(sql):
    assert check_query(sql)


@pytest.mark.parametrize("sql", ["DROP TABLE t", "SELECT 1; DELETE FROM t", "UPDATE t SET a=1",
                                 "WITH x AS (DELETE FROM t RETURNING *) SELECT * FROM x", "PRAGMA writable_schema=1"])
def test_writing_queries_are_rejected(sql):
    with pytest.raises(ConnectorError):
        check_query(sql)


@pytest.fixture
def sqlite_db(tmp_path):
    pytest.importorskip("sqlalchemy")
    path = tmp_path / "shop.db"
    with sqlite3.connect(path) as con:
        table().to_sql("customers", con, index=False)
    return path


def test_sql_tables_table_and_query(sqlite_db):
    c = connectors.get("sql")
    cfg = {"url": f"sqlite:///{sqlite_db.as_posix()}"}
    assert c.tables(cfg) == ["customers"]
    assert c.read(cfg, "customers", 1000).shape == (60, 3)
    out = c.read(dict(cfg, query="SELECT age, churn FROM customers WHERE age > 50"), None, 1000)
    assert list(out.columns) == ["age", "churn"] and (out.age > 50).all()
    assert len(c.read(cfg, "customers", 10)) == 10  # row limit
    with pytest.raises(ConnectorError):
        c.read(dict(cfg, query="DELETE FROM customers"), None, 10)


def test_sql_source_hides_the_password():
    pytest.importorskip("sqlalchemy")
    sql = connectors.CONNECTORS["sql"]
    src = sql.source({"url": "postgresql://ann:s3cret@db.local/shop"}, "customers")
    assert "s3cret" not in json.dumps(src) and src["table"] == "customers"
    qsrc = sql.source({"url": "postgresql://ann@db.local/shop?password=hunter2&sslmode=require"}, "customers")
    assert "hunter2" not in json.dumps(qsrc) and "?" not in qsrc["url"]
    odbc = sql.source({"url": "mssql+pyodbc:///?odbc_connect=DRIVER%3Dfoo%3BPWD%3Dtopsecret"}, "customers")
    assert "topsecret" not in json.dumps(odbc) and "odbc_connect" not in odbc["url"]


def test_url_connector_downloads_a_csv(tmp_path):
    (tmp_path / "data.csv").write_text(table().to_csv(index=False))
    handler = lambda *a, **k: http.server.SimpleHTTPRequestHandler(*a, directory=str(tmp_path), **k)  # noqa: E731
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        df = connectors.get("url").read({"url": f"http://127.0.0.1:{server.server_port}/data.csv"}, None, 1000)
        assert df.shape == (60, 3)
        with pytest.raises(ConnectorError):
            connectors.get("url").read({"url": "file:///etc/passwd"}, None, 10)
    finally:
        server.shutdown()


def test_import_through_the_api(sqlite_db):
    from automl_studio import server
    client = TestClient(server.app)
    h = {"x-studio-token": server.TOKEN}
    names = {c["name"]: c for c in client.get("/api/connectors", headers=h).json()}
    assert {"url", "google_sheets", "sql", "object_store"} <= set(names)
    cfg = {"url": f"sqlite:///{sqlite_db.as_posix()}"}
    assert client.post("/api/connectors/sql/tables", headers=h, json={"config": cfg}).json() == {"tables": ["customers"]}
    meta = client.post("/api/connectors/sql/import", headers=h, json={"config": cfg, "table": "customers"}).json()
    assert meta["n_rows"] == 60 and meta["source"]["connector"] == "sql" and meta["source"]["table"] == "customers"
    bad = client.post("/api/connectors/sql/import", headers=h, json={"config": dict(cfg, query="DROP TABLE customers")})
    assert bad.status_code == 400 and "SELECT" in bad.json()["detail"]
