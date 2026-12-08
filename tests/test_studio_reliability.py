"""Reliability of the studio around a run: the desktop app stops its server, a run's status file has one writer
at a time, cancelling one run of a group leaves the others alone, the event stream continues where it stopped,
one-column tables can be grouped, and imports leave no temporary files, connections or changes behind."""
import builtins
import contextlib
import http.server
import io
import json
import os
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from automl_studio import __version__, connectors, runner, storage  # noqa: E402
from automl_studio.clustering import clusters  # noqa: E402
from automl_studio.connectors import ConnectorError, check_query  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(autouse=True)
def studio_home(tmp_path, monkeypatch):
    monkeypatch.setenv("AUTOML_STUDIO_HOME", str(tmp_path / "studio"))
    monkeypatch.setattr(runner, "_PROCS", {})
    yield tmp_path / "studio"


def _until(condition, timeout=10.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if condition():
            return True
        time.sleep(0.02)
    return False


# ----------------------------------------------------------------------------- the desktop app stops its server
def test_desktop_asks_its_own_uvicorn_server_to_exit(monkeypatch):
    from automl_studio import desktop
    from automl_studio import server as server_module

    class FakeServer:
        should_exit = False

    fake = FakeServer()
    monkeypatch.setattr(desktop, "start_server", lambda port=0: (fake, "http://127.0.0.1:8765/"))
    monkeypatch.setattr(desktop, "_log_to_file", lambda: None)
    monkeypatch.setattr(desktop, "_in_browser", lambda url, online_link: 0)
    monkeypatch.setattr(server_module, "should_exit", "untouched", raising=False)
    assert desktop.main(["--browser"]) == 0
    assert fake.should_exit is True, "the uvicorn server was never asked to exit"
    assert server_module.should_exit == "untouched"  # not the automl_studio.server module


# ----------------------------------------------------------------------------- one writer of status.json at a time
def _run_folder(state="queued", **status):
    run_id = storage.new_id("run")
    folder = runner.run_dir(run_id)
    folder.mkdir(parents=True)
    storage.write_json(folder / "status.json", dict(state=state, **status))
    return run_id, folder


def test_run_process_waits_until_the_server_recorded_its_pid(monkeypatch):
    _, folder = _run_folder()
    seen = []
    monkeypatch.setattr(runner, "execute", lambda f, home: seen.append(storage.read_json(Path(f) / "status.json")))
    real_sleep = time.sleep

    def server_records_the_pid(seconds):  # what start_group() does while the run process waits
        if "pid" not in storage.read_json(folder / "status.json"):
            assert not seen, "the run started before the server recorded its pid"
            storage.write_json(folder / "status.json", dict(state="queued", pid=4242))
        real_sleep(0)

    monkeypatch.setattr(runner.time, "sleep", server_records_the_pid)
    runner.execute_group([str(folder)], str(storage.home()))
    assert seen == [dict(state="queued", pid=4242)]


def test_starting_a_run_does_not_put_it_back_to_queued(monkeypatch):
    """The server adds the pid to status.json after it started the process; the process writes "running" to the
    same file. Here the process is a thread and the server is held between its read and its write, the moment
    at which it used to write the run back to "queued"."""
    process_wrote = threading.Event()
    main_thread = threading.get_ident()

    def first_step_of_execute(folder, home):
        path = Path(folder) / "status.json"
        storage.write_json(path, dict(storage.read_json(path, {}) or {}, state="running", started=time.time(),
                                      pid=os.getpid()))
        process_wrote.set()

    class ThreadProcess:
        pid, exitcode = 4242, None

        def __init__(self, target, args, daemon):
            self.thread = threading.Thread(target=target, args=args, daemon=True)

        def start(self):
            self.thread.start()

        def is_alive(self):
            return self.thread.is_alive()

    real_read = storage.read_json

    def held_read(path, default=None):
        value = real_read(path, default)
        if threading.get_ident() == main_thread and Path(path).name == "status.json":
            process_wrote.wait(0.5)
        return value

    monkeypatch.setattr(runner, "execute", first_step_of_execute)
    monkeypatch.setattr(runner.mp, "get_context", lambda method: types.SimpleNamespace(Process=ThreadProcess))
    monkeypatch.setattr(storage, "read_json", held_read)
    run_id = runner.start(dict(target="y"))
    runner._PROCS[run_id].thread.join(10)
    st = real_read(runner.run_dir(run_id) / "status.json")
    assert st["state"] == "running" and st["pid"] == os.getpid(), st


# ----------------------------------------------------------------------------- cancelling runs of a group
class _IdleProcess:
    """What the runner uses of a multiprocessing.Process, around an interpreter that only sleeps."""

    def __init__(self):
        self.popen = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(300)"])
        self.pid = self.popen.pid

    def is_alive(self):
        return self.popen.poll() is None

    @property
    def exitcode(self):
        return self.popen.poll()

    def terminate(self):
        self.popen.terminate()

    def kill(self):
        self.popen.kill()

    def join(self, timeout=None):
        try:
            self.popen.wait(timeout)
        except subprocess.TimeoutExpired:
            pass


@pytest.fixture
def group():
    """Two runs of one process: the first is running, the second waits for it."""
    psutil = pytest.importorskip("psutil")
    proc = _IdleProcess()
    ids = []
    for state in ("running", "queued"):
        run_id, _ = _run_folder(state, pid=proc.pid)
        ids.append(run_id)
        runner._PROCS[run_id] = proc
    for run_id in ids:
        storage.write_json(runner.run_dir(run_id) / "spec.json", dict(id=run_id, group=ids, target="y"))
    yield ids[0], ids[1], proc, psutil.Process(proc.pid)
    proc.kill()
    proc.join(10)


def _frozen(process):
    import psutil
    try:
        return process.status() == psutil.STATUS_STOPPED
    except psutil.Error:
        return False


def test_cancelling_a_queued_run_leaves_the_paused_run_of_its_group_alone(group):
    first, second, proc, process = group
    assert runner.pause(first)["state"] == "paused" and _until(lambda: _frozen(process))
    runner.cancel(second)
    assert runner.status(second)["state"] == "cancelled"
    assert runner.read_events(second)[0][-1]["type"] == "cancelled"
    assert proc.is_alive() and _frozen(process)          # not terminated, and not woken up either
    assert runner.status(first)["state"] == "paused"
    assert runner.resume(first)["state"] == "running" and _until(lambda: not _frozen(process))
    assert proc.is_alive()                               # it goes on with the first run


def test_cancelling_a_queued_run_leaves_the_running_run_of_its_group_alone(group, monkeypatch):
    first, second, proc, process = group
    runner.cancel(second)
    assert runner.status(second)["state"] == "cancelled" and runner.status(first)["state"] == "running"
    assert proc.is_alive()
    # the process then skips the cancelled run
    done = []
    monkeypatch.setattr(runner, "execute", lambda folder, home: done.append(Path(folder).name))
    storage.write_json(runner.run_dir(first) / "status.json", dict(state="queued", pid=proc.pid))
    runner.execute_group([str(runner.run_dir(first)), str(runner.run_dir(second))], str(storage.home()))
    assert done == [first]


def test_cancelling_the_paused_run_stops_the_process_and_the_rest_of_its_group(group):
    first, second, proc, process = group
    assert runner.pause(first)["state"] == "paused" and _until(lambda: _frozen(process))
    runner.cancel(first)
    proc.join(10)
    assert not proc.is_alive()
    assert runner.status(first)["state"] == "cancelled" and runner.status(second)["state"] == "cancelled"


def test_cancelling_the_last_waiting_run_of_a_group_stops_its_process(group):
    first, second, proc, process = group
    storage.write_json(runner.run_dir(first) / "status.json", dict(state="done", pid=proc.pid))
    runner.cancel(second)                                # nothing else needs the process
    proc.join(10)
    assert not proc.is_alive()
    assert runner.status(first)["state"] == "done" and runner.status(second)["state"] == "cancelled"


# ----------------------------------------------------------------------------- stale runs and PID reuse
def test_stale_run_with_reused_pid_fails_and_never_signals_unrelated_process(monkeypatch):
    pytest.importorskip("psutil")
    run_id, folder = _run_folder("running", pid=os.getpid(), pid_started=1.0)  # live unrelated PID, wrong start time
    storage.write_json(folder / "spec.json", dict(id=run_id, target="y", created=time.time() - 120))
    storage.write_json(folder / "pause.json", dict(paused_total=0.0, paused_since=time.time() - 60))

    kills = []
    monkeypatch.setattr(runner.os, "kill", lambda pid, sig: kills.append((pid, sig)))
    assert runner._tree(run_id) == []

    # status() marks the stale run failed before the pause overlay runs
    st = runner.status(run_id)
    assert st["state"] == "failed" and st.get("finished")
    assert "studio was closed" in st["error"]

    # Reset to running to verify pause() and cancel() never touch an unrelated live PID
    storage.write_json(folder / "status.json", dict(state="running", pid=os.getpid(), pid_started=1.0))
    with pytest.raises(ValueError, match="running"):
        runner.pause(run_id)
    storage.write_json(folder / "status.json", dict(state="running", pid=os.getpid(), pid_started=1.0))
    runner.cancel(run_id)
    assert kills == []
    assert runner.status(run_id)["state"] == "cancelled"

    # Older runs without pid_started also count as not ours
    old_id, old_folder = _run_folder("running", pid=os.getpid())
    storage.write_json(old_folder / "spec.json", dict(id=old_id, target="y", created=time.time() - 120))
    assert runner._tree(old_id) == []
    assert runner.status(old_id)["state"] == "failed"


def test_fresh_queued_run_without_pid_stays_queued_but_old_one_fails():
    fresh_id, fresh_folder = _run_folder("queued")
    storage.write_json(fresh_folder / "spec.json", dict(id=fresh_id, target="y", created=time.time()))
    assert runner.status(fresh_id)["state"] == "queued"

    old_id, old_folder = _run_folder("queued")
    storage.write_json(old_folder / "spec.json", dict(id=old_id, target="y", created=time.time() - 120))
    st = runner.status(old_id)
    assert st["state"] == "failed" and st.get("finished")
    assert "studio was closed" in st["error"]


# ----------------------------------------------------------------------------- the event stream resumes
def _finished_run(n=5):
    run_id, folder = _run_folder("done")
    storage.write_json(folder / "spec.json", dict(id=run_id, target="y", created=time.time()))
    with open(folder / "events.jsonl", "a", encoding="utf-8") as f:
        for i in range(n):
            f.write(json.dumps(dict(type="trial", n=i, note="é" * i), ensure_ascii=False) + "\n")  # ids count bytes
    return run_id, folder


def _sse(client, run_id, headers=None, **params):
    from automl_studio import server
    r = client.get(f"/api/runs/{run_id}/events", headers={"x-studio-token": server.TOKEN, **(headers or {})},
                   params=params)
    assert r.status_code == 200, r.text
    blocks = [dict(line.split(": ", 1) for line in block.split("\n")) for block in r.text.strip().split("\n\n")]
    assert blocks[-1]["event"] == "end" and json.loads(blocks[-1]["data"])["state"] == "done"
    return [(int(b["id"]), json.loads(b["data"])["n"]) for b in blocks[:-1]]


def test_event_ids_are_positions_the_log_can_be_read_from():
    run_id, folder = _finished_run()
    with open(folder / "events.jsonl", "a", encoding="utf-8") as f:
        f.write('{"type": "trial", "n": 5')               # a line still being written
    found = runner.read_events_at(run_id)
    assert [e["n"] for _, e in found] == [0, 1, 2, 3, 4]
    ids = [pos for pos, _ in found]
    assert ids == sorted(set(ids))
    for i, pos in enumerate(ids):                         # from any id: exactly the events after it
        assert [e["n"] for _, e in runner.read_events_at(run_id, pos)] == list(range(i + 1, 5))
        assert runner.read_events(run_id, pos) == ([e for _, e in found[i + 1:]], ids[-1])
    assert [e["n"] for _, e in runner.read_events_at(run_id, ids[1] - 3)] == [2, 3, 4]  # inside a line: the next one
    assert runner.read_events_at(run_id, 10 ** 9) == []
    assert runner.read_events(run_id) == ([e for _, e in found], ids[-1])


def test_event_stream_continues_after_the_last_event_the_browser_saw():
    from automl_studio import server
    client = TestClient(server.app)
    run_id, _ = _finished_run()
    full = _sse(client, run_id)
    ids = [i for i, _ in full]
    assert [n for _, n in full] == [0, 1, 2, 3, 4] and ids == sorted(set(ids))  # every event has its own id
    # a browser that reconnects on its own sends the id of the last event it got, not ?offset=
    assert _sse(client, run_id, {"Last-Event-ID": str(ids[2])}) == full[3:]
    assert _sse(client, run_id, {"Last-Event-ID": str(ids[-1])}) == []
    assert _sse(client, run_id, offset=ids[1]) == full[2:]                       # the explicit form still works
    # it repeats the link it was given, so an ?offset= in it is older than the header
    assert _sse(client, run_id, {"Last-Event-ID": str(ids[3])}, offset=ids[0]) == full[4:]
    assert _sse(client, run_id, {"Last-Event-ID": "not-a-number"}) == full


# ----------------------------------------------------------------------------- groups of rows: one column
def test_groups_are_found_in_a_table_with_one_numeric_column():
    rng = np.random.RandomState(0)
    x = np.r_[rng.normal(0, 1, 150), rng.normal(10, 1, 150)]
    df = pd.DataFrame(dict(x=x, y=np.where(x > 5, "high", "low")))
    r = clusters(df, "y")
    assert r["columns"] == ["x"] and r["k"] == 2 and [g["size"] for g in r["groups"]] == [150, 150]
    assert len(r["points"]) == 300 and {p["y"] for p in r["points"]} == {0.0}  # the map is a line
    assert len({p["x"] for p in r["points"]}) > 100 and r["variance_shown"] == 1.0
    assert clusters(df, "y", k=3)["k"] == 3


# ----------------------------------------------------------------------------- imports leave nothing behind
@pytest.fixture
def temp_dir(tmp_path, monkeypatch):
    path = tmp_path / "tmp"
    path.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(path))
    return path


@contextlib.contextmanager
def _serving(handler):
    class Quiet(http.server.ThreadingHTTPServer):
        def handle_error(self, request, client_address):  # the client hangs up when the file is too large
            pass

    srv = Quiet(("127.0.0.1", 0), handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        yield f"http://127.0.0.1:{srv.server_address[1]}"
    finally:
        srv.shutdown()
        srv.server_close()


def _handler(length, sent):
    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Type", "text/csv")
            self.send_header("Content-Length", str(length))
            self.end_headers()
            self.wfile.write(b"a,b\n" + b"1,2\n" * ((sent - 4) // 4))

        def log_message(self, *args):
            pass
    return Handler


def test_a_download_that_is_too_large_leaves_no_temporary_file(temp_dir, monkeypatch):
    monkeypatch.setattr(connectors, "MAX_BYTES", 64 * 1024)
    with _serving(_handler(4 << 20, 4 << 20)) as base:
        with pytest.raises(ConnectorError, match="500 MB"):
            connectors.get("url").read({"url": f"{base}/big.csv"}, None, 10)
    assert list(temp_dir.iterdir()) == []


def test_a_download_that_breaks_off_leaves_no_temporary_file(temp_dir):
    with _serving(_handler(4 << 20, 64 * 1024)) as base:  # the connection closes before the announced length
        with pytest.raises(ConnectorError, match="Could not download"):
            connectors.get("url").read({"url": f"{base}/cut.csv"}, None, 10)
    assert list(temp_dir.iterdir()) == []


class _BrokenFile(io.BytesIO):
    def read(self, n=-1):
        if self.tell() >= 2 << 20:
            raise OSError("connection reset")
        return super().read(n)


@pytest.mark.parametrize("make, limit, message", [
    (lambda: io.BytesIO(b"a,b\n" + b"1,2\n" * (1 << 20)), 64 * 1024, "500 MB"),
    (lambda: _BrokenFile(b"a,b\n" + b"1,2\n" * (1 << 20)), None, "connection reset"),
], ids=["too large", "breaks off"])
def test_a_failed_read_from_cloud_storage_leaves_no_temporary_file(temp_dir, monkeypatch, make, limit, message):
    fake = types.SimpleNamespace(open=lambda path, mode, **opts: contextlib.nullcontext(make()))
    monkeypatch.setitem(sys.modules, "fsspec", fake)  # a local stand-in: no bucket, no credentials
    if limit:
        monkeypatch.setattr(connectors, "MAX_BYTES", limit)
    with pytest.raises(ConnectorError, match=message):
        connectors.CONNECTORS["object_store"].read({"path": "s3://bucket/data.csv"}, None, 10)
    assert list(temp_dir.iterdir()) == []


def test_reading_from_cloud_storage_still_works_and_cleans_up(temp_dir, monkeypatch):
    fake = types.SimpleNamespace(open=lambda path, mode, **opts: contextlib.nullcontext(io.BytesIO(b"a,b\n1,2\n3,4\n")))
    monkeypatch.setitem(sys.modules, "fsspec", fake)
    df = connectors.CONNECTORS["object_store"].read({"path": "s3://bucket/data.csv"}, None, 10)
    assert df.to_dict("list") == {"a": [1, 3], "b": [2, 4]}
    assert list(temp_dir.iterdir()) == []


@pytest.fixture
def sqlite_url(tmp_path):
    pytest.importorskip("sqlalchemy")
    path = tmp_path / "shop.db"
    with contextlib.closing(sqlite3.connect(path)) as con:
        pd.DataFrame(dict(age=[30, 40, 50], plan=["a", "b", "a"])).to_sql("customers", con, index=False)
    return f"sqlite:///{path.as_posix()}"


def test_every_database_import_closes_its_connections(sqlite_url, monkeypatch):
    import sqlalchemy
    made, disposed = [], []
    real = sqlalchemy.create_engine

    def tracked(*args, **kwargs):
        engine = real(*args, **kwargs)
        made.append(engine)
        sqlalchemy.event.listen(engine, "engine_disposed", disposed.append)
        return engine

    monkeypatch.setattr(sqlalchemy, "create_engine", tracked)
    c, cfg = connectors.get("sql"), {"url": sqlite_url}
    assert c.tables(cfg) == ["customers"]
    assert len(c.read(cfg, "customers", 10)) == 3
    assert len(c.read(dict(cfg, query="SELECT age FROM customers WHERE age > 35"), None, 10)) == 2
    for bad in ("DELETE FROM customers", "SELECT * FROM no_such_table"):  # refused here, refused by the database
        with pytest.raises(ConnectorError):
            c.read(dict(cfg, query=bad), None, 10)
    with pytest.raises(ConnectorError):
        c.read(cfg, None, 10)                                             # neither a table nor a query
    assert len(made) == 6 and disposed == made
    assert all(engine.pool.checkedout() == 0 for engine in made)


@pytest.mark.parametrize("dialect, expected", [("postgresql", "SET TRANSACTION READ ONLY"),
                                                ("mysql", "SET SESSION TRANSACTION READ ONLY"),
                                                ("mariadb", "SET SESSION TRANSACTION READ ONLY"),
                                                ("sqlite", None)])
def test_the_database_is_told_to_be_read_only_before_the_query(monkeypatch, dialect, expected):
    pytest.importorskip("sqlalchemy")
    statements = []

    class Result:
        def fetchmany(self, n):
            return [(1,)]

        def keys(self):
            return ["x"]

    class Connection:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def execution_options(self, **options):
            return self

        def execute(self, statement):
            statements.append(str(statement))
            return Result()

    engine = types.SimpleNamespace(dialect=types.SimpleNamespace(name=dialect), connect=Connection,
                                   dispose=lambda: statements.append("disposed"))
    c = connectors.CONNECTORS["sql"]
    monkeypatch.setattr(type(c), "_engine", lambda self, cfg: engine)
    c.read({"url": f"{dialect}://db/shop", "query": "SELECT 1 AS x"}, None, 10)
    assert statements == [s for s in (expected, "SELECT 1 AS x", "disposed") if s]


ORDINARY = [
    "SELECT * FROM customers WHERE signup_date > '2024-01-01'",
    "select * from t;",
    "  WITH x AS (SELECT 1 AS a) SELECT * FROM x ;  ",
    "SELECT 'drop table t; -- not a comment' AS note, 'it''s' FROM t",
    "SELECT string_agg(name, '; ') FROM t WHERE note LIKE '%/*%' OR note LIKE '%--%'",
    "-- customers of this year\nSELECT * FROM t /* all columns */ WHERE year = 2024 -- for now\n",
    "SELECT * FROM t --no space after the dashes\nWHERE a = 1",
    "SELECT * FROM t -- it's all of them\nWHERE a = 1 /* isn't it? */",
    "SELECT \"update\", 'insert into' AS words, E'a\\nb' FROM t WHERE day > '2024-01-01'::date",
    'SELECT "Signup Date", "it\'s", "a;b" FROM "My Table"',
    "SELECT `Signup Date`, `order` FROM `my-table`",
    "SELECT [Signup Date] FROM [dbo].[My Table] WHERE note = 'x'",
    "SELECT tags[1], ARRAY['a', 'b'], data->>'key', data #>> '{a,b}' AS v, price::numeric FROM t",
    "SELECT created_at, updated_at, deleted, 'C:\\data\\x' AS folder FROM t",
    "SELECT a FROM t UNION ALL SELECT b FROM u ORDER BY 1 LIMIT 10",
]

CHANGES = {
    "another statement": "SELECT 1; DROP TABLE t",
    "another statement after the transaction": "SELECT 1; COMMIT; DELETE FROM t",
    "not a query": "DELETE FROM t",
    "write in a WITH": "WITH gone AS (DELETE FROM t RETURNING *) SELECT * FROM gone",
    "INTO OUTFILE": "SELECT * FROM t INTO OUTFILE '/tmp/t.csv'",
    "INTO DUMPFILE": "SELECT password FROM users LIMIT 1 INTO DUMPFILE '/var/www/x.php'",
    "SELECT INTO": "SELECT * INTO copy_of_t FROM t",
    "comment instead of a space": "SELECT * FROM t INTO/**/OUTFILE '/tmp/t.csv'",
    "quote in a line comment": "SELECT 1 -- '\n; DROP TABLE t; --'",
    "quote in a block comment": "SELECT 1 /* ' */; DROP TABLE t; -- '",
    "quote in a quoted name": "SELECT 1 AS \"x'\"; DROP TABLE t; -- '",
    "comment marker in a string": "SELECT '--', 1; DROP TABLE t",
    "statement after a comment": "SELECT 1 -- note\n; DROP TABLE t",
    "comment at the start": "/* SELECT */ DROP TABLE t",
    "MySQL runs /*! comments": "SELECT * FROM t /*! INTO OUTFILE '/tmp/t.csv' */",
    "MariaDB runs /*M! comments": "SELECT * FROM t /*M! INTO OUTFILE '/tmp/t.csv' */",
    "MySQL: -- without a space is no comment": "SELECT 1 --1; DROP TABLE t",
    "MySQL: -- without a space, quoted": "SELECT 1 --x /*\n' */ ; DROP TABLE t ; '",
    "MySQL: # is a comment": "SELECT 1 # '\n; DROP TABLE t; -- '",
    "MySQL: quote in a `name`": "SELECT `a'b`; DROP TABLE t; -- '",
    "MySQL: backslash keeps the string open": "SELECT 'a\\'' ; DROP TABLE t ; '",
    "PostgreSQL: backslash ends the string": "SELECT 'a\\'; DROP TABLE t; --'",
    "PostgreSQL: $$ string": "SELECT $$ ' $$; DROP TABLE t; -- '",
    "PostgreSQL: $tag$ string": "SELECT $q$ ' $q$; DROP TABLE t; -- '",
    "PostgreSQL: comments nest": "SELECT 1 /* /* */ ' */; DROP TABLE t; -- '",
    "SQL Server: quote in a [name]": "SELECT [a'b]; DROP TABLE t; -- '",
    "SQL Server: ]] in a [name]": "SELECT [a]]'b]; DROP TABLE t; -- '",
    "SQL Server: no separator needed": "SELECT 1 SHUTDOWN",
    "Oracle: q'[...]' string": "SELECT q'[a'b]' FROM t WHERE 'x' = 'y'; DROP TABLE t; --'",
    "string never closed": "SELECT 'abc",
    "comment never closed": "SELECT 1 /* DROP TABLE t",
}


@pytest.mark.parametrize("sql", ORDINARY)
def test_ordinary_queries_are_allowed(sql):
    assert check_query(sql) == sql.strip().rstrip(";").strip()


@pytest.mark.parametrize("sql", CHANGES.values(), ids=CHANGES.keys())
def test_queries_that_could_change_something_are_refused(sql):
    with pytest.raises(ConnectorError):
        check_query(sql)


def test_a_comment_cannot_hide_a_second_statement_from_a_real_database(sqlite_url):
    c = connectors.get("sql")
    hidden = "SELECT age FROM customers -- '\n; DROP TABLE customers; -- '"
    with pytest.raises(ConnectorError, match="SELECT"):
        c.read({"url": sqlite_url, "query": hidden}, None, 10)
    commented = "-- adults\nSELECT age FROM customers /* all of them */ WHERE age >= 40; -- done"
    assert c.read({"url": sqlite_url, "query": commented}, None, 10).age.tolist() == [40, 50]
    assert c.tables({"url": sqlite_url}) == ["customers"]


# ----------------------------------------------------------------------------- packaging
@pytest.mark.parametrize("argv, extra", [(["--no-browser"], "automl-studio[studio]"),
                                          (["--desktop"], "automl-studio[desktop]")])
def test_the_command_says_which_extra_to_install_when_the_web_server_is_missing(monkeypatch, argv, extra):
    from automl_studio.__main__ import main
    monkeypatch.setitem(sys.modules, "uvicorn", None)  # as after: pip install automl-studio
    monkeypatch.setattr(sys, "argv", ["automl-studio", *argv])
    with pytest.raises(SystemExit) as stopped:
        main()
    assert f'pip install "{extra}"' in str(stopped.value) and "uvicorn" in str(stopped.value)


def test_the_macos_bundle_takes_its_version_from_the_package(monkeypatch):
    """Run the PyInstaller spec with stand-ins for PyInstaller, as on macOS, and read the bundle's Info.plist."""
    calls = {}

    def record(name):
        def call(*args, **kwargs):
            calls[name] = kwargs
            return types.SimpleNamespace(pure=[], scripts=[], binaries=[], datas=[])
        return call

    hooks = types.SimpleNamespace(collect_data_files=lambda mod: [], collect_dynamic_libs=lambda mod: [],
                                  collect_submodules=lambda mod: [])

    def no_optional_libraries(name, *args, **kwargs):  # the spec tries each of them; none is needed here
        if name == "PyInstaller.utils.hooks":
            return hooks
        if name in ("os", "sys", "re", "pathlib"):
            return __import__(name, *args, **kwargs)
        raise ImportError(name)

    monkeypatch.setattr(sys, "platform", "darwin")
    spec = ROOT / "desktop" / "automl_studio.spec"
    scope = dict(SPECPATH=str(spec.parent), __builtins__=dict(vars(builtins), __import__=no_optional_libraries),
                 **{name: record(name) for name in ("Analysis", "PYZ", "EXE", "COLLECT", "BUNDLE")})
    exec(compile(spec.read_text(encoding="utf-8"), str(spec), "exec"), scope)
    assert calls["BUNDLE"]["info_plist"]["CFBundleShortVersionString"] == __version__
    assert __version__ not in spec.read_text(encoding="utf-8")
