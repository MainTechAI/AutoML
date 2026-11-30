"""The desktop app's tray icon: its texts, the runs it lists, who is connected, and Quit/Stop all runs."""
import time
from types import SimpleNamespace

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from automl_studio import runner, storage, tray  # noqa: E402


@pytest.fixture(autouse=True)
def studio_home(tmp_path, monkeypatch):
    monkeypatch.setenv("AUTOML_STUDIO_HOME", str(tmp_path / "studio"))
    monkeypatch.setattr(runner, "_PROCS", {})
    yield tmp_path / "studio"


STATS = dict(cpu=37.4, ram_used=12 * 2**30, ram_total=32 * 2**30, studio_ram=int(1.5 * 2**30), gpus=None)


def test_status_lines_idle_and_not_connected():
    lines = tray.status_lines({}, False, [], STATS, time.time())
    assert lines["status"] == "Not connected: no interface open"
    assert lines["runs_title"] == "No runs in progress" and lines["runs"] == []
    assert lines["usage"] == "CPU 37% · RAM 12.0 of 32.0 GB (studio 1.5 GB)"
    assert lines["gpus"] == ["GPU: no NVIDIA GPU found"]
    assert lines["tooltip"] == "AutoML Studio · idle · CPU 37% · RAM 38% · not connected"


def test_status_lines_runs_connections_and_gpu():
    now = 10_000.0
    runs = [dict(id="run_a", dataset="churn.csv", target="churned", state="running", started=now - 192, budget=600),
            dict(id="run_b", dataset=None, target=None, state="queued", started=None, budget=60)]
    gpus = [dict(name="NVIDIA RTX 4070", util=7.0, used=1.2 * 2**30, total=12 * 2**30)]
    lines = tray.status_lines({"local": True, "online": True}, True, runs, dict(STATS, gpus=gpus), now)
    assert lines["status"] == "Connected: app window and online interface"
    assert lines["runs_title"] == "Runs in progress: 2"
    assert lines["runs"] == ["churn.csv → churned · 3:12 of 10:00", "run_b · waiting to start"]
    assert lines["gpus"] == ["GPU 7% · 1.2 of 12.0 GB · NVIDIA RTX 4070"]
    assert "2 runs" in lines["tooltip"] and "GPU 7%" in lines["tooltip"] and len(lines["tooltip"]) <= 120
    browser = tray.status_lines({"local": True}, False, [], STATS, now)
    assert browser["status"] == "Connected: browser"


def test_status_lines_cap_long_run_lists_and_missing_psutil():
    runs = [dict(id=f"run_{i}", dataset=f"d{i}.csv", target="y", state="running", started=0.0, budget=0)
            for i in range(8)]
    lines = tray.status_lines({}, False, runs, dict(cpu=None, gpus=None), 3700.0)
    assert len(lines["runs"]) == tray.MAX_RUN_LINES and lines["runs"][-1] == "… and 4 more"
    assert lines["runs"][0] == "d0.csv → y · 1:01:40"  # no planned time: elapsed only
    assert lines["usage"].startswith("CPU and RAM: not available")


def _fake_run(run_id, state, alive=True, arms=(60, 30), protocol=None):
    folder = storage.home() / "runs" / run_id
    folder.mkdir(parents=True)
    storage.write_json(folder / "spec.json", dict(id=run_id, created=1.0, dataset_name="d.csv", target="y",
                                                   arms=[dict(time_budget=t) for t in arms], protocol=protocol))
    storage.write_json(folder / "status.json", dict(state=state, started=2.0))
    runner._PROCS[run_id] = SimpleNamespace(is_alive=lambda: alive, pid=None, join=lambda timeout=None: None,
                                            terminate=lambda: None, kill=lambda: None)


def test_active_runs_lists_only_live_unfinished_runs_with_their_budget():
    _fake_run("run_live", "running")
    _fake_run("run_cv", "queued", protocol=dict(scheme="repeated_cv", repeats=2, folds=5))
    _fake_run("run_done", "done")
    _fake_run("run_dead", "running", alive=False)
    active = {r["id"]: r for r in runner.active_runs()}
    assert set(active) == {"run_live", "run_cv"}
    assert active["run_live"]["budget"] == 90 and active["run_cv"]["budget"] == 900
    assert active["run_live"]["dataset"] == "d.csv" and active["run_live"]["target"] == "y"


def test_cancel_all_cancels_every_active_run():
    _fake_run("run_1", "running")
    _fake_run("run_2", "queued")
    _fake_run("run_3", "done")
    assert runner.cancel_all() == 2
    states = {r: storage.read_json(storage.home() / "runs" / r / "status.json")["state"]
              for r in ("run_1", "run_2", "run_3")}
    assert states == {"run_1": "cancelled", "run_2": "cancelled", "run_3": "done"}
    assert runner.active_runs() == []


def test_ping_marks_the_local_page_or_the_online_interface_as_connected(monkeypatch):
    from automl_studio import server
    monkeypatch.setattr(server, "LAST_SEEN", {"local": 0.0, "online": 0.0})
    client, h = TestClient(server.app), {"x-studio-token": server.TOKEN}
    assert server.connected() == {"local": False, "online": False}
    assert client.get("/api/ping").status_code == 401  # no token: not counted
    assert server.connected() == {"local": False, "online": False}
    assert client.get("/api/ping", headers=h).json() == {"ok": True}
    assert server.connected() == {"local": True, "online": False}
    client.get("/api/ping", headers=dict(h, origin=server.DEFAULT_HOSTED_ORIGIN))
    assert server.connected() == {"local": True, "online": True}
    server.LAST_SEEN["local"] = time.time() - server.CONNECTED_WITHIN - 1
    assert server.connected()["local"] is False


def test_stop_all_runs_and_quit_from_the_menu(monkeypatch):
    _fake_run("run_1", "running")
    quit_calls = []
    monkeypatch.setattr(tray.threading, "Timer", lambda *a, **k: SimpleNamespace(start=lambda: None, daemon=True))
    t = tray.Tray("http://127.0.0.1:1/", "https://example.invalid/#connect", "test", quit=lambda: quit_calls.append(1))
    t.refresh()
    assert [r["id"] for r in t.runs] == ["run_1"] and t.lines["runs_title"] == "Runs in progress: 1"
    t.stop_runs()
    assert t.runs == [] and t.lines["runs_title"] == "No runs in progress"
    _fake_run("run_2", "running")
    t.quit()
    assert quit_calls == [1] and runner.active_runs() == []


def test_tray_icon_and_menu_build():
    pytest.importorskip("pystray")
    pytest.importorskip("PIL")
    try:
        assert tray.check().startswith("tray: ok")
    except Exception as e:  # noqa: BLE001 - e.g. Linux CI without a display server
        pytest.skip(f"no system tray here: {e}")
