"""Pause, resume and start again: a paused run is frozen, its time budget waits, and it finishes normally after."""
import io
import time

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("fastapi")
psutil = pytest.importorskip("psutil")
from fastapi.testclient import TestClient  # noqa: E402

from automl_studio import runner, storage, tray  # noqa: E402


@pytest.fixture(autouse=True)
def studio_home(tmp_path, monkeypatch):
    monkeypatch.setenv("AUTOML_STUDIO_HOME", str(tmp_path / "studio"))
    yield tmp_path / "studio"


def _frame(n=400, seed=0):
    rng = np.random.RandomState(seed)
    df = pd.DataFrame(dict(a=rng.randn(n), b=rng.randn(n), c=rng.choice(["x", "y", "z"], n)))
    df["label"] = np.where(df.a + 0.5 * df.b + (df.c == "x") > 0.3, "yes", "no")
    return df


def _client():
    from automl_studio import server
    return TestClient(server.app), {"x-studio-token": server.TOKEN}


def _start(client, h, budget=10):
    buf = io.BytesIO()
    _frame().to_csv(buf, index=False)
    ds = client.post("/api/datasets", headers=h, files={"file": ("d.csv", buf.getvalue(), "text/csv")}).json()
    plan = dict(title="p", time_budget=budget, metric="roc_auc", models=["logreg", "hist_gb"], imbalance=None,
                max_model_bytes=None, max_predict_ms=None, warm_start=[])
    return client.post("/api/runs", headers=h, json=dict(dataset_id=ds["id"], target="label", arms=[plan])).json()["id"]


def _wait(client, h, run_id, states, timeout=120):
    for _ in range(int(timeout / 0.25)):
        st = client.get(f"/api/runs/{run_id}", headers=h).json()
        if st["status"].get("state") in states:
            return st
        time.sleep(0.25)
    raise AssertionError(f"run stayed {st['status']}")


def _first_trial(run_id, timeout=120):
    for _ in range(int(timeout / 0.25)):
        if any(e["type"] == "trial" for e in runner.read_events(run_id)[0]):
            return
        time.sleep(0.25)
    raise AssertionError("no trial")


def test_run_clock_stands_still_while_paused(tmp_path):
    folder = tmp_path / "run"
    folder.mkdir()
    clock = runner.run_clock(folder)
    t = time.time()
    assert abs(clock() - t) < 1
    storage.write_json(folder / "pause.json", dict(paused_total=100.0, paused_since=None))
    time.sleep(0.6)  # the clock re-reads pause.json at most every 0.5 s
    assert abs(clock() - (time.time() - 100)) < 1
    storage.write_json(folder / "pause.json", dict(paused_total=100.0, paused_since=time.time() - 50))
    time.sleep(0.6)
    frozen = clock()
    time.sleep(0.3)
    assert clock() == pytest.approx(frozen, abs=1e-6)  # paused: no time passes


def test_the_search_keeps_time_by_the_clock_it_is_given():
    from automl_v2 import AutoMLClassifier
    start = time.perf_counter()
    fast = lambda: start + 10 * (time.perf_counter() - start)  # noqa: E731 - ten times faster than real time
    df = _frame()
    clf = AutoMLClassifier(time_budget=30, models=["logreg", "hist_gb"], clock=fast, n_parallel=1, stacking=False)
    t0 = time.perf_counter()
    clf.fit(df.drop(columns="label"), df.label)
    wall = time.perf_counter() - t0
    assert wall < 15, wall  # a 30 s budget by the fast clock is about 3 s of real time
    # Measured by the given clock: ten clock seconds for every real second of the fit. The budget covers the whole
    # fit, so the trials end early to leave time for the final model and the fit may end well before 30 s: how far
    # before depends on the machine, so the time is compared with the real time and not with the budget.
    assert 5 * wall < clf.fit_seconds_ <= 10 * wall, (clf.fit_seconds_, wall)
    # The budget itself: what runs after the last trial (the final model) may take a little longer than planned, and
    # by this clock every real second of that is ten. Three real seconds are allowed, for a slow or busy machine.
    assert clf.fit_seconds_ <= 30 + 10 * 3, clf.fit_seconds_


def test_pause_freezes_the_run_and_resume_finishes_it_within_its_budget():
    client, h = _client()
    run_id = _start(client, h, budget=10)
    _wait(client, h, run_id, ("running",))
    t_start = time.time()
    _first_trial(run_id)
    r = client.post(f"/api/runs/{run_id}/pause", headers=h)
    assert r.status_code == 200 and r.json()["state"] == "paused"
    proc = psutil.Process(runner._PROCS[run_id].pid)
    cpu0 = sum(proc.cpu_times()[:2])
    n0 = len([e for e in runner.read_events(run_id)[0] if e["type"] == "trial"])
    time.sleep(4)
    assert sum(proc.cpu_times()[:2]) - cpu0 < 0.2  # frozen: no CPU used
    assert len([e for e in runner.read_events(run_id)[0] if e["type"] == "trial"]) == n0  # no trials while paused
    assert client.get(f"/api/runs/{run_id}", headers=h).json()["status"]["state"] == "paused"
    assert [r["state"] for r in runner.active_runs()] == ["paused"]
    assert client.post(f"/api/runs/{run_id}/pause", headers=h).status_code == 409  # already paused
    r = client.post(f"/api/runs/{run_id}/resume", headers=h)
    assert r.status_code == 200 and r.json()["state"] == "running" and r.json()["paused_total"] >= 4
    paused = r.json()["paused_total"]
    st = _wait(client, h, run_id, ("done", "failed"))
    wall = time.time() - t_start
    assert st["status"]["state"] == "done", st["status"]
    events = runner.read_events(run_id)[0]
    kinds = [e["type"] for e in events]
    assert kinds.index("paused") < kinds.index("resumed")
    # the run's own times leave the pause out (absolute limits would break on a busy machine)
    fit_seconds = st["result"]["arms"][0]["fit_seconds"]
    assert fit_seconds <= wall - paused + 1, (fit_seconds, wall, paused)
    trials = [e for e in events if e["type"] == "trial"]
    assert max(t["elapsed"] for t in trials) <= fit_seconds + 1
    assert client.post(f"/api/runs/{run_id}/resume", headers=h).status_code == 409  # not paused


def test_stop_a_paused_run_then_start_it_again():
    client, h = _client()
    run_id = _start(client, h, budget=30)
    _wait(client, h, run_id, ("running",))
    assert client.post(f"/api/runs/{run_id}/restart", headers=h).status_code == 409  # still going
    client.post(f"/api/runs/{run_id}/pause", headers=h)
    pid = runner._PROCS[run_id].pid
    st = client.post(f"/api/runs/{run_id}/cancel", headers=h).json()
    assert st["state"] == "cancelled"
    runner._PROCS[run_id].join(timeout=15)
    assert not psutil.pid_exists(pid) or psutil.Process(pid).status() == psutil.STATUS_ZOMBIE  # really gone
    r = client.post(f"/api/runs/{run_id}/restart", headers=h)
    assert r.status_code == 200
    new_id = r.json()["id"]
    assert new_id != run_id
    old = storage.read_json(runner.run_dir(run_id) / "spec.json")
    new = storage.read_json(runner.run_dir(new_id) / "spec.json")
    assert {k: new[k] for k in ("dataset_id", "target", "arms", "fixes")} == {k: old[k] for k in ("dataset_id", "target", "arms", "fixes")}
    runner.cancel(new_id)


def test_tray_shows_paused_runs_without_the_paused_time():
    lines = tray.status_lines({}, False, [dict(id="r", dataset="d.csv", target="y", state="paused", started=1000.0,
                                               budget=600, paused=100.0)], dict(cpu=None, gpus=None), 1300.0)
    assert lines["runs"] == ["d.csv → y · paused at 3:20 of 10:00"]
