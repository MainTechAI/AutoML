"""AutoML Studio as a desktop app: the local server in a native window.

    python -m automl_studio --desktop          (needs: pip install pywebview)
    "AutoML Studio" from the installers built by .github/workflows/desktop.yml

Nothing changes about where data lives: the server listens on 127.0.0.1 only, datasets, runs and keys stay in
``AUTOML_STUDIO_HOME`` (default ``~/.automl_studio``), and the window shows the same interface as the browser.
The window uses the system web view (Edge WebView2 on Windows, WebKit on macOS); without pywebview the default
browser opens instead.

A tray icon (``automl_studio/tray.py``) shows whether an interface is connected, the runs in progress and CPU,
RAM and GPU use, and quits the app. Closing the window quits too, unless runs are in progress: then the window
hides and the runs go on, and the tray icon says so.

``--self-test`` starts the server without a window, imports a small table, runs a 10-second search in a
separate process and checks the result; packaged builds also check that the tray and (on Windows) the native
window can load. The installer builds run it on every platform, so a packaged app that cannot train a model is
never published.
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
import threading
import time
from pathlib import Path
from urllib.parse import urlparse


def _log_to_file() -> None:
    """A windowed app has no console: keep the server's warnings and errors in a log file."""
    from . import storage
    logging.basicConfig(filename=storage.home() / "desktop.log", level=logging.WARNING,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    for name in ("uvicorn", "uvicorn.error", "uvicorn.access"):
        logging.getLogger(name).handlers = []
        logging.getLogger(name).propagate = True


def unblock_bundled_dlls() -> int:
    """Windows marks every file unzipped from a downloaded archive as coming from the internet ("Mark of the Web",
    a Zone.Identifier stream). .NET Framework refuses to load marked assemblies, so pythonnet, and with it the
    native window, fails ("Failed to resolve Python.Runtime.Loader.Initialize"). Remove the mark from the app's own
    .NET DLLs; it is what "Unblock" in the file's properties does. Returns how many were unblocked."""
    if sys.platform != "win32" or not getattr(sys, "frozen", False):
        return 0
    root = Path(getattr(sys, "_MEIPASS", Path(sys.executable).parent))
    n = 0
    for sub in ("pythonnet", "clr_loader", "webview"):
        for dll in (root / sub).rglob("*.dll"):
            try:
                os.remove(f"{dll}:Zone.Identifier")
                n += 1
            except OSError:  # not marked, or a read-only folder (then the browser fallback still works)
                pass
    if n:
        logging.getLogger(__name__).warning("unblocked %d downloaded DLLs of the native window", n)
    return n


def start_server(port: int = 0):
    """Start the API and UI in a background thread; returns (server, launch_url) once it accepts requests."""
    import uvicorn
    from .__main__ import free_port
    from .server import app, local_link  # imported here, so a missing module shows its real traceback
    port = free_port(port or 8765)
    # asyncio and h11: pure-Python, so a packaged app never depends on optional uvloop/httptools builds
    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning", log_config=None,
                            loop="asyncio", http="h11", ws="none", lifespan="off")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, name="studio-server", daemon=True)
    thread.start()
    for _ in range(300):
        if server.started:
            return server, local_link(port)
        if not thread.is_alive():
            break
        time.sleep(0.1)
    raise RuntimeError("the AutoML Studio server did not start; see desktop.log in the studio folder")


def _say(msg: str) -> None:
    """Print, and keep a copy in selftest.log (a windowed executable has no console to print to)."""
    from . import storage
    print(msg, flush=True)
    with open(storage.home() / "selftest.log", "a", encoding="utf-8") as f:
        f.write(msg + "\n")


def self_test(url: str) -> int:
    """Upload a table, run a short search in a separate process, check the result. Exit code 0 on success."""
    import io
    import re

    import httpx
    import numpy as np
    import pandas as pd
    # Follow the launch link's redirect with a cookie-keeping client so this proves the page is really served.
    with httpx.Client(follow_redirects=True, timeout=30) as probe:
        page = probe.get(url)
        page.raise_for_status()
    token = re.search(r'name="studio-token" content="([^"]+)"', page.text).group(1)
    base = str(page.url.copy_with(path="/", query=None))
    h = {"x-studio-token": token}
    with httpx.Client(base_url=base, headers=h, timeout=60) as c:
        _say(f"health: {c.get('/api/health').json()['ok']}, studio folder: {os.environ.get('AUTOML_STUDIO_HOME', '~/.automl_studio')}")
        rng = np.random.RandomState(0)
        df = pd.DataFrame(dict(a=rng.randn(300), b=rng.choice(["x", "y", "z"], 300)))
        df["label"] = np.where(df.a + (df.b == "x") > 0.3, "yes", "no")
        buf = io.BytesIO()
        df.to_csv(buf, index=False)
        ds = c.post("/api/datasets", files={"file": ("selftest.csv", buf.getvalue(), "text/csv")}).json()
        plan = dict(title="self-test", time_budget=10, metric="roc_auc", models=["logreg", "hist_gb"], imbalance=None,
                    max_model_bytes=None, max_predict_ms=None, warm_start=[])
        run_id = c.post("/api/runs", json=dict(dataset_id=ds["id"], target="label", arms=[plan])).json()["id"]
        for _ in range(240):
            st = c.get(f"/api/runs/{run_id}").json()
            if st["status"].get("state") in ("done", "failed", "cancelled"):
                break
            time.sleep(0.5)
        state = st["status"].get("state")
        if state != "done":
            _say(f"self-test FAILED: {state} {st['status'].get('error')}")
            return 1
        auc = st["result"]["arms"][0]["metrics"]["roc_auc"]
        _say(f"run finished, test ROC AUC {auc:.3f}")
        if auc <= 0.7:
            _say("self-test FAILED: the score is too low")
            return 1
    if getattr(sys, "frozen", False):  # the packaged app must also have its tray and native window
        try:
            _check_desktop_parts()
        except Exception as e:  # noqa: BLE001
            _say(f"self-test FAILED: {type(e).__name__}: {e}")
            return 1
    _say("self-test passed")
    return 0


def _check_desktop_parts() -> None:
    _check_model_libraries()
    from . import tray
    if sys.platform.startswith("linux") and not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
        _say("tray: not checked (no display)")
    else:
        _say(tray.check())
    if sys.platform == "win32":
        n = unblock_bundled_dlls()
        import webview.platforms.winforms  # noqa: F401 - loads pythonnet and WebView2: what a window needs
        _say(f"native window: ok ({n} downloaded DLLs unblocked)")


def _check_model_libraries() -> None:
    """Fit a tiny model with every bundled boosting library: a packaged app with a broken or missing native
    library (e.g. after trimming the build) fails here instead of in a user's search."""
    import numpy as np
    rng = np.random.RandomState(0)
    X, y = rng.randn(80, 3), np.r_[np.zeros(40), np.ones(40)].astype(int)
    fitted = []
    for name, make in [("lightgbm", lambda: __import__("lightgbm").LGBMClassifier(n_estimators=5, verbose=-1)),
                       ("xgboost", lambda: __import__("xgboost").XGBClassifier(n_estimators=5)),
                       ("catboost", lambda: __import__("catboost").CatBoostClassifier(iterations=5, verbose=0,
                                                                                       allow_writing_files=False))]:
        try:
            model = make()
        except ImportError:
            continue  # not installed in this build
        model.fit(X, y)
        assert model.predict_proba(X).shape == (80, 2), name
        fitted.append(name)
    _say(f"model libraries: ok ({', '.join(fitted)})")


def _in_browser(url: str, online_link: str) -> int:
    """No native window: open the browser, and keep running until Quit in the tray (or Ctrl+C)."""
    from . import __version__, tray
    from .__main__ import open_link
    print(f"AutoML Studio is running at {url}  (press Ctrl+C to stop)", flush=True)
    quit_event = threading.Event()
    tray.start(url, online_link, __version__, quit=quit_event.set)
    open_link(url)
    while not quit_event.wait(1.0):
        pass
    from . import runner
    runner.cancel_all()
    return 0


def _in_window(webview, url: str, online_link: str, debug: bool) -> int:
    """The studio in a native window, with the tray icon. Closing the window while runs are in progress hides it
    instead, so the runs go on; Quit in the tray ends everything."""
    from . import __version__, runner, storage, tray
    webview.settings["ALLOW_DOWNLOADS"] = True                  # model files and prediction scripts
    webview.settings["OPEN_EXTERNAL_LINKS_IN_BROWSER"] = True   # papers, docs, GitHub
    window = webview.create_window("AutoML Studio", url, width=1380, height=920, min_size=(960, 640),
                                   text_select=True)
    state = dict(quitting=False, tray=None)

    def show():
        window.show()
        try:
            window.restore()
        except Exception:  # noqa: BLE001 - not minimised
            pass

    def quit_app():
        state["quitting"] = True
        window.destroy()

    def on_closing():
        icon = state["tray"]
        n = len(runner.active_runs())
        if state["quitting"] or icon is None or n == 0:
            return True                                          # close the window, and with it the app
        threading.Timer(0.05, window.hide).start()               # not from inside the event: the GUI waits on it
        icon.window_open = False
        verb = "runs are" if n != 1 else "run is"
        icon.notify(f"{n} {verb} still in progress, so AutoML Studio keeps running here. Quit it from this icon.")
        return False

    window.events.closing += on_closing

    def started():
        state["tray"] = tray.start(url, online_link, __version__, show=show, quit=quit_app)

    if sys.platform == "darwin":
        started()  # pystray joins the Cocoa loop that webview.start runs on this thread
    webview.start(func=None if sys.platform == "darwin" else started, debug=debug,
                  private_mode=False,                            # keep theme and layout preferences
                  storage_path=str(storage.home() / "webview"),
                  gui="edgechromium" if sys.platform == "win32" else None)  # WebView2, never old IE
    if state["tray"] is not None and state["tray"].icon is not None:
        try:
            state["tray"].icon.stop()  # the window closed: take the icon away too, no dead icon left behind
        except Exception:  # noqa: BLE001 - already stopped by Quit
            pass
    runner.cancel_all()  # runs are child processes of this app; never leave them orphaned
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="AutoML Studio desktop app")
    ap.add_argument("--port", type=int, default=0)
    ap.add_argument("--self-test", action="store_true", help="check that the app can train a model, then exit")
    ap.add_argument("--browser", action="store_true", help="open the default browser instead of a window")
    ap.add_argument("--debug", action="store_true", help="enable the web inspector")
    args, _ = ap.parse_known_args(argv)  # ignore arguments added by the OS (e.g. macOS -psn_…)
    if not args.self_test:
        _log_to_file()
    server, url = start_server(args.port)
    try:
        if args.self_test:
            return self_test(url)
        from .server import hosted_link  # not "from . import server": that name is the running uvicorn server
        online_link = hosted_link(urlparse(url).port)
        unblock_bundled_dlls()
        try:
            import webview
        except ImportError:
            webview = None
        if webview is None or args.browser:
            return _in_browser(url, online_link)
        try:
            return _in_window(webview, url, online_link, args.debug)
        except Exception:  # noqa: BLE001 - no usable web view (e.g. WebView2 missing): use the browser
            logging.getLogger(__name__).exception("no native window; opening the browser")
            return _in_browser(url, online_link)
    except KeyboardInterrupt:
        return 0
    finally:
        server.should_exit = True


def entry() -> None:
    """Entry point of the packaged app (PyInstaller): run-processes re-launch the executable, so multiprocessing
    must take over before anything else."""
    import multiprocessing
    multiprocessing.freeze_support()
    if getattr(sys, "frozen", False):
        os.environ.setdefault("AUTOML_STUDIO_DESKTOP", "1")
    sys.exit(main())
