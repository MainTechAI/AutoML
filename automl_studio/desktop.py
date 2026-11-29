"""AutoML Studio as a desktop app: the local server in a native window.

    python -m automl_studio --desktop          (needs: pip install pywebview)
    "AutoML Studio" from the installers built by .github/workflows/desktop.yml

Nothing changes about where data lives: the server listens on 127.0.0.1 only, datasets, runs and keys stay in
``AUTOML_STUDIO_HOME`` (default ``~/.automl_studio``), and the window shows the same interface as the browser.
The window uses the system web view (Edge WebView2 on Windows, WebKit on macOS); without pywebview the default
browser opens instead.

``--self-test`` starts the server without a window, imports a small table, runs a 10-second search in a
separate process and checks the result. The installer builds run it on every platform, so a packaged app that
cannot train a model is never published.
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
import threading
import time
import webbrowser


def _log_to_file() -> None:
    """A windowed app has no console: keep the server's warnings and errors in a log file."""
    from . import storage
    logging.basicConfig(filename=storage.home() / "desktop.log", level=logging.WARNING,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    for name in ("uvicorn", "uvicorn.error", "uvicorn.access"):
        logging.getLogger(name).handlers = []
        logging.getLogger(name).propagate = True


def start_server(port: int = 0):
    """Start the API and UI in a background thread; returns (server, url) once it accepts requests."""
    import uvicorn
    from .__main__ import free_port
    from .server import app  # imported here, so a missing module shows its real traceback
    port = free_port(port or 8765)
    # asyncio and h11: pure-Python, so a packaged app never depends on optional uvloop/httptools builds
    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning", log_config=None,
                            loop="asyncio", http="h11", ws="none", lifespan="off")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, name="studio-server", daemon=True)
    thread.start()
    for _ in range(300):
        if server.started:
            return server, f"http://127.0.0.1:{port}/"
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
    token = re.search(r'name="studio-token" content="([^"]+)"', httpx.get(url, timeout=30).text).group(1)
    h = {"x-studio-token": token}
    with httpx.Client(base_url=url, headers=h, timeout=60) as c:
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
        _say(f"self-test passed: run finished, test ROC AUC {auc:.3f}")
        return 0 if auc > 0.7 else 1


def _in_browser(url: str) -> int:
    print(f"AutoML Studio is running at {url}  (press Ctrl+C to stop)", flush=True)
    webbrowser.open(url)
    while True:
        time.sleep(3600)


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
        try:
            import webview
        except ImportError:
            webview = None
        if webview is None or args.browser:
            return _in_browser(url)
        from . import storage
        webview.settings["ALLOW_DOWNLOADS"] = True                  # model files and prediction scripts
        webview.settings["OPEN_EXTERNAL_LINKS_IN_BROWSER"] = True   # papers, docs, GitHub
        webview.create_window("AutoML Studio", url, width=1380, height=920, min_size=(960, 640), text_select=True)
        try:
            webview.start(debug=args.debug, private_mode=False,      # keep theme and layout preferences
                          storage_path=str(storage.home() / "webview"),
                          gui="edgechromium" if sys.platform == "win32" else None)  # WebView2, never old IE
        except Exception:  # noqa: BLE001 - no usable web view (e.g. WebView2 missing): use the browser
            logging.getLogger(__name__).exception("no native window; opening the browser")
            return _in_browser(url)
        return 0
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
