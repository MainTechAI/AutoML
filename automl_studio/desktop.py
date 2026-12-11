"""AutoML Studio as a desktop app: the local server in a native window.

    python -m automl_studio --desktop          (needs: pip install pywebview)
    "AutoML Studio" from the installers built by .github/workflows/desktop.yml

Nothing changes about where data lives: the server listens on 127.0.0.1 only, datasets, runs and keys stay in
``AUTOML_STUDIO_HOME`` (default ``~/.automl_studio``), and the window shows the same interface as the browser.
The window uses the system web view (Edge WebView2 on Windows, WebKit on macOS); without pywebview the default
browser opens instead.

The window opens where it was closed: its position, its size and whether it was maximised are kept in
``window.json`` in the studio folder (see WindowMemory), with the page's theme, so the window's background matches
the page while it loads and while it catches up with a resize (see BACKGROUND). The app also updates itself from
the GitHub releases (``automl_studio/updates.py``) and downloads PyTorch on request (``automl_studio/runtimes.py``);
both use short-lived helper processes that are this same executable started with ``--studio-child`` (see entry()).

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
    _check_helper_process()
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


def _check_helper_process() -> None:
    """The runtime installer starts this executable again to run pip (runtimes.child_command): prove that the
    helper starts, that pip is in the build, and that its output can be read."""
    import subprocess

    from . import runtimes
    done = subprocess.run(runtimes.child_command("pip") + ["--version"], capture_output=True, text=True, timeout=120,
                          env=runtimes._child_env(), stdin=subprocess.DEVNULL,
                          creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    assert done.returncode == 0 and done.stdout.startswith("pip "), f"pip helper: {done.stdout} {done.stderr}"
    _say(f"runtime installer: ok ({' '.join(done.stdout.split()[:2])}, wheels for {runtimes.abi_tag()} "
         f"{runtimes.platform_key()})")


# ----------------------------------------------------------------------------- the window's place on the screen
WINDOW_SIZE = (1380, 920)
MIN_SIZE = (960, 640)

# What the window shows where the page has not been drawn: while it loads, and for a moment after every resize
# (maximising, snapping, coming back from the taskbar), until the web view has repainted at the new size. This is
# the page's own background (--glacier in web/src/styles.css), so the gap is never a white flash.
BACKGROUND = {"light": "#e6f3f4", "dark": "#0b1d22"}

# The theme the page shows: its own setting (Settings > Look, kept in the web view's storage) or the system's.
PAGE_THEME_JS = """(() => {
  let t = null;
  try { t = localStorage.getItem("studio.theme"); } catch (e) {}
  t = t || document.documentElement.dataset.theme;
  return t === "light" || t === "dark" ? t : matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
})()"""


def system_theme() -> str:
    """"dark" or "light": what the system asks apps to use, which is what the page follows until the user picks
    a theme in Settings."""
    try:
        if sys.platform == "win32":
            import winreg
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER,
                                r"Software\Microsoft\Windows\CurrentVersion\Themes\Personalize") as key:
                return "light" if winreg.QueryValueEx(key, "AppsUseLightTheme")[0] else "dark"
        if sys.platform == "darwin":
            import subprocess
            done = subprocess.run(["defaults", "read", "-g", "AppleInterfaceStyle"], capture_output=True, text=True,
                                  timeout=5)
            return "dark" if done.stdout.strip().lower() == "dark" else "light"
    except Exception:  # noqa: BLE001 - unknown: the page's default
        pass
    return "light"


def window_background(saved) -> str:
    """The window's background colour: the theme the page had when it was last open, else the system's."""
    theme = saved.get("theme") if isinstance(saved, dict) else None
    return BACKGROUND.get(theme) or BACKGROUND[system_theme()]


def _paint_native(window, colour: str) -> None:
    """Change the background of a window that is already open (Windows: the form and the WebView2 control)."""
    if sys.platform != "win32":
        return  # elsewhere the colour given to create_window stays until the next start
    from System import Func, Type
    from System.Drawing import ColorTranslator
    form = window.native
    c = ColorTranslator.FromHtml(colour)

    def paint():
        form.BackColor = c
        form.browser.webview.DefaultBackgroundColor = c

    form.Invoke(Func[Type](paint))


def restore_window(saved, screens) -> dict:
    """Where to open the window: ``create_window`` arguments from what the last session saved.

    The size comes back as it was (never under the minimum), and so does "maximised". The position comes back
    only if the window's title bar would be on one of the screens that are connected now: a window remembered on
    a monitor that is gone opens centred instead of out of reach. ``screens``: pywebview's, or None if unknown."""
    out = dict(width=WINDOW_SIZE[0], height=WINDOW_SIZE[1])
    if not isinstance(saved, dict):
        return out
    try:
        width, height = int(saved["width"]), int(saved["height"])
    except (KeyError, TypeError, ValueError):
        return out
    width, height = max(width, MIN_SIZE[0]), max(height, MIN_SIZE[1])
    if saved.get("maximized") is True:
        out["maximized"] = True
    try:
        x, y = int(saved["x"]), int(saved["y"])
    except (KeyError, TypeError, ValueError):
        x = y = None
    if x is not None:
        for s in screens or []:
            # at least 120 px of the title bar inside this screen, and the bar itself not under its bottom edge
            if x + width - 120 >= s.x and x + 120 <= s.x + s.width and s.y - 12 <= y <= s.y + s.height - 80:
                width, height = min(width, s.width), min(height, s.height)
                out.update(x=x, y=y)
                break
    out.update(width=width, height=height)
    return out


class WindowMemory:
    """Keeps the window's position, size and maximised state in a file while the app runs.

    A maximised or minimised window reports the screen's size (or, on Windows, a position far off-screen); what
    is kept is the size and position of the *normal* window, so un-maximising after a restart gives the window
    the user arranged. Moves and resizes arrive in bursts while dragging, and a maximise arrives as a move, a
    resize and the "maximised" event in no fixed order: changes are written once things are quiet for a moment,
    and dropped if the window turns out to be maximised or minimised by then."""

    def __init__(self, path: Path, initial: dict | None = None, delay: float = 0.4):
        initial = initial or {}
        self.path, self.delay = path, delay
        self.bounds = {k: int(initial[k]) for k in ("x", "y", "width", "height") if initial.get(k) is not None}
        self.maximized = bool(initial.get("maximized"))
        self.minimized = False
        self.theme = initial.get("theme") if initial.get("theme") in BACKGROUND else None
        self._pending: dict = {}
        self._timer: threading.Timer | None = None
        self._lock = threading.Lock()

    def attach(self, window) -> None:
        window.events.moved += self.on_moved
        window.events.resized += self.on_resized
        window.events.maximized += self.on_maximized
        window.events.minimized += self.on_minimized
        window.events.restored += self.on_restored

    def on_moved(self, x, y):
        self._later(x=int(x), y=int(y))

    def on_resized(self, width, height):
        self._later(width=int(width), height=int(height))

    def on_maximized(self):
        with self._lock:
            self.maximized, self.minimized = True, False
            self._pending.clear()
        self.save()

    def on_minimized(self):
        with self._lock:
            self.minimized = True
            self._pending.clear()

    def on_restored(self):
        with self._lock:
            self.maximized = self.minimized = False
        self.save()

    def page_theme(self, theme) -> bool:
        """The page reports its theme (see PAGE_THEME_JS). Returns True if it changed: then it is saved, and the
        window's background should follow."""
        if theme not in BACKGROUND or theme == self.theme:
            return False
        with self._lock:
            self.theme = theme
        self.save()
        return True

    def _later(self, **change) -> None:
        with self._lock:
            self._pending.update(change)
            if self._timer is not None:
                self._timer.cancel()
            self._timer = threading.Timer(self.delay, self.settle)
            self._timer.daemon = True
            self._timer.start()

    def settle(self) -> None:
        """Take over the changes that are waiting, unless they describe a maximised or minimised window."""
        with self._lock:
            pending, self._pending = self._pending, {}
            if self._timer is not None:
                self._timer.cancel()
                self._timer = None
            if self.maximized or self.minimized or not pending:
                return
            if min(pending.get("x", 0), pending.get("y", 0)) <= -30000:  # Windows parks minimised windows there
                return
            if min(pending.get("width", MIN_SIZE[0]), pending.get("height", MIN_SIZE[1])) < 200:
                return
            self.bounds.update(pending)
        self.save()

    def save(self) -> None:
        from . import storage
        with self._lock:
            data = dict(self.bounds, maximized=self.maximized)
            if self.theme:
                data["theme"] = self.theme
        try:
            storage.write_json(self.path, data)
        except OSError:  # a full or read-only disk: the window opens at its default place next time
            logging.getLogger(__name__).warning("could not save the window's position", exc_info=True)


def _in_browser(url: str, online_link: str) -> int:
    """No native window: open the browser, and keep running until Quit in the tray (or Ctrl+C)."""
    from . import __version__, tray, updates
    from .__main__ import open_link
    print(f"AutoML Studio is running at {url}  (press Ctrl+C to stop)", flush=True)
    quit_event = threading.Event()
    updates.set_quit(quit_event.set)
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
    from . import __version__, runner, storage, tray, updates
    webview.settings["ALLOW_DOWNLOADS"] = True                  # model files and prediction scripts
    webview.settings["OPEN_EXTERNAL_LINKS_IN_BROWSER"] = True   # papers, docs, GitHub
    try:
        screens = list(webview.screens)
    except Exception:  # noqa: BLE001 - unknown screens: the size is restored, the position is not
        screens = None
    saved = storage.read_json(storage.home() / "window.json")
    place = restore_window(saved, screens)
    window = webview.create_window("AutoML Studio", url, min_size=MIN_SIZE, text_select=True,
                                   background_color=window_background(saved), **place)
    theme = saved.get("theme") if isinstance(saved, dict) else None
    memory = WindowMemory(storage.home() / "window.json", dict(place, theme=theme))
    memory.attach(window)
    state = dict(quitting=False, tray=None)

    def on_loaded():
        """Learn the page's theme, so the window's background matches it from now on (and at the next start)."""
        try:
            if memory.page_theme(window.evaluate_js(PAGE_THEME_JS)):
                _paint_native(window, BACKGROUND[memory.theme])
        except Exception:  # noqa: BLE001 - only the colour of a gap that lasts a moment
            logging.getLogger(__name__).debug("could not follow the page's theme", exc_info=True)

    window.events.loaded += on_loaded

    def show():
        window.show()
        try:
            # restore() means "normal size": a window that was maximised before it was hidden or minimised
            # comes back maximised
            if memory.maximized:
                window.maximize()
            elif memory.minimized:
                window.restore()
        except Exception:  # noqa: BLE001 - not minimised
            pass

    def quit_app():
        state["quitting"] = True
        window.destroy()

    updates.set_quit(quit_app)

    def on_closing():
        memory.settle()  # a move or resize just before closing counts too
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
        from . import updates
        updates.cleanup()  # the download of the version that is running now, and what an update left behind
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


def _helper(kind: str, args: list[str]) -> int:
    """A helper process of the app: pip or the check of a downloaded runtime (runtimes.py), or the installer of
    a downloaded update (updates.py). No server, no window."""
    try:
        if kind == "apply-update":
            from . import updates
            return updates.child_main(args)
        from . import runtimes
        return runtimes.child_main(kind, args)
    except SystemExit as e:
        if e.code is None:  # a bare sys.exit(), which is how pip ends ``--version``: that is success
            return 0
        if not isinstance(e.code, int):  # sys.exit("message"): Python prints it and exits with 1
            print(e.code, file=sys.stderr)
            return 1
        return e.code
    except BaseException:  # noqa: BLE001 - a helper has no window: the app that started it reads the error.
        import traceback   # Left to escape, the packaged app would show an "Unhandled exception" dialog instead.
        traceback.print_exc()
        return 1


def entry() -> None:
    """Entry point of the packaged app (PyInstaller): run-processes re-launch the executable, so multiprocessing
    must take over before anything else. The app also re-launches itself for its helpers (``--studio-child``)."""
    import multiprocessing
    multiprocessing.freeze_support()
    if getattr(sys, "frozen", False):
        os.environ.setdefault("AUTOML_STUDIO_DESKTOP", "1")
    if len(sys.argv) > 2 and sys.argv[1] == "--studio-child":
        sys.exit(_helper(sys.argv[2], sys.argv[3:]))
    sys.exit(main())
