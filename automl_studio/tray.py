"""Tray icon of the desktop app: what the studio is doing, and a way to quit it.

The menu shows whether an interface is connected (the app's window, a browser tab, or the online interface), the
runs in progress with their elapsed and planned time, and CPU, RAM and NVIDIA GPU use. It opens the studio or the
online interface, stops all runs, and quits. The icon gets a green dot while runs are in progress.

Needs pystray and Pillow, and psutil for CPU and RAM. Without pystray the app runs as before, without a tray.
GPU use comes from nvidia-smi, which ships with the NVIDIA driver; other GPUs are not shown (training runs on the
CPU anyway).
"""
from __future__ import annotations

import logging
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Callable

log = logging.getLogger(__name__)
MAX_RUN_LINES = 5
MAX_GPU_LINES = 2


def _gb(n: float) -> str:
    return f"{n / 2**30:.1f}"


def _duration(seconds: float) -> str:
    s = max(0, int(seconds))
    return f"{s // 3600}:{s % 3600 // 60:02d}:{s % 60:02d}" if s >= 3600 else f"{s // 60}:{s % 60:02d}"


class Gpu:
    """NVIDIA GPU use from nvidia-smi, read at most every 5 seconds."""

    def __init__(self):
        self.exe = shutil.which("nvidia-smi")
        if not self.exe and sys.platform == "win32":
            p = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / "nvidia-smi.exe"
            self.exe = str(p) if p.exists() else None
        self._at, self._value = 0.0, None

    def read(self) -> list[dict] | None:
        if not self.exe:
            return None
        if time.time() - self._at < 5:
            return self._value
        try:
            out = subprocess.run([self.exe, "--query-gpu=name,utilization.gpu,memory.used,memory.total",
                                  "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=3,
                                 creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))  # no console flash
            rows = [[c.strip() for c in line.split(",")] for line in out.stdout.splitlines() if line.strip()]
            value = [dict(name=r[0], util=float(r[1]), used=float(r[2]) * 2**20, total=float(r[3]) * 2**20)
                     for r in rows if len(r) == 4] or None  # memory in MiB
        except Exception:  # noqa: BLE001 - no driver, timeout, odd output: show no GPU
            value = None
        self._at, self._value = time.time(), value
        return value


_cpu = dict(at=0.0, value=0.0)


def system_stats(gpu: Gpu) -> dict:
    """CPU (whole computer), RAM (computer and the studio with its run processes) and GPUs."""
    out = dict(cpu=None, ram_used=None, ram_total=None, studio_ram=None, gpus=gpu.read())
    try:
        import psutil
    except ImportError:
        return out
    if time.time() - _cpu["at"] >= 1.0:  # psutil measures since its last call; too soon after it reads 0%
        _cpu.update(at=time.time(), value=psutil.cpu_percent(interval=None))
    out["cpu"] = _cpu["value"]
    vm = psutil.virtual_memory()
    out["ram_used"], out["ram_total"] = vm.total - vm.available, vm.total
    try:
        me = psutil.Process()
        total = 0
        for p in [me] + me.children(recursive=True):
            try:
                total += p.memory_info().rss
            except psutil.Error:
                pass
        out["studio_ram"] = total
    except psutil.Error:
        pass
    return out


def status_lines(connected: dict, window_open: bool, runs: list[dict], stats: dict, now: float) -> dict:
    """The texts of the menu and the tooltip, from the current state (a pure function, so it is easy to test)."""
    parts = []
    if window_open:
        parts.append("app window")
    elif connected.get("local"):
        parts.append("browser")
    if connected.get("online"):
        parts.append("online interface")
    status = f"Connected: {' and '.join(parts)}" if parts else "Not connected: no interface open"

    run_lines = []
    for r in runs:
        name = " → ".join(str(x) for x in (r.get("dataset"), r.get("target")) if x) or r["id"]
        if r.get("state") == "queued" or r.get("started") is None:
            run_lines.append(f"{name} · waiting to start")
        else:
            planned = f" of {_duration(r['budget'])}" if r.get("budget") else ""
            used = _duration(now - r["started"] - (r.get("paused") or 0.0))  # paused time does not count
            run_lines.append(f"{name} · {'paused at ' if r.get('state') == 'paused' else ''}{used}{planned}")
    runs_title = f"Runs in progress: {len(runs)}" if runs else "No runs in progress"
    if len(run_lines) > MAX_RUN_LINES:
        run_lines = run_lines[:MAX_RUN_LINES - 1] + [f"… and {len(run_lines) - MAX_RUN_LINES + 1} more"]

    if stats.get("cpu") is None:
        usage = "CPU and RAM: not available (psutil missing)"
    else:
        usage = f"CPU {stats['cpu']:.0f}% · RAM {_gb(stats['ram_used'])} of {_gb(stats['ram_total'])} GB"
        if stats.get("studio_ram"):
            usage += f" (studio {_gb(stats['studio_ram'])} GB)"
    gpus = stats.get("gpus")
    gpu_lines = [f"GPU {g['util']:.0f}% · {_gb(g['used'])} of {_gb(g['total'])} GB · {g['name']}"
                 for g in gpus[:MAX_GPU_LINES]] if gpus else ["GPU: no NVIDIA GPU found"]

    tip = ["AutoML Studio", f"{len(runs)} run{'s' if len(runs) != 1 else ''}" if runs else "idle"]
    if stats.get("cpu") is not None:
        tip.append(f"CPU {stats['cpu']:.0f}% · RAM {100 * stats['ram_used'] / stats['ram_total']:.0f}%")
    if gpus:
        tip.append(f"GPU {gpus[0]['util']:.0f}%")
    tip.append("connected" if parts else "not connected")
    return dict(status=status, runs_title=runs_title, runs=run_lines, usage=usage, gpus=gpu_lines,
                tooltip=" · ".join(tip)[:120])  # Windows cuts tooltips at 127 characters


def icon_path() -> Path | None:
    base = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parents[1]))
    p = base / "desktop" / "icon.png"
    return p if p.exists() else None


def icon_image(busy: bool):
    """The app icon, with a green dot while runs are in progress."""
    from PIL import Image, ImageDraw
    size = 64
    path = icon_path()
    if path:
        img = Image.open(path).convert("RGBA").resize((size, size), Image.LANCZOS)
    else:
        img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
        ImageDraw.Draw(img).ellipse((4, 4, size - 4, size - 4), fill=(32, 120, 200, 255))
    if busy:
        d = ImageDraw.Draw(img)
        d.ellipse((size - 26, size - 26, size - 1, size - 1), fill=(255, 255, 255, 255))
        d.ellipse((size - 23, size - 23, size - 4, size - 4), fill=(34, 197, 94, 255))
    return img


class Tray:
    """The tray icon. ``show`` brings up the app's window (None: open the studio in the browser); ``quit`` closes
    the app after the tray has cancelled the runs."""

    def __init__(self, url: str, online_link: str, version: str, *, show: Callable[[], None] | None = None,
                 quit: Callable[[], None] | None = None):
        self.url, self.online_link, self.version = url, online_link, version
        self.show_cb, self.quit_cb = show, quit
        self.window_open = show is not None
        self.gpu = Gpu()
        self.runs: list[dict] = []
        self.lines = status_lines({}, self.window_open, [], {}, time.time())
        self.icon = None
        self._busy = False
        self._stop = threading.Event()
        try:
            import psutil
            psutil.cpu_percent(interval=None)  # the first reading is meaningless; prime it
            _cpu["at"] = time.time()
        except ImportError:
            pass

    # ----------------------------------------------------------------------------- state
    def refresh(self) -> None:
        from . import runner, server
        self.runs = runner.active_runs()
        self.lines = status_lines(server.connected(), self.window_open, self.runs, system_stats(self.gpu), time.time())
        if self.icon is None:
            return
        self.icon.title = self.lines["tooltip"]
        if bool(self.runs) != self._busy:
            self._busy = bool(self.runs)
            self.icon.icon = icon_image(self._busy)
        self.icon.update_menu()

    def _loop(self) -> None:
        while not self._stop.wait(2.0):
            try:
                self.refresh()
            except Exception:  # noqa: BLE001 - never let the status loop kill the app
                log.exception("tray refresh failed")

    # ----------------------------------------------------------------------------- menu
    def menu(self):
        from pystray import Menu, MenuItem as Item

        def text(key):
            return lambda item: self.lines[key]

        def nth(key, k):
            return Item(lambda item: self.lines[key][k] if k < len(self.lines[key]) else "", None, enabled=False,
                        visible=lambda item: k < len(self.lines[key]))

        return Menu(
            Item(f"AutoML Studio {self.version}", None, enabled=False),
            Item(text("status"), None, enabled=False),
            Menu.SEPARATOR,
            Item(text("runs_title"), None, enabled=False),
            *[nth("runs", k) for k in range(MAX_RUN_LINES)],
            Menu.SEPARATOR,
            Item(text("usage"), None, enabled=False),
            *[nth("gpus", k) for k in range(MAX_GPU_LINES)],
            Menu.SEPARATOR,
            Item("Open AutoML Studio", self.open, default=True),
            Item("Open online interface", self.open_online),
            Item("Stop all runs", self.stop_runs, enabled=lambda item: bool(self.runs)),
            Menu.SEPARATOR,
            Item("Quit AutoML Studio", self.quit),
        )

    def open(self, *_):
        if self.show_cb is not None:
            self.show_cb()
            self.window_open = True
        else:
            from .__main__ import open_link
            open_link(self.url)

    def open_online(self, *_):
        from .__main__ import open_link
        open_link(self.online_link)

    def stop_runs(self, *_):
        from . import runner
        n = runner.cancel_all()
        self.notify(f"Stopped {n} run{'s' if n != 1 else ''}.")
        self.refresh()

    def quit(self, *_):
        from . import runner
        self._stop.set()
        try:
            runner.cancel_all()
        finally:
            # if something hangs (a run process that will not die, a stuck window), still exit
            watchdog = threading.Timer(15, lambda: os._exit(0))
            watchdog.daemon = True
            watchdog.start()
            if self.icon is not None:
                self.icon.stop()
            if self.quit_cb is not None:
                self.quit_cb()

    def notify(self, message: str) -> None:
        if self.icon is not None and getattr(self.icon, "HAS_NOTIFICATION", False):
            try:
                self.icon.notify(message, "AutoML Studio")
            except Exception:  # noqa: BLE001
                log.exception("tray notification failed")

    # ----------------------------------------------------------------------------- lifecycle
    def build(self):
        import pystray
        self.icon = pystray.Icon("automl_studio", icon_image(False), "AutoML Studio", self.menu())
        return self.icon

    def start(self) -> None:
        """Show the icon without blocking: on macOS inside the app's own Cocoa loop (pywebview runs it), elsewhere
        in a thread of its own."""
        self.build()
        if sys.platform == "darwin":
            self.icon.run_detached()
        else:
            threading.Thread(target=self.icon.run, name="tray", daemon=True).start()
        threading.Thread(target=self._loop, name="tray-status", daemon=True).start()


def start(url: str, online_link: str, version: str, **callbacks) -> Tray | None:
    """Start the tray icon, or return None (and log why) when this system cannot show one."""
    try:
        tray = Tray(url, online_link, version, **callbacks)
        tray.start()
        return tray
    except Exception:  # noqa: BLE001 - no pystray, no system tray (e.g. some Linux desktops): run without it
        log.warning("no tray icon", exc_info=True)
        return None


def check() -> str:
    """For --self-test: build the icon and its menu without showing them; raises if the tray cannot work."""
    tray = Tray("http://127.0.0.1:1/", "https://example.invalid/", "test")
    lines = status_lines({"local": True}, False, [dict(id="run_1", dataset="d.csv", target="y", state="running",
                                                       started=time.time() - 75, budget=600)],
                         dict(cpu=12.0, ram_used=2**33, ram_total=2**34, studio_ram=2**30, gpus=None), time.time())
    assert lines["runs"] == ["d.csv → y · 1:15 of 10:00"], lines["runs"]
    tray.build()
    icon_image(True)
    return f"tray: ok ({'app icon' if icon_path() else 'fallback icon'}; {lines['usage']})"
