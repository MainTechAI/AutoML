"""Updates of the desktop app, from this project's GitHub releases.

``status()`` is what the interface shows; asking for it starts a check when the last one is more than six hours
old (once per start at least), unless "Check for updates automatically" is off in Settings. A check is one request
to GitHub's public API for the latest release: no account, no identifier, nothing about the user or the data.

The packaged app then downloads the archive for its platform into ``<studio folder>/updates``, compares its
SHA-256 with the one GitHub publishes for the file (or the release's SHA256SUMS.txt), unpacks it next to the
download, and says that the new version is ready. Nothing of the running app is touched until the user chooses
"Restart and update":

1. the app starts the *new* version's executable from the unpacked folder as a helper
   (``--studio-child apply-update <install folder> <pid>``) and quits;
2. the helper waits for the app to exit, moves the old program files aside (the executable and ``_internal``; on
   macOS the ``.app``), copies the new ones in, and starts the app from its usual place. Nothing else in the
   folder is touched;
3. if anything fails, the old files are moved back and the old version starts again. ``update.log`` in the studio
   folder says what happened.

A pip install is never changed from here: the interface shows the command to run. Where the app's folder cannot
be written (a read-only location, macOS App Translocation), it links to the download instead.
"""
from __future__ import annotations

import hashlib
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from urllib.parse import urlparse

from . import __version__

REPO = "MainTechAI/AutoML"
LATEST_API = f"https://api.github.com/repos/{REPO}/releases/latest"
RELEASE_PAGE = f"https://github.com/{REPO}/releases/latest"
APP_NAME = "AutoML Studio"
ARCHIVES = {"win32": "AutoML-Studio-windows-x64.zip", "darwin": "AutoML-Studio-macos-arm64.zip",
            "linux": "AutoML-Studio-linux-x64.tar.gz"}
PIP_COMMAND = "pip install --upgrade automl-studio"
CHECK_EVERY = 6 * 3600.0
MAX_ARCHIVE = 4 * 1024 ** 3
OLD_SUFFIX = ".old-update"
BUSY = ("checking", "downloading", "unpacking", "restarting")

_lock = threading.RLock()
_state: dict = dict(state="idle", latest=None, notes_url=None, done=0, total=0, error=None, checked=None)
_quit = None  # set by the desktop app: how to close it


class UpdateError(Exception):
    """Something the user can act on (the API answers 400 or 409 with the message)."""


def set_quit(func) -> None:
    global _quit
    _quit = func


def _home() -> Path:
    from . import storage
    return storage.home()


def _folder() -> Path:
    path = _home() / "updates"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _log(message: str) -> None:
    try:
        with open(_home() / "update.log", "a", encoding="utf-8") as f:
            f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {message}\n")
    except OSError:
        pass


def version_tuple(text) -> tuple[int, ...] | None:
    """(2, 5, 1) for "v2.5.1" or "2.5.1"; None for anything else (a pre-release tag is never offered)."""
    m = re.fullmatch(r"v?(\d+(?:\.\d+){0,3})", str(text or "").strip())
    return tuple(int(x) for x in m.group(1).split(".")) if m else None


def is_newer(latest, current=__version__) -> bool:
    a, b = version_tuple(latest), version_tuple(current)
    if a is None or b is None:
        return False
    n = max(len(a), len(b))
    return a + (0,) * (n - len(a)) > b + (0,) * (n - len(b))


# ----------------------------------------------------------------------------- where the app is installed
def frozen() -> bool:
    return bool(getattr(sys, "frozen", False))


def platform_archive() -> str | None:
    import platform
    machine = platform.machine().lower()
    if sys.platform == "win32":
        return ARCHIVES["win32"] if machine in ("amd64", "x86_64") else None
    if sys.platform == "darwin":
        return ARCHIVES["darwin"] if machine == "arm64" else None
    if sys.platform.startswith("linux"):
        return ARCHIVES["linux"] if machine in ("x86_64", "amd64") else None
    return None


def bundle_root(exe: Path | None = None) -> Path | None:
    """What an update replaces: the folder holding the executable and ``_internal`` (Windows, Linux), or the
    ``.app`` (macOS). None when ``exe`` is not laid out like the packaged app."""
    exe = Path(exe or sys.executable)
    if sys.platform == "darwin":
        app = exe.parent.parent.parent
        return app if exe.parent.name == "MacOS" and app.suffix == ".app" else None
    return exe.parent if (exe.parent / "_internal").is_dir() else None


def _exe_in(bundle: Path) -> Path:
    if sys.platform == "darwin":
        return bundle / "Contents" / "MacOS" / APP_NAME
    return bundle / (f"{APP_NAME}.exe" if sys.platform == "win32" else APP_NAME)


def _writable(folder: Path) -> bool:
    # A name of its own for every call: the page asks for the status while a check is running, and two calls
    # sharing one file took it away from each other, which read as "cannot be written to".
    probe = folder / f".write-test-{os.getpid()}-{threading.get_ident()}-{time.monotonic_ns()}"
    try:
        probe.write_bytes(b"")
        probe.unlink(missing_ok=True)
        return True
    except OSError:
        return False


def install_problem() -> str | None:
    """Why this copy of the app cannot update itself, or None when it can."""
    if not frozen():
        return "installed with pip"
    if platform_archive() is None:
        return "There is no desktop build for this kind of computer."
    root = bundle_root()
    if root is None:
        return "The app's files are not laid out as in the release archive."
    if sys.platform == "darwin":
        if "AppTranslocation" in str(root):
            return ("macOS runs the app from a read-only copy. Move AutoML Studio to the Applications folder, "
                    "open it from there, and it can update itself.")
        root = root.parent
    if not _writable(root):
        return "The app's folder cannot be written to, so the new version has to be installed by hand."
    return None


# ----------------------------------------------------------------------------- checking
def _http():
    """The HTTP client for GitHub (a function, so tests can give it a fake transport)."""
    import httpx
    return httpx.Client(timeout=30, follow_redirects=True,
                        headers={"User-Agent": f"automl-studio/{__version__}", "Accept": "application/vnd.github+json",
                                 "X-GitHub-Api-Version": "2022-11-28"})


def _auto() -> bool:
    from . import settings
    return bool(settings.load().get("auto_update", True))


def _runs() -> int:
    from . import runner
    return len(runner.active_runs())


def status() -> dict:
    with _lock:
        out = dict(_state)
    problem = install_problem()
    out.update(current=__version__, auto=_auto(), can_install=problem is None, release_url=RELEASE_PAGE,
               problem=None if problem in (None, "installed with pip") else problem,
               command=None if frozen() else PIP_COMMAND, runs=_runs())
    return out


def _set(**changes) -> None:
    with _lock:
        _state.update(changes)


def maybe_check() -> None:
    """Start a check in the background when one is due (see the module text)."""
    with _lock:
        due = _state["checked"] is None or time.time() - _state["checked"] > CHECK_EVERY
        if not due or _state["state"] in BUSY or _state["state"] == "ready" or not _auto():
            return
    start_check()


def start_check(download: bool | None = None) -> None:
    """Check now, in the background; then download when ``download`` (default: the setting) says so."""
    with _lock:
        if _state["state"] in BUSY:
            return
        _state.update(state="checking", error=None)
    threading.Thread(target=_check_and_download, args=(download,), name="update-check", daemon=True).start()


def _latest_release() -> dict:
    with _http() as client:
        r = client.get(LATEST_API)
        if r.status_code in (403, 429):
            raise UpdateError("GitHub is not answering update checks from this network right now; try again later.")
        r.raise_for_status()
        return r.json()


def _check_and_download(download: bool | None) -> None:
    try:
        release = _latest_release()
    except UpdateError as e:
        _set(state="idle", error=str(e), checked=time.time())
        return
    except Exception as e:  # noqa: BLE001 - no connection, a proxy, an unexpected answer
        _set(state="idle", checked=time.time(),
             error=f"Couldn't check for updates ({type(e).__name__}). Check the internet connection.")
        return
    tag = str(release.get("tag_name") or "")
    notes = release.get("html_url")
    notes = notes if isinstance(notes, str) and notes.startswith(f"https://github.com/{REPO}/") else RELEASE_PAGE
    if not is_newer(tag):
        _set(state="current", latest=tag.lstrip("v") or None, notes_url=notes, checked=time.time(), error=None)
        return
    found = dict(latest=tag.lstrip("v"), notes_url=notes, checked=time.time(), error=None)
    if _staged(tag) is not None:
        _set(state="ready", **found)
    elif install_problem() is None and (download if download is not None else _auto()):
        _set(state="downloading", done=0, total=0, **found)  # no moment of "available": the page keeps following
        _download(release)
    else:
        _set(state="available", **found)


def _asset(release: dict, name: str) -> dict | None:
    return next((a for a in release.get("assets") or [] if a.get("name") == name), None)


def _asset_url(asset: dict) -> str:
    url = str(asset.get("browser_download_url") or "")
    parts = urlparse(url)
    if parts.scheme != "https" or parts.hostname != "github.com" or \
            not parts.path.startswith(f"/{REPO}/releases/download/"):
        raise UpdateError("The release points to a download outside this project's GitHub releases.")
    return url


def _expected_sha256(client, release: dict, asset: dict) -> str:
    """The checksum GitHub publishes for the file, else the one in the release's SHA256SUMS.txt."""
    digest = str(asset.get("digest") or "")
    if re.fullmatch(r"sha256:[0-9a-f]{64}", digest):
        return digest[7:]
    sums = _asset(release, "SHA256SUMS.txt")
    if sums is not None:
        r = client.get(_asset_url(sums))
        r.raise_for_status()
        for line in r.text.splitlines():
            parts = line.split()
            if len(parts) == 2 and parts[1].lstrip("*") == asset["name"] and re.fullmatch(r"[0-9a-f]{64}", parts[0]):
                return parts[0]
    raise UpdateError("The release has no checksum for the download, so it is not installed automatically.")


def _stage_dir(tag: str) -> Path:
    if version_tuple(tag) is None:
        raise UpdateError("unexpected version name")
    return _folder() / f"stage-{tag.lstrip('v')}"


def _staged(tag: str) -> Path | None:
    """The unpacked new version's executable, if that version was downloaded and checked before."""
    try:
        stage = _stage_dir(tag)
    except UpdateError:
        return None
    bundle = stage / (f"{APP_NAME}.app" if sys.platform == "darwin" else APP_NAME)
    exe = _exe_in(bundle)
    return exe if (stage / "ready").is_file() and exe.is_file() else None


def _unpack(archive: Path, stage: Path, name: str) -> None:
    """Unpack the downloaded file; ``name`` is the release file's name (the download has a temporary one)."""
    if sys.platform == "darwin":  # ditto keeps the symlinks and permissions a signed .app needs; zipfile does not
        subprocess.run(["/usr/bin/ditto", "-x", "-k", str(archive), str(stage)], check=True, capture_output=True)
    elif name.endswith(".zip"):
        import zipfile
        with zipfile.ZipFile(archive) as z:
            z.extractall(stage)  # member names are made safe by zipfile: nothing lands outside the folder
    else:
        import tarfile
        with tarfile.open(archive) as t:
            t.extractall(stage, filter="data")  # refuses members and links that point outside the folder


def _download(release: dict) -> None:
    tag = str(release["tag_name"])
    name = platform_archive()
    asset = _asset(release, name) if name else None
    part = _folder() / f"{name}.part"
    try:
        if asset is None:
            raise UpdateError("This release has no build for this computer yet.")
        url = _asset_url(asset)
        size = int(asset.get("size") or 0)
        if not 0 < size < MAX_ARCHIVE:
            raise UpdateError("The release's download has an unexpected size.")
        free = shutil.disk_usage(_folder()).free
        if free < size * 3.5:
            raise UpdateError(f"Not enough free disk space to download the update ({size * 3.5 / 1e9:.1f} GB needed, "
                              f"{free / 1e9:.1f} GB free).")
        for old in _folder().iterdir():  # one download at a time is kept
            if old.name.startswith("stage-") or old.suffix == ".part":
                shutil.rmtree(old, ignore_errors=True) if old.is_dir() else old.unlink(missing_ok=True)
        _set(state="downloading", done=0, total=size, error=None)
        digest = hashlib.sha256()
        with _http() as client:
            expected = _expected_sha256(client, release, asset)
            with client.stream("GET", url, headers={"Accept": "application/octet-stream"}) as r:
                r.raise_for_status()
                done = 0
                with open(part, "wb") as f:
                    for chunk in r.iter_bytes(1 << 20):
                        done += len(chunk)
                        if done > size:
                            raise UpdateError("The download is larger than the release says.")
                        digest.update(chunk)
                        f.write(chunk)
                        _set(done=done)
        if done != size or digest.hexdigest() != expected:
            raise UpdateError("The downloaded file does not match the release's checksum; it was discarded.")
        _set(state="unpacking")
        stage = _stage_dir(tag)
        stage.mkdir(parents=True)
        _unpack(part, stage, name)
        (stage / "ready").write_text(tag, encoding="utf-8")
        if _staged(tag) is None:
            raise UpdateError("The downloaded archive does not contain the app.")
        _log(f"downloaded and checked {tag} ({size} bytes, sha256 {expected})")
        _set(state="ready", error=None)
    except UpdateError as e:
        _set(state="available", error=str(e))
    except Exception as e:  # noqa: BLE001 - network or disk
        _set(state="available", error=f"The update could not be downloaded ({type(e).__name__}: {str(e)[:200]}).")
    finally:
        part.unlink(missing_ok=True)
        with _lock:
            failed = _state["state"] != "ready"
        if failed:
            try:
                shutil.rmtree(_stage_dir(tag), ignore_errors=True)
            except UpdateError:
                pass


def cleanup() -> None:
    """At the start of the app: remove downloads of this version or older, and what an update left behind."""
    try:
        for item in _folder().iterdir():
            tag = item.name[len("stage-"):] if item.name.startswith("stage-") else None
            if item.suffix == ".part" or (tag is not None and not is_newer(tag)):
                shutil.rmtree(item, ignore_errors=True) if item.is_dir() else item.unlink(missing_ok=True)
        root = bundle_root() if frozen() else None
        if root is not None:
            for old in (root.parent if sys.platform == "darwin" else root).glob(f"*{OLD_SUFFIX}"):
                shutil.rmtree(old, ignore_errors=True) if old.is_dir() else old.unlink(missing_ok=True)
    except OSError:
        pass


# ----------------------------------------------------------------------------- installing
def _fresh_env() -> dict:
    """The environment for another copy of the app: PyInstaller's notes about *this* process are left out."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("_PYI_") and k != "_MEIPASS2"}
    env["PYINSTALLER_RESET_ENVIRONMENT"] = "1"
    if "LD_LIBRARY_PATH_ORIG" in env:  # Linux: the bootloader pointed it at this copy's libraries
        env["LD_LIBRARY_PATH"] = env.pop("LD_LIBRARY_PATH_ORIG")
    else:
        env.pop("LD_LIBRARY_PATH", None)
    return env


def _detached(cmd: list[str], cwd: Path) -> None:
    flags = 0
    if sys.platform == "win32":
        flags = subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP
    subprocess.Popen(cmd, cwd=str(cwd), env=_fresh_env(), stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                     stderr=subprocess.DEVNULL, creationflags=flags, start_new_session=sys.platform != "win32",
                     close_fds=True)


def apply() -> None:
    """Hand over to the downloaded version's installer and close the app."""
    with _lock:
        if _state["state"] != "ready" or not _state["latest"]:
            raise UpdateError("No update is ready to install.")
        exe = _staged(_state["latest"])
        root = bundle_root()
        if exe is None or root is None or install_problem() is not None:
            raise UpdateError(install_problem() or "The downloaded update is no longer there; check again.")
        if _runs():
            raise UpdateError("Runs are in progress. Wait for them to finish (or stop them), then update.")
        from . import runtimes
        job = runtimes.job()
        if job and job["state"] in runtimes.ACTIVE_STATES:
            raise UpdateError("A runtime is being downloaded. Wait for it to finish, then update.")
        _log(f"installing {_state['latest']} over {__version__} in {root}")
        _detached([str(exe), "--studio-child", "apply-update", str(root), str(os.getpid())], _home())
        _state.update(state="restarting")
    if _quit is not None:
        threading.Timer(0.7, _quit).start()  # after the answer to this request has left


def _wait_gone(pid: int, timeout: float = 90.0) -> bool:
    try:
        import psutil
    except ImportError:
        time.sleep(5)
        return True
    deadline = time.time() + timeout
    while time.time() < deadline:
        if not psutil.pid_exists(pid):
            return True
        time.sleep(0.2)
    return False


def _retry(func, *args, seconds: float = 20.0):
    """Windows keeps files of a process that has just exited (and files a virus scanner is reading) locked for
    a moment: try again for a while before giving up."""
    deadline = time.time() + seconds
    while True:
        try:
            return func(*args)
        except OSError:
            if time.time() > deadline:
                raise
            time.sleep(0.3)


def _copy(source: Path, target: Path) -> None:
    if sys.platform == "darwin":  # keeps symlinks, permissions and what a code signature covers
        subprocess.run(["/usr/bin/ditto", str(source), str(target)], check=True, capture_output=True)
    elif source.is_dir():
        shutil.copytree(source, target, symlinks=True)
    else:
        shutil.copy2(source, target)


def _remove(path: Path) -> None:
    if path.is_dir() and not path.is_symlink():
        shutil.rmtree(path, ignore_errors=True)
    else:
        path.unlink(missing_ok=True)


def swap(pairs: list[tuple[Path, Path]]) -> None:
    """Replace each target with its source: the old one is moved aside first and moved back if anything fails,
    so the app is never left half old and half new."""
    moved: list[tuple[Path, Path]] = []
    copied: list[Path] = []
    try:
        for _source, target in pairs:
            old = target.with_name(target.name + OLD_SUFFIX)
            _remove(old)
            if target.exists():
                _retry(os.rename, target, old)
                moved.append((target, old))
        for source, target in pairs:
            copied.append(target)
            _copy(source, target)
    except BaseException:
        for target in copied:
            _remove(target)
        for target, old in reversed(moved):
            try:
                _retry(os.rename, old, target, seconds=5.0)
            except OSError:
                pass
        raise
    for _target, old in moved:
        _remove(old)


def apply_staged(target: Path, pid: int, source: Path | None = None, launch: bool = True) -> bool:
    """Runs in the new version, started from the unpacked download: replace the installed program files with
    this copy's, then start the app from its usual place. Returns whether the new version is in place."""
    source = source or bundle_root()
    ok = False
    try:
        if source is None or not target.exists():
            raise UpdateError(f"nothing to install: {source} -> {target}")
        if not _wait_gone(pid):
            raise UpdateError("the app did not close in time; nothing was changed")
        if sys.platform == "darwin":
            pairs = [(source, target)]
        else:  # only the program's own files: whatever else is in the folder stays as it is
            pairs = [(item, target / item.name) for item in sorted(source.iterdir())]
        swap(pairs)
        ok = True
        _log(f"updated to {__version__} in {target}")
    except BaseException as e:  # noqa: BLE001 - reported in the log; the old version starts again
        _log(f"update to {__version__} failed, the previous version was kept: {type(e).__name__}: {e}")
    if launch:
        try:
            if sys.platform == "darwin":
                subprocess.Popen(["/usr/bin/open", "-n", str(target)], env=_fresh_env())
            else:
                _detached([str(_exe_in(target))], target.parent if target.parent.is_dir() else _home())
        except OSError as e:
            _log(f"could not start the app again: {e}")
    return ok


def child_main(args: list[str]) -> int:
    if len(args) != 2 or not args[1].isdigit():
        return 2
    return 0 if apply_staged(Path(args[0]), int(args[1])) else 1
