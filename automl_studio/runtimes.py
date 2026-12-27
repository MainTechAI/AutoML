"""Frameworks the studio downloads on request ("runtimes"): PyTorch, for the neural-network families.

The desktop app does not ship PyTorch (0.1 GB for the CPU build, over 2 GB with CUDA), and a pip install gets it
only with the ``torch`` extra. Settings > Runtime lists the builds that fit this computer (CPU, and one per CUDA
version for an NVIDIA GPU), downloads one, checks that it loads, and makes it the one the studio uses.

How it works:

* the list comes from PyTorch's own package index (``download.pytorch.org/whl/torch/``): the newest release with
  wheels for this Python and this operating system, and the builds it comes in;
* a build is installed by pip into ``<runtimes folder>/<python>/<id>``, from that index only, wheels only
  (nothing is built or run during the install), in a separate process. The packaged app carries pip and runs it
  with its own executable;
* a separate process then imports the build and trains a tiny network (on the GPU too, when the build finds one);
  only a build that passes becomes the active one;
* the active build's folder is appended to ``sys.path`` when ``automl_studio`` is imported (``activate()``), so
  the server and every run process see it. It goes last: packages the app or the environment already has win.
  PyTorch installed in the Python environment itself always wins, and then nothing is downloaded here.

The runtimes folder is ``<studio folder>/runtimes`` unless the user chose another one, for example on a disk with
more room (``set_folder``; the choice is kept in ``<studio folder>/runtime_folder.json``).

Set ``AUTOML_STUDIO_RUNTIME=off`` to ignore downloaded runtimes (the tests do).

Only the standard library is imported at module level: this module is loaded with the package, before anything
else, also in the short-lived child processes.
"""
from __future__ import annotations

import importlib
import importlib.machinery
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from urllib.parse import unquote, urlparse

INDEX = "https://download.pytorch.org/whl"
PY_TAG = f"cp{sys.version_info[0]}{sys.version_info[1]}"
ID_PATTERN = re.compile(r"torch-(cpu|cu\d{2,3})")
CATALOG_TTL = 6 * 3600.0
CHECK_TIMEOUT = 600.0  # the first import of a CUDA build loads gigabytes of libraries from a cold disk
ACTIVE_STATES = ("starting", "downloading", "installing", "checking")
_CHECK_MARK = "RUNTIME-CHECK "

_lock = threading.RLock()
_job: dict | None = None
_proc: subprocess.Popen | None = None
_catalog_cache: dict = dict(at=0.0, value=None, error=None)
_gpu_cache: dict = dict(at=0.0, value=None)
_active_path: str | None = None  # the entry this module added to sys.path


class RuntimeError_(Exception):
    """Something the user can act on (the API answers 400 or 409 with the message)."""


def abi_tag() -> str:
    import sysconfig
    return PY_TAG + ("t" if sysconfig.get_config_var("Py_GIL_DISABLED") else "")


def _home() -> Path:
    """The studio folder, as storage.home() names it; without pandas, and without creating anything."""
    custom = os.environ.get("AUTOML_STUDIO_HOME")
    return Path(custom) if custom is not None else Path.home() / ".automl_studio"


def default_folder() -> Path:
    return _home() / "runtimes"


def _folder_file() -> Path:
    return _home() / "runtime_folder.json"


def folder() -> Path:
    """The runtimes folder: the one chosen in Settings > Runtime, or the default in the studio folder."""
    chosen = (_read_json(_folder_file(), {}) or {}).get("folder")
    if isinstance(chosen, str) and chosen and Path(chosen).is_absolute():
        return Path(chosen)
    return default_folder()


def root() -> Path:
    """Where this Python's runtimes live. A build is made for one Python version, and the runtimes folder may be
    shared by the desktop app and a pip install with another Python."""
    return folder() / abi_tag()


def platform_key() -> str | None:
    """The kind of wheel this computer takes, or None when PyTorch publishes none for it."""
    machine = platform.machine().lower()
    if sys.platform == "win32":
        return "win_amd64" if machine in ("amd64", "x86_64") else None
    if sys.platform == "darwin":
        return "macosx_arm64" if machine == "arm64" else None
    if sys.platform.startswith("linux"):
        return {"x86_64": "linux_x86_64", "amd64": "linux_x86_64", "aarch64": "linux_aarch64",
                "arm64": "linux_aarch64"}.get(machine)
    return None


_PLATFORM_TAGS = {"win_amd64": r"win_amd64", "macosx_arm64": r"macosx_\d+_\d+_arm64",
                  "linux_x86_64": r"manylinux\w*_x86_64", "linux_aarch64": r"manylinux\w*_aarch64"}


# ----------------------------------------------------------------------------- the active runtime
def _read_json(path: Path, default=None):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def _write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, indent=1), encoding="utf-8")
    os.replace(tmp, path)


def _valid_id(rid: str) -> str:
    if not isinstance(rid, str) or not ID_PATTERN.fullmatch(rid):
        raise RuntimeError_("unknown runtime")
    return rid


def _info(rid: str) -> dict | None:
    """What is installed under this id, or None. Only a finished install has a runtime.json."""
    info = _read_json(root() / rid / "runtime.json")
    return info if isinstance(info, dict) and info.get("id") == rid else None


def active_id() -> str | None:
    rid = (_read_json(root() / "active.json", {}) or {}).get("torch")
    if not isinstance(rid, str) or not ID_PATTERN.fullmatch(rid):
        return None
    info = _info(rid)
    return rid if info and not info.get("error") else None


def _find_torch(paths: list[str]):
    """The ``torch`` package on these paths, or None (a bare folder named torch is not one)."""
    try:
        spec = importlib.machinery.PathFinder.find_spec("torch", paths)
    except (ImportError, ValueError):
        return None
    return spec if spec is not None and spec.origin else None


def environment_torch() -> dict | None:
    """PyTorch that the Python environment (or the packaged app) has by itself, not from a downloaded runtime."""
    spec = _find_torch([p for p in sys.path if p != _active_path])
    if spec is None:
        return None
    version = None
    try:
        import importlib.metadata
        version = importlib.metadata.version("torch")
    except Exception:  # noqa: BLE001 - no metadata next to it: the version stays unknown
        pass
    return dict(version=version)


def activate() -> str | None:
    """Put the active runtime on ``sys.path`` (last), or take a previous one off. Returns the id now in use."""
    global _active_path
    with _lock:
        if _active_path is not None:
            while _active_path in sys.path:
                sys.path.remove(_active_path)
            _active_path = None
            importlib.invalidate_caches()
        if os.environ.get("AUTOML_STUDIO_RUNTIME", "").lower() == "off":
            return None
        rid = active_id()
        if rid is None or _find_torch(list(sys.path)) is not None:  # nothing chosen, or the environment has its own
            return None
        _active_path = str(root() / rid)
        sys.path.append(_active_path)
        importlib.invalidate_caches()
        return rid


# ----------------------------------------------------------------------------- what can be downloaded
def _http():
    """The HTTP client for the package index (a function, so tests can give it a fake transport)."""
    import httpx

    from . import __version__
    return httpx.Client(timeout=30, follow_redirects=True, headers={"User-Agent": f"automl-studio/{__version__}"})


_LINK = re.compile(r'href="(https://[^"#]+/whl/([\w.]+)/(torch-[^"#/]+\.whl))(?:#sha256=([0-9a-f]{64}))?"')


def parse_index(html: str, py: str | None = None, plat: str | None = None) -> dict | None:
    """From the index page of the ``torch`` package: the newest stable release with a CPU wheel for this Python
    and platform, and the builds of that release. ``{"version": "2.15.0", "builds": {"cpu": url, "cu132": url}}``."""
    py = py or abi_tag()
    plat_re = re.compile(_PLATFORM_TAGS.get(plat or platform_key() or "", r"$^"))
    found: dict[tuple, dict[str, str]] = {}
    for url, folder, filename, _sha in _LINK.findall(html):
        parts = unquote(filename)[:-4].split("-")
        if len(parts) != 5:
            continue
        _, version, py_tag, abi, plat_tag = parts
        base, _, local = version.partition("+")
        if py_tag != py.rstrip("t") or abi != py or not plat_re.fullmatch(plat_tag):
            continue
        if not re.fullmatch(r"\d+(\.\d+){1,3}", base) or local not in ("", folder):
            continue
        if not ID_PATTERN.fullmatch(f"torch-{folder}"):
            continue  # ROCm, XPU and other builds are not offered
        found.setdefault(tuple(int(x) for x in base.split(".")), {})[folder] = url
    with_cpu = [v for v, builds in found.items() if "cpu" in builds]
    if not with_cpu:
        return None
    newest = max(with_cpu)
    return dict(version=".".join(map(str, newest)), builds=found[newest])


def _wheel_size(client, url: str) -> int | None:
    host = urlparse(url).hostname or ""
    if not (url.startswith("https://") and (host == "pytorch.org" or host.endswith(".pytorch.org"))):
        return None
    try:
        r = client.head(url)
        return int(r.headers["content-length"]) if r.status_code == 200 else None
    except Exception:  # noqa: BLE001 - the size is a convenience
        return None


def _fetch_catalog() -> dict:
    with _http() as client:
        r = client.get(f"{INDEX}/torch/")
        r.raise_for_status()
        found = parse_index(r.text)
        if found is None:
            raise RuntimeError_(f"PyTorch has no build for Python {sys.version_info[0]}.{sys.version_info[1]} "
                                "on this kind of computer yet.")
        sizes = {name: _wheel_size(client, url) for name, url in found["builds"].items()}
    return dict(version=found["version"], builds=sorted(found["builds"]), sizes=sizes, fetched=time.time())


def catalog(refresh: bool = False) -> tuple[dict | None, str | None]:
    """(the list of builds, why it could not be fetched). Fetched at most every six hours; the last list is kept
    in the studio folder, so the page still shows something without a connection."""
    with _lock:
        cached, at = _catalog_cache["value"], _catalog_cache["at"]
        if cached is not None and not refresh and time.time() - at < CATALOG_TTL:
            return cached, None
        if not refresh and time.time() - at < 60 and _catalog_cache["error"]:  # no retry storm while offline
            return cached or _read_json(root() / "catalog.json"), _catalog_cache["error"]
    try:
        value = _fetch_catalog()
        error = None
        try:
            _write_json(root() / "catalog.json", value)
        except OSError:
            pass
    except RuntimeError_ as e:
        value, error = None, str(e)
    except Exception as e:  # noqa: BLE001 - no connection, a proxy, a changed page
        value = cached or _read_json(root() / "catalog.json")
        error = f"Couldn't reach download.pytorch.org ({type(e).__name__}). Check the internet connection."
    with _lock:
        _catalog_cache.update(at=time.time(), value=value if error is None else cached, error=error)
    return value, error


def _cuda_version(build: str) -> str:
    digits = build[2:]
    return f"{digits[:-1]}.{digits[-1]}"


def _gpu_name() -> str | None:
    """The NVIDIA GPU of this computer (nvidia-smi comes with the driver), asked at most once a minute."""
    if time.time() - _gpu_cache["at"] > 60:
        name = None
        try:
            from .tray import Gpu
            gpus = Gpu().read()
            name = gpus[0]["name"] if gpus else None
        except Exception:  # noqa: BLE001
            pass
        _gpu_cache.update(at=time.time(), value=name)
    return _gpu_cache["value"]


def _describe(build: str, gpu: str | None) -> dict:
    if build == "cpu":
        if sys.platform == "darwin":
            return dict(title="PyTorch for Apple silicon", kind="cpu",
                        description="Trains on the Mac's GPU (Metal) when it can, otherwise on the processor.")
        return dict(title="PyTorch · CPU", kind="cpu",
                    description="Trains on the processor. Works on every computer; the smallest download.")
    out = dict(title=f"PyTorch · NVIDIA CUDA {_cuda_version(build)}", kind="cuda",
               description=f"Trains on an NVIDIA GPU with CUDA {_cuda_version(build)}. Needs an up-to-date NVIDIA driver.")
    if gpu is None:
        out["note"] = "No NVIDIA GPU was found on this computer; this build would train on the processor."
    return out


def _dir_size(path: Path) -> int:
    total = 0
    for folder, _dirs, files in os.walk(path):
        for name in files:
            try:
                total += os.path.getsize(os.path.join(folder, name))
            except OSError:
                pass
    return total


def installed() -> dict[str, dict]:
    out = {}
    try:
        folders = sorted(p.name for p in root().iterdir() if p.is_dir())
    except OSError:
        return out
    for name in folders:
        if ID_PATTERN.fullmatch(name):
            info = _info(name)
            if info:
                out[name] = info
    return out


def job() -> dict | None:
    """The download in progress, or the last one (what the interface follows)."""
    with _lock:
        if _job is None:
            return None
        return {k: v for k, v in _job.items() if k not in ("log", "cancel")}


def status(refresh: bool = False) -> dict:
    """Everything the Runtime section shows."""
    env = environment_torch()
    plat = platform_key()
    out = dict(python=f"{sys.version_info[0]}.{sys.version_info[1]}", platform=plat, environment=env, gpu=None,
               supported=plat is not None and env is None, reason=None, version=None, items=[], active=None,
               job=job(), error=None, folder=str(root()), base=str(folder()),
               default_base=str(default_folder()), custom_folder=not _same(folder(), default_folder()))
    if plat is None:
        out["reason"] = "PyTorch has no build for this kind of computer."
        return out
    if env is not None:
        return out
    gpu = out["gpu"] = _gpu_name()
    have = installed()
    cat, out["error"] = catalog(refresh)
    builds = list(cat["builds"]) if cat else []
    out["version"] = cat["version"] if cat else None
    out["active"] = active = active_id()
    cuda = sorted((b for b in builds if b != "cpu"), key=lambda b: int(b[2:]))
    recommended = f"torch-{cuda[0]}" if gpu and cuda else "torch-cpu"  # the oldest CUDA asks least of the driver
    for build in ["cpu"] + cuda + sorted(rid[6:] for rid in have if rid[6:] not in builds):
        rid = f"torch-{build}"
        info = have.get(rid)
        offered = build in builds
        item = dict(id=rid, **_describe(build, gpu), version=cat["version"] if offered else None,
                    size=(cat.get("sizes") or {}).get(build) if offered else None, installed=None,
                    active=rid == active, recommended=rid == recommended and offered)
        if info:
            item["installed"] = {k: info.get(k) for k in ("version", "size", "device", "cuda", "mps", "error", "at")}
            item["update"] = bool(offered and info.get("version") and info["version"].split("+")[0] != cat["version"])
        out["items"].append(item)
    return out


# ----------------------------------------------------------------------------- the runtimes folder
FOLDER_IN_DRIVE_ROOT = "AutoML Studio runtimes"


def _same(a: Path, b: Path) -> bool:
    return os.path.normcase(os.path.abspath(a)) == os.path.normcase(os.path.abspath(b))


def _has_builds(base: Path) -> bool:
    """Whether a runtimes folder holds a build (or a half-finished one), for any Python."""
    try:
        return any(p.is_dir() for p in base.glob("*/torch-*"))
    except OSError:
        return False


def set_folder(path: str | None) -> None:
    """Download builds into another folder, such as one on a disk with more room; empty: the default folder.

    Builds are not moved (a CUDA build is gigabytes, and the one in use may be loaded), so the folder changes only
    while none is downloaded; and a folder that already holds builds is refused, because whatever is there would
    be put on ``sys.path`` without having been downloaded and checked by the studio."""
    text = (path or "").strip().strip('"').strip()
    new = Path(os.path.expandvars(os.path.expanduser(text))) if text else default_folder()
    if not new.is_absolute():
        raise RuntimeError_("Give the full path of a folder, such as K:\\AutoML\\runtimes.")
    if Path(new.anchor) == new:  # a whole disk (K:\): the builds go into a folder of their own there
        new = new / FOLDER_IN_DRIVE_ROOT
    with _lock:
        if _job is not None and _job["state"] in ACTIVE_STATES:
            raise RuntimeError_("A download is in progress. Wait for it to finish or cancel it first.")
    current = folder()
    if _same(new, current):
        return
    if _has_builds(current):
        raise RuntimeError_("Remove the downloaded builds first (they would stay behind in the current folder), "
                            "then change the folder and download again.")
    is_default = _same(new, default_folder())
    if not is_default and _has_builds(new):
        raise RuntimeError_("That folder already holds PyTorch builds. Choose an empty folder or a new one.")
    if new.exists() and not new.is_dir():
        raise RuntimeError_("That is a file, not a folder.")
    try:
        new.mkdir(parents=True, exist_ok=True)
        probe = new / f".write-check-{os.getpid()}"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink()
    except OSError as e:
        raise RuntimeError_(f"The studio cannot write to that folder ({e.strerror or type(e).__name__}).") from None
    _write_json(_folder_file(), dict(folder=None if is_default else str(new)))
    activate()


# ----------------------------------------------------------------------------- child processes
def child_command(kind: str) -> list[str]:
    """The command line of a short-lived helper process: pip, or the check of an installed build. The packaged
    app has no ``python``: it starts itself again (desktop.entry hands ``--studio-child`` to child_main)."""
    if getattr(sys, "frozen", False):
        return [sys.executable, "--studio-child", kind]
    if kind == "pip":
        return [sys.executable, "-m", "pip"]
    return [sys.executable, "-c", "import sys; from automl_studio import runtimes; "
            f"sys.exit(runtimes.child_main({kind!r}, sys.argv[1:]))"]


def _child_env(tmp: Path | None = None) -> dict:
    env = {k: v for k, v in os.environ.items() if not k.upper().startswith("PIP_")}
    env.update(AUTOML_STUDIO_RUNTIME="off", PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
    if not getattr(sys, "frozen", False):  # the helper imports this package, wherever the server was started
        here = str(Path(__file__).resolve().parent.parent)
        env["PYTHONPATH"] = os.pathsep.join(filter(None, [here, env.get("PYTHONPATH")]))
    if tmp is not None:  # on the same disk as the runtime: pip moves what it unpacked instead of copying it
        env.update(TMP=str(tmp), TEMP=str(tmp), TMPDIR=str(tmp))
    return env


def _popen(cmd: list[str], env: dict) -> subprocess.Popen:
    return subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                            text=True, encoding="utf-8", errors="replace", env=env,
                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))  # no console flash


def check(path: Path, timeout: float = CHECK_TIMEOUT) -> dict:
    """Import the build in a fresh process and train a tiny network with it. ``{"ok": bool, ...}``."""
    try:
        done = subprocess.run(child_command("check") + [str(path)], capture_output=True, text=True, encoding="utf-8",
                              errors="replace", env=_child_env(), timeout=timeout, stdin=subprocess.DEVNULL,
                              creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except subprocess.TimeoutExpired:
        return dict(ok=False, error="PyTorch did not load within ten minutes.")
    except OSError as e:
        return dict(ok=False, error=f"could not start the check: {e}")
    for line in reversed((done.stdout or "").splitlines()):
        if line.startswith(_CHECK_MARK):
            try:
                return json.loads(line[len(_CHECK_MARK):])
            except ValueError:
                break
    tail = " ".join(((done.stdout or "") + " " + (done.stderr or "")).split())[-400:]
    return dict(ok=False, error=f"PyTorch did not load (exit code {done.returncode}). {tail}".strip())


def _check_child(path: str) -> int:
    """Runs in the helper process. The result is one line of JSON after _CHECK_MARK."""
    out: dict = dict(ok=False)
    try:
        sys.dont_write_bytecode = False  # the packaged app turns it off; compiled files make later imports fast
        sys.path.append(path)            # last, as activate() does it: the app's own packages win
        import torch
        out["version"] = str(torch.__version__)
        devices = ["cpu"]
        out["cuda"] = bool(torch.cuda.is_available())
        mps = getattr(torch.backends, "mps", None)
        out["mps"] = bool(mps is not None and mps.is_available())
        if out["cuda"]:
            devices.append("cuda")
            out["device"] = str(torch.cuda.get_device_name(0))
        elif out["mps"]:
            devices.append("mps")
            out["device"] = "Apple GPU (Metal)"
        else:
            out["device"] = "CPU"
        for device in devices:  # two steps of training: tensors, autograd and an optimiser all work
            torch.manual_seed(0)
            net = torch.nn.Sequential(torch.nn.Linear(4, 8), torch.nn.ReLU(), torch.nn.Linear(8, 1)).to(device)
            opt = torch.optim.AdamW(net.parameters(), lr=0.01)
            x, y = torch.randn(32, 4, device=device), torch.randn(32, 1, device=device)
            for _ in range(2):
                opt.zero_grad()
                loss = torch.nn.functional.mse_loss(net(x), y)
                loss.backward()
                opt.step()
            if not bool(torch.isfinite(loss).item()):
                raise RuntimeError(f"training on {device} gave a loss that is not a number")
        out["ok"] = True
    except BaseException as e:  # noqa: BLE001 - a missing DLL, an old driver, a broken download: all reported
        out["error"] = f"{type(e).__name__}: {str(e)[:600]}"
    print(_CHECK_MARK + json.dumps(out), flush=True)
    return 0 if out["ok"] else 1


def _pip_in_the_packaged_app() -> None:
    """pip's script writer (distlib) reads its launcher templates through a table of known module loaders, and
    the packaged app's loader is not in it ("Unable to locate finder for 'pip._vendor.distlib'", on Windows as
    soon as pip installs anything). The templates are ordinary files next to the module there too, so the
    loader gets distlib's finder for files."""
    import pip._vendor.distlib as distlib
    from pip._vendor.distlib import resources
    loader = getattr(distlib, "__loader__", None)
    if loader is not None and type(loader) not in resources._finder_registry:
        resources.register_finder(loader, resources.ResourceFinder)


def child_main(kind: str, args: list[str]) -> int:
    if kind == "pip":
        if getattr(sys, "frozen", False):
            _pip_in_the_packaged_app()
        from pip._internal.cli.main import main as pip_main
        return int(pip_main(list(args)) or 0)
    if kind == "check" and len(args) == 1:
        return _check_child(args[0])
    print(f"unknown helper {kind!r}", file=sys.stderr)
    return 2


# ----------------------------------------------------------------------------- installing
_DOWNLOADING = re.compile(r"^\s*Downloading\s+(\S+)(?:\s+\(([^)]+)\))?")
_PROGRESS = re.compile(r"^\s*Progress (\d+) of (\d+)\s*$")


def _read_pip_line(job: dict, line: str) -> None:
    """Follow pip's output: which file is coming, how far it is, and when unpacking starts."""
    m = _PROGRESS.match(line)
    if m:
        job.update(done=int(m.group(1)), total=int(m.group(2)))
        return
    m = _DOWNLOADING.match(line)
    if m:
        name = unquote(m.group(1).rsplit("/", 1)[-1])
        if not name.endswith(".metadata"):
            job.update(state="downloading", file=name, done=0, total=0)
        return
    if line.startswith("Installing collected packages"):
        job.update(state="installing", file=None, done=0, total=0)
    job["log"] = (job.get("log") or [])[-60:] + [line.rstrip()[:500]]


def _pip_error(job: dict, code: int) -> str:
    lines = [ln for ln in job.get("log") or [] if ln.strip()]
    errors = [ln for ln in lines if ln.lstrip().startswith("ERROR")]
    text = " ".join((errors or lines[-3:])).replace("ERROR: ", "")
    if "No module named pip" in text:
        return ("This Python environment has no pip, so the studio cannot install PyTorch into it. Install it "
                'yourself: pip install "automl-studio[torch]"')
    if "No space left" in text or "not enough space" in text.lower():
        return "The disk is full. Free some space and try again."
    if any(s in text for s in ("ConnectionError", "ReadTimeout", "Could not fetch", "Connection", "timed out",
                               "Could not find a version", "Temporary failure")):
        return f"The download failed. Check the internet connection and try again. ({text[:300]})"
    return f"The install failed (pip exit code {code}). {text[:400]}".strip()


def _clear(path: Path) -> None:
    def retry(func, target, _exc):  # read-only files (Windows)
        try:
            os.chmod(target, 0o700)
            func(target)
        except OSError:
            pass
    if path.exists():
        if sys.version_info >= (3, 12):
            shutil.rmtree(path, onexc=retry)
        else:
            shutil.rmtree(path, onerror=retry)


def _rename(source: Path, target: Path, seconds: float = 15.0) -> None:
    """Windows refuses to rename a folder while a virus scanner or the search indexer still reads the files just
    unpacked into it: try again for a while before calling the install failed."""
    deadline = time.time() + seconds
    while True:
        try:
            os.replace(source, target)
            return
        except PermissionError:
            if time.time() > deadline:
                raise
            time.sleep(0.3)


def _free_space_error(size: int | None, build: str = "cpu") -> str | None:
    """Unpacked, a build takes about twice its download, and both are on the disk for a moment. On Linux the
    CUDA libraries are separate packages (several GB) that the wheel's size does not include."""
    need = int((size or 200_000_000) * 3.2) + 500_000_000
    if build != "cpu" and sys.platform.startswith("linux"):
        need = max(need, 12_000_000_000)
    try:
        base = root()
        base.mkdir(parents=True, exist_ok=True)
        free = shutil.disk_usage(base).free
    except OSError:
        return None
    if free < need:
        return (f"Not enough free disk space: this build needs about {need / 1e9:.1f} GB while it installs, "
                f"and {free / 1e9:.1f} GB are free.")
    return None


def _runs_in_progress() -> int:
    try:
        from . import runner
        return len(runner.active_runs())
    except Exception:  # noqa: BLE001 - e.g. the server's packages are not installed
        return 0


def install(rid: str) -> dict:
    """Start downloading a build in the background; ``status()["job"]`` follows it."""
    global _job
    _valid_id(rid)
    if environment_torch() is not None:
        raise RuntimeError_("PyTorch is already installed in this Python environment.")
    cat, error = catalog()
    build = rid[6:]
    if cat is None or build not in cat["builds"] or error:
        raise RuntimeError_(error or "That build is not available for this computer.")
    with _lock:
        if _job is not None and _job["state"] in ACTIVE_STATES:
            raise RuntimeError_("Another download is in progress.")
        if _info(rid) and _runs_in_progress():
            raise RuntimeError_("Runs are in progress and may be using this build. Wait for them to finish.")
        problem = _free_space_error((cat.get("sizes") or {}).get(build), build)
        if problem:
            raise RuntimeError_(problem)
        _job = dict(id=rid, state="starting", file=None, done=0, total=0, error=None, version=cat["version"],
                    started=time.time(), log=[], cancel=False)
        threading.Thread(target=_install, args=(_job, build, cat["version"]), name="runtime-install",
                         daemon=True).start()
        return job()


def _run_pip(job: dict, args: list[str], tmp: Path) -> int:
    global _proc
    with _lock:
        if job["cancel"]:
            return -1
        proc = _proc = _popen(child_command("pip") + args, _child_env(tmp))
    try:
        for line in proc.stdout:
            with _lock:
                _read_pip_line(job, line)
        return proc.wait()
    finally:
        with _lock:
            _proc = None


def _install(job: dict, build: str, version: str) -> None:
    """The download thread. The job's last state is set after the temporary folders are gone."""
    base = root()
    partial, tmp = base / f"{job['id']}.partial", base / "tmp"
    try:
        _install_steps(job, build, version, partial, tmp)
        end = dict(state="done")
    except RuntimeError_ as e:
        end = dict(state="cancelled") if job["cancel"] else dict(state="failed", error=str(e))
    except Exception as e:  # noqa: BLE001 - disk errors and the like: shown, never swallowed
        end = dict(state="failed", error=f"{type(e).__name__}: {str(e)[:300]}")
    _clear(partial)
    _clear(tmp)
    with _lock:
        job.update(end, finished=time.time(), file=None, done=0, total=0)


def _install_steps(job: dict, build: str, version: str, partial: Path, tmp: Path) -> None:
    rid = job["id"]
    final = root() / rid
    _clear(partial)
    _clear(tmp)
    tmp.mkdir(parents=True, exist_ok=True)
    args = ["install", "--isolated", "--disable-pip-version-check", "--no-input", "--no-cache-dir",
            "--only-binary=:all:", "--target", str(partial), "--index-url", f"{INDEX}/{build}",
            f"torch=={version}"]
    code = _run_pip(job, args + ["--progress-bar", "raw"], tmp)
    if code == 2 and any("progress-bar" in ln for ln in job["log"]):  # pip older than 24.1: no "raw"
        job["log"] = []
        code = _run_pip(job, args + ["--progress-bar", "off"], tmp)
    if job["cancel"]:
        raise RuntimeError_("cancelled")
    if code != 0:
        raise RuntimeError_(_pip_error(job, code))
    with _lock:
        job.update(state="checking", file=None, done=0, total=0)
    if active_id() == rid:  # installed again (an update): not in use while it is replaced
        _set_active(None)
    _clear(final)
    if final.exists():
        raise RuntimeError_("The build installed before is in use and could not be replaced. Close the runs "
                            "that use it and try again.")
    _rename(partial, final)
    found = sorted(final.glob("torch-*.dist-info"))
    installed_version = found[0].name[len("torch-"):-len(".dist-info")] if found else version
    result = check(final)
    if job["cancel"]:
        _clear(final)
        raise RuntimeError_("cancelled")
    info = dict(id=rid, version=result.get("version") or installed_version, at=time.time(),
                size=_dir_size(final), python=abi_tag(), device=result.get("device"),
                cuda=bool(result.get("cuda")), mps=bool(result.get("mps")),
                error=None if result.get("ok") else result.get("error") or "PyTorch did not load.")
    _write_json(final / "runtime.json", info)
    if info["error"]:
        raise RuntimeError_(f"The build was installed, but it does not work on this computer: {info['error']}")
    _set_active(rid)


def cancel() -> dict | None:
    with _lock:
        if _job is not None and _job["state"] in ACTIVE_STATES:
            _job["cancel"] = True
            if _proc is not None:
                try:
                    _proc.terminate()
                except OSError:
                    pass
        return job()


def _set_active(rid: str | None) -> None:
    _write_json(root() / "active.json", dict(torch=rid))
    activate()


def use(rid: str) -> None:
    """Make an installed build the one the studio uses (new runs; a run in progress keeps what it loaded)."""
    info = _info(_valid_id(rid))
    if info is None:
        raise RuntimeError_("That build is not installed.")
    if info.get("error"):
        raise RuntimeError_(f"That build does not work on this computer: {info['error']}")
    _set_active(rid)


def remove(rid: str) -> None:
    _valid_id(rid)
    with _lock:
        if _job is not None and _job["state"] in ACTIVE_STATES and _job["id"] == rid:
            raise RuntimeError_("That build is being installed; cancel the download first.")
    if _info(rid) is None and not (root() / rid).exists():
        raise RuntimeError_("That build is not installed.")
    if _runs_in_progress():
        raise RuntimeError_("Runs are in progress and may be using this build. Wait for them to finish.")
    if active_id() == rid:
        _set_active(None)
    folder = root() / rid
    (folder / "runtime.json").unlink(missing_ok=True)  # first: a half-removed build is never offered as installed
    _clear(folder)
    if folder.exists():
        raise RuntimeError_("Some files are still in use and stay until the app is restarted; the build is "
                            "no longer used.")

