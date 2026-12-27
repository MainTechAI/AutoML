"""Settings > Runtime: the PyTorch builds on offer, the download (pip, here a stand-in), the check, and which
build the studio uses. No network: the package index and pip are replaced."""
import importlib.util
import json
import sys
import time
from pathlib import Path

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from automl_studio import presets, runtimes  # noqa: E402

PY = runtimes.abi_tag()
BASE = "https://download-r2.pytorch.org/whl"


def link(folder, version, py=PY, plat="win_amd64"):
    local = "" if folder is None else f"%2B{folder}"
    return (f'<a href="{BASE}/{folder or "cpu"}/torch-{version}{local}-{py.rstrip("t")}-{py}-{plat}.whl#sha256={"ab" * 32}" '
            f'data-core-metadata="sha256={"cd" * 32}">torch</a><br/>')


INDEX = "".join([
    link("cpu", "2.14.1"), link("cu126", "2.14.1"),
    link("cpu", "2.15.0"), link("cu134", "2.15.0"), link("cu132", "2.15.0"), link("xpu", "2.15.0"),
    link("rocm7.14", "2.15.0", plat="manylinux_2_28_x86_64"),
    link("cu140", "2.16.0"),                      # a release without a CPU build for this platform: not offered
    link("cpu", "2.16.0rc1"),                     # a release candidate
    link("cpu", "2.17.0", py="cp39"),             # another Python
    link("cpu", "2.15.0", plat="manylinux_2_28_x86_64"), link("cu132", "2.15.0", plat="manylinux_2_28_x86_64"),
    link(None, "2.15.0", plat="macosx_14_0_arm64"),
])
CATALOG = dict(version="2.15.0", builds=["cpu", "cu132", "cu134"],
               sizes=dict(cpu=126_000_000, cu132=2_100_000_000, cu134=2_160_000_000), fetched=0.0)

FAKE_PIP = r'''
import pathlib, sys, time
args = sys.argv[1:]
target = pathlib.Path(args[args.index("--target") + 1])
version = next(a for a in args if a.startswith("torch==")).split("==")[1]
build = args[args.index("--index-url") + 1].rsplit("/", 1)[1]
mode = (target.parent.parent.parent / "fake-pip-mode").read_text() if (target.parent.parent.parent / "fake-pip-mode").exists() else "ok"
print("Collecting torch==" + version, flush=True)
print(f"  Downloading https://download-r2.pytorch.org/whl/{build}/torch-{version}%2B{build}-cp312-cp312-win_amd64.whl.metadata (29 kB)", flush=True)
print(f"  Downloading https://download-r2.pytorch.org/whl/{build}/torch-{version}%2B{build}-cp312-cp312-win_amd64.whl (126.6 MB)", flush=True)
print("Progress 0 of 1000", flush=True)
print("Progress 400 of 1000", flush=True)
if mode == "slow":
    time.sleep(60)
if mode == "fail":
    print("ERROR: Could not find a version that satisfies the requirement torch==" + version, flush=True)
    sys.exit(1)
print("Progress 1000 of 1000", flush=True)
print("Installing collected packages: mpmath, torch", flush=True)
(target / "torch").mkdir(parents=True)
(target / "torch" / "__init__.py").write_text(f"__version__ = '{version}+{build}'\n")
(target / f"torch-{version}+{build}.dist-info").mkdir()
print("Successfully installed torch", flush=True)
'''


@pytest.fixture(autouse=True)
def studio(tmp_path, monkeypatch):
    """A temporary studio folder with runtimes switched on, a recorded catalogue, a stand-in for pip, and no
    PyTorch of the environment's own (the CI job for the neural networks installs one)."""
    home = tmp_path / "studio"
    monkeypatch.setenv("AUTOML_STUDIO_HOME", str(home))
    monkeypatch.delenv("AUTOML_STUDIO_RUNTIME", raising=False)
    fake_pip = tmp_path / "fake_pip.py"
    fake_pip.write_text(FAKE_PIP, encoding="utf-8")
    real_find, real_command = runtimes._find_torch, runtimes.child_command
    monkeypatch.setattr(runtimes, "_find_torch", lambda paths: real_find([p for p in paths if str(tmp_path) in p]))
    monkeypatch.setattr(runtimes, "child_command",
                        lambda kind: [sys.executable, str(fake_pip)] if kind == "pip" else real_command(kind))
    monkeypatch.setattr(runtimes, "_fetch_catalog", lambda: dict(CATALOG))
    monkeypatch.setattr(runtimes, "_gpu_cache", dict(at=time.time(), value=None))
    monkeypatch.setattr(runtimes, "_catalog_cache", dict(at=0.0, value=None, error=None))
    monkeypatch.setattr(runtimes, "_job", None)
    monkeypatch.setattr(runtimes, "_runs_in_progress", lambda: 0)
    monkeypatch.setattr(runtimes, "check", lambda path, timeout=0: dict(ok=True, version="2.15.0+cpu", cuda=False,
                                                                        mps=False, device="CPU"))
    yield home
    monkeypatch.setenv("AUTOML_STUDIO_RUNTIME", "off")
    runtimes.activate()  # takes the temporary build off sys.path again


def wait(states=("done", "failed", "cancelled"), timeout=30.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        job = runtimes.job()
        if job and job["state"] in states:
            return job
        time.sleep(0.02)
    raise AssertionError(f"the install did not finish: {runtimes.job()}")


def mode(home: Path, value: str):
    home.mkdir(parents=True, exist_ok=True)
    (home / "fake-pip-mode").write_text(value)


# ----------------------------------------------------------------------------- what is offered
def test_the_index_page_gives_the_newest_release_with_a_cpu_build_for_this_python_and_platform():
    found = runtimes.parse_index(INDEX, PY, "win_amd64")
    assert found["version"] == "2.15.0"
    assert sorted(found["builds"]) == ["cpu", "cu132", "cu134"]  # no XPU, no ROCm, no release candidate
    assert found["builds"]["cu132"].startswith(f"{BASE}/cu132/torch-2.15.0%2Bcu132-")
    linux = runtimes.parse_index(INDEX, PY, "linux_x86_64")
    assert linux["version"] == "2.15.0" and sorted(linux["builds"]) == ["cpu", "cu132"]
    mac = runtimes.parse_index(INDEX, PY, "macosx_arm64")  # one build, without a "+cpu" in its version
    assert mac == dict(version="2.15.0", builds=dict(cpu=f"{BASE}/cpu/torch-2.15.0-{PY.rstrip('t')}-{PY}-macosx_14_0_arm64.whl"))
    assert runtimes.parse_index(INDEX, "cp38", "win_amd64") is None
    assert runtimes.parse_index("<html></html>", PY, "win_amd64") is None


def test_the_list_suggests_cuda_with_an_nvidia_gpu_and_the_cpu_build_without(monkeypatch):
    st = runtimes.status()
    assert st["supported"] and st["version"] == "2.15.0" and st["active"] is None and st["job"] is None
    assert [i["id"] for i in st["items"]] == ["torch-cpu", "torch-cu132", "torch-cu134"]
    assert [i["recommended"] for i in st["items"]] == [True, False, False]
    assert st["items"][1]["title"] == "PyTorch · NVIDIA CUDA 13.2" and "No NVIDIA GPU" in st["items"][1]["note"]
    assert st["items"][0]["size"] == 126_000_000 and st["items"][0]["installed"] is None
    monkeypatch.setattr(runtimes, "_gpu_cache", dict(at=time.time(), value="NVIDIA GeForce RTX 4050"))
    st = runtimes.status()
    assert st["gpu"] == "NVIDIA GeForce RTX 4050"
    assert [i["recommended"] for i in st["items"]] == [False, True, False]  # the oldest CUDA asks least of the driver
    assert "note" not in st["items"][1]


def test_without_a_connection_the_last_list_is_shown_with_the_reason(monkeypatch):
    runtimes.status()  # fetched once: kept in the studio folder

    def offline():
        raise OSError("no route")
    monkeypatch.setattr(runtimes, "_fetch_catalog", offline)
    monkeypatch.setattr(runtimes, "_catalog_cache", dict(at=0.0, value=None, error=None))
    st = runtimes.status()
    assert st["error"].startswith("Couldn't reach") and len(st["items"]) == 3
    with pytest.raises(runtimes.RuntimeError_, match="download.pytorch.org"):
        runtimes.install("torch-cpu")


def test_pytorch_of_the_environment_wins_and_nothing_is_offered(monkeypatch):
    monkeypatch.setattr(runtimes, "environment_torch", lambda: dict(version="2.9.0"))
    st = runtimes.status()
    assert st["environment"] == dict(version="2.9.0") and not st["supported"] and st["items"] == []
    with pytest.raises(runtimes.RuntimeError_, match="already installed"):
        runtimes.install("torch-cpu")


# ----------------------------------------------------------------------------- downloading
def test_a_download_is_installed_checked_and_used_at_once(studio):
    assert not any(m["available"] for m in presets.available_models() if m["name"] == "torch_mlp")
    job = runtimes.install("torch-cpu")
    assert job["id"] == "torch-cpu" and job["state"] == "starting" and "log" not in job
    assert (j := wait())["state"] == "done", j
    folder = studio / "runtimes" / PY / "torch-cpu"
    assert (folder / "torch" / "__init__.py").is_file()
    info = json.loads((folder / "runtime.json").read_text())
    assert info["version"] == "2.15.0+cpu" and info["error"] is None and info["size"] > 0 and info["python"] == PY
    assert not (folder.parent / "torch-cpu.partial").exists() and not (folder.parent / "tmp").exists()
    st = runtimes.status()
    assert st["active"] == "torch-cpu"
    cpu = st["items"][0]
    assert cpu["active"] and cpu["installed"]["device"] == "CPU" and cpu["update"] is False
    # the server sees it without a restart: the folder is on sys.path (last), so the PyTorch families are available
    assert sys.path[-1] == str(folder) and importlib.util.find_spec("torch") is not None
    assert all(m["available"] for m in presets.available_models() if m["name"] in ("torch_mlp", "ft_transformer"))


def test_pip_gets_one_index_wheels_only_and_no_user_configuration(studio, tmp_path, monkeypatch):
    seen = {}
    real = runtimes._popen

    def record(cmd, env):
        seen.update(cmd=cmd, env=env)
        return real(cmd, env)
    monkeypatch.setattr(runtimes, "_popen", record)
    monkeypatch.setenv("PIP_INDEX_URL", "https://elsewhere.example/simple")
    runtimes.install("torch-cu132")
    assert (j := wait())["state"] == "done", j
    args = seen["cmd"][2:]
    assert args[0] == "install" and "torch==2.15.0" in args
    assert args[args.index("--index-url") + 1] == "https://download.pytorch.org/whl/cu132"
    assert "--only-binary=:all:" in args and "--isolated" in args and "--no-cache-dir" in args
    assert not any(a.startswith(("--extra-index-url", "--find-links", "--pre")) for a in args)
    assert Path(args[args.index("--target") + 1]).parent == studio / "runtimes" / PY
    assert "PIP_INDEX_URL" not in seen["env"] and seen["env"]["AUTOML_STUDIO_RUNTIME"] == "off"
    assert Path(seen["env"]["TMP"]).parent == studio / "runtimes" / PY  # same disk as the runtime


def test_the_progress_of_pip_is_followed():
    job = dict(state="starting", file=None, done=0, total=0, log=[])
    runtimes._read_pip_line(job, "  Downloading https://x.org/whl/cpu/torch-2.15.0%2Bcpu-cp312-cp312-win_amd64.whl.metadata (29 kB)\n")
    assert job["state"] == "starting" and job["file"] is None  # a metadata file is not the download
    runtimes._read_pip_line(job, "  Downloading https://x.org/whl/cpu/torch-2.15.0%2Bcpu-cp312-cp312-win_amd64.whl (126.6 MB)\n")
    assert job["state"] == "downloading" and job["file"] == "torch-2.15.0+cpu-cp312-cp312-win_amd64.whl"
    runtimes._read_pip_line(job, "Progress 4096 of 126626022\n")
    assert (job["done"], job["total"]) == (4096, 126626022)
    runtimes._read_pip_line(job, "Installing collected packages: mpmath, sympy, torch\n")
    assert job["state"] == "installing" and job["total"] == 0
    assert "Progress" not in " ".join(job["log"])


def test_a_failed_download_says_why_and_leaves_nothing_behind(studio):
    mode(studio, "fail")
    runtimes.install("torch-cpu")
    job = wait()
    assert job["state"] == "failed" and "internet connection" in job["error"] and "Could not find a version" in job["error"]
    assert runtimes.installed() == {} and runtimes.active_id() is None
    assert list((studio / "runtimes" / PY).glob("torch-*")) == []
    mode(studio, "ok")  # and it can be tried again
    runtimes.install("torch-cpu")
    assert (j := wait())["state"] == "done", j


def test_a_download_can_be_cancelled_and_only_one_runs_at_a_time(studio):
    mode(studio, "slow")
    runtimes.install("torch-cpu")
    wait(states=("downloading",))
    with pytest.raises(runtimes.RuntimeError_, match="Another download"):
        runtimes.install("torch-cu132")
    with pytest.raises(runtimes.RuntimeError_, match="cancel the download"):
        runtimes.remove("torch-cpu")
    runtimes.cancel()
    job = wait()
    assert job["state"] == "cancelled" and job["error"] is None
    assert runtimes.installed() == {} and not (studio / "runtimes" / PY / "torch-cpu.partial").exists()


def test_a_build_that_does_not_load_is_kept_out_of_use(studio, monkeypatch):
    monkeypatch.setattr(runtimes, "check", lambda path, timeout=0: dict(ok=False, error="OSError: cublas64_13.dll"))
    runtimes.install("torch-cu132")
    job = wait()
    assert job["state"] == "failed" and "does not work on this computer" in job["error"] and "cublas64_13" in job["error"]
    st = runtimes.status()
    assert st["active"] is None and str(studio) not in sys.path[-1]
    item = next(i for i in st["items"] if i["id"] == "torch-cu132")
    assert item["installed"]["error"] == "OSError: cublas64_13.dll" and not item["active"]
    with pytest.raises(runtimes.RuntimeError_, match="does not work"):
        runtimes.use("torch-cu132")
    runtimes.remove("torch-cu132")
    assert runtimes.installed() == {}


def test_the_check_reads_the_helper_process_result(monkeypatch, tmp_path):
    helper = tmp_path / "helper.py"
    helper.write_text("import sys\nprint('a warning from a library')\n"
                      "print('RUNTIME-CHECK {\"ok\": true, \"version\": \"2.15.0+cu132\", \"cuda\": true, \"device\": \"RTX\"}')\n")
    monkeypatch.undo()  # the real check(), with a stand-in for the helper process
    monkeypatch.setattr(runtimes, "child_command", lambda kind: [sys.executable, str(helper)])
    assert runtimes.check(tmp_path) == dict(ok=True, version="2.15.0+cu132", cuda=True, device="RTX")
    helper.write_text("import sys\nprint('ImportError: DLL load failed')\nsys.exit(3)\n")
    result = runtimes.check(tmp_path)
    assert result["ok"] is False and "exit code 3" in result["error"] and "DLL load failed" in result["error"]


def test_switching_between_builds_and_removing_them(studio, monkeypatch):
    for rid in ("torch-cpu", "torch-cu132"):
        runtimes.install(rid)
        assert (j := wait())["state"] == "done", j
        monkeypatch.setattr(runtimes, "_job", None)
    assert runtimes.active_id() == "torch-cu132"  # the newest download is the one in use
    runtimes.use("torch-cpu")
    assert runtimes.active_id() == "torch-cpu" and sys.path[-1].endswith("torch-cpu")
    assert sum(str(studio) in p for p in sys.path) == 1  # one build at a time
    monkeypatch.setattr(runtimes, "_runs_in_progress", lambda: 1)
    with pytest.raises(runtimes.RuntimeError_, match="Runs are in progress"):
        runtimes.remove("torch-cpu")
    monkeypatch.setattr(runtimes, "_runs_in_progress", lambda: 0)
    runtimes.remove("torch-cpu")
    assert runtimes.active_id() is None and not any(str(studio) in p for p in sys.path)
    assert sorted(runtimes.installed()) == ["torch-cu132"]
    with pytest.raises(runtimes.RuntimeError_, match="not installed"):
        runtimes.use("torch-cpu")


@pytest.mark.parametrize("rid", ["../torch-cpu", "torch-cpu/..", "numpy", "torch-rocm7", "", "torch-cu1"])
def test_only_ids_from_the_list_are_accepted(rid):
    for action in (runtimes.install, runtimes.use, runtimes.remove):
        with pytest.raises(runtimes.RuntimeError_, match="unknown runtime"):
            action(rid)


def test_a_runtime_is_ignored_when_switched_off_or_made_for_another_python(studio, monkeypatch):
    runtimes.install("torch-cpu")
    assert (j := wait())["state"] == "done", j
    monkeypatch.setenv("AUTOML_STUDIO_RUNTIME", "off")
    assert runtimes.activate() is None and not any(str(studio) in p for p in sys.path)
    monkeypatch.delenv("AUTOML_STUDIO_RUNTIME")
    assert runtimes.activate() == "torch-cpu"
    monkeypatch.setattr(runtimes, "PY_TAG", "cp39")  # the desktop app and a pip install may share the studio folder
    assert runtimes.activate() is None and runtimes.installed() == {}


# ----------------------------------------------------------------------------- the runtimes folder
def test_builds_can_go_to_a_folder_on_another_disk(studio, tmp_path):
    other = tmp_path / "other disk" / "runtimes"
    runtimes.set_folder(f' "{other}" ')                  # pasted with quotes and spaces
    st = runtimes.status()
    assert st["custom_folder"] and Path(st["base"]) == other and Path(st["folder"]) == other / PY
    runtimes.install("torch-cpu")
    assert (j := wait())["state"] == "done", j
    assert (other / PY / "torch-cpu" / "torch" / "__init__.py").exists()
    assert not (studio / "runtimes" / PY / "torch-cpu").exists()
    assert runtimes.activate() == "torch-cpu" and sys.path[-1] == str(other / PY / "torch-cpu")
    with pytest.raises(runtimes.RuntimeError_, match="Remove the downloaded builds first"):
        runtimes.set_folder(str(tmp_path / "third"))   # builds are not moved
    runtimes.remove("torch-cpu")
    runtimes.set_folder(None)                          # back to the default
    st = runtimes.status()
    assert not st["custom_folder"] and Path(st["folder"]) == studio / "runtimes" / PY and st["active"] is None


def test_a_folder_that_holds_builds_or_is_not_usable_is_refused(studio, tmp_path):
    planted = tmp_path / "planted"
    (planted / PY / "torch-cpu").mkdir(parents=True)  # not downloaded by the studio: never put on sys.path
    with pytest.raises(runtimes.RuntimeError_, match="already holds PyTorch builds"):
        runtimes.set_folder(str(planted))
    with pytest.raises(runtimes.RuntimeError_, match="full path"):
        runtimes.set_folder("relative/folder")
    (tmp_path / "a file").write_text("x")
    with pytest.raises(runtimes.RuntimeError_, match="not a folder"):
        runtimes.set_folder(str(tmp_path / "a file"))
    assert not runtimes.status()["custom_folder"]


def test_the_folder_does_not_change_during_a_download(studio, tmp_path):
    mode(studio, "slow")
    runtimes.install("torch-cpu")
    wait(states=("downloading",))
    with pytest.raises(runtimes.RuntimeError_, match="download is in progress"):
        runtimes.set_folder(str(tmp_path / "elsewhere"))
    runtimes.cancel()
    assert wait()["state"] == "cancelled"


# ----------------------------------------------------------------------------- the API
def test_the_api_lists_installs_and_refuses_unknown_builds(studio):
    from automl_studio import server
    client = TestClient(server.app, headers={"x-studio-token": server.TOKEN})
    assert client.get("/api/health").json()["desktop_app"] is False
    st = client.get("/api/runtimes").json()
    assert [i["id"] for i in st["items"]] == ["torch-cpu", "torch-cu132", "torch-cu134"]
    assert client.post("/api/runtimes/torch-cpu/install").json()["job"]["id"] == "torch-cpu"
    assert (j := wait())["state"] == "done", j
    assert client.get("/api/runtimes").json()["active"] == "torch-cpu"
    assert any(m["name"] == "resnet" and m["available"] for m in client.get("/api/health").json()["models"])
    for path in ("/api/runtimes/torch-xyz/install", "/api/runtimes/torch-cu134/use", "/api/runtimes/torch-cu134/remove"):
        r = client.post(path)
        assert r.status_code == 409, path
    assert client.post("/api/runtimes/torch-cpu/remove").json()["active"] is None
    st = client.post("/api/runtimes/folder", json={"folder": str(studio.parent / "k")}).json()
    assert st["custom_folder"] and Path(st["base"]) == studio.parent / "k"
    assert client.post("/api/runtimes/folder", json={"folder": "not/absolute"}).status_code == 409
    assert client.post("/api/runtimes/folder", json={}).json()["custom_folder"] is False
    assert TestClient(server.app).get("/api/runtimes").status_code == 401  # like every API call: the token


def test_the_packaged_app_gives_pips_script_writer_a_finder_for_its_loader(monkeypatch):
    """In the packaged app distlib's loader is PyInstaller's, which distlib does not know: pip failed with "Unable to
    locate finder" as soon as it installed anything. The loader type gets distlib's file finder."""
    import pip._vendor.distlib as distlib
    from pip._vendor.distlib import resources

    class FrozenLoader:
        pass

    monkeypatch.setattr(distlib, "__loader__", FrozenLoader(), raising=False)
    monkeypatch.setattr(resources, "_finder_registry", dict(resources._finder_registry))
    monkeypatch.setattr(resources, "_finder_cache", {})
    runtimes._pip_in_the_packaged_app()
    assert resources._finder_registry[FrozenLoader] is resources.ResourceFinder
    finder = resources.finder("pip._vendor.distlib")
    assert isinstance(finder, resources.ResourceFinder)
    runtimes._pip_in_the_packaged_app()               # a second call changes nothing
    assert resources._finder_registry[FrozenLoader] is resources.ResourceFinder


def test_the_helper_process_reports_how_its_work_ended(capsys, monkeypatch):
    """pip ends ``--version`` with a bare sys.exit(): the packaged app's helper must call that success (the
    self-test of the Linux and macOS builds failed on it), and pass on real exit codes and messages."""
    from automl_studio import desktop
    assert desktop._helper("pip", ["--version"]) == 0
    assert capsys.readouterr().out.startswith("pip ")

    def ends_with(code):
        def child_main(kind, args):
            raise SystemExit(code)
        monkeypatch.setattr(runtimes, "child_main", child_main)
        return desktop._helper("pip", [])
    assert ends_with(None) == 0 and ends_with(0) == 0 and ends_with(3) == 3
    assert ends_with("no such option") == 1
    assert "no such option" in capsys.readouterr().err
