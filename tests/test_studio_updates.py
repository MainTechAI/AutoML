"""Updates of the app from the GitHub releases: the check, the checked download, and the swap of program files.
No network: GitHub is a stand-in, and "the packaged app" is a folder laid out like one."""
import hashlib
import io
import json
import subprocess
import sys
import tarfile
import time
import zipfile
from pathlib import Path

import pytest

pytest.importorskip("fastapi")
httpx = pytest.importorskip("httpx")
from fastapi.testclient import TestClient  # noqa: E402

from automl_studio import __version__, settings, updates  # noqa: E402

PYTHON = sys.executable  # the tests pose as the packaged app by changing sys.executable
MAC = sys.platform == "darwin"
ARCHIVE = updates.ARCHIVES["darwin" if MAC else "win32" if sys.platform == "win32" else "linux"]
EXE = "AutoML Studio.exe" if sys.platform == "win32" else "AutoML Studio"
DOWNLOAD = f"https://github.com/{updates.REPO}/releases/download"


def app_files(version: str) -> dict[str, bytes]:
    """The release archive's content: the app's folder (or .app), as the desktop workflow packs it."""
    if MAC:
        return {"AutoML Studio.app/Contents/MacOS/AutoML Studio": f"exe {version}".encode(),
                "AutoML Studio.app/Contents/Info.plist": b"<plist/>"}
    return {f"AutoML Studio/{EXE}": f"exe {version}".encode(),
            "AutoML Studio/_internal/base_library.zip": f"lib {version}".encode()}


def archive_bytes(files: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    if ARCHIVE.endswith(".zip"):
        with zipfile.ZipFile(buf, "w") as z:
            for name, data in files.items():
                z.writestr(name, data)
    else:
        with tarfile.open(fileobj=buf, mode="w:gz") as t:
            for name, data in files.items():
                info = tarfile.TarInfo(name)
                info.size, info.mode = len(data), 0o755
                t.addfile(info, io.BytesIO(data))
    return buf.getvalue()


class GitHub:
    """What api.github.com and the release downloads answer."""

    def __init__(self, tag="v99.0.0", digest=True, sums=False, corrupt=False, status=200):
        self.tag, self.status, self.requests = tag, status, []
        self.data = archive_bytes(app_files(tag.lstrip("v")))
        sha = hashlib.sha256(self.data).hexdigest()
        self.served = self.data[:-1] + b"X" if corrupt else self.data
        asset = dict(name=ARCHIVE, size=len(self.data), browser_download_url=f"{DOWNLOAD}/{tag}/{ARCHIVE}")
        if digest:
            asset["digest"] = f"sha256:{sha}"
        self.assets = [asset]
        self.sums = f"{sha}  {ARCHIVE}\n{'0' * 64}  other.zip\n"
        if sums:
            self.assets.append(dict(name="SHA256SUMS.txt", size=len(self.sums),
                                    browser_download_url=f"{DOWNLOAD}/{tag}/SHA256SUMS.txt"))

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(str(request.url))
        if str(request.url) == updates.LATEST_API:
            return httpx.Response(self.status, json=dict(
                tag_name=self.tag, html_url=f"https://github.com/{updates.REPO}/releases/tag/{self.tag}",
                assets=self.assets))
        if str(request.url).endswith("SHA256SUMS.txt"):
            return httpx.Response(200, text=self.sums)
        if str(request.url).endswith(ARCHIVE):
            return httpx.Response(200, content=self.served)
        return httpx.Response(404)


@pytest.fixture(autouse=True)
def studio(tmp_path, monkeypatch):
    monkeypatch.setenv("AUTOML_STUDIO_HOME", str(tmp_path / "studio"))
    monkeypatch.setattr(updates, "_state", dict(state="idle", latest=None, notes_url=None, done=0, total=0,
                                                error=None, checked=None))
    monkeypatch.setattr(updates, "_quit", None)
    monkeypatch.setattr(updates, "_runs", lambda: 0)
    yield tmp_path / "studio"


def serve(monkeypatch, github: GitHub) -> GitHub:
    monkeypatch.setattr(updates, "_http", lambda: httpx.Client(transport=httpx.MockTransport(github),
                                                                follow_redirects=True))
    return github


def installed_app(tmp_path: Path, monkeypatch, version="1.0.0") -> Path:
    """A folder laid out like the unpacked release, and this process posing as the app running from it."""
    base = tmp_path / "Programs"
    for name, data in app_files(version).items():
        (base / name).parent.mkdir(parents=True, exist_ok=True)
        (base / name).write_bytes(data)
    root = base / ("AutoML Studio.app" if MAC else "AutoML Studio")
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", str(updates._exe_in(root)))
    return root


def wait_until_idle(timeout=20.0) -> dict:
    deadline = time.time() + timeout
    while time.time() < deadline:
        st = updates.status()
        if st["state"] not in ("checking", "downloading", "unpacking"):
            return st
        time.sleep(0.02)
    raise AssertionError(updates.status())


# ----------------------------------------------------------------------------- versions and the check
def test_versions_compare_as_numbers_and_odd_tags_are_never_newer():
    assert updates.is_newer("v2.10.0", "2.9.9") and updates.is_newer("2.5.2", "2.5.1") and updates.is_newer("v3", "2.9")
    assert not updates.is_newer("v2.5.1", "2.5.1") and not updates.is_newer("2.5", "2.5.0") and not updates.is_newer("v2.4.9", "2.5.1")
    for tag in ("v2.6.0rc1", "nightly", "", None, "v2.6.0-beta", "2.6.0+local"):
        assert not updates.is_newer(tag, "2.5.1"), tag
    assert updates.is_newer("v99.0.0")  # against the running version


def test_a_pip_install_is_told_the_command_and_downloads_nothing(monkeypatch, studio):
    github = serve(monkeypatch, GitHub())
    updates.start_check()
    st = wait_until_idle()
    assert st["state"] == "available" and st["latest"] == "99.0.0" and st["current"] == __version__
    assert st["can_install"] is False and st["command"] == "pip install --upgrade automl-studio" and st["problem"] is None
    assert st["notes_url"].endswith("/releases/tag/v99.0.0") and st["checked"] is not None
    assert github.requests == [updates.LATEST_API]  # one request, and no download
    assert not any((studio / "updates").iterdir())


def test_the_latest_version_and_a_failed_check(monkeypatch):
    serve(monkeypatch, GitHub(tag=f"v{__version__}"))
    updates.start_check()
    st = wait_until_idle()
    assert st["state"] == "current" and st["error"] is None
    serve(monkeypatch, GitHub(status=403))
    updates.start_check()
    st = wait_until_idle()
    assert st["state"] == "idle" and "try again later" in st["error"]

    def offline():
        raise httpx.ConnectError("no route")
    monkeypatch.setattr(updates, "_http", offline)
    updates.start_check()
    assert "internet connection" in wait_until_idle()["error"]


def test_checks_are_automatic_only_when_due_and_switched_on(monkeypatch):
    started = []
    monkeypatch.setattr(updates, "start_check", lambda download=None: started.append(1))
    updates.maybe_check()
    assert started == [1]  # never checked: due
    updates._state["checked"] = time.time() - 60
    updates.maybe_check()
    assert started == [1]  # checked a minute ago
    updates._state["checked"] = time.time() - updates.CHECK_EVERY - 1
    updates.maybe_check()
    assert started == [1, 1]
    settings.save(dict(auto_update=False))
    updates._state["checked"] = None
    updates.maybe_check()
    assert started == [1, 1] and settings.load()["auto_update"] is False


# ----------------------------------------------------------------------------- the download
@pytest.mark.parametrize("digest, sums", [(True, False), (False, True)])
def test_the_app_downloads_checks_and_unpacks_the_new_version(monkeypatch, tmp_path, studio, digest, sums):
    root = installed_app(tmp_path, monkeypatch)
    github = serve(monkeypatch, GitHub(digest=digest, sums=sums))
    assert updates.install_problem() is None and updates.bundle_root() == root
    updates.start_check()
    st = wait_until_idle()
    assert st["state"] == "ready" and st["error"] is None and st["can_install"] and st["command"] is None
    assert st["done"] == st["total"] == len(github.data)
    staged = updates._staged("99.0.0")
    assert staged is not None and staged.read_bytes() == b"exe 99.0.0" and str(studio / "updates") in str(staged)
    assert not list((studio / "updates").glob("*.part"))
    assert updates._exe_in(root).read_bytes() == b"exe 1.0.0"  # the running app is not touched by a download
    assert "downloaded and checked v99.0.0" in (studio / "update.log").read_text()
    # asked again (a restart of the app): the download is already there
    github.requests.clear()
    updates._state.update(state="idle", checked=None)
    updates.start_check()
    assert wait_until_idle()["state"] == "ready" and github.requests == [updates.LATEST_API]


def test_a_download_that_does_not_match_the_checksum_is_discarded(monkeypatch, tmp_path, studio):
    installed_app(tmp_path, monkeypatch)
    serve(monkeypatch, GitHub(corrupt=True))
    updates.start_check()
    st = wait_until_idle()
    assert st["state"] == "available" and "checksum" in st["error"]
    assert updates._staged("99.0.0") is None and not any((studio / "updates").iterdir())
    with pytest.raises(updates.UpdateError, match="No update is ready"):
        updates.apply()


def test_a_release_without_a_checksum_or_from_elsewhere_is_not_installed(monkeypatch, tmp_path, studio):
    installed_app(tmp_path, monkeypatch)
    serve(monkeypatch, GitHub(digest=False, sums=False))
    updates.start_check()
    assert "no checksum" in wait_until_idle()["error"]
    github = GitHub()
    github.assets[0]["browser_download_url"] = f"https://example.com/{ARCHIVE}"
    serve(monkeypatch, github)
    updates.start_check()
    st = wait_until_idle()
    assert st["state"] == "available" and "outside this project" in st["error"]
    assert github.requests == [updates.LATEST_API]  # the other host was never asked


def test_with_automatic_updates_off_the_download_waits_for_the_user(monkeypatch, tmp_path):
    installed_app(tmp_path, monkeypatch)
    serve(monkeypatch, GitHub())
    settings.save(dict(auto_update=False))
    updates.start_check()
    st = wait_until_idle()
    assert st["state"] == "available" and st["auto"] is False and updates._staged("99.0.0") is None
    updates.start_check(download=True)
    assert wait_until_idle()["state"] == "ready"


def test_an_app_folder_that_cannot_be_written_gets_a_link_instead(monkeypatch, tmp_path):
    installed_app(tmp_path, monkeypatch)
    monkeypatch.setattr(updates, "_writable", lambda folder: False)
    github = serve(monkeypatch, GitHub())
    updates.start_check()
    st = wait_until_idle()
    assert st["state"] == "available" and st["can_install"] is False and "cannot be written" in st["problem"]
    assert st["command"] is None and st["release_url"] == updates.RELEASE_PAGE and github.requests == [updates.LATEST_API]


# ----------------------------------------------------------------------------- installing
def test_swap_replaces_the_program_files_and_nothing_else(tmp_path):
    old, new = tmp_path / "installed", tmp_path / "new"
    for folder, version in ((old, "1"), (new, "2")):
        (folder / "_internal" / "lib").mkdir(parents=True)
        (folder / "_internal" / "lib" / "a.txt").write_text(f"lib {version}")
        (folder / EXE).write_text(f"exe {version}")
    (old / "_internal" / "gone-in-the-new-version.txt").write_text("x")
    (old / "my notes.txt").write_text("keep me")  # not the app's: someone unpacked the app next to their files
    updates.swap([(item, old / item.name) for item in new.iterdir()])
    assert (old / EXE).read_text() == "exe 2" and (old / "_internal" / "lib" / "a.txt").read_text() == "lib 2"
    assert not (old / "_internal" / "gone-in-the-new-version.txt").exists()
    assert (old / "my notes.txt").read_text() == "keep me"
    assert sorted(p.name for p in old.iterdir()) == sorted([EXE, "_internal", "my notes.txt"])  # nothing left aside


def test_a_failed_swap_puts_the_old_version_back(tmp_path, monkeypatch):
    old, new = tmp_path / "installed", tmp_path / "new"
    for folder, version in ((old, "1"), (new, "2")):
        (folder / "_internal").mkdir(parents=True)
        (folder / "_internal" / "a.txt").write_text(f"lib {version}")
        (folder / EXE).write_text(f"exe {version}")
    real = updates._copy

    def copy_then_fail(source, target):
        if source.name == "_internal":
            target.mkdir()
            (target / "half.txt").write_text("partial")
            raise OSError("disk full")
        real(source, target)
    monkeypatch.setattr(updates, "_copy", copy_then_fail)
    with pytest.raises(OSError, match="disk full"):
        updates.swap([(new / EXE, old / EXE), (new / "_internal", old / "_internal")])
    assert (old / EXE).read_text() == "exe 1" and (old / "_internal" / "a.txt").read_text() == "lib 1"
    assert sorted(p.name for p in old.iterdir()) == sorted([EXE, "_internal"])


def test_the_new_version_installs_itself_once_the_app_has_closed(monkeypatch, tmp_path, studio):
    root = installed_app(tmp_path, monkeypatch)
    serve(monkeypatch, GitHub())
    updates.start_check()
    assert wait_until_idle()["state"] == "ready"
    staged = updates._staged("99.0.0")
    started, quits = [], []
    monkeypatch.setattr(updates, "_detached", lambda cmd, cwd: started.append((cmd, cwd)))
    monkeypatch.setattr(updates.threading, "Timer", lambda delay, func: type("T", (), dict(start=lambda self: quits.append(func)))())
    updates.set_quit(lambda: None)
    monkeypatch.setattr(updates, "_runs", lambda: 2)
    with pytest.raises(updates.UpdateError, match="Runs are in progress"):
        updates.apply()
    monkeypatch.setattr(updates, "_runs", lambda: 0)
    updates.apply()
    cmd, cwd = started[0]
    assert cmd[:3] == [str(staged), "--studio-child", "apply-update"] and cmd[3] == str(root) and cmd[4].isdigit()
    assert cwd == studio and len(quits) == 1 and updates.status()["state"] == "restarting"
    # what the helper then does, running as the new version from the unpacked download
    closed = subprocess.Popen([PYTHON, "-c", "pass"])
    closed.wait()
    monkeypatch.setattr(sys, "executable", str(staged))
    assert updates.child_main([str(root), "not-a-pid"]) == 2
    assert updates.apply_staged(root, closed.pid, launch=False) is True
    assert updates._exe_in(root).read_bytes() == b"exe 99.0.0"
    assert not list(root.parent.rglob(f"*{updates.OLD_SUFFIX}"))
    assert "updated to" in (studio / "update.log").read_text()


def test_the_app_stays_as_it_is_when_it_did_not_close(monkeypatch, tmp_path, studio):
    root = installed_app(tmp_path, monkeypatch)
    new = tmp_path / "new" / root.name
    for name, data in app_files("2.0.0").items():
        (tmp_path / "new" / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / "new" / name).write_bytes(data)
    monkeypatch.setattr(updates, "_wait_gone", lambda pid, timeout=90.0: False)
    assert updates.apply_staged(root, 1, source=new, launch=False) is False
    assert updates._exe_in(root).read_bytes() == b"exe 1.0.0"
    assert "did not close in time" in (studio / "update.log").read_text()


def test_starting_the_app_clears_downloads_of_versions_it_already_is(studio):
    folder = studio / "updates"
    for name in (f"stage-{__version__}", "stage-0.1.0", "stage-99.0.0"):
        (folder / name).mkdir(parents=True)
    (folder / f"{ARCHIVE}.part").write_bytes(b"half")
    updates.cleanup()
    assert sorted(p.name for p in folder.iterdir()) == ["stage-99.0.0"]


def test_another_copy_of_the_app_does_not_inherit_this_ones_pyinstaller_environment(monkeypatch):
    monkeypatch.setenv("_PYI_APPLICATION_HOME_DIR", "/old/_internal")
    monkeypatch.setenv("LD_LIBRARY_PATH", "/old/_internal")
    monkeypatch.setenv("LD_LIBRARY_PATH_ORIG", "/usr/lib/custom")
    env = updates._fresh_env()
    assert "_PYI_APPLICATION_HOME_DIR" not in env and env["PYINSTALLER_RESET_ENVIRONMENT"] == "1"
    assert env["LD_LIBRARY_PATH"] == "/usr/lib/custom" and "LD_LIBRARY_PATH_ORIG" not in env


# ----------------------------------------------------------------------------- the API
def test_the_api_reports_checks_and_refuses_to_install_nothing(monkeypatch):
    from automl_studio import server
    client = TestClient(server.app, headers={"x-studio-token": server.TOKEN})
    github = serve(monkeypatch, GitHub())
    settings.save(dict(auto_update=False))
    st = client.get("/api/update").json()  # automatic checks are off: asking for the state asks nobody
    assert st["state"] == "idle" and st["auto"] is False and st["current"] == __version__ and github.requests == []
    assert client.put("/api/settings", json=dict(auto_update=True)).json()["auto_update"] is True
    assert client.get("/api/update").json()["state"] in ("checking", "available")
    assert wait_until_idle()["state"] == "available"
    r = client.post("/api/update/apply")
    assert r.status_code == 409 and "No update is ready" in r.json()["detail"]
    assert client.post("/api/update/check").json()["latest"] == "99.0.0"
    wait_until_idle()
    assert TestClient(server.app).post("/api/update/apply").status_code == 401


def test_the_writable_check_can_be_asked_from_several_threads_at_once(tmp_path):
    """The page asks for the status while a check runs. With one probe file per process the two calls removed
    each other's file, the app read that as "cannot be written to" and did not download the update."""
    import threading
    answers, go = [], threading.Barrier(8)

    def ask():
        go.wait()
        answers.extend(updates._writable(tmp_path) for _ in range(200))
    threads = [threading.Thread(target=ask) for _ in range(8)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert len(answers) == 1600 and all(answers) and not list(tmp_path.iterdir())
