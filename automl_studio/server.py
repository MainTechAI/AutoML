"""FastAPI backend for AutoML Studio. Serves the built web UI from ``static/`` and a JSON API under ``/api``.

Security for a local app that holds API keys: the server binds to 127.0.0.1, rejects requests whose Host header
is not localhost (DNS rebinding), and requires a per-process token on every API call. On a shared computer another
local user could otherwise fetch ``/`` and read the token out of the page, so the page itself is served only to a
browser opened with the launch link (``local_link(port)``, or the one-time ``one_time_link(port)`` that the studio
hands to the browser it opens): the link sets an ``HttpOnly``, ``SameSite=Lax`` session
cookie scoped to the port and redirects to the same path without the token. The cookie only gates the HTML page and
never authorises ``/api/`` calls, which still require the token.

The hosted interface (the same UI served from Vercel, see automl_studio/web/README.md) may also call this server:
only origins in HOSTED_ORIGINS get CORS headers on ``/api/``, and it still needs the token, which reaches it only
through the URL fragment of the link this server opens (`python -m automl_studio --hosted`). Requests from any other
web origin are refused.

Every response also tells the browser what the page may do (PAGE_HEADERS): scripts, styles and fonts only from this
server, connections only to it, and no other site may show the page in a frame (a framed studio could be clicked
blind). See SECURITY.md for the whole threat model.
"""
from __future__ import annotations

import asyncio
import json
import math
import os
from urllib.parse import urlencode, urlparse
import secrets
import shutil
import tempfile
import time
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, PlainTextResponse, RedirectResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from . import (__version__, assistant, cli_llm, clustering, connectors, feedback, presets, profiling, runner, runtimes,
               settings, storage, text_categories, updates)
from .llm import LLMError, make_provider

STATIC = Path(__file__).parent / "static"
TOKEN = secrets.token_urlsafe(24)
# Separate secret for the browser cookie that gates index.html (never accepted by /api/).
PAGE_COOKIE = secrets.token_urlsafe(24)
# Host names this server answers to. A browser tricked into calling it under another name (DNS rebinding) is refused.
# The tests' HTTP client calls itself "testserver": tests/conftest.py adds that name, a running studio never has it
# (on a network that resolves single-label names, another machine could otherwise pose as that host).
ALLOWED_HOSTS = {"127.0.0.1", "localhost"} | {h for h in [os.environ.get("AUTOML_STUDIO_TEST_HOST")] if h}
PAGE_HEADERS = {
    "Content-Security-Policy": "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; "
                               "font-src 'self'; img-src 'self' data: blob:; connect-src 'self'; object-src 'none'; "
                               "frame-ancestors 'none'; base-uri 'none'; form-action 'none'",
    "X-Frame-Options": "DENY",
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
}
# The official hosted interface; more (e.g. a fork's deployment) via AUTOML_STUDIO_ORIGINS="https://a,https://b".
DEFAULT_HOSTED_ORIGIN = "https://automl-lab.vercel.app"
HOSTED_ORIGINS = {DEFAULT_HOSTED_ORIGIN} | {o.strip().rstrip("/") for o in
                                           os.environ.get("AUTOML_STUDIO_ORIGINS", "").split(",") if o.strip()}
MAX_UPLOAD = 500 * 1024 * 1024

app = FastAPI(title="AutoML Studio", version=__version__, docs_url=None, redoc_url=None)
_profile_cache: dict[tuple[str, str | None, str | None], dict] = {}
_cluster_cache: dict[tuple, dict] = {}
CACHE_SIZE = 32  # entries kept in each of the two caches above; a profile of a wide table is a few hundred kB
_MISSING = object()


def _cached(cache: dict, key, make):
    """``cache[key]``, computed by ``make()`` when missing; the least recently used entries go first, so a long
    desktop session does not grow without bound. A plain dict keeps insertion order, and every step here is one
    dict operation, so requests on several threads cannot corrupt it (two may compute the same value once)."""
    value = cache.pop(key, _MISSING)
    if value is _MISSING:
        value = make()  # an HTTPException from here leaves the cache as it was
    cache[key] = value  # the most recently used entry is last
    for old in list(cache)[:-CACHE_SIZE]:
        cache.pop(old, None)
    return value


def _cors_headers(origin: str) -> dict:
    return {"Access-Control-Allow-Origin": origin, "Vary": "Origin",
            "Access-Control-Allow-Methods": "GET, POST, PUT, OPTIONS",
            "Access-Control-Allow-Headers": "x-studio-token, x-admin-token, content-type",
            "Access-Control-Allow-Private-Network": "true",  # Chrome: a public page calling a local server
            "Access-Control-Max-Age": "600"}


@app.middleware("http")
async def guard(request: Request, call_next):
    host = (request.headers.get("host") or "").rsplit(":", 1)[0].strip("[]").lower()
    if host not in ALLOWED_HOSTS:
        return PlainTextResponse("forbidden host", status_code=403)
    api = request.url.path.startswith("/api/")
    origin = request.headers.get("origin")
    # A hosted origin is trusted for the API only, where every call needs the token. Outside /api/ (/, the SPA
    # fallback, static files) a hosted origin is just another website: with CORS headers on it, a script there could
    # read the page (and its embedded token) using the browser's session cookie without being paired.
    hosted = api and origin in HOSTED_ORIGINS
    if origin and not hosted and (urlparse(origin).hostname or "") not in ALLOWED_HOSTS:
        return PlainTextResponse("forbidden origin", status_code=403)  # another website calling this server
    if request.method == "OPTIONS" and hosted:  # CORS preflight: no token on it, by design
        return PlainTextResponse("", status_code=204, headers=_cors_headers(origin))
    token = request.headers.get("x-studio-token") or (
        request.query_params.get("token") if request.method == "GET" else None)  # EventSource/links send no headers
    if api and not secrets.compare_digest(token or "", TOKEN):
        response = JSONResponse({"detail": "missing or wrong studio token; reload the page"}, status_code=401)
    else:
        if api:
            LAST_SEEN["online" if hosted else "local"] = time.time()
        response = await call_next(request)
    if hosted:
        response.headers.update(_cors_headers(origin))
    for name, value in PAGE_HEADERS.items():
        response.headers.setdefault(name, value)
    return response


# When an interface last called the API with the right token: "local" is the studio's own page (window or browser),
# "online" the hosted interface. Pages send /api/ping every 20 s while open, so the tray can say who is connected.
LAST_SEEN: dict[str, float] = {"local": 0.0, "online": 0.0}
CONNECTED_WITHIN = 90.0  # browsers slow timers in background tabs to about once a minute


def connected() -> dict[str, bool]:
    now = time.time()
    return {kind: now - t < CONNECTED_WITHIN for kind, t in LAST_SEEN.items()}


def local_link(port: int) -> str:
    """The launch link for the local page. Opening it sets the browser's page cookie and strips the token from the
    address bar, so another user on the same computer cannot fetch ``/`` and read the API token."""
    return f"http://127.0.0.1:{port}/?token={TOKEN}"


OPEN_CODE_TTL = 120.0  # seconds a code for opening the page stays good
_open_codes: dict[str, float] = {}  # code -> when it stops working; each is taken out when it is used


def one_time_link(port: int) -> str:
    """A link that lets one browser in, once, within two minutes: what the studio hands to the browser it opens.
    That address shows in the process list, which other users of the computer can read; unlike local_link() it
    is worth nothing once the browser has used it."""
    now = time.time()
    for code in [c for c, until in _open_codes.items() if until < now]:
        _open_codes.pop(code, None)
    code = secrets.token_urlsafe(24)
    _open_codes[code] = now + OPEN_CODE_TTL
    return f"http://127.0.0.1:{port}/?open={code}"


def hosted_link(port: int, origin: str = DEFAULT_HOSTED_ORIGIN) -> str:
    """The hosted interface, paired with this server. The token travels in the fragment, which browsers never send
    to the hosted site's server; the page keeps it for the tab only."""
    return f"{origin}/#connect=http://127.0.0.1:{port}&token={TOKEN}"


@app.exception_handler(storage.InvalidId)
async def invalid_id(request: Request, exc: storage.InvalidId):
    return JSONResponse({"detail": str(exc)}, status_code=400)


@app.exception_handler(storage.UnknownDataset)
async def unknown_dataset(request: Request, exc: storage.UnknownDataset):
    return JSONResponse({"detail": str(exc)}, status_code=404)


def _err(e: Exception, status: int = 400):
    raise HTTPException(status, str(e))


def _profile(ds_id: str, target: str | None, task: str | None = None) -> dict:
    """The data checks; ``task`` ("classification" or "regression") overrides how a numeric target is read."""
    if task not in (None, *profiling.TASKS):
        raise HTTPException(400, f"task must be one of {profiling.TASKS}")
    def make():
        df = storage.load_dataset(ds_id)
        if target is not None and target not in df.columns:
            raise HTTPException(404, f"no column named {target!r}")
        return profiling.profile(df, target, task)
    return _cached(_profile_cache, (ds_id, target, task), make)


def _provider(name: str | None = None):
    try:
        return make_provider(settings.provider_config(name))
    except LLMError as e:
        _err(e)


# ----------------------------------------------------------------------------- datasets
@app.get("/api/ping")
def ping():
    """Heartbeat of an open page (see LAST_SEEN)."""
    return dict(ok=True)


@app.get("/api/health")
def health():
    return dict(ok=True, version=__version__, models=presets.available_models(),
                regression_models=presets.available_models("regression"),
                desktop_app=updates.frozen())  # the packaged app: no pip, PyTorch comes from Settings > Runtime


def _uploads() -> Path:
    folder = storage.home() / "uploads"
    folder.mkdir(exist_ok=True)
    for old in folder.iterdir():  # workbooks waiting for a sheet choice are kept for a day
        if old.stat().st_mtime < time.time() - 86400:
            old.unlink(missing_ok=True)
    return folder


def _save_tables(tables, filename: str) -> list[dict]:
    out = []
    for label, df in tables:
        if df.empty or df.shape[1] < 2:
            continue
        name = f"{filename} · {label}" if label else filename
        out.append(storage.save_dataset(df, name, source=dict(connector="file", file=filename, sheet=label)))
    if not out:
        raise HTTPException(400, "The table needs at least two columns and one row.")
    return out


@app.post("/api/datasets")
async def upload(file: UploadFile = File(...), sheet: str | None = Form(None)):
    """Import a file. An Excel workbook with several table sheets and no ``sheet`` choice is kept for a moment
    and answered with its sheets (``needs_sheet``); the choice is then sent to /api/uploads/{id}/import."""
    filename = file.filename or "data.csv"
    suffix = Path(filename).suffix.lower()
    if suffix not in (".csv", ".tsv", ".txt", ".xlsx", ".xlsm", ".xls", ".parquet", ".json"):
        raise HTTPException(400, "Use a CSV, Excel, Parquet or JSON file.")
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    keep = False
    try:
        with tmp:
            size = 0
            while chunk := await file.read(1 << 20):
                size += len(chunk)
                if size > MAX_UPLOAD:
                    raise HTTPException(413, "Files over 500 MB are not supported yet.")
                tmp.write(chunk)
        path = Path(tmp.name)
        try:
            if storage.is_excel(filename):
                if sheet is None:
                    info = await asyncio.to_thread(storage.excel_sheets, path)
                    if len(info["sheets"]) > 1:
                        upload_id = storage.new_id("upload")
                        # not os.replace: the temporary folder and the studio's may be on different disks
                        await asyncio.to_thread(shutil.move, str(path), str(_uploads() / f"{upload_id}{suffix}"))
                        storage.write_json(_uploads() / f"{upload_id}.json", dict(filename=filename))
                        keep = True
                        return dict(needs_sheet=True, upload_id=upload_id, filename=filename, **info)
                tables = await asyncio.to_thread(storage.read_excel, path, sheet)
            else:
                tables = [(None, await asyncio.to_thread(storage.read_table, path, filename))]
        except HTTPException:
            raise
        except Exception as e:  # noqa: BLE001
            raise HTTPException(400, f"Could not read the file: {e}") from e
        return _save_tables(tables, filename)[0]
    finally:
        if not keep:
            Path(tmp.name).unlink(missing_ok=True)


class SheetIn(BaseModel):
    sheet: str


@app.post("/api/uploads/{upload_id}/import")
async def import_upload(upload_id: str, body: SheetIn):
    """The sheet choice for a workbook: a sheet name, "__stack__" or "__each__". Returns the new datasets."""
    meta = storage.read_json(_uploads() / f"{storage.safe_id(upload_id)}.json")
    files = [p for p in _uploads().glob(f"{storage.safe_id(upload_id)}.*") if p.suffix != ".json"]
    if meta is None or not files:
        raise HTTPException(404, "That upload has expired; drop the file again.")
    try:
        tables = await asyncio.to_thread(storage.read_excel, files[0], body.sheet)
    except ValueError as e:
        raise HTTPException(400, str(e)) from e
    saved = _save_tables(tables, meta["filename"])
    return dict(datasets=saved)


class ConnectorIn(BaseModel):
    config: dict = {}
    table: str | None = None
    name: str | None = None
    limit: int = connectors.DEFAULT_ROW_LIMIT


# ----------------------------------------------------------------------------- scientific datasets (OpenML)
CATALOG = Path(__file__).parent / "catalog.json"   # built by benchmarks/build_studio_catalog.py
MAX_DOWNLOAD = 500 * 1024 * 1024


@app.get("/api/catalog")
def catalog():
    return storage.read_json(CATALOG, {"datasets": []})


OPENML_API = "https://openml.org/api/v1/json"
OLD_OPENML_HOSTS = ("data.openml.org", "www.openml.org", "api.openml.org")  # moved to openml.org in 2026


def _catalog_entry(dataset_id: str) -> dict:
    entry = next((d for d in catalog()["datasets"] if str(d["id"]) == dataset_id), None)
    if entry is None:
        raise HTTPException(404, "not in the list of scientific datasets")
    return entry


def _http():
    """The HTTP client for dataset downloads (a function, so tests can give it a fake transport)."""
    import httpx
    return httpx.Client(timeout=120, follow_redirects=True, headers={"User-Agent": f"automl-studio/{__version__}"})


def _current_host(url: str) -> str:
    """OpenML serves its files from openml.org now; the old data.openml.org name has a certificate for another host."""
    u = urlparse(url)
    return u._replace(netloc="openml.org").geturl() if u.netloc in OLD_OPENML_HOSTS else url


def _download_urls(entry: dict):
    """Where to fetch the file, in order. For OpenML: the catalogue's address on OpenML's current host, then the
    address OpenML's API gives now (so a future move of their file server doesn't break the button)."""
    if entry.get("download_url"):
        yield entry["download_url"]
        return
    first = _current_host(entry["parquet_url"])
    yield first
    with _http() as client:
        r = client.get(f"{OPENML_API}/data/{int(entry['id'])}")
        r.raise_for_status()
        now = _current_host(r.json()["data_set_description"].get("parquet_url") or "")
    if now and now != first:
        yield now


def _fetch(url: str, dest: Path, sha256: str | None = None):
    import hashlib
    digest = hashlib.sha256()
    tmp = dest.with_suffix(f".{secrets.token_hex(4)}.part")
    try:
        with _http() as client, client.stream("GET", url) as r:
            r.raise_for_status()
            size = 0
            with open(tmp, "wb") as f:
                for chunk in r.iter_bytes():
                    size += len(chunk)
                    if size > MAX_DOWNLOAD:
                        raise HTTPException(413, "the dataset is larger than 500 MB")
                    digest.update(chunk)
                    f.write(chunk)
        if sha256 and digest.hexdigest() != sha256:
            raise HTTPException(502, f"the file at {url} has changed since the list was made (checksum differs)")
        os.replace(tmp, dest)
    finally:
        tmp.unlink(missing_ok=True)


def _catalog_frame(entry: dict):
    """The dataset as a table: downloaded once from its source (OpenML, or a public agency for a few datasets) and
    cached in the studio folder, with ID, weight and leaking columns dropped as the catalogue says."""
    import re

    import httpx
    import pandas as pd
    fmt = entry.get("format", "parquet")
    external = bool(entry.get("download_url"))
    cache = (storage.home() / "cache" / ("datasets" if external else "openml")
             / f"{entry['id'] if external else int(entry['id'])}.{'parquet' if fmt == 'parquet' else fmt}")
    source = entry.get("source", "OpenML")
    if not cache.exists():
        cache.parent.mkdir(parents=True, exist_ok=True)
        errors = []
        try:
            for url in _download_urls(entry):
                try:
                    _fetch(url, cache, entry.get("sha256"))
                    break
                except httpx.HTTPError as e:
                    errors.append(f"{urlparse(url).netloc}: {e}")
        except httpx.HTTPError as e:  # asking OpenML's API for the current address failed too
            errors.append(f"{urlparse(OPENML_API).netloc}: {e}")
        if not cache.exists():
            raise HTTPException(502, f"could not download the dataset from {source} ({'; '.join(errors)}); "
                                     "check the internet connection")
    df = pd.read_parquet(cache) if fmt == "parquet" else pd.read_csv(cache, low_memory=False)
    drop = [c for c in entry.get("ignore", []) if c in df.columns]  # IDs and columns the source marks to ignore
    if entry.get("ignore_regex"):
        drop += [c for c in df.columns if re.search(entry["ignore_regex"], str(c)) and c != entry["target"]]
    df = df.drop(columns=drop)
    if entry["target"] not in df.columns:
        raise HTTPException(502, f"the downloaded table has no column {entry['target']!r}")
    return df


@app.post("/api/catalog/{dataset_id}/import")
async def import_catalog_dataset(dataset_id: str):
    entry = _catalog_entry(dataset_id)
    df = await asyncio.to_thread(_catalog_frame, entry)
    if entry.get("download_url"):
        source = dict(connector="catalog", url=entry["url"], catalog_id=str(entry["id"]), name=entry.get("source"))
    else:
        source = dict(connector="openml", url=entry["url"], openml_id=str(entry["id"]))
    meta = storage.save_dataset(df, entry["name"], source=source)
    return dict(dataset=meta, target=entry["target"], task=entry.get("task", "classification"))


@app.get("/api/connectors")
def list_connectors():
    return [c.describe() for c in connectors.CONNECTORS.values()]


@app.post("/api/connectors/{name}/tables")
async def connector_tables(name: str, body: ConnectorIn):
    try:
        return dict(tables=await asyncio.to_thread(connectors.get(name).tables, body.config))
    except connectors.ConnectorError as e:
        _err(e)


@app.post("/api/connectors/{name}/import")
async def connector_import(name: str, body: ConnectorIn):
    try:
        conn = connectors.get(name)
        df = await asyncio.to_thread(conn.read, body.config, body.table, max(1, min(body.limit, 5_000_000)))
    except connectors.ConnectorError as e:
        _err(e)
    if df.empty or df.shape[1] < 2:
        raise HTTPException(400, "The result needs at least two columns and one row.")
    label = body.name or body.table or conn.title
    return storage.save_dataset(df, label, source=conn.source(body.config, body.table))


@app.get("/api/datasets")
def datasets():
    return storage.list_datasets()


@app.get("/api/datasets/{ds_id}")
def dataset(ds_id: str, rows: int = 50):
    try:
        meta = storage.dataset_meta(ds_id)
        df = storage.load_dataset(ds_id)
    except (KeyError, ValueError, OSError) as e:
        raise HTTPException(404, "dataset not found") from e
    n = max(0, min(rows, 200))
    head = df.head(n)
    preview = head.astype(object).where(head.notna(), None)
    return dict(meta, preview=json.loads(preview.to_json(orient="records", date_format="iso", default_handler=str)))


@app.get("/api/datasets/{ds_id}/profile")
def dataset_profile(ds_id: str, target: str | None = None, task: str | None = None):
    return _profile(ds_id, target, task)


@app.get("/api/datasets/{ds_id}/clusters")
def dataset_clusters(ds_id: str, target: str | None = None, exclude: list[str] = Query(default=[]),
                     k: int | None = Query(default=None, ge=2, le=8), task: str | None = None):
    """Groups of similar rows, found without the target (exploration only; nothing here feeds the models).
    ``task``: how the target is read (as on the Check step); a numeric target is described by its average."""
    if task not in (None, *profiling.TASKS):
        raise HTTPException(400, f"task must be one of {profiling.TASKS}")
    def make():
        try:
            df = storage.load_dataset(ds_id)
        except (KeyError, ValueError, OSError) as e:
            raise HTTPException(404, "dataset not found") from e
        if target is not None and target not in df.columns:
            raise HTTPException(404, f"no column named {target!r}")
        try:
            return clustering.clusters(df, target, exclude, k,
                                       task=task or (profiling.target_task(df, target) if target else "classification"))
        except ValueError as e:
            _err(e)
    return _cached(_cluster_cache, (ds_id, target, tuple(sorted(exclude)), k, task), make)


@app.get("/api/presets")
def get_presets(dataset_id: str, target: str, task: str | None = None):
    return presets.presets(_profile(dataset_id, target, task))


# ----------------------------------------------------------------------------- settings
class SettingsIn(BaseModel):
    provider: str | None = None
    models: dict | None = None
    ollama_url: str | None = None
    lmstudio_url: str | None = None
    share_samples: bool | None = None
    auto_update: bool | None = None


class KeyIn(BaseModel):
    provider: str
    key: str | None = None


@app.get("/api/settings")
def get_settings():
    return settings.public()


@app.put("/api/settings")
def put_settings(body: SettingsIn):
    try:
        return settings.public(settings.save({k: v for k, v in body.model_dump().items() if v is not None}))
    except ValueError as e:
        _err(e)


@app.put("/api/settings/key")
def put_key(body: KeyIn):
    try:
        settings.set_key(body.provider, (body.key or "").strip() or None)
    except ValueError as e:
        _err(e)
    return settings.public()


@app.get("/api/llm/models")
def llm_models(provider: str):
    try:
        return dict(models=_provider(provider).list_models())
    except LLMError as e:
        _err(e)
    except Exception as e:  # noqa: BLE001 - vendor SDK errors
        _err(LLMError(f"{type(e).__name__}: {str(e)[:300]}"))


# A provider used through its signed-in CLI (cli_llm): its state, and sign-in and sign-out, which the CLI does itself.
# The status runs the CLI, so it is asked for one provider at a time and is not part of /api/settings.
class CliIn(BaseModel):
    provider: str


def _cli(call, name: str):
    try:
        return call(name)
    except ValueError as e:
        _err(e)
    except LLMError as e:
        _err(e, 502)


@app.get("/api/llm/cli")
async def cli_status(provider: str):
    return await asyncio.to_thread(_cli, cli_llm.status, provider)


@app.post("/api/llm/cli/login")
async def cli_login(body: CliIn):
    return await asyncio.to_thread(_cli, cli_llm.start_login, body.provider)


@app.post("/api/llm/cli/login/cancel")
async def cli_login_cancel(body: CliIn):
    return await asyncio.to_thread(_cli, cli_llm.cancel_login, body.provider)


@app.post("/api/llm/cli/logout")
async def cli_logout(body: CliIn):
    return await asyncio.to_thread(_cli, cli_llm.logout, body.provider)


# ----------------------------------------------------------------------------- runtimes (PyTorch) and app updates
# Both download program code, so neither takes an address from the request: a runtime is named by an id from the
# list, an update is whatever this project's latest GitHub release is (runtimes.py, updates.py).
@app.get("/api/runtimes")
async def get_runtimes(refresh: bool = False):
    return await asyncio.to_thread(runtimes.status, refresh)


def _runtime_action(action, *args):
    try:
        action(*args)
    except runtimes.RuntimeError_ as e:
        _err(e, 409)
    return runtimes.status()


@app.post("/api/runtimes/cancel")
def cancel_runtime():
    runtimes.cancel()
    return runtimes.status()


class RuntimeFolderIn(BaseModel):
    folder: str | None = None  # empty: the default folder in the studio folder


@app.post("/api/runtimes/folder")
def set_runtime_folder(body: RuntimeFolderIn):
    """Where builds are downloaded to (a folder on another disk, say). Only a folder: nothing is downloaded from
    it, and one that already holds builds is refused (runtimes.set_folder)."""
    return _runtime_action(runtimes.set_folder, body.folder)


@app.post("/api/runtimes/{runtime_id}/install")
async def install_runtime(runtime_id: str):
    return await asyncio.to_thread(_runtime_action, runtimes.install, runtime_id)


@app.post("/api/runtimes/{runtime_id}/use")
def use_runtime(runtime_id: str):
    return _runtime_action(runtimes.use, runtime_id)


@app.post("/api/runtimes/{runtime_id}/remove")
async def remove_runtime(runtime_id: str):
    return await asyncio.to_thread(_runtime_action, runtimes.remove, runtime_id)


@app.get("/api/update")
def get_update():
    updates.maybe_check()
    return updates.status()


@app.post("/api/update/check")
def check_update(download: bool | None = None):
    """Ask GitHub now. ``download=true`` also fetches a newer version when automatic updates are off."""
    updates.start_check(download)
    return updates.status()


@app.post("/api/update/apply")
def apply_update():
    try:
        updates.apply()
    except updates.UpdateError as e:
        _err(e, 409)
    return updates.status()


# ----------------------------------------------------------------------------- assistant
class AskIn(BaseModel):
    dataset_id: str
    target: str
    goal: str = ""
    constraints: dict | None = None
    task: str | None = None       # "classification" or "regression": how the target is read (see _profile)


class ResearchIn(BaseModel):
    question: str
    dataset_id: str | None = None
    target: str | None = None
    task: str | None = None


def _share():
    return bool(settings.load().get("share_samples"))


@app.post("/api/assistant/review")
async def ai_review(body: AskIn):
    df = _table_with(body.dataset_id, body.target, body.task)
    try:
        return await asyncio.to_thread(assistant.review, _provider(), df, body.target, body.goal, _share(), body.task)
    except LLMError as e:
        _err(e, 502)


@app.post("/api/assistant/plan")
async def ai_plan(body: AskIn):
    df = _table_with(body.dataset_id, body.target, body.task)
    try:
        return await asyncio.to_thread(assistant.propose_plan, _provider(), df, body.target, body.goal, _share(),
                                       body.constraints, body.task)
    except LLMError as e:
        _err(e, 502)


# ----------------------------------------------------------------------------- AI categories for text columns
class TextSampleIn(BaseModel):
    dataset_id: str
    column: str
    n: int = 300
    seed: int = 0


class TaxonomyIn(BaseModel):
    dataset_id: str
    column: str
    n_samples: int = 150
    max_groups: int = 8
    max_subgroups: int = 6
    instructions: str = ""
    allow_remote: bool = False


class LabelIn(BaseModel):
    taxonomy: dict
    texts: list[str]
    allow_remote: bool = False


class TrainCategoriesIn(BaseModel):
    dataset_id: str
    column: str
    taxonomy: dict
    labels: list[dict]
    method: str = "tfidf"
    embedder: str | None = None


def _table_with(ds_id: str, column: str, task: str | None = None):
    if task not in (None, *profiling.TASKS):
        raise HTTPException(400, f"task must be one of {profiling.TASKS}")
    df = storage.load_dataset(ds_id)
    if column not in df.columns:
        raise HTTPException(404, f"no column named {column!r}")
    return df


@app.post("/api/text-categories/sample")
def text_sample(body: TextSampleIn):
    df = _table_with(body.dataset_id, body.column)
    return dict(texts=text_categories.sample_texts(df, body.column, max(1, min(body.n, 5000)), body.seed))


@app.post("/api/text-categories/propose")
async def text_propose(body: TaxonomyIn):
    df = _table_with(body.dataset_id, body.column)
    provider = _provider()
    try:
        text_categories.check_privacy(provider, body.allow_remote, _share())
        texts = text_categories.sample_texts(df, body.column, max(20, min(body.n_samples, 400)))
        tax = await asyncio.to_thread(text_categories.propose, provider, body.column, texts,
                                      max(2, min(body.max_groups, 15)), max(1, min(body.max_subgroups, 10)),
                                      body.instructions)
    except LLMError as e:
        _err(e, 502)
    return dict(taxonomy=tax, provider=provider.name, model=provider.model)


@app.post("/api/text-categories/label")
async def text_label(body: LabelIn):
    provider = _provider()
    try:
        text_categories.check_privacy(provider, body.allow_remote, _share())
        texts = [str(t) for t in body.texts[:200]]  # whole: the page matches labels to its texts by them
        ids = await asyncio.to_thread(text_categories.label, provider, body.taxonomy, texts)
    except LLMError as e:
        _err(e, 502)
    except ValueError as e:
        _err(e)
    return dict(labels=[dict(text=t, subgroup_id=i, source="ai") for t, i in zip(texts, ids)])


@app.post("/api/text-categories/train")
async def text_train(body: TrainCategoriesIn):
    df = _table_with(body.dataset_id, body.column)
    method = "embedding" if body.method == "embedding" else "tfidf"
    if method == "embedding" and presets.sends_texts_away(body.embedder):
        raise HTTPException(400, "An embedding server must be on this computer.")
    try:
        out = await asyncio.to_thread(text_categories.train, df, body.column, body.taxonomy, body.labels, method,
                                      body.embedder if method == "embedding" else None)
        out["preview"] = await asyncio.to_thread(text_categories.preview, df, out["id"], 100)
    except (ValueError, ImportError) as e:
        _err(e)
    return out


@app.get("/api/text-categories/{model_id}")
def text_model(model_id: str):
    m = text_categories.meta(model_id)
    if m is None:
        raise HTTPException(404, "not found")
    return m


@app.post("/api/research")
async def ai_research(body: ResearchIn):
    prof = _profile(body.dataset_id, body.target, body.task) if body.dataset_id else None
    try:
        return await asyncio.to_thread(assistant.research, _provider(), body.question, prof)
    except LLMError as e:
        _err(e, 502)


# ----------------------------------------------------------------------------- runs
class RunIn(BaseModel):
    dataset_id: str
    target: str
    arms: list[dict]
    fixes: list[dict] = []
    test_size: float = profiling.DEFAULT_TEST_SIZE  # the defaults the data checks assume, see profiling.profile
    seed: int = profiling.DEFAULT_SEED
    protocol: dict | None = None
    also: list[str] = []          # more columns to predict: one model each, the other targets never as inputs
    task: str | None = None       # how the main target is read; the other targets are read as detected


@app.post("/api/runs")
def create_run(body: RunIn):
    meta = storage.dataset_meta(body.dataset_id)
    if body.target not in meta["columns"]:
        raise HTTPException(400, f"no column named {body.target!r}")
    also = [t for t in dict.fromkeys(body.also) if t != body.target]
    for t in also:
        if t not in meta["columns"]:
            raise HTTPException(400, f"no column named {t!r}")
    if also and body.protocol:
        raise HTTPException(400, "An experiment compares plans for one target; predict one column at a time.")
    if len(also) > 9:
        raise HTTPException(400, "Predict at most 10 columns in one go.")
    if not 1 <= len(body.arms) <= 4:
        raise HTTPException(400, "a run compares 1 to 4 plans")
    prof = _profile(body.dataset_id, body.target, body.task)
    task = presets.task_of(prof)
    n_classes = (prof.get("target") or {}).get("n_classes", 2)
    arms, notes = [], []
    for a in body.arms:
        plan, n = presets.validate_plan(a, n_classes, task)
        arms.append(plan)
        notes += n
    for fx in body.fixes:
        if fx.get("action") not in profiling.FIX_ACTIONS:
            raise HTTPException(400, f"unknown fix {fx.get('action')!r}")
        if fx.get("action") == "text_categories":
            m = text_categories.meta(str(fx.get("model_id") or "")) if fx.get("model_id") else None
            if not m or m.get("column") != fx.get("column"):
                raise HTTPException(400, f"unknown text categories for {fx.get('column')!r}")
    protocol = None
    if body.protocol and body.protocol.get("scheme") == "repeated_cv":
        if len(arms) < 2:
            raise HTTPException(400, "An experiment compares at least two plans.")
        raw_repeats = body.protocol.get("repeats", 3)
        raw_folds = body.protocol.get("folds", 5)
        for label, val in (("repeats", raw_repeats), ("folds", raw_folds)):
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val):
                raise HTTPException(400, f"protocol.{label} must be a number.")
        protocol = dict(scheme="repeated_cv", repeats=int(min(max(raw_repeats, 1), 10)),
                        folds=int(min(max(raw_folds, 2), 10)))
        metric = arms[0]["metric"]
        arms = [dict(a, metric=metric) for a in arms]  # one metric for a fair comparison
    base = dict(dataset_id=body.dataset_id, dataset_name=meta["name"], arms=arms,
                test_size=min(max(body.test_size, 0.1), 0.4), seed=body.seed, protocol=protocol)
    targets = [body.target] + also
    specs = []
    for t in targets:
        t_prof = prof if t == body.target else _profile(body.dataset_id, t)
        t_task, t_arms = presets.task_of(t_prof), arms
        if t != body.target:  # each target is predicted as what it is: the plans are re-checked for its task
            t_arms = []
            for a in arms:
                metric, models = a["metric"], a.get("models")
                if t_task != task:  # the plan's linear family becomes the other task's (logistic <-> ridge)
                    metric = presets.default_metric(t_prof)
                    models = models and [presets.LINEAR[t_task] if m == presets.LINEAR[task] else m for m in models]
                plan, n = presets.validate_plan(dict(a, metric=metric, models=models),
                                                (t_prof.get("target") or {}).get("n_classes", 2), t_task)
                t_arms.append(plan)
                notes += [f"“{t}”: {x}" for x in n]
            if t_task != task:
                notes.append(f"“{t}” is predicted as {'a number' if t_task == 'regression' else 'categories'}, "
                             f"judged by {t_arms[0]['metric']}")
        # The other targets are never inputs, and no fix may make inputs out of one (a date split into parts
        # would survive a later drop of the column): they go first, and fixes of those columns are left out.
        # profiling.apply_fixes drops ``other_targets`` before any fix as well, whatever the order here.
        # A drop that a check proposed after looking at this target is marked (profiling.tag_fixes): the run
        # repeats that check on the rows it trains on instead of taking the decision from here.
        others = [o for o in targets if o != t]
        specs.append(dict(base, target=t, task=t_task, arms=t_arms, other_targets=others,
                          fixes=[dict(action="drop_column", column=o) for o in others]
                          + profiling.tag_fixes([fx for fx in body.fixes if fx.get("column") not in others], t_prof)))
    ids = runner.start_group(specs)
    if also:
        notes.append(f"{len(targets)} targets, one model each, trained one after another. "
                     "While predicting one, the other targets are left out of the inputs.")
    return dict(id=ids[0], group=ids, notes=notes)


@app.get("/api/runs")
def runs():
    return runner.list_runs()


@app.get("/api/runs/{run_id}")
def run(run_id: str):
    folder = runner.run_dir(run_id)
    spec = storage.read_json(folder / "spec.json")
    if spec is None:
        raise HTTPException(404, "run not found")
    return dict(spec=spec, status=runner.status(run_id), result=storage.read_json(folder / "result.json"))


@app.get("/api/runs/{run_id}/events")
async def run_events(run_id: str, request: Request, offset: int = 0):
    """Server-sent events: every progress line, then the final state.

    An event's id is the position just after it in the run's event log, so the stream can go on exactly after any
    event: a browser that reconnects on its own sends the last id it received (``Last-Event-ID``), and ``?offset=``
    takes the same number. With both, the later position counts: the browser repeats the link it was given."""
    if storage.read_json(runner.run_dir(run_id) / "spec.json") is None:
        raise HTTPException(404, "run not found")
    try:
        offset = max(offset, int(request.headers.get("last-event-id") or 0))
    except ValueError:  # not an id of this stream
        pass

    async def stream():
        pos = offset
        while True:
            events = runner.read_events_at(run_id, pos)
            for pos, e in events:
                yield f"id: {pos}\ndata: {json.dumps(e)}\n\n"
            if runner.status(run_id).get("state") in ("done", "failed", "cancelled") and not events:
                yield f"event: end\ndata: {json.dumps(runner.status(run_id))}\n\n"
                return
            await asyncio.sleep(0.5)
    return StreamingResponse(stream(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})


@app.post("/api/runs/{run_id}/cancel")
def cancel_run(run_id: str):
    if storage.read_json(runner.run_dir(run_id) / "spec.json") is None:
        raise HTTPException(404, "run not found")
    runner.cancel(run_id)
    return runner.status(run_id)


@app.post("/api/runs/{run_id}/pause")
def pause_run(run_id: str):
    try:
        return runner.pause(run_id)
    except ValueError as e:
        _err(e, 409)


@app.post("/api/runs/{run_id}/resume")
def resume_run(run_id: str):
    try:
        return runner.resume(run_id)
    except ValueError as e:
        _err(e, 409)


@app.post("/api/runs/{run_id}/restart")
def restart_run(run_id: str):
    """Start a stopped (or failed) run again from the beginning, with the same data, fixes and plans."""
    spec = storage.read_json(runner.run_dir(run_id) / "spec.json")
    if spec is None:
        raise HTTPException(404, "run not found")
    if runner.status(run_id).get("state") in ("queued", "running", "paused"):
        raise HTTPException(409, "The search is still going.")
    # everything runner.execute reads; without "task" a regression run came back as a classification
    keep = ("dataset_id", "dataset_name", "target", "task", "arms", "fixes", "other_targets", "test_size", "seed",
            "protocol", "n_jobs")
    specs = [storage.read_json(runner.run_dir(r) / "spec.json") for r in spec.get("group", [run_id])]  # a group: all of it
    specs = [{k: s[k] for k in keep if k in s} for s in specs]
    for s in specs:  # runs saved before the marks existed get them now (profiling.tag_fixes)
        if (storage.home() / "datasets" / storage.safe_id(s["dataset_id"]) / "data.parquet").exists():
            s["fixes"] = profiling.tag_fixes(s.get("fixes") or [], _profile(s["dataset_id"], s["target"], s.get("task")))
    ids = runner.start_group(specs)
    return dict(id=ids[0], group=ids)


@app.get("/api/runs/{run_id}/model/{arm}")
def download_model(run_id: str, arm: int):
    path = runner.run_dir(run_id) / f"model_{int(arm)}.joblib"
    if not path.exists():
        raise HTTPException(404, "model not found")
    return FileResponse(path, filename=runner.model_download_name(run_id, arm))  # the name the script loads


@app.get("/api/runs/{run_id}/script/{arm}", response_class=PlainTextResponse)
def script(run_id: str, arm: int):
    if storage.read_json(runner.run_dir(run_id) / "spec.json") is None:
        raise HTTPException(404, "run not found")
    return runner.predict_script(run_id, int(arm))


# ----------------------------------------------------------------------------- web UI
if (STATIC / "assets").exists():
    app.mount("/assets", StaticFiles(directory=STATIC / "assets"), name="assets")


def _static_file(path: str) -> Path | None:
    """A file inside STATIC, or None. Resolving first matters: on Windows ``STATIC / "C:/x"`` is ``C:/x``.
    Written as realpath and a prefix check, the form code scanners recognise as keeping a path inside a folder."""
    if not path:
        return None
    root = os.path.realpath(STATIC)
    try:
        target = os.path.realpath(os.path.join(root, path))
    except (OSError, ValueError):
        return None
    if not target.startswith(root + os.sep) or not os.path.isfile(target):
        return None
    return Path(target)


# ----------------------------------------------------------------------------- feedback
class RewriteIn(BaseModel):
    message: str


class FeedbackIn(BaseModel):
    message: str
    category: str = "other"
    rating: int | None = None
    anonymous: bool = False
    rewrite_id: str | None = None     # anonymous: the rewrite this message comes from (see feedback.anonymise)
    name: str | None = None
    email: str | None = None
    publish: bool = True
    website: str | None = None        # a field people never fill in


async def _feedback_service(method: str, path: str = "", body: dict | None = None, token: str | None = None):
    import httpx
    url = feedback.FEEDBACK_URL + path
    try:
        async with httpx.AsyncClient(timeout=30) as client:
            r = await client.request(method, url, json=body,
                                     headers={"x-admin-token": token} if token else None)
    except httpx.HTTPError as e:
        raise HTTPException(502, f"Couldn't reach the feedback service ({type(e).__name__}). Check the internet "
                                 "connection and try again; your message is kept in the form.") from e
    try:
        data = r.json()
    except ValueError:
        data = {"error": r.text[:300]}
    if r.status_code >= 400:
        raise HTTPException(r.status_code, data.get("error") or f"The feedback service answered {r.status_code}.")
    return data


@app.post("/api/feedback/rewrite")
async def feedback_rewrite(body: RewriteIn):
    """Anonymous feedback: the user's own AI rewrites the message; nothing is sent anywhere yet."""
    if not body.message.strip():
        raise HTTPException(400, "The message is empty.")
    try:
        return await asyncio.to_thread(feedback.anonymise, _provider(), body.message)
    except LLMError as e:
        _err(e, 502)


@app.post("/api/feedback")
async def feedback_send(body: FeedbackIn):
    if body.anonymous and not feedback.rewrite_known(body.rewrite_id):
        raise HTTPException(400, "Anonymous feedback is sent only after your AI has rewritten it. Prepare the "
                                 "anonymous version first.")
    out = await _feedback_service("POST", body=feedback.payload(body.model_dump()))
    if body.anonymous:
        feedback.forget_rewrite(body.rewrite_id)
    return out


@app.get("/api/feedback/published")
async def feedback_published():
    return await _feedback_service("GET")


@app.get("/api/feedback/admin")
async def feedback_admin_list(request: Request):
    return await _feedback_service("GET", "-admin", token=request.headers.get("x-admin-token"))


@app.post("/api/feedback/admin")
async def feedback_admin_set(request: Request):
    try:
        body = await request.json()
    except ValueError:
        raise HTTPException(400, "Send JSON.") from None
    return await _feedback_service("POST", "-admin", body, token=request.headers.get("x-admin-token"))


_NOT_ADMITTED_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>AutoML Studio</title>
<style>
  :root { color-scheme: light dark; }
  body { font: 16px/1.5 system-ui, -apple-system, sans-serif; margin: 0; min-height: 100vh;
         display: grid; place-items: center; padding: 24px; box-sizing: border-box; }
  main { max-width: 460px; padding: 28px 32px; border: 1px solid rgba(128,128,128,.35); border-radius: 12px; }
  h1 { font-size: 1.25rem; margin: 0 0 10px; }
  p { margin: 0 0 10px; opacity: .88; }
  p:last-child { margin-bottom: 0; }
</style>
</head>
<body>
<main>
  <h1>AutoML Studio is running</h1>
  <p>This browser has not been let in yet, so the studio will not hand out its page here.</p>
  <p>Open the launch link AutoML Studio printed when it started, or choose <strong>Open AutoML Studio</strong> from
     the tray icon's menu.</p>
</main>
</body>
</html>
"""


def _page_cookie_name(request: Request) -> str:
    """One cookie name per port: browsers share cookies across ports on the same host, so two running studios must
    not overwrite each other's cookie."""
    port = request.url.port or (443 if request.url.scheme == "https" else 80)
    return f"studio_page_{port}"


@app.get("/{path:path}", response_class=HTMLResponse)
def spa(path: str, request: Request):
    target = _static_file(path)
    if target is not None:
        return FileResponse(target)
    token = request.query_params.get("token")
    cookie_name = _page_cookie_name(request)
    code = request.query_params.get("open")
    if (token is not None and secrets.compare_digest(token, TOKEN)) or \
            (code is not None and _open_codes.pop(code, 0.0) > time.time()):  # pop: a code works once
        # Admit this browser with a port-scoped HttpOnly cookie and strip the token from the address bar.
        dest = "/" + path.lstrip("/")  # single leading slash: never a scheme-relative redirect
        rest = [(k, v) for k, v in request.query_params.multi_items() if k not in ("token", "open")]
        if rest:
            dest = f"{dest}?{urlencode(rest)}"
        response = RedirectResponse(dest, status_code=303, headers={"Cache-Control": "no-store"})
        response.set_cookie(cookie_name, PAGE_COOKIE, httponly=True, samesite="lax", path="/")
        return response
    cookie = request.cookies.get(cookie_name)
    if cookie is None or not secrets.compare_digest(cookie, PAGE_COOKIE):
        return HTMLResponse(_NOT_ADMITTED_HTML, status_code=403, headers={"Cache-Control": "no-store"})
    index = STATIC / "index.html"
    if not index.exists():
        return HTMLResponse("<p>The web UI is not built. Run <code>npm run build</code> in automl_studio/web.</p>",
                            headers={"Cache-Control": "no-store"})
    html = index.read_text(encoding="utf-8")
    # no-store: the page carries this process's token, and a copy from an earlier start would hold a dead one
    return HTMLResponse(html.replace("</head>", f'<meta name="studio-token" content="{TOKEN}"></head>', 1),
                        headers={"Cache-Control": "no-store"})
