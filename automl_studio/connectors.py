"""Data connectors: bring a table into the studio from somewhere other than a local file.

Each connector declares the fields its form needs, can optionally list tables, and reads a DataFrame.
Credentials are used for the import only: they are not stored, logged, or written to the dataset's metadata
(the recorded source has passwords removed). Add a connector by subclassing ``Connector`` and registering it.

Shipped: a link to a file, Google Sheets shared by link, SQL databases (SQLAlchemy, read-only queries),
and cloud object storage (S3 / GCS / Azure via fsspec).
"""
from __future__ import annotations

import importlib.util
import re
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import pandas as pd

from .storage import STACK_SHEETS, read_table

MAX_BYTES = 500 * 1024 * 1024
DEFAULT_ROW_LIMIT = 1_000_000


class ConnectorError(ValueError):
    """Shown to the user as is: say what went wrong and how to fix it."""


@dataclass
class Field:
    name: str
    label: str
    kind: str = "text"            # text | password | textarea | number
    placeholder: str = ""
    help: str = ""
    required: bool = True


@dataclass
class Connector:
    name: str = ""
    title: str = ""
    description: str = ""
    fields: list[Field] = field(default_factory=list)
    requires: list[str] = field(default_factory=list)   # importable modules
    install: str = ""
    lists_tables: bool = False

    def available(self) -> bool:
        return all(importlib.util.find_spec(m) is not None for m in self.requires)

    def describe(self) -> dict:
        return dict(asdict(self), available=self.available())

    def tables(self, cfg: dict) -> list[str]:
        return []

    def read(self, cfg: dict, table: str | None, limit: int) -> pd.DataFrame:
        raise NotImplementedError

    def source(self, cfg: dict, table: str | None) -> dict:
        """What is recorded with the dataset: enough to know where it came from, never a secret."""
        return dict(connector=self.name, table=table)


def _download(url: str, suffix_hint: str = "") -> tuple[Path, str]:
    import httpx
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https"):
        raise ConnectorError("Use an http:// or https:// link.")
    name = Path(parsed.path).name or "download"
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=Path(name).suffix or suffix_hint)
    size = 0
    try:
        with httpx.stream("GET", url, follow_redirects=True, timeout=60) as r:
            if r.status_code == 401 or r.status_code == 403:
                raise ConnectorError("The link needs a sign-in. Share it publicly or download the file instead.")
            r.raise_for_status()
            for chunk in r.iter_bytes(1 << 20):
                size += len(chunk)
                if size > MAX_BYTES:
                    raise ConnectorError("Files over 500 MB are not supported yet.")
                tmp.write(chunk)
            ctype = r.headers.get("content-type", "")
    except httpx.HTTPError as e:
        raise ConnectorError(f"Could not download the file: {e}") from e
    finally:
        tmp.close()
    if not Path(name).suffix:
        name += suffix_hint or {"text/csv": ".csv", "application/json": ".json"}.get(ctype.split(";")[0], ".csv")
    return Path(tmp.name), name


class UrlConnector(Connector):
    def __init__(self):
        super().__init__("url", "Link to a file", "A CSV, Excel, Parquet or JSON file on the web.",
                         [Field("url", "File link", placeholder="https://example.com/data.csv"),
                          Field("sheet", "Sheet (Excel files)", required=False, placeholder="First sheet with data",
                                help="A sheet name, or * to stack sheets that have the same columns.")])

    def read(self, cfg, table, limit):
        path, name = _download(cfg.get("url", "").strip())
        try:
            return read_table(path, name, _sheet(cfg)).head(limit)
        except Exception as e:  # noqa: BLE001
            raise ConnectorError(f"Downloaded, but could not read it as a table: {e}") from e
        finally:
            path.unlink(missing_ok=True)

    def source(self, cfg, table):
        return dict(connector=self.name, url=public_url(cfg.get("url", "")))


def public_url(url: str) -> str:
    """The URL without credentials, query or fragment (they often carry tokens), for metadata shown in the UI."""
    u = urlparse(url)
    host = u.hostname or ""
    if ":" in host:  # IPv6 literal
        host = f"[{host}]"
    try:
        port = f":{u.port}" if u.port else ""
    except ValueError:  # not a number
        port = ""
    return f"{u.scheme}://{host}{port}{u.path}"


def _sheet(cfg: dict) -> str | None:
    s = str(cfg.get("sheet") or "").strip()
    return STACK_SHEETS if s == "*" else (s or None)


def sheets_csv_url(link: str) -> str:
    """Turn a Google Sheets share link into its CSV export link (keeps the selected tab)."""
    m = re.search(r"docs\.google\.com/spreadsheets/d/([A-Za-z0-9_-]+)", link or "")
    if not m:
        raise ConnectorError("Paste the link of a Google Sheet (docs.google.com/spreadsheets/d/…).")
    u = urlparse(link)
    gid = (parse_qs(u.query).get("gid") or parse_qs(u.fragment).get("gid") or ["0"])[0]
    return f"https://docs.google.com/spreadsheets/d/{m.group(1)}/export?format=csv&gid={gid}"


class SheetsConnector(Connector):
    def __init__(self):
        super().__init__("google_sheets", "Google Sheets", "A sheet shared as “Anyone with the link can view”.",
                         [Field("url", "Sheet link", placeholder="https://docs.google.com/spreadsheets/d/…",
                                help="Open the tab you want, then copy the link from the address bar.")])

    def read(self, cfg, table, limit):
        path, _ = _download(sheets_csv_url(cfg.get("url", "")), ".csv")
        try:
            head = path.read_bytes()[:200].lower()
            if b"<html" in head or b"<!doctype" in head:
                raise ConnectorError("Google asked for a sign-in. Set sharing to “Anyone with the link can view”.")
            return pd.read_csv(path, low_memory=False).head(limit)
        finally:
            path.unlink(missing_ok=True)

    def source(self, cfg, table):
        return dict(connector=self.name, url=sheets_csv_url(cfg.get("url", "")).split("/export")[0])


READ_ONLY = re.compile(r"^\s*(select|with)\b", re.IGNORECASE)
FORBIDDEN = re.compile(r"\b(insert|update|delete|merge|drop|alter|create|truncate|grant|revoke|attach|copy|"
                       r"call|exec|execute|vacuum|pragma)\b", re.IGNORECASE)


def check_query(sql: str) -> str:
    """Allow one read-only SELECT/WITH statement. A database-side read-only setting is still applied."""
    sql = (sql or "").strip().rstrip(";").strip()
    no_strings = re.sub(r"'(?:[^']|'')*'", "''", sql)
    if not READ_ONLY.match(no_strings) or ";" in no_strings or FORBIDDEN.search(no_strings):
        raise ConnectorError("Only a single SELECT query is allowed (no changes to the database).")
    return sql


class SqlConnector(Connector):
    def __init__(self):
        super().__init__(
            "sql", "Database", "PostgreSQL, MySQL, SQL Server, SQLite and others, through SQLAlchemy.",
            [Field("url", "Connection URL", "password", "postgresql://user:password@host:5432/dbname",
                   help="Used for this import only; not saved."),
             Field("query", "Query (optional)", "textarea", "SELECT * FROM customers WHERE signup_date > '2024-01-01'",
                   help="Leave empty to pick a table. Read-only: only one SELECT is allowed.", required=False)],
            requires=["sqlalchemy"], install="pip install sqlalchemy (and the driver, e.g. psycopg or pymysql)",
            lists_tables=True)

    def _engine(self, cfg):
        from sqlalchemy import create_engine
        from sqlalchemy.engine import make_url
        try:
            url = make_url(cfg.get("url", "").strip())
        except Exception as e:  # noqa: BLE001
            raise ConnectorError("That is not a valid connection URL.") from e
        if url.get_backend_name() == "sqlite" and url.database and url.database != ":memory:":
            # open SQLite files read-only
            url = url.set(database=f"file:{url.database}?mode=ro", query={"uri": "true"})
        try:
            return create_engine(url, pool_pre_ping=True)
        except Exception as e:  # noqa: BLE001
            raise ConnectorError(f"Could not create the connection: {e}") from e

    def tables(self, cfg):
        from sqlalchemy import inspect
        try:
            insp = inspect(self._engine(cfg))
            return sorted(insp.get_table_names() + insp.get_view_names())
        except ConnectorError:
            raise
        except Exception as e:  # noqa: BLE001
            raise ConnectorError(f"Could not connect: {str(e).splitlines()[0][:300]}") from e

    def read(self, cfg, table, limit):
        from sqlalchemy import text
        engine = self._engine(cfg)
        query = (cfg.get("query") or "").strip()
        try:
            with engine.connect() as conn:
                if engine.dialect.name == "postgresql":
                    conn.execute(text("SET TRANSACTION READ ONLY"))
                if query:
                    stmt = text(check_query(query))
                elif table:
                    q = engine.dialect.identifier_preparer.quote
                    schema, _, name = table.rpartition(".")
                    stmt = text(f"SELECT * FROM {q(schema) + '.' if schema else ''}{q(name)}")
                else:
                    raise ConnectorError("Choose a table or write a query.")
                result = conn.execution_options(stream_results=True).execute(stmt)
                rows = result.fetchmany(limit)
                return pd.DataFrame(rows, columns=list(result.keys()))
        except ConnectorError:
            raise
        except Exception as e:  # noqa: BLE001
            raise ConnectorError(f"The database returned an error: {str(e).splitlines()[0][:300]}") from e

    def source(self, cfg, table):
        from sqlalchemy.engine import make_url
        try:
            url = make_url(cfg.get("url", "")).render_as_string(hide_password=True)
        except Exception:  # noqa: BLE001
            url = "(invalid)"
        return dict(connector=self.name, url=url, table=table, query=(cfg.get("query") or None))


class ObjectStoreConnector(Connector):
    def __init__(self):
        super().__init__(
            "object_store", "Cloud storage", "A file in Amazon S3, Google Cloud Storage or Azure Blob Storage.",
            [Field("path", "File path", placeholder="s3://bucket/folder/data.parquet",
                   help="s3://, gs:// or az:// paths. Credentials come from your environment unless given below."),
             Field("key", "Access key (optional)", required=False),
             Field("secret", "Secret (optional)", "password", required=False),
             Field("sheet", "Sheet (Excel files)", required=False, placeholder="First sheet with data",
                   help="A sheet name, or * to stack sheets that have the same columns.")],
            requires=["fsspec"], install="pip install fsspec s3fs (or gcsfs / adlfs)")

    def read(self, cfg, table, limit):
        import fsspec
        path = cfg.get("path", "").strip()
        proto = path.split("://", 1)[0] if "://" in path else ""
        if proto not in ("s3", "gs", "gcs", "az", "abfs"):
            raise ConnectorError("Use an s3://, gs:// or az:// path.")
        opts = {}
        if cfg.get("key") and cfg.get("secret"):
            opts = dict(key=cfg["key"], secret=cfg["secret"]) if proto == "s3" else \
                dict(account_name=cfg["key"], account_key=cfg["secret"]) if proto in ("az", "abfs") else {}
        suffix = Path(path).suffix or ".csv"
        try:
            with fsspec.open(path, "rb", **opts) as f, tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                size = 0
                while chunk := f.read(1 << 20):
                    size += len(chunk)
                    if size > MAX_BYTES:
                        raise ConnectorError("Files over 500 MB are not supported yet.")
                    tmp.write(chunk)
        except ConnectorError:
            raise
        except ImportError as e:
            raise ConnectorError(f"Install the driver for {proto}://: {e}") from e
        except Exception as e:  # noqa: BLE001
            raise ConnectorError(f"Could not read {path}: {str(e).splitlines()[0][:300]}") from e
        try:
            return read_table(Path(tmp.name), Path(path).name, _sheet(cfg)).head(limit)
        finally:
            Path(tmp.name).unlink(missing_ok=True)

    def source(self, cfg, table):
        path = cfg.get("path") or ""
        return dict(connector=self.name, path=public_url(path) if "://" in path else path)


CONNECTORS: dict[str, Connector] = {c.name: c for c in (UrlConnector(), SheetsConnector(), SqlConnector(),
                                                         ObjectStoreConnector())}


def get(name: str) -> Connector:
    if name not in CONNECTORS:
        raise ConnectorError(f"Unknown connector {name!r}")
    c = CONNECTORS[name]
    if not c.available():
        raise ConnectorError(f"{c.title} needs extra packages: {c.install}")
    return c
