"""Where the studio keeps datasets, runs and settings (``AUTOML_STUDIO_HOME``, default ``~/.automl_studio``)."""
from __future__ import annotations

import json
import math
import os
import re
import secrets
import time
from pathlib import Path

import pandas as pd


def home() -> Path:
    path = Path(os.environ.get("AUTOML_STUDIO_HOME", Path.home() / ".automl_studio"))
    for sub in ("datasets", "runs", "llm_log"):
        (path / sub).mkdir(parents=True, exist_ok=True)
    return path


def new_id(prefix: str) -> str:
    return f"{prefix}_{time.strftime('%Y%m%d-%H%M%S')}_{secrets.token_hex(3)}"


class InvalidId(ValueError):
    """An id from a request that is not a plain token (the API answers 400)."""


def safe_id(value: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9_\-]{1,80}", value or ""):
        raise InvalidId("invalid id")
    return value


def _finite(obj):
    """NaN and infinity become None: browsers' JSON.parse and FastAPI's strict encoder reject them."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _finite(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_finite(v) for v in obj]
    return obj


def write_json(path: Path, data) -> None:
    # A unique temporary name per write: the run process and the server both write status.json.
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{secrets.token_hex(4)}.tmp")
    text = json.dumps(_finite(json.loads(json.dumps(data, default=str))), indent=1, allow_nan=False)
    try:
        tmp.write_text(text, encoding="utf-8")
        for attempt in range(5):
            try:
                os.replace(tmp, path)
                return
            except PermissionError:  # Windows: the target is open in another process for a moment
                if attempt == 4:
                    raise
                time.sleep(0.05 * (attempt + 1))
    finally:
        tmp.unlink(missing_ok=True)


def read_json(path: Path, default=None):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


# ----------------------------------------------------------------------------- datasets
def read_table(path: Path, original_name: str) -> pd.DataFrame:
    name = original_name.lower()
    if name.endswith((".xlsx", ".xlsm", ".xls")):
        return pd.read_excel(path)
    if name.endswith(".parquet"):
        return pd.read_parquet(path)
    if name.endswith(".json"):
        return pd.read_json(path)
    # CSV/TSV/TXT: let the C parser handle the common case, sniff the separator otherwise
    head = path.read_bytes()[:65536].decode("utf-8", errors="replace")
    sep = max([",", ";", "\t", "|"], key=head.count)
    return pd.read_csv(path, sep=sep, low_memory=False)


def save_dataset(df: pd.DataFrame, name: str, source: dict | None = None) -> dict:
    df = df.copy()
    df.columns = [str(c).strip() or f"column_{i}" for i, c in enumerate(df.columns)]
    if df.columns.duplicated().any():
        seen: dict[str, int] = {}
        cols = []
        for c in df.columns:
            seen[c] = seen.get(c, 0) + 1
            cols.append(c if seen[c] == 1 else f"{c}_{seen[c]}")
        df.columns = cols
    for c in df.columns:  # parquet needs one type per column
        if df[c].dtype == object:
            df[c] = df[c].map(lambda v: v if v is None or isinstance(v, str) or pd.isna(v) else str(v))
    ds_id = new_id("ds")
    folder = home() / "datasets" / ds_id
    folder.mkdir(parents=True)
    df.to_parquet(folder / "data.parquet", index=False)
    meta = dict(id=ds_id, name=name, n_rows=int(len(df)), n_cols=int(df.shape[1]), columns=list(df.columns),
                created=time.time(), source=source or dict(connector="file"))
    write_json(folder / "meta.json", meta)
    return meta


def dataset_meta(ds_id: str) -> dict:
    meta = read_json(home() / "datasets" / safe_id(ds_id) / "meta.json")
    if meta is None:
        raise KeyError(ds_id)
    return meta


def load_dataset(ds_id: str) -> pd.DataFrame:
    return pd.read_parquet(home() / "datasets" / safe_id(ds_id) / "data.parquet")


def list_datasets() -> list[dict]:
    out = [read_json(p / "meta.json") for p in (home() / "datasets").iterdir() if (p / "meta.json").exists()]
    return sorted([m for m in out if m], key=lambda m: -m.get("created", 0))
