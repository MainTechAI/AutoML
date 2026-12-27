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


_tightened_homes: set[Path] = set()


def home() -> Path:
    custom = os.environ.get("AUTOML_STUDIO_HOME")
    path = Path(custom) if custom is not None else Path.home() / ".automl_studio"
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    if custom is None and path not in _tightened_homes:
        # Tighten an existing default folder once per process; a folder chosen via AUTOML_STUDIO_HOME is left as set.
        _tightened_homes.add(path)
        try:
            os.chmod(path, 0o700)
        except OSError:
            pass
    for sub in ("datasets", "runs", "llm_log"):
        (path / sub).mkdir(parents=True, exist_ok=True)
    return path


def new_id(prefix: str) -> str:
    return f"{prefix}_{time.strftime('%Y%m%d-%H%M%S')}_{secrets.token_hex(3)}"


class InvalidId(ValueError):
    """An id from a request that is not a plain token (the API answers 400)."""


class UnknownDataset(KeyError):
    """No table with this id (the API answers 404)."""

    def __str__(self) -> str:
        return "dataset not found"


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


def write_json(path: Path, data, mode: int | None = None) -> None:
    # A unique temporary name per write: the run process and the server both write status.json.
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{secrets.token_hex(4)}.tmp")
    text = json.dumps(_finite(json.loads(json.dumps(data, default=str))), indent=1, allow_nan=False)
    try:
        if mode is not None:
            # Create with the requested permissions from the start so secrets are never readable by others even briefly.
            fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, mode)
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(text)
        else:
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
EXCEL_SUFFIXES = (".xlsx", ".xlsm", ".xls")
STACK_SHEETS = "__stack__"   # one table: sheets with the same columns, one under the other, plus a "sheet" column
EACH_SHEET = "__each__"      # one table per sheet


def is_excel(name: str) -> bool:
    return str(name).lower().endswith(EXCEL_SUFFIXES)


def _excel_tables(path: Path) -> dict[str, pd.DataFrame]:
    """Every sheet that holds a table (empty sheets and cover pages without data are skipped)."""
    sheets = pd.read_excel(path, sheet_name=None)
    out = {}
    for name, df in sheets.items():
        df = df.dropna(how="all").dropna(axis=1, how="all")
        if not df.empty and df.shape[1] >= 1:
            out[str(name)] = df.reset_index(drop=True)
    return out


def _column_key(df: pd.DataFrame) -> tuple:
    return tuple(sorted(str(c).strip().lower() for c in df.columns))


def excel_sheets(path: Path) -> dict:
    """What an Excel file holds: each table sheet's size and columns, and which sheets can be stacked."""
    tables = _excel_tables(path)
    groups: dict[tuple, list[str]] = {}
    for name, df in tables.items():
        key = _column_key(df)
        if len(set(key)) == len(key):  # "a" next to "A": no telling which column of another sheet goes where
            groups.setdefault(key, []).append(name)
    stack = max(groups.values(), key=len) if groups else []
    return dict(sheets=[dict(name=n, n_rows=int(len(df)), n_cols=int(df.shape[1]),
                             columns=[str(c) for c in df.columns[:12]]) for n, df in tables.items()],
                stackable=stack if len(stack) > 1 else [])


def read_excel(path: Path, sheet: str | None = None) -> list[tuple[str | None, pd.DataFrame]]:
    """[(sheet label, table)]: the first table sheet, a named sheet, all stackable sheets (STACK_SHEETS) or each
    sheet (EACH_SHEET)."""
    tables = _excel_tables(path)
    if not tables:
        raise ValueError("the workbook has no sheet with data")
    if sheet in (None, ""):
        name = next(iter(tables))
        return [(name if len(tables) > 1 else None, tables[name])]
    if sheet == EACH_SHEET:
        return list(tables.items())
    if sheet == STACK_SHEETS:
        names = excel_sheets(path)["stackable"]
        if not names:
            raise ValueError("no two sheets have the same columns, so they can't be stacked")
        first = tables[names[0]]
        order = {str(c).strip().lower(): c for c in first.columns}
        label, i = "sheet", 2
        while label in order:  # the sheets have a column of that name already: keep it
            label, i = f"sheet_{i}", i + 1
        parts = []
        for n in names:
            df = tables[n].rename(columns=lambda c: order[str(c).strip().lower()])[list(first.columns)]
            parts.append(df.assign(**{label: n}))
        return [("all sheets", pd.concat(parts, ignore_index=True))]
    if sheet not in tables:
        raise ValueError(f"no sheet named {sheet!r} with data; sheets: {', '.join(tables)}")
    return [(sheet, tables[sheet])]


def read_table(path: Path, original_name: str, sheet: str | None = None) -> pd.DataFrame:
    name = original_name.lower()
    if is_excel(name):
        if sheet == EACH_SHEET:
            raise ValueError("choose one sheet, or stack them")
        return read_excel(path, sheet)[0][1]
    if name.endswith(".parquet"):
        return pd.read_parquet(path)
    if name.endswith(".json"):
        return pd.read_json(path)
    # CSV/TSV/TXT: let the C parser handle the common case, sniff the separator otherwise
    with open(path, "rb") as f:
        head = f.read(65536).decode("utf-8", errors="replace")
    return pd.read_csv(path, sep=_separator(head), low_memory=False)


def _separator(head: str) -> str:
    """The column separator of a text table, from its first part. Quoted cells are left out, as a separator inside
    them separates nothing. The line with the column names decides, then the rest: with decimal commas, a file
    separated by semicolons can hold as many commas."""
    head = re.sub(r'"[^"]*"', "", head)
    names = next((line for line in head.splitlines() if line.strip()), "")
    return max([",", ";", "\t", "|"], key=lambda s: (names.count(s), head.count(s)))


def _text_cell(v):
    """A cell of a mixed column as text; missing stays missing. Lists and objects (JSON files) are text too."""
    if v is None or isinstance(v, str) or (pd.api.types.is_scalar(v) and pd.isna(v)):
        return v
    return str(v)


def _plain_dtypes(df: pd.DataFrame) -> pd.DataFrame:
    """Pandas' nullable numbers and columns typed by Arrow (Parquet files from NREL, for example) become ordinary NumPy columns: pandas doesn't
    implement every operation for them (``%`` on double[pyarrow] raises), and the rest of the app expects NumPy."""
    for c in df.columns:
        if isinstance(df[c].dtype, pd.ArrowDtype):
            df[c] = pd.Series(df[c].to_numpy(dtype=object, na_value=None), index=df.index).infer_objects()
        elif pd.api.types.is_extension_array_dtype(df[c].dtype) and df[c].dtype.kind in "iuf":
            # Int64, Float64, …: whole numbers stay whole unless some are missing
            df[c] = df[c].to_numpy(dtype=float, na_value=float("nan")) if df[c].isna().any() else \
                df[c].to_numpy(dtype=df[c].dtype.numpy_dtype)
    return df


def save_dataset(df: pd.DataFrame, name: str, source: dict | None = None) -> dict:
    df = df.copy()
    df.columns = [str(c).strip() or f"column_{i}" for i, c in enumerate(df.columns)]
    if df.columns.duplicated().any():
        cols: list[str] = []
        taken = set(df.columns)  # a new name must not be one the table already has: a, a, a_2
        for c in df.columns:
            name, n = c, 2
            if c in cols:
                while name in taken:
                    name, n = f"{c}_{n}", n + 1
                taken.add(name)
            cols.append(name)
        df.columns = cols
    df = _plain_dtypes(df)  # after the names: it takes columns one by one, by name
    for c in df.columns:  # parquet needs one type per column
        if df[c].dtype == object:
            df[c] = df[c].map(_text_cell)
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
        raise UnknownDataset(ds_id)
    return meta


def load_dataset(ds_id: str) -> pd.DataFrame:
    try:
        return pd.read_parquet(home() / "datasets" / safe_id(ds_id) / "data.parquet")
    except FileNotFoundError:
        raise UnknownDataset(ds_id) from None


def list_datasets() -> list[dict]:
    out = [read_json(p / "meta.json") for p in (home() / "datasets").iterdir() if (p / "meta.json").exists()]
    return sorted([m for m in out if m], key=lambda m: -m.get("created", 0))
