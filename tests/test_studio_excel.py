"""Excel workbooks with several sheets: pick one, stack sheets with the same columns, or import each."""
import io

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("openpyxl")
from fastapi.testclient import TestClient  # noqa: E402

from automl_studio import storage  # noqa: E402


@pytest.fixture(autouse=True)
def studio_home(tmp_path, monkeypatch):
    monkeypatch.setenv("AUTOML_STUDIO_HOME", str(tmp_path / "studio"))


def workbook() -> bytes:
    rng = np.random.RandomState(0)
    jan = pd.DataFrame(dict(customer=range(30), spend=rng.rand(30).round(2), churned=rng.choice(["yes", "no"], 30)))
    feb = pd.DataFrame(dict(Spend=rng.rand(20).round(2), customer=range(30, 50), churned=rng.choice(["yes", "no"], 20)))
    regions = pd.DataFrame(dict(region=["north", "south"], manager=["A", "B"], target=[1.0, 2.0]))
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as xw:
        pd.DataFrame().to_excel(xw, sheet_name="Cover", index=False)  # an empty cover page
        jan.to_excel(xw, sheet_name="January", index=False)
        feb.to_excel(xw, sheet_name="February", index=False)       # same columns, other order and case
        regions.to_excel(xw, sheet_name="Regions", index=False)
    return buf.getvalue()


def test_reading_sheets(tmp_path):
    path = tmp_path / "book.xlsx"
    path.write_bytes(workbook())
    info = storage.excel_sheets(path)
    assert [s["name"] for s in info["sheets"]] == ["January", "February", "Regions"]  # the empty cover is skipped
    assert info["stackable"] == ["January", "February"]
    assert storage.read_table(path, "book.xlsx").shape == (30, 3)  # first sheet with data, not the cover
    (label, stacked), = storage.read_excel(path, storage.STACK_SHEETS)
    assert stacked.shape == (50, 4) and list(stacked.columns) == ["customer", "spend", "churned", "sheet"]
    assert stacked["sheet"].value_counts().to_dict() == {"January": 30, "February": 20}
    assert len(storage.read_excel(path, storage.EACH_SHEET)) == 3
    with pytest.raises(ValueError):
        storage.read_excel(path, "Nope")


def test_upload_asks_for_a_sheet_then_imports_the_choice():
    from automl_studio import server
    client = TestClient(server.app)
    h = {"x-studio-token": server.TOKEN}
    files = {"file": ("sales.xlsx", workbook(), "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")}
    r = client.post("/api/datasets", headers=h, files=files).json()
    assert r["needs_sheet"] and len(r["sheets"]) == 3 and r["stackable"] == ["January", "February"]
    stacked = client.post(f"/api/uploads/{r['upload_id']}/import", headers=h, json=dict(sheet="__stack__")).json()
    assert stacked["datasets"][0]["n_rows"] == 50 and "sheet" in stacked["datasets"][0]["columns"]
    each = client.post(f"/api/uploads/{r['upload_id']}/import", headers=h, json=dict(sheet="__each__")).json()
    assert [d["name"] for d in each["datasets"]] == ["sales.xlsx · January", "sales.xlsx · February", "sales.xlsx · Regions"]
    one = client.post("/api/datasets", headers=h, files=files, data=dict(sheet="Regions")).json()
    assert one["n_rows"] == 2 and one["source"]["sheet"] == "Regions"
    assert client.post("/api/uploads/upload_missing/import", headers=h, json=dict(sheet="x")).status_code == 404


def test_single_sheet_workbook_imports_directly():
    from automl_studio import server
    client = TestClient(server.app)
    h = {"x-studio-token": server.TOKEN}
    buf = io.BytesIO()
    pd.DataFrame(dict(a=[1, 2, 3], b=["x", "y", "z"])).to_excel(buf, index=False)
    r = client.post("/api/datasets", headers=h, files={"file": ("one.xlsx", buf.getvalue(), "application/octet-stream")}).json()
    assert r["n_rows"] == 3 and "needs_sheet" not in r
