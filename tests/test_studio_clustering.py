"""Groups of similar rows on the Check step: found without the target, described afterwards."""
import io

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_blobs

from automl_studio.clustering import clusters


def _table(n=1200, seed=1):
    X, lab = make_blobs(n, n_features=4, centers=[[0, 0, 0, 0], [6, 6, 0, 0], [0, 6, 6, 6]], cluster_std=1.0,
                        random_state=seed)
    df = pd.DataFrame(X, columns=["income", "age", "visits", "spend"])
    df["plan"] = np.where(lab == 1, "gold", np.where(np.random.default_rng(seed).random(n) < 0.5, "basic", "plus"))
    df["customer_id"] = np.arange(100_000, 100_000 + n)              # an ID: skipped
    df["comment"] = [f"customer wrote a long note number {i} about the service" for i in range(n)]  # text: skipped
    df["churned"] = np.where(lab == 2, "yes", "no")                    # the target: never an input
    return df, lab


def test_finds_the_real_groups_and_skips_the_target_ids_and_text():
    df, lab = _table()
    r = clusters(df, "churned")
    assert r["k"] == 3 and r["chosen"] == "silhouette" and r["separation"] == "clear"
    assert "churned" not in r["columns"] and {"customer_id", "comment"} <= set(r["skipped"])
    assert set(r["columns"]) == {"income", "age", "visits", "spend", "plan"}
    assert sum(g["size"] for g in r["groups"]) == len(df)
    assert [g["size"] for g in r["groups"]] == sorted((g["size"] for g in r["groups"]), reverse=True)
    # the churners are one group: 100% "yes" there against a third overall
    yes = [next(o for o in g["outcomes"] if o["value"] == "yes") for g in r["groups"]]
    assert max(o["share"] for o in yes) == 1.0 and sorted(o["share"] for o in yes)[:2] == [0.0, 0.0]
    assert all(abs(o["overall"] - (lab == 2).mean()) < 1e-9 for o in yes)
    # every group says what sets it apart, in words
    assert all(g["traits"] and all("“" in t["text"] for t in g["traits"]) for g in r["groups"])
    gold = [g for g in r["groups"] if any(t["column"] == "plan" and "gold" in t["text"] for t in g["traits"])]
    assert gold, "the gold plan should describe the group it defines"
    assert len(r["points"]) == len(df) and {p["c"] for p in r["points"]} == {0, 1, 2}


def test_chosen_number_of_groups_and_left_out_columns():
    df, _ = _table()
    r = clusters(df, "churned", k=5, exclude=["plan", "spend"])
    assert r["k"] == 5 and r["chosen"] == "you" and len(r["groups"]) == 5
    assert "plan" not in r["columns"] and "spend" not in r["columns"]
    assert [s["k"] for s in r["scores"]] == [5]


def test_large_tables_are_sampled_and_the_map_is_capped():
    df, _ = _table(n=8000)
    r = clusters(df, "churned")
    assert r["rows"] == 5000 and r["total_rows"] == 8000 and len(r["points"]) == 1500


def test_nothing_to_group_on_is_a_clear_error():
    df = pd.DataFrame({"id": range(300), "y": ["a", "b"] * 150})
    with pytest.raises(ValueError, match="No columns to group on"):
        clusters(df, "y")


def test_endpoint_caches_and_reports_errors(tmp_path, monkeypatch):
    pytest.importorskip("fastapi")
    monkeypatch.setenv("AUTOML_STUDIO_HOME", str(tmp_path / "studio"))
    from fastapi.testclient import TestClient
    from automl_studio import server
    client, h = TestClient(server.app), {"x-studio-token": server.TOKEN}
    df, _ = _table(n=400)
    buf = io.BytesIO(df.to_csv(index=False).encode())
    ds = client.post("/api/datasets", files={"file": ("t.csv", buf, "text/csv")}, headers=h).json()
    r = client.get(f"/api/datasets/{ds['id']}/clusters", params={"target": "churned", "exclude": ["plan"]}, headers=h)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["k"] == 3 and "plan" not in body["columns"] and body["target"] == "churned"
    assert client.get(f"/api/datasets/{ds['id']}/clusters", params={"target": "nope"}, headers=h).status_code == 404
    assert client.get(f"/api/datasets/{ds['id']}/clusters", params={"target": "churned", "k": 12}, headers=h).status_code == 422


def test_a_numeric_target_is_described_by_its_average_per_group():
    df, lab = _table()
    df["spend_next_year"] = np.where(lab == 1, 900.0, 100.0) + np.random.default_rng(0).normal(0, 10, len(df))
    r = clusters(df.drop(columns=["churned"]), "spend_next_year", task="regression")
    assert "spend_next_year" not in r["columns"]
    nums = [g["target_numbers"] for g in r["groups"]]
    assert all("outcomes" not in g for g in r["groups"])
    assert max(n["mean"] for n in nums) > 850 and min(n["mean"] for n in nums) < 150
    assert len({round(n["overall_mean"], 6) for n in nums}) == 1
