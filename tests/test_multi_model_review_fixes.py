"""Regression tests for the issues confirmed in the review by several models on v2.8.0 (one test per issue)."""
import json
import threading
import time
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from automl_v2 import AutoMLClassifier, score_proba

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from automl_studio import (clustering, literature, llm, presets, profiling, runner, settings, storage,  # noqa: E402
                           text_categories)


@pytest.fixture(autouse=True)
def studio_home(tmp_path, monkeypatch):
    monkeypatch.setenv("AUTOML_STUDIO_HOME", str(tmp_path / "studio"))
    yield tmp_path / "studio"


def _client():
    from automl_studio import server
    return TestClient(server.app, raise_server_exceptions=False, headers={"x-studio-token": server.TOKEN})


def _table(n=120, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame(dict(a=rng.random(n), b=rng.random(n))), rng


# ----------------------------------------------------------------------------- engine
def test_nan_probabilities_have_no_score():
    for metric in ("accuracy", "f1_macro", "roc_auc", "log_loss"):
        with pytest.raises(ValueError):
            score_proba(metric, np.array([0, 1, 0]), np.full((3, 2), np.nan))


@pytest.mark.parametrize("kwargs, y, message", [
    (dict(metric="f1"), np.arange(60) % 3, "f1_macro"),
    (dict(), np.zeros(60), "two different classes"),
    (dict(), np.r_[np.zeros(30), np.ones(29), np.nan], "missing values"),
    (dict(max_model_bytes=0), np.arange(60) % 2, "max_model_bytes"),
    (dict(max_predict_ms=-1), np.arange(60) % 2, "max_predict_ms"),
])
def test_impossible_searches_are_refused_before_the_budget_is_spent(kwargs, y, message):
    start = time.perf_counter()
    with pytest.raises(ValueError, match=message):
        AutoMLClassifier(time_budget=60, models=["logreg"], **kwargs).fit(pd.DataFrame(dict(a=np.arange(60.))), y)
    assert time.perf_counter() - start < 20


def test_smote_works_with_missing_values_and_rare_classes():
    from automl_v2.preprocessing import make_sampler
    X, rng = _table()
    X = X.to_numpy(copy=True)
    X[::7, 0] = np.nan
    for rare in (30, 3, 1):  # enough rows for five neighbours, fewer, none
        y = np.r_[np.ones(rare, int), np.zeros(120 - rare, int)]
        out, yy = make_sampler("smote", 0).fit_resample(X, y)
        assert (np.bincount(yy) == 120 - rare).all()
        np.testing.assert_array_equal(out[:120], X)  # the real rows are unchanged, missing values included
    X, _ = _table()
    X.loc[::7, "a"] = np.nan
    y = (np.arange(120) % 5 == 0).astype(int)
    assert AutoMLClassifier(time_budget=6, models=["hist_gb"], imbalance="smote").fit(X, y).records_


def test_numeric_categories_and_booleans_in_one_hot_models():
    X, rng = _table()
    X["flag"] = X["a"] > 0.5
    X["code"] = pd.Series(rng.integers(0, 4, 120)).astype("category")
    X["code_missing"] = X["code"].where(X["b"] > 0.2)
    m = AutoMLClassifier(time_budget=6, models=["logreg"]).fit(X, X["flag"].astype(int))
    assert (m.predict(X) == X["flag"]).mean() > 0.9
    new = X.head(5).astype(dict(code="float64"))  # one missing value makes a column of whole numbers floats
    np.testing.assert_allclose(m.predict_proba(new), m.predict_proba(X.head(5)))


def test_a_text_column_named_twice_is_one_column():
    X = pd.DataFrame(dict(a=np.arange(80.), t=[f"word{i % 5} foo bar{i}" for i in range(80)]))
    m = AutoMLClassifier(time_budget=6, models=["logreg"], text_features=["t", "t", 1]).fit(X, np.arange(80) % 2)
    assert m.text_columns_ == ["t"]


def test_one_embedder_per_spec_and_no_broken_one_stays(monkeypatch):
    from automl_v2 import text
    monkeypatch.setattr(text, "_EMBEDDERS", {})
    init = text.FastEmbedEmbedder.__init__

    def slow(self, spec):
        time.sleep(0.02)
        init(self, spec)
    monkeypatch.setattr(text.FastEmbedEmbedder, "__init__", slow)
    got = []
    threads = [threading.Thread(target=lambda: got.append(text.make_embedder("fastembed:x"))) for _ in range(6)]
    [t.start() for t in threads], [t.join() for t in threads]
    assert len(got) == 6 and len({id(e) for e in got}) == 1
    for _ in range(2):  # the second call got the half-made embedder of the first
        with pytest.raises(ValueError):
            text.make_embedder("openai-compatible:http://localhost:1")


# ----------------------------------------------------------------------------- run statistics
def test_an_undefined_score_is_never_a_significant_difference():
    proba = np.column_stack([np.linspace(0, 1, 40)] * 2)
    arm = dict(_proba=proba, _thr=None, metrics=dict(roc_auc=None))
    row, = runner._compare([arm, dict(arm)], np.zeros(40, int), "roc_auc", np.random.default_rng(0))
    assert not row["significant"] and row["p_value"] == 1.0 and row["ci"] is None and row["difference"] is None
    assert runner._boot_ci(lambda idx: float("nan"), 40, np.random.default_rng(0)) == (None, None)


def test_one_surviving_split_has_no_interval():
    plans = [dict(title="A"), dict(title="B")]
    arms, _, _ = runner.summarise_experiment(plans, [[0.8, None, None], [0.7, 0.6, 0.65]], [0.5] * 3, "roc_auc", 80, 20)
    assert arms[0]["mean"] == 0.8 and arms[0]["ci"] == [None, None]
    assert arms[1]["ci"][0] < arms[1]["mean"] < arms[1]["ci"][1]


def _run(tmp_path, df, target, arms, **spec):
    ds = storage.save_dataset(df, "t")
    folder = storage.home() / "runs" / "run_x"
    folder.mkdir(parents=True)
    storage.write_json(folder / "spec.json", dict(id="run_x", created=time.time(), dataset_id=ds["id"], target=target,
                                                  arms=arms, n_jobs=1, **spec))
    runner.execute(str(folder), str(storage.home()))
    status = storage.read_json(folder / "status.json")
    assert status["state"] == "done", status.get("error")
    return storage.read_json(folder / "result.json")


def test_plans_with_different_metrics_on_several_classes(tmp_path):
    X, rng = _table(150)
    X["y"] = np.array(["u", "v", "w"])[(X["a"] * 3).astype(int)]
    arm = dict(title="p", time_budget=4, models=["logreg"])
    res = _run(tmp_path, X, "y", [dict(arm, metric="mcc"), dict(arm, metric="accuracy")])
    assert all(a["metrics"]["mcc"] is not None for a in res["arms"]) and len(res["comparisons"]) == 1


# ----------------------------------------------------------------------------- tables
def test_date_parts_never_replace_a_column(tmp_path):
    n = 80
    df = pd.DataFrame(dict(sale=pd.date_range("2020-01-01", periods=n, freq="25D").astype(str),
                           sale_year=np.where(np.arange(n) % 2, "x", "z"), other=np.arange(n)))
    fix = dict(action="convert_datetime", column="sale")
    out, _ = profiling.apply_fixes(df, "sale_year", [fix])
    assert out["sale_year"].tolist() == df["sale_year"].tolist()
    assert out["sale_year_2"].iloc[0] == 2020

    res = _run(tmp_path, df, "sale_year", [dict(title="p", time_budget=3, models=["logreg"], metric="accuracy")],
               fixes=[fix])
    assert "sale_year_2" in res["features"] and "sale_year" not in res["features"]
    script = runner.predict_script("run_x", 0)  # new rows, without the target, get the names of the training
    code = script[:script.index("model = joblib.load")]
    ns: dict = {}
    exec(compile(code, "predict", "exec"), ns)
    assert set(res["features"]) <= set(ns["transform"](df.drop(columns="sale_year")).columns)


def test_a_marked_date_column_owns_its_renamed_parts():
    df = pd.DataFrame(dict(d=["2020-01-01", "2021-02-03", "2022-03-04"], d_year=[7, 8, 9], y=[0, 1, 0]))
    fixes = [dict(action="drop_column", column="d", check="target_leak"), dict(action="convert_datetime", column="d")]
    if not profiling.marked_fixes(fixes, df, "y"):
        fixes[0]["check"] = sorted(profiling.TARGET_CHECKS)[0]
    owned = profiling.owned_columns(df, "y", "classification", fixes, "d")
    assert "d_year_2" in owned and "d_year" not in owned


def test_duplicate_column_names_never_collide():
    meta = storage.save_dataset(pd.DataFrame([[1, 2, 3, 4]], columns=["a", "a", "a_2", "a"]), "t")
    assert len(set(meta["columns"])) == 4 and meta["columns"][0] == "a" and meta["columns"][2] == "a_2"
    assert storage.load_dataset(meta["id"]).iloc[0].tolist() == [1, 2, 3, 4]


@pytest.mark.parametrize("text, columns", [
    ('id,notes\n1,"a;b;c;d"\n2,"e;f;g;h"\n', ["id", "notes"]),
    ("id;price;tax\n1;1,5;0,5\n2;2,5;0,7\n", ["id", "price", "tax"]),
    ("id\tname\n1\tx, y, z\n", ["id", "name"]),
    ('"last, first";age\n"Doe, J";3\n', ["last, first", "age"]),
])
def test_separator_ignores_quoted_cells_and_decimal_commas(tmp_path, text, columns):
    path = tmp_path / "t.csv"
    path.write_text(text, encoding="utf-8")
    assert list(storage.read_table(path, "t.csv").columns) == columns


def test_json_tables_with_lists_import():
    meta = storage.save_dataset(pd.DataFrame(dict(tags=[["a", "b"], [], None], o=[{"k": 1}, None, "x"])), "t")
    df = storage.load_dataset(meta["id"])
    assert df["tags"][0] == "['a', 'b']" and pd.isna(df["tags"][2]) and pd.isna(df["o"][1])


def test_clusters_with_infinite_values():
    X, _ = _table(60)
    X.loc[3, "a"] = np.inf
    assert clustering.clusters(X)["k"] >= 2


# ----------------------------------------------------------------------------- API
def test_unknown_tables_columns_and_runs_are_404():
    c = _client()
    X, _ = _table(60)
    ds = storage.save_dataset(X.assign(t="x"), "t")["id"]
    for url, body in (("/api/runs", dict(dataset_id="ds_no", target="y", arms=[{}])),
                      ("/api/assistant/review", dict(dataset_id="ds_no", target="y")),
                      ("/api/assistant/plan", dict(dataset_id="ds_no", target="y")),
                      ("/api/assistant/review", dict(dataset_id=ds, target="no")),
                      ("/api/text-categories/sample", dict(dataset_id="ds_no", column="t")),
                      ("/api/runs/run_no/cancel", None)):
        assert c.post(url, json=body).status_code == 404, url
    assert c.get("/api/datasets/ds_no/profile").status_code == 404


def test_cancelling_a_finished_run_keeps_its_results():
    folder = storage.home() / "runs" / "run_done"
    folder.mkdir(parents=True)
    storage.write_json(folder / "spec.json", dict(id="run_done", created=1.0))
    storage.write_json(folder / "status.json", dict(state="done"))
    assert _client().post("/api/runs/run_done/cancel").json()["state"] == "done"


# ----------------------------------------------------------------------------- settings and privacy
def test_saving_models_does_not_change_the_defaults():
    settings.save(dict(models=dict(ollama="mine")))
    assert settings.DEFAULTS["models"] == {} and settings.load()["models"] == dict(ollama="mine")


def test_settings_open_without_a_usable_keychain(monkeypatch):
    keyring = pytest.importorskip("keyring")
    from keyring.backends import fail
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setattr(keyring, "get_keyring", lambda: fail.Keyring())
    settings.set_key("openai", "sk-0123456789")  # goes to the private file
    assert settings.get_key("openai") == "sk-0123456789"
    assert _client().get("/api/settings").json()["keychain"] is False

    def locked(*_):
        raise RuntimeError("locked")
    monkeypatch.setattr(settings, "_keyring", lambda: SimpleNamespace(get_password=locked))
    assert settings.get_key("openai") is None
    assert _client().get("/api/settings").status_code == 200


def test_ollama_cloud_models_do_not_count_as_this_computer():
    def provider(model):
        return llm.PROVIDERS["ollama"](llm.ProviderConfig(provider="ollama", model=model,
                                                          base_url="http://localhost:11434"))
    for model in ("gpt-oss:120b-cloud", "glm-4.6:cloud"):
        with pytest.raises(llm.LLMError):
            text_categories.check_privacy(provider(model), allow_remote=False)
    text_categories.check_privacy(provider("llama3.2:3b"), allow_remote=False)
    text_categories.check_privacy(provider("my-cloud"), allow_remote=False)
    assert "ollama" in settings.public()["local_providers"]
    settings.save(dict(models=dict(ollama="gpt-oss:120b-cloud")))
    assert "ollama" not in settings.public()["local_providers"]


def test_embedding_servers_elsewhere_are_refused():
    notes: list[str] = []
    far = "openai-compatible:https://example.com/v1|m"
    assert presets.validate_text(dict(method="embedding", embedder=far), notes)["embedder"] == "balanced" and notes
    near = "openai-compatible:http://127.0.0.1:8080/v1|m"
    assert presets.validate_text(dict(method="embedding", embedder=near), [])["embedder"] == near


def test_literature_answers_with_gaps(monkeypatch):
    works = dict(results=[dict(id="https://openalex.org/W1", title="Trees", authorships=[dict(author=None)])])
    feed = ("<feed xmlns='http://www.w3.org/2005/Atom'><entry><id>http://arxiv.org/abs/1</id><title>Boosting</title>"
            "</entry></feed>")
    answer = SimpleNamespace(raise_for_status=lambda: None, json=lambda: works, text=feed)
    monkeypatch.setattr(literature.httpx, "get", lambda *a, **k: answer)
    papers, failed = literature.search("trees")
    assert {p["title"] for p in papers} == {"Trees", "Boosting"} and not failed
    answer.json = lambda: json.loads('{"results": [{"title": "no id"}]}')
    papers, failed = literature.search("trees")
    assert [p["title"] for p in papers] == ["Boosting"] and failed == ["OpenAlex: KeyError"]


# ----------------------------------------------------------------------------- the same inputs in training and prediction
def _score_on_new_rows(X, y, new, model="logreg", **kwargs):
    before = X.copy()
    m = AutoMLClassifier(time_budget=5, models=[model], **kwargs).fit(X, y)
    pd.testing.assert_frame_equal(X, before)  # the caller's table is left alone
    return (m.predict(new) == y).mean()


@pytest.mark.parametrize("model", ["logreg", "hist_gb"])
def test_a_missing_category_is_the_same_when_predicting(model):
    X, rng = _table(200)
    X["c"] = np.where(np.arange(200) % 2, "x", None)  # whether it is missing decides the outcome
    assert _score_on_new_rows(X, np.arange(200) % 2, X, model) > 0.95


@pytest.mark.parametrize("model", ["logreg", "hist_gb"])
def test_codes_are_the_same_category_as_text_and_as_numbers(model):
    X, rng = _table(200)
    codes = rng.integers(0, 6, 200)
    y = np.isin(codes, [1, 4]).astype(int)
    new = X.assign(c=codes)
    assert _score_on_new_rows(X.assign(c=pd.Series(codes.astype(str)).astype("category")), y, new, model) > 0.95
    assert _score_on_new_rows(X.assign(c=codes.astype(float)), y, new, model) > 0.5  # numbers stay numbers


@pytest.mark.parametrize("model", ["logreg", "hist_gb"])
def test_dates_nullable_numbers_and_infinite_values(model):
    X, _ = _table(200)
    y = (np.arange(200) >= 100).astype(int)
    X["when"] = pd.date_range("2020-01-01", periods=200, freq="D")
    X.loc[[3, 150], "when"] = pd.NaT
    X["n"] = pd.array([None if i % 9 == 0 else i for i in range(200)], dtype="Int64")
    X.loc[5, "a"] = np.inf
    assert _score_on_new_rows(X, y, X, model) > 0.95


def test_thresholds_for_rare_positives():
    from automl_v2.search import best_threshold
    from sklearn.metrics import f1_score
    y = np.r_[np.ones(8, int), np.zeros(1992, int)]
    p = np.where(y == 1, 0.9, 0.1) + np.linspace(0, 0.05, 2000)
    t = best_threshold(y, p, lambda t: f1_score(y, (p >= t).astype(int)))
    assert f1_score(y, (p >= t).astype(int)) == 1.0 and t == 0.5


def test_one_failing_plan_keeps_the_others(tmp_path):
    X, _ = _table(120)
    X["y"] = np.where(X["a"] > 0.5, "u", "v")
    good = dict(title="good", time_budget=3, models=["logreg"], metric="accuracy")
    res = _run(tmp_path, X, "y", [dict(good, title="bad", max_model_bytes=10), good])
    assert [a["title"] for a in res["arms"]] == ["good"] and [f["title"] for f in res["failed"]] == ["bad"]
    assert (storage.home() / "runs" / "run_x" / res["arms"][0]["model_file"]).name == "model_0.joblib"
    events = (storage.home() / "runs" / "run_x" / "events.jsonl").read_text(encoding="utf-8")
    assert "arm_failed" in events


def test_events_never_hold_nan(tmp_path):
    runner._emit(tmp_path, "arm_done", ci=[float("nan"), 1.0])
    assert "NaN" not in (tmp_path / "events.jsonl").read_text(encoding="utf-8")


# ----------------------------------------------------------------------------- data checks
def _flagged(df, target):
    return {c["column"] for c in profiling.profile(df, target)["checks"] if c["id"] == "leakage"}


def test_leak_check_with_one_class_rare_classes_and_many_classes():
    X, rng = _table(400)
    assert profiling._single_column_score(X["a"], pd.Series(["no"] * 400)) == 0.0
    y = pd.Series(rng.choice(["yes", "no"], 400))
    y[0] = "yse"  # a typo: one row of a class of its own
    assert _flagged(X.assign(copy=y, y=y), "y") == {"copy"}
    many = pd.Series([f"c{i}" for i in rng.integers(0, 15, 400)])
    assert _flagged(X.assign(copy=many, y=many), "y") == {"copy"}


def test_dates_with_several_utc_offsets():
    d = pd.Series(["2024-01-01T10:00:00+02:00", "2024-07-01T10:00:00+03:00"] * 40)
    df = pd.DataFrame(dict(d=d, y=[0, 1] * 40))
    assert next(c for c in profiling.profile(df, "y")["columns"] if c["name"] == "d")["kind"] == "datetime"
    out, _ = profiling.apply_fixes(df, "y", [dict(action="convert_datetime", column="d")])
    assert set(out["d_month"]) == {1, 7}


def test_numbers_with_stray_text_are_pointed_out():
    X, _ = _table(200)
    X["b"] = X["b"].astype(object)
    X.loc[[1, 50], "b"] = "unknown"
    assert "b" in {c["column"] for c in profiling.profile(X, None)["checks"] if c["id"] == "mixed_numbers"}


def test_tables_with_nullable_numbers_and_only_infinite_targets():
    X, _ = _table(60)
    X["n"] = pd.array([None if i % 9 == 0 else i for i in range(60)], dtype="Int64")
    X["whole"] = pd.array(range(60), dtype="Int64")
    X["inf"] = np.inf
    ds = storage.save_dataset(X, "t")["id"]
    df = storage.load_dataset(ds)
    assert df["n"].dtype == float and df["whole"].dtype.kind == "i" and clustering.clusters(df)["k"] >= 2
    assert _client().get(f"/api/datasets/{ds}/profile", params=dict(target="inf", task="regression")).status_code == 200


def test_clusters_of_few_distinct_rows():
    df = pd.DataFrame(dict(a=[1.0, 2.0, 3.0] * 20))
    assert all(g["size"] for g in clustering.clusters(df, k=8)["groups"])
    rare = pd.DataFrame(dict(a=np.r_[True, np.zeros(4999, bool)]))
    assert clustering.clusters(rare)["k"] >= 2


def test_text_categories_do_not_replace_columns():
    texts = [f"{w} number {i}" for i in range(20) for w in ("red apple", "blue car")]
    df = pd.DataFrame(dict(t=texts, t_group="mine"))
    tax = dict(groups=[dict(id="g", name="G", description="", subgroups=[
        dict(id="g.a", name="A", description=""), dict(id="g.b", name="B", description="")])])
    labels = [dict(text=t, subgroup_id="g.a" if "red" in t else "g.b", source="ai") for t in texts]
    out = text_categories.train(df, "t", tax, labels)
    assert not set(out["output_columns"]) & set(df.columns)


# ----------------------------------------------------------------------------- imports
def test_query_check_and_lone_carriage_returns():
    from automl_studio import connectors
    for sql in ("SELECT 1 -- comment\r; COMMIT; DROP TABLE users", "SELECT 1 # x\r; DROP TABLE users",
                "SELECT 1 BACKUP DATABASE x TO DISK = 'y'", "SELECT 1 DISABLE TRIGGER t ON x"):
        with pytest.raises(connectors.ConnectorError):
            connectors.check_query(sql)
    ok = "SELECT a -- comment\r\nFROM t"
    assert connectors.check_query(ok) == ok


def test_a_table_name_with_a_dot(tmp_path):
    pytest.importorskip("sqlalchemy")
    import sqlite3
    from automl_studio import connectors
    con = sqlite3.connect(tmp_path / "d.db")
    con.execute('CREATE TABLE "v1.0_sales" (a INTEGER)')
    con.execute('INSERT INTO "v1.0_sales" VALUES (7)')
    con.commit()
    con.close()
    sql, cfg = connectors.get("sql"), dict(url=f"sqlite:///{(tmp_path / 'd.db').as_posix()}")
    assert sql.read(cfg, sql.tables(cfg)[0], 10)["a"].tolist() == [7]


def test_download_errors_do_not_repeat_the_link(monkeypatch):
    import httpx
    from automl_studio import connectors
    url = "https://user:hunter2@example.com/data.csv?token=s3cret"
    transport = httpx.MockTransport(lambda request: httpx.Response(500))
    monkeypatch.setattr(httpx, "stream", httpx.Client(transport=transport).stream)
    with pytest.raises(connectors.ConnectorError) as e:
        connectors._download(url)
    assert "hunter2" not in str(e.value) and "s3cret" not in str(e.value) and "500" in str(e.value)


def test_workbooks_on_another_disk_and_colliding_sheet_columns(tmp_path, monkeypatch):
    pytest.importorskip("openpyxl")
    from automl_studio import server
    book = tmp_path / "b.xlsx"
    with pd.ExcelWriter(book) as w:
        for i in (1, 2):
            pd.DataFrame(dict(sheet=[i * 10, i * 20], a=[1, 2])).to_excel(w, sheet_name=f"S{i}", index=False)
        for i in (3, 4, 5):
            pd.DataFrame([[1, 2]], columns=["a", "A"]).to_excel(w, sheet_name=f"S{i}", index=False)
    (_, stacked), = storage.read_excel(book, storage.STACK_SHEETS)
    assert stacked["sheet"].tolist() == [10, 20, 20, 40] and stacked["sheet_2"].tolist() == ["S1", "S1", "S2", "S2"]
    real = server.os.replace

    def other_disk(a, b):
        if str(b).endswith(".xlsx"):
            raise OSError(18, "Invalid cross-device link")
        real(a, b)
    monkeypatch.setattr(server.os, "replace", other_disk)
    monkeypatch.setattr(server.os, "rename", other_disk)
    r = _client().post("/api/datasets", files=dict(file=("b.xlsx", book.read_bytes())))
    assert r.status_code == 200 and r.json()["needs_sheet"]


# ----------------------------------------------------------------------------- odd requests and environments
def test_odd_plans_and_settings_are_answered():
    plan, notes = presets.validate_plan(dict(metric="accuracy", warm_start=[None], max_model_bytes="inf",
                                             max_predict_ms="nan"), 2, "classification")
    assert plan["max_model_bytes"] is None and plan["max_predict_ms"] is None and len(notes) >= 3
    storage.write_json(settings._settings_path(), dict(provider="gone"))
    assert settings.load()["provider"] in llm.PROVIDERS
    r = _client().post("/api/feedback/admin", content=b"{", headers={"content-type": "application/json"})
    assert r.status_code == 400


def test_all_memory_of_a_slurm_node(monkeypatch):
    from automl_v2 import search
    monkeypatch.setenv("SLURM_MEM_PER_NODE", "0")
    monkeypatch.delenv("SLURM_MEM_PER_CPU", raising=False)
    assert search.available_memory_bytes() > 0


def test_a_paused_worker_is_suspended_once(monkeypatch, tmp_path):
    calls = []

    class P:
        def __init__(self, pid):
            self.pid = pid

        def __eq__(self, other):
            return self.pid == other.pid

        def __hash__(self):
            return self.pid

        def suspend(self):
            calls.append(self.pid)
    folder = storage.home() / "runs" / "run_p"
    folder.mkdir(parents=True)
    storage.write_json(folder / "status.json", dict(state="running"))
    monkeypatch.setattr(runner, "status", lambda run_id: dict(state="running"))
    monkeypatch.setattr(runner, "_tree", lambda run_id: [P(1), P(2), P(3)])
    runner.pause("run_p")
    assert calls == [1, 2, 3]
