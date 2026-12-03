"""Free text and high-cardinality columns: engine features, AI categories with review, and the Studio API.
No network and no LLM keys: a rule-based fake model stands in for the LLM."""
import io
import json
import re
import time

import joblib
import numpy as np
import pandas as pd
import pytest

pytest.importorskip("pydantic")  # Studio dependencies: run by the studio workflow
pytest.importorskip("fastapi")

from automl_v2 import AutoMLClassifier  # noqa: E402
from automl_v2.preprocessing import HighCardinalityEncoder  # noqa: E402
from automl_v2.text import Embedder, TextCategorizer, TextEncoder, detect_text_columns, is_text  # noqa: E402

BAD = ["charged twice", "billing error", "refund missing", "overcharged", "invoice wrong", "hidden fees",
       "payment taken twice", "support never answered"]
GOOD = ["love the design", "fast delivery", "friendly courier", "excellent quality", "easy setup", "works great",
        "great value", "very happy"]
FILLER = ["honestly", "this month", "again", "for the third time", "as I expected", "today", "after the update",
          "in the app", "on the website", "with the new plan"]


def reviews(n=600, seed=0):
    rng = np.random.RandomState(seed)
    y = rng.randint(0, 2, n)
    texts = []
    for v in y:
        words = list(rng.choice(BAD if v else GOOD, rng.randint(1, 3), replace=False))
        words += list(rng.choice(FILLER, rng.randint(2, 4), replace=False))
        rng.shuffle(words)
        texts.append(", ".join(words) + rng.choice([".", "!", "..."]))
    X = pd.DataFrame(dict(tenure=rng.randint(1, 60, n), comment=texts, store=[f"S{s:03d}" for s in rng.randint(0, 150, n)]))
    return X, pd.Series(np.where(y == 1, "churn", "stay"))


# ----------------------------------------------------------------------------- detection
def test_text_detection_tells_text_from_ids_and_categories():
    X, _ = reviews(300)
    X["code"] = [f"A{i:05d}" for i in range(len(X))]          # unique but short: an ID, not text
    X["plan"] = np.where(X.tenure > 30, "basic plan", "pro plan")
    assert detect_text_columns(X, ["comment", "code", "plan", "store"]) == ["comment"]
    assert not is_text(pd.Series(["same long sentence about the product and delivery"] * 300))


def test_profile_calls_free_text_text_not_an_id():
    from automl_studio import profiling
    X, y = reviews(300)
    prof = profiling.profile(X.assign(target=y), "target")
    ids = {(c["id"], c["column"]) for c in prof["checks"]}
    assert ("text", "comment") in ids and ("id_like", "comment") not in ids


# ----------------------------------------------------------------------------- encoders
def test_text_encoder_tfidf_is_shared_between_trials_and_pickles():
    X, _ = reviews(300)
    a = TextEncoder(n_components=8).fit(X[["comment"]])
    b = TextEncoder(n_components=8).fit(X[["comment"]])
    assert a.fitted_ is b.fitted_  # same fold texts: fitted once, reused
    out = a.transform(X[["comment"]])
    assert out.shape == (300, 8) and np.isfinite(out).all()
    c = joblib.loads(joblib.dumps(a)) if hasattr(joblib, "loads") else __import__("pickle").loads(__import__("pickle").dumps(a))
    assert np.allclose(c.transform(X[["comment"]].iloc[:3]), out[:3], atol=1e-5)


def test_high_cardinality_encoding_is_cross_fitted():
    rng = np.random.RandomState(0)
    X = pd.DataFrame(dict(zip=[f"Z{v}" for v in rng.randint(0, 200, 2000)]))
    y = rng.randint(0, 2, 2000)  # labels unrelated to the zip code
    enc = HighCardinalityEncoder()
    train = enc.fit_transform(X, y)
    assert train.shape == (2000, 2)  # frequency + one target column for a binary label
    # In-sample target means would correlate with y even though zip carries no signal; cross-fitting must not.
    assert abs(np.corrcoef(train[:, 1], y)[0, 1]) < 0.1
    y3 = rng.randint(0, 3, 2000)
    assert HighCardinalityEncoder().fit_transform(X, y3).shape == (2000, 4)  # frequency + one per class


class WordHashEmbedder(Embedder):
    """Deterministic stand-in for a sentence-embedding model (bag of hashed words)."""

    def __init__(self):
        super().__init__("test:hash")

    def _embed(self, texts):
        out = np.zeros((len(texts), 64), np.float32)
        for i, t in enumerate(texts):
            for w in re.findall(r"\w+", t.lower()):
                out[i, hash(w) % 64] += 1
        return out


@pytest.mark.parametrize("method", ["tfidf", "embedding"])
def test_search_uses_text_and_the_saved_model_reads_raw_rows(method, tmp_path):
    X, y = reviews(500)
    kw = dict(text_method=method, text_embedder=WordHashEmbedder() if method == "embedding" else None)
    clf = AutoMLClassifier(time_budget=8, models=["logreg", "hist_gb"], n_jobs=2, random_state=0, stacking=False,
                           **kw).fit(X, y)
    off = AutoMLClassifier(time_budget=8, models=["logreg", "hist_gb"], n_jobs=2, random_state=0, stacking=False,
                           text_features=None).fit(X, y)
    assert clf.text_columns_ == ["comment"] and clf.high_cardinality_columns_ == ["store"]
    assert clf.ensemble_oof_score_ > off.ensemble_oof_score_ + 0.1  # the label lives in the text
    if method == "tfidf":
        clf.save(tmp_path / "m.joblib")
        m = joblib.load(tmp_path / "m.joblib")
        assert np.allclose(m.predict_proba(X.iloc[:5]), clf.predict_proba(X.iloc[:5]))


# ----------------------------------------------------------------------------- AI categories
TAX = dict(groups=[
    dict(id="g1", name="Billing", description="Money problems",
         subgroups=[dict(id="g1.s1", name="Double charge", description="charged twice"),
                    dict(id="g1.s2", name="Refunds", description="refunds and invoices")]),
    dict(id="g2", name="Praise", description="Happy customers",
         subgroups=[dict(id="g2.s1", name="Product", description="design, quality"),
                    dict(id="g2.s2", name="Service", description="delivery, courier, setup")])])


def rule(text):
    t = text.lower()
    if "twice" in t or "overcharged" in t:
        return "g1.s1"
    if any(w in t for w in ("refund", "invoice", "billing", "fees", "support")):
        return "g1.s2"
    if any(w in t for w in ("design", "quality", "value", "happy", "works")):
        return "g2.s1"
    if any(w in t for w in ("delivery", "courier", "setup")):
        return "g2.s2"
    return "other.other"


from automl_studio.llm import Provider, ProviderConfig  # noqa: E402


class RuleModel(Provider):
    """Answers taxonomy prompts with TAX and labelling prompts by keyword rules."""
    name, title, default_model, needs_key = "fake", "Fake", "fake-1", False

    def __init__(self, name="fake"):
        super().__init__(ProviderConfig(provider=name))
        self.name = name
        self.base = "http://127.0.0.1:11434" if name == "ollama" else None  # "local" is judged by the address
        self.prompts = []

    def complete_json(self, system, prompt, schema, max_tokens, effort):
        self.prompts.append(prompt)
        if "category schemes" in system:
            groups = [dict(name=g["name"], description=g["description"],
                           subgroups=[dict(name=s["name"], description=s["description"]) for s in g["subgroups"]])
                      for g in TAX["groups"]]
            return json.dumps(dict(groups=groups, notes="none"))
        texts = re.findall(r"^(\d+)\. (.*)$", prompt.split("Texts:", 1)[1], flags=re.M)
        return json.dumps(dict(labels=[dict(i=int(i), subgroup=rule(t)) for i, t in texts]))


@pytest.fixture
def studio_home(tmp_path, monkeypatch):
    monkeypatch.setenv("AUTOML_STUDIO_HOME", str(tmp_path / "studio"))
    yield tmp_path / "studio"


def test_categories_propose_label_train_and_privacy(studio_home):
    from automl_studio import text_categories as tc
    from automl_studio.llm import LLMError
    X, y = reviews(400)
    model = RuleModel()
    texts = tc.sample_texts(X, "comment", 120)
    tax = tc.propose(model, "comment", texts)
    assert [g["name"] for g in tax["groups"]][-1] == "Other"
    assert "churn" not in " ".join(model.prompts) and "stay" not in " ".join(model.prompts)  # target never shown
    ids = tc.label(model, tax, texts)
    assert len(ids) == len(texts) and set(ids) <= {s["id"] for g in tax["groups"] for s in g["subgroups"]}
    labels = [dict(text=t, subgroup_id=i, source="ai") for t, i in zip(texts, ids)]
    labels[0]["source"] = "person"
    out = tc.train(X, "comment", tax, labels)
    assert out["agreement"]["group"] > 0.8 and out["n_person"] == 1
    cat = tc.load(out["id"])
    added = cat.transform(X.head(5))
    assert set(cat.output_columns) <= set(added.columns)
    with pytest.raises(LLMError):
        tc.check_privacy(RuleModel("openai"), allow_remote=False, share_samples=False)


def test_texts_leave_this_computer_only_after_a_yes_for_them(studio_home):
    from automl_studio import settings, text_categories as tc
    from automl_studio.llm import LLMError, OllamaProvider, ProviderConfig as Cfg

    here = OllamaProvider(Cfg(provider="ollama", base_url="http://localhost:11434"))
    loopback = OllamaProvider(Cfg(provider="ollama", base_url="http://127.0.0.1:11434"))
    elsewhere = OllamaProvider(Cfg(provider="ollama", base_url="http://192.168.1.20:11434"))
    tc.check_privacy(here, allow_remote=False)
    tc.check_privacy(loopback, allow_remote=False)
    with pytest.raises(LLMError):  # the name says "local"; the address says another machine
        tc.check_privacy(elsewhere, allow_remote=False)
    with pytest.raises(LLMError):  # "let the AI see sample rows" is five rows for the assistant, not this
        tc.check_privacy(RuleModel("openai"), allow_remote=False, share_samples=True)
    tc.check_privacy(RuleModel("openai"), allow_remote=True)
    tc.check_privacy(elsewhere, allow_remote=True)
    # the browser is told which providers really are on this computer
    assert settings.public(dict(settings.DEFAULTS))["local_providers"] == ["ollama", "lmstudio"]
    assert settings.public(dict(settings.DEFAULTS, ollama_url="http://10.0.0.5:11434"))["local_providers"] == ["lmstudio"]


def test_categorizer_is_inside_the_saved_model(tmp_path):
    X, y = reviews(400)
    index = {"g1.s1": ("Billing", "Double charge"), "g1.s2": ("Billing", "Refunds"),
             "g2.s1": ("Praise", "Product"), "g2.s2": ("Praise", "Service"), "other.other": ("Other", "Other")}
    cat = TextCategorizer("comment", index).fit(X.comment, [rule(t) for t in X.comment])
    clf = AutoMLClassifier(time_budget=6, models=["logreg"], n_jobs=2, stacking=False, text_features=None,
                           feature_steps=[cat]).fit(X, y)
    assert clf.ensemble_oof_score_ > 0.8  # the categories alone carry the label
    clf.save(tmp_path / "m.joblib")
    m = joblib.load(tmp_path / "m.joblib")
    assert m.predict(X[["tenure", "comment", "store"]].head(3)).shape == (3,)  # raw rows, no category columns


def test_api_categories_and_a_run_that_uses_them(studio_home, monkeypatch):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient
    from automl_studio import server
    provider = {"name": "openai"}
    monkeypatch.setattr(server, "_provider", lambda name=None: RuleModel(provider["name"]))
    client = TestClient(server.app)
    h = {"x-studio-token": server.TOKEN}
    X, y = reviews(400)
    buf = io.BytesIO()
    X.assign(outcome=y).to_csv(buf, index=False)
    ds = client.post("/api/datasets", headers=h, files={"file": ("r.csv", buf.getvalue(), "text/csv")}).json()
    remote = client.post("/api/text-categories/propose", headers=h, json=dict(dataset_id=ds["id"], column="comment"))
    assert remote.status_code == 502 and "model on this computer" in remote.json()["detail"]  # texts stay local without consent
    provider["name"] = "ollama"
    tax = client.post("/api/text-categories/propose", headers=h,
                      json=dict(dataset_id=ds["id"], column="comment")).json()["taxonomy"]
    texts = client.post("/api/text-categories/sample", headers=h,
                        json=dict(dataset_id=ds["id"], column="comment", n=80)).json()["texts"]
    labels = client.post("/api/text-categories/label", headers=h, json=dict(taxonomy=tax, texts=texts)).json()["labels"]
    trained = client.post("/api/text-categories/train", headers=h,
                          json=dict(dataset_id=ds["id"], column="comment", taxonomy=tax, labels=labels)).json()
    assert trained["id"].startswith("textcat_") and trained["preview"]
    plan = dict(title="t", time_budget=8, metric="roc_auc", models=["logreg"], imbalance=None, max_model_bytes=None,
                max_predict_ms=None, warm_start=[], text=dict(method="tfidf", categories=True))
    fixes = [dict(action="text_categories", column="comment", model_id=trained["id"])]
    bad = client.post("/api/runs", headers=h, json=dict(dataset_id=ds["id"], target="outcome", arms=[plan],
                                                        fixes=[dict(fixes[0], model_id="textcat_nope")]))
    assert bad.status_code == 400
    run_id = client.post("/api/runs", headers=h, json=dict(dataset_id=ds["id"], target="outcome", arms=[plan],
                                                           fixes=fixes)).json()["id"]
    for _ in range(240):
        st = client.get(f"/api/runs/{run_id}", headers=h).json()
        if st["status"].get("state") in ("done", "failed"):
            break
        time.sleep(0.5)
    assert st["status"]["state"] == "done", st["status"]
    arm = st["result"]["arms"][0]
    assert arm["text_columns"] == ["comment"] and "comment_group" in arm["category_columns"]
