"""Regression tests for the security findings of the v2.4.0 reviews (studio server, LLM providers, feedback)."""
import json
from types import SimpleNamespace

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from automl_studio import feedback, llm, storage  # noqa: E402
from automl_studio.llm import LLMError, Provider, ProviderConfig  # noqa: E402


@pytest.fixture(autouse=True)
def studio_home(tmp_path, monkeypatch):
    monkeypatch.setenv("AUTOML_STUDIO_HOME", str(tmp_path / "studio"))
    yield tmp_path / "studio"


def _client():
    from automl_studio import server
    return server, TestClient(server.app), {"x-studio-token": server.TOKEN}


# ----------------------------------------------------------------------------- the token and CORS
@pytest.mark.parametrize("path", ["/", "/index.html", "/some/spa/route", "/api", "/API/health", "/assets/nothing.js"])
def test_a_hosted_origin_cannot_read_the_page_that_carries_the_token(path):
    """The page this server serves has the token in it, and needs none to be fetched: it must never be readable by a
    script on a hosted origin, which gets the token only through the link this server opens."""
    server, client, _ = _client()
    r = client.get(path, headers={"origin": server.DEFAULT_HOSTED_ORIGIN})
    assert r.status_code == 403 and "access-control-allow-origin" not in r.headers
    assert server.TOKEN not in r.text
    pre = client.options(path, headers={"origin": server.DEFAULT_HOSTED_ORIGIN, "access-control-request-method": "GET",
                                        "access-control-request-private-network": "true"})
    assert pre.status_code == 403 and "access-control-allow-origin" not in pre.headers
    assert "access-control-allow-private-network" not in pre.headers


def test_the_api_stays_open_to_a_hosted_origin_and_tokenless_answers_carry_no_secret():
    server, client, h = _client()
    origin = server.DEFAULT_HOSTED_ORIGIN
    pre = client.options("/api/health", headers={"origin": origin, "access-control-request-method": "GET"})
    assert pre.status_code == 204 and pre.headers["access-control-allow-origin"] == origin and pre.text == ""
    refused = client.get("/api/health", headers={"origin": origin})
    assert refused.status_code == 401 and refused.headers["access-control-allow-origin"] == origin
    assert server.TOKEN not in refused.text
    ok = client.get("/api/health", headers=dict(h, origin=origin))
    assert ok.status_code == 200 and ok.headers["access-control-allow-origin"] == origin


def test_the_studio_still_serves_its_own_page_with_the_token():
    server, client, _ = _client()
    if not (server.STATIC / "index.html").exists():
        pytest.skip("the web UI is not built")
    # Open the launch link once so the client holds the session cookie, then fetch the page without the token in the URL.
    admit = client.get(f"/?token={server.TOKEN}")
    assert admit.status_code == 200 and server.TOKEN in admit.text
    for headers in ({}, {"origin": "http://127.0.0.1:8765"}):  # a navigation sends no Origin; the own page may
        r = client.get("/", headers=headers)
        assert r.status_code == 200 and server.TOKEN in r.text and "access-control-allow-origin" not in r.headers


def test_feedback_forwarded_by_the_local_server_is_what_the_feedback_service_accepts(monkeypatch):
    """The service (web/api/feedback.ts) takes only JSON, and refuses a request that names another website as its
    Origin: the local server must keep sending JSON with no Origin, also when the hosted page asked it to."""
    import httpx
    server, client, h = _client()
    sent = []

    def service(request):
        sent.append(request)
        return httpx.Response(200, json={"ok": True, "id": "20260101000000-0123abcd"})

    real = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: real(transport=httpx.MockTransport(service), **kw))
    r = client.post("/api/feedback", json={"message": "It works well."},
                    headers=dict(h, origin=server.DEFAULT_HOSTED_ORIGIN))
    assert r.status_code == 200 and len(sent) == 1
    assert sent[0].headers["content-type"] == "application/json" and "origin" not in sent[0].headers
    assert json.loads(sent[0].content)["message"] == "It works well."


# ----------------------------------------------------------------------------- LLM providers: an answer with no text
def _provider(cls, response, monkeypatch):
    p = cls(ProviderConfig(provider=cls.name, api_key="k"))
    errors = SimpleNamespace(**{n: type(n, (Exception,), {}) for n in (
        "AuthenticationError", "NotFoundError", "RateLimitError", "APIStatusError", "APIConnectionError")})
    create = lambda **kwargs: response  # noqa: E731
    client = SimpleNamespace(messages=SimpleNamespace(create=create),
                             beta=SimpleNamespace(messages=SimpleNamespace(create=create)),
                             chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    monkeypatch.setattr(p, "_client", lambda: (errors, client))
    return p


def test_anthropic_answer_without_a_text_block_is_an_llm_error(monkeypatch):
    resp = SimpleNamespace(stop_reason="end_turn", content=[SimpleNamespace(type="thinking", thinking="…")])
    p = _provider(llm.AnthropicProvider, resp, monkeypatch)
    with pytest.raises(LLMError, match="no text"):
        p.complete_json("s", "p", {}, 100, "low")
    resp.content = [SimpleNamespace(type="thinking", thinking="…"), SimpleNamespace(type="text", text='{"a": 1}')]
    assert p.complete_json("s", "p", {}, 100, "low") == '{"a": 1}'


def test_openai_answer_without_content_is_an_llm_error(monkeypatch):
    message = SimpleNamespace(content=None, refusal=None)
    resp = SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason="stop")])
    p = _provider(llm.OpenAIProvider, resp, monkeypatch)
    with pytest.raises(LLMError, match="no text"):
        p.complete_json("s", "p", {}, 100, "low")
    with pytest.raises(LLMError, match="no text"):  # through ask(), which used to fail with TypeError in json.loads
        llm.ask(p, "s", "p", feedback.Rewrite)
    message.content = '{"a": 1}'
    assert p.complete_json("s", "p", {}, 100, "low") == '{"a": 1}'


class FakeProvider(Provider):
    name, title, default_model, needs_key = "fake", "Fake", "fake-1", False

    def __init__(self, answers):
        super().__init__(ProviderConfig(provider="fake"))
        self.answers, self.prompts = list(answers), []

    def complete_json(self, system, prompt, schema, max_tokens, effort):
        self.prompts.append(prompt)
        return self.answers.pop(0)


def test_any_provider_that_returns_no_text_is_an_llm_error():
    with pytest.raises(LLMError, match="Fake returned no text"):
        llm.ask(FakeProvider([None]), "s", "p", feedback.Rewrite)


# ----------------------------------------------------------------------------- the LLM log and anonymous feedback
def _logs():
    return [storage.read_json(p) for p in sorted((storage.home() / "llm_log").glob("*.json"))]


def test_the_original_of_an_anonymous_message_is_not_kept_in_the_llm_log():
    original = "Hiii!!! at ACME Corp the export btn does NOTHING lol"
    answer = json.dumps(dict(text="The export button does nothing.", removed=["a company name"]))
    p = FakeProvider(["not json", answer])  # the first answer is unusable, so the prompt is sent (and logged) twice
    out = feedback.anonymise(p, original)
    assert out["text"] == "The export button does nothing."
    assert all(original in prompt for prompt in p.prompts)  # the model still gets the whole message, both times
    logs = _logs()
    assert len(logs) == 2
    assert original not in json.dumps(logs) and "ACME" not in json.dumps(logs)
    for entry in logs:  # the rest of the log is as useful as before
        assert entry["provider"] == "fake" and entry["system"] == feedback.SYSTEM
        assert "Rewrite this feedback" in entry["prompt"] and f"{len(original)} characters" in entry["prompt"]
    by_response = {entry["response"]: entry["prompt"] for entry in logs}  # log files are not named in call order
    assert set(by_response) == {"not json", answer}
    assert "did not match the required JSON schema" in by_response[answer]


def test_other_llm_calls_are_still_logged_with_their_prompt():
    llm.ask(FakeProvider([json.dumps(dict(text="t", removed=[]))]), "sys", "the whole prompt", feedback.Rewrite)
    assert [(e["system"], e["prompt"]) for e in _logs()] == [("sys", "the whole prompt")]


# ----------------------------------------------------------------------------- review findings: API validation & local LLMs
def test_dataset_preview_clamps_negative_rows():
    import pandas as pd
    _, client, h = _client()
    meta = storage.save_dataset(pd.DataFrame({"a": [1, 2, 3, 4], "y": ["yes", "no", "yes", "no"]}), "t.csv")
    assert client.get(f"/api/datasets/{meta['id']}", params={"rows": -1}, headers=h).json()["preview"] == []
    assert len(client.get(f"/api/datasets/{meta['id']}", params={"rows": 2}, headers=h).json()["preview"]) == 2


def test_missing_run_returns_404_for_script_and_events():
    _, client, h = _client()
    r_script = client.get("/api/runs/run_missing/script/0", headers=h)
    assert r_script.status_code == 404 and r_script.json()["detail"] == "run not found"
    r_events = client.get("/api/runs/run_missing/events", headers=h)
    assert r_events.status_code == 404 and r_events.json()["detail"] == "run not found"


@pytest.mark.parametrize("field, bad", [("repeats", "3"), ("repeats", "many"), ("repeats", True),
                                        ("folds", "five"), ("folds", None)])
def test_non_numeric_experiment_protocol_returns_400(field, bad):
    import pandas as pd
    _, client, h = _client()
    meta = storage.save_dataset(pd.DataFrame({"a": list(range(20)), "y": ["yes", "no"] * 10}), "t.csv")
    plan = dict(title="p", time_budget=10, metric="roc_auc", models=["logreg"], imbalance=None,
                max_model_bytes=None, max_predict_ms=None, warm_start=[])
    r = client.post("/api/runs", headers=h, json=dict(
        dataset_id=meta["id"], target="y", arms=[plan, dict(plan, title="p2")],
        protocol={"scheme": "repeated_cv", field: bad}))
    assert r.status_code == 400 and f"protocol.{field}" in r.json()["detail"]


@pytest.mark.parametrize("cls, env_var, default_url", [
    (llm.OllamaProvider, "OLLAMA_HOST", "http://localhost:11434"),
    (llm.LMStudioProvider, "LMSTUDIO_HOST", "http://localhost:1234"),
])
def test_local_llm_bad_response_is_llm_error_and_ignores_host_env(monkeypatch, cls, env_var, default_url):
    import httpx
    monkeypatch.setenv(env_var, "127.0.0.1:9999")
    p = cls(ProviderConfig(provider=cls.name, model="m1"))
    assert p.base == default_url
    for body in ("not json at all", "{}", '{"choices": []}', '{"message": null}'):
        monkeypatch.setattr(httpx, "post", lambda *a, _b=body, **kw: httpx.Response(200, text=_b,
                            request=httpx.Request("POST", "http://localhost/x")))
        with pytest.raises(LLMError, match="answered in an unexpected form"):
            p.complete_json("sys", "prompt", {}, 100, "low")


def test_write_json_with_mode_writes_valid_json(tmp_path):
    path = tmp_path / "secrets.json"
    storage.write_json(path, {"openai": "sk-test"}, mode=0o600)
    assert storage.read_json(path) == {"openai": "sk-test"}
