"""The OpenRouter provider: what it sends, how it fails, and how it lists models. No network: the OpenAI SDK
client and httpx are replaced with fakes."""
import json
from types import SimpleNamespace

import pytest

pytest.importorskip("pydantic")
openai = pytest.importorskip("openai")
httpx = pytest.importorskip("httpx")

from automl_studio import feedback, llm, settings  # noqa: E402
from automl_studio.llm import LLMError, OpenRouterProvider, ProviderConfig  # noqa: E402


@pytest.fixture(autouse=True)
def studio_home(tmp_path, monkeypatch):
    monkeypatch.setenv("AUTOML_STUDIO_HOME", str(tmp_path / "studio"))
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    yield tmp_path / "studio"


def _answer(content='{"text": "t", "removed": []}', finish_reason="stop"):
    message = SimpleNamespace(content=content, refusal=None)
    return SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason=finish_reason)])


@pytest.fixture
def fake_sdk(monkeypatch):
    """openai.OpenAI replaced by a client that records how it was built and what it was asked."""
    seen = dict(clients=[], requests=[], answer=_answer())

    class FakeOpenAI:
        def __init__(self, **kwargs):
            seen["clients"].append(kwargs)
            self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

        def _create(self, **kwargs):
            seen["requests"].append(kwargs)
            return seen["answer"]

    monkeypatch.setattr(openai, "OpenAI", FakeOpenAI)
    return seen


def test_openrouter_is_registered_and_is_a_cloud_provider():
    assert llm.PROVIDERS["openrouter"] is OpenRouterProvider
    p = llm.make_provider(ProviderConfig(provider="openrouter", api_key="sk-or-1234567890"))
    assert p.model == "anthropic/claude-opus-5.5" and p.needs_key
    assert not llm.on_this_computer(p)  # prompts leave the computer, so the privacy confirmations apply
    pub = settings.public(dict(settings.DEFAULTS))
    assert any(x["name"] == "openrouter" and x["needs_key"] for x in pub["providers"])
    assert "openrouter" not in pub["local_providers"]


def test_settings_keep_an_openrouter_model_and_key(monkeypatch):
    monkeypatch.setattr(settings, "_keyring", lambda: None)  # the user-only file, never the real OS keychain
    settings.save({"provider": "openrouter", "models": {"openrouter": "openai/gpt-5"}})
    settings.set_key("openrouter", "sk-or-abcdefghijkl")
    cfg = settings.provider_config()
    assert (cfg.provider, cfg.model, cfg.api_key, cfg.base_url) == ("openrouter", "openai/gpt-5",
                                                                    "sk-or-abcdefghijkl", None)


def test_the_request_goes_to_openrouter_with_a_strict_schema_and_require_parameters(fake_sdk):
    p = OpenRouterProvider(ProviderConfig(provider="openrouter", model="openai/gpt-5", api_key="sk-or-key"))
    out = llm.ask(p, "sys", "prompt", feedback.Rewrite)
    assert out.text == "t"
    assert fake_sdk["clients"] == [dict(api_key="sk-or-key", base_url="https://openrouter.ai/api/v1")]
    req = fake_sdk["requests"][0]
    assert req["model"] == "openai/gpt-5"
    assert req["response_format"]["type"] == "json_schema" and req["response_format"]["json_schema"]["strict"]
    # a host without structured output would otherwise ignore the schema silently
    assert req["extra_body"] == {"provider": {"require_parameters": True}}


def test_openai_requests_are_unchanged(fake_sdk):
    p = llm.OpenAIProvider(ProviderConfig(provider="openai", api_key="sk-key"))
    p.complete_json("s", "p", {}, 100, "low")
    assert fake_sdk["clients"] == [dict(api_key="sk-key", base_url=None)]
    assert fake_sdk["requests"][0]["extra_body"] is None


def test_without_a_key_openrouter_does_not_borrow_the_openai_key(fake_sdk, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai-key")
    p = OpenRouterProvider(ProviderConfig(provider="openrouter"))
    with pytest.raises(LLMError, match="Add the OpenRouter API key"):
        p.complete_json("s", "p", {}, 100, "low")
    assert fake_sdk["clients"] == []
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-env")
    p.complete_json("s", "p", {}, 100, "low")
    assert fake_sdk["clients"][0]["api_key"] == "sk-or-env"


def test_an_answer_with_an_error_and_no_choices_is_an_llm_error(fake_sdk):
    # OpenRouter can answer HTTP 200 with {"error": {...}} when the upstream host fails mid-request
    fake_sdk["answer"] = SimpleNamespace(choices=None, model_extra={"error": {"message": "upstream timed out"}})
    p = OpenRouterProvider(ProviderConfig(provider="openrouter", api_key="sk-or-key"))
    with pytest.raises(LLMError, match="OpenRouter returned no answer: upstream timed out"):
        p.complete_json("s", "p", {}, 100, "low")


class _Resp:
    def __init__(self, status, body=None):
        self.status_code, self._body = status, body or {}

    def json(self):
        return self._body

    def raise_for_status(self):
        if self.status_code >= 400:
            raise httpx.HTTPStatusError(f"HTTP {self.status_code}", request=None, response=None)


def test_listing_models_checks_the_key_and_keeps_structured_output_models(monkeypatch):
    calls = []
    catalogue = {"data": [{"id": "openai/gpt-5"}, {"id": "anthropic/claude-opus-5.5"},
                          {"id": "anthropic/claude-opus-5.5:batch"}, {"id": "meta-llama/llama-4:free"}]}

    def get(url, headers=None, params=None, timeout=None):
        calls.append((url, headers, params))
        if url.endswith("/key"):
            return _Resp(200 if headers["Authorization"] == "Bearer sk-or-good" else 401)
        return _Resp(200, catalogue)

    monkeypatch.setattr(httpx, "get", get)
    with pytest.raises(LLMError, match="Add the OpenRouter API key"):
        OpenRouterProvider(ProviderConfig(provider="openrouter")).list_models()
    with pytest.raises(LLMError, match="rejected the API key"):
        OpenRouterProvider(ProviderConfig(provider="openrouter", api_key="sk-or-bad")).list_models()
    models = OpenRouterProvider(ProviderConfig(provider="openrouter", api_key="sk-or-good")).list_models()
    assert models == ["anthropic/claude-opus-5.5", "meta-llama/llama-4:free", "openai/gpt-5"]
    url, headers, params = calls[-1]
    assert url == "https://openrouter.ai/api/v1/models" and headers is None  # the key goes only to /key
    assert params == {"supported_parameters": "structured_outputs"}


def test_an_unreachable_openrouter_is_an_llm_error(monkeypatch):
    def get(*a, **k):
        raise httpx.ConnectError("no route")
    monkeypatch.setattr(httpx, "get", get)
    with pytest.raises(LLMError, match="Could not reach OpenRouter"):
        OpenRouterProvider(ProviderConfig(provider="openrouter", api_key="sk-or-key")).list_models()


def test_the_log_records_the_openrouter_model(fake_sdk):
    from automl_studio import storage
    p = OpenRouterProvider(ProviderConfig(provider="openrouter", model="openai/gpt-5", api_key="sk-or-key"))
    llm.ask(p, "sys", "prompt", feedback.Rewrite, log_name="t")
    entry = json.loads(next((storage.home() / "llm_log").glob("*.json")).read_text(encoding="utf-8"))
    assert (entry["provider"], entry["model"]) == ("openrouter", "openai/gpt-5")
    assert "sk-or-key" not in json.dumps(entry)


def test_the_hosted_demo_offers_every_provider():
    # The hosted demo shows settings recorded into fixtures.json, not the live server's, so a new provider is
    # missing there until the fixture is updated (record_demo.py, or just its settings).
    from pathlib import Path
    fixtures = Path(llm.__file__).parent / "web" / "src" / "demo" / "fixtures.json"
    demo = json.loads(fixtures.read_text(encoding="utf-8"))["settings"]
    assert [p["name"] for p in demo["providers"]] == list(llm.PROVIDERS)
    assert sorted(demo["keys"]) == sorted(llm.PROVIDERS) and not any(demo["keys"].values())
