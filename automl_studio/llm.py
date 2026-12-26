"""One small interface over several LLM vendors: Anthropic, OpenAI, Google Gemini, OpenRouter, and local Ollama or
LM Studio.

Every feature needs the same thing from a model: a JSON object that matches a schema. Each provider uses its
vendor's native structured-output mode; the result is then validated with pydantic, and a failed validation is
sent back once with the error so the model can correct itself.

Vendor SDKs are optional imports: install only the ones you use (`anthropic`, `openai`, `google-genai`); OpenRouter
uses the `openai` SDK.
Ollama and LM Studio are called over their local HTTP APIs with httpx. Google Antigravity, Claude Code and Codex
are used through their own command-line programs, signed in with the user's subscription (see cli_llm).
"""
from __future__ import annotations

import copy
import json
import os
import time
from dataclasses import dataclass, field
from urllib.parse import urlparse
from typing import Type

from pydantic import BaseModel, ValidationError

from . import storage


class LLMError(RuntimeError):
    """A provider is missing, misconfigured, refused, or returned something unusable."""


# ----------------------------------------------------------------------------- JSON schema helpers
def strict_schema(model: Type[BaseModel]) -> dict:
    """Pydantic schema made acceptable to every vendor's strict mode: $refs inlined, every object closed
    (additionalProperties: false) with all properties required. Optional fields are expressed as nullable."""
    schema = model.model_json_schema()
    defs = schema.pop("$defs", {})

    def walk(node):
        if isinstance(node, dict):
            if "$ref" in node:
                return walk(copy.deepcopy(defs[node["$ref"].split("/")[-1]]))
            node = {k: walk(v) for k, v in node.items() if k not in ("title", "default")}
            if node.get("type") == "object" and "properties" in node:
                node["additionalProperties"] = False
                node["required"] = list(node["properties"])
            return node
        if isinstance(node, list):
            return [walk(v) for v in node]
        return node
    return walk(schema)


# ----------------------------------------------------------------------------- providers
def is_this_computer(url: str | None) -> bool:
    """True for an address on this machine (localhost or a loopback IP). A model server anywhere else, even on the
    home or office network, receives what is sent to it, so it is not "local" where privacy is concerned."""
    import ipaddress
    host = (urlparse(url or "").hostname or "").lower()
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def is_cloud_model(model: str | None) -> bool:
    """True for an Ollama cloud model ("gpt-oss:120b-cloud", "glm-4.6:cloud"): the Ollama on this computer passes
    the prompts for it on to ollama.com."""
    tag = str(model or "").strip().lower().rpartition(":")[2] if ":" in str(model or "") else ""
    return tag == "cloud" or tag.endswith("-cloud")


def on_this_computer(provider) -> bool:
    """Does this provider keep prompts on this computer? Only Ollama and LM Studio at a loopback address, and not
    with a cloud model of Ollama's. A CLI provider runs a program here, but that program sends the prompt to its
    vendor."""
    if getattr(provider, "kind", None) == "cli" or is_cloud_model(getattr(provider, "model", None)):
        return False
    base = getattr(provider, "base", None)
    return isinstance(base, str) and is_this_computer(base)


@dataclass
class ProviderConfig:
    provider: str
    model: str = ""
    api_key: str | None = None
    base_url: str | None = None
    extra: dict = field(default_factory=dict)


class Provider:
    name = ""
    title = ""
    default_model = ""
    env_key: str | None = None
    needs_key = True
    kind = "api"  # "api": a vendor's API with a key; "local": a model server; "cli": a signed-in CLI (cli_llm)

    def __init__(self, cfg: ProviderConfig):
        self.cfg = cfg
        self.model = cfg.model or self.default_model

    def complete_json(self, system: str, prompt: str, schema: dict, max_tokens: int, effort: str) -> str:
        raise NotImplementedError

    def list_models(self) -> list[str]:
        raise NotImplementedError


class AnthropicProvider(Provider):
    name, title, default_model, env_key = "anthropic", "Anthropic Claude", "claude-opus-5-5", "ANTHROPIC_API_KEY"
    # models that accept server-side refusal fallbacks (fallbacks="default")
    FALLBACK_MODELS = {"claude-opus-5-5", "claude-opus-5", "claude-fable-5-2", "claude-fable-5-1", "claude-sonnet-5-5"}

    def _client(self):
        try:
            import anthropic
        except ImportError as e:
            raise LLMError("Install the Anthropic SDK: pip install anthropic") from e
        # With no key given, the SDK resolves ANTHROPIC_API_KEY or an `ant auth login` profile itself.
        return anthropic, anthropic.Anthropic(api_key=self.cfg.api_key) if self.cfg.api_key else anthropic.Anthropic()

    def complete_json(self, system, prompt, schema, max_tokens, effort):
        anthropic, client = self._client()
        kwargs = dict(model=self.model, max_tokens=max_tokens, system=system,
                      messages=[{"role": "user", "content": prompt}],
                      output_config={"effort": effort, "format": {"type": "json_schema", "schema": schema}})
        if self.model in self.FALLBACK_MODELS:
            kwargs.update(betas=["server-side-fallback-2026-07-01"], fallbacks="default")
        try:
            resp = client.beta.messages.create(**kwargs) if "betas" in kwargs else client.messages.create(**kwargs)
        except anthropic.AuthenticationError as e:
            raise LLMError("Anthropic rejected the API key.") from e
        except anthropic.NotFoundError as e:
            raise LLMError(f"Anthropic does not know the model {self.model!r}.") from e
        except anthropic.RateLimitError as e:
            raise LLMError("Anthropic rate limit reached; try again in a minute.") from e
        except anthropic.APIStatusError as e:
            raise LLMError(f"Anthropic API error {e.status_code}: {e.message}") from e
        except anthropic.APIConnectionError as e:
            raise LLMError("Could not reach the Anthropic API.") from e
        if resp.stop_reason == "refusal":
            detail = getattr(getattr(resp, "stop_details", None), "explanation", None)
            raise LLMError(f"Claude declined this request{': ' + detail if detail else ''}.")
        if resp.stop_reason == "max_tokens":
            raise LLMError("The answer was cut off (max_tokens).")
        text = next((b.text for b in resp.content if b.type == "text"), None)
        if text is None:  # e.g. only thinking blocks, or an empty answer
            raise LLMError(f"Claude returned no text (stop reason: {resp.stop_reason}).")
        return text

    def list_models(self):
        _, client = self._client()
        return [m.id for m in client.models.list()]


class OpenAIProvider(Provider):
    name, title, default_model, env_key = "openai", "OpenAI", "gpt-5", "OPENAI_API_KEY"
    api_base: str | None = None  # None: the SDK's default (api.openai.com, or OPENAI_BASE_URL)

    def _client(self):
        try:
            import openai
        except ImportError as e:
            raise LLMError("Install the OpenAI SDK: pip install openai") from e
        key = self.cfg.api_key or os.environ.get(self.env_key)
        if not key:  # the SDK would fall back to OPENAI_API_KEY, which for OpenRouter is another vendor's key
            raise LLMError(f"Add the {self.title} API key in Settings.")
        return openai, openai.OpenAI(api_key=key, base_url=self.api_base)

    def _extra_body(self) -> dict | None:
        return None

    def complete_json(self, system, prompt, schema, max_tokens, effort):
        openai, client = self._client()
        try:
            resp = client.chat.completions.create(
                model=self.model, max_completion_tokens=max_tokens,
                messages=[{"role": "system", "content": system}, {"role": "user", "content": prompt}],
                response_format={"type": "json_schema",
                                 "json_schema": {"name": "result", "schema": schema, "strict": True}},
                extra_body=self._extra_body())
        except openai.AuthenticationError as e:
            raise LLMError(f"{self.title} rejected the API key.") from e
        except openai.APIStatusError as e:
            raise LLMError(f"{self.title} API error {e.status_code}: {e.message}") from e
        except openai.APIConnectionError as e:
            raise LLMError(f"Could not reach the {self.title} API.") from e
        if not getattr(resp, "choices", None):  # OpenRouter can answer 200 with an error object and no choices
            detail = (getattr(resp, "model_extra", None) or {}).get("error") or {}
            raise LLMError(f"{self.title} returned no answer"
                           f"{': ' + str(detail.get('message', detail))[:300] if detail else ''}.")
        choice = resp.choices[0]
        if getattr(choice.message, "refusal", None):
            raise LLMError(f"The model declined: {choice.message.refusal}")
        if choice.finish_reason == "length":
            raise LLMError("The answer was cut off (max tokens).")
        if choice.message.content is None:  # e.g. a content filter, or only tool calls
            raise LLMError(f"The model returned no text (finish reason: {choice.finish_reason}).")
        return choice.message.content

    def list_models(self):
        _, client = self._client()
        return sorted(m.id for m in client.models.list().data)


class OpenRouterProvider(OpenAIProvider):
    """OpenRouter (openrouter.ai): one key for models from many vendors, over an OpenAI-compatible API.

    Model names carry the vendor, e.g. ``anthropic/claude-opus-5.5`` or ``openai/gpt-5``. Requests are routed only
    to hosts that support every parameter sent (``require_parameters``), so the JSON schema is never silently
    dropped by a host without structured output."""
    name, title, default_model, env_key = ("openrouter", "OpenRouter", "anthropic/claude-opus-5.5",
                                           "OPENROUTER_API_KEY")
    api_base = "https://openrouter.ai/api/v1"

    def _extra_body(self):
        return {"provider": {"require_parameters": True}}

    def list_models(self):
        """Models that support structured output. Batch variants (``:batch``) are left out: they do not answer
        in the same request. The catalogue is public, so the key is checked first (``/key``); otherwise "Test
        connection" would pass with a wrong key."""
        import httpx
        key = self.cfg.api_key or os.environ.get(self.env_key)
        if not key:
            raise LLMError("Add the OpenRouter API key in Settings.")
        try:
            r = httpx.get(f"{self.api_base}/key", headers={"Authorization": f"Bearer {key}"}, timeout=20)
            if r.status_code == 401:
                raise LLMError("OpenRouter rejected the API key.")
            r.raise_for_status()
            r = httpx.get(f"{self.api_base}/models", params={"supported_parameters": "structured_outputs"},
                          timeout=20)
            r.raise_for_status()
        except httpx.HTTPError as e:
            raise LLMError(f"Could not reach OpenRouter: {e}") from e
        return sorted(m["id"] for m in r.json().get("data", []) if not m["id"].endswith(":batch"))


class GeminiProvider(Provider):
    name, title, default_model, env_key = "gemini", "Google Gemini", "gemini-2.5-pro", "GEMINI_API_KEY"

    def _client(self):
        try:
            from google import genai
            from google.genai import types
        except ImportError as e:
            raise LLMError("Install the Google Gen AI SDK: pip install google-genai") from e
        key = self.cfg.api_key or os.environ.get(self.env_key) or os.environ.get("GOOGLE_API_KEY")
        return genai.Client(api_key=key), types

    def complete_json(self, system, prompt, schema, max_tokens, effort):
        client, types = self._client()
        try:
            resp = client.models.generate_content(
                model=self.model, contents=prompt,
                config=types.GenerateContentConfig(system_instruction=system, max_output_tokens=max_tokens,
                                                   response_mime_type="application/json",
                                                   response_json_schema=schema))
        except Exception as e:  # the SDK raises google.genai.errors.APIError subclasses
            raise LLMError(f"Gemini API error: {str(e)[:300]}") from e
        if not resp.text:
            raise LLMError("Gemini returned no text (blocked or cut off).")
        return resp.text

    def list_models(self):
        client, _ = self._client()
        return sorted(m.name.removeprefix("models/") for m in client.models.list())


class OllamaProvider(Provider):
    name, title, default_model, needs_key, kind = "ollama", "Ollama (local)", "", False, "local"

    @property
    def base(self):
        return (self.cfg.base_url or "http://localhost:11434").rstrip("/")

    def complete_json(self, system, prompt, schema, max_tokens, effort):
        import httpx
        if not self.model:
            raise LLMError("Choose an Ollama model first (Settings).")
        try:
            r = httpx.post(f"{self.base}/api/chat", timeout=600, json=dict(
                model=self.model, stream=False, format=schema, options={"num_predict": max_tokens},
                messages=[{"role": "system", "content": system}, {"role": "user", "content": prompt}]))
            r.raise_for_status()
        except httpx.HTTPError as e:
            raise LLMError(f"Could not get an answer from Ollama at {self.base}: {e}") from e
        try:
            return r.json()["message"]["content"]
        except (ValueError, KeyError, IndexError, TypeError) as e:
            raise LLMError(f"{self.title} answered in an unexpected form: {r.text[:200]}") from e

    def list_models(self):
        import httpx
        try:
            r = httpx.get(f"{self.base}/api/tags", timeout=10)
            r.raise_for_status()
        except httpx.HTTPError as e:
            raise LLMError(f"Ollama is not reachable at {self.base}. Is it running?") from e
        return sorted(m["name"] for m in r.json().get("models", []))


class LMStudioProvider(Provider):
    """LM Studio's local server (OpenAI-compatible API, structured output through ``response_format``)."""
    name, title, default_model, needs_key, kind = "lmstudio", "LM Studio (local)", "", False, "local"

    @property
    def base(self):
        return (self.cfg.base_url or "http://localhost:1234").rstrip("/")

    def complete_json(self, system, prompt, schema, max_tokens, effort):
        import httpx
        if not self.model:
            raise LLMError("Choose an LM Studio model first (Settings).")
        try:
            r = httpx.post(f"{self.base}/v1/chat/completions", timeout=1800, json=dict(
                model=self.model, max_tokens=max_tokens, temperature=0.2, stream=False,
                messages=[{"role": "system", "content": system}, {"role": "user", "content": prompt}],
                response_format={"type": "json_schema",
                                 "json_schema": {"name": "result", "strict": True, "schema": schema}}))
            r.raise_for_status()
        except httpx.HTTPError as e:
            raise LLMError(f"Could not get an answer from LM Studio at {self.base}: {e}") from e
        try:
            choice = r.json()["choices"][0]
            if choice.get("finish_reason") == "length":
                raise LLMError("The answer was cut off (max tokens).")
            return choice["message"]["content"]
        except (ValueError, KeyError, IndexError, TypeError, AttributeError) as e:
            raise LLMError(f"{self.title} answered in an unexpected form: {r.text[:200]}") from e

    def list_models(self):
        import httpx
        try:
            r = httpx.get(f"{self.base}/v1/models", timeout=10)
            r.raise_for_status()
        except httpx.HTTPError as e:
            raise LLMError(f"LM Studio is not reachable at {self.base}. Start its local server "
                           "(Developer tab, or `lms server start`).") from e
        return sorted(m["id"] for m in r.json().get("data", []) if "embed" not in m["id"].lower())


PROVIDERS: dict[str, type[Provider]] = {p.name: p for p in (AnthropicProvider, OpenAIProvider, GeminiProvider,
                                                            OpenRouterProvider, OllamaProvider, LMStudioProvider)}
from . import cli_llm  # noqa: E402,F401 - adds the CLI providers to PROVIDERS; it builds on Provider above


def make_provider(cfg: ProviderConfig) -> Provider:
    if cfg.provider not in PROVIDERS:
        raise LLMError(f"Unknown provider {cfg.provider!r}")
    return PROVIDERS[cfg.provider](cfg)


# ----------------------------------------------------------------------------- the one call every feature uses
def ask(provider: Provider, system: str, prompt: str, output: Type[BaseModel], *, max_tokens: int = 16000,
        effort: str = "medium", log_name: str = "call", log_prompt: str | None = None) -> BaseModel:
    """Ask for a JSON object matching ``output``; validate; retry once with the validation error.

    ``log_prompt`` is what the log on disk keeps instead of ``prompt``, for a prompt that holds text which must not
    be stored (see feedback.anonymise)."""
    schema = strict_schema(output)
    correction = ""
    last_error = None
    for attempt in range(2):
        t0 = time.time()
        text = provider.complete_json(system, prompt + correction, schema, max_tokens, effort)
        _log(log_name, provider, system, (prompt if log_prompt is None else log_prompt) + correction, text,
             time.time() - t0)
        if not isinstance(text, str):  # a provider with no check of its own, e.g. a local server sending null
            raise LLMError(f"{provider.title or provider.name} returned no text.")
        try:
            return output.model_validate(json.loads(text))
        except (ValueError, ValidationError) as e:
            last_error = e
            correction = ("\n\nYour previous answer did not match the required JSON schema:\n"
                          f"{str(e)[:2000]}\nReturn only a corrected JSON object.")
    raise LLMError(f"The model's answer did not match the expected format: {str(last_error)[:300]}")


def _log(name, provider, system, prompt, text, seconds):
    """Every LLM call is kept with its prompt and answer, so results can be audited and reproduced. ``prompt`` is
    what the caller lets the log keep (see ``log_prompt`` of ``ask``)."""
    path = storage.home() / "llm_log" / f"{storage.new_id(name)}.json"
    storage.write_json(path, dict(provider=provider.name, model=provider.model, seconds=round(seconds, 2),
                                  system=system, prompt=prompt, response=text))
