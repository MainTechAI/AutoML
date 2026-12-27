"""Studio settings. API keys go to the OS keychain when `keyring` is installed, otherwise to a file readable
only by the current user. Keys are never returned to the browser in full, logged, or written to run files."""
from __future__ import annotations

import copy
import os
import stat

from . import storage
from . import cli_llm
from .llm import PROVIDERS, ProviderConfig, is_cloud_model, is_this_computer

DEFAULTS = dict(provider="anthropic", models={}, ollama_url="http://localhost:11434",
                lmstudio_url="http://localhost:1234", share_samples=False,
                auto_update=True)  # ask GitHub for a newer version, and (desktop app) download it: see updates.py
SERVICE = "automl-studio"


def _settings_path():
    return storage.home() / "settings.json"


def _secrets_path():
    return storage.home() / "secrets.json"


def load() -> dict:
    data = copy.deepcopy(DEFAULTS)  # save() changes "models" in place
    data.update(storage.read_json(_settings_path(), {}) or {})
    if data["provider"] not in PROVIDERS:  # saved by a version that had another one
        data["provider"] = DEFAULTS["provider"]
    return data


def _server_url(value) -> str:
    """The address of a model server (Ollama, LM Studio) as it is saved: http or https with a host, and nothing
    else. Prompts are sent there, so a typo or a pasted ``file:`` or ``javascript:`` address is refused here."""
    from urllib.parse import urlparse
    url = str(value or "").strip().rstrip("/")
    parts = urlparse(url)
    if parts.scheme not in ("http", "https") or not parts.hostname or parts.username or parts.password:
        raise ValueError("Use an address like http://localhost:11434 (http or https, no user name or password).")
    return url


def save(update: dict) -> dict:
    data = load()
    for k in ("provider", "share_samples"):
        if k in update:
            data[k] = update[k]
    if "auto_update" in update:
        data["auto_update"] = bool(update["auto_update"])
    for k in ("ollama_url", "lmstudio_url"):
        if k in update:
            data[k] = _server_url(update[k]) if str(update[k] or "").strip() else DEFAULTS[k]  # empty: the default
    if "models" in update and isinstance(update["models"], dict):
        data["models"].update({k: str(v) for k, v in update["models"].items() if k in PROVIDERS})
    if data["provider"] not in PROVIDERS:
        raise ValueError(f"unknown provider {data['provider']!r}")
    storage.write_json(_settings_path(), data)
    return data


def _keyring():
    try:
        import keyring
        from keyring.backends import fail
        # Without a keychain (many Linux servers) keyring gives a backend whose every call raises.
        return None if isinstance(keyring.get_keyring(), fail.Keyring) else keyring
    except Exception:  # noqa: BLE001 - not installed, or no usable backend
        return None


def set_key(provider: str, key: str | None) -> None:
    if provider not in PROVIDERS:
        raise ValueError(f"unknown provider {provider!r}")
    if PROVIDERS[provider].kind == "cli":
        raise ValueError(f"{PROVIDERS[provider].title} uses no API key: sign in to it from Settings.")
    kr = _keyring()
    if kr is not None:
        if key:
            kr.set_password(SERVICE, provider, key)
        else:
            try:
                kr.delete_password(SERVICE, provider)
            except Exception:  # noqa: BLE001
                pass
        return
    secrets = storage.read_json(_secrets_path(), {}) or {}
    if key:
        secrets[provider] = key
    else:
        secrets.pop(provider, None)
    storage.write_json(_secrets_path(), secrets, mode=0o600)
    try:
        os.chmod(_secrets_path(), stat.S_IRUSR | stat.S_IWUSR)
    except OSError:
        pass


def get_key(provider: str) -> str | None:
    if PROVIDERS[provider].kind == "cli":
        return None  # the CLI keeps its own sign-in; the studio never reads it
    kr = _keyring()
    if kr is None:
        key = (storage.read_json(_secrets_path(), {}) or {}).get(provider)
    else:
        try:
            key = kr.get_password(SERVICE, provider)
        except Exception:  # noqa: BLE001 - a locked keychain: no key for now, but Settings must still open
            key = None
    env = PROVIDERS[provider].env_key
    return key or (os.environ.get(env) if env else None)


def public(data: dict | None = None) -> dict:
    """Settings as the browser may see them: which keys exist, never the keys."""
    data = data or load()
    keys = {}
    for name, cls in PROVIDERS.items():
        k = get_key(name)
        keys[name] = None if not k else ("…" + k[-4:] if len(k) > 8 else "set")
    # which providers keep prompts on this computer: Ollama or LM Studio, only at a localhost address and not with
    # one of Ollama's cloud models
    local = [n for n in ("ollama", "lmstudio") if is_this_computer(data.get(f"{n}_url"))
             and not is_cloud_model((data.get("models") or {}).get(n))]
    return dict(data, keys=keys, keychain=_keyring() is not None, local_providers=local,
                providers=[_describe(n, c) for n, c in PROVIDERS.items()])


def _describe(name, cls) -> dict:
    """A provider as the Settings page lists it. Nothing is run here: a CLI's sign-in state is asked for separately
    (/api/llm/cli), for the provider shown only."""
    entry = dict(name=name, title=cls.title, default_model=cls.default_model, needs_key=cls.needs_key, kind=cls.kind)
    if cls.kind == "cli":
        entry.update(cli_llm.describe(cls))
    return entry


def provider_config(name: str | None = None) -> ProviderConfig:
    data = load()
    name = name or data["provider"]
    return ProviderConfig(provider=name, model=data["models"].get(name, ""), api_key=get_key(name),
                          base_url=data.get(f"{name}_url") if name in ("ollama", "lmstudio") else None)
