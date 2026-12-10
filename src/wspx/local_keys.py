"""Provider keys for local mode, in the OS keychain (macOS Keychain, Windows Credential
Manager, the Secret Service on Linux) through ``keyring``; never in a file.

``openai-compatible`` endpoints (a local open model served by Ollama, LM Studio, llama.cpp,
vLLM, vLLM-Metal or SGLang) are a name and a URL, which are not secret: they are kept in
``compat.json`` in the data folder, and an endpoint's optional key in the keychain. Only the
local gateway reads either, as only the gateway holds keys in the cloud.
"""

from __future__ import annotations

import contextlib
import json
import re
from typing import Any

from wspx.errors import WspxError
from wspx.paths import data_dir

SERVICE = "wspx"
PROVIDERS = ("anthropic", "openai", "google", "hf-router")
PRESETS = {
    "ollama": "http://127.0.0.1:11434/v1",
    "lmstudio": "http://127.0.0.1:1234/v1",
    "llamacpp": "http://127.0.0.1:8080/v1",
    "vllm": "http://127.0.0.1:8000/v1",
    "sglang": "http://127.0.0.1:30000/v1",
}
"""Where each local server listens by default (``vllm`` covers vLLM-Metal: both run
``vllm serve``)."""
NAME = re.compile(r"^[a-z0-9_]{1,40}$")


ENV_HINT = "or set ANTHROPIC_API_KEY and the like in the environment"


def _keyring() -> Any:
    try:
        import keyring
    except ImportError as exc:
        raise WspxError(
            f"local keys live in the OS keychain: pip install 'wspx[local]' ({ENV_HINT})"
        ) from exc
    return keyring


def _keychain_error() -> type[Exception]:
    """What ``keyring`` raises when there is no usable keychain (a headless Linux)."""
    try:
        from keyring.errors import KeyringError
    except ImportError:
        return RuntimeError
    return KeyringError


def _get(ring: Any, name: str) -> str | None:
    """A stored value; ``None`` when absent or the keychain cannot be read."""
    try:
        value = ring.get_password(SERVICE, name)
    except _keychain_error():
        return None
    return str(value) if value else None


def set_key(provider: str, value: str) -> None:
    if provider not in PROVIDERS:
        raise WspxError(f"{provider!r}: expected one of {', '.join(PROVIDERS)}")
    _store(provider, value)


def _store(name: str, value: str) -> None:
    try:
        _keyring().set_password(SERVICE, name, value)
    except _keychain_error() as exc:
        raise WspxError(f"this machine has no usable keychain ({exc}); {ENV_HINT}") from exc


def _delete(name: str) -> bool:
    ring = _keyring()
    if _get(ring, name) is None:
        return False
    try:
        ring.delete_password(SERVICE, name)
    except _keychain_error() as exc:
        raise WspxError(f"could not remove {name} from the keychain: {exc}") from exc
    return True


def remove_key(provider: str) -> bool:
    return _delete(provider)


def keys() -> dict[str, str]:
    """The provider keys in the keychain (none when there is no usable keychain)."""
    try:
        ring = _keyring()
    except WspxError:
        return {}
    out = {}
    for provider in PROVIDERS:
        value = _get(ring, provider)
        if value:
            out[provider] = value
    return out


def _compat_file() -> Any:
    return data_dir() / "compat.json"


def set_compat(name: str, url: str | None = None, key: str | None = None) -> str:
    """Name a local endpoint (its preset URL when none is given); returns its URL."""
    if not NAME.match(name):
        raise WspxError(f"{name!r}: endpoint names are lowercase letters, digits and _")
    url = url or PRESETS.get(name)
    if not url:
        raise WspxError(f"no preset for {name!r} (presets: {', '.join(PRESETS)}); pass --url")
    if not re.match(r"^https?://", url):
        raise WspxError(f"{url!r}: expected an http(s) URL")
    endpoints = _read()
    endpoints[name] = url
    path = _compat_file()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(endpoints, indent=2) + "\n")
    if key:
        _store(f"compat:{name}", key)
    return url


def remove_compat(name: str) -> bool:
    endpoints = _read()
    if name not in endpoints:
        return False
    del endpoints[name]
    _compat_file().write_text(json.dumps(endpoints, indent=2) + "\n")
    with contextlib.suppress(WspxError):
        _delete(f"compat:{name}")
    return True


def compat() -> dict[str, tuple[str, str | None]]:
    """Named endpoints: URL and optional key."""
    endpoints = _read()
    try:
        ring: Any = _keyring()
    except WspxError:
        ring = None
    return {
        name: (url, _get(ring, f"compat:{name}") if ring else None)
        for name, url in endpoints.items()
    }


def compat_urls() -> dict[str, str]:
    """Named endpoints' URLs, without reading their keys."""
    return _read()


def _read() -> dict[str, str]:
    path = _compat_file()
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text())
    except ValueError:
        return {}
    return {str(k): str(v) for k, v in data.items()} if isinstance(data, dict) else {}
