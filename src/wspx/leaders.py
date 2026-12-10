"""Whether an open model on a local server can lead a session (``wspx doctor``).

A leader needs OpenAI-style tool calls and a context that holds wspx's tools and their
results: the tool schemas and the system prompt alone are about 13,000 tokens. A server
that cuts the prompt to a short context (Ollama's default is 4,096 tokens) drops the tools
without an error, and the model answers in text.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

import httpx

MIN_CONTEXT = 32_768
"""Tokens a leader's context should hold: wspx's tools and prompt, and room for results."""
PING = {
    "type": "function",
    "function": {
        "name": "ping",
        "description": "Answer a ping. Call it whenever you are asked to ping.",
        "parameters": {
            "type": "object",
            "properties": {"x": {"type": "integer"}},
            "required": ["x"],
        },
    },
}
CONTEXT_FIELDS = ("max_model_len", "context_length", "loaded_context_length", "max_context_length")


@dataclass
class LeaderCheck:
    model: str
    tool_calls: bool | None
    """Whether it called the tool (``None``: the server did not answer)."""
    context: int | None
    """Tokens the server holds in context for it, when the server says."""
    detail: str = ""

    def describe(self) -> str:
        if self.tool_calls is None:
            tools = f"did not answer ({self.detail})"
        elif self.tool_calls:
            tools = "tool calls ok"
        else:
            tools = f"no tool call ({self.detail or 'it answered in text'})"
        if self.context is None:
            ctx = "context unknown"
        elif self.context < MIN_CONTEXT:
            ctx = (
                f"context {self.context:,} tokens: too short, wspx's tools and first results "
                f"need about {MIN_CONTEXT:,}; raise the server's context length"
            )
        else:
            ctx = f"context {self.context:,} tokens"
        return f"{self.model}: {tools} · {ctx}"

    @property
    def ok(self) -> bool:
        return bool(self.tool_calls) and (self.context is None or self.context >= MIN_CONTEXT)


def _root(url: str) -> str:
    base = url.rstrip("/")
    return base[: -len("/v1")] if base.endswith("/v1") else base


def context_length(
    client: httpx.Client, url: str, model: str, models: list[dict[str, Any]]
) -> int | None:
    """The context the server gives ``model``: from its model list (vLLM, vLLM-Metal,
    SGLang, LM Studio), else from llama.cpp's ``/props``, Ollama's ``/api/ps`` (models it
    has loaded) or LM Studio's ``/api/v0/models``."""
    for entry in models:
        if entry.get("id") == model:
            for name in CONTEXT_FIELDS:
                if isinstance(entry.get(name), int):
                    return int(entry[name])
    root = _root(url)
    for path, read in (
        ("/props", _llamacpp),
        ("/api/ps", _ollama),
        ("/api/v0/models", _lmstudio),
    ):
        try:
            r = client.get(root + path, timeout=3)
            if r.status_code != 200:
                continue
            found = read(r.json(), model)
        except (httpx.HTTPError, ValueError, AttributeError, TypeError):
            continue
        if found is not None:
            return found
    return None


def _llamacpp(data: Any, model: str) -> int | None:
    settings = data.get("default_generation_settings") or {}
    n = settings.get("n_ctx", data.get("n_ctx"))
    return int(n) if isinstance(n, int) else None


def _ollama(data: Any, model: str) -> int | None:
    for entry in data.get("models") or []:
        if model in (entry.get("name"), entry.get("model")) and isinstance(
            entry.get("context_length"), int
        ):
            return int(entry["context_length"])
    return None


def _lmstudio(data: Any, model: str) -> int | None:
    for entry in data.get("data") or []:
        if entry.get("id") == model:
            for name in ("loaded_context_length", "max_context_length"):
                if isinstance(entry.get(name), int):
                    return int(entry[name])
    return None


def tool_call(
    client: httpx.Client, url: str, model: str, *, timeout: float
) -> tuple[bool | None, str]:
    """Whether ``model`` calls a tool it is asked to call."""
    body = {
        "model": model,
        "messages": [{"role": "user", "content": "Ping with x=1, using the ping tool."}],
        "tools": [PING],
        "tool_choice": "auto",
        "max_tokens": 256,
        "temperature": 0,
    }
    try:
        r = client.post(url.rstrip("/") + "/chat/completions", json=body, timeout=timeout)
        if r.status_code != 200:
            return False, f"HTTP {r.status_code}: {r.text[:160]}"
        message = r.json()["choices"][0]["message"]
    except httpx.TimeoutException:
        return None, f"no answer in {timeout:.0f}s"
    except (httpx.HTTPError, ValueError, KeyError, IndexError, TypeError) as exc:
        return None, type(exc).__name__
    calls = message.get("tool_calls") or []
    for call in calls:
        fn = call.get("function") or {}
        if fn.get("name") == "ping":
            try:
                args = json.loads(fn.get("arguments") or "{}")
            except ValueError:
                return False, "it called ping with arguments that are not JSON"
            return True, "" if args.get("x") == 1 else f"arguments {args}"
    return False, "it answered in text" if not calls else "it called another tool"


def check_endpoint(
    url: str,
    key: str | None = None,
    *,
    client: httpx.Client | None = None,
    limit: int = 5,
    timeout: float = 120.0,
) -> tuple[list[str], list[LeaderCheck]]:
    """The models a server serves, and each one's check (the first ``limit``)."""
    own = client is None
    client = client or httpx.Client(headers={"Authorization": f"Bearer {key}"} if key else {})
    try:
        r = client.get(url.rstrip("/") + "/models", timeout=5)
        r.raise_for_status()
        models = [m for m in r.json().get("data", []) if isinstance(m, dict)]
        ids = [str(m.get("id")) for m in models]
        checks = []
        for model in ids[:limit]:
            ok, detail = tool_call(client, url, model, timeout=timeout)
            checks.append(
                LeaderCheck(model, ok, context_length(client, url, model, models), detail)
            )
        return ids, checks
    finally:
        if own:
            client.close()
