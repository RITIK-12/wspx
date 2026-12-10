"""``wspx doctor``'s check of local leaders: a tool call, and a context that holds wspx's
tools, read from whichever server it is (vLLM, Ollama, llama.cpp, LM Studio)."""

from __future__ import annotations

import json
import re
from typing import Any

import httpx
import pytest

from wspx import leaders

URL = "http://127.0.0.1:9/v1"


def server(
    models: list[dict[str, Any]],
    *,
    calls: bool = True,
    extra: dict[str, Any] | None = None,
    slow: bool = False,
) -> httpx.Client:
    def handle(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/v1/models":
            return httpx.Response(200, json={"data": models})
        if path == "/v1/chat/completions":
            if slow:
                raise httpx.ReadTimeout("slow", request=request)
            body = json.loads(request.content)
            assert body["tools"][0]["function"]["name"] == "ping"
            if calls:
                call = {"function": {"name": "ping", "arguments": '{"x": 1}'}, "id": "c1"}
                message: dict[str, Any] = {"role": "assistant", "tool_calls": [call]}
            else:
                message = {"role": "assistant", "content": "pong"}
            return httpx.Response(200, json={"choices": [{"message": message}]})
        if extra and path in extra:
            return httpx.Response(200, json=extra[path])
        return httpx.Response(404, json={})

    return httpx.Client(transport=httpx.MockTransport(handle))


def test_vllm_says_its_context_in_the_model_list() -> None:
    client = server([{"id": "qwen", "max_model_len": 40960}])
    ids, checks = leaders.check_endpoint(URL, client=client)
    assert ids == ["qwen"]
    assert checks[0].ok
    assert checks[0].describe() == "qwen: tool calls ok · context 40,960 tokens"


def test_ollama_at_its_default_context_drops_the_tools() -> None:
    ps = {"models": [{"name": "qwen3:8b", "model": "qwen3:8b", "context_length": 4096}]}
    client = server([{"id": "qwen3:8b"}], calls=False, extra={"/api/ps": ps})
    _, [check] = leaders.check_endpoint(URL, client=client)
    assert not check.ok
    assert check.context == 4096
    text = check.describe()
    assert "no tool call (it answered in text)" in text
    assert "context 4,096 tokens: too short" in text
    assert "raise the server's context length" in text


@pytest.mark.parametrize(
    ("path", "data", "expected"),
    [
        ("/props", {"default_generation_settings": {"n_ctx": 8192}}, 8192),
        ("/api/v0/models", {"data": [{"id": "m", "loaded_context_length": 65536}]}, 65536),
        ("/api/ps", {"models": [{"name": "other", "context_length": 9}]}, None),
    ],
)
def test_context_from_each_server(path: str, data: dict[str, Any], expected: int | None) -> None:
    client = server([{"id": "m"}], extra={path: data})
    _, [check] = leaders.check_endpoint(URL, client=client)
    assert check.context == expected
    if expected is None:
        assert "context unknown" in check.describe()
        assert check.ok  # unknown is not a failure


def test_a_server_that_does_not_answer_in_time() -> None:
    client = server([{"id": "big"}], slow=True)
    _, [check] = leaders.check_endpoint(URL, client=client, timeout=1)
    assert check.tool_calls is None
    assert check.describe().startswith("big: did not answer (no answer in 1s)")


def test_only_the_first_models_are_checked() -> None:
    client = server([{"id": f"m{i}", "max_model_len": 65536} for i in range(7)])
    ids, checks = leaders.check_endpoint(URL, client=client, limit=5)
    assert len(ids) == 7
    assert [c.model for c in checks] == ["m0", "m1", "m2", "m3", "m4"]


def test_doctor_says_which_leaders_fail(monkeypatch: pytest.MonkeyPatch) -> None:
    from typer.testing import CliRunner

    from wspx import local_keys
    from wspx.cli import config as cli_config
    from wspx.cli.main import app

    monkeypatch.setattr(local_keys, "compat", lambda: {"ollama": (URL, None)})
    monkeypatch.setattr(
        leaders,
        "check_endpoint",
        lambda url, key: (
            ["good", "bad"],
            [
                leaders.LeaderCheck("good", True, 40960),
                leaders.LeaderCheck("bad", False, 4096, "it answered in text"),
            ],
        ),
    )
    import dataclasses

    cfg = dataclasses.replace(cli_config.load(), use="local", url="")
    monkeypatch.setattr(cli_config, "load", lambda: cfg)
    out = re.sub(r"\x1b\[[0-9;]*m", "", CliRunner().invoke(app, ["doctor"]).output)
    assert f"compat:ollama: {URL}, serving good, bad" in out
    assert "ok good: tool calls ok · context 40,960 tokens" in out
    assert "!  bad: no tool call (it answered in text) · context 4,096 tokens: too short" in out
