"""Claude Code, Codex and Gemini CLI as drivers, and their streams as turn events.

The CLIs themselves are not installed here: a fake CLI prints each one's event stream, and
the driver around it is the real one (its configuration, its guard, its resume loop).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

from wspx.driver.cli import CliConfig, CliDriver, parse, tool_reference
from wspx.driver.loop import Hooks
from wspx.driver.providers import parse_driver
from wspx.driver.streams import ClaudeStream, CodexStream, GeminiStream, hook_events, tool_name

CLAUDE_LINES = [
    {"type": "system", "subtype": "init", "session_id": "S1", "model": "claude-opus-5-5"},
    {
        "type": "assistant",
        "message": {
            "id": "m1",
            "model": "claude-opus-5-5",
            "content": [{"type": "thinking", "thinking": "look first"}],
            "usage": {"input_tokens": 10, "output_tokens": 2, "cache_read_input_tokens": 5},
        },
    },
    {
        "type": "assistant",
        "message": {
            "id": "m1",
            "model": "claude-opus-5-5",
            "content": [
                {"type": "tool_use", "id": "toolu_1", "name": "mcp__wspx__arch", "input": {}}
            ],
            "usage": {"input_tokens": 10, "output_tokens": 7, "cache_read_input_tokens": 5},
            "stop_reason": "tool_use",
        },
    },
    {"type": "user", "message": {"content": [{"type": "tool_result", "tool_use_id": "toolu_1"}]}},
    {
        "type": "assistant",
        "message": {
            "id": "m2",
            "model": "claude-opus-5-5",
            "content": [{"type": "text", "text": "Done: the report."}],
        },
    },
    {"type": "result", "subtype": "success", "session_id": "S1"},
]


def test_claude_codes_stream_becomes_turns() -> None:
    s = ClaudeStream("claude-opus-5-5")
    events = [e for line in CLAUDE_LINES for e in s.feed(line)] + s.close()
    assert [e["turn"] for e in events] == [1, 2]
    first, last = events
    assert first["reasoning"] == "look first"
    assert first["stop"] == "tool_use"
    assert first["tool_calls"] == [{"id": "toolu_1", "name": "arch", "args": {}}]
    assert first["usage"] == {
        "input": 10,
        "output": 7,
        "cache_read": 5,
        "cache_write": 0,
        "reasoning": 0,
    }
    assert last["text"] == "Done: the report."
    assert s.session_id == "S1"
    assert s.models == {"claude-opus-5-5"}


def test_codex_and_gemini_streams_become_turns() -> None:
    c = CodexStream("gpt-6.2-astra")
    lines = [
        {"type": "thread.started", "thread_id": "T9"},
        {"type": "item.completed", "item": {"type": "reasoning", "text": "think"}},
        {
            "type": "item.started",
            "item": {
                "type": "mcp_tool_call",
                "id": "i1",
                "server": "wspx",
                "tool": "test",
                "arguments": {"suite": "s"},
            },
        },
        {"type": "item.completed", "item": {"type": "agent_message", "text": "ok"}},
        {
            "type": "turn.completed",
            "usage": {"input_tokens": 100, "cached_input_tokens": 60, "output_tokens": 9},
        },
    ]
    events = [e for line in lines for e in c.feed(line)]
    assert next(e["tool_calls"] for e in events) == [
        {"id": "i1", "name": "test", "args": {"suite": "s"}}
    ]
    assert events[-1]["usage"]["cache_read"] == 60
    assert events[-1]["usage"]["input"] == 40
    assert c.thread_id == "T9"
    g = GeminiStream("gemini-3-pro")
    lines2 = [
        {"type": "init", "session_id": "G1", "model": "gemini-3-pro"},
        {"type": "message", "role": "assistant", "content": "Let me ", "delta": True},
        {"type": "message", "role": "assistant", "content": "look."},
        {
            "type": "tool_use",
            "tool_name": "mcp_wspx_show",
            "tool_id": "t1",
            "parameters": {"address": "L1"},
        },
        {
            "type": "result",
            "status": "success",
            "stats": {
                "models": {
                    "gemini-3-pro": {"tokens": {"prompt": 50, "candidates": 5, "cached": 10}}
                }
            },
        },
    ]
    ge = [e for line in lines2 for e in g.feed(line)]
    assert ge[0]["text"] == "Let me look."
    assert ge[0]["tool_calls"][0]["name"] == "show"
    assert ge[-1]["usage"]["input"] == 40
    assert g.session_id == "G1"


def test_tool_names_from_every_cli() -> None:
    assert tool_name("mcp__wspx__test") == tool_name("wspx__test") == tool_name("test") == "test"


def test_cli_drivers_parse() -> None:
    assert parse("claude-code:claude-opus-5-5") == ("claude-code", "claude-opus-5-5")
    assert parse("codex:gpt-6.2-astra") == ("codex", "gpt-6.2-astra")
    assert parse("anthropic:claude-opus-5-5") is None
    assert parse_driver("gemini-cli:gemini-3-pro") == ("gemini-cli", "gemini-3-pro")


def test_a_local_agents_hooks_become_turns_and_messages() -> None:
    events = hook_events("claude-code", {"hook_event_name": "UserPromptSubmit", "prompt": "go"}, 1)
    assert events == [{"type": "command", "kind": "inject", "text": "go"}]
    pre = hook_events(
        "claude-code",
        {
            "hook_event_name": "PreToolUse",
            "tool_name": "mcp__wspx__grep",
            "tool_use_id": "u1",
            "tool_input": {"expression": "x"},
        },
        3,
    )
    assert pre[0]["turn"] == 3
    assert pre[0]["tool_calls"][0]["name"] == "grep"
    read = hook_events(
        "claude-code",
        {"hook_event_name": "PreToolUse", "_wspx_transcript": True, "assistant": CLAUDE_LINES[1:3]},
        5,
    )
    assert [e["turn"] for e in read] == [5]  # the transcript's message, not the bare event


def test_a_local_gemini_clis_hooks_become_turns_and_messages() -> None:
    """Gemini CLI names the same moments BeforeAgent, BeforeTool and AfterAgent."""
    asked = hook_events("gemini-cli", {"hook_event_name": "BeforeAgent", "prompt": "go"}, 1)
    assert asked == [{"type": "command", "kind": "inject", "text": "go"}]
    pre = hook_events(
        "gemini-cli",
        {"hook_event_name": "BeforeTool", "tool_name": "mcp_wspx_arch", "tool_input": {}},
        2,
    )
    assert pre[0]["tool_calls"][0]["name"] == "arch"
    assert pre[0]["provider"] == "gemini-cli"
    done = hook_events(
        "gemini-cli", {"hook_event_name": "AfterAgent", "prompt_response": "Edited L5."}, 3
    )
    assert done[0]["text"] == "Edited L5."
    assert hook_events("gemini-cli", {"hook_event_name": "AfterTool", "tool_name": "x"}, 4) == []


def fake_cli(tmp_path: Path, lines: list[dict[str, Any]], *, sleep: float = 0.0) -> list[str]:
    """A stand-in CLI: prints the given stream, after ``sleep`` seconds, and logs its args."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    (tmp_path / "stream.json").write_text(json.dumps(lines))
    script = tmp_path / "fake_cli.py"
    script.write_text(
        "import json, pathlib, sys, time\n"
        "here = pathlib.Path(sys.argv[0]).parent\n"
        "(here / 'fake_cli.py.args').open('a').write(json.dumps(sys.argv[1:]) + '\\n')\n"
        f"time.sleep({sleep})\n"
        "for line in json.loads((here / 'stream.json').read_text()):\n"
        "    print(json.dumps(line), flush=True)\n"
    )
    return [sys.executable, str(script)]


def driver(
    tmp_path: Path, lines: list[dict[str, Any]], **kw: Any
) -> tuple[CliDriver, list[dict[str, Any]], dict[str, Any]]:
    events: list[dict[str, Any]] = []
    state: dict[str, Any] = {}
    commands: list[dict[str, Any]] = kw.pop("commands", [])
    hooks = Hooks(
        tool=lambda n, a, c: None,  # type: ignore[arg-type,return-value]
        event=events.append,
        commands=lambda: [commands.pop(0)] if commands else [],
        save_state=state.update,
        load_state=lambda: dict(state) or None,
    )
    config = CliConfig(
        kind=kw.pop("kind", "claude-code"),
        model=kw.pop("model", "claude-opus-5-5"),
        system="the skill",
        task="the task",
        control_url="https://control",
        gateway_url="https://gateway",
        runner_token="runner-token",
        llm_token="llm-token",
        session="s_1",
        command=fake_cli(tmp_path, lines, sleep=kw.pop("sleep", 0.0)),
        **kw,
    )
    return CliDriver(config, hooks), events, state


def test_a_cli_driver_runs_once_and_reports(tmp_path: Path) -> None:
    d, events, state = driver(tmp_path, CLAUDE_LINES)
    result = d.run()
    kinds = [e["type"] for e in events]
    assert kinds[0] == "start"
    assert kinds[-1] == "end"
    assert kinds.count("turn") == 2
    assert result.status == "done"
    assert result.final_text == "Done: the report."
    assert state["cli_session"]
    args = json.loads((tmp_path / "fake_cli.py.args").read_text().splitlines()[0])
    assert "--strict-mcp-config" in args
    assert "--session-id" in args
    assert "mcp__wspx" in args
    assert not d.home.exists()  # its configs (with the runner token) are gone


def test_a_cli_driver_is_resumed_until_its_deadline(tmp_path: Path) -> None:
    from wspx.driver import cli

    old = cli.WRAP_UP_S
    cli.WRAP_UP_S = 0
    try:
        d, _events, _ = driver(tmp_path, CLAUDE_LINES, deadline=time.time() + 3.0, sleep=0.4)
        d.run()
    finally:
        cli.WRAP_UP_S = old
    calls = (tmp_path / "fake_cli.py.args").read_text().splitlines()
    assert len(calls) >= 2
    assert "--resume" in json.loads(calls[1])
    assert "of wall-clock time are left" in json.loads(calls[1])[1]


def test_a_cli_answering_with_another_model_is_stopped(tmp_path: Path) -> None:
    lines = [{**CLAUDE_LINES[0], "model": "claude-haiku-5-5"}, *CLAUDE_LINES[1:]]
    d, _events, _ = driver(tmp_path, lines)
    result = d.run()
    assert result.status == "stopped"
    assert "claude-haiku-5-5" in result.reason


def test_each_cli_gets_only_wspx_and_the_gateway(tmp_path: Path) -> None:
    for kind, model in (("codex", "gpt-6.2-astra"), ("gemini-cli", "gemini-3-pro")):
        d, _, _ = driver(
            tmp_path / kind,
            [],
            kind=kind,
            model=model,
            deny=frozenset({"run"}),
            tool_reference="# ref",
        )
        d._write_configs()
        env = d._env()
        assert env["WSPX_MCP_TOKEN"] == "runner-token"
        assert "OPENAI_API_KEY" not in env
        assert "ANTHROPIC_API_KEY" not in env
        if kind == "codex":
            toml = (d.home / "codex-home" / "config.toml").read_text()
            assert 'base_url = "https://gateway/v1/openai/v1"' in toml
            assert 'disabled_tools = ["run"]' in toml
            assert "# ref" in toml
            assert env["WSPX_LLM_TOKEN"] == "llm-token"
        else:
            settings = json.loads((d.home / ".gemini" / "settings.json").read_text())
            assert settings["mcpServers"]["wspx"]["excludeTools"] == ["run"]
            assert settings["tools"]["core"] == []
            assert env["GOOGLE_GEMINI_BASE_URL"] == "https://gateway/v1/google"
            assert env["GEMINI_API_KEY"] == "llm-token"


def test_a_tool_reference_lists_arguments() -> None:
    text = tool_reference(
        [
            {
                "name": "test",
                "description": "run",
                "inputSchema": {"properties": {"suite": {"type": "string"}}, "required": []},
            }
        ]
    )
    assert "tools.mcp__wspx__test" in text
    assert "suite?: string" in text


def test_a_stop_command_ends_a_cli_run(tmp_path: Path) -> None:
    d, _events, _ = driver(tmp_path, CLAUDE_LINES, sleep=8.0, commands=[{"type": "stop"}])
    started = time.time()
    result = d.run()
    assert result.status == "stopped"
    assert time.time() - started < 8


GEMINI_LINES = [
    {"type": "init", "session_id": "G1", "model": "gemini-3-pro"},
    {"type": "message", "role": "assistant", "content": "Edited L5; measuring next."},
    {
        "type": "result",
        "status": "success",
        "stats": {
            "models": {
                "gemini-3-pro": {
                    "total_tokens": 120,
                    "input_tokens": 100,
                    "output_tokens": 20,
                    "cached": 30,
                }
            }
        },
    },
]


def test_gemini_cli_reports_its_output_tokens_and_errors() -> None:
    """Seen live: Gemini CLI says output_tokens (output was recorded as 0), and its error
    events were dropped, which hid a failure."""
    g = GeminiStream("gemini-3-pro")
    lines = [
        {"type": "error", "severity": "error", "message": "429 quota exceeded"},
        *GEMINI_LINES,
    ]
    events = [e for line in lines for e in g.feed(line)]
    assert events[0]["type"] == "error"
    assert events[0]["error"] == "429 quota exceeded"
    usage = events[-1]["usage"]
    assert (usage["input"], usage["output"], usage["cache_read"]) == (70, 20, 30)
    failed = g.feed({"type": "result", "status": "error", "error": {"message": "API down"}})
    assert failed[-1] == {
        "type": "error",
        "turn": g.turns,
        "provider": "gemini-cli",
        "severity": "error",
        "error": "API down",
    }


def test_gemini_cli_starts_a_new_conversation_instead_of_resuming(tmp_path: Path) -> None:
    """Seen live: Gemini CLI 0.71 saves no session headless, so `--resume` always failed."""
    from wspx.driver import cli

    old = cli.WRAP_UP_S
    cli.WRAP_UP_S = 0
    try:
        d, _events, state = driver(
            tmp_path,
            GEMINI_LINES,
            kind="gemini-cli",
            model="gemini-3-pro",
            deadline=time.time() + 3.0,
            sleep=0.4,
        )
        d.run()
    finally:
        cli.WRAP_UP_S = old
    calls = [json.loads(c) for c in (tmp_path / "fake_cli.py.args").read_text().splitlines()]
    assert len(calls) >= 2
    assert all("--resume" not in c for c in calls)
    again = calls[1][calls[1].index("-p") + 1]
    assert "new conversation" in again
    assert "the task" in again
    assert "Edited L5; measuring next." in again
    assert "of wall-clock time are left" in again
    assert state["last_text"] == "Edited L5; measuring next."


def test_a_restarted_gemini_cli_run_is_told_where_it_was(tmp_path: Path) -> None:
    d, _events, state = driver(tmp_path, GEMINI_LINES, kind="gemini-cli", model="gemini-3-pro")
    state.update({"cli_session": "G0", "turns": 3, "last_text": "Committed the fix."})
    d.run()
    first = json.loads((tmp_path / "fake_cli.py.args").read_text().splitlines()[0])
    prompt = first[first.index("-p") + 1]
    assert "--resume" not in first
    assert "Your process was restarted." in prompt
    assert "Committed the fix." in prompt
