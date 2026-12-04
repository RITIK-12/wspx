"""Agent CLIs' event streams as wspx turn events.

The built-in loop records each model response as a ``turn`` event: its text, reasoning,
tool calls, token usage, latency and stop reason (:meth:`wspx.driver.loop.Runner._emit_turn`).
A driver running in its own CLI (Claude Code, Codex, Gemini CLI) writes its responses in its
own format instead; these translators turn them into the same events, so the Leader trace and
the session view read every driver alike. Each ``feed`` takes one parsed line and returns the
events it completes.

Claude Code's ``stream-json`` lines and its transcript (``~/.claude/projects/…/*.jsonl``,
which ``wspx hook claude-code`` reads for a local agent) carry the same message objects.
"""

from __future__ import annotations

import time
from collections.abc import Iterable
from typing import Any

WSPX_PREFIXES = ("mcp__wspx__", "wspx__", "wspx.", "mcp_wspx_")


def tool_name(name: str) -> str:
    """A wspx tool's own name, from the CLI's (``mcp__wspx__test`` → ``test``)."""
    for prefix in WSPX_PREFIXES:
        if name.startswith(prefix):
            return name[len(prefix) :]
    return name


class _Base:
    provider = ""

    def __init__(self, model: str = "") -> None:
        self.model = model
        self.turns = 0
        self.models: set[str] = set()
        """Every model the CLI reported answering with (a guard compares them)."""
        self.session_id: str | None = None
        self.last_text = ""
        self._since = time.monotonic()

    def feed(self, ev: dict[str, Any]) -> list[dict[str, Any]]:
        """The turn events one line of the CLI's stream completes."""
        raise NotImplementedError

    def close(self) -> list[dict[str, Any]]:
        """What is left when the stream ends."""
        return []

    def _turn(
        self,
        *,
        text: str = "",
        reasoning: str | None = None,
        tools: Iterable[dict[str, Any]] = (),
        usage: dict[str, Any] | None = None,
        stop: str | None = None,
        model: str | None = None,
    ) -> dict[str, Any]:
        self.turns += 1
        now = time.monotonic()
        latency, self._since = now - self._since, now
        if text.strip():
            self.last_text = text.strip()
        if model:
            self.models.add(model)
        return {
            "type": "turn",
            "turn": self.turns,
            "provider": self.provider,
            "model": model or self.model,
            "text": text,
            "reasoning": reasoning or None,
            "reasoning_available": reasoning is not None,
            "tool_calls": [
                {"id": t["id"], "name": tool_name(str(t["name"])), "args": t.get("args") or {}}
                for t in tools
            ],
            "usage": usage or {},
            "stop": stop,
            "latency": latency,
        }


class ClaudeStream(_Base):
    """``claude -p --output-format stream-json --verbose`` (and Claude Code transcripts).

    An assistant message comes as one line per content block, all with the message's id;
    a message is a turn once a line with another id, a user line (tool results) or the
    result arrives."""

    provider = "claude-code"

    def __init__(self, model: str = "") -> None:
        super().__init__(model)
        self._id: str | None = None
        self._text: list[str] = []
        self._thinking: list[str] = []
        self._tools: list[dict[str, Any]] = []
        self._usage: dict[str, Any] = {}
        self._model: str | None = None
        self._stop: str | None = None
        self.result: dict[str, Any] | None = None

    def _flush(self) -> list[dict[str, Any]]:
        if self._id is None:
            return []
        event = self._turn(
            text="\n".join(t for t in self._text if t),
            reasoning="\n".join(self._thinking) if self._thinking else None,
            tools=self._tools,
            usage=self._usage,
            stop=self._stop,
            model=self._model,
        )
        self._id, self._text, self._thinking, self._tools = None, [], [], []
        self._usage, self._model, self._stop = {}, None, None
        return [event]

    def feed(self, ev: dict[str, Any]) -> list[dict[str, Any]]:
        kind = ev.get("type")
        if kind == "system" and ev.get("subtype") == "init":
            self.session_id = ev.get("session_id") or self.session_id
            if ev.get("model"):
                self.models.add(str(ev["model"]))
            return []
        if kind == "assistant":
            msg = ev.get("message") or {}
            out: list[dict[str, Any]] = []
            mid = msg.get("id") or ev.get("uuid")
            if self._id is not None and mid != self._id:
                out += self._flush()
            self._id = mid
            if msg.get("model") and msg["model"] != "<synthetic>":
                self._model = str(msg["model"])
            for block in msg.get("content") or []:
                if not isinstance(block, dict):
                    continue
                if block.get("type") == "text":
                    self._text.append(str(block.get("text", "")))
                elif block.get("type") == "thinking":
                    self._thinking.append(str(block.get("thinking", "")))
                elif block.get("type") == "redacted_thinking":
                    self._thinking.append("(redacted)")
                elif block.get("type") == "tool_use":
                    self._tools.append(
                        {
                            "id": block.get("id"),
                            "name": block.get("name", ""),
                            "args": block.get("input"),
                        }
                    )
            if msg.get("usage"):
                self._usage = _claude_usage(msg["usage"])
            self._stop = msg.get("stop_reason") or self._stop
            return out
        if kind in ("user", "result"):
            out = self._flush()
            if kind == "result":
                self.result = ev
                self.session_id = ev.get("session_id") or self.session_id
            return out
        return []

    def close(self) -> list[dict[str, Any]]:
        return self._flush()


def _claude_usage(u: dict[str, Any]) -> dict[str, Any]:
    """The built-in loop's usage fields (:class:`wspx.driver.messages.Usage`)."""
    return {
        "input": int(u.get("input_tokens", 0)),
        "output": int(u.get("output_tokens", 0)),
        "cache_read": int(u.get("cache_read_input_tokens", 0)),
        "cache_write": int(u.get("cache_creation_input_tokens", 0)),
        "reasoning": 0,
    }


class CodexStream(_Base):
    """``codex exec --json``: items (reasoning, agent messages, MCP tool calls) within turns.
    The text and reasoning so far become a turn when a tool call starts or the turn ends."""

    provider = "codex"

    def __init__(self, model: str = "") -> None:
        super().__init__(model)
        self._text: list[str] = []
        self._reasoning: list[str] = []
        self.thread_id: str | None = None

    def _flush(
        self,
        tools: list[dict[str, Any]] | None = None,
        usage: dict[str, Any] | None = None,
        stop: str | None = None,
    ) -> list[dict[str, Any]]:
        if not (self._text or self._reasoning or tools or usage):
            return []
        event = self._turn(
            text="\n".join(self._text),
            reasoning="\n".join(self._reasoning) if self._reasoning else None,
            tools=tools or [],
            usage=usage,
            stop=stop,
        )
        self._text, self._reasoning = [], []
        return [event]

    def feed(self, ev: dict[str, Any]) -> list[dict[str, Any]]:
        kind, item = ev.get("type"), ev.get("item") or {}
        if kind == "thread.started":
            self.thread_id = ev.get("thread_id") or self.thread_id
            self.session_id = self.thread_id
            return []
        if kind == "item.completed" and item.get("type") == "agent_message":
            self._text.append(str(item.get("text", "")))
            return []
        if kind == "item.completed" and item.get("type") == "reasoning":
            self._reasoning.append(str(item.get("text", "")))
            return []
        if kind == "item.started" and item.get("type") == "mcp_tool_call":
            name = str(item.get("tool", ""))
            if item.get("server") and item.get("server") != "wspx":
                name = f"{item['server']}.{name}"
            args = item.get("arguments")
            return self._flush(
                [
                    {
                        "id": item.get("id"),
                        "name": name,
                        "args": args if isinstance(args, dict) else {"arguments": args},
                    }
                ]
            )
        if kind in ("turn.completed", "turn.failed"):
            usage = ev.get("usage") or {}
            return self._flush(
                usage={
                    # Codex counts cached tokens inside its input tokens
                    "input": max(
                        0,
                        int(usage.get("input_tokens", 0))
                        - int(usage.get("cached_input_tokens", 0)),
                    ),
                    "output": int(usage.get("output_tokens", 0)),
                    "cache_read": int(usage.get("cached_input_tokens", 0)),
                    "cache_write": 0,
                    "reasoning": int(usage.get("reasoning_output_tokens", 0)),
                }
                if usage
                else None,
                stop="error" if kind == "turn.failed" else "end_turn",
            )
        if kind in ("turn_context", "session_meta"):
            model = (ev.get("payload") or {}).get("model")
            if model:
                self.models.add(str(model))
        return []

    def close(self) -> list[dict[str, Any]]:
        return self._flush()


class GeminiStream(_Base):
    """``gemini -p --output-format stream-json``: init, message chunks, tool_use,
    tool_result, error and result events."""

    provider = "gemini-cli"

    def __init__(self, model: str = "") -> None:
        super().__init__(model)
        self._text: list[str] = []
        self._thoughts: list[str] = []
        self.result: dict[str, Any] | None = None

    def _flush(
        self,
        tools: list[dict[str, Any]] | None = None,
        usage: dict[str, Any] | None = None,
        stop: str | None = None,
    ) -> list[dict[str, Any]]:
        if not (self._text or self._thoughts or tools or usage):
            return []
        event = self._turn(
            text="".join(self._text),
            reasoning="".join(self._thoughts) if self._thoughts else None,
            tools=tools or [],
            usage=usage,
            stop=stop,
        )
        self._text, self._thoughts = [], []
        return [event]

    def feed(self, ev: dict[str, Any]) -> list[dict[str, Any]]:
        kind = ev.get("type")
        if kind == "init":
            self.session_id = ev.get("session_id") or self.session_id
            if ev.get("model"):
                self.models.add(str(ev["model"]))
            return []
        if kind == "message" and ev.get("role") in ("assistant", "model"):
            content = ev.get("content")
            text = content if isinstance(content, str) else str(content or "")
            (self._thoughts if ev.get("thought") else self._text).append(text)
            return []
        if kind == "tool_use":
            return self._flush(
                [
                    {
                        "id": ev.get("tool_id") or ev.get("id"),
                        "name": str(ev.get("tool_name") or ev.get("name") or ""),
                        "args": ev.get("parameters") or ev.get("args") or {},
                    }
                ]
            )
        if kind == "error":  # the CLI's warnings and errors: in the trace, not dropped
            return [self._error(ev)]
        if kind == "result":
            self.result = ev
            stats = ev.get("stats") or {}
            usage = {"input": 0, "output": 0, "cache_read": 0, "cache_write": 0, "reasoning": 0}
            models = stats.get("models") or {}
            for name, m in models.items():
                self.models.add(str(name))
                for key, value in _gemini_tokens(m.get("tokens") or m).items():
                    usage[key] += value
            if not models:
                usage.update(_gemini_tokens(stats))
            out = self._flush(usage=usage, stop=str(ev.get("status") or "end_turn"))
            if ev.get("error"):
                out.append(self._error(ev))
            return out
        return []

    def _error(self, ev: dict[str, Any]) -> dict[str, Any]:
        err = ev.get("error")
        message = ev.get("message") or (err.get("message") if isinstance(err, dict) else err)
        return {
            "type": "error",
            "turn": self.turns,
            "provider": self.provider,
            "severity": str(ev.get("severity") or "error"),
            "error": str(message or ev)[:4000],
        }

    def close(self) -> list[dict[str, Any]]:
        return self._flush()


def _gemini_tokens(tokens: dict[str, Any]) -> dict[str, int]:
    """Gemini CLI's token counts (``input_tokens``/``output_tokens``; older releases
    ``prompt``/``candidates``), with cached input apart from new input."""

    def first(*names: str) -> int:
        for n in names:
            if tokens.get(n) is not None:
                return int(tokens[n] or 0)
        return 0

    cached = first("cached", "cached_tokens", "cache_read")
    return {
        "input": max(0, first("input_tokens", "prompt", "input") - cached),
        "output": first("output_tokens", "candidates", "output"),
        "cache_read": cached,
        "reasoning": first("thoughts", "thoughts_tokens", "reasoning_tokens"),
    }


STREAMS = {"claude-code": ClaudeStream, "codex": CodexStream, "gemini-cli": GeminiStream}


GEMINI_EVENTS = {
    "BeforeAgent": "UserPromptSubmit",
    "BeforeTool": "PreToolUse",
    "AfterAgent": "Stop",
}


def hook_events(client: str, payload: dict[str, Any], turn: int) -> list[dict[str, Any]]:
    """A ``wspx connect`` hook payload (Claude Code, Codex or Gemini CLI) as trace events:
    the user's prompt as a message, the agent's messages (``wspx hook`` attaches them from
    the transcript) and its tool calls as turns. ``turn`` numbers the first of them."""
    event = str(payload.get("hook_event_name") or payload.get("event") or "")
    if event in GEMINI_EVENTS:  # Gemini CLI's names for the same moments
        event = GEMINI_EVENTS[event]
        if event == "Stop" and payload.get("prompt_response"):
            payload = {**payload, "last_assistant_message": payload["prompt_response"]}
    out: list[dict[str, Any]] = []
    if event in ("UserPromptSubmit", "user_prompt_submit") and payload.get("prompt"):
        out.append({"type": "command", "kind": "inject", "text": str(payload["prompt"])})
    messages = payload.get("assistant") or []
    if messages or payload.get("_wspx_transcript"):
        # ``wspx hook`` read the agent's own transcript: its messages are the turns
        stream = ClaudeStream()
        stream.turns = turn - 1
        for m in messages:
            out += stream.feed(m)
        out += stream.close()
        return out
    if event in ("PreToolUse", "pre_tool_use") and payload.get("tool_name"):
        out.append(
            {
                "type": "turn",
                "turn": turn,
                "provider": client,
                "model": payload.get("model") or "",
                "text": "",
                "reasoning": None,
                "reasoning_available": False,
                "tool_calls": [
                    {
                        "id": payload.get("tool_use_id"),
                        "name": tool_name(str(payload["tool_name"])),
                        "args": payload.get("tool_input") or {},
                    }
                ],
                "usage": {},
                "stop": "tool_use",
                "latency": None,
            }
        )
    if event in ("Stop", "stop") and payload.get("last_assistant_message"):
        out.append(
            {
                "type": "turn",
                "turn": turn,
                "provider": client,
                "model": payload.get("model") or "",
                "text": str(payload["last_assistant_message"]),
                "reasoning": None,
                "reasoning_available": False,
                "tool_calls": [],
                "usage": {},
                "stop": "end_turn",
                "latency": None,
            }
        )
    return out
