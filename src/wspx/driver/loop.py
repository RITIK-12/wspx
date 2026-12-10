"""The agent loop (§5.9).

Each turn: check the gateway's state for this session (halt, pause, nudges),
apply any human commands (pause, steer, stop), call the model, record the
turn, run its tool calls and feed back the results. The runner never spends
on its own authority: limits and loop stops are enforced outside it.

Context stays small at the source (tools return budgeted summaries). Near the
context limit older turns are compacted into a summary; the workspace table
(live handles, branch and HEAD, latest check and test results) is re-injected
after compaction and every few turns, so the model always knows what each
handle holds.

The conversation is checkpointed after every step. A runner restarted on the
same input (a cloud worker replaced mid-session) resumes from the checkpoint
instead of starting over, and re-sends the tool calls of an unfinished turn
under their original ids, which the control plane answers from its record
rather than running twice.
"""

from __future__ import annotations

import re
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal

from wspx.driver.media import Media, attachments
from wspx.driver.messages import Message, ToolCall, ToolOutput, Turn, dump_message, load_message
from wspx.driver.providers import Provider
from wspx.tools import TOOLS

Status = Literal["done", "stopped", "paused", "refused", "halted", "error"]
_CODE_RE = re.compile(r"\b([EW]\d{3})\b")

KEEP_GOING = """You ended your turn, but the session is not over: {left} of wall-clock time are left.
Keep working (edit, measure, learn) until less than {wrap} minutes are left, then write your
final report. If your last idea failed, take what it taught you and try the next one."""
WRAP_UP_S = 10 * 60
"""With this little time left the agent is not asked to go on: its last turn was its report."""
MAX_RESUMES = 200
"""Times one run asks the agent to keep going, at most."""


def hm(seconds: float) -> str:
    """``1h 05m``."""
    seconds = max(0, int(seconds))
    return f"{seconds // 3600}h {seconds % 3600 // 60:02d}m"


@dataclass
class ToolReply:
    text: str
    ok: bool = True
    attachments: list[dict[str, Any]] = field(default_factory=list)
    """Images and files the tool returned (object ids and media types)."""


@dataclass
class Hooks:
    """How the runner talks to the rest of wspx."""

    tool: Callable[[str, dict[str, Any], str], ToolReply]
    """(tool name, arguments, call id) → result."""
    gateway_state: Callable[[], dict[str, Any]] = lambda: {}
    """``{"halted", "paused", "nudges"}`` from the gateway."""
    commands: Callable[[], list[dict[str, Any]]] = lambda: []
    """Human commands: ``{"type": "stop" | "pause" | "inject", "text"?}``."""
    workspace: Callable[[], str] = lambda: ""
    event: Callable[[dict[str, Any]], None] = lambda e: None
    save_state: Callable[[dict[str, Any]], None] = lambda s: None
    """Keep the conversation so far (called after every step)."""
    load_state: Callable[[], dict[str, Any] | None] = lambda: None
    """This runner's earlier checkpoint, when it is being restarted."""
    blob: Callable[[str], bytes] | None = None
    """An attachment's bytes by object id (fetched when a request is built)."""


@dataclass
class RunnerConfig:
    system: str
    task: str
    effort: str = "high"
    max_tokens: int = 64_000
    compact_at: int = 600_000
    """Input tokens per request at which older turns are compacted."""
    keep_recent: int = 6
    workspace_every: int = 10
    stuck_after: int = 3
    max_turns: int | None = None
    """No default: long experiments are never cut off by the runner."""
    deny: frozenset[str] = frozenset()
    """Tools this session turned off: the model is not offered them."""
    attachments: list[dict[str, Any]] = field(default_factory=list)
    """Images and files given with the task."""
    vision: bool = True
    """``False`` for a model without image input: images become placeholders."""
    extra_tools: list[dict[str, Any]] = field(default_factory=list)
    """The project's tools and allowed remote MCP tools: name, description, JSON Schema."""
    deadline: float | None = None
    """Wall-clock end (epoch seconds, ``continue --hours``): a model that ends its turn
    before it is told how long is left and to keep going. ``None``: it decides when it is
    done."""


@dataclass
class RunResult:
    status: Status
    turns: int
    reason: str = ""
    final_text: str = ""
    history: list[Message] = field(default_factory=list)


class Runner:
    def __init__(self, provider: Provider, hooks: Hooks, config: RunnerConfig) -> None:
        self.provider = provider
        self.hooks = hooks
        self.config = config
        self.history: list[Message] = []
        self.turns = 0
        self.resumes = 0
        self._recent: list[tuple[str, tuple[str, ...]]] = []
        self._tools = [t for t in provider.tools() if _tool_name(t) not in config.deny]
        format_tool = getattr(provider, "format_tool", None)
        if format_tool is not None:
            self._tools += [
                format_tool(t) for t in config.extra_tools if t["name"] not in config.deny
            ]
        kind = provider.name.split(":")[0]
        provider.media = Media(
            hooks.blob,
            provider=kind if kind in ("anthropic", "openai", "google") else "compat",
            vision=config.vision,
            files=kind in ("anthropic", "openai", "google"),
            video=kind == "google",
        )

    def run(self) -> RunResult:
        state = self.hooks.load_state()
        if state:
            return self._resume(state)
        workspace = self.hooks.workspace()
        first = self.config.task + (f"\n\nWorkspace:\n{workspace}" if workspace else "")
        self.history = [
            Message("user", text=first, attachments=attachments(self.config.attachments))
        ]
        self.hooks.event(  # the trace starts with everything the model is given
            {
                "type": "start",
                "provider": self.provider.name,
                "model": getattr(self.provider, "model", None),
                "effort": self.config.effort,
                "max_tokens": self.config.max_tokens,
                "compact_at": self.config.compact_at,
                "tools": sorted(
                    {*TOOLS, *(t["name"] for t in self.config.extra_tools)} - self.config.deny
                ),
                "system": self.config.system,
                "message": first,
                "attachments": self.config.attachments,
            }
        )
        self._checkpoint()
        return self._loop([])

    def _resume(self, state: dict[str, Any]) -> RunResult:
        self.history = [load_message(m) for m in state.get("history") or []]
        self.turns = int(state.get("turns", 0))
        self.hooks.event({"type": "resume", "turns": self.turns, "messages": len(self.history)})
        last = self.history[-1] if self.history else None
        if last is not None and last.role == "assistant":
            if not last.tool_calls:
                ended = self._finished(last.text)
                if ended is not None:
                    return ended
            else:
                self._finish_turn(last.tool_calls, [])
        return self._loop([RESTARTED])

    def _loop(self, pending: list[str]) -> RunResult:
        while True:
            deadline = self.config.deadline
            if deadline is not None and time.time() >= deadline:
                return self._end("done", "time is up", self._last_text())
            state = self.hooks.gateway_state() or {}
            if state.get("halted"):
                return self._end("halted", f"wspx is halted: {state['halted']}")
            if state.get("paused"):
                return self._end("paused", str(state["paused"]))
            pending.extend(state.get("nudges") or [])
            for cmd in self.hooks.commands():
                if cmd.get("type") == "stop":
                    return self._end("stopped", "stopped by a human")
                if cmd.get("type") == "pause":
                    return self._end("paused", "paused by a human")
                if cmd.get("type") == "inject" and (cmd.get("text") or cmd.get("attachments")):
                    pending.append(
                        f"Message from the human supervising you: {cmd.get('text') or '(see the attachments)'}"
                    )
                    self.history[-1].attachments.extend(attachments(cmd.get("attachments")))
            if self.config.max_turns is not None and self.turns >= self.config.max_turns:
                return self._end(
                    "stopped", f"reached the turn limit the user set ({self.config.max_turns})"
                )
            if pending:
                self.history[-1].notes.extend(pending)
                self.hooks.event({"type": "notes", "turn": self.turns, "notes": pending})
                pending = []

            try:
                turn = self.provider.step(
                    self.config.system,
                    self.history,
                    self._tools,
                    effort=self.config.effort,
                    max_tokens=self.config.max_tokens,
                )
            except Exception as exc:
                self.hooks.event(
                    {"type": "error", "turn": self.turns, "error": f"{type(exc).__name__}: {exc}"}
                )
                if "wspx_limit" in str(exc):
                    refusal = _limit_message(str(exc))
                    return self._end(
                        "paused",
                        f"a limit you set was reached ({refusal}); raise it with "
                        "`wspx limits set`, then `wspx resume`",
                    )
                return self._end("error", f"{type(exc).__name__}: {exc}")
            self.turns += 1
            self.history.append(
                Message(
                    "assistant",
                    text=turn.text,
                    native=turn.native,
                    provider=self.provider.name,
                    tool_calls=turn.tool_calls,
                )
            )
            self._emit_turn(turn)
            self._checkpoint()
            if turn.stop == "refusal":
                return self._end("refused", "the model declined (refusal)", turn.text)
            if not turn.tool_calls:
                ended = self._finished(turn.text)
                if ended is not None:
                    return ended
                continue

            self._finish_turn(turn.tool_calls, pending)
            if (
                turn.usage.input + turn.usage.cache_read + turn.usage.cache_write
                > self.config.compact_at
            ):
                self._compact()
                self._checkpoint()
                pending.append("Workspace:\n" + self.hooks.workspace())
            elif self.turns % self.config.workspace_every == 0:
                table = self.hooks.workspace()
                if table:
                    pending.append("Workspace:\n" + table)

    def _finished(self, text: str) -> RunResult | None:
        """The model ended its turn: the run ends, or, with time left before the deadline,
        the model is told how much and to keep going (a new user message)."""
        deadline = self.config.deadline
        if deadline is None:
            return self._end("done", "the model finished", text)
        left = deadline - time.time()
        if left < WRAP_UP_S:
            reason = "time is up" if left <= 0 else "the driver wrote its report near the deadline"
            return self._end("done", reason, text)
        if self.resumes >= MAX_RESUMES:
            return self._end("done", f"asked to keep going {MAX_RESUMES} times", text)
        self.resumes += 1
        note = KEEP_GOING.format(left=hm(left), wrap=WRAP_UP_S // 60)
        self.history.append(Message("user", text=note))
        self.hooks.event({"type": "notes", "turn": self.turns, "notes": [note]})
        self._checkpoint()
        return None

    def _last_text(self) -> str:
        return next((m.text for m in reversed(self.history) if m.role == "assistant"), "")

    def _finish_turn(self, calls: list[ToolCall], pending: list[str]) -> None:
        """Run a turn's tool calls, append their results and checkpoint."""
        outputs = []
        for call in calls:
            started = time.perf_counter()
            reply = self.hooks.tool(call.name, call.args, call.id)
            self.hooks.event(
                {
                    "type": "tool_call",
                    "turn": self.turns,
                    "call_id": call.id,
                    "tool": call.name,
                    "args": call.args,
                    "ok": reply.ok,
                    "summary": reply.text[:2000],
                    "latency": time.perf_counter() - started,
                    **({"attachments": reply.attachments} if reply.attachments else {}),
                }
            )
            outputs.append(
                ToolOutput(
                    call.id,
                    call.name,
                    reply.text,
                    is_error=not reply.ok,
                    attachments=attachments(reply.attachments),
                )
            )
            pending.extend(self._stuck(call.name, reply.text))
        self.history.append(Message("tool", outputs=outputs))
        self._checkpoint()

    def _checkpoint(self) -> None:
        self.hooks.save_state(
            {"turns": self.turns, "history": [dump_message(m) for m in self.history]}
        )

    # ------------------------------------------------------------------ helpers

    def _emit_turn(self, turn: Turn) -> None:
        self.hooks.event(
            {
                "type": "turn",
                "turn": self.turns,
                "provider": self.provider.name,
                "model": turn.model,
                "text": turn.text,
                "reasoning": turn.reasoning,
                "reasoning_available": turn.reasoning is not None,
                "tool_calls": [
                    {"id": c.id, "name": c.name, "args": c.args} for c in turn.tool_calls
                ],
                "usage": turn.usage.__dict__,
                "stop": turn.stop,
                "latency": turn.latency,
            }
        )

    def _stuck(self, tool: str, text: str) -> list[str]:
        """The same tool returning the same diagnostic codes N times running: surface the fixes."""
        codes = tuple(sorted(set(_CODE_RE.findall(text))))
        if not codes:
            self._recent.clear()
            return []
        self._recent.append((tool, codes))
        n = self.config.stuck_after
        if len(self._recent) >= n and len(set(self._recent[-n:])) == 1:
            fixes = [line.strip() for line in text.splitlines() if line.strip().startswith("fix ")]
            self._recent.clear()
            listing = "\n".join(fixes) or "(see the diagnostic above)"
            return [
                f"{tool} returned {', '.join(codes)} {n} times in a row; retrying will not change it. "
                f"Apply one of the listed fixes:\n{listing}"
            ]
        return []

    def _compact(self) -> None:
        """Replace older turns with a summary; handles and the commit log stay authoritative."""
        keep = self.config.keep_recent
        if len(self.history) <= keep + 1:
            return
        old, recent = self.history[:-keep], self.history[-keep:]
        while recent and recent[0].role == "tool":  # never start on orphaned tool results
            old.append(recent.pop(0))
        transcript = []
        for msg in old:
            if msg.role == "assistant":
                calls = ", ".join(f"{c.name}({c.args})" for c in msg.tool_calls)
                transcript.append(
                    f"assistant: {msg.text[:2000]} {('calls: ' + calls) if calls else ''}"
                )
            else:
                for o in msg.outputs:
                    transcript.append(f"{o.name} → {o.content[:1500]}")
                if msg.text:
                    transcript.append(f"user: {msg.text[:4000]}")
        prompt = (
            "Summarise the work so far for yourself: the goal, what was found (with addresses and "
            "handles), what was edited and committed, what was tested and the results, and what is "
            "left to do. Be specific and brief.\n\n" + "\n".join(transcript)
        )
        summary = self.provider.step(
            self.config.system, [Message("user", text=prompt)], [], effort="low", max_tokens=4_000
        )
        self.hooks.event(
            {
                "type": "compaction",
                "turn": self.turns,
                "summary": summary.text,
                "dropped_messages": len(old),
                "usage": summary.usage.__dict__,
                "model": summary.model,
            }
        )
        head = Message(
            "user", text=f"{self.config.task}\n\nSummary of earlier work:\n{summary.text}"
        )
        self.history = [head, *recent]
        if self.history[1:2] and self.history[1].role == "user":
            head.notes.extend(self.history[1].notes)

    def _end(self, status: Status, reason: str, text: str = "") -> RunResult:
        self.hooks.event(
            {"type": "end", "status": status, "reason": reason, "turns": self.turns, "text": text}
        )
        return RunResult(status, self.turns, reason, text, self.history)


RESTARTED = (
    "Your process was restarted (the machine running it was replaced) and resumed from "
    "its saved conversation, so nothing you saw is lost. Tool calls that were running "
    "at the restart were re-sent under their original ids and answered from the record; "
    "if anything looks off, `arch` with handles=true and `vcs status` show the current state."
)


def _limit_message(text: str) -> str:
    """The gateway's own words from a limit refusal (``'message': '...'``), else the text."""
    match = re.search(r"'message': '([^']*)'", text) or re.search(r'"message": "([^"]*)"', text)
    return match.group(1) if match else text[:300]


def _tool_name(tool: dict[str, Any]) -> str:
    """A provider tool definition's name (Chat Completions nests it under ``function``)."""
    return str(tool.get("name") or (tool.get("function") or {}).get("name") or "")
