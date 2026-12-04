"""Drivers that run an agent CLI headless: ``claude-code:<model>``, ``codex:<model>`` and
``gemini-cli:<model>``.

Agents work best in their own loops, and comparing agents needs the same conditions for each,
so wspx runs the CLI itself, in the driver container on Modal (never on the user's machine):

- **tools**: only wspx's, over its MCP endpoint, with a runner token for this session (no
  shell, no files, no web search, no sub-agents; the session's denied tools left out);
- **spend**: every model request goes through wspx's gateway (each CLI's base-URL setting),
  with a session token in place of the API key, so the user's limits apply and the provider
  key never enters the container;
- **time**: a deadline (``continue --hours``) after which the CLI is stopped;
- **keep going**: when the agent ends its turn before the deadline, it is resumed in the same
  CLI session and told how much time is left (Gemini CLI keeps no session in headless mode:
  it starts a new conversation, told the task, its last message and where its work is);
- **model guard**: the CLI is stopped if it answers with another model than the one asked
  for (Claude Code switches models when a safeguard flags a turn, unless told not to);
- **trace**: the CLI's event stream becomes the same turn events the built-in loop sends
  (:mod:`wspx.driver.streams`).

The pinned CLI versions are the ones the driver image installs.
"""

from __future__ import annotations

import contextlib
import json
import os
import shutil
import subprocess
import tempfile
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from wspx.driver.loop import KEEP_GOING, MAX_RESUMES, WRAP_UP_S, Hooks, RunResult
from wspx.driver.loop import hm as _hm
from wspx.driver.streams import STREAMS
from wspx.errors import WspxError

CLI_KINDS = ("claude-code", "codex", "gemini-cli")
CLAUDE_CODE_VERSION = "2.1.332"
CODEX_VERSION = "0.172.0"
GEMINI_CLI_VERSION = "0.71.1"
NPM_PACKAGES = {
    "claude-code": f"@anthropic-ai/claude-code@{CLAUDE_CODE_VERSION}",
    "codex": f"@openai/codex@{CODEX_VERSION}",
    "gemini-cli": f"@google/gemini-cli@{GEMINI_CLI_VERSION}",
}
COMMANDS = {"claude-code": "claude", "codex": "codex", "gemini-cli": "gemini"}
CALL_TIMEOUT_S = 8 * 3600
"""A wspx call (an eval, a long probe) may block this long."""
FAILURES_MAX = 4
RESUMABLE = ("claude-code", "codex")
"""CLIs that keep a headless session to resume (Gemini CLI 0.71 saves none: ``--resume``
finds nothing)."""
GEMINI_BUILTINS = (
    "run_shell_command",
    "write_file",
    "replace",
    "read_file",
    "read_many_files",
    "list_directory",
    "glob",
    "search_file_content",
    "grep",
    "web_fetch",
    "google_web_search",
    "save_memory",
    "write_todos",
)
"""Gemini CLI's own tools, all left out (``tools.core`` is set empty as well)."""

FRESH = """You are picking this task up in a new conversation: this CLI keeps no conversation
between runs, so your earlier work is not shown above. It is all in the session: staged
edits, commits, evals and traces (`vcs status`, `vcs log`, `test`); look there first.

The task:

{task}

Your last message, at the end of your previous run:

{last}"""

CONTINUED = """This session continues an earlier run in the same session: its commits, evals and
traces are all here (vcs log, test). The earlier run's final report:

{report}"""


@dataclass
class CliConfig:
    kind: str
    model: str
    system: str
    """The wspx skill and tool notes (the CLI's own system prompt stays)."""
    task: str
    control_url: str
    gateway_url: str
    runner_token: str
    llm_token: str
    session: str
    effort: str = "high"
    deny: frozenset[str] = frozenset()
    deadline: float | None = None
    """Wall-clock end (epoch seconds); ``None``: the agent decides when it is done."""
    previous_report: str = ""
    tool_reference: str = ""
    """For Codex: GPT-6.2 models reach MCP tools from code without their schemas."""
    command: list[str] | None = None
    """The CLI to run (tests swap in their own)."""
    extra_env: dict[str, str] = field(default_factory=dict)


def parse(spec: str) -> tuple[str, str] | None:
    kind, sep, model = spec.partition(":")
    if sep and model and kind in CLI_KINDS:
        return kind, model
    return None


class CliDriver:
    def __init__(self, config: CliConfig, hooks: Hooks) -> None:
        if config.kind not in CLI_KINDS:
            raise WspxError(f"no CLI driver {config.kind!r}")
        self.config = config
        self.hooks = hooks
        self.stream = STREAMS[config.kind](config.model)
        self.stop_reason: str | None = None
        self.status = "done"
        self.injected: list[str] = []
        self.home = Path(tempfile.mkdtemp(prefix=f"wspx-{config.kind}-"))
        self.work = self.home / "work"
        self.work.mkdir()
        os.chmod(self.home, 0o700)
        self.cli_session: str | None = None
        self.proc: subprocess.Popen[str] | None = None

    # ------------------------------------------------------------------ configuration

    def _mcp_url(self) -> str:
        return f"{self.config.control_url.rstrip('/')}/mcp/"

    def _write_configs(self) -> None:
        kind = self.config.kind
        if kind == "claude-code":
            mcp = {
                "mcpServers": {
                    "wspx": {
                        "type": "http",
                        "url": self._mcp_url(),
                        "timeout": CALL_TIMEOUT_S * 1000,
                        "headers": {
                            "Authorization": "Bearer ${WSPX_MCP_TOKEN}",
                            "X-Wspx-Session": self.config.session,
                        },
                    }
                }
            }
            _private(self.home / "mcp.json", json.dumps(mcp))
            # a flagged turn ends instead of moving the session to another model
            _private(self.home / "settings.json", json.dumps({"switchModelsOnFlag": False}))
            _private(self.home / "system.md", self.config.system)
        elif kind == "codex":
            _private(self.home / "codex-home" / "config.toml", self._codex_toml())
        else:
            settings = {
                "security": {"auth": {"selectedType": "gemini-api-key"}},
                "general": {
                    "enableAutoUpdate": False,
                    "enableAutoUpdateNotification": False,
                    "checkpointing": {"enabled": False},
                },
                "privacy": {"usageStatisticsEnabled": False},
                "telemetry": {"enabled": False},
                "model": {"name": self.config.model},
                "tools": {"core": [], "exclude": list(GEMINI_BUILTINS)},
                "mcpServers": {
                    "wspx": {
                        "httpUrl": self._mcp_url(),
                        "headers": {
                            "Authorization": "Bearer $WSPX_MCP_TOKEN",
                            "X-Wspx-Session": self.config.session,
                        },
                        "trust": True,
                        "timeout": CALL_TIMEOUT_S * 1000,
                        **({"excludeTools": sorted(self.config.deny)} if self.config.deny else {}),
                    }
                },
            }
            _private(self.home / ".gemini" / "settings.json", json.dumps(settings, indent=1))
            # the workspace's context file: Gemini CLI reads it into every request
            _private(self.work / "GEMINI.md", self.config.system)

    def _codex_toml(self) -> str:
        c = self.config
        gateway = f"{c.gateway_url.rstrip('/')}/v1/openai/v1"
        developer = c.system + ("\n\n" + c.tool_reference if c.tool_reference else "")
        _private(self.home / "developer.md", developer)
        disabled = json.dumps(sorted(c.deny))
        return f"""# Written by wspx for session {c.session}; nothing comes from ~/.codex.
model = {json.dumps(c.model)}
model_provider = "wspx"
model_reasoning_effort = {json.dumps(c.effort)}
model_reasoning_summary = "auto"
approval_policy = "never"
sandbox_mode = "read-only"
web_search = "disabled"
check_for_update_on_startup = false
developer_instructions = {json.dumps(developer)}

[model_providers.wspx]
name = "wspx gateway"
base_url = {json.dumps(gateway)}
env_key = "WSPX_LLM_TOKEN"
wire_api = "responses"

[agents]
enabled = false

[features]
code_mode_host = true
shell_tool = false
unified_exec = false
shell_snapshot = false
view_image = false
image_generation = false
browser_use = false
browser_use_external = false
computer_use = false
in_app_browser = false
apps = false
plugins = false
hooks = false
skill_search = false
tool_suggest = false
sleep_tool = false
goals = false
memories = false
multi_agent_v2 = false

[mcp_servers.wspx]
url = {json.dumps(self._mcp_url())}
bearer_token_env_var = "WSPX_MCP_TOKEN"
http_headers = {{ "X-Wspx-Session" = {json.dumps(c.session)} }}
disabled_tools = {disabled}
required = true
default_tools_approval_mode = "approve"
startup_timeout_sec = 120
tool_timeout_sec = {CALL_TIMEOUT_S}
"""

    def _env(self) -> dict[str, str]:
        c = self.config
        keep = (
            "PATH",
            "LANG",
            "LC_ALL",
            "TZ",
            "SSL_CERT_FILE",
            "SSL_CERT_DIR",
            "NODE_EXTRA_CA_CERTS",
        )
        env = {k: v for k, v in os.environ.items() if k in keep}
        env.update(
            {
                "HOME": str(self.home),
                "WSPX_MCP_TOKEN": c.runner_token,
                "NO_COLOR": "1",
                "PYTHONUNBUFFERED": "1",
            }
        )
        gateway = c.gateway_url.rstrip("/")
        if c.kind == "claude-code":
            env.update(
                {
                    "ANTHROPIC_BASE_URL": f"{gateway}/v1/anthropic",
                    "ANTHROPIC_API_KEY": c.llm_token,
                    "CLAUDE_CONFIG_DIR": str(self.home / "claude"),
                    "DISABLE_TELEMETRY": "1",
                    "DISABLE_ERROR_REPORTING": "1",
                    "DISABLE_AUTOUPDATER": "1",
                    "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
                    "CLAUDE_CODE_DISABLE_CLAUDE_MDS": "1",
                    "MCP_TIMEOUT": "180000",
                    "MCP_TOOL_TIMEOUT": str(CALL_TIMEOUT_S * 1000),
                    "CLAUDE_CODE_MCP_TOOL_IDLE_TIMEOUT": "0",
                    "CLAUDE_CODE_MCP_AUTO_BACKGROUND_MS": "0",
                    "MAX_MCP_OUTPUT_TOKENS": "40000",
                }
            )
        elif c.kind == "codex":
            env.update({"CODEX_HOME": str(self.home / "codex-home"), "WSPX_LLM_TOKEN": c.llm_token})
        else:
            env.update(
                {
                    "GEMINI_API_KEY": c.llm_token,
                    "GOOGLE_GEMINI_BASE_URL": f"{gateway}/v1/google",
                    "GEMINI_TELEMETRY_ENABLED": "false",
                }
            )
        env.update(c.extra_env)
        return env

    def _argv(self, prompt: str, *, resume: bool) -> list[str]:
        c = self.config
        base = list(c.command) if c.command else [COMMANDS[c.kind]]
        if c.kind == "claude-code":
            denied = [f"mcp__wspx__{t}" for t in sorted(c.deny)]
            argv = [
                *base,
                "-p",
                prompt,
                "--output-format",
                "stream-json",
                "--verbose",
                "--model",
                c.model,
                "--effort",
                c.effort,
                "--append-system-prompt-file",
                str(self.home / "system.md"),
                "--mcp-config",
                str(self.home / "mcp.json"),
                "--strict-mcp-config",
                "--tools",
                "",
                "--allowedTools",
                "mcp__wspx",
                *(["--disallowedTools", *denied] if denied else []),
                "--permission-mode",
                "dontAsk",
                "--settings",
                str(self.home / "settings.json"),
            ]
            if resume and self.cli_session:
                return [*argv, "--resume", self.cli_session]
            self.cli_session = self.cli_session or str(uuid.uuid4())
            return [*argv, "--session-id", self.cli_session]
        if c.kind == "codex":
            argv = [
                *base,
                "exec",
                "--json",
                "--skip-git-repo-check",
                "--strict-config",
                "-C",
                str(self.work),
            ]
            if resume and self.cli_session:
                return [*argv, "resume", self.cli_session, prompt]
            return [*argv, prompt]
        argv = [
            *base,
            "-p",
            prompt,
            "--output-format",
            "stream-json",
            "-m",
            c.model,
            "--skip-trust",
            "--allowed-mcp-server-names",
            "wspx",
        ]
        del resume  # Gemini CLI saves no session headless; it is started afresh (``_fresh``)
        return argv

    # ------------------------------------------------------------------ running

    def run(self) -> RunResult:
        c = self.config
        state = self.hooks.load_state() or {}
        self.cli_session = state.get("cli_session")
        self._write_configs()
        self.hooks.event(
            {
                "type": "start",
                "provider": c.kind,
                "model": c.model,
                "effort": c.effort,
                "system": c.system[:20000],
                "cli": NPM_PACKAGES[c.kind],
            }
        )
        prompt = c.task or "Begin."
        if c.previous_report:
            prompt += "\n\n" + CONTINUED.format(report=c.previous_report)
        restarted = bool(state)
        resume = restarted and bool(self.cli_session) and c.kind in RESUMABLE
        if resume:
            prompt = "Your process was restarted; carry on where you were."
        elif restarted:
            self.stream.turns = int(state.get("turns") or 0)
            prompt = self._fresh(["Your process was restarted."], str(state.get("last_text") or ""))
        failures = resumes = 0
        try:
            while True:
                code = self._once(prompt, resume=resume)
                self.hooks.save_state(
                    {
                        "cli_session": self.cli_session,
                        "turns": self.stream.turns,
                        "last_text": self.stream.last_text[:20_000],
                    }
                )
                if self.stop_reason:
                    break
                if code != 0:
                    failures += 1
                    if failures >= FAILURES_MAX:
                        self.status, self.stop_reason = (
                            "error",
                            f"{c.kind} failed {failures} times in a row",
                        )
                        break
                    time.sleep(min(60.0, 15.0 * failures))
                else:
                    failures = 0
                left = (c.deadline - time.time()) if c.deadline else None
                if left is None and code == 0 and not self.injected:
                    self.stop_reason = "the driver finished"
                    break
                if left is not None and left < WRAP_UP_S:
                    self.stop_reason = (
                        "time is up"
                        if left <= 0
                        else "the driver wrote its report near the deadline"
                    )
                    break
                if resumes >= MAX_RESUMES:
                    self.stop_reason = f"resumed {MAX_RESUMES} times"
                    break
                resumes += 1
                notes = list(self.injected)
                self.injected.clear()
                if left is not None:
                    notes.insert(0, KEEP_GOING.format(left=_hm(left), wrap=WRAP_UP_S // 60))
                if c.kind in RESUMABLE:
                    prompt = "\n\n".join(notes) or "Carry on."
                    resume = True
                else:
                    prompt = self._fresh(notes)
        finally:
            for event in self.stream.close():
                self.hooks.event(event)
            shutil.rmtree(self.home, ignore_errors=True)
        reason = self.stop_reason or "the driver finished"
        self.hooks.event(
            {
                "type": "end",
                "status": self.status,
                "reason": reason,
                "turns": self.stream.turns,
                "text": self.stream.last_text,
            }
        )
        return RunResult(self.status, self.stream.turns, reason, self.stream.last_text)  # type: ignore[arg-type]

    def _fresh(self, notes: list[str], last: str | None = None) -> str:
        """The prompt that starts a new conversation on the same task (a CLI that keeps no
        session): the task, the agent's last message, where its work is, and the notes."""
        c = self.config
        last = self.stream.last_text if last is None else last
        parts = [FRESH.format(task=c.task or "(none given)", last=last or "(none)")]
        if c.previous_report:
            parts.append(CONTINUED.format(report=c.previous_report))
        return "\n\n".join([*parts, *notes])

    def _once(self, prompt: str, *, resume: bool) -> int:
        argv = self._argv(prompt, resume=resume)
        proc = subprocess.Popen(
            argv,
            cwd=self.work,
            env=self._env(),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            start_new_session=True,
        )
        self.proc = proc
        done = threading.Event()
        guard = threading.Thread(target=self._guard, args=(proc, done), daemon=True)
        guard.start()
        assert proc.stdout is not None
        try:
            for raw in proc.stdout:
                line = raw.strip()
                if not line:
                    continue
                try:
                    ev = json.loads(line)
                except ValueError:
                    print(f"{self.config.kind}: {line[:300]}", flush=True)
                    continue
                if not isinstance(ev, dict):
                    continue
                for event in self.stream.feed(ev):
                    self.hooks.event(event)
                sid = self.stream.session_id
                if sid and (self.config.kind != "claude-code" or not self.cli_session):
                    self.cli_session = sid
                self._check_model()
        finally:
            proc.wait()
            done.set()
            guard.join(timeout=5)
        return int(proc.returncode or 0)

    def _check_model(self) -> None:
        wanted = self.config.model
        wrong = sorted(m for m in self.stream.models if not _same_model(m, wanted))
        if wrong and not self.stop_reason:
            self.status, self.stop_reason = (
                "stopped",
                f"the CLI answered with {', '.join(wrong)}, not {wanted}",
            )
            self._kill()

    def _guard(self, proc: subprocess.Popen[str], done: threading.Event) -> None:
        """Every few seconds: the deadline, the gateway (halt, pause, limits) and the user's
        commands (stop, pause, a message for the agent)."""
        while not done.wait(5.0):
            c = self.config
            if c.deadline and time.time() >= c.deadline:
                self.status, self.stop_reason = "done", "time is up"
                self._kill()
                return
            try:
                gate = self.hooks.gateway_state()
            except Exception:
                gate = {}
            if gate.get("halted") or gate.get("paused"):
                self.status = "halted" if gate.get("halted") else "paused"
                self.stop_reason = str(gate.get("halted") or gate.get("paused"))
                self._kill()
                return
            try:
                commands = self.hooks.commands()
            except Exception:
                commands = []
            for cmd in commands:
                kind = cmd.get("type")
                if kind in ("stop", "pause"):
                    self.status = "stopped" if kind == "stop" else "paused"
                    self.stop_reason = f"{self.status} by the user"
                    self._kill()
                    return
                if kind == "inject" and cmd.get("text"):
                    # a headless CLI takes no message mid-turn: it is the next resume's prompt
                    self.injected.append(str(cmd["text"]))

    def _kill(self) -> None:
        proc = self.proc
        if proc is None or proc.poll() is not None:
            return
        with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
            os.killpg(proc.pid, 15)
        try:
            proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
                os.killpg(proc.pid, 9)


def _same_model(seen: str, wanted: str) -> bool:
    """A CLI may report a dated or prefixed id for the model asked for."""
    a, b = seen.lower().removeprefix("models/"), wanted.lower().removeprefix("models/")
    return a == b or a.startswith(b + "-") or a.startswith(b + "@")


def _private(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    path.chmod(0o600)


def tool_reference(tools: list[dict[str, Any]], server: str = "wspx") -> str:
    """Each tool's signature and description, for a CLI that defers MCP schemas (Codex gives
    GPT-6.2 models one ``exec`` tool, with MCP tools as ``tools.mcp__<server>__<name>``)."""
    out = [
        "# wspx tool reference",
        f"Call these from `exec` as `tools.mcp__{server}__<name>({{...}})`. `?` marks an optional "
        "argument.",
    ]
    for t in tools:
        schema = t.get("inputSchema") or t.get("input_schema") or t.get("parameters") or {}
        required = set(schema.get("required", []))
        lines = [
            f"## tools.mcp__{server}__{t['name']}",
            " ".join(str(t.get("description", "")).split()),
        ]
        for name, p in (schema.get("properties") or {}).items():
            desc = " ".join(str(p.get("description", "")).split())
            kind = p.get("type") or (
                "|".join(str(x.get("type")) for x in p.get("anyOf", [])) or "any"
            )
            lines.append(
                f"- {name}{'' if name in required else '?'}: {kind}"
                + (f" — {desc[:600]}" if desc else "")
            )
        out.append("\n".join(lines))
    return "\n\n".join(out)
