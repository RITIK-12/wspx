"""``wspx connect claude|codex|gemini``: point a local agent at the hosted MCP endpoint."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

from wspx.errors import WspxError
from wspx.integrations import read


def claude(url: str, token: str, session: str, *, project: Path) -> list[str]:
    """Register the MCP server, add HTTP hooks for the trace, and install the skill."""
    done = []
    if shutil.which("claude") is None:
        raise WspxError("the `claude` CLI is not on PATH; install Claude Code first")
    cmd = [
        "claude",
        "mcp",
        "add",
        "--transport",
        "http",
        "wspx",
        f"{url.rstrip('/')}/mcp/",
        "--header",
        f"Authorization: Bearer {token}",
        "--header",
        f"X-Wspx-Session: {session}",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0 and "already exists" not in proc.stderr:
        raise WspxError(f"claude mcp add failed: {proc.stderr.strip()}")
    done.append("registered the wspx MCP server")
    settings = project / ".claude" / "settings.json"
    data = json.loads(settings.read_text()) if settings.exists() else {}
    # a command hook: `wspx hook claude-code` reads the agent's transcript, so its messages,
    # reasoning and token use reach the trace as turns (an HTTP hook carries only the event)
    hook: dict[str, Any] = {"type": "command", "command": "wspx hook claude-code"}
    hooks = data.setdefault("hooks", {})
    ingest = f"{url.rstrip('/')}/api/ingest/claude-code"
    for event in ("PreToolUse", "PostToolUse", "UserPromptSubmit", "Stop"):
        entries = [
            h
            for h in hooks.setdefault(event, [])
            if not h.get("hooks", [{}])[0].get("url", "").startswith(ingest)  # older http hooks
        ]
        if not any(h.get("hooks", [{}])[0].get("command") == hook["command"] for h in entries):
            entries.append({"matcher": "*", "hooks": [hook]})
        hooks[event] = entries
    settings.parent.mkdir(parents=True, exist_ok=True)
    settings.write_text(json.dumps(data, indent=2) + "\n")
    done.append(f"added trace hooks to {settings}")
    skill = project / ".claude" / "skills" / "wspx" / "SKILL.md"
    skill.parent.mkdir(parents=True, exist_ok=True)
    skill.write_text(read("SKILL.md"))
    done.append(f"installed the skill at {skill}")
    return done


def codex(url: str, token: str, session: str, *, project: Path) -> list[str]:
    """Add the local stdio MCP proxy and command hooks to ``.codex/config.toml``; install the skill."""
    done = []
    config = project / ".codex" / "config.toml"
    config.parent.mkdir(parents=True, exist_ok=True)
    text = config.read_text() if config.exists() else ""
    if "[mcp_servers.wspx]" not in text:
        text += (
            "\n[mcp_servers.wspx]\n"
            'command = "wspx"\n'
            'args = ["mcp"]\n'
            f'env = {{ WSPX_URL = "{url}", WSPX_TOKEN = "{token}", WSPX_SESSION = "{session}" }}\n'
        )
    if "wspx hook codex" not in text:
        text += read("codex-hooks.toml")
    config.write_text(text)
    done.append(f"configured {config}")
    skill = project / ".codex" / "skills" / "wspx" / "SKILL.md"
    skill.parent.mkdir(parents=True, exist_ok=True)
    skill.write_text(read("SKILL.md"))
    agents = project / "AGENTS.md"
    snippet = read("AGENTS.snippet.md")
    if not agents.exists() or "wspx" not in agents.read_text():
        agents.write_text((agents.read_text() + "\n" if agents.exists() else "") + snippet)
        done.append("added the wspx section to AGENTS.md")
    done.append(f"installed the skill at {skill}")
    return done


GEMINI_HOOKS = ("BeforeAgent", "BeforeTool", "AfterTool", "AfterAgent")
"""Gemini CLI's events ``wspx hook gemini-cli`` forwards: prompts, answers, wspx tool calls."""


def gemini(url: str, token: str, session: str, *, project: Path) -> list[str]:
    """Add the local stdio MCP proxy and trace hooks to ``.gemini/settings.json``; install
    the skill and the wspx section of ``GEMINI.md``. The proxy reads the deployment and
    token from wspx's own config, so neither is written into the project."""
    del url, token
    done = []
    settings = project / ".gemini" / "settings.json"
    try:
        data: dict[str, Any] = json.loads(settings.read_text()) if settings.exists() else {}
    except json.JSONDecodeError as exc:
        raise WspxError(
            f"{settings} is not plain JSON ({exc}); add the wspx server by hand"
        ) from exc
    data.setdefault("mcpServers", {})["wspx"] = {
        "command": "wspx",
        "args": ["mcp"],
        "env": {"WSPX_SESSION": session},
        "cwd": str(project),
        "timeout": 3_600_000,  # a test or eval can take a while; Gemini's default is 10 min
        "description": "wspx: weight-space tools on the session's lab",
    }
    hook = {"name": "wspx-trace", "type": "command", "command": "wspx hook gemini-cli"}
    hooks = data.setdefault("hooks", {})
    for event in GEMINI_HOOKS:
        entries = hooks.setdefault(event, [])
        if not any(
            h.get("command") == hook["command"] for e in entries for h in e.get("hooks", [])
        ):
            entries.append({"hooks": [hook]})
    settings.parent.mkdir(parents=True, exist_ok=True)
    settings.write_text(json.dumps(data, indent=2) + "\n")
    done.append(f"configured {settings}")
    skill = project / ".gemini" / "skills" / "wspx" / "SKILL.md"
    skill.parent.mkdir(parents=True, exist_ok=True)
    skill.write_text(read("SKILL.md"))
    context = project / "GEMINI.md"
    snippet = read("AGENTS.snippet.md")
    if not context.exists() or "wspx" not in context.read_text():
        context.write_text((context.read_text() + "\n" if context.exists() else "") + snippet)
        done.append("added the wspx section to GEMINI.md")
    done.append(f"installed the skill at {skill}")
    return done
