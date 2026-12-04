"""Run a session's driver against a control plane and a gateway.

The runner holds a runner token (for its session's tool calls and events) and
an LLM token (for the gateway). It never holds a provider key, never runs
model-written code and never touches weights.

``python -m wspx.driver.run`` reads ``WSPX_*`` variables (see ``run_from_env``).
"""

from __future__ import annotations

import contextlib
import json
import os
import zlib
from collections.abc import Mapping
from typing import Any

import httpx

from wspx.driver.cli import parse as parse_cli
from wspx.driver.loop import Hooks, Runner, RunnerConfig, RunResult, ToolReply
from wspx.driver.providers import Provider, make_provider
from wspx.integrations import skill_text


class ControlHooks:
    def __init__(
        self,
        control_url: str,
        gateway_url: str,
        session: str,
        runner_token: str,
        llm_token: str,
        *,
        runner_id: str = "",
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.session = session
        self.runner_id = runner_id
        """Names this runner's input: a restart of the same input resumes its checkpoint."""
        self.turn = 0
        self.control = httpx.Client(
            base_url=control_url.rstrip("/"),
            timeout=3600.0,
            transport=transport,
            headers={"authorization": f"Bearer {runner_token}"},
            follow_redirects=True,  # Modal's 303 for requests past 150 s (a cold lab)
            max_redirects=40,
        )
        self.gateway = (
            httpx.Client(
                base_url=gateway_url.rstrip("/"),
                timeout=30.0,
                transport=transport,
                headers={"x-api-key": llm_token},
            )
            if gateway_url
            else None
        )

    def tool(self, name: str, args: dict[str, Any], call_id: str) -> ToolReply:
        r = self.control.post(
            f"/api/sessions/{self.session}/tools/{name}",
            json={"args": args, "call_id": call_id, "turn": self.turn, "source": "driver"},
        )
        if r.status_code >= 400:
            return ToolReply(
                f"{name}: control plane error {r.status_code}: {r.text[:500]}", ok=False
            )
        data = r.json()
        return ToolReply(
            data.get("summary", ""), bool(data.get("ok", True)), list(data.get("attachments") or [])
        )

    def blob(self, oid: str) -> bytes:
        r = self.control.get(f"/api/sessions/{self.session}/attachments/{oid}")
        r.raise_for_status()
        return r.content

    def gateway_state(self) -> dict[str, Any]:
        if self.gateway is None:
            return {}
        try:
            data: dict[str, Any] = self.gateway.get("/v1/session").json()
            return data
        except httpx.HTTPError:
            return {"paused": "the gateway is unreachable; calls stop until it returns"}

    def commands(self) -> list[dict[str, Any]]:
        data: list[dict[str, Any]] = self.control.get(
            f"/api/sessions/{self.session}/commands"
        ).json()["commands"]
        return data

    def workspace(self) -> str:
        return str(
            self.control.get(f"/api/sessions/{self.session}/workspace").json().get("workspace", "")
        )

    def event(self, event: dict[str, Any]) -> None:
        if event.get("type") in ("turn", "resume"):
            self.turn = int(event.get("turn", event.get("turns", self.turn)))
        # The trace is best-effort; the call log on the control plane is authoritative.
        with contextlib.suppress(httpx.HTTPError):
            self.control.post(f"/api/sessions/{self.session}/events", json=event)

    def save_state(self, state: dict[str, Any]) -> None:
        if not self.runner_id:
            return
        body = zlib.compress(json.dumps(state, default=str).encode())
        # best-effort like the trace: a missed checkpoint costs at most one step on a restart
        with contextlib.suppress(httpx.HTTPError):
            self.control.put(
                f"/api/sessions/{self.session}/driver-state",
                params={"runner": self.runner_id},
                content=body,
                headers={"content-type": "application/octet-stream"},
            )

    def load_state(self) -> dict[str, Any] | None:
        if not self.runner_id:
            return None
        r = self.control.get(
            f"/api/sessions/{self.session}/driver-state", params={"runner": self.runner_id}
        )
        if r.status_code != 200 or not r.content:
            return None
        state: dict[str, Any] = json.loads(zlib.decompress(r.content))
        return state

    def hooks(self) -> Hooks:
        return Hooks(
            tool=self.tool,
            gateway_state=self.gateway_state,
            commands=self.commands,
            workspace=self.workspace,
            event=self.event,
            save_state=self.save_state,
            load_state=self.load_state,
            blob=self.blob,
        )


def run_from_env(
    env: Mapping[str, str] | None = None,
    *,
    provider: Provider | None = None,
    transport: httpx.BaseTransport | None = None,
) -> RunResult:
    env = env or os.environ
    hooks = ControlHooks(
        env["WSPX_CONTROL_URL"],
        env.get("WSPX_GATEWAY_URL", ""),
        env["WSPX_SESSION"],
        env["WSPX_RUNNER_TOKEN"],
        env["WSPX_LLM_TOKEN"],
        runner_id=env.get("WSPX_RUNNER_ID", ""),
        transport=transport,
    )
    deny = frozenset(t for t in env.get("WSPX_TOOLS_DENY", "").split(",") if t)
    previous = env.get("WSPX_PREVIOUS_REPORT", "")
    cli = parse_cli(env["WSPX_DRIVER"]) if provider is None else None
    if cli is not None:
        return _run_cli(cli, env, hooks, deny, previous)
    if provider is None:
        provider = make_provider(
            env["WSPX_DRIVER"], gateway=env["WSPX_GATEWAY_URL"], token=env["WSPX_LLM_TOKEN"]
        )
    task = env.get("WSPX_TASK", "")
    if previous:
        task += (
            "\n\nThis session continues an earlier run: its commits, evals and traces are here "
            f"(vcs log, test). The earlier run's final report:\n\n{previous}"
        )
    config = RunnerConfig(
        system=skill_text(),
        task=task,
        effort=env.get("WSPX_EFFORT", "high"),
        deny=deny,
        attachments=json.loads(env.get("WSPX_ATTACHMENTS") or "[]"),
        vision=env.get("WSPX_DRIVER_IMAGES", "auto") != "off",
        extra_tools=json.loads(env.get("WSPX_EXTRA_TOOLS") or "[]"),
        deadline=float(env["WSPX_DEADLINE"]) if env.get("WSPX_DEADLINE") else None,
    )
    return Runner(provider, hooks.hooks(), config).run()


def _run_cli(
    cli: tuple[str, str],
    env: Mapping[str, str],
    hooks: ControlHooks,
    deny: frozenset[str],
    previous: str,
) -> RunResult:
    from wspx.driver.cli import CliConfig, CliDriver, tool_reference
    from wspx.tools import mcp_tools

    kind, model = cli
    extra = json.loads(env.get("WSPX_EXTRA_TOOLS") or "[]")
    tools = [t for t in mcp_tools() if t["name"] not in deny] + [
        {
            "name": t["name"],
            "description": t.get("description", ""),
            "inputSchema": t.get("parameters") or {},
        }
        for t in extra
        if t["name"] not in deny
    ]
    deadline = float(env["WSPX_DEADLINE"]) if env.get("WSPX_DEADLINE") else None
    config = CliConfig(
        kind=kind,
        model=model,
        system=skill_text() + DRIVER_NOTES.get(kind, ""),
        task=env.get("WSPX_TASK", ""),
        control_url=env["WSPX_CONTROL_URL"],
        gateway_url=env.get("WSPX_GATEWAY_URL", ""),
        runner_token=env["WSPX_RUNNER_TOKEN"],
        llm_token=env["WSPX_LLM_TOKEN"],
        session=env["WSPX_SESSION"],
        effort=env.get("WSPX_EFFORT", "high"),
        deny=deny,
        deadline=deadline,
        previous_report=previous,
        tool_reference=tool_reference(tools) if kind == "codex" else "",
    )
    return CliDriver(config, hooks.hooks()).run()


DRIVER_NOTES = {
    "claude-code": "\n\nCall wspx's tools directly, as `mcp__wspx__<name>`; one lab call at a "
    "time (the lab runs one call at a time). Long calls block; use `jobs` for long runs.",
    "codex": "\n\nCall wspx's tools from `exec` as `tools.mcp__wspx__<name>({...})` (the tool "
    "reference below lists their arguments); one lab call at a time.",
    "gemini-cli": "\n\nCall wspx's tools (from the wspx MCP server) one at a time: the lab runs "
    "one call at a time.",
}


def main() -> None:
    result = run_from_env()
    print(f"wspx driver: {result.status} after {result.turns} turn(s): {result.reason}", flush=True)


if __name__ == "__main__":
    main()
