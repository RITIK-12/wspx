from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from wspx import __version__
from wspx.cli import config as cli_config
from wspx.cli import main

runner = CliRunner()


@pytest.fixture(autouse=True)
def isolated_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    for var in ("WSPX_URL", "WSPX_TOKEN", "WSPX_SESSION"):
        monkeypatch.delenv(var, raising=False)


class FakeControl:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str, dict[str, Any]]] = []

    def tool(self, sid: str, name: str, args: dict[str, Any]) -> dict[str, Any]:
        self.calls.append((sid, name, args))
        return {"summary": f"{name} ran", "ok": True}

    def limits(self) -> list[dict[str, Any]]:
        return []

    uploads: list[bytes]
    created: list[dict[str, Any]]

    def upload_project(self, snapshot: bytes) -> str:
        self.uploads = [*getattr(self, "uploads", []), snapshot]
        return "sha256:" + "a" * 64

    def upload_files(self, project: Any) -> tuple[str, int, int]:
        self.uploads = [*getattr(self, "uploads", []), project.pack()]
        return "sha256:" + "a" * 64, 1, 10

    def new(self, **body: Any) -> dict[str, Any]:
        self.created = [*getattr(self, "created", []), body]
        return {"id": "s_new", **body}


def test_version() -> None:
    result = runner.invoke(main.app, ["--version"])
    assert result.output.strip() == __version__


def test_config_roundtrip() -> None:
    path = cli_config.save(cli_config.CliConfig("https://x.modal.run", 'tok"en', "s_1"))
    assert oct(path.stat().st_mode)[-3:] == "600"
    loaded = cli_config.load()
    assert (loaded.url, loaded.token, loaded.session) == ("https://x.modal.run", 'tok"en', "s_1")


def test_commands_need_a_deployment() -> None:
    result = runner.invoke(main.app, ["arch", "--session", "s_1"])
    assert result.exit_code != 0


def test_tool_commands_and_edit_arguments(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = FakeControl()
    monkeypatch.setattr(main, "_control", lambda: fake)
    cli_config.save(cli_config.CliConfig("u", "t", "s_9"))
    assert (
        runner.invoke(
            main.app, ["grep", "colnorm > 4σ", "--in", "L*.mlp.down", "--top", "5"]
        ).exit_code
        == 0
    )
    assert fake.calls[-1] == (
        "s_9",
        "grep",
        {"expression": "colnorm > 4σ", "in": "L*.mlp.down", "top": 5},
    )
    result = runner.invoke(
        main.app,
        ["edit", "project_out", "direction=dir:loop", 'targets=["L19.mlp.down"]', "strength=0.5"],
    )
    assert result.exit_code == 0, result.output
    assert fake.calls[-1][2] == {
        "op": "project_out",
        "precision": "merged",
        "args": {"direction": "dir:loop", "targets": ["L19.mlp.down"], "strength": 0.5},
    }
    runner.invoke(main.app, ["vcs", "commit", "-m", "msg"])
    assert fake.calls[-1][2] == {"action": "commit", "message": "msg", "force": False}
    runner.invoke(main.app, ["vcs", "checkout", "HEAD~1"])
    assert fake.calls[-1][2]["rev"] == "HEAD~1"
    merge = ["vcs", "merge", "exp", "--strategy", "L12.mlp.down=orthogonalize"]
    assert runner.invoke(main.app, merge).exit_code == 0
    assert fake.calls[-1][2]["strategies"] == {"L12.mlp.down": "orthogonalize"}
    assert runner.invoke(main.app, [*merge[:3], "--strategy", "orthogonalize"]).exit_code == 1
    runner.invoke(main.app, ["vcs", "bisect", "facts", "--good", "base", "--bad", "HEAD"])
    assert (
        fake.calls[-1][2] | {"good": "base", "bad": "HEAD", "suite": "facts"} == fake.calls[-1][2]
    )
    runner.invoke(main.app, ["vcs", "diff", "HEAD~1", "HEAD"])
    assert (fake.calls[-1][2]["a"], fake.calls[-1][2]["b"]) == ("HEAD~1", "HEAD")
    runner.invoke(main.app, ["vcs", "log", "-n", "3"])
    assert fake.calls[-1][2]["n"] == 3
    runner.invoke(main.app, ["run", "scripts/probe.py", "a", "b"])
    assert fake.calls[-1][2] == {"script": "scripts/probe.py", "args": ["a", "b"]}
    assert "no limits are set" in runner.invoke(main.app, ["limits"]).output


def test_compose(tmp_path: Path) -> None:
    from wspx.cloud.compose import write_compose

    path = write_compose(tmp_path)
    text = path.read_text()
    assert f"wspx[gateway]=={__version__}" in text
    assert "internal: true" in text
    assert "WSPX_API_TOKEN=wspx_" in (tmp_path / ".env").read_text()


def test_client_install_never_imports_torch() -> None:
    code = "import sys, wspx, wspx.cli.main, wspx.tools; assert 'torch' not in sys.modules, 'torch imported'"
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr


def test_config_keeps_a_current_session_per_project() -> None:
    cfg = cli_config.CliConfig("u", "t", "s_global")
    cfg.set_current("/work/a", "s_a")
    cfg.set_current("/work/b c", "s_b")
    cli_config.save(cfg)
    loaded = cli_config.load()
    assert loaded.current("") == "s_global"
    assert (loaded.current("/work/a"), loaded.current("/work/b c")) == ("s_a", "s_b")
    assert loaded.current("/elsewhere") == ""


def test_init_then_new_takes_defaults_and_files_from_the_project(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = tmp_path / "loops"
    (project / "data").mkdir(parents=True)
    (project / "data" / "loops.jsonl").write_text('{"prompt": "Wait"}\n')
    monkeypatch.chdir(project)
    result = runner.invoke(main.app, ["init", "--model", "Qwen/Qwen3-0.6B", "--gpu", "L4"])
    assert result.exit_code == 0, result.output
    assert runner.invoke(main.app, ["init"]).exit_code != 0  # never overwrites

    fake = FakeControl()
    monkeypatch.setattr(main, "_control", lambda: fake)
    result = runner.invoke(main.app, ["new", "remove the loop direction"])
    assert result.exit_code == 0, result.output
    body = fake.created[0]
    assert (body["model"], body["gpu"], body["project"]) == ("Qwen/Qwen3-0.6B", "L4", "loops")
    assert body["driver"] is None  # left commented out by init
    assert body["snapshot"] == "sha256:" + "a" * 64
    assert len(fake.uploads) == 1

    # the new session is current here, and only here
    state = cli_config.load()
    assert state.current(str(project.resolve())) == "s_new"
    assert state.current("") == ""
    assert runner.invoke(main.app, ["arch"]).exit_code == 0
    assert fake.calls[-1][0] == "s_new"


def test_new_needs_a_model(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(main, "_control", FakeControl)
    result = runner.invoke(main.app, ["new", "task"])
    assert result.exit_code != 0
    # Typer colours its errors on CI (GITHUB_ACTIONS forces a terminal); compare the text.
    assert "pass --model" in re.sub(r"\x1b\[[0-9;]*m", "", result.output)


def test_a_stopped_deployment_is_a_clear_error() -> None:
    import httpx

    from wspx.cli.client import Control
    from wspx.errors import WspxError

    def stopped(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text="modal-http: app for invoked web endpoint is stopped")

    control = Control("http://control", "t", transport=httpx.MockTransport(stopped))
    with pytest.raises(WspxError, match="wspx deploy"):
        control.sessions()


def test_every_tool_is_a_command_with_every_argument() -> None:
    import inspect

    from wspx.tools import TOOLS

    commands = {c.name or c.callback.__name__: c.callback for c in main.app.registered_commands}  # type: ignore[union-attr]
    for g in main.app.registered_groups:  # `wspx export` is a group with subcommands
        callback = g.typer_instance.registered_callback if g.typer_instance else None
        if g.name and callback is not None and callback.callback is not None:
            commands.setdefault(g.name, callback.callback)
    assert set(TOOLS) <= set(commands)
    # vcs maps its arguments onto positionals and options per action; grep spells `in` --in;
    # export names its output (--name) instead of a path
    mapped = {"vcs": set(), "grep": {"in"}, "activations": {"in"}, "export": {"path"}}
    for name, spec in TOOLS.items():
        fields = {f.alias or k for k, f in spec.args.model_fields.items()}
        params = set(inspect.signature(commands[name]).parameters)
        missing = fields - params - mapped.get(name, set())
        assert name == "vcs" or not missing, f"wspx {name} cannot pass {sorted(missing)}"


def test_slow_answers_are_followed_through_modals_redirect() -> None:
    """Past 150 s Modal answers 303 with a URL that returns the result when it is ready."""
    import httpx

    from wspx.cli.client import Control

    def modal(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            return httpx.Response(303, headers={"location": "/api/sessions/s_1/tools/info?t=x"})
        return httpx.Response(200, json={"summary": "ok", "ok": True})

    control = Control("http://control", "t", transport=httpx.MockTransport(modal))
    assert control.tool("s_1", "info", {})["summary"] == "ok"


def test_the_runner_follows_modals_redirect_too() -> None:
    import httpx

    from wspx.driver.run import ControlHooks

    def modal(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            return httpx.Response(303, headers={"location": "/api/sessions/s_1/tools/ls?t=x"})
        return httpx.Response(200, json={"summary": "listed", "ok": True, "handles": []})

    hooks = ControlHooks("http://c", "", "s_1", "rt", "lt", transport=httpx.MockTransport(modal))
    assert hooks.tool("ls", {}, "call_1").text == "listed"


EXPORT = {
    "format": "wspx-session/1",
    "wspx": "0.0.0",
    "exported": 1795150000.0,
    "session": {"id": "s_1", "model": "m", "driver": "anthropic:x", "task": "find loops"},
    "events": [
        {"id": 1, "kind": "session", "source": "wspx", "ts": 1.0, "payload": {"status": "created"}},
        {
            "id": 2,
            "kind": "start",
            "source": "driver",
            "ts": 2.0,
            "payload": {
                "provider": "anthropic",
                "model": "x",
                "system": "SYSTEM",
                "message": "find",
            },
        },
        {
            "id": 3,
            "kind": "turn",
            "source": "driver",
            "ts": 3.0,
            "payload": {
                "turn": 1,
                "model": "x",
                "reasoning": "I should grep first",
                "text": "",
                "tool_calls": [{"id": "c1", "name": "grep", "args": {"expression": "x"}}],
                "usage": {"input": 4, "output": 90, "cache_read": 6000, "cache_write": 50},
                "latency": 2.0,
            },
        },
        {
            "id": 4,
            "kind": "tool_call",
            "source": "driver",
            "ts": 4.0,
            "payload": {
                "tool": "grep",
                "call_id": "c1",
                "ok": True,
                "summary": "L3.mlp.down[:, 7]",
            },
        },
        {
            "id": 5,
            "kind": "model_io",
            "source": "open_model",
            "ts": 5.0,
            "payload": {
                "tool": "generate",
                "call_id": "c2",
                "turn": 2,
                "omitted": 0,
                "records": [
                    {
                        "kind": "generate",
                        "purpose": "generate",
                        "weights": "base",
                        "prompt": "<|im_start|>system\nBe brief.<|im_end|>",
                        "prompt_tokens": 9,
                        "output": "<think>easy</think>Paris<|im_end|>",
                        "reasoning": "easy",
                        "tool_calls": [],
                        "answer": "Paris",
                        "output_tokens": 5,
                        "stop": "eos",
                    }
                ],
            },
        },
    ],
    "usage": {"groups": [{"provider": "anthropic", "model": "x", "n": 1, "c": 0.01}]},
}


def test_sessions_export_writes_the_whole_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import json

    fake = FakeControl()
    fake.export_session = lambda sid: {**EXPORT, "session": {**EXPORT["session"], "id": sid}}  # type: ignore[attr-defined]
    monkeypatch.setattr(main, "_control", lambda: fake)
    cli_config.save(cli_config.CliConfig("u", "t", "s_1"))
    result = runner.invoke(main.app, ["sessions", "export", "s_1", "-o", str(tmp_path)])
    assert result.exit_code == 0, result.output
    folder = tmp_path / "s_1"
    lines = (folder / "leader.jsonl").read_text().splitlines()
    assert [json.loads(line)["kind"] for line in lines] == ["session", "start", "turn", "tool_call"]
    (exchange,) = (folder / "open-model.jsonl").read_text().splitlines()
    assert json.loads(exchange)["payload"]["records"][0]["answer"] == "Paris"
    model = (folder / "open-model.md").read_text()
    assert "Be brief." in model  # the instruction, as the model saw it
    assert "> easy" in model  # its reasoning
    assert "**Answer**\n\nParis" in model
    md = (folder / "leader.md").read_text()
    assert "Paris" not in md  # the leader's trace is the driver's alone
    assert "> I should grep first" in md  # the driver's reasoning
    assert "in 6,054 (6,000 cache read, 50 written) → out 90 tokens" in md
    assert "L3.mlp.down[:, 7]" in md  # the tool's result
    assert "SYSTEM" in md
    assert json.loads((folder / "session.json").read_text())["usage"]["groups"][0]["n"] == 1


def test_connect_gemini_configures_the_project_without_secrets(tmp_path: Path) -> None:
    import json

    from wspx.cli import connect as conn

    project = tmp_path / "proj"
    project.mkdir()
    (project / ".gemini").mkdir()
    (project / ".gemini" / "settings.json").write_text('{"ui": {"theme": "dark"}}')
    for _ in range(2):  # connecting again changes nothing
        conn.gemini("https://x.modal.run", "secret-token", "s_1", project=project)
    settings = json.loads((project / ".gemini" / "settings.json").read_text())
    assert settings["ui"] == {"theme": "dark"}  # the user's own settings stay
    server = settings["mcpServers"]["wspx"]
    assert server["command"] == "wspx"
    assert server["args"] == ["mcp"]
    assert server["env"] == {"WSPX_SESSION": "s_1"}
    assert "secret-token" not in (project / ".gemini" / "settings.json").read_text()
    for event in ("BeforeAgent", "BeforeTool", "AfterTool", "AfterAgent"):
        hooks = [h for e in settings["hooks"][event] for h in e["hooks"]]
        assert [h["command"] for h in hooks] == ["wspx hook gemini-cli"]
    assert (project / ".gemini" / "skills" / "wspx" / "SKILL.md").is_file()
    assert (project / "GEMINI.md").read_text().count("## wspx") == 1


def test_the_gemini_hook_forwards_only_wspx_tool_calls(monkeypatch: pytest.MonkeyPatch) -> None:
    import json

    sent: list[tuple[str, dict[str, Any]]] = []

    class Recording:
        def __init__(self, *_: Any) -> None:
            pass

        def ingest(self, client: str, payload: dict[str, Any], sid: Any) -> None:
            sent.append((client, payload))

    monkeypatch.setenv("WSPX_URL", "https://x.modal.run")
    monkeypatch.setenv("WSPX_TOKEN", "t")
    monkeypatch.setattr(main, "Control", Recording)
    for payload in (
        {"hook_event_name": "BeforeTool", "tool_name": "run_shell_command", "tool_input": {}},
        {"hook_event_name": "BeforeTool", "tool_name": "mcp_wspx_grep", "tool_input": {}},
        {"hook_event_name": "AfterAgent", "prompt_response": "done"},
    ):
        result = runner.invoke(main.app, ["hook", "gemini-cli"], input=json.dumps(payload))
        assert result.exit_code == 0, result.output
        assert result.output == ""  # Gemini CLI reads a hook's stdout
    assert [p.get("tool_name") for _, p in sent] == ["mcp_wspx_grep", None]
    assert {c for c, _ in sent} == {"gemini-cli"}


def test_keys_take_gemini_as_googles_name(monkeypatch: pytest.MonkeyPatch) -> None:
    stored: list[str] = []
    from wspx.cloud import deploy

    monkeypatch.setattr(deploy, "set_key", lambda provider, value: stored.append(provider))
    result = runner.invoke(main.app, ["keys", "set", "gemini"], input="k\n")
    assert result.exit_code == 0, result.output
    assert stored == ["google"]


def test_render_saves_what_it_returns(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    blobs = {"sha256:v": b"\0\0\0\x18ftypisom", "sha256:s": b"\x89PNG sheet"}

    class Renders(FakeControl):
        def tool(self, sid: str, name: str, args: dict[str, Any]) -> dict[str, Any]:
            self.calls.append((sid, name, args))
            items = [
                {"oid": "sha256:s", "name": "render-ab-sheet.png", "media_type": "image/png"},
                {"oid": "sha256:v", "name": "render-ab.mp4", "media_type": "video/mp4"},
            ]
            return {"summary": "rendered", "ok": True, "attachments": items}

        def attachment(self, sid: str, oid: str) -> tuple[bytes, str]:
            return blobs[oid], "video/mp4" if oid == "sha256:v" else "image/png"

    fake = Renders()
    monkeypatch.setattr(main, "_control", lambda: fake)
    cli_config.save(cli_config.CliConfig("u", "t", "s_9"))
    out = tmp_path / "renders"
    argv = ["render", "a cat waves", "--image", "examples/1.png", "--seed", "2", "--out", str(out)]
    result = runner.invoke(main.app, argv)
    assert result.exit_code == 0, result.output
    assert fake.calls[-1] == (
        "s_9",
        "render",
        {
            "prompt": "a cat waves",
            "image": "examples/1.png",
            "negative": "",
            "preset": "loop",
            "seed": 2,
        },
    )
    assert (out / "render-ab.mp4").read_bytes() == blobs["sha256:v"]
    assert (out / "render-ab-sheet.png").read_bytes() == blobs["sha256:s"]
    listed = runner.invoke(main.app, ["render", "a cat waves"])
    assert "render-ab.mp4: `wspx media get sha256:v`" in re.sub(
        r"\x1b\[[0-9;]*m", "", listed.output
    )
    target = tmp_path / "clip.mp4"
    got = runner.invoke(main.app, ["media", "get", "sha256:v", "-o", str(target)])
    assert got.exit_code == 0, got.output
    assert target.read_bytes() == blobs["sha256:v"]


def test_probes_take_a_render_as_json(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = FakeControl()
    monkeypatch.setattr(main, "_control", lambda: fake)
    cli_config.save(cli_config.CliConfig("u", "t", "s_9"))
    render = '{"image": "examples/1.png", "steps": "0-9"}'
    argv = ["attention", "a cat", "--layer", "L3", "--token", "cat", "--render", render]
    result = runner.invoke(main.app, argv)
    assert result.exit_code == 0, result.output
    assert fake.calls[-1][2]["render"] == {"image": "examples/1.png", "steps": "0-9"}
    assert fake.calls[-1][2]["token"] == "cat"
    bad = runner.invoke(main.app, ["trace", "a cat", "--render", "[1]"])
    assert bad.exit_code != 0
    assert "JSON object" in re.sub(r"\x1b\[[0-9;]*m", "", bad.output)
