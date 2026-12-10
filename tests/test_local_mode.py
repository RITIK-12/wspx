"""Local mode: keys in the keychain, the CLI's local and cloud targets, and the tools a local
driver may not use."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from wspx import local_keys
from wspx.cli import config as cli_config
from wspx.cli.main import app
from wspx.errors import WspxError

pytest.importorskip("fastapi")

ANSI = re.compile(r"\x1b\[[0-9;]*m")


class FakeRing:
    """An in-memory keychain."""

    def __init__(self) -> None:
        self.values: dict[tuple[str, str], str] = {}

    def get_password(self, service: str, name: str) -> str | None:
        return self.values.get((service, name))

    def set_password(self, service: str, name: str, value: str) -> None:
        self.values[(service, name)] = value

    def delete_password(self, service: str, name: str) -> None:
        del self.values[(service, name)]


@pytest.fixture
def ring(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> FakeRing:
    fake = FakeRing()
    monkeypatch.setattr(local_keys, "_keyring", lambda: fake)
    monkeypatch.setenv("WSPX_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    for name in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    return fake


def run(*args: str, stdin: str = "") -> tuple[int, str]:
    result = CliRunner().invoke(app, list(args), input=stdin)
    return result.exit_code, ANSI.sub("", result.output)


class TestKeychain:
    def test_keys_round_trip(self, ring: FakeRing) -> None:
        local_keys.set_key("anthropic", "sk-a")
        assert local_keys.keys() == {"anthropic": "sk-a"}
        assert local_keys.remove_key("anthropic")
        assert not local_keys.remove_key("anthropic")
        assert local_keys.keys() == {}

    def test_unknown_provider(self, ring: FakeRing) -> None:
        with pytest.raises(WspxError, match="expected one of"):
            local_keys.set_key("nope", "x")

    def test_compat_presets_and_keys(self, ring: FakeRing) -> None:
        assert local_keys.set_compat("ollama") == "http://127.0.0.1:11434/v1"
        local_keys.set_compat("box", "http://10.0.0.2:9000/v1", key="k")
        assert local_keys.compat() == {
            "ollama": ("http://127.0.0.1:11434/v1", None),
            "box": ("http://10.0.0.2:9000/v1", "k"),
        }
        assert local_keys.remove_compat("box")
        assert ("wspx", "compat:box") not in ring.values
        with pytest.raises(WspxError, match="no preset"):
            local_keys.set_compat("mine")
        with pytest.raises(WspxError, match="lowercase"):
            local_keys.set_compat("Bad Name", "http://x")

    def test_no_usable_keychain(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # the conftest's backend raises, as a headless Linux's would
        assert local_keys.keys() == {}
        with pytest.raises(WspxError, match="no usable keychain"):
            local_keys.set_key("openai", "sk")


class TestGateway:
    def test_keychain_and_environment_merge_and_reload(
        self, ring: FakeRing, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from wspx.control.local import local_stack

        local_keys.set_key("anthropic", "from-keychain")
        local_keys.set_key("openai", "from-keychain")
        monkeypatch.setenv("OPENAI_API_KEY", "from-env")
        _, gateway = local_stack(tmp_path / "store", port=9100, token="t")
        assert gateway.keys == {"anthropic": "from-keychain", "openai": "from-env"}
        keys_dict = gateway.keys
        local_keys.set_compat("ollama")
        local_keys.set_key("google", "g")
        assert gateway.reload is not None
        gateway.reload()
        assert gateway.keys is keys_dict  # updated in place: requests read it live
        assert gateway.keys["google"] == "g"
        assert gateway.compat == {"ollama": ("http://127.0.0.1:11434/v1", None)}

    def test_recycle_reloads_locally(self, ring: FakeRing, tmp_path: Path) -> None:
        from starlette.testclient import TestClient

        from wspx.control.local import local_stack
        from wspx.gateway.app import create_app

        _, gateway = local_stack(tmp_path / "store", port=9100, token="t")
        local_keys.set_key("anthropic", "later")
        client = TestClient(create_app(gateway))
        r = client.post(
            "/admin/recycle", headers={"authorization": f"Bearer {gateway.admin_token}"}
        )
        assert r.status_code == 200, r.text
        assert r.json() == {"recycled": True}
        assert gateway.keys["anthropic"] == "later"


class TestTargets:
    def test_local_and_cloud_are_kept_apart(self, ring: FakeRing) -> None:
        cfg = cli_config.load()
        cli_config.set_cloud(cfg, "https://x.modal.run", "cloud-token")
        cli_config.save(cfg)
        cfg = cli_config.load()
        cli_config.set_local(cfg, "http://127.0.0.1:8765", "local-token")
        cli_config.save(cfg)
        loaded = cli_config.load()
        assert (loaded.use, loaded.url, loaded.token) == (
            "local",
            "http://127.0.0.1:8765",
            "local-token",
        )
        code, out = run("use", "cloud")
        assert code == 0, out
        assert "https://x.modal.run" in out
        loaded = cli_config.load()
        assert (loaded.url, loaded.token) == ("https://x.modal.run", "cloud-token")
        assert (loaded.local_url, loaded.local_token) == ("http://127.0.0.1:8765", "local-token")
        code, _ = run("use", "local")
        assert cli_config.load().token == "local-token"
        # a later deploy keeps the token it had when it gets none back
        cfg = cli_config.load()
        cli_config.set_cloud(cfg, "https://y.modal.run", None)
        cli_config.save(cfg)
        loaded = cli_config.load()
        assert (loaded.use, loaded.url, loaded.token) == (
            "cloud",
            "https://y.modal.run",
            "cloud-token",
        )

    def test_use_rejects_other_targets(self, ring: FakeRing) -> None:
        code, out = run("use", "mars")
        assert code == 1
        assert "expected local or cloud" in out

    def test_old_config_files_mean_cloud(self, ring: FakeRing) -> None:
        path = cli_config.path()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('session = ""\n\n[cloud]\nurl = "https://x"\ntoken = "t"\n')
        loaded = cli_config.load()
        assert (loaded.use, loaded.url, loaded.token) == ("cloud", "https://x", "t")

    def test_require_names_both_ways_to_start(self, ring: FakeRing) -> None:
        with pytest.raises(WspxError, match="wspx up"):
            cli_config.require(cli_config.load())


class TestKeysCommand:
    def test_local_keys_go_to_the_keychain(self, ring: FakeRing) -> None:
        run("use", "local")
        code, out = run("keys", "set", "anthropic", stdin="sk-1\n")
        assert code == 0, out
        assert ring.values[("wspx", "anthropic")] == "sk-1"
        assert "wspx up" in out  # nothing running: it is used on the next start
        code, out = run("keys", "set", "hf", stdin="hf-1\n")
        assert ring.values[("wspx", "hf-router")] == "hf-1"
        code, out = run("keys", "set", "compat:ollama", stdin="\n")
        assert code == 0, out
        assert "openai-compatible:ollama#<model>" in out
        code, out = run("keys", "list")
        assert code == 0, out
        assert re.search(r"anthropic\s+set, not checked", out)
        assert re.search(r"openai\s+not set", out)
        assert "compat:ollama  http://127.0.0.1:11434/v1" in out
        code, out = run("keys", "rm", "anthropic")
        assert ("wspx", "anthropic") not in ring.values
        code, out = run("keys", "rm", "anthropic")
        assert "no anthropic key is stored" in out

    def test_compat_needs_local_mode(self, ring: FakeRing) -> None:
        code, out = run("keys", "set", "compat:ollama", stdin="\n")
        assert code == 1
        assert "wspx use local" in out


class TestRunTools:
    def _manager(self, tmp_path: Path, **kw: Any) -> Any:
        from wspx.control.sessions import SessionManager
        from wspx.control.tracedb import TraceDB
        from wspx.store import Store

        backend: Any = None  # no session here starts a lab
        return SessionManager(
            Store(tmp_path / "store"), TraceDB(tmp_path / "trace.db"), backend, **kw
        )

    def test_local_sessions_cannot_run_code(self, tmp_path: Path) -> None:
        manager = self._manager(tmp_path, deny_tools=("run",), allow_project_tools=False)
        record = manager.create(model="m")
        assert "run" in record.tools_deny
        with pytest.raises(WspxError, match="--allow-run"):
            manager.create(model="m", tools=[{"name": "t", "call": "tools.py:t"}])

    def test_allow_run(self, tmp_path: Path) -> None:
        manager = self._manager(tmp_path)
        assert "run" not in manager.create(model="m").tools_deny

    def test_local_stack_turns_run_off(self, tmp_path: Path) -> None:
        from wspx.control.local import local_stack

        settings, _ = local_stack(tmp_path / "s", port=9100, token="t")
        assert settings.deny_tools == ("run",)
        assert not settings.allow_project_tools
        settings, _ = local_stack(tmp_path / "s", port=9100, token="t", allow_run=True)
        assert settings.deny_tools == ()
        assert settings.allow_project_tools


class TestUp:
    def test_engine_step(self, ring: FakeRing, monkeypatch: pytest.MonkeyPatch) -> None:
        from wspx import engines
        from wspx.cli import main

        machine = engines.Machine(system="linux", arch="x86_64", release="6.8", glibc=(2, 39))
        monkeypatch.setattr(engines, "detect", lambda: machine)
        installs: list[str] = []
        monkeypatch.setattr(main, "_install_builds", lambda todo: installs.extend(todo) or [])
        monkeypatch.setattr(engines, "find_python", lambda engine: None)
        out: list[str] = []
        monkeypatch.setattr(main.typer, "echo", lambda text="": out.append(str(text)))
        main._engine_step(yes=False)  # no terminal to ask on: says how, installs nothing
        assert installs == []
        assert "`wspx engines install`" in out[-1]
        main._engine_step(yes=True)
        assert [b.engine for b in installs] == ["vllm"]
        monkeypatch.setattr(engines, "find_python", lambda engine: "/x/bin/python")
        main._engine_step(yes=True)
        assert out[-1].endswith("(installed)")

    def test_up_records_the_local_target(
        self, ring: FakeRing, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import socket

        from wspx.control import local

        served: list[Any] = []

        def fake_serve(app_: Any, port: int, *, on_ready: Any = None) -> None:
            served.append(port)
            on_ready()

        opened: list[str] = []
        monkeypatch.setattr(local, "serve", fake_serve)
        monkeypatch.setattr("webbrowser.open", opened.append)
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        gateway = port + 1 if port < 65000 else port - 1
        code, out = run(
            "up",
            "--no-engine-check",
            "--port",
            str(port),
            "--gateway-port",
            str(gateway),
            "--store",
            str(tmp_path / "store"),
        )
        assert code == 0, out
        assert served == [port]
        assert opened
        assert opened[0].startswith(f"http://127.0.0.1:{port}/#token=wspx_")
        assert "cannot use `run`" in out
        loaded = cli_config.load()
        assert (loaded.use, loaded.url) == ("local", f"http://127.0.0.1:{port}")
