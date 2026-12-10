"""``wspx serve``: local labs open as cloud labs do, and the gateway runs beside the control plane."""

from __future__ import annotations

import socket
from pathlib import Path
from typing import Any

import httpx
import pytest

pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from wspx.auth import mint  # noqa: E402
from wspx.control.backend import InProcessLab, SessionRecord, _load_lab  # noqa: E402
from wspx.control.local import local_stack, serve_in_thread  # noqa: E402
from wspx.errors import WspxError  # noqa: E402
from wspx.gateway.app import create_app as create_gateway  # noqa: E402
from wspx.store import Store  # noqa: E402


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def tiny_checkpoint(path: Path) -> Path:
    cfg = transformers.LlamaConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
    )
    transformers.AutoModelForCausalLM.from_config(cfg).save_pretrained(str(path))
    return path


class TestLocalLab:
    def test_a_local_lab_keeps_its_checkpoint_folder(self, tmp_path: Path) -> None:
        # the folder is what patch export and vLLM read: lost when local labs loaded apart
        path = tiny_checkpoint(tmp_path / "m")
        record = SessionRecord(id="s1", model=str(path), dtype="float32")
        lab = _load_lab(record, Store(tmp_path / "store"))
        assert lab.source_dir == path
        assert lab.engine.name == "hf"
        assert record.fingerprint == lab.ir.fingerprint

    def test_engine_hf_is_kept(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        from wspx.lab import server

        seen: dict[str, Any] = {}
        real = server.open_lab

        def spy(store: Any, **kwargs: Any) -> Any:
            seen.update(kwargs)
            return real(store, **kwargs)

        monkeypatch.setattr(server, "open_lab", spy)
        path = tiny_checkpoint(tmp_path / "m")
        record = SessionRecord(id="s1", model=str(path), dtype="float32", revision="main")
        _load_lab(record, Store(tmp_path / "store"))
        assert seen["config"].lab.engine == "hf"
        assert seen["revision"] == "main"
        assert seen["local_only"] is False

    def test_stopping_closes_the_engine(self) -> None:
        closed: list[bool] = []

        class Engine:
            def close(self) -> None:
                closed.append(True)

        class Lab:
            engine = Engine()

        class Server:
            lab = Lab()

            def app(self) -> Any:
                from starlette.applications import Starlette

                return Starlette()

        InProcessLab(Server()).stop()
        assert closed == [True]


class TestLocalGateway:
    def test_settings_share_the_secret_and_admin_token(self, tmp_path: Path) -> None:
        settings, gateway = local_stack(tmp_path / "store", port=9000, token="t")
        assert settings.gateway_url == "http://127.0.0.1:9001"
        assert settings.public_url == "http://127.0.0.1:9000"
        assert gateway.secret == settings.secret
        assert gateway.admin_token == settings.gateway_admin_token
        assert Path(gateway.ledger_path).parent == settings.private

    def test_provider_keys_come_from_the_environment(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
        monkeypatch.setenv("WSPX_COMPAT_OLLAMA_URL", "http://127.0.0.1:11434/v1")
        _, gateway = local_stack(tmp_path / "store", port=9000, token="t", gateway_port=9100)
        assert gateway.keys["anthropic"] == "sk-test"
        assert gateway.compat["ollama"] == ("http://127.0.0.1:11434/v1", None)

    def test_the_gateway_serves_and_checks_session_tokens(self, tmp_path: Path) -> None:
        port = free_port()
        settings, gateway = local_stack(
            tmp_path / "store", port=free_port(), token="t", gateway_port=port
        )
        server = serve_in_thread(create_gateway(gateway), port, name="gateway")
        try:
            url = f"{settings.gateway_url}/v1/anthropic/v1/messages"
            anonymous = httpx.post(url, json={}, timeout=10)
            assert anonymous.status_code == 401
            # a token the control plane signs is one the gateway accepts
            token = mint(settings.secret, "s1", ttl=60)
            signed = httpx.post(url, json={}, headers={"x-api-key": token}, timeout=10)
            assert signed.status_code != 401
        finally:
            server.should_exit = True

    def test_a_taken_port_is_an_error(self, tmp_path: Path) -> None:
        with socket.socket() as taken:
            taken.bind(("127.0.0.1", 0))
            taken.listen()
            port = taken.getsockname()[1]
            _, gateway = local_stack(tmp_path / "store", port=free_port(), token="t")
            with pytest.raises(WspxError, match="could not listen"):
                serve_in_thread(create_gateway(gateway), port, name="gateway", timeout=5)


class TestProcessBackend:
    def test_a_lab_runs_in_its_own_process(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from wspx.control.backend import ProcessBackend

        monkeypatch.setenv("ANTHROPIC_API_KEY", "must-not-reach-the-lab")
        monkeypatch.setenv("WSPX_COMPAT_OLLAMA_URL", "http://127.0.0.1:11434/v1")
        path = tiny_checkpoint(tmp_path / "m")
        store = Store(tmp_path / "store")
        backend = ProcessBackend(store.root, ready_timeout=180)
        record = SessionRecord(
            id="s_proc",
            model=str(path),
            dtype="float32",
            engine="hf",
            driver="openai-compatible:ollama#qwen3:8b",  # a leader on this machine
        )
        lab = backend.start_lab(record)
        try:
            result = lab.call("arch", {}, "c_1", {})
            assert result["ok"], result
            assert result.get("fingerprint")
            health = lab.client.get("/health").json()
            assert health["network"] == "this machine's own (a local lab)"
        finally:
            backend.stop_all()
        with pytest.raises(httpx.HTTPError):
            httpx.get(str(lab.client.base_url) + "/health", timeout=2)

    def test_a_lab_that_cannot_load_says_why(self, tmp_path: Path) -> None:
        from wspx.control.backend import ProcessBackend

        store = Store(tmp_path / "store")
        backend = ProcessBackend(store.root, ready_timeout=120)
        record = SessionRecord(id="s_bad", model=str(tmp_path / "missing"), engine="hf")
        with pytest.raises(RuntimeError, match="lab exited while loading"):
            backend.start_lab(record)


class TestLocalLeader:
    @pytest.mark.parametrize(
        ("driver", "url", "local"),
        [
            ("openai-compatible:ollama#qwen3:8b", "http://127.0.0.1:11434/v1", True),
            ("openai-compatible:lmstudio#m", "http://localhost:1234/v1", True),
            ("openai-compatible:box#m", "https://box.example.com/v1", False),
            ("anthropic:claude-opus-5-5", "http://127.0.0.1:1/v1", False),
            (None, "", False),
        ],
    )
    def test_which_leaders_share_the_machine(
        self, monkeypatch: pytest.MonkeyPatch, driver: str | None, url: str, local: bool
    ) -> None:
        from wspx import local_keys
        from wspx.control.local import leader_is_local

        monkeypatch.setattr(local_keys, "compat_urls", lambda: {})
        if driver and driver.startswith("openai-compatible:"):
            name = driver.split(":", 1)[1].split("#", 1)[0]
            monkeypatch.setenv(f"WSPX_COMPAT_{name.upper()}_URL", url)
        assert leader_is_local(driver) is local

    def test_an_endpoint_from_wspx_keys_counts(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from wspx import local_keys
        from wspx.control.local import leader_is_local

        monkeypatch.delenv("WSPX_COMPAT_OLLAMA_URL", raising=False)
        monkeypatch.setattr(local_keys, "compat_urls", lambda: {"ollama": "http://[::1]:11434"})
        assert leader_is_local("openai-compatible:ollama#qwen3:8b")

    def test_the_lab_is_told(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        import subprocess

        from wspx.control import backend as backend_module

        seen: list[list[str]] = []

        class Exited:
            pid = -1

            def poll(self) -> int:
                return 1

        def popen(args: list[str], **_: Any) -> Exited:
            seen.append(args)
            return Exited()

        monkeypatch.setattr(subprocess, "Popen", popen)
        monkeypatch.setenv("WSPX_COMPAT_OLLAMA_URL", "http://127.0.0.1:11434/v1")
        backend = backend_module.ProcessBackend(tmp_path / "store")
        for driver in ("openai-compatible:ollama#m", "anthropic:claude-opus-5-5"):
            record = SessionRecord(id="s_x", model="m", driver=driver)
            with pytest.raises(RuntimeError, match="lab exited while loading"):
                backend.start_lab(record)
        assert "--local-leader" in seen[0]
        assert "--local-leader" not in seen[1]

    def test_a_model_that_will_not_fit_is_named(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from wspx.lab import devices
        from wspx.lab.server import fit_warning

        folder = tmp_path / "m"
        (folder / "transformer").mkdir(parents=True)
        (folder / "transformer" / "a.safetensors").write_bytes(b"x" * 3 * 2**20)
        (folder / "b.safetensors").write_bytes(b"x" * 2**20)
        monkeypatch.setattr(devices, "free_memory", lambda where: 2**20)
        text = fit_warning(str(folder), device="cpu", local_leader=True)
        assert text.startswith("the model's weights are 0.0 GB and this machine has 0.0 GB free")
        assert "Use a smaller (quantized) leader model, or a frontier API" in text
        assert fit_warning(str(folder), device="cpu").endswith("the lab may run out of memory")
        monkeypatch.setattr(devices, "free_memory", lambda where: 2**30)
        assert fit_warning(str(folder), device="cpu", local_leader=True) == ""
        monkeypatch.setattr(devices, "free_memory", lambda where: None)
        assert fit_warning(str(folder), device="cpu", local_leader=True) == ""
        assert fit_warning(str(tmp_path / "missing"), device="cpu") == ""


def test_lab_env_keeps_secrets_out(monkeypatch: pytest.MonkeyPatch) -> None:
    from wspx.control.backend import lab_env

    monkeypatch.setenv("OPENAI_API_KEY", "x")
    monkeypatch.setenv("WSPX_COMPAT_BOX_KEY", "y")
    monkeypatch.setenv("WSPX_COMPAT_BOX_URL", "http://box")
    monkeypatch.setenv("HF_TOKEN", "hf")
    env = lab_env({"WSPX_LAB_TOKEN": "t"})
    assert "OPENAI_API_KEY" not in env
    assert "WSPX_COMPAT_BOX_KEY" not in env
    assert env["WSPX_COMPAT_BOX_URL"] == "http://box"
    assert env["HF_TOKEN"] == "hf"
    assert env["WSPX_LAB_TOKEN"] == "t"
