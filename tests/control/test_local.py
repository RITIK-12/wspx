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
