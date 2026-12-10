"""The control plane and the gateway on one machine (``wspx serve``).

The gateway runs beside the control plane on loopback, sharing its signing secret, so a
driver session started locally reaches its models through the same limits, ledger and
halt flag as in the cloud. Provider keys come from the OS keychain (``wspx keys set``) and
the environment, which wins; ``wspx keys set`` reloads them in place.

A local driver runs on the user's own machine, so ``run`` and project tools (code the
driver or the project runs in the lab) are off unless ``allow_run``.
"""

from __future__ import annotations

import contextlib
import os
import secrets
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from wspx import local_keys
from wspx.auth import new_secret
from wspx.control.app import ControlSettings
from wspx.errors import WspxError
from wspx.gateway.app import GatewayConfig

HOST = "127.0.0.1"


RUN_TOOLS = ("run",)
"""Turned off for a local driver unless ``allow_run``."""
LOOPBACK = ("127.0.0.1", "localhost", "::1")


def leader_is_local(driver: str | None) -> bool:
    """Whether a session's leader is a model server on this machine (an
    ``openai-compatible`` endpoint on loopback, such as Ollama or LM Studio): it shares the
    machine's memory with the session's lab."""
    if not driver or not driver.startswith("openai-compatible:"):
        return False
    name = driver.split(":", 1)[1].split("#", 1)[0].lower()
    url = os.environ.get(f"WSPX_COMPAT_{name.upper()}_URL") or local_keys.compat_urls().get(
        name, ""
    )
    return (urlparse(url).hostname or "") in LOOPBACK


def local_stack(
    store: Path,
    *,
    port: int,
    token: str,
    gateway_port: int | None = None,
    allow_run: bool = False,
) -> tuple[ControlSettings, GatewayConfig]:
    """Settings for a control plane on ``port`` and its gateway on ``gateway_port`` (default:
    the next port), both on loopback, the ledger in the control plane's private folder."""
    secret = new_secret()
    admin = "wspx_admin_" + secrets.token_urlsafe(18)
    gateway_url = f"http://{HOST}:{gateway_port or port + 1}"
    settings = ControlSettings(
        store_root=str(store),
        api_token=token,
        secret=secret,
        public_url=f"http://{HOST}:{port}",
        gateway_url=gateway_url,
        gateway_admin_token=admin,
        deny_tools=() if allow_run else RUN_TOOLS,
        allow_project_tools=allow_run,
    )
    gateway = GatewayConfig.with_env_keys(
        secret=secret, admin_token=admin, ledger_path=str(settings.private / "ledger.db")
    )

    def reload() -> None:
        fresh = GatewayConfig.with_env_keys(
            secret=secret, admin_token=admin, ledger_path=gateway.ledger_path
        )
        keys = {**local_keys.keys(), **fresh.keys}
        compat = {**local_keys.compat(), **fresh.compat}
        gateway.keys.clear()
        gateway.keys.update(keys)
        gateway.compat.clear()
        gateway.compat.update(compat)

    reload()
    gateway.reload = reload
    return settings, gateway


def serve(app: Any, port: int, *, on_ready: Callable[[], None] | None = None) -> None:
    """Serve ``app`` on loopback from this thread until interrupted; ``on_ready`` runs (on
    another thread) once it is listening."""
    import uvicorn

    server = uvicorn.Server(uvicorn.Config(app, host=HOST, port=port, log_level="warning"))
    if on_ready is not None:
        callback = on_ready

        def wait() -> None:
            deadline = time.monotonic() + 60
            while not server.started and not server.should_exit and time.monotonic() < deadline:
                time.sleep(0.1)
            if server.started:
                callback()

        threading.Thread(target=wait, name="on-ready", daemon=True).start()
    server.run()


def serve_in_thread(app: Any, port: int, *, name: str, timeout: float = 15.0) -> Any:
    """Serve ``app`` on loopback from a daemon thread, once it is listening."""
    import uvicorn

    server = uvicorn.Server(uvicorn.Config(app, host=HOST, port=port, log_level="warning"))

    def run() -> None:
        with contextlib.suppress(SystemExit):  # uvicorn exits when it cannot bind: see below
            server.run()

    thread = threading.Thread(target=run, name=name, daemon=True)
    thread.start()
    deadline = time.monotonic() + timeout
    while not server.started and thread.is_alive() and time.monotonic() < deadline:
        time.sleep(0.05)
    if not server.started:
        server.should_exit = True
        raise WspxError(f"the {name} could not listen on {HOST}:{port}; pass another port")
    return server
