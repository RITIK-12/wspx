"""The CLI's own state: ``~/.config/wspx/config.toml``.

It holds where the control planes are (the cloud deployment and the local one ``wspx up``
runs), which of them the CLI talks to (``wspx use local|cloud``), and which session each
project (and the shell outside any project) is working on. ``WSPX_URL``, ``WSPX_TOKEN`` and
``WSPX_SESSION`` override it.
"""

from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

from wspx.errors import ConfigError


def path() -> Path:
    base = os.environ.get("XDG_CONFIG_HOME") or str(Path.home() / ".config")
    return Path(base) / "wspx" / "config.toml"


@dataclass
class CliConfig:
    url: str = ""
    """The control plane in use (``use``): saved as that target's URL."""
    token: str = ""
    session: str = ""
    """The current session outside any project."""
    projects: dict[str, str] = field(default_factory=dict)
    """Project root → that project's current session."""
    local_url: str = ""
    local_token: str = ""
    use: str = "cloud"
    """Which control plane the CLI talks to: ``cloud`` or ``local``."""
    cloud_url: str = ""
    cloud_token: str = ""
    """The other target's saved values (``url`` and ``token`` are the one in use)."""

    def current(self, root: str = "") -> str:
        """The session tool commands use in project ``root`` ("" outside any project)."""
        return os.environ.get("WSPX_SESSION") or (
            self.projects.get(root, "") if root else self.session
        )

    def set_current(self, root: str, session: str) -> None:
        if root:
            self.projects[root] = session
        else:
            self.session = session


def load() -> CliConfig:
    """The saved state, with ``url`` and ``token`` set to the control plane in use."""
    cfg = CliConfig()
    p = path()
    if p.exists():
        data = tomllib.loads(p.read_text())
        cloud, local = data.get("cloud", {}), data.get("local", {})
        cfg = CliConfig(
            cloud.get("url", ""),
            cloud.get("token", ""),
            data.get("session", ""),
            {str(k): str(v) for k, v in data.get("projects", {}).items()},
            local.get("url", ""),
            local.get("token", ""),
            str(data.get("use", "cloud")),
        )
    cfg.cloud_url, cfg.cloud_token = cfg.url, cfg.token
    if cfg.use == "local":
        cfg.url, cfg.token = cfg.local_url, cfg.local_token
    elif cfg.use != "cloud":
        cfg.use = "cloud"
    cfg.url = os.environ.get("WSPX_URL", cfg.url)
    cfg.token = os.environ.get("WSPX_TOKEN", cfg.token)
    return cfg


def _stash(cfg: CliConfig) -> None:
    """Keep the target in use's values before switching away from it."""
    if cfg.use == "local":
        cfg.local_url, cfg.local_token = cfg.url, cfg.token
    else:
        cfg.cloud_url, cfg.cloud_token = cfg.url, cfg.token


def use(cfg: CliConfig, target: str) -> None:
    """Talk to ``target`` (``local`` or ``cloud``) from now on."""
    if target not in ("local", "cloud"):
        raise ConfigError(f"{target!r}: expected local or cloud")
    _stash(cfg)
    cfg.use = target
    cfg.url, cfg.token = (
        (cfg.local_url, cfg.local_token) if target == "local" else (cfg.cloud_url, cfg.cloud_token)
    )


def set_cloud(cfg: CliConfig, url: str, token: str | None) -> None:
    """Record the cloud deployment (``wspx deploy``), and use it (a ``None`` token keeps the
    one saved before)."""
    use(cfg, "cloud")
    cfg.url = url
    if token is not None:
        cfg.token = token


def set_local(cfg: CliConfig, url: str, token: str) -> None:
    """Record the local control plane (``wspx up``, ``wspx serve``), and use it."""
    use(cfg, "local")
    cfg.url, cfg.token = url, token


def save(cfg: CliConfig) -> Path:
    p = path()
    p.parent.mkdir(parents=True, exist_ok=True)

    def q(text: str) -> str:
        return '"' + text.replace("\\", "\\\\").replace('"', '\\"') + '"'

    active = (cfg.url, cfg.token)
    cloud = active if cfg.use == "cloud" else (cfg.cloud_url, cfg.cloud_token)
    local = active if cfg.use == "local" else (cfg.local_url, cfg.local_token)
    lines = [
        f"session = {q(cfg.session)}",
        f"use = {q(cfg.use)}",
        "",
        "[cloud]",
        f"url = {q(cloud[0])}",
        f"token = {q(cloud[1])}",
        "",
    ]
    if local[0]:
        lines += ["[local]", f"url = {q(local[0])}", f"token = {q(local[1])}", ""]
    if cfg.projects:
        lines += ["[projects]", *(f"{q(k)} = {q(v)}" for k, v in sorted(cfg.projects.items())), ""]
    p.write_text("\n".join(lines))
    p.chmod(0o600)
    return p


def require(cfg: CliConfig) -> CliConfig:
    if not cfg.url or not cfg.token:
        if cfg.use == "local":
            raise ConfigError("no local control plane recorded; run `wspx up`")
        raise ConfigError(
            "not connected to a wspx deployment; run `wspx deploy` (or `wspx up` to run "
            "locally, or set WSPX_URL and WSPX_TOKEN)"
        )
    return cfg
