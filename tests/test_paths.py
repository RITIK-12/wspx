"""The local data folder, and store writes that survive Windows' file locking."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from wspx import paths
from wspx.store import objects


def test_data_dir_per_platform(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv("WSPX_HOME", raising=False)
    monkeypatch.setattr(paths.Path, "home", lambda: tmp_path)
    monkeypatch.setattr(paths.sys, "platform", "darwin")
    assert paths.data_dir() == tmp_path / "Library" / "Application Support" / "wspx"
    monkeypatch.setattr(paths.sys, "platform", "linux")
    monkeypatch.setattr(paths, "WINDOWS", False)
    monkeypatch.delenv("XDG_DATA_HOME", raising=False)
    assert paths.data_dir() == tmp_path / ".local" / "share" / "wspx"
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "xdg"))
    assert paths.data_dir() == tmp_path / "xdg" / "wspx"
    monkeypatch.setattr(paths.sys, "platform", "win32")
    monkeypatch.setattr(paths, "WINDOWS", True)
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "local"))
    assert paths.data_dir() == tmp_path / "local" / "wspx"
    monkeypatch.setenv("WSPX_HOME", str(tmp_path / "home"))
    assert paths.data_dir() == tmp_path / "home"
    assert paths.local_store() == tmp_path / "home" / "store"
    assert paths.engines_dir() == tmp_path / "home" / "engines"


def test_long_paths_only_on_windows(monkeypatch: pytest.MonkeyPatch) -> None:
    deep = Path("/" + "x" * 300)
    assert paths.long_path(deep) == deep
    monkeypatch.setattr(paths, "WINDOWS", True)
    assert str(paths.long_path(deep)).replace("/", "\\").startswith("\\\\?\\")
    short = Path("/short")
    assert paths.long_path(short) == short


def test_replace_retries_while_windows_holds_the_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    calls = []
    real = os.replace

    def busy(src: str, dst: str) -> None:
        calls.append(dst)
        if len(calls) < 3:
            raise PermissionError("in use")
        real(src, dst)

    monkeypatch.setattr(objects.os, "replace", busy)
    monkeypatch.setattr(objects.time, "sleep", lambda _: None)
    monkeypatch.setattr(objects, "WINDOWS", True)
    objects.atomic_write(tmp_path / "a", b"data")
    assert (tmp_path / "a").read_bytes() == b"data"
    assert len(calls) == 3


def test_replace_does_not_retry_elsewhere(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    def denied(src: str, dst: str) -> None:
        raise PermissionError("denied")

    monkeypatch.setattr(objects.os, "replace", denied)
    monkeypatch.setattr(objects, "WINDOWS", False)
    with pytest.raises(PermissionError):
        objects.atomic_write(tmp_path / "a", b"data")
    assert not list(tmp_path.iterdir())  # the temporary file is gone too
