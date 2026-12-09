"""CITATION.cff is what GitHub's "Cite this repository" shows, so it names the release."""

from __future__ import annotations

from pathlib import Path

import pytest

from wspx._version import __version__

yaml = pytest.importorskip("yaml")

ROOT = Path(__file__).resolve().parents[1]


def test_citation_names_this_release_and_the_repository() -> None:
    cff = yaml.safe_load((ROOT / "CITATION.cff").read_text())
    assert cff["cff-version"] == "1.2.0"
    for field in ("message", "title", "authors", "abstract", "keywords", "license"):
        assert cff[field], field
    assert str(cff["version"]) == __version__
    assert cff["repository-code"] == "https://github.com/RITIK-12/wspx"
    assert cff["license"] == "Apache-2.0"
