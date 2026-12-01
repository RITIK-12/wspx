"""Exports outside the lab.

A lab has no network and works in a folder deleted with it, so an export written there could
not leave it. Exports run here instead, in a CPU function of their own: it mounts the store
read-only (the session's commits and staged patches), reads the base model from the models
volume, holds no copy of the model (a weightless lab reads the checkpoint a layer at a time),
and writes to the exports volume, where ``wspx export get`` reads it from. A push to the
Hugging Face Hub happens here too, with the ``wspx-key-hf`` token, which no lab and no driver
ever holds.
"""

from __future__ import annotations

import json
import re
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any

from wspx.errors import WspxError

EXPORTS = Path("/exports")
_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,95}$")
_REPO = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,95}/[A-Za-z0-9][A-Za-z0-9._-]{0,95}$")


def check_name(name: str) -> str:
    if not _NAME.match(name):
        raise WspxError(f"export name {name!r}: letters, digits, . _ - only")
    return name


def check_repo(repo: str) -> str:
    if not _REPO.match(repo):
        raise WspxError(f"{repo!r} is not a Hugging Face repo id (owner/name)")
    return repo


def run_export(
    params: dict[str, Any], *, store_root: str = "/store", exports: Path = EXPORTS
) -> dict[str, Any]:
    """One export: ``session``, ``model`` (the checkpoint folder), ``kind``, ``name``,
    ``rev`` (``HEAD``: the working tree with staged patches; else a commit or branch), and
    optionally ``hf_repo`` with ``private``."""
    from wspx.config import WspxConfig
    from wspx.lab.sdk import open_lab
    from wspx.store.overlay import OverlayStore

    session = str(params["session"])
    kind = str(params.get("kind") or "patch")
    name = check_name(str(params.get("name") or f"{kind}-{time.strftime('%Y%m%d-%H%M%S')}"))
    out = exports / session / name
    if out.exists():
        raise WspxError(f"an export named {name} exists already for {session}; pick another name")
    started = time.time()
    with tempfile.TemporaryDirectory(prefix="wspx-export-") as tmp:
        overlay = OverlayStore(store_root, Path(tmp) / "overlay")  # never writes the store
        config = WspxConfig.model_validate(
            {"model": {"id": params.get("model_id"), "revision": params.get("revision")}}
        )
        lab = open_lab(
            str(params["model"]),
            store=overlay,
            session=session,
            branch=params.get("branch"),
            config=config,
            dtype=str(params.get("dtype") or "bfloat16"),
            trust_remote_code=bool(params.get("trust_remote_code")),
            workdir=Path(tmp) / "work",
            weights="checkpoint",
            device="cpu",
        )
        rev = str(params.get("rev") or "HEAD")
        if rev not in ("HEAD", "working"):
            lab.checkout(rev, force=True)
        staging = Path(tmp) / "out"
        result = lab.export(
            kind,
            str(staging),
            base_model=params.get("model_id"),
            max_rank=int(params.get("max_rank") or 64),
        )
        if not result.ok:
            raise WspxError(result.summary)
        out.parent.mkdir(parents=True, exist_ok=True)
        if staging.is_dir():
            shutil.copytree(staging, out)
        else:
            out.mkdir(parents=True)
            shutil.copy2(staging, out / staging.name)
    files = sorted(str(p.relative_to(out)) for p in out.rglob("*") if p.is_file())
    size = sum((out / f).stat().st_size for f in files)
    info: dict[str, Any] = {
        "session": session,
        "name": name,
        "kind": kind,
        "rev": rev,
        "path": f"{session}/{name}",
        "files": files,
        "bytes": size,
        "summary": result.summary,
        "seconds": round(time.time() - started, 1),
    }
    if params.get("hf_repo"):
        info["hf"] = push_to_hub(
            out, check_repo(str(params["hf_repo"])), private=bool(params.get("private", True))
        )
    (out / "wspx-export.json").write_text(json.dumps(info, indent=2, sort_keys=True))
    return info


def push_to_hub(folder: Path, repo: str, *, private: bool = True) -> dict[str, Any]:
    """Upload an export with huggingface_hub's resumable upload. The repo is created
    private unless asked otherwise; an existing repo keeps its visibility."""
    import os

    from huggingface_hub import HfApi

    token = os.environ.get("HF_TOKEN")
    if not token:
        raise WspxError("no Hugging Face token: `wspx keys set hf` first")
    api = HfApi(token=token)
    url = api.create_repo(repo, repo_type="model", private=private, exist_ok=True)
    large = getattr(api, "upload_large_folder", None)  # huggingface_hub before 1.0
    if large is not None:
        large(repo_id=repo, folder_path=str(folder), repo_type="model")
    else:  # resumable chunked uploads are upload_folder's own since 1.0
        api.upload_folder(
            repo_id=repo,
            folder_path=str(folder),
            repo_type="model",
            commit_message="wspx export",
        )
    return {"repo": repo, "url": str(url), "private": private}


def list_exports(session: str, *, exports: Path = EXPORTS) -> list[dict[str, Any]]:
    folder = exports / session
    if not folder.is_dir():
        return []
    out = []
    for d in sorted(folder.iterdir()):
        meta = d / "wspx-export.json"
        if meta.is_file():
            out.append(json.loads(meta.read_text()))
    return out
