"""Read-only views for the UI, computed server-side from the store (§5.11).

The browser gets small JSON aggregates. Nothing here needs the lab, so every
view works while the lab is cold. Held-out per-item results appear here, and
only here: these endpoints take the user token, never a runner token.
"""

from __future__ import annotations

import json
from typing import Any

from wspx.errors import StoreError
from wspx.store import Store, short
from wspx.vcs import Repo, normalize_tree, tree_key


def _ir(store: Store, fingerprint: str | None) -> dict[str, Any] | None:
    if not fingerprint:
        return None
    raw = store.read_file(f"models/{fingerprint.replace(':', '_')}/ir.json")
    return json.loads(raw) if raw else None


def architecture(store: Store, fingerprint: str | None) -> dict[str, Any]:
    """The compiled map for the UI's diagram: the layer stack and its run order, each layer
    type's sublayers in run order, every tensor with its key, kind, shape and axes, what sits
    before and after the stack, and the other modules (a vision tower) where they branch off."""
    ir = _ir(store, fingerprint)
    if ir is None:
        return {"available": False}
    params = ir["params"]
    st = ir.get("structure") or {}
    keys, kinds, facts = st.get("keys", {}), st.get("kinds", {}), st.get("facts", {})
    layer_of = st.get("layer_of", {})
    coverage = ir.get("coverage", {})
    stack = st.get("stack")
    tensors = {
        name: {
            "key": keys.get(name, name),
            "kind": kinds.get(name, "param"),
            "shape": p["shape"],
            "dtype": p["dtype"],
            "module": p["module"],
            "in": facts.get(name, {}).get("in"),
            "out": facts.get(name, {}).get("out"),
            "experts": facts.get(name, {}).get("experts"),
            "layer": layer_of.get(name),
            "runs": len(st.get("passes", {}).get(name, ()))
            or (stack["runs"][layer_of[name]] if stack and name in layer_of else 1),
            "passes": st.get("passes", {}).get(name),
            "exercised": coverage.get(name, {}).get("exercised", True),
            "phases": coverage.get(name, {}).get("phases", []),
        }
        for name, p in params.items()
    }
    ends = {
        st.get("embed"),
        st.get("unembed"),
        *st.get("pos_embed", []),
        *st.get("stem", []),
        *st.get("final", []),
        *st.get("final_norm_params", []),
    }
    others: dict[str, list[str]] = {}
    base = (stack or {}).get("path", "").split(".") if stack else []
    for name in params:
        if name in layer_of or name in ends:
            continue
        parts = name.split(".")
        shared = 0
        while shared < min(len(base), len(parts) - 1) and parts[shared] == base[shared]:
            shared += 1
        others.setdefault(".".join(parts[: shared + 1]), []).append(name)
    nested = {o["path"]: o for o in st.get("others", [])}
    return {
        "available": True,
        "arch": ir["arch"],
        "fingerprint": ir["fingerprint"],
        "params": len(params),
        "numel": sum(_numel(p["shape"]) for p in params.values()),
        "hidden": st.get("hidden"),
        "tied": st.get("tied", False),
        "embed": st.get("embed"),
        "unembed": st.get("unembed"),
        "pos_embed": st.get("pos_embed", []),
        "stem": st.get("stem", []),
        "final": st.get("final", []),
        "final_norm": st.get("final_norm"),
        "final_norm_params": st.get("final_norm_params", []),
        "stack": stack,
        "others": [
            {
                "path": path,
                "tensors": sorted(names),
                "numel": sum(_numel(params[n]["shape"]) for n in names),
                "vision_only": all(tensors[n]["phases"] == ["vision"] for n in names),
                "stack": next(
                    (
                        {"path": s["path"], "size": s["size"]}
                        for k, s in nested.items()
                        if k.startswith(path)
                    ),
                    None,
                ),
            }
            for path, names in sorted(others.items())
        ],
        "tensors": tensors,
        "unexercised": sorted(n for n, c in coverage.items() if not c.get("exercised")),
        "config": st.get("config", {}),
    }


def _numel(shape: list[int]) -> int:
    n = 1
    for s in shape:
        n *= s
    return n


def commits(
    store: Store,
    fingerprint: str | None,
    session: str,
    limit: int = 200,
    *,
    mine_only: bool = False,
) -> dict[str, Any]:
    """The model's commits, newest first. ``mine_only``: the session's own branches (the
    branches whose tip it committed, and its HEAD), with their history."""
    repo = Repo(store, fingerprint or "")
    every = repo.branches()
    head = store.refs.read(f"sessions/{session}/HEAD")
    current = store.refs.symbolic_target(f"sessions/{session}/HEAD")
    branches = every
    if mine_only:
        branches = {}
        for name, oid in every.items():
            try:
                tip = repo.get_commit(oid)
            except StoreError:
                continue
            if (tip.author or {}).get("session") == session or (
                current and current.removeprefix("heads/") == name
            ):
                branches[name] = oid
    seen: dict[str, dict[str, Any]] = {}
    for start in [head, *branches.values()]:
        if not start:
            continue
        for commit in repo.walk(start):
            if commit.oid in seen or len(seen) >= limit:
                continue
            if fingerprint and commit.base != fingerprint:
                break  # another model's history: refs are shared across the store
            patches = []
            for pid in commit.patches:
                try:
                    record = repo.get_patch(pid)
                except StoreError:
                    continue
                patches.append(
                    {
                        "handle": record.handle,
                        "op": record.op,
                        "tensors": record.tensors,
                        "precision": record.precision,
                    }
                )
            tree = repo.get_tree(commit.tree)
            seen[commit.oid] = {
                "oid": commit.oid,
                "short": commit.short,
                "parents": commit.parents,
                "message": commit.message,
                "time": commit.time,
                "status": commit.status,
                "author": commit.author,
                "patches": patches,
                "tree": tree_key(tree, base=commit.base),
                "tensors": len(normalize_tree(tree)["merged"]),
                "forced": commit.forced,
                "merge": commit.merge,
                "checks": commit.checks,
                "session": (commit.author or {}).get("session"),
            }
    ordered = sorted(seen.values(), key=lambda c: -c["time"])
    return {
        "head": head,
        "branch": current.removeprefix("heads/") if current else None,
        "branches": dict(branches.items()),
        "all_branches": len(every),
        "mine_only": mine_only,
        "commits": ordered,
    }


def runs(
    store: Store, fingerprint: str | None, session: str, *, grading: Any = None
) -> dict[str, Any]:
    """Every eval of this session's weights: on its commits, on staged weights (labelled as
    such), and results posted by a scorer outside wspx. Each run is paired with the same
    suite on its parent's weights where that ran: the change, its CI, items fixed and broken,
    the change per category, and the null band when placebo edits were run."""
    from wspx.testing import runner

    history = commits(store, fingerprint, session)
    base_key = tree_key(None, base=fingerprint or "")
    by_tree: dict[str, list[str]] = {base_key: ["base"]}
    parent_of: dict[str, str] = {}
    tree_of_commit: dict[str, str] = {}
    for c in history["commits"]:
        by_tree.setdefault(c["tree"], []).append(c["short"])
        tree_of_commit[c["oid"]] = c["tree"]
    for c in history["commits"]:
        first = c["parents"][0] if c["parents"] else None
        parent_of.setdefault(c["tree"], tree_of_commit.get(first, base_key) if first else base_key)

    def load(rel: str) -> dict[str, Any] | None:
        graded = grading.graded(rel) if grading is not None else None
        if graded is not None:
            return graded  # type: ignore[no-any-return]
        raw = store.read_file(rel)
        return json.loads(raw) if raw else None

    found: dict[str, dict[str, Any]] = {}
    for key in by_tree:
        for rel in store.glob(f"runs/{key}", "*/*.json"):
            run = load(rel)
            if run is not None:
                found[rel] = run
    # runs on staged weights: trees no commit has, run by this session
    for rel in store.glob("runs", "*/*/*.json"):
        if rel in found:
            continue
        run = load(rel)
        if run is not None and run.get("session") == session:
            found[rel] = run
            head_tree = tree_of_commit.get(run.get("head") or "", base_key)
            parent_of.setdefault(run["tree"], head_tree)
    rows = []
    for rel, run in found.items():
        rows.append(_row(store, run, rel, by_tree, parent_of, load, runner))
    for run in grading.posted(session) if grading is not None else []:
        rows.append(_row(store, run, "", by_tree, parent_of, load, runner))
    rows.sort(key=lambda r: (r["suite"], -(r.get("when") or 0)))
    heldout = store.read_file(f"sessions/{session}/state.json")
    count = json.loads(heldout).get("heldout_queries", 0) if heldout else 0
    return {"runs": rows, "heldout_queries": count}


def _row(
    store: Store,
    run: dict[str, Any],
    rel: str,
    by_tree: dict[str, list[str]],
    parent_of: dict[str, str],
    load: Any,
    runner: Any,
) -> dict[str, Any]:
    key = run["tree"]
    labels = by_tree.get(key)
    staged = labels is None
    row: dict[str, Any] = {
        "tree": key,
        "commits": labels or [f"staged on {short(run.get('head') or '') or 'base'}"],
        "staged": staged and run.get("source") != "posted",
        "source": run.get("source", "lab"),
        "suite": run["suite"],
        "split": run.get("split", "dev"),
        "seed": run.get("seed", 0),
        "n": run["n"],
        "passed": run["passed"],
        "pass_rate": run["passed"] / run["n"] if run["n"] else None,
        "mean": run.get("mean_score"),
        "checks": run.get("checks", []),
        "when": run.get("when"),
        "size": run.get("size", "full"),
        "samples": run.get("samples", 1),
        "pending": run.get("pending", 0),
        "engine": (run.get("engine") or {}).get("engine"),
        "served": ((run.get("engine") or {}).get("served") or {}).get("ok"),
    }
    parent = parent_of.get(key)
    if parent is None or parent == key or not rel:
        return row
    name = rel.rsplit("/", 1)[-1]
    there = load(f"runs/{parent}/{run['suite']}/{name}")
    if there is None:
        return row
    try:
        cur = runner.RunResult.from_dict(run)
        ref = runner.RunResult.from_dict(there)
        null_raw = store.read_file(f"nulls/{parent}/{run['suite']}/{name}")
        band = runner.NullBand.from_dict(json.loads(null_raw)) if null_raw else None
        row["vs_parent"] = runner.compare(cur, ref, null=band)
        row["parent"] = (by_tree.get(parent) or [parent[:8]])[0]
    except Exception:  # an unpaired run still shows
        pass
    return row


def handles(store: Store, session: str) -> dict[str, Any]:
    raw = store.read_file(f"sessions/{session}/state.json")
    if raw is None:
        return {"handles": []}
    state = json.loads(raw)
    return {
        "handles": state.get("handles", []),
        "staged": [short(p, 8) for p in state.get("staged", [])],
    }


def json_object(store: Store, oid: str) -> Any:
    data = store.objects.get(store.objects.resolve_prefix(oid))
    try:
        return json.loads(data)
    except (UnicodeDecodeError, json.JSONDecodeError):
        raise StoreError("that object is not JSON") from None
