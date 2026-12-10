"""Sessions with names, experiments, parents; continue and fork; labels and grading outside
the lab; results posted from outside; and a CLI driver's turns tied to its MCP calls.

Seen in the experiment: each continued run was split across two sessions, its commits and
evals in different places; no eval of the experiment's own scorer appeared in wspx; and the
Leader trace had none of the CLI drivers' messages, reasoning or costs.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("torch")

from tests.control.test_control import SECRET, USER, make, wait
from wspx.auth import mint

MCP = {"accept": "application/json, text/event-stream", "content-type": "application/json"}
INIT = {
    "jsonrpc": "2.0",
    "id": 0,
    "method": "initialize",
    "params": {
        "protocolVersion": "2025-06-18",
        "capabilities": {},
        "clientInfo": {"name": "t", "version": "1"},
    },
}


def mcp(
    client: Any, headers: dict[str, str], method: str, params: dict[str, Any]
) -> dict[str, Any]:
    client.post("/mcp/", json=INIT, headers={**MCP, **headers})
    r = client.post(
        "/mcp/",
        json={"jsonrpc": "2.0", "id": 1, "method": method, "params": params},
        headers={**MCP, **headers},
    )
    assert r.status_code == 200, r.text
    return r.json()


def test_a_sessions_own_cli_driver_reaches_mcp_with_its_runner_token(tmp_path: Path) -> None:
    client, manager = make(tmp_path)
    with client:
        sid = client.post(
            "/api/sessions", json={"model": "tiny", "tools_deny": ["run"]}, headers=USER
        ).json()["id"]
        other = client.post("/api/sessions", json={"model": "tiny"}, headers=USER).json()["id"]
        wait(lambda: sid in manager.labs)
        runner = {
            "authorization": f"Bearer {mint(SECRET, sid, scope='runner')}",
            "x-wspx-session": other,
        }
        listed = mcp(client, runner, "tools/list", {})
        names = {t["name"] for t in listed["result"]["tools"]}
        assert "run" not in names
        assert "arch" in names
        out = mcp(client, runner, "tools/call", {"name": "arch", "arguments": {}})
        assert out["result"]["isError"] is False
        call = manager.trace.calls(sid)[-1]
        assert call["source"] == "driver"  # its own session, whatever header it sent
        assert manager.trace.calls(other) == []
        bad = {"authorization": "Bearer not-a-token"}
        assert client.post("/mcp/", json=INIT, headers={**MCP, **bad}).status_code == 401


def test_a_cli_drivers_turn_and_its_mcp_calls_are_tied(tmp_path: Path) -> None:
    client, manager = make(tmp_path)
    with client:
        sid = client.post("/api/sessions", json={"model": "tiny"}, headers=USER).json()["id"]
        wait(lambda: sid in manager.labs)
        # the call arrives first, then the turn that made it
        early = manager.tool(sid, "arch", {"scope": "L0"}, source="driver")
        turn = {
            "type": "turn",
            "turn": 1,
            "provider": "claude-code",
            "model": "m",
            "text": "",
            "tool_calls": [
                {"id": "toolu_a", "name": "arch", "args": {"scope": "L0"}},
                {"id": "toolu_b", "name": "arch", "args": {"scope": "L1"}},
            ],
            "usage": {},
        }
        manager.runner_event(sid, turn)
        assert manager.trace.call(early["call_id"])["turn"] == 1
        assert turn["tool_calls"][0]["call_id"] == early["call_id"]
        # the second use comes after: it takes the turn and the driver's id
        late = manager.tool(sid, "arch", {"scope": "L1"}, source="driver")
        assert manager.trace.call(late["call_id"])["turn"] == 1
        last = [e for e in manager.trace.events(sid) if e["kind"] == "tool_call"][-1]
        assert last["payload"]["use_id"] == "toolu_b"


def test_sessions_are_named_continued_and_forked(tmp_path: Path) -> None:
    client, manager = make(tmp_path)
    with client:
        body = {"model": "tiny", "name": "first try", "experiment": "erqa", "tags": ["opus"]}
        sid = client.post("/api/sessions", json=body, headers=USER).json()["id"]
        wait(lambda: sid in manager.labs)
        rec = client.patch(
            f"/api/sessions/{sid}", json={"name": "renamed", "tags": ["opus", "v2"]}, headers=USER
        ).json()
        assert (rec["name"], rec["experiment"], rec["tags"]) == ("renamed", "erqa", ["opus", "v2"])
        assert (
            client.patch(f"/api/sessions/{sid}", json={"model": "x"}, headers=USER).status_code
            == 400
        )
        client.post(
            f"/api/sessions/{sid}/tools/edit",
            json={"args": {"op": "scale", "args": {"targets": "L1.mlp.down", "factor": 1.1}}},
            headers=USER,
        )
        out = client.post(
            f"/api/sessions/{sid}/tools/vcs",
            json={"args": {"action": "commit", "message": "one"}},
            headers=USER,
        ).json()
        assert out["ok"], out["summary"]
        before = manager.get(sid).max_lab_s
        cont = client.post(
            f"/api/sessions/{sid}/continue", json={"hours": 1.5}, headers=USER
        ).json()["session"]
        assert cont["id"] == sid
        assert cont["max_lab_s"] >= 1.5 * 3600
        assert before is None
        assert cont["runs"][-1]["hours"] == 1.5
        assert cont["extra"]["deadline"]
        child = client.post(
            f"/api/sessions/{sid}/fork", json={"from": "HEAD"}, headers=USER
        ).json()["session"]
        assert child["parent"] == sid
        assert child["experiment"] == "erqa"
        head = manager.store.refs.read(f"sessions/{sid}/HEAD")
        assert (
            manager.store.refs.read(f"sessions/{child['id']}/HEAD") == head
        )  # starts at its commit
        assert child["branch"] != manager.get(sid).branch
        mine = client.get(f"/api/sessions/{sid}/commits", headers=USER).json()
        assert mine["mine_only"]
        assert mine["commits"]
        assert (
            client.get(f"/api/sessions/{sid}/commits?all=true", headers=USER).json()["mine_only"]
            is False
        )


def test_labels_stay_with_the_control_plane_and_grade_the_labs_answers(tmp_path: Path) -> None:
    bench = (
        "from wspx.testing import Benchmark\n"
        "class Hidden(Benchmark):\n"
        "    name = 'hidden'\n"
        "    labels = 'external'\n"
        "    max_tokens = 2\n"
        "    def items(self):\n"
        "        return [{'id': f'h{i}', 'prompt': [1, 9, 2, 20 + i], 'category': 'ab'[i % 2]} for i in range(4)]\n"
    )
    (tmp_path / "wtests").mkdir()
    (tmp_path / "wtests" / "bench.py").write_text(bench)
    client, manager = make(tmp_path)
    with client:
        sid = client.post("/api/sessions", json={"model": "tiny"}, headers=USER).json()["id"]
        wait(lambda: sid in manager.labs)
        first = client.post(
            f"/api/sessions/{sid}/tools/test", json={"args": {"suite": "hidden"}}, headers=USER
        ).json()
        assert "no label for item" in first["summary"]  # nothing to grade against yet
        rows = "\n".join(json.dumps({"id": f"h{i}", "label": "nope"}) for i in range(4))
        assert client.put("/api/labels/hidden", content=rows, headers=USER).json()["items"] == 4
        assert client.get("/api/labels", headers=USER).json()["labels"][0]["suite"] == "hidden"
        graded = client.post(
            f"/api/sessions/{sid}/tools/test", json={"args": {"suite": "hidden"}}, headers=USER
        ).json()
        assert "0/4 passed" in graded["summary"], graded["summary"]
        assert "settle" not in graded["data"]
        assert graded["data"]["runs"][0]["passed"] == 0
        assert not (Path(manager.store.root) / "labels").exists()  # never in the store labs mount
        assert (manager.private / "labels" / "hidden.json").is_file()


HIDDEN = (
    "from wspx.testing import Benchmark\n"
    "class Hidden(Benchmark):\n"
    "    name = 'hidden'\n"
    "    labels = 'external'\n"
    "    max_tokens = 2\n"
    "    def items(self):\n"
    "        return [{'id': f'h{i}', 'prompt': [1, 9, 2, 20 + i]} for i in range(4)]\n"
)


def _hidden_session(tmp_path: Path) -> tuple[Any, Any, str, Any]:
    (tmp_path / "wtests").mkdir()
    (tmp_path / "wtests" / "bench.py").write_text(HIDDEN)
    client, manager = make(tmp_path)
    client.__enter__()
    sid = client.post("/api/sessions", json={"model": "tiny"}, headers=USER).json()["id"]
    wait(lambda: sid in manager.labs)

    def tool(name: str, args: dict[str, Any]) -> dict[str, Any]:
        r = client.post(f"/api/sessions/{sid}/tools/{name}", json={"args": args}, headers=USER)
        assert r.status_code == 200, r.text
        out: dict[str, Any] = r.json()
        return out

    return client, manager, sid, tool


def test_a_null_band_on_an_external_label_benchmark_is_graded_and_kept(tmp_path: Path) -> None:
    # seen live (0.3.1): `compare erqa size=full null=2` ran its placebos, then answered 500
    client, _, sid, tool = _hidden_session(tmp_path)
    try:
        rows = "\n".join(json.dumps({"id": f"h{i}", "label": "nope"}) for i in range(4))
        client.put("/api/labels/hidden", content=rows, headers=USER)
        edit = tool("edit", {"op": "scale", "args": {"targets": "L1.mlp.down", "factor": 4.0}})
        assert edit["ok"], edit["summary"]
        out = tool("compare", {"suite": "hidden", "null": 2})
        assert out["ok"], out["summary"]
        agg = out["data"]["compare"]
        assert len(agg["null"]["deltas"]) == 2
        assert all(isinstance(d, float) for d in agg["null"]["deltas"])
        assert agg["outside_null"] is False  # nothing passes anywhere: no change, inside
        assert "null band (2 placebo edits" in out["summary"]
        again = tool("compare", {"suite": "hidden"})  # no null=: the kept band
        assert again["data"]["compare"]["null"]["deltas"] == agg["null"]["deltas"]
        runs = client.get(f"/api/sessions/{sid}/runs", headers=USER)  # the UI reads the band
        assert runs.status_code == 200
    finally:
        client.__exit__(None, None, None)


def test_a_grading_failure_is_a_traced_failed_call_not_a_500(tmp_path: Path) -> None:
    client, manager, sid, tool = _hidden_session(tmp_path)
    try:

        def broken(*args: Any, **kwargs: Any) -> int:
            raise TypeError("float() argument must be a string or a real number, not 'NoneType'")

        manager.grading.settle = broken
        out = tool("compare", {"suite": "hidden"})
        assert out["ok"] is False
        assert "grading failed: TypeError: float()" in out["summary"]
        assert "graded outside the lab" in out["summary"]  # the lab's answer is kept
        call = manager.trace.calls(sid)[-1]
        assert call["tool"] == "compare"
        assert call["ok"] == 0
        assert "grading failed" in call["error"]
        assert call["latency"] > 0
    finally:
        client.__exit__(None, None, None)


def test_a_settle_entry_with_null_deltas_grades(tmp_path: Path) -> None:
    from wspx.control.grading import Grading

    grading = Grading(tmp_path / "private")
    grading.set_labels("s", {"a": "x", "b": "y"})

    def run(tree: str, answer: str) -> dict[str, Any]:
        checks = [
            {
                "item": i,
                "kind": "bench",
                "passed": False,
                "score": None,
                "deferred": {"kind": "label", "item": i, "answers": [answer], "grade": "exact"},
            }
            for i in ("a", "b")
        ]
        return {
            "suite": "s",
            "tree": tree,
            "split": "dev",
            "seed": 0,
            "n": 2,
            "passed": 0,
            "checks": checks,
            "pending": 2,
        }

    entry = {
        "mode": "compare",
        "suite": "s",
        "labels": "external",
        "pending": 4,
        "run": run("t1", "x"),
        "vs": run("t0", "y"),
        "null": {"suite": "s", "reference": "t0", "deltas": [None, None], "kl": 0.00225},
    }
    result = {"summary": "", "ok": True, "data": {"settle": [entry]}}
    assert grading.settle("sess", None, result) == 1
    assert result["ok"]
    assert "null" not in result["data"]["compare"]
    assert result["data"]["compare"]["delta"] == 0.0


def test_results_posted_from_outside_show_with_the_labs(tmp_path: Path) -> None:
    client, manager = make(tmp_path)
    with client:
        sid = client.post("/api/sessions", json={"model": "tiny"}, headers=USER).json()["id"]
        wait(lambda: sid in manager.labs)
        client.post(
            f"/api/sessions/{sid}/tools/test", json={"args": {"suite": "canary"}}, headers=USER
        )
        tree = manager.trace.calls(sid)[-1]
        del tree
        key = client.post(
            f"/api/sessions/{sid}/tools/vcs", json={"args": {"action": "status"}}, headers=USER
        ).json()
        del key
        run = {
            "suite": "erqa",
            "tree": "abc123",
            "checks": [{"item": "1", "passed": True, "group": "x"}, {"item": "2", "passed": False}],
        }
        posted = client.post(f"/api/sessions/{sid}/runs", json=run, headers=USER).json()
        assert posted["passed"] == 1
        assert posted["n"] == 2
        assert (
            client.post(f"/api/sessions/{sid}/runs", json={"suite": "x"}, headers=USER).status_code
            == 400
        )
        rows = client.get(f"/api/sessions/{sid}/runs", headers=USER).json()["runs"]
        suites = {r["suite"]: r for r in rows}
        assert suites["erqa"]["source"] == "posted"
        assert "canary" in suites


def test_a_staged_run_shows_with_its_change_from_the_parent(tmp_path: Path) -> None:
    client, manager = make(tmp_path)
    with client:
        sid = client.post("/api/sessions", json={"model": "tiny"}, headers=USER).json()["id"]
        wait(lambda: sid in manager.labs)
        client.post(
            f"/api/sessions/{sid}/tools/test", json={"args": {"suite": "canary"}}, headers=USER
        )
        client.post(
            f"/api/sessions/{sid}/tools/edit",
            json={"args": {"op": "scale", "args": {"targets": "L1.mlp.down", "factor": 2.0}}},
            headers=USER,
        )
        client.post(
            f"/api/sessions/{sid}/tools/test", json={"args": {"suite": "canary"}}, headers=USER
        )
        rows = client.get(f"/api/sessions/{sid}/runs", headers=USER).json()["runs"]
        staged = [r for r in rows if r["staged"]]
        assert staged, rows
        assert staged[0]["vs_parent"]["n"] > 0
        assert staged[0]["parent"] == "base"


def test_the_open_models_exchanges_are_kept_in_full_for_the_user(tmp_path: Path) -> None:
    client, manager = make(tmp_path)
    with client:
        sid = client.post("/api/sessions", json={"model": "tiny"}, headers=USER).json()["id"]
        wait(lambda: sid in manager.labs)
        out = client.post(
            f"/api/sessions/{sid}/tools/generate",
            json={"args": {"prompt": [1, 2, 3], "max_tokens": 3}},
            headers=USER,
        ).json()
        assert "full" not in json.dumps(out.get("data", {}))
        full = client.get(f"/api/calls/{out['call_id']}/model_io", headers=USER).json()["records"]
        assert full
        assert full[0]["kind"] == "generate"
        event = [e for e in manager.trace.events(sid) if e["kind"] == "model_io"][-1]["payload"]
        assert event["kept"] == len(full)
        assert "full" not in event
        assert not (Path(manager.store.root) / "trace.db").exists()  # labs mount the store


def test_a_trace_kept_in_the_store_moves_to_the_private_folder(tmp_path: Path) -> None:
    from wspx.control.app import _trace_path
    from wspx.control.tracedb import TraceDB

    store, private = tmp_path / "store", tmp_path / "private"
    store.mkdir()
    old = TraceDB(store / "trace.db")
    old.event("s_1", "session", {"status": "created"})
    del old
    moved = _trace_path(store, private)
    assert moved == private / "trace.db"
    assert not (store / "trace.db").exists()
    assert TraceDB(moved).events("s_1")[0]["payload"]["status"] == "created"


@pytest.mark.parametrize(
    ("model", "where"),
    [
        ("claude-haiku-5-5", "anthropic"),
        ("gemini-3-flash", "google"),
        ("gpt-5-mini", "openai"),
    ],
)
def test_a_judge_is_shown_a_renders_frames(tmp_path: Path, model: str, where: str) -> None:
    import base64
    import json as _json

    from wspx.control.grading import Grading
    from wspx.store import Store

    store = Store(tmp_path / "store")
    oid = store.objects.put(b"\x89PNG frame")
    grading = Grading(tmp_path / "private", gateway_url="http://gw", secret="s" * 32)
    sent: list[dict[str, Any]] = []

    class Reply:
        status_code = 200

        def __init__(self, body: dict[str, Any]) -> None:
            self.body = body

        def json(self) -> dict[str, Any]:
            return self.body

    def post(url: str, **kw: Any) -> Reply:
        sent.append({"url": url, "json": kw["json"]})
        text = '{"score": 0.6, "reason": "ok"}'
        if "anthropic" in url:
            return Reply({"content": [{"type": "text", "text": text}]})
        if "google" in url:
            return Reply({"candidates": [{"content": {"parts": [{"text": text}]}}]})
        return Reply({"output": [{"content": [{"type": "output_text", "text": text}]}]})

    grading.post = post
    judge = grading.judge_for("sess", None, store=store)
    assert judge("is it anime?", "a render", model, media=[oid]) == (0.6, "ok")
    (call,) = sent
    assert where in call["url"]
    body = _json.dumps(call["json"])
    assert base64.b64encode(b"\x89PNG frame").decode() in body
    assert "is it anime?" in body
    assert judge("is it anime?", "a render", model, media=[oid]) == (0.6, "ok")
    assert len(sent) == 1  # the same images and rubric are judged once


def test_the_ui_gets_a_sessions_renders_and_only_their_media(tmp_path: Path) -> None:
    from wspx.vcs import tree_key

    client, manager = make(tmp_path)
    with client:
        sid = client.post("/api/sessions", json={"model": "tiny"}, headers=USER).json()["id"]
        wait(lambda: sid in manager.labs)
        store = manager.store
        video = store.objects.put(b"not really an mp4")
        sheet = store.objects.put(b"not really a png")
        other = store.objects.put(b"an object no render holds")
        record = {
            "key": "k1",
            "prompt": "a cat turns",
            "preset": "loop",
            "seed": 0,
            "settings": {"steps": 20},
            "frames": 5,
            "size": [32, 32],
            "fps": 4,
            "finite": True,
            "stats": {"motion": 3.0, "frozen": 0.0, "flicker": 0.1},
            "sheet": {"oid": sheet},
            "keyframes": [],
            "video": {"oid": video},
            "inputs": {"image": "examples/first.png"},
            "when": 1.0,
        }
        base = tree_key(None, base=manager.get(sid).fingerprint or "")
        store.write_file(f"renders/{base}/k1.json", json.dumps(record).encode())
        groups = client.get(f"/api/sessions/{sid}/renders", headers=USER).json()["groups"]
        assert groups[0]["prompt"] == "a cat turns"
        assert groups[0]["renders"][0]["labels"] == ["base"]
        got = client.get(f"/api/sessions/{sid}/renders/{video}", headers=USER)
        assert got.status_code == 200
        assert got.headers["content-type"] == "video/mp4"
        assert got.content == b"not really an mp4"
        assert client.get(f"/api/sessions/{sid}/renders/{other}", headers=USER).status_code == 400
        assert client.get(f"/api/sessions/{sid}/renders/{video}").status_code == 401
