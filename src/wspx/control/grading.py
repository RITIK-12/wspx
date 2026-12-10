"""Grading the lab cannot do, done by the control plane.

A suite's labels can live here instead of in the project (``labels = "external"``): the
lab answers, the control plane grades, and no script in the lab can read a label, since the
control plane's private folder is never mounted into a lab. LLM judges are asked here too,
through the gateway on the session's own spend (the lab has no network).

A ``test`` or ``compare`` result with checks left to settle carries ``data["settle"]``; it
is graded here, its aggregates recomputed and its text rewritten before the caller sees it.
Graded runs are kept in the private folder (per-item grades against hidden labels would give
the labels away if a lab could read them); the UI reads them from there.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import logging
import math
import re
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx

from wspx.auth import mint
from wspx.errors import WspxError
from wspx.testing import grade, runner

log = logging.getLogger(__name__)
_SUITE = re.compile(r"^[A-Za-z0-9_.-]{1,96}$")
DEFAULT_JUDGE = "claude-haiku-5-5"


class Grading:
    def __init__(self, private: Path, *, gateway_url: str = "", secret: str = "") -> None:
        self.private = Path(private)
        self.gateway_url = gateway_url.rstrip("/")
        self.secret = secret
        self.post: Callable[..., Any] | None = None
        """How the judge reaches the gateway (tests swap in their own); ``None``: httpx."""

    # ------------------------------------------------------------------ labels

    def _labels_path(self, suite: str) -> Path:
        if not _SUITE.match(suite):
            raise WspxError(f"{suite!r} is not a suite name")
        return self.private / "labels" / f"{suite}.json"

    def set_labels(self, suite: str, rows: list[dict[str, Any]] | dict[str, Any]) -> int:
        """Keep a suite's labels: JSONL rows of ``{"id", "label"}`` or one ``{id: label}``."""
        table: dict[str, Any] = {}
        if isinstance(rows, dict):
            table = {str(k): v for k, v in rows.items()}
        else:
            for i, row in enumerate(rows):
                if not isinstance(row, dict) or "label" not in row:
                    raise WspxError(f"labels row {i}: needs 'id' and 'label'")
                table[str(row.get("id", i))] = row["label"]
        if not table:
            raise WspxError("no labels given")
        path = self._labels_path(suite)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(table, sort_keys=True))
        return len(table)

    def labels(self, suite: str) -> dict[str, Any] | None:
        path = self._labels_path(suite)
        return json.loads(path.read_text()) if path.is_file() else None

    def labelled(self) -> list[str]:
        """The suites whose labels this control plane holds (names only: a lab may know which
        of its suites can be graded, never a label)."""
        folder = self.private / "labels"
        return sorted(p.stem for p in folder.glob("*.json")) if folder.is_dir() else []

    def list_labels(self) -> list[dict[str, Any]]:
        folder = self.private / "labels"
        if not folder.is_dir():
            return []
        return [
            {"suite": p.stem, "items": len(json.loads(p.read_text())), "updated": p.stat().st_mtime}
            for p in sorted(folder.glob("*.json"))
        ]

    def delete_labels(self, suite: str) -> bool:
        path = self._labels_path(suite)
        if path.is_file():
            path.unlink()
            return True
        return False

    # ------------------------------------------------------------------ judge

    def judge_for(self, session: str, driver: str | None, *, store: Any = None) -> grade.Judge:
        """The judge for a session's checks. ``store`` holds the images a check shows it
        (a render's contact sheet and keyframes)."""

        def ask(
            rubric: str, output: str, model: str | None, media: list[str] | None = None
        ) -> tuple[float, str]:
            chosen = model or _judge_model(driver)
            key = hashlib.sha256(
                json.dumps([chosen, rubric, output, *(media or [])], ensure_ascii=False).encode()
            ).hexdigest()
            cache = self.private / "judge" / f"{key}.json"
            if cache.is_file():
                hit = json.loads(cache.read_text())
                return float(hit["score"]), str(hit.get("reason", ""))
            images: list[bytes] = []
            if media:
                if store is None:
                    raise WspxError("a judge that looks at renders needs the store")
                images = [store.objects.get(oid) for oid in media]
            text = self._ask(session, chosen, grade.judge_prompt(rubric, output), images)
            score, reason = grade.parse_judgement(text)
            if not math.isnan(score):
                cache.parent.mkdir(parents=True, exist_ok=True)
                cache.write_text(json.dumps({"score": score, "reason": reason, "model": chosen}))
            return score, reason

        return ask

    def _ask(self, session: str, model: str, prompt: str, images: list[bytes] | None = None) -> str:
        """The judge's reply to ``prompt``, shown ``images`` (PNG) first."""
        import base64

        if not self.gateway_url:
            raise WspxError("no gateway: an LLM judge needs one")
        token = mint(self.secret, session, scope="llm")
        post = self.post or httpx.post
        encoded = [base64.b64encode(b).decode() for b in images or []]
        if model.startswith("claude"):
            content: Any = prompt
            if encoded:
                content = [
                    *(
                        {
                            "type": "image",
                            "source": {"type": "base64", "media_type": "image/png", "data": e},
                        }
                        for e in encoded
                    ),
                    {"type": "text", "text": prompt},
                ]
            r = post(
                f"{self.gateway_url}/v1/anthropic/v1/messages",
                headers={"x-api-key": token, "anthropic-version": "2023-06-01"},
                json={
                    "model": model,
                    "max_tokens": 400,
                    "messages": [{"role": "user", "content": content}],
                },
                timeout=120,
            )
            body = r.json()
            if r.status_code >= 400:
                raise WspxError(f"the judge ({model}) failed: {str(body)[:300]}")
            return "".join(b.get("text", "") for b in body.get("content", []))
        if model.startswith("gemini"):
            r = post(
                f"{self.gateway_url}/v1/google/v1beta/models/{model}:generateContent",
                headers={"x-goog-api-key": token},
                json={
                    "contents": [
                        {
                            "role": "user",
                            "parts": [
                                *(
                                    {"inline_data": {"mime_type": "image/png", "data": e}}
                                    for e in encoded
                                ),
                                {"text": prompt},
                            ],
                        }
                    ]
                },
                timeout=120,
            )
            body = r.json()
            if r.status_code >= 400:
                raise WspxError(f"the judge ({model}) failed: {str(body)[:300]}")
            parts = (body.get("candidates") or [{}])[0].get("content", {}).get("parts", [])
            return "".join(p.get("text", "") for p in parts)
        r = post(
            f"{self.gateway_url}/v1/openai/v1/responses",
            headers={"authorization": f"Bearer {token}"},
            json={
                "model": model,
                "input": [
                    {
                        "role": "user",
                        "content": [
                            *(
                                {"type": "input_image", "image_url": f"data:image/png;base64,{e}"}
                                for e in encoded
                            ),
                            {"type": "input_text", "text": prompt},
                        ],
                    }
                ]
                if encoded
                else prompt,
                "max_output_tokens": 400,
            },
            timeout=120,
        )
        body = r.json()
        if r.status_code >= 400:
            raise WspxError(f"the judge ({model}) failed: {str(body)[:300]}")
        texts = [
            c.get("text", "")
            for item in body.get("output", [])
            for c in item.get("content", []) or []
            if c.get("type") in ("output_text", "text")
        ]
        return "".join(texts)

    # ------------------------------------------------------------------ settling results

    def settle(
        self, session: str, driver: str | None, result: dict[str, Any], *, store: Any = None
    ) -> int:
        """Grade what a ``test`` or ``compare`` result left open, in place; returns how many
        of its entries were graded. ``store`` (the control plane's) is where null bands built
        from placebo runs are kept, so later calls and the UI read them."""
        data = result.get("data") or {}
        entries = data.pop("settle", None)
        if not entries:
            return 0
        judge = self.judge_for(session, driver, store=store)
        lines: list[str] = []
        views: list[dict[str, Any]] = []
        notes: list[str] = []
        compared: dict[str, Any] | None = None
        graded = 0
        for e in entries:
            try:
                current, reference, band = self._settle_entry(e, judge, notes, store)
                if e.get("mode") == "compare" and reference is not None:
                    compared = runner.compare(current, reference, null=band)
                    label = e.get("vs_label") or "parent"
                    lines.append(runner.render_compare(compared, "working tree", label))
                else:
                    lines.append(
                        runner.summary(current, vs=reference, vs_label=e.get("vs_label"), null=band)
                    )
                    views.append(runner.driver_view(current))
            except Exception as exc:  # one entry failing keeps the others, and the call
                if not isinstance(exc, WspxError):
                    log.exception("grading %s failed", e.get("suite"))
                why = str(exc) if isinstance(exc, WspxError) else f"{type(exc).__name__}: {exc}"
                notes.append(f"{e.get('suite')}: grading failed: {why}")
                lines.append(f"{e.get('suite')}: not graded")
                continue
            graded += 1
        if not graded:  # the lab's answer stands, with why it could not be graded
            lines = [str(result.get("summary") or "")]
            result["ok"] = False
        elif compared is not None:
            data["compare"] = compared
        else:
            data["runs"] = views
        result["data"] = data
        text = "\n".join(lines)
        if notes:
            text += "\n" + "\n".join(f"  ! {n}" for n in dict.fromkeys(notes))
        result["summary"] = text
        return graded

    def _settle_entry(
        self, e: dict[str, Any], judge: grade.Judge, notes: list[str], store: Any
    ) -> tuple[runner.RunResult, runner.RunResult | None, runner.NullBand | None]:
        labels = self.labels(e["suite"]) if e.get("labels") == "external" else None
        runs: list[runner.RunResult | None] = []
        for key, rel in (("run", e.get("rel")), ("vs", e.get("vs_rel"))):
            raw = e.get(key)
            runs.append(None if raw is None else self._grade_run(e, raw, rel, labels, judge, notes))
        current, reference = runs
        assert current is not None
        return current, reference, self._band(e, reference, labels, judge, notes, store)

    def _grade_run(
        self,
        e: dict[str, Any],
        raw: dict[str, Any],
        rel: str | None,
        labels: dict[str, Any] | None,
        judge: grade.Judge,
        notes: list[str],
    ) -> runner.RunResult:
        try:
            report = grade.resolve(raw, labels=labels, judge=judge)
        except WspxError as exc:
            report = {"unsettled": raw.get("pending", 0), "missing_labels": []}
            notes.append(f"{e['suite']}: {exc}")
        if report.get("missing_labels"):
            notes.append(
                f"{e['suite']}: no label for item(s) "
                f"{', '.join(report['missing_labels'])}; "
                f"`wspx evals labels set {e['suite']} <labels.jsonl>`"
            )
        if rel:
            self.keep_run(rel, raw)
        return runner.RunResult.from_dict(raw)

    def _band(
        self,
        e: dict[str, Any],
        reference: runner.RunResult | None,
        labels: dict[str, Any] | None,
        judge: grade.Judge,
        notes: list[str],
        store: Any,
    ) -> runner.NullBand | None:
        """The entry's null band: built here from the placebo runs the lab could not score,
        else the lab's, else (for a comparison) the one kept for the reference. Never one
        that is not finite."""
        suite = e["suite"]
        spec = e.get("null_runs")
        if spec:
            if reference is None or spec.get("reference") != reference.tree:
                notes.append(f"{suite}: the placebo runs were not on the reference; no null band")
                return None
            deltas = [float(d) for d in spec.get("deltas") or []]
            for item in spec.get("runs") or []:
                placebo = self._grade_run(e, item["run"], item.get("rel"), labels, judge, notes)
                try:
                    deltas.append(float(runner.paired(placebo, reference).mean_delta))
                except WspxError:
                    deltas.append(math.nan)
            band = runner.NullBand(
                suite, str(spec["reference"]), deltas, float(spec["kl"]), list(spec["tensors"])
            )
            if not band.finite:
                notes.append(
                    f"{suite}: the placebo runs could not all be graded, so there is no null band"
                )
                return None
            if store is not None and spec.get("rel"):
                _check_rel(spec["rel"], "nulls/")
                store.write_file(spec["rel"], json.dumps(band.to_dict(), sort_keys=True).encode())
            return band
        sent = runner.load_band(e.get("null"))
        if sent is not None or e.get("mode") != "compare" or store is None:
            return sent
        if not e.get("null_rel") or reference is None:
            return None
        _check_rel(e["null_rel"], "nulls/")
        kept = runner.load_band(store.read_file(e["null_rel"]))
        return kept if kept is not None and kept.reference == reference.tree else None

    def keep_run(self, rel: str, run: dict[str, Any]) -> None:
        _check_rel(rel)
        path = self.private / "graded" / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(run, sort_keys=True, default=str))

    def graded(self, rel: str) -> dict[str, Any] | None:
        path = self.private / "graded" / rel
        return json.loads(path.read_text()) if path.is_file() else None

    # ------------------------------------------------------------------ results posted from outside

    def post_run(self, session: str, body: dict[str, Any]) -> dict[str, Any]:
        """Keep a run an external scorer sends (the :class:`RunResult` shape)."""
        missing = [k for k in ("suite", "tree", "checks") if k not in body]
        if missing:
            raise WspxError(f"a run needs {', '.join(missing)}")
        checks = body["checks"]
        if not isinstance(checks, list) or not all(
            isinstance(c, dict) and "item" in c and "passed" in c for c in checks
        ):
            raise WspxError("checks: a list of {item, passed, score?, group?, output?}")
        for c in checks:
            c.setdefault("score", float(bool(c["passed"])))
            c.setdefault("kind", "posted")
        scores = [float(c["score"]) for c in checks if not math.isnan(float(c["score"]))]
        run = {
            "split": "dev",
            "seed": 0,
            "blind": False,
            **body,
            "n": len(checks),
            "passed": sum(1 for c in checks if c["passed"]),
            "mean_score": sum(scores) / len(scores) if scores else math.nan,
            "session": session,
            "source": "posted",
            "when": body.get("when") or time.time(),
        }
        rid = (
            "r_"
            + hashlib.sha256(json.dumps(run, sort_keys=True, default=str).encode()).hexdigest()[:12]
        )
        if not re.match(r"^[0-9A-Za-z:_-]{1,96}$", str(run["tree"])):
            raise WspxError("tree: the tree key of the weights scored (vcs status shows it)")
        path = self.private / "posted" / session / f"{rid}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(run, sort_keys=True, default=str))
        return {"id": rid, "n": run["n"], "passed": run["passed"]}

    def posted(self, session: str) -> list[dict[str, Any]]:
        folder = self.private / "posted" / session
        if not folder.is_dir():
            return []
        return [json.loads(p.read_text()) for p in sorted(folder.glob("*.json"))]

    # ------------------------------------------------------------------ the open model's records

    def keep_model_io(self, call_id: str, records: list[dict[str, Any]]) -> None:
        if not re.match(r"^[cj]_[0-9a-f]+$", call_id):
            return
        path = self.private / "model_io" / f"{call_id}.json.gz"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(gzip.compress(json.dumps(records, default=str).encode()))

    def model_io(self, call_id: str) -> list[dict[str, Any]] | None:
        if not re.match(r"^[cj]_[0-9a-f]+$", call_id):
            return None
        path = self.private / "model_io" / f"{call_id}.json.gz"
        if not path.is_file():
            return None
        out: list[dict[str, Any]] = json.loads(gzip.decompress(path.read_bytes()))
        return out


def _check_rel(rel: str, prefix: str = "runs/") -> None:
    """A path a lab named, where a run (``runs/``) or a null band (``nulls/``) is kept."""
    rel = str(rel)
    if ".." in rel.split("/") or not rel.startswith(prefix) or not rel.endswith(".json"):
        raise WspxError(f"bad path {rel!r}")


def _judge_model(driver: str | None) -> str:
    """The judge when a check names none: the session's driver model, where it is one a
    judge can be asked through the gateway, else a small Claude."""
    if driver and ":" in driver:
        kind, model = driver.split(":", 1)
        if kind in ("anthropic", "claude-code"):
            return model
        if kind in ("openai", "codex"):
            return model
        if kind in ("google", "gemini-cli"):
            return model
    return DEFAULT_JUDGE
