"""The lab session: one live model, its IR, working tree and every tool (§4.2).

Each tool returns a :class:`ToolResult`: a short, budgeted summary for the
driver plus structured data for the UI and SDK. All state that must survive a
cold start (handles, directions, result sets, staged patches) lives in the
store, so resuming costs one model load plus a replay of small deltas.
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import math
import re
import runpy
import shutil
import sys
import time
import traceback
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load as st_load
from safetensors.torch import save as st_save

from wspx.addressing import HandleKind, make_slug, parse_handle
from wspx.config import WspxConfig
from wspx.diagnostics import Code, Fix, Report, Severity, diag
from wspx.errors import (
    AddressError,
    CheckFailed,
    GrepError,
    HandleError,
    IntegrityError,
    PatchError,
    VCSError,
    WspxError,
)
from wspx.handles import HandleTable
from wspx.lab import analysis, devices, export, merge, results
from wspx.lab import ops as op_registry
from wspx.lab import patch as deltas_mod
from wspx.lab.check import (
    EditPlan,
    SmokeMetrics,
    degenerate_reasons,
    denoiser_report,
    numeric_check,
    perplexity,
    smoke_report,
    static_check,
    token_kl,
)
from wspx.lab.engines import Completion, Engine, split_reasoning
from wspx.lab.evaluate import SuiteModel
from wspx.lab.grep import Environment, GrepResult, Hit, grep
from wspx.lab.index import ModelIndex, build_index
from wspx.lab.ir.model_ir import ModelIR, Target
from wspx.lab.media import Media, canary_inputs, is_media
from wspx.lab.model_io import ModelIO
from wspx.lab.offload import device_of
from wspx.lab.ops import OpContext
from wspx.lab.patch import TensorDelta, materialize
from wspx.lab.probe import Probe
from wspx.lab.served import Served
from wspx.lab.tensors import normalize_index, select, tensor_hash
from wspx.lab.text import Prompt, Text
from wspx.lab.tree import TreeState, WorkingTree
from wspx.store import Store, canonical_json, short
from wspx.testing import runner
from wspx.testing.api import Suite
from wspx.testing.builtin import BUILTIN, CANARY_PROMPTS
from wspx.vcs import Commit, PatchRecord, Repo, tree_key

DEFAULT_TOP = 20
MAX_TOP = 200
BUDGET_CHARS = 6000
RUN_TAIL_LINES = 200
RUN_TAIL_BYTES = 16 * 1024
EXPERT_UNITS_KEPT = 4096
"""activations keeps this many of an expert tensor's best (expert, feature) units."""


@dataclass
class ToolResult:
    summary: str
    data: dict[str, Any] = field(default_factory=dict)
    handles: list[str] = field(default_factory=list)
    ok: bool = True

    def budgeted(self, limit: int = BUDGET_CHARS) -> str:
        if len(self.summary) <= limit:
            return self.summary
        cut = self.summary[:limit].rsplit("\n", 1)[0]
        hidden = self.summary.count("\n") - cut.count("\n")
        return f"{cut}\n… {hidden} more lines (narrow the query or use a handle)"

    def __str__(self) -> str:
        return self.budgeted()


@dataclass
class NullRuns:
    """A null band, or the placebo runs the control plane grades into one (their checks
    are graded outside the lab, so the lab cannot score them)."""

    band: runner.NullBand | None = None
    pending: dict[str, Any] | None = None
    note: str = ""


class Lab:
    def __init__(
        self,
        model: torch.nn.Module,
        ir: ModelIR,
        store: Store,
        *,
        session: str = "local",
        branch: str | None = None,
        tokenizer: Any = None,
        config: WspxConfig | None = None,
        base_reader: Callable[[str], torch.Tensor] | None = None,
        workdir: Path | None = None,
        cache_bytes: int | None = None,
        processor: Any = None,
        scratch: bool = False,
        source_dir: Path | None = None,
        engine: Engine | None = None,
        weights: Any = None,
        served: Any = None,
        pipeline: Any = None,
    ) -> None:
        self.model = model
        if engine is None and pipeline is not None:
            from wspx.lab.engines import DiffusersEngine

            engine = DiffusersEngine(model, pipe=pipeline)
        self.pipe = pipeline
        """The Diffusers pipeline (a diffusion model, :mod:`wspx.lab.diffusion`): ``model``
        holds its components, so it renders with the working tree's weights."""
        self._base_denoiser: Any = None
        """The base's predictions on the recorded denoiser calls (the diffusion canary)."""
        self.engine = engine or Engine(model)
        """What generates: transformers here, or vLLM beside the lab (``[lab] engine``)."""
        self.renderer: Any = None
        """What renders a pipeline when the lab's Diffusers does not: vLLM-Omni
        (:class:`wspx.lab.engines.omni.OmniRenderer`)."""
        self.progress: dict[str, Any] | None = None
        """A long call's progress, reported with the heartbeat."""
        self._attachments: list[dict[str, Any]] = []
        """Images and files the current call returns to its caller (:meth:`attach`)."""
        self._returned: Any = None
        """A ``run`` script's data for its caller (:meth:`returns`)."""
        self.source_dir = source_dir
        """The checkpoint folder the model was loaded from (exports copy its non-weight files)."""
        self.ir = ir
        self.store = store
        self.session = session
        self.config = config or WspxConfig()
        self.workdir = Path(workdir or Path.cwd())
        self.scratch = scratch
        """The working directory is an unpacked copy of the project, deleted with the lab."""
        self.repo = Repo(store, ir.fingerprint)
        self.processor = processor
        media = None
        if processor is not None:
            media = Media(
                processor,
                self.workdir,
                prompt_dir=self.config.tests.prompts.rstrip("/"),
                forbidden=tuple(self.workdir / p for p in self.config.tests.paths),
            )
        self.text = Text(tokenizer, vocab_size=ir.vocab_size, media=media)
        self.io = ModelIO(
            _decoder(tokenizer),
            self._weights_label,
            max_records=self.config.lab.trace_records,
            max_chars=self.config.lab.trace_chars,
        )
        """The open model's trace: what it was given and what it said, per tool call."""
        self.text.io = self.io
        self.tree = WorkingTree(
            model,
            ir,
            load_delta=self._load_delta,
            base_reader=base_reader,
            cache_bytes=cache_bytes,
            weights=weights,
        )
        self.tree.served = served or Served.open(
            model, source_dir, keep_scales=self.config.model.quant_scales == "keep"
        )
        self.probe = Probe(model, ir)
        self.handles = HandleTable()
        self.directions: dict[str, torch.Tensor] = {}
        self.results: dict[str, list[Hit]] = {}
        self.staged: list[PatchRecord] = []
        self._last_check: tuple[tuple[Any, ...], Report] | None = None
        self.sources: dict[str, tuple[ModelIR, torch.nn.Module]] = {}
        self.context: dict[str, Any] = {}
        """Per-call provenance set by the caller: driver, call id."""
        self.index: ModelIndex | None = None
        self.heldout_queries = 0
        self._script: str | None = None
        self._base_canary: dict[str, Any] | None = None
        self._edit_table: list[dict[str, Any]] | None = None
        self._resume(branch)

    # ------------------------------------------------------------------ persistence

    @property
    def device(self) -> torch.device:
        return device_of(self.model)

    @property
    def params(self) -> Any:
        """Name → current value (the model's parameters, or values read from the checkpoint
        when vLLM holds the model)."""
        return self.tree.params

    def _state_path(self) -> str:
        return f"sessions/{self.session}/state.json"

    def _resume(self, branch: str | None) -> None:
        raw = self.store.read_file(self._state_path())
        if not self.store.refs.exists(self.repo.head_ref(self.session)):
            self.repo.init_session(self.session, branch or "main")
        if raw is not None:
            state = json.loads(raw)
            self.handles = HandleTable.load(state.get("handles", []))
            for name, oid in state.get("directions", {}).items():
                self.directions[name] = st_load(self.store.objects.get(oid))["v"]
            for key, rel in state.get("results", {}).items():
                data = self.store.read_file(rel)
                if data is not None:
                    self.results[key] = results.load_hits(data)
            self.staged = [self.repo.get_patch(p) for p in state.get("staged", [])]
            self.heldout_queries = int(state.get("heldout_queries", 0))
        head = self.repo.head(self.session)
        if head and self.repo.get_commit(head).base != self.repo.base:
            branch_name = self.repo.current_branch(self.session) or head[:12]
            raise VCSError(
                f"{branch_name} holds another model's commits (branch names are shared by every "
                "model in this store); open this session on another branch"
            )
        tree = TreeState.from_dict(self.repo.tree_of_oid(head))
        for record in self.staged:
            deltas = [self._load_delta(d["blob"]) for d in record.deltas]
            tree = tree.with_deltas(deltas, record.precision)
        if tree.tensors():
            self.tree.checkout(tree)
            if head:
                self._verify(self.repo.get_commit(head), staged=bool(self.staged))

    def _save(self) -> None:
        directions = {}
        for name, vec in self.directions.items():
            directions[name] = self.store.objects.put(
                st_save({"v": vec.detach().float().cpu().contiguous()})
            )
        state = {
            "handles": self.handles.dump(),
            "directions": directions,
            "results": {k: f"results/{self.session}/{k[1:]}.parquet" for k in self.results},
            "staged": [p.oid for p in self.staged],
            "heldout_queries": self.heldout_queries,
        }
        self.store.write_file(self._state_path(), canonical_json(state))

    def _load_delta(self, oid: str) -> TensorDelta:
        return TensorDelta.from_bytes(self.store.objects.get(oid))

    def _verify(self, commit: Commit, *, staged: bool = False) -> None:
        if staged:
            return
        bad = self.tree.verify(commit.result_hashes)
        if bad:
            raise IntegrityError(
                f"checkout of {commit.short}: hashes differ for {', '.join(bad[:3])}"
            )

    # ------------------------------------------------------------------ resolution

    def resolve(self, address: str) -> list[Target]:
        """Resolve an address, or a comma-separated list of them (matching nothing is an error)."""
        parts = _split_scopes(address)
        if len(parts) == 1:
            return self.ir.resolve(
                parts[0], token_id=self._token_id, handle_indices=self._handle_indices
            )
        out: list[Target] = []
        for part in parts:
            try:
                out.extend(
                    self.ir.resolve(
                        part, token_id=self._token_id, handle_indices=self._handle_indices
                    )
                )
            except AddressError:
                continue
        if not out:
            raise AddressError(f"E101 {address}: no weights match")
        return out

    def _token_id(self, token: str) -> int:
        if token.startswith("#") and token[1:].isdigit():
            return int(token[1:])
        return self.text.token_id(token)

    def _handle_indices(self, handle: Any, param: str) -> list[int]:
        hits = self._hits(str(handle))
        return results.indices(hits, param)

    def _hits(self, ref: str | Sequence[Hit]) -> list[Hit]:
        if not isinstance(ref, str):
            return list(ref)
        entry, _ = self.handles.resolve(ref)
        if entry.key not in self.results:
            raise HandleError(f"{entry.key} holds no units")
        return self.results[entry.key]

    def direction(self, ref: Any) -> torch.Tensor:
        """``dir:name``, a list of numbers or a tensor, as an fp32 vector on the model's device."""
        if isinstance(ref, DirectionRef):
            ref = ref.handle
        if isinstance(ref, str):
            handle = parse_handle(ref, allow_revision=False)
            if handle.kind is not HandleKind.DIRECTION or handle.id not in self.directions:
                raise HandleError(
                    f"{ref} is not a known direction ({', '.join(sorted(self.directions)) or 'none'})"
                )
            return self.directions[handle.id].to(self.device).float()
        return torch.as_tensor(ref, dtype=torch.float32, device=self.device)

    def base_hash(self, name: str) -> str:
        info = self.ir.params[name]
        if info.hash is None:
            info.hash = tensor_hash(self.tree.base(name))
        return info.hash

    def _ctx(self) -> OpContext:
        ctx = OpContext(
            ir=self.ir,
            tree=self.tree,
            resolve=self.resolve,
            direction=self.direction,
            sources=self.sources,
        )
        ctx.base_hash = self.base_hash  # type: ignore[method-assign]
        return ctx

    @contextlib.contextmanager
    def at_state(self, state: TreeState) -> Iterator[None]:
        """Temporarily switch the live weights to ``state`` (exact both ways)."""
        current = self.tree.state
        self.tree.checkout(state)
        try:
            yield
        finally:
            self.tree.checkout(current)

    def at_base(self) -> contextlib.AbstractContextManager[None]:
        return self.at_state(TreeState())

    def tree_key(self, state: TreeState | None = None) -> str:
        return tree_key((state or self.tree.state).to_dict(), base=self.repo.base)

    # ------------------------------------------------------------------ arch

    def arch(
        self, scope: str | None = None, *, handles: bool = False, limit: int = 200
    ) -> ToolResult:
        """The architecture map; with a scope, the tensors it matches and their facts."""
        if scope:
            return self._arch_scope(scope, limit)
        head = self.repo.head(self.session)
        branch = self.repo.current_branch(self.session) or "(detached)"
        lines = [
            self.ir.render_info(config=False),
            f"branch {branch} · HEAD {short(head) if head else '(base)'} · "
            f"{len(self.staged)} staged patch(es)",
        ]
        if self.text.media is not None:
            lines.append(
                'inputs: text, and images or video as {"messages": [...]} prompts '
                "(see the prompt argument of generate or trace)"
            )
            stored = self.text.media.sets()
            if stored:
                lines.append(
                    "stored prompts: "
                    + ", ".join(f"{name} ({n})" for name, n in stored.items())
                    + ' · use {"item": "<set>/<n>"}, n from 0'
                )
        if self.heldout_queries:
            lines.append(f"held-out queries so far: {self.heldout_queries}")
        editing = self._editing()
        lines.extend(_render_editing(editing, self.engine))
        if self.ir.render_config():
            lines.append(self.ir.render_config())  # last: it is the one part that can run long
        if handles:
            lines.append("handles:\n" + self.handles.table(limit=200))
        return ToolResult(
            "\n".join(lines),
            {"summary": self.ir.summary(), "branch": branch, "head": head, "editing": editing},
        )

    def _stored(self, name: str) -> str:
        """How the checkpoint stores a tensor: its quantized format (``NVFP4``), or its dtype."""
        served = self.tree.served
        info = self.ir.params[name]
        if served is not None:
            names = served.checkpoint_names(name, tuple(info.shape))
            kinds = sorted(
                {served.formats[ck].kind.upper() for ck in names if ck in served.formats}
            )
            if kinds:
                return "/".join(kinds)
            dtypes = sorted({served.src.tensors[ck][0] for ck in names if ck in served.src.tensors})
            if dtypes:
                return "/".join(dtypes)
        return str(info.dtype).upper().replace("BFLOAT16", "BF16").replace("FLOAT32", "F32")

    def _editing(self) -> list[dict[str, Any]]:
        """Per stored format: which tensors, and what each precision does to an edit of them on
        this lab's engine. Agent prompts can be written from this instead of by hand."""
        if self._edit_table is not None:
            return self._edit_table
        by: dict[str, dict[str, Any]] = {}
        for name, info in self.ir.params.items():
            fmt = self._stored(name)
            row = by.setdefault(fmt, {"stored": fmt, "tensors": 0, "params": 0, "families": []})
            row["tensors"] += 1
            row["params"] += math.prod(info.shape)
            family = re.sub(r"^L\d+(@\d+)?", "L*", self.ir.key_of(name))
            if family not in row["families"]:
                row["families"].append(family)
        vllm = self.engine.name == "vllm"
        quantized_formats = ("NVFP4", "MXFP8", "MXFP4", "FP8", "INT8", "INTPACK", "GPTQ", "AWQ")
        for row in by.values():
            quantized = any(k in row["stored"] for k in quantized_formats)
            if not quantized:
                row["merged"] = row["adapter"] = row["promote"] = "exact"
                row["served"] = "vLLM gets the edit as stored" if vllm else "transformers"
                continue
            keep = self.config.check.min_quant_survival
            row["merged"] = (
                f"written in {row['stored']} (the blocks it touches re-encoded); check reports the "
                f"share of the edit kept and refuses it below {keep:.0%}"
            )
            if vllm:
                row["adapter"] = f"merged into {row['stored']} when pushed: as merged"
                row["promote"] = "refused: vLLM serves this tensor in its stored format"
                row["served"] = f"vLLM serves the re-encoded {row['stored']} codes"
            else:
                row["adapter"] = "exact (a side path in transformers)"
                row["promote"] = "exact (the tensor is kept in bf16)"
                row["served"] = "transformers"
        self._edit_table = sorted(by.values(), key=lambda r: -int(r["params"]))
        return self._edit_table

    def _arch_scope(self, scope: str, limit: int) -> ToolResult:
        if re.fullmatch(r"(?:[\w.]+:)?L[\d*,\-]+", scope):
            scope += ".*"  # a layer (or range) on its own, transformer_2:L3 too: all of it
        targets = self.resolve(scope)
        rows = []
        for t in targets:
            info = self.ir.params[t.param]
            shape = tuple(select(torch.empty(info.shape, device="meta"), t.index).shape)
            role = self.ir.primary_role(t.param)
            key = self.ir.key_of(t.param)
            name = key if t.address in (key, t.param) else f"{t.address} = {key}"
            facts = []
            if role is not None and role.in_dim is not None and role.out_dim is not None:
                facts.append(f"in {role.in_dim} · out {role.out_dim}")
            if role is not None and role.experts:
                facts.append(f"{role.experts} experts on dim 0")
            runs = self.ir.runs_of(t.param)
            if runs > 1:
                facts.append(f"runs {runs}×")
            stored = self._stored(t.param)
            if stored.upper() != str(info.dtype).upper() and stored not in ("BF16", "F32"):
                facts.append(f"stored {stored}")
            rows.append(
                {
                    "key": name,
                    "kind": role.kind if role is not None else "param",
                    "shape": list(shape),
                    "dtype": info.dtype,
                    "stored": stored,
                    "facts": " · ".join(facts),
                    "param": t.param,
                }
            )
        # the count leads, so output budgets that trim the end never hide it
        head = f"{len(rows)} tensor(s) match {scope}" + (
            f"; the first {limit} are listed (narrow the scope or raise limit)"
            if len(rows) > limit
            else ""
        )
        lines = [
            f"{r['key']}  {r['kind']}  {tuple(r['shape'])!s}  {r['dtype']}"
            + (f"  {r['facts']}" if r["facts"] else "")
            + (f"  {r['param']}" if r["param"] not in r["key"] else "")
            for r in rows[:limit]
        ]
        return ToolResult("\n".join([head, *lines]), {"rows": rows})

    # ------------------------------------------------------------------ grep

    def grep(
        self,
        expression: str | None = None,
        *,
        scope: str | None = None,
        axis: str | None = None,
        top: int = DEFAULT_TOP,
        name: str | None = None,
        keep: int | None = None,
    ) -> GrepHits:
        """Rank weight units by an expression: arithmetic on the weights, no forward pass."""
        if not expression:
            raise GrepError("grep needs an expression")
        if scope is None:
            scope = _default_scope(expression)
        env = Environment(
            self.ir, self.params, token_id=self._token_or_id, direction=self.direction
        )
        targets = self.resolve(scope)
        if "prompt(" in expression and self.pipe is not None:
            targets = self._prompt_readers(env, expression, targets)
        result = grep(env, expression, targets, axis=axis, keep=keep)
        return self._register_hits(result, ("grep", _scope_label(scope)), name, top)

    def _prompt_readers(
        self, env: Environment, expression: str, targets: list[Target]
    ) -> list[Target]:
        """Give ``env`` what each layer reads from ``prompt("…")``'s phrases, and keep the
        targets that read the prompt (cross-attention keys and values; self-attention and
        other layers read the video, not the text)."""
        from wspx.lab import diffusion_probes as dp

        reader = dp.PromptReader(self.model)
        params = list(dict.fromkeys(t.param for t in targets))
        reading = set(params)
        for phrase in dp.phrases_in(expression):
            found = reader.states(phrase, params)
            reading &= {p for p, v in found.items() if v is not None}
        kept = [t for t in targets if t.param in reading]
        if not kept:
            raise GrepError(
                "no tensor in the scope reads the prompt: prompt() ranks the rows of "
                "cross-attention keys and values (e.g. *attn2.to_k, *attn2.to_v)"
            )

        def vector(phrase: str, target: Target) -> torch.Tensor:
            found = reader.vector(phrase, target.param)
            if found is None:
                raise GrepError(f"{target.address} does not read the prompt")
            return found

        env.prompt = vector
        return kept

    def activations(
        self,
        prompts: Sequence[Prompt] | str,
        *,
        scope: str | None = None,
        top: int = DEFAULT_TOP,
        name: str | None = None,
        render: dict[str, Any] | None = None,
    ) -> GrepHits:
        """Rank the input features of matrices by mean |activation| on prompts (runs the model).
        A diffusion model runs at ``render`` (inputs, preset, seed, a window of steps)."""
        if self.pipe is not None:
            from wspx.lab import diffusion_tools

            with self.io.using("activations"):
                found = diffusion_tools.activations(self, self._prompts(prompts), scope, render)
            return self._register_hits(found, ("fires-on", _scope_label(scope)), name, top)
        result = self._activation_grep(self._prompts(prompts), scope)
        return self._register_hits(result, ("fires-on", _scope_label(scope)), name, top)

    def _register_hits(
        self, result: GrepResult, slug: tuple[str, str], name: str | None, top: int
    ) -> GrepHits:
        top = max(1, min(int(top), MAX_TOP))
        entry = self.handles.register_result(
            (
                result.expression.split(" ")[0] if slug[0] == "grep" else slug[0],
                slug[1],
            ),
            name=name,
            description=(
                f"{result.candidates} {result.units} ranked by {result.expression}"
                if result.is_ranking
                else f"{len(result.hits)} of {result.candidates} {result.units} matching "
                f"{result.expression}"
            ),
            # Seen live: "5 hits" for a ranking of 147,456 columns. Say what matched, and
            # how many of them the caller was shown.
            size=(
                (
                    f"{result.candidates:,} ranked"
                    + (
                        f", {len(result.hits):,} kept"
                        if len(result.hits) < result.candidates
                        else ""
                    )
                    if result.is_ranking
                    else f"{len(result.hits):,} matched"
                )
                + (f", top {top} shown" if len(result.hits) > top else "")
            ),
            call_id=self.context.get("call_id"),
        )
        rel = f"results/{self.session}/{entry.key[1:]}.parquet"
        self.store.write_file(rel, results.to_bytes(result, top=top))
        self.results[entry.key] = result.hits[:top]
        self._save()
        return GrepHits(self, entry.display, result, top)

    def _token_or_id(self, token: str | int) -> int:
        return token if isinstance(token, int) else self._token_id(token)

    def _activation_grep(self, prompts: list[Prompt], scope: str | None) -> GrepResult:
        """Input features of 2-D matrices ranked by mean |activation| over the prompts' tokens.

        A unit is one input feature: the module's input, which a matrix contracts along its
        recorded input axis. Tensors in the scope that are not such matrices are listed as
        skipped, never dropped silently. Without a scope: every matrix whose output is the
        model width (what each neuron writes). A layer that runs more than once is averaged
        over every pass, unless the scope names one: ``L6@2.self_attn.o_proj.linear``.
        """
        from wspx.lab.probe import call_of_pass, expert_inputs, token_calls, writer_units

        shown = scope
        only: int | None = None
        if scope:
            looped = re.fullmatch(r"(L[\d*,\-]+)@(\d+)(\..+)?", scope.strip())
            if looped:
                scope = looped.group(1) + (looped.group(3) or "")
                only = int(looped.group(2))
                if only < 1:
                    raise GrepError(f"{shown}: passes count from 1")
        targets = self.resolve(scope) if scope else []
        params = list(dict.fromkeys(t.param for t in targets)) if scope else writer_units(self.ir)
        # Seen live: a slice in the scope (an expert, L23.mlp.experts.down_proj[56], or some
        # columns) was dropped and every unit was ranked. Keep what each target selects.
        picked = _selected_units(self.ir, targets)
        units: list[str] = []
        experts: list[str] = []
        skipped: list[str] = []
        for param in params:
            role = self.ir.primary_role(param)
            rank = len(self.ir.params[param].shape)
            if rank == 2 and role is not None and role.in_dim is not None:
                units.append(param)
            elif rank == 3 and role is not None and role.experts and role.in_dim is not None:
                experts.append(param)  # seen live: Inkling's experts were out of reach
            else:
                skipped.append(f"{self.ir.key_of(param)} (not a matrix that an op contracts)")
        if not units and not experts:
            raise GrepError(
                "activations ranks the input features of 2-D matrices, and of each expert in "
                "3-D expert tensors; the scope has none"
                + (f" (skipped: {', '.join(skipped[:5])})" if skipped else "")
            )
        started = time.perf_counter()
        # An expert sees only the tokens routed to it, padding included: one prompt at a time.
        size = 1 if experts else analysis.MEDIA_BATCH if any(is_media(p) for p in prompts) else 16
        expert_sums: dict[str, torch.Tensor] = {}
        expert_counts: dict[str, torch.Tensor] = {}
        expert_ran: dict[str, int] = {}
        totals: dict[str, torch.Tensor] = {}
        counts: dict[str, float] = {}
        ran: dict[str, int] = {}
        for start in range(0, len(prompts), size):
            batch = self.text.batch(prompts[start : start + size], self.device)
            ids, mask = batch
            with contextlib.ExitStack() as stack:
                stack.enter_context(torch.no_grad())
                cap = stack.enter_context(self.probe.capture([], units=units))
                seen = (
                    stack.enter_context(expert_inputs(self.model, self.ir, experts, only=only))
                    if experts
                    else None
                )
                analysis.forward(self.model, self.ir, ids, mask, batch.extra)
            if seen is not None:
                for name in experts:
                    expert_ran[name] = max(expert_ran.get(name, 0), seen.calls.get(name, 0))
                    if name in seen.sums:
                        if name in expert_sums:
                            expert_sums[name] = expert_sums[name] + seen.sums[name]
                            expert_counts[name] = expert_counts[name] + seen.counts[name]
                        else:
                            expert_sums[name] = seen.sums[name]
                            expert_counts[name] = seen.counts[name]
            m = mask.unsqueeze(-1).float()
            for param in units:
                calls = token_calls(cap.unit_calls.get(param, []), tuple(ids.shape))
                if not calls:
                    continue  # the module did not run on these prompts' tokens
                ran[param] = max(ran.get(param, 0), len(calls))
                if only is not None:
                    at = call_of_pass(self.ir, param, only, len(calls))
                    if at is None:
                        continue
                    calls = [calls[at]]
                part = sum((c.float().abs() * m).sum((0, 1)) for c in calls)
                assert isinstance(part, torch.Tensor)
                totals[param] = totals[param] + part if param in totals else part
                counts[param] = counts.get(param, 0.0) + float(m.sum()) * len(calls)
        scores: list[Hit] = []
        for param in units:
            role = self.ir.primary_role(param)
            assert role is not None
            assert role.in_dim is not None
            width = self.ir.params[param].shape[role.in_dim]
            key = self.ir.key_of(param)
            if param not in totals:
                runs_on = ", ".join(str(p) for p in self.ir.passes_of(param))
                skipped.append(
                    f"{key} (runs on pass(es) {runs_on} of its layer; no pass {only})"
                    if param in ran
                    else f"{key} (did not run on these prompts)"
                )
                continue
            if totals[param].numel() != width:
                skipped.append(f"{key} (its module's input is not its {width} input features)")
                continue
            mean = (totals[param] / counts[param]).tolist()
            cols = role.in_dim == 1
            allowed = picked.get(param, (None, None))[1]
            scores.extend(
                Hit(f"{key}[:, {j}]" if cols else f"{key}[{j}]", param, None, j, s)
                for j, s in enumerate(mean)
                if allowed is None or j in allowed
            )
        candidates = len(scores)
        for name in experts:
            role = self.ir.primary_role(name)
            assert role is not None
            key = self.ir.key_of(name)
            count = expert_counts.get(name)
            if count is None or not bool((count > 0).any()):
                runs_on = ", ".join(str(p) for p in self.ir.passes_of(name))
                skipped.append(
                    f"{key} (did not run on these prompts)"
                    if not expert_ran.get(name)
                    else f"{key} (runs on pass(es) {runs_on} of its layer; no pass {only})"
                    if only is not None
                    else f"{key} (no expert's input was seen: the experts kernel is fused)"
                )
                continue
            routed = count > 0
            per_unit = expert_sums[name] / count.clamp_min(1)[:, None]
            width = int(per_unit.shape[1])
            valid = routed[:, None].expand(-1, width).clone()
            only_experts, only_units = picked.get(name, (None, None))
            if only_experts is not None:
                keep_e = torch.zeros_like(routed)
                keep_e[list(only_experts)] = True
                valid &= keep_e[:, None]
            if only_units is not None:
                keep_u = torch.zeros(width, dtype=torch.bool, device=valid.device)
                keep_u[list(only_units)] = True
                valid &= keep_u[None, :]
            n_valid = int(valid.sum())
            if n_valid == 0:
                skipped.append(f"{key} (no token was routed to the selected expert(s))")
                continue
            candidates += n_valid
            flat = per_unit.masked_fill(~valid, float("-inf")).flatten()
            best = torch.topk(flat, min(EXPERT_UNITS_KEPT, n_valid))
            for value, at in zip(best.values.tolist(), best.indices.tolist(), strict=True):
                e, j = divmod(at, width)
                where = f"{e}, :, {j}" if role.in_dim == 2 else f"{e}, {j}"
                scores.append(Hit(f"{key}[{where}]", name, e, j, value))
        scores.sort(key=lambda h: -h.score)
        passes = (
            f", pass {only}"
            if only is not None
            else ", averaged over every pass"
            if any(n > 1 for n in [*ran.values(), *expert_ran.values()])
            else ""
        )
        routed_note = (
            "; only experts a token was routed to count, each by its mean over those tokens"
            if experts
            else ""
        )
        return GrepResult(
            f"mean |activation| on {len(prompts)} prompt(s){passes}{routed_note}",
            shown or "writers",
            "col",
            candidates,
            scores,
            scores,
            seconds=time.perf_counter() - started,
            skipped=skipped,
            ranking=True,
        )

    def _prompts(self, value: Sequence[Prompt] | Prompt) -> list[Prompt]:
        """A list of prompts, a single prompt, or the path of a .jsonl prompt file."""
        if is_media(value):
            return [value]  # type: ignore[list-item]
        if isinstance(value, str) and not value.strip().endswith(".jsonl"):
            return [value]
        if isinstance(value, str):
            path = self._readable(value.strip())
            rows: list[Any] = [
                json.loads(line) for line in path.read_text().splitlines() if line.strip()
            ]
            prompts: list[Any] = [
                r
                if is_media(r) and "messages" in r
                else r.get("prompt", r.get("text"))
                if isinstance(r, dict)
                else r
                for r in rows
            ]
            if any(p is None for p in prompts):
                raise WspxError(f"{value}: each line needs 'messages', 'prompt' or 'text'")
            return prompts
        items: list[Any] = list(value)
        if items and all(isinstance(t, int) for t in items):
            return [items]  # one prompt of token ids
        return items

    def _readable(self, rel: str) -> Path:
        """A project file tools may read: inside the project and outside the test folders."""
        root = self.workdir.resolve()
        try:
            path = (root / rel).resolve()
        except OSError as exc:
            raise WspxError(f"{rel[:80]}: not a usable prompt file path ({exc.strerror})") from None
        if not path.is_relative_to(root):
            raise WspxError(f"{rel}: prompt files must be inside the project")
        for folder in self.config.tests.paths:
            if path.is_relative_to((root / folder).resolve()):
                raise WspxError(
                    f"{rel}: {folder.rstrip('/')}/ holds test data, which tools cannot read; "
                    f"keep prompts in {self.config.tests.prompts}"
                )
        try:
            found = path.is_file()
        except OSError as exc:
            raise WspxError(f"{rel[:80]}: not a usable prompt file path ({exc.strerror})") from None
        if not found:
            raise WspxError(f"{rel}: no such prompt file")
        return path

    # ------------------------------------------------------------------ show / generate

    def show(
        self, address: str, *, values: int | None = None, grid: int | None = None
    ) -> ToolResult:
        targets = self.resolve(address)
        scale = None
        if self.ir.semantics.final_norm:
            w = self.params[self.ir.semantics.final_norm[0]]
            scale = w.detach().float() if w.dim() == 1 else None
        infos = [
            analysis.show(
                self.ir,
                self.params,
                t,
                text=self.text,
                values=values,
                final_scale=scale,
                grid=grid,
            )
            for t in targets[:4]
        ]
        text = "\n".join(analysis.render_show(i) for i in infos)
        if len(targets) > 4:
            text += f"\n… {len(targets) - 4} more tensors match; narrow the address"
        return ToolResult(text, {"show": [{**i, "stats": i["stats"].__dict__} for i in infos]})

    def generate(
        self,
        prompts: Prompt | Sequence[Prompt],
        *,
        max_tokens: int = 64,
        temperature: float = 0.0,
        seed: int = 0,
    ) -> ToolResult:
        single = (
            isinstance(prompts, str)
            or is_media(prompts)
            or (bool(prompts) and isinstance(next(iter(prompts)), int))
        )
        batch: list[Any] = [prompts] if single else list(prompts)
        outs = self.engine.generate(
            self.text, batch, max_tokens=max_tokens, temperature=temperature, seed=seed
        )
        texts = [self.text.decode(o) for o in outs]
        body = "\n".join(f"[{i}] {t!r}" for i, t in enumerate(texts))
        data: dict[str, Any] = {"outputs": texts, "ids": outs}
        if self.engine.name != "hf":
            body += f"\n  (generated by {self.engine.label()})"
            data["engine"] = self.engine.provenance()
        return ToolResult(body, data)

    def complete(
        self,
        chats: Sequence[Any],
        *,
        max_tokens: int = 512,
        temperature: float = 0.0,
        top_p: float = 1.0,
        seed: int = 0,
        template: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """Answers for many chats at once (for ``run`` scripts), through the lab's engine:
        vLLM batches them continuously, transformers in fixed batches.

        A chat is a list of messages (``{"role", "content"}``; content is text or parts:
        text, image, video), a prompt as anywhere else, or a string (one user message).
        ``template`` passes chat-template settings, e.g. ``{"reasoning_effort": "high"}``.
        Each answer has ``text``, ``reasoning`` and ``answer`` (split at ``</think>``),
        ``ids``, ``finish`` (``stop`` or ``length``) and token counts. Progress shows with
        the lab's heartbeat while it runs.
        """
        prompts = [_as_chat(c, template) for c in chats]

        def report(done: int, of: int) -> None:
            self.progress = {"task": "complete", "done": done, "of": of}

        report(0, len(prompts))
        try:
            rows = self.engine.complete(
                self.text,
                prompts,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                seed=seed,
                progress=report,
            )
        finally:
            self.progress = None
        out = []
        for ids, finish, n in rows:
            text = self.text.decode(ids)
            reasoning, answer = split_reasoning(text)
            out.append(Completion(text, ids, finish, n, reasoning, answer).to_dict())
        return out

    def attach(self, item: Any, *, name: str | None = None, caption: str = "") -> dict[str, Any]:
        """Return an image or file to the caller with this call's result (``run`` scripts):
        a PIL image, a matplotlib figure, an ``(h, w[, 3])`` array or tensor, bytes (with
        ``name``), or a path in the project. The driver sees images as images."""
        data, kind, label = _attachment_bytes(item, name, self.workdir)
        if len(data) > ATTACHMENT_BYTES:
            raise WspxError(f"{label}: {len(data) / 2**20:.0f} MB; attachments are at most 20 MB")
        meta: dict[str, Any] = {
            "oid": self.store.objects.put(data),
            "media_type": kind,
            "name": label,
            "size": len(data),
        }
        if caption:
            meta["caption"] = caption
        if kind.startswith("image/"):
            with contextlib.suppress(Exception):
                from PIL import Image

                with Image.open(io.BytesIO(data)) as im:
                    meta["width"], meta["height"] = im.size
        self._attachments.append(meta)
        return meta

    # ------------------------------------------------------------------ render

    def render(
        self,
        prompt: str,
        *,
        image: str | None = None,
        last_image: str | None = None,
        negative: str = "",
        preset: str = "loop",
        seed: int | None = None,
    ) -> ToolResult:
        """Render the working tree's weights (a diffusion model) at a preset with a fixed
        seed: the video (or image), a contact sheet and keyframes come back attached, and the
        render is kept, so the same weights, preset, seed and inputs render once."""
        record, cached = self._render_record(
            prompt,
            image=image,
            last_image=last_image,
            negative=negative,
            preset=preset,
            seed=seed,
        )
        return self._render_result(record, cached)

    def _render_record(
        self,
        prompt: str,
        *,
        image: str | None = None,
        last_image: str | None = None,
        negative: str = "",
        preset: str = "loop",
        seed: int | None = None,
        suite: bool = False,
    ) -> tuple[dict[str, Any], bool]:
        """A render of the live weights, from the store when these weights, preset, seed and
        inputs rendered before. ``suite``: a test suite's own render, whose images may live
        in the suite's folder."""
        from wspx.lab import renders

        if self.pipe is None:
            raise WspxError(
                "render is for diffusion models (a Diffusers pipeline); a language model generates"
            )
        if preset not in self.config.render:
            raise WspxError(
                f"no render preset {preset!r}; presets: {', '.join(self.config.render)} "
                "([render.<name>] in wspx.toml)"
            )
        p = self.config.render[preset]
        seed = p.seed if seed is None else int(seed)
        pictures = {
            name: self._render_image(path, suite=suite)
            for name, path in (("image", image), ("last_image", last_image))
            if path
        }
        ident = {
            "prompt": prompt,
            "negative": negative,
            "preset": preset,
            "settings": p.model_dump(),
            "seed": seed,
            "images": {k: hashlib.sha256(data).hexdigest() for k, (data, _) in pictures.items()},
            "pipeline": type(self.pipe).__name__,
            "engine": self.renderer.name if self.renderer is not None else self.engine.name,
        }
        if self.renderer is not None:  # how it renders: batched, cached, compiled, ...
            ident["engine_options"] = self.renderer.ident()
        key = hashlib.sha256(json.dumps(ident, sort_keys=True).encode()).hexdigest()[:24]
        rel = f"renders/{self.tree_key()}/{key}.json"
        raw = self.store.read_file(rel)
        cached = raw is not None
        if raw is not None:
            record = json.loads(raw)
        else:
            args = renders.call_args(
                self.pipe,
                prompt=prompt,
                preset=p,
                seed=seed,
                image=pictures["image"][1] if "image" in pictures else None,
                last_image=pictures["last_image"][1] if "last_image" in pictures else None,
                negative=negative,
            )
            if self.renderer is not None:
                try:
                    out = self._omni_render(prompt, negative, p, seed, pictures)
                except WspxError as exc:
                    if self.config.lab.engine == "vllm-omni":
                        raise
                    self._omni_failed(exc)
                    return self._render_record(
                        prompt,
                        image=image,
                        last_image=last_image,
                        negative=negative,
                        preset=preset,
                        seed=seed,
                        suite=suite,
                    )
            else:
                out = renders.run(self.pipe, args, fps=p.fps)
            record = self._keep_render(out, ident, key)
            # who rendered it and from which files, for the UI (not part of the key)
            record["session"] = self.session
            record["inputs"] = {
                k: str(v) for k, v in (("image", image), ("last_image", last_image)) if v
            }
            record["suite"] = suite
            record["when"] = time.time()
            self.store.write_file(rel, json.dumps(record, sort_keys=True).encode())
        return record, cached

    def _omni_render(
        self,
        prompt: str,
        negative: str,
        preset: Any,
        seed: int,
        pictures: dict[str, tuple[bytes, Any]],
    ) -> Any:
        """A render on vLLM-Omni of the live weights: the worker restarts on them when they
        changed since it loaded."""
        from wspx.lab import export, renders
        from wspx.lab.engines.omni import options_for

        renderer = self.renderer
        key = self.tree_key()
        if not self.tree.state.tensors():
            if self.source_dir is None:
                raise WspxError("vLLM-Omni serves a pipeline folder; this one has none")
            folder = Path(self.source_dir)
        else:
            source = self.source_dir
            if source is None:
                raise WspxError("vLLM-Omni serves a pipeline folder; this one has none")
            weights = (
                self.tree.weights
                if self.tree.weights is not None
                else dict(self.model.named_parameters())
            )

            def write(out: Path) -> None:
                patch = out.with_name(out.name + "-patch")
                try:
                    export.export_pipeline_patch(
                        self.model,
                        self.ir,
                        patch,
                        changed=sorted(self.tree.state.tensors()),
                        weights=weights,
                        source=Path(source),
                        manifest=self._patch_manifest(),
                    )
                    export.apply_patch(Path(source), patch, out, link=True)
                finally:
                    shutil.rmtree(patch, ignore_errors=True)

            folder = renderer.weights(key, write)
        renderer.serve(key, folder)
        _, extra = options_for(self.pipe)
        request = {
            "prompt": prompt,
            "negative": negative or preset.negative,
            "height": preset.height,
            "width": preset.width,
            "frames": preset.frames,
            "steps": preset.steps,
            "guidance": preset.guidance,
            "seed": seed,
            "extra": extra,
            **{name: renderer.image(data) for name, (data, _) in pictures.items()},
        }
        frames, finite = renderer.render(request)
        return renders.Rendered(frames, finite, preset.fps, renders.motion_stats(frames))

    def _omni_failed(self, exc: Exception) -> None:
        """vLLM-Omni failed with ``engine = "auto"``: Diffusers renders from now on."""
        renderer, self.renderer = self.renderer, None
        if renderer is not None:
            renderer.stop()
        note = f"vLLM-Omni failed ({str(exc)[:300]}); Diffusers renders in the lab"
        self.engine.notes.append(note)
        print(f"wspx lab: {note}", file=sys.stderr, flush=True)

    def _render_image(self, path: str | Path, *, suite: bool = False) -> tuple[bytes, Any]:
        """An input image from the project (never from a hidden suite, unless the suite's
        own code asks)."""
        from PIL import Image

        root = self.workdir.resolve()
        target = (self.workdir / path).resolve()
        if not target.is_relative_to(root):
            raise WspxError(f"{path}: render images come from the project")
        for hidden in [] if suite else self.config.tests.paths:
            if target.is_relative_to((self.workdir / hidden).resolve()):
                raise WspxError(f"{path}: test suites are hidden from tools")
        if not target.is_file():
            raise WspxError(f"{path}: no such image in the project")
        data = target.read_bytes()
        try:
            picture = Image.open(io.BytesIO(data)).convert("RGB")
        except Exception as exc:
            raise WspxError(f"{path}: not an image ({exc})") from exc
        return data, picture

    def _keep_render(self, out: Any, ident: dict[str, Any], key: str) -> dict[str, Any]:
        from wspx.lab import renders

        put = self.store.objects.put
        frames = out.frames
        sheet, chosen, (sw, sh) = renders.contact_sheet(frames)
        record: dict[str, Any] = {
            **ident,
            "key": key,
            "weights": self._weights_label(),
            "frames": int(frames.shape[0]),
            "size": [int(frames.shape[2]), int(frames.shape[1])],
            "fps": out.fps,
            "finite": out.finite,
            "stats": out.stats,
            "sheet": {
                "oid": put(sheet),
                "frames": chosen,
                "size": len(sheet),
                "width": sw,
                "height": sh,
            },
            "keyframes": [],
        }
        if out.video:
            for index in renders.keyframes(frames):
                data = renders.png(frames[index])
                record["keyframes"].append({"frame": index, "oid": put(data), "size": len(data)})
            video = renders.mp4(frames, out.fps)
            record["video"] = {"oid": put(video), "size": len(video)}
        else:
            data = renders.png(frames[0])
            record["image"] = {"oid": put(data), "size": len(data)}
        return record

    def _render_result(self, record: dict[str, Any], cached: bool) -> ToolResult:
        w, h = record["size"]
        name = f"render-{record['key'][:8]}"
        s = record["settings"]
        what = f"{record['frames']} frames, " if record["frames"] > 1 else ""
        lines = [
            f"rendered {record['pipeline']} on {record['weights']} at {record['preset']} "
            f"({w}×{h}, {what}{s['steps']} steps, guidance {s['guidance']:g}, seed "
            f"{record['seed']})" + (" · cached" if cached else "")
        ]
        stats = record.get("stats") or {}
        if stats:
            lines.append(
                f"motion {stats['motion']:.2f} (mean change between frames, 0-255) · frozen "
                f"{stats['frozen']:.0%} of frame pairs · flicker {stats['flicker']:.2f}"
            )
        if not record["finite"]:
            lines.append("! the render had NaN or inf values (shown as black)")
        if stats.get("frozen", 0.0) >= 0.5:
            lines.append("! most frame pairs are frozen: the video barely moves")

        def attach(meta: dict[str, Any], media_type: str, label: str, caption: str) -> None:
            item = {"oid": meta["oid"], "media_type": media_type, "name": label}
            item.update({"size": meta["size"], "caption": caption})
            if media_type.startswith("image/"):
                item["width"], item["height"] = meta.get("width", w), meta.get("height", h)
            self._attachments.append(item)

        if "video" in record:
            sheet = record["sheet"]
            attach(
                sheet,
                "image/png",
                f"{name}-sheet.png",
                f"frames {', '.join(map(str, sheet['frames']))}",
            )
            for kf in record["keyframes"]:
                attach(kf, "image/png", f"{name}-frame{kf['frame']}.png", f"frame {kf['frame']}")
            attach(record["video"], "video/mp4", f"{name}.mp4", f"{record['fps']} fps")
            lines.append(
                f"attached: contact sheet, keyframes {', '.join(str(k['frame']) for k in record['keyframes'])} "
                f"and the video ({record['video']['size'] / 2**20:.1f} MB)"
            )
        else:
            attach(record["image"], "image/png", f"{name}.png", record["prompt"][:80])
            lines.append("attached: the image")
        return ToolResult("\n".join(lines), {k: v for k, v in record.items() if k != "settings"})

    def take_attachments(self) -> list[dict[str, Any]]:
        out, self._attachments = self._attachments, []
        return out

    # ------------------------------------------------------------------ contrast

    def contrast(
        self,
        positive: Sequence[Prompt] | str,
        negative: Sequence[Prompt] | str,
        *,
        name: str,
        layer: int | str | None = None,
        position: str = "last",
        render: dict[str, Any] | None = None,
    ) -> DirectionRef:
        if not re.fullmatch(r"[A-Za-z_][\w\-]*", name):
            raise WspxError(f"direction name {name!r}: letters, digits, _ and -")
        writer_scope: str | None = None
        if self.pipe is not None:  # a block's output, over the video's tokens and steps
            from wspx.lab import diffusion_tools

            with self.io.using("contrast"):
                d, writer_scope = diffusion_tools.contrast(
                    self,
                    self._prompts(positive),
                    self._prompts(negative),
                    name=name,
                    layer=layer,
                    render=render,
                )
        else:
            d = analysis.contrast(
                self.model,
                self.ir,
                self.probe,
                self.text,
                self._prompts(positive),
                self._prompts(negative),
                name=name,
                layer=layer,
                position=position,
            )
        self.directions[name] = d.vector.detach().float().cpu()
        entry = self.handles.register(
            HandleKind.DIRECTION,
            f"dir:{name}",
            d.provenance,
            description=f"difference of means at {d.at or f'L{d.layer}'}, {d.describe_separation()}",
            size=f"{d.vector.numel()}-d",
            call_id=self.context.get("call_id"),
        )
        self._save()
        ranking = f"abs(cos(dir:{name}))"
        try:
            writers: GrepHits | str = self.grep(
                ranking,
                scope=writer_scope or _writer_scope(self.ir),
                top=5,
                name=f"{name}-writers",
                keep=EXPERT_UNITS_KEPT,
            )
        except (RuntimeError, GrepError) as exc:  # the direction is kept either way
            devices.empty_cache()
            writers = (
                f"  not ranked ({type(exc).__name__}: {str(exc)[:160]}); "
                f"rank them with grep '{ranking}' over a narrower scope"
            )
        if isinstance(writers, GrepHits):
            # Ranked by |cos|, shown with its sign. Seen live: a unit at cos -0.44 printed as
            # +0.44 and was taken for one that writes the direction.
            writers.hits = [
                Hit(h.address, h.param, h.expert, h.unit, self._signed_cos(h, d.vector))
                for h in writers.hits
            ]
            writers.signed = True
        return DirectionRef(self, entry.display, d, writers)

    def _signed_cos(self, hit: Hit, vector: torch.Tensor) -> float:
        """cos between what one writer unit writes and ``vector``."""
        weight = self.params[hit.param].detach()
        role = self.ir.primary_role(hit.param)
        if role is None or role.in_dim is None:
            return hit.score
        in_dim = role.in_dim
        if hit.expert is not None and weight.dim() == 3:
            weight, in_dim = weight[hit.expert], in_dim - 1
        unit = weight.select(in_dim, hit.unit).float()
        v = vector.to(unit.device).float()
        if unit.numel() != v.numel():
            return hit.score
        return float(unit @ v / (unit.norm() * v.norm()).clamp_min(1e-30))

    def with_room(self, fn: Callable[[], ToolResult]) -> ToolResult:
        """A probe, given the GPU memory it needs: when it runs out with vLLM beside the lab,
        vLLM sleeps and the probe runs again (seen live: contrast ran out of memory with vLLM
        holding 76% of the GPU)."""
        from wspx.lab.offload import release_gpu

        try:
            return fn()
        except torch.cuda.OutOfMemoryError as exc:
            release_gpu()
            if not self.engine.can_sleep():
                raise WspxError(
                    f"out of GPU memory ({str(exc)[:160]}); lower [lab.vllm] memory, or let vLLM "
                    "sleep during probes ([lab.vllm] sleep_for_probes = 'auto')"
                ) from None
        with self.engine.asleep():
            result = fn()
        result.summary += "\n(vLLM slept while this ran, to give it GPU memory)"
        return result

    # ------------------------------------------------------------------ circuits

    def attention(
        self,
        prompt: Prompt,
        *,
        layer: str,
        heads: list[int] | None = None,
        query: int = -1,
        top: int = 5,
        token: str | None = None,
        render: dict[str, Any] | None = None,
    ) -> ToolResult:
        """Each head's attention from one query position on one pass of a layer: the
        strongest keys with their tokens, a sink's share, the entropy. A diffusion model:
        the prompt tokens a block's cross-attention reads, where on the frames ``token`` is
        read, and self-attention across frames, over the ``render``'s steps."""
        from wspx.lab import circuits

        if self.pipe is not None:
            from wspx.lab import diffusion_tools

            with self.io.using("attention"):
                text, data, files = diffusion_tools.attention(
                    self, prompt, layer=layer, heads=heads, token=token, render=render, top=top
                )
            self._attach_files(files)
            return ToolResult(text, data)

        with self.io.using("attention"), self.engine.probe_room():
            patterns = circuits.attention_pattern(
                self.model,
                self.ir,
                self.text,
                prompt,
                layer=layer,
                heads=heads,
                query=query,
                top=top,
            )
        return ToolResult(
            "\n".join(p.render() for p in patterns),
            {
                "patterns": [
                    {
                        "label": p.label,
                        "module": p.module,
                        "query": p.query,
                        "heads": [h.__dict__ for h in p.heads],
                    }
                    for p in patterns
                ]
            },
        )

    def patch(
        self,
        prompt: Prompt,
        *,
        source: str,
        target: str,
        source_prompt: Prompt | None = None,
        positions: list[int] | None = None,
        token: str | None = None,
        top: int = 5,
        render: dict[str, Any] | None = None,
    ) -> ToolResult:
        """Activation patching: ``prompt`` run with ``target``'s output replaced by
        ``source``'s (another pass, or the same site on ``source_prompt``). A diffusion
        model: on the ``render``'s steps, reporting the change in each step's prediction and
        in the final video."""
        from wspx.lab import circuits

        if self.pipe is not None:
            from wspx.lab import diffusion_tools

            with self.io.using("patch"):
                text, data, files = diffusion_tools.patch(
                    self,
                    prompt,
                    source=source,
                    target=target,
                    source_prompt=source_prompt,
                    render=render,
                )
            self._attach_files(files)
            return ToolResult(text, data)

        src = circuits.resolve_site(self.ir, self.resolve, source)
        dst = circuits.resolve_site(self.ir, self.resolve, target)
        with self.io.using("patch"), self.engine.probe_room():
            result = circuits.patch_activation(
                self.model,
                self.ir,
                self.text,
                prompt,
                source=src,
                target=dst,
                source_prompt=source_prompt,
                positions=positions,
                token=token,
                top=top,
            )
        return ToolResult(result.render(), {"patch": result.__dict__})

    # ------------------------------------------------------------------ trace

    def _attach_files(self, files: list[tuple[bytes, str, str]]) -> None:
        for data, name, caption in files:
            kind = "image/png" if name.endswith(".png") else "application/octet-stream"
            meta: dict[str, Any] = {
                "oid": self.store.objects.put(data),
                "media_type": kind,
                "name": name,
                "size": len(data),
                "caption": caption,
            }
            if kind == "image/png":
                with contextlib.suppress(Exception):
                    from PIL import Image

                    with Image.open(io.BytesIO(data)) as im:
                        meta["width"], meta["height"] = im.size
            self._attachments.append(meta)

    def _diffusion_trace(
        self,
        prompt: Prompt,
        *,
        vs: str | None,
        reference: Prompt | None,
        top: int,
        render: dict[str, Any] | None,
    ) -> ToolResult:
        from wspx.lab import diffusion_tools

        if reference is not None:
            raise WspxError(
                "attribution traces (reference=…) need a token objective; on a diffusion model "
                "compare two renders with patch, or trace vs=<revision>"
            )
        other = None
        if vs is not None:
            other = (
                TreeState()
                if vs == "base"
                else TreeState.from_dict(self.repo.tree_of_oid(self.repo.resolve(vs, self.session)))
            )
        with self.io.using("trace"):
            text, data, files = diffusion_tools.trace(
                self, prompt, render, vs_state=other, vs=vs, top=top
            )
        self._attach_files(files)
        blob = canonical_json({"kind": "diffusion", "data": _jsonable(data), "summary": text})
        oid = self.store.objects.put(blob)
        key = "t_" + short(oid, 8)
        self.handles.register(
            HandleKind.TRACE,
            key,
            make_slug("diffusion", "trace"),
            description=text.split("\n")[0],
            ref=oid,
            call_id=self.context.get("call_id"),
        )
        self._save()
        return ToolResult(
            f"{text}\nsaved as {key}:{make_slug('diffusion', 'trace')}",
            {"trace": key, "kind": "diffusion", **_jsonable(data)},
            [key],
        )

    def trace(
        self,
        prompt: Prompt,
        *,
        vs: str | None = None,
        reference: Prompt | None = None,
        target: str | int | None = None,
        top: int = 5,
        render: dict[str, Any] | None = None,
    ) -> ToolResult:
        if self.pipe is not None:
            return self._diffusion_trace(prompt, vs=vs, reference=reference, top=top, render=render)
        if target is not None:  # before any forward pass: a bad target cost two of them
            target = self.text.token_id(target)
        if reference is not None:
            t = analysis.attribution_trace(
                self.model,
                self.ir,
                self.probe,
                self.text,
                prompt,
                reference,
                target=target,
                top=top,
            )
        elif vs is not None:
            other = (
                TreeState()
                if vs == "base"
                else TreeState.from_dict(self.repo.tree_of_oid(self.repo.resolve(vs, self.session)))
            )
            t = analysis.diff_trace(
                self.model,
                self.ir,
                self.probe,
                self.text,
                prompt,
                switch=self.at_state(other),
                top=top,
            )
        else:
            t = analysis.forward_trace(self.model, self.ir, self.probe, self.text, prompt, top=top)
        blob = canonical_json(
            {"kind": t.kind, "arrays": t.arrays, "data": _jsonable(t.data), "summary": t.summary}
        )
        oid = self.store.objects.put(blob)
        key = "t_" + short(oid, 8)
        self.handles.register(
            HandleKind.TRACE,
            key,
            make_slug(t.kind, "trace"),
            description=t.summary.split("\n")[0],
            ref=oid,
            call_id=self.context.get("call_id"),
        )
        self._save()
        return ToolResult(
            f"{t.summary}\nsaved as {key}:{make_slug(t.kind, 'trace')}",
            {"trace": key, "kind": t.kind, **_jsonable(t.data)},
            [key],
        )

    # ------------------------------------------------------------------ edit

    @property
    def edit(self) -> EditNamespace:
        return EditNamespace(self)

    def edit_op(
        self, op: str, *, precision: str = "merged", scope: str | None = None, **args: Any
    ) -> PatchRef:
        if precision not in ("merged", "adapter", "promote"):
            raise PatchError(f"precision must be merged, adapter or promote, not {precision!r}")
        args = self._expand_unit_handles(args)
        fit: dict[str, Any] | None = None
        remap: dict[str, Any] | None = None
        if op == "fit_lowrank":  # needs forward and backward passes, which ops cannot run
            deltas, fit = self._fit_lowrank(**args)
        elif op == "concept_remap":  # reads the text encoder and the denoisers
            from wspx.lab import diffusion_tools

            deltas, remap = diffusion_tools.concept_remap(self, **args)
        else:
            deltas = op_registry.call(op, self._ctx(), args)
        if not deltas:
            raise PatchError(f"{op} produced no change")
        plan = EditPlan(
            deltas,
            op=op,
            precision=precision,
            scope=[t.param for t in self.resolve(scope)] if scope else None,
            args=args,
        )
        report = static_check(self.ir, plan)
        report.extend(numeric_check(self.ir, self.tree, plan, self.config.check))
        if fit is not None:
            report.stats["fit"] = fit
            report.diagnostics.append(
                diag(
                    Code.REL_NORM,
                    f"fit_lowrank: loss {fit['loss_before']:.4f} → {fit['loss_after']:.4f} over "
                    f"{fit['pairs']} pair(s)"
                    + (f" ({fit['with_pixels']} with images)" if fit["with_pixels"] else "")
                    + f" in {fit['steps']} steps of {fit['passes']} pass(es) (rank {fit['rank']}, "
                    f"{len(fit['tensors'])} matrices)"
                    + (
                        f"; {len(fit['experts_unchanged'])} selected expert(s) unchanged, as no "
                        f"completion's loss reached them ({', '.join(fit['experts_unchanged'][:4])}"
                        + ("…" if len(fit["experts_unchanged"]) > 4 else "")
                        + ")"
                        if fit["experts_unchanged"]
                        else ""
                    ),
                    severity=Severity.INFO,
                )
            )
        if remap is not None:
            report.stats["concept_remap"] = remap
            report.diagnostics.append(
                diag(
                    Code.REL_NORM,
                    f"concept_remap: {remap['concept_tokens']} concept token(s) on "
                    f"{remap['matrices']} matri{'x' if remap['matrices'] == 1 else 'ces'}, moved "
                    f"{remap['moved']:.0%} of the way to the destination's keys and values"
                    + (
                        f", {remap['preserve_phrases']} preserved phrase(s) held"
                        if remap["preserve_phrases"]
                        else ""
                    ),
                    severity=Severity.INFO,
                )
            )
        if not report.ok:
            raise CheckFailed(report.errors)
        blobs = []
        for d in deltas:
            oid = self.store.objects.put(d.to_bytes())
            blobs.append(
                {
                    "tensor": d.tensor,
                    "kind": d.kind,
                    "blob": oid,
                    **({"rank": d.rank} if d.rank else {}),
                }
            )
        record = self.repo.put_patch(
            PatchRecord(
                op,
                self._recordable(args),
                precision,
                blobs,
                call=self.context.get("call_id"),
                script=self._script,
            )
        )
        before = self.tree.state
        self.tree.stage(deltas, precision)
        self._survival(deltas, before, report)
        self.staged.append(record)
        targets = sorted({_display(self.ir, d.tensor) for d in deltas})
        slug = make_slug(op, targets[0] if len(targets) == 1 else f"{len(targets)}-tensors")
        self.handles.register(
            HandleKind.PATCH,
            record.handle,
            slug,
            description=f"{op} on {', '.join(targets[:4])}",
            size=f"{sum(d.nbytes() for d in deltas) / 1024:.0f} KB",
            ref=record.oid,
            call_id=self.context.get("call_id"),
        )
        self._save()
        return PatchRef(self, f"{record.handle}:{slug}", record, report)

    def _fit_lowrank(
        self,
        targets: Any,
        *,
        prompts: list[Any],
        completions: list[Any],
        rank: int = 4,
        steps: int = 30,
        lr: float = 1e-3,
        decay: float = 1e-4,
        batch: int = 8,
    ) -> tuple[list[TensorDelta], dict[str, Any]]:
        """A low-rank change on each target matrix, learnt by a few gradient steps so the
        model writes each completion after its prompt (teacher-forced log likelihood, with an
        L2 penalty ``decay`` on the change). Several layers at once: the targets are fitted
        together. Matrices of linear layers, and selected experts of a stack (one low-rank
        change per expert). Prompts may be chats with images; ``batch`` pairs share a pass."""
        import torch.nn.functional as F

        from wspx.lab import fit as fitting
        from wspx.lab.offload import refetch_weights
        from wspx.lab.probe import _eager_experts

        if len(prompts) != len(completions) or not prompts:
            raise PatchError("fit_lowrank needs prompts and completions, one completion each")
        if not 1 <= int(rank) <= 256 or not 1 <= int(steps) <= 500 or not 1 <= int(batch) <= 64:
            raise PatchError("fit_lowrank: rank 1-256, steps 1-500 and batch 1-64")
        names = [targets] if isinstance(targets, str) else list(targets)
        found = [t for n in names for t in self.resolve(n)]
        if not found:
            raise PatchError("fit_lowrank: the targets name no tensor")
        layers: list[tuple[str, torch.nn.Module]] = []
        experts: dict[str, list[int]] = {}
        for t in found:
            info = self.ir.params[t.param]
            module = self.model.get_submodule(info.module)
            role = self.ir.primary_role(t.param)
            if len(info.shape) == 3 and role is not None and role.kind == "expert":
                if not all(s == slice(None) for s in t.index[1:]):
                    raise PatchError(
                        f"{t.address}: fit_lowrank fits whole expert matrices; select experts "
                        "only (…experts.down[70] or [64:72])"
                    )
                picked = fitting.experts_of(t.index[0], int(info.shape[0]), t.address)
                experts[t.param] = sorted({*experts.get(t.param, []), *picked})
                continue
            weight = getattr(module, "weight", None)
            if len(info.shape) != 2 or not isinstance(module, torch.nn.Linear) or weight is None:
                raise PatchError(
                    f"{t.address}: fit_lowrank fits matrices of linear layers and experts of a "
                    f"stack; this one is {type(module).__name__} {tuple(info.shape)}"
                )
            if all(t.param != n for n, _ in layers):
                layers.append((t.param, module))
        device = device_of(self.model)
        gen = torch.Generator().manual_seed(0)
        factors: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        for name, _module in layers:
            out_f, in_f = self.ir.params[name].shape
            a = (torch.randn(int(rank), int(in_f), generator=gen) / math.sqrt(in_f)).to(device)
            b = torch.zeros(int(out_f), int(rank), device=device)
            factors[name] = (a.requires_grad_(True), b.requires_grad_(True))
        per_expert: dict[tuple[str, int], tuple[torch.Tensor, torch.Tensor]] = {}
        for name, picked in experts.items():
            d0, d1 = self.ir.params[name].shape[1:]
            for e in picked:
                u = torch.zeros(int(d0), int(rank), device=device)
                v = (torch.randn(int(d1), int(rank), generator=gen) / math.sqrt(d1)).to(device)
                per_expert[(name, e)] = (u.requires_grad_(True), v.requires_grad_(True))
        pairs = []
        for prompt, completion in zip(prompts, completions, strict=True):
            if isinstance(completion, str):
                if self.text.tokenizer is None:
                    raise PatchError("text completions need a tokenizer; give token ids")
                c_ids = list(self.text.tokenizer(completion, add_special_tokens=False)["input_ids"])
            else:
                c_ids = [int(t) for t in completion]
            if not c_ids:
                raise PatchError("fit_lowrank: an empty completion")
            pairs.append((prompt, c_ids))
        passes = fitting.chunks(self.text, pairs, batch=int(batch), device=device)

        def hook(name: str) -> Callable[..., Any]:
            def add(_m: Any, args: tuple[Any, ...], out: torch.Tensor) -> torch.Tensor:
                a, b = factors[name]
                x = args[0]
                return out + F.linear(F.linear(x.to(a.dtype), a), b).to(out.dtype)

            return add

        paths = fitting.ExpertPaths(
            {n: p for n, p in self.model.named_parameters() if n in experts}, per_expert
        )

        entered = [0]

        def enter(module: torch.nn.Module, *_: Any) -> None:
            for name in experts:  # the stack as this module holds it for this pass
                owner = self.ir.params[name].module
                attr = name.removeprefix(f"{owner}.")
                if "." not in attr and self.model.get_submodule(owner) is module:
                    paths.watch(name, getattr(module, attr))
            paths.__enter__()  # type: ignore[no-untyped-call]
            entered[0] += 1

        def leave(*_: Any) -> None:
            paths.__exit__(None, None, None)  # type: ignore[no-untyped-call]
            entered[0] -= 1
            paths.clear()

        def regulariser() -> torch.Tensor:
            pieces = [*factors.values(), *per_expert.values()]
            return sum((x.pow(2).sum() + y.pow(2).sum() for x, y in pieces), torch.zeros(()))

        def nll(chunk: fitting.Chunk) -> torch.Tensor:
            logits = analysis.forward(self.model, self.ir, chunk.ids, chunk.mask, chunk.extra)
            return chunk.nll(logits)

        def loss_now() -> float:
            with torch.no_grad():
                total = sum(float(nll(c)) for c in passes)
                return total / len(pairs) + decay * float(regulariser())

        handles = [module.register_forward_hook(hook(name)) for name, module in layers]
        for owner in dict.fromkeys(self.ir.params[n].module for n in experts):
            sub = self.model.get_submodule(owner)
            handles += [sub.register_forward_pre_hook(enter), sub.register_forward_hook(leave)]
        requires = {n: p.requires_grad for n, p in self.model.named_parameters()}
        for p in self.model.parameters():
            p.requires_grad_(False)
        learnt = [x for pair in [*factors.values(), *per_expert.values()] for x in pair]
        opt = torch.optim.Adam(learnt, lr=lr)
        eager = _eager_experts(self.model) if experts else contextlib.nullcontext()
        try:
            with eager:
                before = loss_now()
                missed = sorted(set(per_expert) - paths.hits)
                if per_expert and len(missed) == len(per_expert):
                    raise PatchError(
                        "fit_lowrank: no prompt routed a token to the selected experts "
                        f"({_display(self.ir, missed[0][0])}[{missed[0][1]}]…); pick experts "
                        "these prompts use (trace shows the routed experts)"
                    )
                with torch.enable_grad(), refetch_weights(self.model):
                    for _ in range(int(steps)):
                        opt.zero_grad()
                        for i, chunk in enumerate(passes):
                            loss = nll(chunk) / len(pairs)
                            if i == 0:
                                loss = loss + decay * regulariser().to(loss.device)
                            loss.backward()  # type: ignore[no-untyped-call]
                        opt.step()
                after = loss_now()
        finally:
            while entered[0] > 0:  # a pass that raised inside an experts module
                leave()
            for h in handles:
                h.remove()
            for n, p in self.model.named_parameters():
                p.requires_grad_(requires[n])
        deltas = []
        for name, _ in layers:
            a, b = factors[name]
            deltas.append(
                deltas_mod.lowrank(
                    name,
                    tuple(self.ir.params[name].shape),
                    self.base_hash(name),
                    b.detach().float(),
                    a.detach().float().T,
                    op="fit_lowrank",
                    rank=int(rank),
                )
            )
        # an expert no prompt routed to, or routed only where no completion's loss reached
        # it, kept its zero factor: no change
        unchanged = [k for k, (u, _) in per_expert.items() if k in missed or not bool(u.any())]
        if per_expert and not layers and len(unchanged) == len(per_expert):
            name, e = unchanged[0]
            raise PatchError(
                "fit_lowrank: no completion's loss reached the selected experts: they are "
                f"routed only where no completion token is predicted ({_display(self.ir, name)}"
                f"[{e}]…); pick experts these completions use"
            )
        for (name, e), (u, v) in per_expert.items():
            if (name, e) in unchanged:
                continue
            deltas.append(
                deltas_mod.lowrank(
                    name,
                    tuple(self.ir.params[name].shape),
                    self.base_hash(name),
                    u.detach().float(),
                    v.detach().float(),
                    index=(e, slice(None), slice(None)),
                    op="fit_lowrank",
                    rank=int(rank),
                )
            )
        fit = {
            "loss_before": before,
            "loss_after": after,
            "pairs": len(pairs),
            "passes": len(passes),
            "steps": int(steps),
            "rank": int(rank),
            "with_pixels": sum(c.pairs for c in passes if c.extra),
            "tensors": [_display(self.ir, n) for n, _ in layers]
            + [f"{_display(self.ir, n)}[{e}]" for n, e in per_expert if (n, e) not in unchanged],
            "experts_unchanged": [f"{_display(self.ir, n)}[{e}]" for n, e in unchanged],
        }
        return deltas, fit

    def _survival(self, deltas: list[TensorDelta], before: TreeState, report: Any) -> None:
        """How much of an edit to a tensor stored quantized survived its format; refused
        (and unstaged) below ``[check] min_quant_survival``."""
        served = self.tree.served
        if served is None:
            return
        for name in sorted({d.tensor for d in deltas}):
            s = served.last.get(name)
            if s is None:
                continue
            target = _display(self.ir, name)
            if self.engine.name == "vllm":
                # vLLM serves this tensor in its stored format: promote cannot reach it
                promote = Fix(
                    title=f"a larger change: on the {s.format} grid a value moves only when the "
                    "change reaches half the gap to the next code"
                )
            else:
                promote = Fix(
                    title='precision="promote" keeps it exact in bf16',
                    action={"precision": "promote"},
                )
            if s.kept < self.config.check.min_quant_survival:
                self.tree.checkout(before)
                raise CheckFailed(
                    [
                        diag(
                            Code.QUANT_LOST,
                            f"the edit mostly vanishes on the stored {s.format} grid: {s.describe()}",
                            target=target,
                            fixes=[promote],
                            **s.to_dict(),
                        )
                    ]
                )
            severity = Severity.INFO if s.kept >= 0.9 and s.cosine >= 0.99 else Severity.WARNING
            report.diagnostics.append(
                diag(
                    Code.QUANT_SURVIVAL,
                    s.describe(),
                    target=target,
                    severity=severity,
                    fixes=[] if severity == Severity.INFO else [promote],
                    **s.to_dict(),
                )
            )

    def _expand_unit_handles(self, args: dict[str, Any]) -> dict[str, Any]:
        """``cols=@r1`` (or a GrepHits) narrows each target to the result set's units for that weight."""
        hits_ref = args.pop("cols", None) if not isinstance(args.get("cols"), list) else None
        if hits_ref is None:
            return args
        hits = self._hits(hits_ref.handle if isinstance(hits_ref, GrepHits) else str(hits_ref))
        key = "targets" if "targets" in args else ("target" if "target" in args else None)
        if key is None:
            raise PatchError("cols= needs targets")
        specs = args[key] if isinstance(args[key], list) else [args[key]]
        narrowed: list[Target] = []
        for spec in specs:
            for t in self.resolve(spec) if isinstance(spec, str) else [spec]:
                index = list(normalize_index(t.index, len(self.ir.params[t.param].shape)))
                axis_dim = _unit_dim(self.ir, t)
                role = t.role or self.ir.primary_role(t.param)
                if role is not None and role.experts is not None and len(index) == 3:
                    # Seen live: an expert's hit is (expert, unit); the units alone would have
                    # picked column j of every expert. One target per expert hit instead.
                    n = self.ir.params[t.param].shape[0]
                    allowed = (
                        set(range(*index[0].indices(n)))
                        if isinstance(index[0], slice)
                        else {index[0]}
                        if isinstance(index[0], int)
                        else set(index[0])
                    )
                    by_expert: dict[int, list[int]] = {}
                    for h in hits:
                        if h.param == t.param and h.expert is not None and h.expert in allowed:
                            by_expert.setdefault(h.expert, []).append(h.unit)
                    tensor_key = self.ir.key_of(t.param)
                    for e, picked in sorted(by_expert.items()):
                        one = list(index)
                        one[0], one[axis_dim] = e, picked
                        narrowed.append(Target(t.param, tuple(one), f"{tensor_key}[{e}]", t.role))
                    continue
                units = results.indices(hits, t.param)
                if not units:
                    continue
                index[axis_dim] = units
                narrowed.append(Target(t.param, tuple(index), t.address, t.role))
        if not narrowed:
            raise PatchError("the result set has no units in these targets")
        args[key] = narrowed
        return args

    def _recordable(self, args: dict[str, Any]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for k, v in args.items():
            if isinstance(v, torch.Tensor):
                out[k] = {
                    "tensor": self.store.objects.put(
                        st_save({"v": v.detach().float().cpu().contiguous()})
                    )
                }
            elif isinstance(v, Target):
                out[k] = {"address": v.address, "param": v.param}
            elif isinstance(v, list) and v and isinstance(v[0], Target):
                out[k] = [{"address": t.address, "param": t.param} for t in v]
            elif isinstance(v, DirectionRef):
                out[k] = v.handle
            else:
                try:
                    canonical_json(v)
                    out[k] = v
                except (TypeError, ValueError):
                    out[k] = repr(v)
        return out

    # ------------------------------------------------------------------ check

    def check(self, patch: Any = None, *, level: str = "smoke") -> Report:
        records = self.staged if patch is None else [self._record(patch)]
        if not records:
            return Report(levels=[], diagnostics=[diag(Code.NO_OP, "nothing staged to check")])
        # The same staged patches on the same weights check the same: commit reuses the check
        # just run (seen live: every commit re-ran 37 canary passes and 4 generations).
        key = (
            level,
            self.tree_key(self.tree.state),
            self.repo.head(self.session),
            tuple(r.oid for r in records),
            tuple(r.oid for r in self.staged),
            self.config.check.model_dump_json(),
        )
        if self._last_check is not None and self._last_check[0] == key:
            return self._last_check[1].model_copy(deep=True)
        report = self._check(records, level)
        self._last_check = (key, report.model_copy(deep=True))
        return report

    def _check(self, records: list[PatchRecord], level: str) -> Report:
        deltas = [self._load_delta(d["blob"]) for r in records for d in r.deltas]
        precision = records[0].precision if len({r.precision for r in records}) == 1 else "merged"
        plan = EditPlan(
            deltas, op=records[0].op if len(records) == 1 else "edit", precision=precision
        )
        report = static_check(self.ir, plan)
        head_state = self._committed_state()
        without = [r for r in self.staged if r not in records]
        reference = head_state
        for r in without:
            reference = reference.with_deltas(
                [self._load_delta(d["blob"]) for d in r.deltas], r.precision
            )
        groups: dict[str, list[TensorDelta]] = {}
        for r in records:
            groups.setdefault(r.precision, []).extend(self._load_delta(d["blob"]) for d in r.deltas)
        with self.at_state(reference):  # each precision on its own terms (adapters never round)
            for precision, group in groups.items():
                part = EditPlan(group, op=plan.op, precision=precision, scope=plan.scope)
                report.extend(numeric_check(self.ir, self.tree, part, self.config.check))
        if level == "smoke" and self.ir.is_lm:
            report.extend(smoke_report(self._smoke(), self.config.check))
        elif level == "smoke" and self.pipe is not None:
            report.extend(denoiser_report(self._denoiser_canary(), self.config.check))
            pipeline: Any = self.model
            denoisers = tuple(f"{d}." for d in pipeline.denoisers)
            elsewhere = sorted(
                {d.tensor.split(".", 1)[0] for d in deltas if not d.tensor.startswith(denoisers)}
            )
            if elsewhere:
                report.diagnostics.append(
                    diag(
                        Code.DENOISER_DRIFT,
                        f"the denoiser canary replays recorded calls, so it does not see "
                        f"edits to {', '.join(elsewhere)}: render to see them",
                        severity=Severity.INFO,
                    )
                )
        return report

    def _denoiser_canary(self) -> Any:
        """The predicted noise against the base's on the recorded calls."""
        from wspx.lab import diffusion

        pipeline: Any = self.model
        if self._base_denoiser is None:
            with self.at_base():
                _, self._base_denoiser = diffusion.canary(pipeline, None)
        result, _ = diffusion.canary(pipeline, self._base_denoiser)
        return result

    def _record(self, ref: Any) -> PatchRecord:
        handle = ref.handle if isinstance(ref, PatchRef) else str(ref)
        key = handle.split(":")[0]
        for r in self.staged:
            if r.handle == key:
                return r
        return self.repo.get_patch(key)

    def _committed_state(self) -> TreeState:
        return TreeState.from_dict(self.repo.tree_of_oid(self.repo.head(self.session)))

    def _canary(self) -> tuple[torch.Tensor, torch.Tensor]:
        if self.text.tokenizer is not None:
            ids, mask = self.text.batch(CANARY_PROMPTS, self.device)
            return ids, mask
        gen = torch.Generator().manual_seed(1234)
        vocab = self.ir.vocab_size or 2
        unembed = self.ir.semantics.unembed
        if unembed in self.ir.params:  # a padded vocabulary has ids the head never scores
            vocab = min(vocab, int(self.ir.params[unembed].shape[0]))
        ids = torch.randint(0, vocab, (8, 16), generator=gen).to(self.device)
        mask = torch.ones_like(ids)
        self.io.prompts([None] * ids.shape[0], ids, mask)  # no tokenizer: not through Text
        return ids, mask

    def _smoke(self) -> SmokeMetrics:
        with self.io.using("check canary"):
            return self._smoke_metrics()

    def _smoke_metrics(self) -> SmokeMetrics:
        ids, mask = self._canary()
        if self._base_canary is None:
            with torch.no_grad(), self.at_base():
                logits = analysis.forward(self.model, self.ir, ids, mask)
                self._base_canary = {"logits": logits.cpu(), "ppl": perplexity(logits, ids, mask)}
        with torch.no_grad():
            logits = analysis.forward(self.model, self.ir, ids, mask)
        kl = token_kl(self._base_canary["logits"].to(logits.device), logits, mask)
        reasons: list[str] = []
        # the serving engine's own canary (vLLM): a push it did not take is reported here,
        # and generating on those weights is refused
        served = self.engine.served_check(self.text)
        if self.text.tokenizer is not None and (served is None or served.get("ok", True)):
            prompts, eos = CANARY_PROMPTS[:4], self.text.eos_id
            if "degenerate" not in self._base_canary:
                # a reasoning model can end a bare prompt at once: that is the base, not a fault
                with torch.no_grad(), self.at_base():
                    base = self.engine.generate(self.text, prompts, max_tokens=16)
                self._base_canary["degenerate"] = [
                    set(degenerate_reasons(o, eos=eos)) for o in base
                ]
            outs = self.engine.generate(self.text, prompts, max_tokens=16)
            for out, before in zip(outs, self._base_canary["degenerate"], strict=True):
                reasons.extend(
                    r
                    for r in degenerate_reasons(out, eos=eos)
                    if r not in before and r not in reasons
                )
        return SmokeMetrics(
            kl,
            self._base_canary["ppl"],
            perplexity(logits, ids, mask),
            reasons,
            self._image_kl(),
            served,
        )

    def _image_kl(self) -> float | None:
        """KL vs base on the image canary: the text canary never runs the vision tower."""
        if self.text.media is None:
            return None
        assert self._base_canary is not None
        if "image_inputs" not in self._base_canary:
            inputs = canary_inputs(self.text.media.processor, self.device)
            self._base_canary["image_inputs"] = inputs
            if inputs is not None:
                with torch.no_grad(), self.at_base():
                    self._base_canary["image_logits"] = self._image_logits(inputs).cpu()
        inputs = self._base_canary["image_inputs"]
        if inputs is None:
            return None
        with torch.no_grad():
            logits = self._image_logits(inputs)
        base = self._base_canary["image_logits"].to(logits.device)
        return token_kl(base, logits, inputs.get("attention_mask"))

    def _image_logits(self, inputs: dict[str, Any]) -> torch.Tensor:
        extra = {k: v for k, v in inputs.items() if k not in ("input_ids", "attention_mask")}
        ids = inputs["input_ids"]
        mask = inputs.get("attention_mask", torch.ones_like(ids))
        self.io.prompts([None] * ids.shape[0], ids, mask)  # rendered by the processor, not Text
        return analysis.forward(self.model, self.ir, ids, mask, extra)

    def _weights_label(self) -> str:
        """Which weights the open model is running on, for its trace."""
        state = self.tree.state
        if not state.tensors():
            return "base"
        key = self.tree_key(state)
        head = self.repo.head(self.session)
        if head and key == self.tree_key(TreeState.from_dict(self.repo.tree_of_oid(head))):
            return f"HEAD {short(head)}"
        return f"edited tree {key[:8]}" + (f" ({len(self.staged)} staged)" if self.staged else "")

    # ------------------------------------------------------------------ test

    def _suites(self) -> dict[str, Suite]:
        found = {name: factory() for name, factory in BUILTIN.items()}
        paths = [p for p in self.config.tests.paths if (self.workdir / p).exists()]
        for s in runner.discover(paths, root=self.workdir) if paths else []:
            found[s.name] = s
        return found

    def test(
        self,
        suite: str | None = None,
        *,
        vs: str | None = None,
        caller: str = "driver",
        size: str | int | None = None,
        samples: int | None = None,
        null: int = 0,
    ) -> ToolResult:
        """Run suites on the working tree; ``vs`` pairs each with another revision (``base``,
        ``parent``, a commit or branch). A benchmark runs at a ``size`` (small, subset, full
        or a number of items) with ``samples`` answers per item. ``null`` placebo edits give
        the score's noise band (``vs`` defaults to the parent then)."""
        suites = self._suites()
        names = [suite] if suite else [n for n in suites if n not in BUILTIN]
        if not names:
            names = ["canary"]
        missing = [n for n in names if n not in suites]
        if missing:
            raise WspxError(f"no suite {missing[0]!r}; available: {', '.join(sorted(suites))}")
        lines, data, settle = [], [], []
        for name in names:
            s = self._suite_for(suites[name], size, samples)
            current = self._run(s, self.tree.state)
            reference = ref_state = None
            label = vs
            if vs is None and null:
                ref_state, label = self._parent_state()
            elif vs is not None:
                ref_state = self._state_for(vs)
            if ref_state is not None:
                reference = self._run(s, ref_state)
            nulls = (
                self._null_band(s, ref_state, null)
                if null and ref_state is not None
                else NullRuns()
            )
            if s.heldout:
                self.heldout_queries += 1
            lines.append(runner.summary(current, vs=reference, vs_label=label, null=nulls.band))
            if nulls.note:
                lines.append(f"  {nulls.note}")
            data.append(runner.driver_view(current) if caller != "ui" else current.__dict__)
            settle.append(self._settle_entry(s, current, reference, label, nulls, "test"))
        self._save()
        out: dict[str, Any] = {"runs": data}
        if any(e["pending"] for e in settle):
            out["settle"] = settle
        return ToolResult("\n".join(lines), out)

    def compare(
        self,
        suite: str,
        *,
        a: str | None = None,
        b: str | None = None,
        size: str | int | None = None,
        samples: int | None = None,
        null: int = 0,
    ) -> ToolResult:
        """Paired per-item comparison of a suite on two weight states, as aggregates: the
        change with its bootstrap CI, items fixed and broken, the change per category, and the
        null band when one was run (``null`` placebo edits run it now). ``a`` defaults to the
        working tree, ``b`` to its parent (HEAD when patches are staged, else HEAD's parent)."""
        suites = self._suites()
        if suite not in suites:
            raise WspxError(f"no suite {suite!r}; available: {', '.join(sorted(suites))}")
        s = self._suite_for(suites[suite], size, samples)
        state_a = self.tree.state if a in (None, "", "working", "staged") else self._state_for(a)
        if b in (None, "", "parent"):
            state_b, label = self._parent_state()
        else:
            state_b, label = self._state_for(b), b
        run_a, run_b = self._run(s, state_a), self._run(s, state_b)
        nulls = (
            self._null_band(s, state_b, null) if null else NullRuns(self._cached_band(s, state_b))
        )
        if s.heldout:
            self.heldout_queries += 1
        self._save()
        out: dict[str, Any] = {}
        entry = self._settle_entry(s, run_a, run_b, label, nulls, "compare")
        if entry["pending"]:
            out["settle"] = [entry]
            return ToolResult(
                f"{suite}: {entry['pending']} check(s) are graded outside the lab; the control "
                "plane fills in the comparison",
                out,
            )
        agg = runner.compare(run_a, run_b, null=nulls.band)
        out["compare"] = agg
        text = runner.render_compare(agg, a or "working tree", label)
        return ToolResult(text + (f"\n  {nulls.note}" if nulls.note else ""), out)

    def _settle_entry(
        self,
        suite: Suite,
        current: runner.RunResult,
        reference: runner.RunResult | None,
        label: str | None,
        nulls: NullRuns,
        mode: str,
    ) -> dict[str, Any]:
        """What the control plane needs to grade a run's deferred checks and redo the answer:
        the runs, the band or the placebo runs to grade into one, and where a band is kept."""
        placebo_pending = sum(
            int(r["run"].get("pending") or 0) for r in (nulls.pending or {}).get("runs", [])
        )
        band = nulls.band
        return {
            "mode": mode,
            "suite": suite.name,
            "labels": suite.labels,
            "pending": current.pending + (reference.pending if reference else 0) + placebo_pending,
            "rel": self._run_rel(suite, current.tree),
            "run": current.__dict__,
            "vs": reference.__dict__ if reference is not None else None,
            "vs_rel": self._run_rel(suite, reference.tree) if reference is not None else None,
            "vs_label": label,
            "null": band.to_dict() if band is not None and band.finite else None,
            "null_runs": nulls.pending,
            "null_rel": self._null_rel(suite, reference.tree) if reference is not None else None,
        }

    def _suite_for(self, s: Suite, size: str | int | None, samples: int | None) -> Suite:
        """The suite as asked: a benchmark at another size or number of samples."""
        if size is None and samples is None:
            return s
        bench = runner.BENCHMARKS.get(s.benchmark) if s.benchmark else None
        if bench is None and s.benchmark:
            from wspx.testing.bench import installed

            bench = next((b for b in installed() if b.name == s.benchmark), None)
        if bench is None:
            raise WspxError(
                f"{s.name} is not a benchmark: size and samples apply to suites written as a "
                "wspx.testing.Benchmark"
            )
        made: Suite = bench.suite(size=size if size is not None else "full", samples=samples)
        return made

    def _state_for(self, rev: str) -> TreeState:
        if rev == "base":
            return TreeState()
        if rev == "parent":
            return self._parent_state()[0]
        return TreeState.from_dict(self.repo.tree_of_oid(self.repo.resolve(rev, self.session)))

    def _parent_state(self) -> tuple[TreeState, str]:
        """What the working tree is measured against: HEAD while patches are staged, else
        HEAD's parent (the base for the first commit)."""
        head = self.repo.head(self.session)
        if head is None:
            return TreeState(), "base"
        if self.staged or self.tree_key(self.tree.state) != self.tree_key(self._committed_state()):
            return self._committed_state(), "HEAD"
        try:
            parent = self.repo.resolve("HEAD~1", self.session)
        except WspxError:
            parent = None
        if parent is None:
            return TreeState(), "base"
        return TreeState.from_dict(self.repo.tree_of_oid(parent)), short(parent)

    # ------------------------------------------------------------------ null band

    def _null_rel(self, suite: Suite, key: str) -> str:
        return f"nulls/{key}/{suite.name}/{suite.hash}-{suite.seed}{self._engine_tag()}.json"

    def _engine_tag(self) -> str:
        """The engine's part of a kept run's or band's name: none for transformers, else the
        engine and the version of how prompts reach it (``Engine.render``)."""
        if self.engine.name == "hf":
            return ""
        render = getattr(self.engine, "render", "")
        return f"-{self.engine.name}" + (f"-{render}" if render else "")

    def _cached_band(self, suite: Suite, ref: TreeState) -> runner.NullBand | None:
        """The band kept for ``ref``; one that is not finite (kept before 0.3.2, from
        placebo runs graded outside the lab) is no band."""
        return runner.load_band(self.store.read_file(self._null_rel(suite, self.tree_key(ref))))

    def _null_band(self, suite: Suite, ref: TreeState, n: int) -> NullRuns:
        """``n`` placebo edits on ``ref``: random directions on the tensors the working tree
        changes (the final norm when it changes none), each scaled to the working tree's
        canary KL from ``ref``, and how far each moves the suite's score from ``ref``'s.

        When the suite's checks are graded outside the lab (external labels, a judge), the
        placebo runs go to the control plane, which grades them, builds the band and keeps
        it where this lab reads it."""
        n = int(n)
        if n < 1:
            raise WspxError("null takes the number of placebo edits, at least 1")
        key = self.tree_key(ref)
        cached = self._cached_band(suite, ref)
        if cached is not None and len(cached.deltas) >= n:
            return NullRuns(cached)
        self._band_possible(suite)
        current = self.tree.state
        tensors = sorted(
            t
            for t in current.tensors() | ref.tensors()
            if _tree_entry(current.to_dict(), t) != _tree_entry(ref.to_dict(), t)
        ) or list(self.ir.semantics.final_norm[:1])
        if not tensors:
            raise WspxError("a null band needs tensors to place edits on: stage an edit first")
        reference = self._run(suite, ref)
        if not reference.pending and not any(
            math.isfinite(float(c["score"])) for c in reference.checks
        ):
            raise WspxError(
                f"null: {suite.name} gave no scores at the reference, so placebo edits have "
                "nothing to move; no null band"
            )
        target = max(self._canary_kl(ref, current), 1e-4)
        deltas: list[float] = list(cached.deltas) if cached is not None else []
        states = self._placebo_states(suite, key, ref, tensors, target, range(len(deltas), n))
        placebos = [self._run(suite, state) for state in states]
        if reference.pending or any(p.pending for p in placebos):
            return NullRuns(
                pending={
                    "reference": key,
                    "kl": target,
                    "tensors": tensors,
                    "deltas": deltas,
                    "rel": self._null_rel(suite, key),
                    "runs": [
                        {"run": p.__dict__, "rel": self._run_rel(suite, p.tree)} for p in placebos
                    ],
                }
            )
        deltas += [float(runner.paired(p, reference).mean_delta) for p in placebos]
        band = runner.NullBand(suite.name, key, deltas, target, tensors)
        if not band.finite:
            return NullRuns(note="no null band: the placebo runs gave no scores to pair")
        self.store.write_file(
            self._null_rel(suite, key), json.dumps(band.to_dict(), sort_keys=True).encode()
        )
        return NullRuns(band)

    def _band_possible(self, suite: Suite) -> None:
        """Refuse a null band that could not be graded, before any placebo runs: the
        control plane says which suites it holds labels for."""
        held = self.context.get("labelled")
        if suite.labels == "external" and held is not None and suite.name not in held:
            raise WspxError(
                f"null: the control plane holds no labels for {suite.name}, so placebo runs "
                f"could not be graded; `wspx evals labels set {suite.name} <labels.jsonl>` first"
            )

    def _placebo_states(
        self,
        suite: Suite,
        key: str,
        ref: TreeState,
        tensors: list[str],
        kl: float,
        seeds: range,
    ) -> list[TreeState]:
        """The placebo edits for ``seeds``, kept beside the band: the KL search is not
        bit-for-bit repeatable, and the same edits again are the same runs (cached by their
        tree), so a retry after grading failed does not run them again."""
        rel = self._null_rel(suite, key).removesuffix(".json") + ".placebos.json"
        raw = self.store.read_file(rel)
        kept: dict[str, Any] = json.loads(raw) if raw else {}
        same = kept.get("tensors") == tensors and 0.7 <= float(kept.get("kl") or 0) / kl <= 1.4
        states: dict[str, Any] = dict(kept.get("states") or {}) if same else {}
        out = []
        for i in seeds:
            if str(i) in states:
                out.append(TreeState.from_dict(states[str(i)]))
                continue
            state = self._placebo_state(ref, tensors, kl, seed=1000 + i)
            states[str(i)] = state.to_dict()
            out.append(state)
        if states != (kept.get("states") if same else None):
            body = {"tensors": tensors, "kl": kl if not same else kept["kl"], "states": states}
            self.store.write_file(rel, json.dumps(body, sort_keys=True).encode())
        return out

    def _canary_logits(self, state: TreeState) -> Any:
        """The canary's logits; a diffusion model's denoiser predictions on its recorded
        calls instead."""
        if self.pipe is not None:
            from wspx.lab import diffusion

            pipeline: Any = self.model
            with self.at_state(state):
                return diffusion.canary(pipeline, None)[1]
        ids, mask = self._canary()
        with torch.no_grad(), self.at_state(state):
            return analysis.forward(self.model, self.ir, ids, mask).cpu()

    def _canary_kl(self, a: TreeState, b: TreeState, *, a_logits: Any = None) -> float:
        """How far ``b`` is from ``a`` on the canary: token KL, or on a diffusion model the
        relative error of the denoisers' predictions (which grows with the change itself,
        not its square)."""
        la = a_logits if a_logits is not None else self._canary_logits(a)
        lb = self._canary_logits(b)
        if self.pipe is not None:
            num = sum(float((lb[k] - la[k]).norm()) ** 2 for k in la)
            den = sum(float(la[k].norm()) ** 2 for k in la)
            return (num / den) ** 0.5 if den else 0.0
        _, mask = self._canary()
        return token_kl(la, lb, mask.cpu())

    def _placebo_state(
        self, ref: TreeState, tensors: list[str], kl: float, *, seed: int
    ) -> TreeState:
        """``ref`` plus a placebo edit whose canary KL from ``ref`` is about ``kl``."""
        rel = 1e-3
        state = ref
        ref_logits = self._canary_logits(ref)  # once: each pass streams the whole model
        for _ in range(4):
            deltas = self._placebo_deltas(ref, tensors, rel, seed)
            for d in deltas:
                self.store.objects.put(d.to_bytes())
            state = ref.with_deltas(deltas, "merged")
            got = self._canary_kl(ref, state, a_logits=ref_logits)
            if got <= 0 or not math.isfinite(got):
                rel *= 10
                continue
            if 0.7 * kl <= got <= 1.4 * kl:
                break
            # the canary KL grows as the square of the change; a denoiser's error, linearly
            rel *= kl / got if self.pipe is not None else math.sqrt(kl / got)
        return state

    def _placebo_deltas(
        self, ref: TreeState, tensors: list[str], rel: float, seed: int
    ) -> list[TensorDelta]:
        from wspx.lab.ops.builtin import placebo_delta

        out = []
        with self.at_state(ref):
            for i, name in enumerate(tensors):
                live = self.tree.params[name].detach().float()
                out.append(placebo_delta(self._ctx(), name, live, rel=rel, seed=seed * 7919 + i))
        return out

    def _run_rel(self, suite: Suite, key: str) -> str:
        """Where a suite's run on the weights ``key`` is kept: one file per engine, since
        vLLM and transformers do not answer token for token alike, and per version of how
        prompts reach it (seen live: 0.3.3 fixed how image prompts reach vLLM, and reused the
        runs scored before the fix)."""
        return f"runs/{key}/{suite.name}/{suite.hash}-{suite.seed}{self._engine_tag()}.json"

    def _run(self, suite: Suite, state: TreeState) -> runner.RunResult:
        key = self.tree_key(state)
        rel = self._run_rel(suite, key)
        raw = self.store.read_file(rel)
        if raw is not None:
            cached = runner.RunResult.from_json(raw)
            if self._data_unchanged(cached):
                cached.cached = True
                return cached
        split = "heldout" if suite.heldout else "blind" if suite.blind else None
        working = state == self.tree.state
        with self.at_state(state), self.io.using(f"suite {suite.name}", split):
            model = SuiteModel(
                self.model,
                self.ir,
                self.text.unrestricted(),
                self.at_base,
                engine=self.engine,
                completer=self.complete,
                renderer=self._suite_render if self.pipe is not None else None,
                drift=self._suite_drift if self.pipe is not None else None,
                drift_limit=self.config.check.max_denoiser_rel,
            )
            result = runner.run_suite(suite, model, key)
            result.engine = self.engine.provenance()
            result.session = self.session
            result.head = self.repo.head(self.session) or ""
            result.staged = len(self.staged) if working else 0
        self.store.write_file(rel, result.to_json())
        return result

    def _suite_drift(self) -> dict[str, float]:
        canary = self._denoiser_canary()
        return {k: v if canary.finite else math.inf for k, v in canary.per_denoiser.items()}

    def _suite_render(self, prompt: str, **kwargs: Any) -> dict[str, Any]:
        record, _ = self._render_record(prompt, suite=True, **kwargs)
        return record

    def _data_unchanged(self, run: runner.RunResult) -> bool:
        for file, digest in run.data_hashes.items():
            p = Path(file)
            if not p.exists() or hashlib.sha256(p.read_bytes()).hexdigest()[:16] != digest:
                return False
        return True

    # ------------------------------------------------------------------ vcs

    def status(self) -> ToolResult:
        head = self.repo.head(self.session)
        branch = self.repo.current_branch(self.session) or "(detached)"
        lines = [f"on {branch} at {short(head) if head else '(base)'}"]
        if self.renderer is not None:
            lines.append(f"engine: {self.renderer.describe()}")
            lines += [f"  ! {n}" for n in self.engine.notes]
        elif self.engine.name != "hf":
            lines.append(self.engine.describe())  # type: ignore[attr-defined]
            lines += [f"  ! {n}" for n in self.engine.notes]
        elif self.engine.notes:  # why vLLM does not serve this lab
            lines += [f"engine: transformers ({n})" for n in self.engine.notes]
        if not self.staged:
            lines.append("nothing staged")
        for r in self.staged:
            lines.append(
                f"  staged {r.handle} {r.op} → {', '.join(_display(self.ir, t) for t in r.tensors)}"
                f" [{r.precision}]"
            )
        return ToolResult(
            "\n".join(lines), {"staged": [r.handle for r in self.staged], "head": head}
        )

    def commit(self, message: str, *, force: bool = False) -> ToolResult:
        if not self.staged:
            raise VCSError("nothing to commit; stage an edit first")
        report = self.check(level="smoke")
        if not report.ok and not force:
            raise CheckFailed(report.errors)
        branch = self.repo.current_branch(self.session)
        if (
            branch in self.config.policy.protected_branches
            and self.context.get("caller") == "driver"
        ):
            raise VCSError(
                f"{branch} is protected; commit on a session branch and merge with approval"
            )
        checks = self.store.objects.put_json(report.model_dump(mode="json"))
        state = self.tree.state
        hashes = {name: self.tree.hash(name) for name in sorted(state.tensors())}
        evals = [
            f"run:{rel.split('/')[-2]}@{self.tree_key()}"
            for rel in self.store.glob(f"runs/{self.tree_key()}", "*/*.json")
        ]
        author = {
            "session": self.session,
            **{k: v for k, v in self.context.items() if k in ("driver", "calls")},
        }
        commit = self.repo.commit(
            self.session,
            tree=state.to_dict(),
            patches=[r.oid for r in self.staged],
            result_hashes=hashes,
            message=message,
            author=author,
            checks=checks,
            evals=sorted(set(evals)),
            forced=force and not report.ok,
        )
        touched = sorted({t for r in self.staged for t in r.tensors})
        self.staged = []
        if self.index is not None:
            self.index = build_index(self.ir, self.params, names=touched, existing=self.index)
        self._save()
        warn = f" ({len(report.warnings)} warning(s))" if report.warnings else ""
        return ToolResult(
            f"committed {commit.short} on {branch or '(detached)'}: {commit.message}{warn}",
            {"commit": commit.oid, "touched": touched},
        )

    def log(self, rev: str = "HEAD", n: int = 20) -> ToolResult:
        start = self.repo.resolve(rev, self.session)
        rows = self.repo.log(start, n)
        lines = [
            f"{c.short} {time.strftime('%Y-%m-%d %H:%M', time.localtime(c.time))} "
            f"{'[needs-review] ' if c.status != 'ok' else ''}{c.message.splitlines()[0]}"
            # seen live: a merge read as one more linear commit
            + (
                f" (merge of {', '.join(short(p) for p in c.parents)})"
                if len(c.parents) > 1
                else ""
            )
            for c in rows
        ]
        return ToolResult("\n".join(lines) or "(no commits)", {"commits": [c.oid for c in rows]})

    def discard(self) -> ToolResult:
        """Drop every staged patch: the working tree goes back to HEAD, on the same branch."""
        if not self.staged:
            return ToolResult("nothing staged", {"discarded": []})
        dropped = [r.handle for r in self.staged]
        oid = self.repo.head(self.session)
        self.tree.checkout(TreeState.from_dict(self.repo.tree_of_oid(oid)))
        if oid:
            self._verify(self.repo.get_commit(oid))
        self.staged = []
        self._save()
        return ToolResult(
            f"discarded {len(dropped)} staged patch(es): {', '.join(dropped)} · the working "
            f"tree is HEAD ({short(oid) if oid else 'base'}) again · hashes verified",
            {"discarded": dropped, "head": oid},
        )

    def checkout(self, rev: str, *, force: bool = False) -> ToolResult:
        if self.staged and not force:
            raise VCSError(
                f"{len(self.staged)} staged patch(es) would be lost; commit them, drop them "
                "with `vcs discard`, or use force"
            )
        branch = (
            rev if rev in self.repo.branches() or self.store.refs.exists(f"heads/{rev}") else None
        )
        oid = self.repo.resolve(rev, self.session)
        tree = TreeState.from_dict(self.repo.tree_of_oid(oid))
        started = time.perf_counter()
        self.tree.checkout(tree)
        if oid:
            self._verify(self.repo.get_commit(oid))
        detached = False
        if branch:
            self.repo.switch(self.session, branch)
        elif rev.strip() != "HEAD":
            # A commit or base: HEAD moves there too, detached. Seen live: `checkout base` left
            # HEAD on the branch tip, so the next commit recorded the base tree on top of it and
            # silently dropped the tip's edits.
            self.repo.detach(self.session, oid or "")
            detached = True
        self.staged = []
        self._save()
        ms = (time.perf_counter() - started) * 1000
        where = branch or (short(oid) if oid else "base")
        note = (
            "\nHEAD is detached here: commits start a new line from it; `vcs branch` names one"
            if detached
            else ""
        )
        return ToolResult(
            f"checked out {where} · {len(tree.tensors())} patched tensor(s) · "
            f"hashes verified · {ms:.0f} ms{note}",
            {"head": oid},
        )

    def branch(
        self,
        name: str | None = None,
        *,
        at: str = "HEAD",
        switch: bool = True,
        delete: bool = False,
    ) -> ToolResult:
        if delete:
            return self._delete_branch(name)
        if name is None:
            current = self.repo.current_branch(self.session)
            known = dict(self.repo.branches())
            if current and current not in known:  # an unborn branch: no commits yet
                known[current] = ""
            lines = [
                f"{'*' if b == current else ' '} {b} {short(o) if o else '(base, no commits)'}"
                for b, o in sorted(known.items())
            ]
            return ToolResult(
                "\n".join(lines) or "(no branches)", {"branches": self.repo.branches()}
            )
        oid = self.repo.resolve(at, self.session)
        moved = switch and oid != self.repo.head(self.session)
        if moved and self.staged:
            raise VCSError(
                f"{len(self.staged)} staged patch(es) would be lost starting {name} at {at}; "
                "commit them or drop them with `vcs discard` first"
            )
        self.repo.create_branch(name, oid)
        if moved:  # the weights follow, or the next commit records the old tree on top of it
            self.tree.checkout(TreeState.from_dict(self.repo.tree_of_oid(oid)))
            if oid:
                self._verify(self.repo.get_commit(oid))
            self._save()
        if switch:
            self.repo.switch(self.session, name)
        # the commit, not the word: "at HEAD" hid where HEAD was
        return ToolResult(
            f"branch {name} at {short(oid) if oid else 'base'}" + (" (switched)" if switch else ""),
            {"head": oid},
        )

    def _delete_branch(self, name: str | None) -> ToolResult:
        """Delete a branch name. Its commits stay in the store, reachable by id; a branch
        some session has checked out, or a protected one, is refused."""
        if not name:
            raise VCSError("branch delete needs the branch's name")
        ref = f"heads/{name}"
        if not self.store.refs.exists(ref):
            raise VCSError(f"no branch {name!r}")
        oid = self.store.refs.read(ref)
        if oid and name not in self.repo.branches():
            raise VCSError(f"{name} is a branch of another model; delete it from a session on it")
        if name in self.config.policy.protected_branches:
            raise VCSError(f"{name} is protected; it cannot be deleted")
        if self.repo.current_branch(self.session) == name:
            raise VCSError(
                f"{name} is checked out here; check out another branch or a commit first"
            )
        for head in self.store.refs.list("sessions/"):
            if head.endswith("/HEAD") and self.store.refs.symbolic_target(head) == ref:
                raise VCSError(
                    f"{name} is checked out by session {head.split('/')[1]}; it can be deleted "
                    "once that session moves off it"
                )
        self.repo.delete_branch(name)
        return ToolResult(
            f"deleted branch {name} (it was at {short(oid) if oid else 'base'}); its commits "
            "stay in the store, by id",
            {"deleted": name, "head": oid},
        )

    def revert(self, rev: str = "HEAD") -> ToolResult:
        if self.staged:
            raise VCSError(
                "revert undoes a commit; staged patches are not committed yet: drop them with "
                "`vcs discard`, or commit them first"
            )
        oid = self.repo.resolve(rev, self.session)
        tree = self.repo.revert_tree(self.session, rev)
        state = TreeState.from_dict(tree)
        self.tree.checkout(state)
        hashes = {name: self.tree.hash(name) for name in sorted(state.tensors())}
        target = self.repo.get_commit(oid) if oid else None
        commit = self.repo.commit(
            self.session,
            tree=tree,
            patches=[],
            result_hashes=hashes,
            message=f'Revert "{target.message.splitlines()[0] if target else rev}"',
            author={"session": self.session},
        )
        restored = [
            n
            for n in self.ir.params
            if n not in state.tensors() and (target is not None and n in target.result_hashes)
        ]
        exact = all(self.tree.hash(n) == self.base_hash(n) for n in restored)
        return ToolResult(
            f"reverted {short(oid) if oid else rev} as {commit.short}"
            + (
                f" · {len(restored)} tensor(s) back to base, hashes match"
                if restored and exact
                else ""
            ),
            {"commit": commit.oid},
        )

    def diff(self, a: str = "HEAD", b: str | None = None) -> ToolResult:
        sa = self._state_of(a)
        sb = self.tree.state if b is None else self._state_of(b)
        names = sorted(
            t
            for t in sa.tensors() | sb.tensors()
            if sa.merged.get(t) != sb.merged.get(t)
            or sa.adapter.get(t) != sb.adapter.get(t)
            or (t in sa.promote) != (t in sb.promote)
        )
        rows: list[dict[str, Any]] = []
        cancelled: list[str] = []
        for name in names:
            wa, wb = self._effective(name, sa), self._effective(name, sb)
            delta = wb - wa
            nz = delta != 0
            if not bool(nz.any()):
                cancelled.append(name)
                continue
            rank, rank_text = _delta_rank(delta, nz, self.device)
            hunks = _hunks(self.ir.key_of(name), wa, wb, nz)
            rows.append(
                {
                    "tensor": name,
                    "address": _display(self.ir, name),
                    "hunks": hunks,
                    "precision": "adapter"
                    if sa.adapter.get(name) != sb.adapter.get(name)
                    and sa.merged.get(name) == sb.merged.get(name)
                    else "merged",
                    "norm": float(delta.norm()),
                    "rel": float(delta.norm() / wa.norm().clamp_min(1e-30)),
                    "rank": rank,
                    "rank_text": rank_text,
                    "touched": int(nz.sum()),
                    "slices": _where(nz, hunks),
                }
            )
        blocks = {
            r.block for row in rows for r in self.ir.roles_of(row["tensor"]) if r.block is not None
        }
        lines = [
            f"weight diff {a}..{b or 'working tree'}: {len(rows)} tensor(s) differ"
            + (f" across {len(blocks)} block(s)" if blocks else "")
        ]
        lines.extend(
            f"  {r['address']:<24} ‖Δ‖ {r['norm']:.3g} ({r['rel']:.2%}) rank {r['rank_text']} · "
            f"{r['touched']} elements in {r['slices']}"
            + (" [adapter]" if r["precision"] == "adapter" else "")
            for r in rows
        )
        if cancelled:
            lines.append(
                f"  patched but no net change: {', '.join(_display(self.ir, n) for n in cancelled)}"
            )
        if rows:
            # Seen live: scaling a whole expert showed 2,654,188 of its 2,654,208 elements.
            lines.append(
                "  elements = values that changed; an edit can leave some of its target as it "
                "was (a zero stays zero under scale)"
            )
        behaviour = self._behaviour_diff(sa, sb)
        lines.extend(behaviour)
        return ToolResult(
            "\n".join(lines), {"tensors": rows, "cancelled": cancelled, "behaviour": behaviour}
        )

    def _effective(self, name: str, state: TreeState) -> torch.Tensor:
        """What ``name`` computes with under ``state``, in float32, adapter patches included:
        merged edits rounded to the stored dtype, as the model holds them (a bf16 tensor
        restored to its base is the base again, though its unrounded sum is off by an ulp)."""
        weight = self.tree.materialize_state(name, state).float()
        side = [self.tree.delta(o) for o in state.adapter.get(name, ())]
        return materialize(weight, side, dtype=torch.float32) if side else weight

    def _state_of(self, rev: str) -> TreeState:
        if rev == "base":
            return TreeState()
        return TreeState.from_dict(self.repo.tree_of_oid(self.repo.resolve(rev, self.session)))

    def _behaviour_diff(self, sa: TreeState, sb: TreeState) -> list[str]:
        """Cached runs of this project's current suites at both trees, paired.

        Only the suites as they are now (name, content hash and seed), so an older version
        of a suite, or another project's suite, never shows. Held-out and blind suites are
        left out: their scores reach the driver only through ``test``, which counts them.
        """
        ka, kb = self.tree_key(sa), self.tree_key(sb)
        try:
            suites = self._suites()
        except Exception as exc:  # a broken test file must not break diff
            return [f"  (behaviour not compared: the test files did not load: {exc})"]
        out, withheld = [], 0
        for suite in suites.values():
            # the engine's own runs (vLLM's are kept apart from transformers'): seen live,
            # vcs diff on a vLLM lab never found a run to compare
            raw_a = self.store.read_file(self._run_rel(suite, ka))
            raw_b = self.store.read_file(self._run_rel(suite, kb))
            if raw_a is None or raw_b is None:
                continue
            ra, rb = runner.RunResult.from_json(raw_a), runner.RunResult.from_json(raw_b)
            if not (self._data_unchanged(ra) and self._data_unchanged(rb)):
                continue
            if suite.heldout or ra.aggregate_only or rb.aggregate_only:
                withheld += 1
                continue
            p = runner.paired(rb, ra)
            out.append(
                f"  behaviour {rb.suite}: {ra.pass_rate:.1%} → {rb.pass_rate:.1%} "
                f"(Δ {p.mean_delta:+.3f}, {p.flips_up} fixed, {p.flips_down} broken)"
            )
        if withheld:
            out.append(f"  ({withheld} held-out or blind suite(s) not shown; `test` reports them)")
        return out

    def blame(self, address: str) -> ToolResult:
        lines = []
        for t in self.resolve(address):
            boxes = [
                set(range(*s.indices(n)))
                if isinstance(s, slice)
                else ({s} if isinstance(s, int) else set(s))
                for s, n in zip(
                    normalize_index(t.index, len(self.ir.params[t.param].shape)),
                    self.ir.params[t.param].shape,
                    strict=True,
                )
            ]

            def touches(entry: dict[str, Any], boxes: list[set[int]] = boxes) -> bool:
                dims, _flat = merge._selection(self._load_delta(entry["blob"]))
                if dims is None:
                    return True
                return all(a & b for a, b in zip(dims, boxes, strict=True))

            # Seen live: blame listed only commits with patches, so after a revert it still
            # credited the reverted commit, and merges never showed. A commit that changed the
            # tensor's tree entry without a patch on it (a revert, a merge) is listed too.
            head = self.repo.head(self.session)
            found = []
            for c in self.repo.walk(head):
                record_hit = any(
                    any(
                        d["tensor"] == t.param and touches(d) for d in self.repo.get_patch(p).deltas
                    )
                    for p in c.patches
                )
                if record_hit:
                    found.append((c, ""))
                    continue
                if c.patches:
                    continue
                mine = _tree_entry(self.repo.tree_of_oid(c.oid), t.param)
                parent = _tree_entry(
                    self.repo.tree_of_oid(c.parents[0] if c.parents else None), t.param
                )
                if mine != parent:
                    found.append((c, " (merge)" if c.merge else " (revert)"))
            if found and _tree_entry(self.repo.tree_of_oid(head), t.param) == ((), (), False):
                lines.append(f"{t.address}: unedited at HEAD (back to base); its history:")
            for c, kind in found:
                lines.append(f"{c.short} {t.address}{kind}: {c.message.splitlines()[0]}")
        return ToolResult("\n".join(lines) or f"no commit touched {address}", {"lines": lines})

    def bisect(self, suite: str, *, good: str = "base", bad: str = "HEAD") -> ToolResult:
        suites = self._suites()
        if suite not in suites:
            raise WspxError(f"no suite {suite!r}")
        s = suites[suite]
        bad_oid = self.repo.resolve(bad, self.session)
        good_oid = None if good == "base" else self.repo.resolve(good, self.session)
        chain = []
        for c in self.repo.walk(bad_oid, first_parent=True):
            if c.oid == good_oid:
                break
            chain.append(c)
        chain.reverse()
        if not chain:
            raise VCSError("no commits between good and bad")
        threshold = self._run(s, self._state_of(good)).pass_rate
        lo, hi = 0, len(chain) - 1
        steps = 0
        if self._run(s, self._state_of(chain[hi].oid)).pass_rate >= threshold:
            return ToolResult(
                f"{suite} does not regress between {good} and {bad} (pass rate ≥ {threshold:.1%})"
            )
        while lo < hi:
            mid = (lo + hi) // 2
            steps += 1
            if self._run(s, self._state_of(chain[mid].oid)).pass_rate < threshold:
                hi = mid
            else:
                lo = mid + 1
        first = chain[lo]
        return ToolResult(
            f"first bad commit: {first.short} {first.message.splitlines()[0]} "
            f"({steps} step(s); {suite} below {threshold:.1%})",
            {"commit": first.oid},
        )

    def merge(
        self, branch: str, *, strategies: dict[str, str] | None = None, message: str | None = None
    ) -> ToolResult:
        if self.staged:
            raise VCSError("commit staged patches before merging")
        ours = self.repo.head(self.session)
        theirs = self.repo.resolve(branch, self.session)
        if theirs is None:
            raise VCSError(f"{branch} has no commits")
        if self.repo.is_ancestor(theirs, ours):
            return ToolResult(f"already up to date with {branch}")
        here = self.repo.current_branch(self.session)
        if (
            self.repo.is_ancestor(ours, theirs)
            and here not in self.config.policy.protected_branches
        ):
            # nothing changed on this side: take their commit as it is, like git's fast-forward
            # (a protected branch still gets a merge commit, which runs the interference check)
            self.tree.checkout(TreeState.from_dict(self.repo.tree_of_oid(theirs)))
            self._verify(self.repo.get_commit(theirs))
            self.repo.fast_forward(self.session, theirs)
            self._save()
            return ToolResult(
                f"fast-forwarded {here or 'HEAD'} to {branch} ({short(theirs)}): nothing "
                "changed on this side, so no merge commit is needed"
                + ("; the strategies were not used" if strategies else ""),
                {"commit": theirs, "fast_forward": True},
            )
        base = self.repo.merge_base(ours, theirs)
        mine = self.repo.introduced(base, ours, sections=("merged",))
        other = self.repo.introduced(base, theirs, sections=("merged",))
        tree = self.repo.tree_of_oid(ours)
        base_tree, their_tree = self.repo.tree_of_oid(base), self.repo.tree_of_oid(theirs)
        merged = {k: list(v) for k, v in tree.get("merged", {}).items()}
        for tensor, blobs in base_tree.get("merged", {}).items():  # what theirs reverted stays out
            gone = set(blobs) - set(their_tree.get("merged", {}).get(tensor, []))
            if gone and tensor in merged:
                merged[tensor] = [b for b in merged[tensor] if b not in gone]
        both = _changed(base_tree, tree) & _changed(base_tree, their_tree)
        requested = self._strategy_map(strategies or {})
        report: list[dict[str, Any]] = []
        unresolved = []
        acts = self._canary_inputs(list(set(mine) & set(other)))
        for tensor, blobs in other.items():
            if tensor not in mine:
                merged[tensor] = sorted({*merged.get(tensor, []), *blobs})
                continue
            a = [self._load_delta(o) for o in mine[tensor]]
            b = [self._load_delta(o) for o in blobs]
            role = self.ir.primary_role(tensor)
            ov = merge.overlap(
                tensor,
                a,
                b,
                out_dim=(role.out_dim if role and role.out_dim is not None else 0),
                in_dim=(role.in_dim if role and role.in_dim is not None else 1),
                acts=acts.get(tensor),
            )
            choice = merge.choose(ov, requested.get(tensor))
            ov.strategy = choice
            report.append(ov.to_dict())
            if choice == "needs-strategy":
                unresolved.append(tensor)
                continue
            merged[tensor] = self._apply_strategy(
                choice, tensor, merged.get(tensor, []), a, b, theirs
            )
        if unresolved:
            table = "\n".join(
                f"  {_display(self.ir, r['tensor'])}: slice {r['slice']:.2f}, out-space "
                f"{r['out_space']:.2f}, in-space {r['in_space']:.2f}"
                for r in report
                if r["tensor"] in unresolved
            )
            return ToolResult(
                f"merge needs a strategy for {len(unresolved)} tensor(s):\n{table}\n"
                f'fix: pass strategies, e.g. {{"{_display(self.ir, unresolved[0])}": "orthogonalize"}}'
                f" (sum, rebase, orthogonalize, ties, pick:ours, pick:theirs)",
                {"conflicts": report},
                ok=False,
            )
        promote = _merge_sets(
            {"": base_tree.get("promote", [])},
            {"": tree.get("promote", [])},
            {"": their_tree.get("promote", [])},
        )
        new_tree = {
            "merged": {k: v for k, v in merged.items() if v},
            "adapter": _merge_sets(
                base_tree.get("adapter", {}), tree.get("adapter", {}), their_tree.get("adapter", {})
            ),
            "promote": promote.get("", []),
        }
        state = TreeState.from_dict(new_tree)
        kl_ours = kl_theirs = None
        if self.ir.is_lm:
            # Seen live: the open model's trace showed these three runs as one, labelled with
            # this side's weights. Record each on the weights it ran on.
            active, self.io.active = self.io.active, False
            try:
                ids, mask = self._canary()
            finally:
                self.io.active = active
            runs = (
                ("merge: the merged tree", self.at_state(state)),
                (f"merge: {branch}", self.at_state(self._state_of(theirs))),
                ("merge: this side", contextlib.nullcontext()),
            )
            logits = []
            with torch.no_grad():
                for purpose, weights in runs:
                    with weights, self.io.using(purpose):
                        self.io.prompts([None] * ids.shape[0], ids, mask)
                        logits.append(analysis.forward(self.model, self.ir, ids, mask))
            m, t, o = logits
            kl_ours, kl_theirs = token_kl(o, m, mask), token_kl(t, m, mask)
        self.tree.checkout(state)
        suites_failed = self._rerun_recorded(ours, theirs)
        limit = self.config.check.max_canary_kl
        failed = bool(suites_failed) or any(
            k is not None and k > limit for k in (kl_ours, kl_theirs)
        )
        hashes = {n: self.tree.hash(n) for n in sorted(state.tensors())}
        branch_now = self.repo.current_branch(self.session)
        status = "needs-review" if failed else "ok"
        review = [
            f"it differs from {who} by KL {kl:.3f} (limit {limit})"
            for who, kl in ((branch_now or "ours", kl_ours), (branch, kl_theirs))
            if kl is not None and kl > limit
        ]
        if suites_failed:
            review.append(f"suites scored below both sides: {', '.join(suites_failed)}")
        info = {
            "from": theirs,
            "base": base,
            "conflicts": report,
            "kl_vs_ours": kl_ours,
            "kl_vs_theirs": kl_theirs,
            "suites_failed": suites_failed,
            "review": review,
        }
        if failed and branch_now in self.config.policy.protected_branches:
            self.tree.checkout(self._state_of(ours) if ours else TreeState())
            return ToolResult(
                f"merge into protected {branch_now} needs review: {'; '.join(review)}; "
                "nothing changed",
                {"merge": info},
                ok=False,
            )
        commit = self.repo.commit(
            self.session,
            tree=new_tree,
            patches=[],
            result_hashes=hashes,
            message=message or f"Merge {branch} into {branch_now or 'HEAD'}",
            author={"session": self.session},
            extra_parents=[theirs],
            merge=info,
            status=status,
        )
        self._save()
        kl_text = (
            f"KL vs ours {kl_ours:.3f}, vs theirs {kl_theirs:.3f}"
            if kl_ours is not None
            else "no canary"
        )
        strategies_used = ", ".join(
            f"{_display(self.ir, r['tensor'])}: {r['strategy']}" for r in report
        )
        # Seen live: a strategy for a tensor only one side changed was dropped without a word.
        resolved = {r["tensor"] for r in report}
        unused = sorted(t for t in requested if t not in resolved)

        def why(tensor: str) -> str:
            if tensor in other:
                return f"only {branch} changed it"
            if tensor in mine:
                return "only this side changed it"
            return "neither side changed it"

        unused_text = "".join(
            f"\nstrategy for {_display(self.ir, t)} not used: {why(t)}, so there was nothing "
            "to combine"
            for t in unused[:4]
        ) + (f"\n… and {len(unused) - 4} more" if len(unused) > 4 else "")
        return ToolResult(
            f"merged {branch} as {commit.short} [{status}] · {len(both)} tensor(s) changed on "
            f"both sides"
            + (
                f" ({strategies_used})"
                if strategies_used
                else " (neither side added patches the other also added, so no strategy was needed)"
                if both
                else ""
            )
            + f" · {kl_text}"
            + unused_text
            + (f"\nneeds review: {'; '.join(review)}" if review else ""),
            {"commit": commit.oid, "merge": info},
        )

    def _strategy_map(self, strategies: dict[str, str]) -> dict[str, str]:
        out = {}
        for key, value in strategies.items():
            params = [key] if key in self.ir.params else [t.param for t in self.resolve(key)]
            out.update(dict.fromkeys(params, value))
        return out

    def _apply_strategy(
        self,
        choice: str,
        tensor: str,
        current: list[str],
        ours: list[TensorDelta],
        theirs: list[TensorDelta],
        theirs_head: str,
    ) -> list[str]:
        mine = {d.oid for d in ours}
        keep = [o for o in current if o not in mine]
        if choice == "sum":
            return sorted({*current, *(d.oid for d in theirs)})
        if choice == "pick:ours":
            return current
        if choice == "pick:theirs":
            return sorted({*keep, *(d.oid for d in theirs)})
        if choice == "orthogonalize":
            new = op_registry.get("orthogonalize")(self._ctx(), theirs, against=ours)
        elif choice == "ties":
            new = [merge.ties(ours, theirs)]
            current = keep
        elif choice == "rebase":
            new = self._replay(theirs_head, tensor)
        else:  # pragma: no cover - choose() validates
            raise VCSError(f"unknown strategy {choice}")
        oids = [self.store.objects.put(d.to_bytes()) for d in new]
        return sorted({*current, *oids})

    def _replay(self, head: str, tensor: str) -> list[TensorDelta]:
        """Re-run the other branch's ops for ``tensor`` against the current weights."""
        out: list[TensorDelta] = []
        base = self.repo.merge_base(self.repo.head(self.session), head)
        for commit in reversed(list(self.repo.walk(head))):
            if base and self.repo.is_ancestor(commit.oid, base):
                continue
            for pid in commit.patches:
                record = self.repo.get_patch(pid)
                if tensor not in record.tensors:
                    continue
                args = self._unrecord(record.args)
                deltas = op_registry.get(record.op)(self._ctx(), **args)
                out.extend(d for d in deltas if d.tensor == tensor)
        if not out:
            raise VCSError(f"rebase: no replayable ops touch {tensor}")
        return out

    def _unrecord(self, args: dict[str, Any]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for k, v in args.items():
            if isinstance(v, dict) and "tensor" in v:
                out[k] = st_load(self.store.objects.get(v["tensor"]))["v"]
            elif isinstance(v, dict) and "address" in v:
                out[k] = v["address"]
            elif isinstance(v, list) and v and isinstance(v[0], dict) and "address" in v[0]:
                out[k] = [x["address"] for x in v]
            else:
                out[k] = v
        return out

    def _canary_inputs(self, tensors: list[str]) -> dict[str, torch.Tensor]:
        """Recorded inputs of each 2-D weight's module on the canary (for activation overlap)."""
        wanted = [
            t for t in tensors if len(self.ir.params[t].shape) == 2 and self.ir.params[t].module
        ]
        if not wanted or not self.ir.is_lm:
            return {}
        ids, mask = self._canary()
        with torch.no_grad(), self.probe.capture([], units=wanted) as cap:
            analysis.forward(self.model, self.ir, ids, mask)
        return {
            k: torch.cat([v.reshape(-1, v.shape[-1]) for v in calls]).float().cpu()
            for k, calls in cap.unit_calls.items()
        }

    def _rerun_recorded(self, ours: str | None, theirs: str) -> list[str]:
        names: set[str] = set()
        for oid in (ours, theirs):
            if oid:
                names.update(
                    e.split(":", 1)[1].split("@")[0] for e in self.repo.get_commit(oid).evals
                )
        suites = self._suites()
        failed = []
        for name in sorted(names & set(suites)):
            now = self._run(suites[name], self.tree.state)
            before = [self._run(suites[name], self._state_of(o)) for o in (ours, theirs) if o]
            if before and now.pass_rate < min(r.pass_rate for r in before):
                failed.append(name)
        return failed

    # ------------------------------------------------------------------ export / run

    def export(
        self, kind: str, path: str, *, base_model: str | None = None, max_rank: int = 64
    ) -> ToolResult:
        out = (self.workdir / path).resolve()
        files = {
            "source": self.source_dir,
            "tokenizer": self.text.tokenizer,
            "processor": self.processor,
            "served": self.tree.served,
        }
        if self.pipe is not None and kind in ("patch", "merged"):
            if self.source_dir is None:
                raise WspxError("exporting a pipeline needs the folder it was loaded from")
            weights = (
                self.tree.weights
                if self.tree.weights is not None
                else dict(self.model.named_parameters())
            )
            if kind == "patch":
                info = export.export_pipeline_patch(
                    self.model,
                    self.ir,
                    out,
                    changed=sorted(self.tree.state.tensors()),
                    weights=weights,
                    source=self.source_dir,
                    manifest=self._patch_manifest(),
                )
            else:
                info = export.export_pipeline_merged(
                    self.model, self.ir, out, source=self.source_dir, weights=self.tree.weights
                )
        elif self.pipe is not None and kind in ("peft", "gguf"):
            raise WspxError(
                f"{kind} export is for language models; a pipeline exports as patch, merged or "
                "bundle"
            )
        elif kind == "patch":
            if self.source_dir is None:
                raise WspxError("a patch needs the base checkpoint folder; export merged instead")
            info = export.export_patch(
                self.model,
                self.ir,
                out,
                changed=sorted(self.tree.state.tensors()),
                weights=self.tree.weights
                if self.tree.weights is not None
                else dict(self.model.named_parameters()),
                source=self.source_dir,
                served=self.tree.served,
                manifest=self._patch_manifest(),
            )
        elif kind == "merged":
            info = export.export_merged(
                self.model, self.ir, out, weights=self.tree.weights, **files
            )
        elif kind == "peft":
            info = export.export_peft(
                self.model, self.ir, self.tree, out, base_model=base_model, max_rank=max_rank
            )
        elif kind == "gguf":
            tmp = out.with_suffix(".merged")
            export.export_merged(self.model, self.ir, tmp, weights=self.tree.weights, **files)
            info = export.export_gguf(tmp, out)
        elif kind == "bundle":
            info = self._bundle(out)
        else:
            raise WspxError(
                f"unknown export kind {kind!r}; use patch, merged, peft, gguf or bundle"
            )
        notes = "".join(f"\n  ! {w}" for w in info.get("warnings", []))
        if self.scratch:  # seen live: a cloud export "succeeded" and was gone with the lab
            notes += (
                "\n  ! the lab works in a copy of the project that is deleted when it stops, so "
                "this file will not outlive the lab; the commits are in the store already, "
                "and `wspx push` shares the store"
            )
        errors = info.get("svd_error") or {}
        if errors:
            notes += "".join(
                f"\n  ~ {_display(self.ir, k)}: SVD relative error {v:.2e}"
                for k, v in errors.items()
            )
        return ToolResult(
            f"exported {kind} to {info['path']}{notes}",
            {k: v for k, v in info.items() if k != "hashes"},
        )

    def _patch_manifest(self) -> dict[str, Any]:
        """What a patch is: the base model, and the commit (or staged work) it carries."""
        from wspx import __version__

        head = self.repo.head(self.session)
        commit = self.repo.get_commit(head) if head else None
        return {
            "base_model": self.config.model.id or (self.source_dir.name if self.source_dir else ""),
            "revision": self.config.model.revision,
            "fingerprint": self.ir.fingerprint,
            "arch": self.ir.arch,
            "commit": head,
            "parent": commit.parents[0] if commit and commit.parents else None,
            "message": commit.message if commit else "",
            "result_hashes": commit.result_hashes if commit else {},
            "tree": self.tree_key(self.tree.state),
            "staged": len(self.staged),
            "wspx": __version__,
        }

    def _bundle(self, out: Path) -> dict[str, Any]:
        head = self.repo.head(self.session)
        objects: dict[str, bytes] = {}
        for commit in self.repo.walk(head):
            objects[commit.oid] = self.store.objects.get(commit.oid)
            objects[commit.tree] = self.store.objects.get(commit.tree)
            for pid in commit.patches:
                objects[pid] = self.store.objects.get(pid)
            for section in ("merged", "adapter"):
                for blobs in self.repo.get_tree(commit.tree).get(section, {}).values():
                    for b in blobs:
                        objects[b] = self.store.objects.get(b)
        manifest = {
            "format": "wspx.bundle/1",
            "base": self.ir.fingerprint,
            "arch": self.ir.arch,
            "head": head,
        }
        return export.export_bundle(objects, manifest, out)

    def project_tool(self, call: str, args: dict[str, Any], *, name: str) -> ToolResult:
        """One of the project's own tools (``[[driver.tools]]``): ``path.py:function`` called
        with the arguments as a dict; it returns text or a JSON-ready value."""
        from wspx.lab import sdk

        rel, _, func = call.rpartition(":")
        path = (self.workdir / rel).resolve()
        if not rel or not path.is_relative_to(self.workdir.resolve()) or not path.is_file():
            raise WspxError(f"{call}: no such file in the project")
        buf = io.StringIO()
        previous = sdk.activate(self)
        try:
            with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
                try:
                    namespace = runpy.run_path(str(path), run_name=f"wspx_tool_{name}")
                    fn = namespace.get(func)
                    if not callable(fn):
                        raise WspxError(f"{call}: {path.name} has no function {func}")
                    out = fn(args)
                    ok = True
                except WspxError:
                    raise
                except Exception:
                    ok, out = False, None
                    traceback.print_exc()
        finally:
            sdk.activate(previous)
        printed = buf.getvalue().strip()
        data: dict[str, Any] = {}
        if isinstance(out, str):
            text = out
        elif out is None:
            text = ""
        else:
            text = json.dumps(out, indent=1, default=str)
            if isinstance(out, dict | list):
                data = {"result": out}
        if printed:
            text = (text + "\n" if text else "") + printed[-4000:]
        return ToolResult(text or f"{name} returned nothing", data, ok=ok)

    def run(self, script: str, *, args: Sequence[str] = ()) -> ToolResult:
        from wspx.lab import sdk

        path = (self.workdir / script).resolve()
        if not path.is_file():
            raise WspxError(f"{script}: no such script")
        source = path.read_bytes()
        digest = "sha256:" + hashlib.sha256(source).hexdigest()
        buf = io.StringIO()
        previous = sdk.activate(self)
        self._script = digest
        ok = True
        try:
            with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
                import sys

                argv = sys.argv
                sys.argv = [str(path), *args]
                try:
                    runpy.run_path(str(path), run_name="__main__")
                except SystemExit as exc:
                    ok = exc.code in (None, 0)
                except Exception:
                    ok = False
                    traceback.print_exc()
                finally:
                    sys.argv = argv
        finally:
            self._script = None
            sdk.activate(previous)
        output = buf.getvalue()
        oid = self.store.objects.put(output.encode())
        size = self._page_size()
        pages = max(1, math.ceil(len(output) / size))
        text = output[-size:]
        if pages > 1:
            text = (
                f"(the last {size:,} of {len(output):,} characters: page {pages} of {pages}; "
                f"`run output={short(oid, 12)} page=1` reads from the start)\n" + text
            )
        data: dict[str, Any] = {"output": oid, "script": digest, "ok": ok, "pages": pages}
        returned, self._returned = self._returned, None
        if returned is not None:  # the script's own data: callers no longer parse printed ids
            data["result"] = returned
            shown = json.dumps(returned, default=str)
            text += f"\nresult: {shown[:2000]}" + (" …" if len(shown) > 2000 else "")
        return ToolResult(
            f"{text}\n[{'ok' if ok else 'failed'} · script {digest[7:19]} · full output {short(oid, 12)}]",
            data,
            ok=ok,
        )

    def _page_size(self) -> int:
        return max(1000, self.config.lab.output_chars - 600)

    def read_output(self, ref: str, page: int = 1) -> ToolResult:
        """A page of a ``run`` script's saved output (pages count from 1)."""
        try:
            oid = self.store.objects.resolve_prefix(ref.removeprefix("o_"))
            text = self.store.objects.get(oid).decode(errors="replace")
        except Exception as exc:
            raise WspxError(f"{ref}: no saved output by that id ({exc})") from None
        size = self._page_size()
        pages = max(1, math.ceil(len(text) / size))
        if not 1 <= page <= pages:
            raise WspxError(f"{ref} has {pages} page(s)")
        body = text[(page - 1) * size : page * size]
        return ToolResult(
            f"{body}\n[output {short(oid, 12)} · page {page} of {pages}]",
            {"output": oid, "page": page, "pages": pages},
        )

    def returns(self, value: Any) -> None:
        """What a ``run`` script returns to its caller, as JSON-ready data (``data.result``
        of the tool result); files go with :meth:`attach`."""
        json.dumps(value, default=str)  # refuse now what cannot be sent
        self._returned = value


# --------------------------------------------------------------------------- SDK objects


class GrepHits:
    """A grep result: iterable hits plus the handle that names them."""

    def __init__(self, lab: Lab, handle: str, result: GrepResult, top: int) -> None:
        self.lab = lab
        self.handle = handle
        self.result = result
        self.hits = result.hits[:top]
        self.signed = False
        """The hits' scores are the signed value of an abs() ranking."""

    def __iter__(self) -> Iterator[Hit]:
        return iter(self.hits)

    def __len__(self) -> int:
        return len(self.hits)

    def __getitem__(self, i: int) -> Hit:
        return self.hits[i]

    @property
    def summary(self) -> str:
        lines = []
        index = self.lab.index
        ir = self.lab.ir
        width = int(ir.structure.get("hidden") or 0)
        unembed = ir.semantics.unembed
        vocab = int(ir.params[unembed].shape[0]) if unembed in ir.params else 0
        floor = analysis.chance_cos(vocab, width)
        for h in self.hits:
            tokens = ""
            if index is not None:
                tops = index.unit_tokens(h.param, h.unit, h.expert)[:4]
                if tops and tops[0][1] >= floor:  # below it, the list is noise
                    tokens = "  writes: " + ", ".join(self.lab.text.show(t) for t, _ in tops)
            lines.append(f"{h.address:<32} {h.score:+.4f}{tokens}")
        r = self.result
        if r.is_ranking:  # no threshold: every unit "matches"
            head = f"top {len(self.hits)} of {r.candidates:,} {r.units} ranked by {r.expression}"
            if self.signed:
                head += " (shown with its sign)"
            if len(r.hits) < r.candidates:  # seen live: "(4,096 kept)" read as unexplained
                head += f" (the result set keeps the best {len(r.hits):,})"
        else:
            head = f"{len(r.hits):,} of {r.candidates:,} {r.units} matched" + (
                f", showing the top {len(self.hits)} (raise --top or narrow)"
                if len(r.hits) > len(self.hits)
                else ""
            )
        tail = f"{head} · {r.seconds * 1000:.0f} ms · saved as {self.handle}"
        if r.units == "tensors and experts":
            tail += (
                f"\n{r.tensors:,} tensors in the scope; each expert of an expert tensor is "
                "ranked on its own"
            )
        if r.thresholds:  # scores are raw values; say what they were compared against
            tail += "\nthreshold " + "; ".join(r.thresholds)
        if width and any(f in r.expression for f in ("writes(", "reads(", "cos(")):
            tail += (
                f"\ncos with one token: a random direction gives about ±{1 / math.sqrt(width):.3f}"
                f" (1σ) at width {width}"
            )
        if r.skipped:
            tail += (
                f"\nskipped {len(r.skipped)} tensor(s) with no {r.axis} units: "
                + ", ".join(r.skipped[:4])
                + (" …" if len(r.skipped) > 4 else "")
            )
        return "\n".join([*lines, tail])

    def __str__(self) -> str:
        return self.summary


class DirectionRef:
    def __init__(
        self, lab: Lab, handle: str, direction: analysis.Direction, writers: GrepHits | str
    ) -> None:
        self.lab = lab
        self.handle = handle
        self.direction = direction
        self.writers = writers

    @property
    def vector(self) -> torch.Tensor:
        return self.direction.vector

    @property
    def summary(self) -> str:
        d = self.direction
        ranked = "" if isinstance(self.writers, str) else _ranked_over(self.lab.ir, self.writers)
        return (
            f"{self.handle} · ‖v‖ {float(d.vector.norm()):.3g} · {d.describe_separation()}"
            f"\ntop writers:\n{self.writers if isinstance(self.writers, str) else self.writers.summary}"
            + ranked
        )

    def __str__(self) -> str:
        return self.summary


class PatchRef:
    def __init__(self, lab: Lab, handle: str, record: PatchRecord, report: Report) -> None:
        self.lab = lab
        self.handle = handle
        self.record = record
        self.report = report

    @property
    def summary(self) -> str:
        tensors = ", ".join(_display(self.lab.ir, t) for t in self.record.tensors[:6])
        body = f"staged {self.handle}: {self.record.op} on {tensors} [{self.record.precision}]"
        notes = [d.render() for d in self.report.diagnostics]
        return body + ("\n" + "\n".join(notes) if notes else "")

    def __str__(self) -> str:
        return self.summary


class EditNamespace:
    """``lab.edit.project_out(...)`` or ``lab.edit("project_out", ...)``."""

    def __init__(self, lab: Lab) -> None:
        self._lab = lab

    def __call__(self, op: str, **args: Any) -> PatchRef:
        return self._lab.edit_op(op, **args)

    def __getattr__(self, op: str) -> Callable[..., PatchRef]:
        if op.startswith("_"):
            raise AttributeError(op)
        op_registry.get(op)

        def call(*positional: Any, **args: Any) -> PatchRef:
            return self._lab.edit_op(op, **_bind_positional(op, positional, args))

        return call


def _render_editing(rows: list[dict[str, Any]], engine: Engine) -> list[str]:
    """``arch``'s editing table: each stored format, and what each precision does there."""
    if not rows:
        return []
    who = engine.label() or "transformers"
    out = [f"editing (served by {who}):"]
    for r in rows:
        fams = ", ".join(r["families"][:3]) + (" …" if len(r["families"]) > 3 else "")
        line = f"  {r['stored']} · {_human_count(r['params'])} params in {r['tensors']} tensors ({fams})"
        if r["merged"] == r["adapter"] == r["promote"] == "exact":
            out.append(line + ": every precision exact")
        else:
            out.append(
                line + f": merged {r['merged']}; adapter {r['adapter']}; promote {r['promote']}"
            )
    return out


def _human_count(n: int) -> str:
    for unit, size in (("B", 1e9), ("M", 1e6), ("k", 1e3)):
        if n >= size:
            return f"{n / size:.2f}{unit}"
    return str(n)


def _decoder(tokenizer: Any) -> Any:
    """Token ids to the text the model saw, special tokens (chat roles, images) included."""
    if tokenizer is None:
        return None
    return lambda ids: str(tokenizer.decode(ids, skip_special_tokens=False))


def _bind_positional(op: str, positional: tuple[Any, ...], args: dict[str, Any]) -> dict[str, Any]:
    import inspect

    fn = op_registry.get(op)
    names = [
        p.name
        for p in list(inspect.signature(fn).parameters.values())[1:]
        if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)
    ]
    if len(positional) > len(names):
        raise PatchError(f"{op} takes at most {len(names)} positional argument(s)")
    return {**dict(zip(names, positional, strict=False)), **args}


# --------------------------------------------------------------------------- helpers


def _display(ir: ModelIR, name: str) -> str:
    role = ir.primary_role(name)
    return role.address if role else name


def _changed(base: dict[str, Any], tree: dict[str, Any]) -> set[str]:
    """Tensors whose patches differ between two trees, in either section."""
    out = set()
    for section in ("merged", "adapter"):
        a, b = base.get(section, {}), tree.get(section, {})
        out |= {t for t in set(a) | set(b) if set(a.get(t, [])) != set(b.get(t, []))}
    return out


def _merge_sets(
    base: dict[str, list[str]], ours: dict[str, list[str]], theirs: dict[str, list[str]]
) -> dict[str, list[str]]:
    """Three-way merge of tensor → patch lists: ours, plus what theirs added, minus what it removed."""
    out = {}
    for t in set(base) | set(ours) | set(theirs):
        b, o, th = set(base.get(t, [])), set(ours.get(t, [])), set(theirs.get(t, []))
        keep = (o | (th - b)) - (b - th)
        if keep:
            out[t] = sorted(keep)
    return out


_RANK_SKETCH = 128


def _delta_rank(
    delta: torch.Tensor, nz: torch.Tensor | None = None, device: torch.device | None = None
) -> tuple[int | None, str]:
    """A change's rank. Big matrices are sketched: exact (almost surely) below the sketch size.
    Only the rows and columns that changed take part, on the lab's device. Seen live: a full
    SVD of a 2304×3072 tensor, on the CPU, made one diff take 11-32 s for two changed columns."""
    if delta.dim() == 3 and nz is not None:  # one matrix per expert
        experts = torch.nonzero(nz.flatten(1).any(dim=1)).reshape(-1).tolist()
        ranks = [_delta_rank(delta[e], nz[e], device)[0] for e in experts[:16]]
        if not ranks or any(r is None for r in ranks):
            return None, "n/a"
        top = max(r for r in ranks if r is not None)
        more = "≤" if len(experts) > 16 else ""
        return top, f"{more}{top} per expert"
    if delta.dim() != 2:
        return None, "n/a"
    if nz is not None:
        rows, cols = nz.any(dim=1), nz.any(dim=0)
        delta = delta[rows][:, cols]
    if device is not None:
        delta = delta.to(device)
    if delta.numel() <= 1 << 24:
        rank = int(torch.linalg.matrix_rank(delta))
        return rank, str(rank)
    gen = torch.Generator(device=delta.device).manual_seed(0)
    sketch = torch.randn(
        delta.shape[1], _RANK_SKETCH, device=delta.device, dtype=delta.dtype, generator=gen
    )
    rank = int(torch.linalg.matrix_rank(delta @ sketch))
    return (rank, str(rank)) if rank < _RANK_SKETCH else (None, f"≥{_RANK_SKETCH}")


def _scope_label(scope: str | None) -> str:
    """A short name for a scope pattern: ``L*.mlp.down`` → ``mlp.down``, ``L8-12.*`` → ``L8-12``."""
    if not scope:
        return "all"
    parts = []
    for raw in scope.split(","):
        part = raw.strip().removeprefix("L*.").removesuffix(".*")
        parts.append(part.replace("*.", "").replace("*", "all") or "all")
    return "+".join(dict.fromkeys(parts))


def _default_scope(expression: str) -> str:
    if "prompt(" in expression:  # what reads the text: diffusion cross-attention
        return "*.to_k,*.to_v"
    if "writes(" in expression or "cos(" in expression:
        return "L*.*.down,L*.*.o,L*.*.out"
    if "reads(" in expression:
        return "L*.*.q,L*.*.k,L*.*.v,L*.*.up,L*.*.gate"
    return "L*.*"


def _writer_scope(ir: ModelIR) -> str:
    """Every tensor that writes the stream: 2-D writers and expert down projections, a stack
    layer's as an ``L*`` glob and any other by its key. Seen live: a vision writer's key went
    through the glob as ``L*.vision_tower.…`` (matching nothing), and experts were left out."""
    from wspx.lab.probe import expert_writers

    params = {r.param for r in ir.roles if r.kind == "writer" and r.split is None}
    params |= set(expert_writers(ir))
    layer_of = ir.structure.get("layer_of", {})
    scopes = set()
    for param in params:
        key = ir.key_of(param)
        scopes.add(".".join(["L*", *key.split(".")[1:]]) if param in layer_of else key)
    return ",".join(sorted(scopes))


def _unit_dim(ir: ModelIR, target: Target) -> int:
    role = target.role or ir.primary_role(target.param)
    if role is None or role.in_dim is None or role.out_dim is None:
        return len(ir.params[target.param].shape) - 1
    writes = role.kind in ("writer", "embed", "pos_embed", "stem") or (
        role.kind == "expert" and ir.expert_writes_stream(target.param)
    )
    return role.in_dim if writes else role.out_dim


def _where(mask: torch.Tensor, hunks: list[dict[str, Any]] | None = None) -> str:
    """Where a change is: the changed slices when there are few (seen live: experts and columns
    listed apart read as crossed, not paired), else the bounding slice and the changed indices
    along a dim where only a few of those it spans changed (seen live: "[:, 1544:1801]" for
    two changed columns)."""
    box = _bbox(mask)
    if mask.dim() == 0 or not mask.any():
        return box
    if hunks and "more" not in hunks[-1] and len(hunks) <= 8 and mask.dim() > 1:
        spots = [h["where"][h["where"].index("[") :] for h in hunks]
        return spots[0] if len(spots) == 1 else f"{len(spots)} slices: {', '.join(spots)}"
    notes = []
    for d in range(mask.dim()):
        other = tuple(i for i in range(mask.dim()) if i != d)
        hit = mask.any(dim=other) if other else mask
        idx = torch.nonzero(hit).reshape(-1).tolist()
        span = idx[-1] - idx[0] + 1
        if len(idx) < span and len(idx) <= 8:
            names = {2: ("rows", "cols"), 3: ("experts", "rows", "cols")}.get(mask.dim())
            name = names[d] if names else f"dim-{d} indices"
            notes.append(f"{len(idx)} {name}: {', '.join(map(str, idx))}")
    return box + (f" (only {'; '.join(notes)})" if notes else "")


HUNKS = 8
"""Hunks a diff keeps per tensor, and changed values per hunk, for the UI's diff view."""


def _hunks(key: str, a: torch.Tensor, b: torch.Tensor, nz: torch.Tensor) -> list[dict[str, Any]]:
    """A tensor's change as git shows a file's: hunks, each a slice of the tensor with its
    values before (``old``) and after (``new``). The elements of a hunk run along the dim with
    the most changed indices (a column for a column edit); the other dims fix the hunk. Only
    the first few hunks and values are kept, without listing every changed element."""
    if nz.dim() == 0 or not nz.any():
        return []
    dims = nz.dim()
    counts = [
        int(nz.any(dim=tuple(i for i in range(dims) if i != d)).sum()) if dims > 1 else 1
        for d in range(dims)
    ]
    along = max(range(dims), key=lambda d: counts[d])
    fixed = [d for d in range(dims) if d != along]
    moved = nz.movedim(along, -1)  # [*fixed, along]
    if fixed:
        groups = torch.nonzero(moved.any(dim=-1))  # [G, len(fixed)], row-major
        total = int(groups.shape[0])
        picks = [tuple(g) for g in groups[:HUNKS].tolist()]
    else:
        total, picks = 1, [()]
    out: list[dict[str, Any]] = []
    for at_fixed in picks:
        elems = torch.nonzero(moved[at_fixed]).reshape(-1)
        it = iter(at_fixed)
        where = [":" if d == along else str(next(it)) for d in range(dims)]
        values = []
        for e in elems[:HUNKS].tolist():
            index = list(at_fixed)
            index.insert(along, e)
            at = tuple(index)
            values.append({"at": list(at), "old": float(a[at]), "new": float(b[at])})
        out.append(
            {"where": f"{key}[{', '.join(where)}]", "changed": int(elems.numel()), "values": values}
        )
    if total > len(out):
        out[-1]["more"] = total - len(out)
    return out


def _bbox(mask: torch.Tensor) -> str:
    if mask.dim() == 0 or not mask.any():
        return "nothing"
    parts = []
    for d in range(mask.dim()):
        other = tuple(i for i in range(mask.dim()) if i != d)
        hit = mask.any(dim=other) if other else mask
        idx = torch.nonzero(hit).reshape(-1)
        lo, hi = int(idx.min()), int(idx.max())
        parts.append(":" if lo == 0 and hi == mask.shape[d] - 1 else f"{lo}:{hi + 1}")
    return "[" + ", ".join(parts) + "]"


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_jsonable(v) for v in value]
    if isinstance(value, float) and math.isnan(value):
        return None
    if isinstance(value, torch.Tensor):
        return value.tolist()
    return value


def _split_scopes(text: str) -> list[str]:
    """Split ``a, b[:, 3], c`` on top-level commas (not inside brackets or quotes)."""
    parts: list[str] = []
    buf: list[str] = []
    depth, quote = 0, ""
    for ch in text:
        if quote:
            quote = "" if ch == quote else quote
        elif ch in "\"'":
            quote = ch
        elif ch == "[":
            depth += 1
        elif ch == "]":
            depth -= 1
        elif ch == "," and depth == 0:
            parts.append("".join(buf).strip())
            buf = []
            continue
        buf.append(ch)
    parts.append("".join(buf).strip())
    return [p for p in parts if p]


def _tree_entry(tree: dict[str, Any], param: str) -> tuple[Any, ...]:
    """What a tree holds for one tensor: its merged and adapter patches, and promotion."""
    return (
        tuple(tree.get("merged", {}).get(param, ())),
        tuple(tree.get("adapter", {}).get(param, ())),
        param in tree.get("promote", ()),
    )


def _ranked_over(ir: ModelIR, hits: GrepHits) -> str:
    """Which writers a contrast ranked, by key pattern and how many units each gave. Seen
    live: 3,616,768 columns, of which 4,096 came from a vision writer nobody named."""
    from collections import Counter

    patterns: Counter[str] = Counter()
    sizes: dict[str, int] = {}
    layer_of = ir.structure.get("layer_of", {})
    for target in hits.lab.resolve(hits.result.scope):
        key = ir.key_of(target.param)
        pattern = ".".join(["L*", *key.split(".")[1:]]) if target.param in layer_of else key
        patterns[pattern] += 1
        role = target.role or ir.primary_role(target.param)
        shape = ir.params[target.param].shape
        units = shape[role.in_dim] if role is not None and role.in_dim is not None else 0
        if role is not None and role.experts is not None and len(shape) == 3:
            units *= shape[0]
        sizes[pattern] = sizes.get(pattern, 0) + int(units)
    if not patterns:
        return ""
    parts = [
        f"{p} ({n} tensor{'s' if n > 1 else ''}, {sizes[p]:,} units)"
        for p, n in sorted(patterns.items(), key=lambda kv: -sizes[kv[0]])
    ]
    return "\nranked over: " + ", ".join(parts)


def _selected_units(
    ir: ModelIR, targets: list[Target]
) -> dict[str, tuple[set[int] | None, set[int] | None]]:
    """For each tensor a scope names with a slice: the experts it keeps (dim 0 of a 3-D expert
    tensor) and the input features (the units activations ranks). None keeps all."""
    out: dict[str, tuple[set[int] | None, set[int] | None]] = {}
    for t in targets:
        role = t.role or ir.primary_role(t.param)
        shape = ir.params[t.param].shape
        if role is None or role.in_dim is None or t.index is None:
            out[t.param] = (None, None)
            continue
        index = normalize_index(t.index, len(shape))

        def chosen(sel: Any, size: int) -> set[int] | None:
            if isinstance(sel, slice):
                picked = set(range(*sel.indices(size)))
                return None if len(picked) == size else picked
            return {sel} if isinstance(sel, int) else set(sel)

        experts = chosen(index[0], shape[0]) if len(shape) == 3 and role.experts else None
        units = chosen(index[role.in_dim], shape[role.in_dim])
        if t.param in out:  # several targets on one tensor: keep the union
            e0, u0 = out[t.param]
            experts = None if e0 is None or experts is None else e0 | experts
            units = None if u0 is None or units is None else u0 | units
        out[t.param] = (experts, units)
    return out


def _as_chat(chat: Any, template: dict[str, Any] | None) -> Any:
    """A batch API chat as a prompt: messages, a prompt as given, or one user message."""
    if isinstance(chat, str):
        prompt: Any = {"messages": [{"role": "user", "content": chat}]}
    elif isinstance(chat, list) and chat and isinstance(chat[0], dict):
        prompt = {"messages": chat}
    else:
        prompt = chat
    if template:
        if not isinstance(prompt, dict) or "messages" not in prompt:
            raise WspxError("template settings need a chat (a list of messages)")
        prompt = {**prompt, "template": template}
    return prompt


ATTACHMENT_BYTES = 20 * 2**20


def _attachment_bytes(item: Any, name: str | None, workdir: Path) -> tuple[bytes, str, str]:
    """``(bytes, media type, name)`` for what ``attach`` accepts."""
    import mimetypes

    if isinstance(item, str | Path):
        path = (workdir / item).resolve()
        if not path.is_relative_to(workdir.resolve()) or not path.is_file():
            raise WspxError(f"{item}: not a file in the project")
        kind = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        return path.read_bytes(), kind, name or path.name
    if isinstance(item, bytes | bytearray):
        label = name or "attachment.bin"
        return bytes(item), mimetypes.guess_type(label)[0] or "application/octet-stream", label
    if hasattr(item, "savefig"):  # a matplotlib figure
        buf = io.BytesIO()
        item.savefig(buf, format="png", bbox_inches="tight", dpi=120)
        return buf.getvalue(), "image/png", name or "figure.png"
    if isinstance(item, torch.Tensor):
        item = item.detach().float().cpu().numpy()
    if type(item).__module__ == "numpy":
        import numpy as np
        from PIL import Image

        arr = np.asarray(item)
        if arr.dtype != np.uint8:
            lo, hi = float(arr.min()), float(arr.max())
            arr = ((arr - lo) / (hi - lo or 1.0) * 255).astype(np.uint8)
        item = Image.fromarray(arr)
    if hasattr(item, "save") and hasattr(item, "size"):  # a PIL image
        buf = io.BytesIO()
        item.save(buf, format="PNG")
        return buf.getvalue(), "image/png", name or "image.png"
    raise WspxError(
        f"cannot attach a {type(item).__name__}: pass an image, a figure, an array, bytes or a path"
    )
