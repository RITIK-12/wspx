"""Tool schemas, defined once."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any, Literal, Required

from pydantic import BaseModel, ConfigDict, Field, with_config
from typing_extensions import TypedDict


@with_config(ConfigDict(extra="forbid"))
class ContentPart(TypedDict, total=False):
    """One piece of a message: text, an image file or a video (a file, or a list of frame files)."""

    type: Required[Literal["text", "image", "video"]]
    text: str
    image: str
    video: str | list[str]
    fps: float


@with_config(ConfigDict(extra="forbid"))
class ChatMessage(TypedDict):
    role: Literal["system", "user", "assistant"]
    content: str | list[ContentPart]


@with_config(ConfigDict(extra="forbid"))
class MediaPrompt(TypedDict, total=False):
    """An image or video prompt (vision-language models): chat ``messages``, rendered with the
    model's chat template, plus an optional ``reply`` the answer starts with. Or a stored prompt:
    ``{"item": "<set>/<n>"}`` (``arch`` lists the sets). File paths are relative to the project."""

    messages: list[ChatMessage]
    reply: str
    item: str


Prompt = str | list[int] | MediaPrompt
"""A prompt is text, a list of token ids (models without a tokenizer), or an image/video prompt."""


class _Args(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)


class ArchArgs(_Args):
    scope: str | None = Field(
        None,
        description="Omit for the whole map. A layer ('L9', 'L6-17'), a key or glob "
        "('L*.mlp.experts.*', 'L9.self_attn.o_proj') or raw parameter names: lists each "
        "matching tensor with its kind, shape, dtype, input/output axes, experts and runs.",
    )
    handles: bool = Field(
        False, description="Also list every live handle with a one-line description."
    )
    limit: int = Field(200, ge=1, le=2000, description="Tensors listed for a scope.")


class GrepArgs(_Args):
    expression: str | None = Field(
        None,
        description="e.g. 'writes(\" Wait\") > 0.3', 'colnorm > 4σ', 'cos(dir:loop) > 0.5', "
        "'nan or absmax > 1e3'. Fields: norm colnorm rownorm absmax mean std kurtosis max min rank nan inf.",
    )
    scope: str | None = Field(
        None, alias="in", description="Keys or globs to search, e.g. 'L*.mlp.experts.down_proj'."
    )
    axis: Literal["row", "col", "tensor", "elem"] | None = Field(
        None,
        description="Unit of search. Default: writes() scores columns (what each input feature "
        "writes), reads() rows; otherwise a matrix whose output is the model width is split "
        "into its input features, any other into rows. Expert tensors are split per expert.",
    )
    top: int = Field(20, ge=1, le=200, description="Hits to return (the full ranking is saved).")
    name: str | None = Field(
        None, description="Your name for the result set, shown with its handle."
    )


class RenderInputs(_Args):
    """What a probe on a diffusion model renders: its inputs, preset, seed and steps."""

    image: str | None = Field(None, description="A first image in the project.")
    last_image: str | None = Field(None, description="A last image in the project.")
    preset: str = Field("loop", description="A [render.<name>] preset.")
    seed: int | None = Field(None, description="The noise seed (the preset's otherwise).")
    steps: str | None = Field(
        None,
        description="Steps kept: 5, 0-9, or timesteps as a fraction t0.8-1.0 (1.0 is pure "
        "noise); default every step.",
    )
    negative: str = Field("", description="A negative prompt.")


RenderField = Field(
    None,
    description="Diffusion models: the render to probe (image, last_image, preset, seed, "
    "steps); prompts are text, layers are blocks (L12, transformer_2:L12).",
)


class ActivationsArgs(_Args):
    prompts: list[Prompt] | str = Field(
        description="An array of prompts (text, token ids or image prompts) or a .jsonl prompt "
        "file; units are ranked by mean |activation| over their tokens."
    )
    scope: str | None = Field(
        None,
        alias="in",
        description="Matrices whose input features to rank (default: every matrix whose output "
        "is the model width). Tensors that are not 2-D matrices are listed as skipped. A layer "
        "that runs more than once is averaged over its passes; 'L6@2.self_attn.o_proj.linear' "
        "ranks its second pass only.",
    )
    top: int = Field(20, ge=1, le=200, description="Hits to return (the full ranking is saved).")
    name: str | None = Field(
        None, description="Your name for the result set, shown with its handle."
    )
    render: RenderInputs | None = RenderField


class ShowArgs(_Args):
    address: str = Field(
        description="e.g. 'L19.mlp.down[:, 8812]', 'embed[\" Wait\"]' or a raw parameter name."
    )
    values: int | None = Field(
        None, ge=0, le=2048, description="Also return up to this many raw values."
    )
    grid: int | None = Field(
        None,
        ge=4,
        le=96,
        description="For viewers: also return a pooled magnitude map at most this many cells "
        "a side, in the structured result only.",
    )


class ContrastArgs(_Args):
    positive: list[Prompt] | str = Field(
        description="An array of prompts showing the behaviour (text, token ids or image "
        "prompts), or the path of a .jsonl prompt file."
    )
    negative: list[Prompt] | str = Field(
        description="An array of prompts without it, or the path of a .jsonl prompt file."
    )
    name: str = Field(description="Direction name; it is saved as dir:<name>.")
    layer: int | str | None = Field(
        None,
        description="Residual stream after this layer: an index, or L<n>@<k> for the k-th pass "
        "of a layer that runs more than once (default: the middle layer, first pass).",
    )
    position: Literal["last", "mean"] = "last"
    render: RenderInputs | None = RenderField


class GenerateArgs(_Args):
    prompt: Prompt | list[Prompt] = Field(
        description="A prompt or a list of them: text, token ids, or an image/video prompt "
        '({"messages": [...]} or a stored {"item": "<set>/<n>"}).'
    )
    max_tokens: int = Field(64, ge=1, le=4096)
    temperature: float = Field(0.0, ge=0.0, le=2.0)
    seed: int = 0


class RenderArgs(_Args):
    prompt: str = Field(description="What to render: the scene, the action, the look.")
    image: str | None = Field(
        None, description="A first image in the project (image-to-video), e.g. examples/1.png."
    )
    last_image: str | None = Field(
        None, description="A last image in the project, for pipelines that take one."
    )
    negative: str = Field("", description="A negative prompt (the preset's otherwise).")
    preset: str = Field(
        "loop", description="A [render.<name>] preset: loop (fast) or final, or the project's."
    )
    seed: int | None = Field(None, description="The noise seed (the preset's otherwise).")


class TraceArgs(_Args):
    prompt: Prompt = Field(
        description='Text, token ids, or an image/video prompt ({"messages": [...]} or '
        '{"item": "<set>/<n>"}).'
    )
    vs: str | None = Field(None, description="Diff trace against a commit, branch or 'base'.")
    reference: Prompt | None = Field(
        None, description="Attribution trace: a reference input that behaves well."
    )
    target: str | int | None = Field(
        None, description="Attribution objective: this token's log-probability."
    )
    top: int = Field(
        5, ge=1, le=50, description="Tokens per block in the logit lens, and units listed."
    )
    render: RenderInputs | None = RenderField


EDIT_OPS = {
    "ablate": "ablate(targets, *, units=None)",
    "set": "set(targets, *, value=0.0, units=None)",
    "scale": "scale(targets, *, factor, units=None)",
    "project_out": "project_out(direction, targets, *, cols=None, strength=1.0)",
    "bake_steer": "bake_steer(direction, *, scale, at)",
    "rank_one_write": "rank_one_write(target, *, key, value, cov=None)",
    "transplant": "transplant(targets, *, source='base')",
    "placebo": "placebo(targets, *, strength=0.01, seed=0)",
    "fit_write": "fit_write(target, *, inputs, outputs, rank=1, ridge=0.001)",
    "fit_lowrank": "fit_lowrank(targets, *, prompts, completions, rank=4, steps=30, lr=0.001, "
    "decay=0.0001, batch=8)",
    "concept_remap": "concept_remap(targets, *, concept, to, preserve=None, strength=1.0, "
    "ridge=0.1)",
}
"""The built-in ops ``edit`` stages, by signature (tests keep this in step with the ops)."""


class EditArgs(_Args):
    op: str = Field(
        description="One of: "
        + "; ".join(EDIT_OPS.values())
        + "; or a plugin op. targets: an address or list of addresses (target: exactly one). "
        "direction: dir:name. cols: a grep result (@rN); the hits it showed (its top) narrow "
        "targets to those units. "
        "units: unit indices. at: a block (14 or 'L14'). key, value: dir: handles or vectors, "
        "key in the target's input space and value in its output space. "
        "source: 'base' restores the unedited weights. bake_steer needs a writer bias in "
        "block at (most models have none), or at=0 for the token embedding. placebo: a "
        "random-direction control edit of relative norm strength. fit_write: the rank-k "
        "change that maps inputs (vectors in the target's input space) to outputs (its "
        "output space), by ridge least squares. fit_lowrank: low-rank changes on several linear "
        "layers and selected experts of a stack (…experts.down[70], [64:72]: one change per "
        "expert, re-encoded in the checkpoint's format) at once, learnt by a few gradient steps "
        "so the model writes each completion after its prompt; prompts may be chats with "
        "images, and batch pairs share a forward pass (pick targets with trace reference=… "
        "attribution). concept_remap (diffusion models): what cross-attention keys and values "
        "(e.g. ['L*.attn2.to_k', 'L*.attn2.to_v']) read from the concept phrase(s) becomes what "
        "they read from to, preserve phrases held, closed form per matrix. Merging uses "
        "orthogonalize (vcs merge strategies).",
    )
    args: dict[str, Any] = Field(
        default_factory=dict,
        description="The op's arguments by name, as in its signature above.",
    )
    precision: Literal["merged", "adapter", "promote"] = Field(
        "merged",
        description="merged: written into the weights (a tensor the checkpoint stores "
        "quantized, such as NVFP4 experts, is re-encoded in its format and check reports how "
        "much of the edit survives). adapter: kept as a separate bf16 delta (transformers "
        "runs it beside the weights; vLLM gets it merged in the stored format). promote: the "
        "tensor kept in bf16 (transformers only). arch lists what each does on this lab.",
    )
    scope: str | None = Field(None, description="Declared scope: the edit is refused outside it.")


class AttentionArgs(_Args):
    prompt: Prompt
    layer: str = Field(
        description="A layer and its pass: 'L9' (its first), 'L9@2' (its second pass)."
    )
    heads: list[int] | None = Field(None, description="Heads to show (default: all).")
    query: int = Field(-1, description="Query position (negative counts from the end).")
    top: int = Field(5, ge=1, le=64, description="Keys shown per head.")
    token: str | None = Field(
        None,
        description="Diffusion models: the prompt word whose cross-attention map to draw "
        "(default: the most read).",
    )
    render: RenderInputs | None = RenderField


class PatchArgs(_Args):
    prompt: Prompt
    source: str = Field(
        description="The site whose output is copied: 'resid.L6@1' (layer 6's output on "
        "its first pass) or a tensor's module on a pass, e.g. 'L6@1.self_attn.q_proj'."
    )
    target: str = Field(
        description="The site whose output is replaced, e.g. 'L6@3.self_attn.q_proj'."
    )
    source_prompt: Prompt | None = Field(
        None, description="Take the source from this prompt (default: the same prompt)."
    )
    positions: list[int] | None = Field(
        None,
        description="Patch only these positions (negative from the end); needed when the two "
        "prompts' lengths differ.",
    )
    token: str | None = Field(None, description="Report this token's log probability too.")
    top: int = Field(5, ge=1, le=50)
    render: RenderInputs | None = RenderField


class CheckArgs(_Args):
    patch: str | None = Field(None, description="A patch handle (p_…); default: everything staged.")
    level: Literal["static", "numeric", "smoke"] = "smoke"


class TestArgs(_Args):
    suite: str | None = Field(None, description="Suite name; default: all suites in wtests/.")
    vs: str | None = Field(
        None,
        description="Paired comparison against a commit, branch, 'base' or 'parent' (HEAD "
        "while patches are staged, else HEAD's parent).",
    )
    size: str | int | None = Field(
        None,
        description="A benchmark's run size: 'small', 'subset', 'full' (default) or a number "
        "of items. The same items every time; a smaller run's items are in every larger one.",
    )
    samples: int | None = Field(
        None, ge=1, le=64, description="A benchmark's answers per item, each with its own seed."
    )
    null: int = Field(
        0,
        ge=0,
        le=16,
        description="Also run this many placebo edits (random directions on the same tensors, "
        "at the same canary KL) on the reference to get the score's noise band; vs defaults "
        "to the parent. Each is a full run of the suite.",
    )


class CompareArgs(_Args):
    suite: str = Field(description="The suite or benchmark to compare on.")
    a: str | None = Field(
        None, description="Weights compared: the working tree (default), a commit or branch."
    )
    b: str | None = Field(
        None, description="Against: 'parent' (default), 'base', a commit or a branch."
    )
    size: str | int | None = Field(None, description="As for test.")
    samples: int | None = Field(None, ge=1, le=64, description="As for test.")
    null: int = Field(
        0, ge=0, le=16, description="Placebo edits to run for the noise band, if none was run."
    )


class VcsArgs(_Args):
    action: Literal[
        "status",
        "discard",
        "diff",
        "commit",
        "log",
        "checkout",
        "branch",
        "revert",
        "bisect",
        "blame",
        "merge",
    ]
    message: str | None = None
    rev: str | None = Field(
        None,
        description="Revision: HEAD, HEAD~2, a branch, a commit id or 'base'. For branch: "
        "where the new branch starts (default HEAD).",
    )
    a: str | None = None
    b: str | None = None
    name: str | None = Field(
        None,
        description="branch: the new branch, created at rev (default HEAD) and checked out "
        "(branch names are shared by every session in the deployment); merge: the branch to "
        "merge.",
    )
    address: str | None = Field(None, description="For blame.")
    suite: str | None = Field(None, description="For bisect.")
    good: str | None = None
    bad: str | None = None
    strategies: dict[str, str] | None = Field(
        None,
        description="For merge: address → sum | rebase | orthogonalize | ties | pick:ours | pick:theirs.",
    )
    force: bool = False
    delete: bool = Field(
        False,
        description="For branch: delete the branch named by name (its commits stay, by id); "
        "a branch a session has checked out is refused.",
    )
    n: int = Field(20, ge=1, le=500)


class ExportArgs(_Args):
    kind: Literal["patch", "merged", "peft", "gguf", "bundle"] = Field(
        "patch",
        description="patch (default): only the changed tensors, and a manifest (`wspx apply` "
        "puts it in the base); merged: the whole checkpoint; peft: a LoRA adapter; gguf; "
        "bundle: the commit history.",
    )
    path: str = Field(description="Where to write it: a name; exports are kept for the user.")
    base_model: str | None = None
    max_rank: int = Field(64, ge=1, le=4096)


class RunArgs(_Args):
    script: str | None = Field(
        None, description="Path of a Python file; `import wspx; m = wspx.session()` inside it."
    )
    args: list[str] = Field(default_factory=list)
    output: str | None = Field(
        None,
        description="Read a page of an earlier run's saved output instead (its id, from the "
        "result's last line); nothing runs.",
    )
    page: int = Field(1, ge=1, description="With output: the page, from 1.")


JOB_TOOLS = ("test", "compare", "run", "export", "generate", "check", "trace", "render")
"""Tools a background job may run."""


class JobsArgs(_Args):
    action: Literal["start", "status", "collect", "cancel"] = Field(
        description="start a job; status of every job; collect a finished one's result; cancel one"
    )
    tool: (
        Literal["test", "compare", "run", "export", "generate", "check", "trace", "render"] | None
    ) = Field(None, description="For start: the tool to run in the background.")
    args: dict[str, Any] = Field(
        default_factory=dict, description="For start: that tool's arguments, as for a direct call."
    )
    job: str | None = Field(None, description="For collect and cancel: the job id (j_…).")


@dataclass(frozen=True)
class ToolSpec:
    name: str
    args: type[_Args]
    description: str
    lab: bool = True
    """Needs live weights (else it can be served from the store while the lab is cold)."""
    mutates: bool = False

    def schema(self) -> dict[str, Any]:
        return _inline(self.args.model_json_schema(by_alias=True))


TOOLS: dict[str, ToolSpec] = {
    spec.name: spec
    for spec in [
        # ---- map: what the model is, read off its module tree and a traced forward pass
        ToolSpec(
            "arch",
            ArchArgs,
            "[map] The architecture map, compiled when the model loaded: the layer stack and "
            "how many times each layer runs, layer types, what sits before and after the "
            "stack, experts, routers, config, branch and HEAD. With a scope, the tensors it "
            "matches. Every key here is exact: L9.self_attn.o_proj is layers.9's o_proj "
            "weight. Start here.",
            lab=False,
        ),
        # ---- inspect: arithmetic on the weights, no forward pass
        ToolSpec(
            "show",
            ShowArgs,
            "[inspect] Summarise a slice of weights: stats, histogram, spectrum, vocabulary "
            "tokens; raw values only on request (capped).",
        ),
        ToolSpec(
            "grep",
            GrepArgs,
            "[inspect] Rank weight units by an expression (no forward pass). Hits are exact "
            "keys with indices; the full ranking is saved as a result set @rN.",
        ),
        # ---- probe: runs the model
        ToolSpec("generate", GenerateArgs, "[probe] Sample from the current working tree."),
        ToolSpec(
            "render",
            RenderArgs,
            "[probe] Diffusion models: render the working tree at a preset with a fixed seed "
            "(a prompt, and a first or last image from the project). Returns a contact sheet, "
            "keyframes and the video, with motion, frozen-frame and flicker numbers; the same "
            "weights, preset, seed and inputs render once.",
        ),
        ToolSpec(
            "trace",
            TraceArgs,
            "[probe] Forward trace (logit lens over each layer's output, writers, routes), "
            "diff trace (--vs) or attribution trace (with a reference input).",
        ),
        ToolSpec(
            "activations",
            ActivationsArgs,
            "[probe] Rank the input features of matrices by how strongly they activate on "
            "prompts. Saves the ranking as a result set @rN.",
        ),
        ToolSpec(
            "contrast",
            ContrastArgs,
            "[probe] Build a direction from two prompt sets (difference of means of a layer's "
            "output), save it as dir:<name>, and list its top writers.",
            mutates=True,
        ),
        ToolSpec(
            "attention",
            AttentionArgs,
            "[probe] Attention patterns on one pass of a layer: for each head, the keys a "
            "query position attends to (with their tokens), the share an attention sink takes "
            "and the entropy. Weights are after the softmax, so a relative position bias is in "
            "them.",
        ),
        ToolSpec(
            "patch",
            PatchArgs,
            "[probe] Activation patching: run a prompt with one site's output replaced by "
            "another's (another loop pass, or the same site on another prompt) and see how the "
            "last token's distribution moves (KL, top tokens, a chosen token's log p).",
        ),
        # ---- edit: change weights, then check the change
        ToolSpec(
            "edit",
            EditArgs,
            "[edit] Stage an op into the working tree. It compiles to concrete deltas, is "
            "checked statically and numerically, and returns a patch handle p_….",
            mutates=True,
        ),
        ToolSpec(
            "check",
            CheckArgs,
            "[edit] Diagnostics for staged edits: static, numeric and smoke (canary KL, "
            "perplexity, degenerate output). Every diagnostic lists fixes.",
        ),
        # ---- keep: evaluate, version and ship
        ToolSpec(
            "test",
            TestArgs,
            "[keep] Run suites on the working tree; paired deltas with --vs. Held-out suites "
            "return aggregates only.",
        ),
        ToolSpec(
            "compare",
            CompareArgs,
            "[keep] Paired per-item comparison of two weight states on a suite, as aggregates: "
            "the change with its 95% bootstrap CI, items fixed and broken, the change per "
            "category, and the null band (how far placebo edits move the score). Runs only "
            "what is not cached.",
        ),
        ToolSpec(
            "vcs",
            VcsArgs,
            "[keep] Version control: status, discard (drop staged patches), diff, commit, log, "
            "checkout, branch, revert (undo a commit), bisect, blame, merge. Commits run check "
            "first.",
            mutates=True,
        ),
        ToolSpec(
            "export",
            ExportArgs,
            "[keep] Export the working tree: a patch (the changed tensors only, the shippable "
            "unit), a merged checkpoint, a PEFT adapter, GGUF or the commit bundle. Exports "
            "are written outside the lab and kept for the user.",
        ),
        ToolSpec(
            "run",
            RunArgs,
            "[keep] Run a Python script in the lab with the SDK preloaded (no network, no "
            "secrets). You get the end of its output; the full output is saved and read page by "
            "page with output=<id> page=N.",
            mutates=True,
        ),
        ToolSpec(
            "jobs",
            JobsArgs,
            "[keep] Run a long call (test, run, export, generate, check, trace) in the "
            "background: start returns a job id at once; status shows each job's progress; "
            "collect returns a finished job's result as the call itself would; cancel stops "
            "one. A direct call stops after an hour; a job does not. Other calls wait while a "
            "job runs, since the lab runs one call at a time.",
            lab=False,
            mutates=True,
        ),
    ]
}


def _inline(schema: dict[str, Any]) -> dict[str, Any]:
    """Resolve ``$ref``/``$defs`` so every provider accepts the schema."""
    defs = schema.get("$defs", {})

    def walk(node: Any) -> Any:
        if isinstance(node, dict):
            if "$ref" in node:
                name = node["$ref"].rsplit("/", 1)[-1]
                return walk(copy.deepcopy(defs[name]))
            return {k: walk(v) for k, v in node.items() if k != "$defs"}
        if isinstance(node, list):
            return [walk(v) for v in node]
        return node

    out: dict[str, Any] = walk(schema)
    out.pop("title", None)
    return out


def mcp_tools() -> list[dict[str, Any]]:
    return [
        {"name": t.name, "description": t.description, "inputSchema": t.schema()}
        for t in TOOLS.values()
    ]


def anthropic_tools() -> list[dict[str, Any]]:
    return [
        {"name": t.name, "description": t.description, "input_schema": t.schema()}
        for t in TOOLS.values()
    ]


def openai_tools() -> list[dict[str, Any]]:
    """Responses API function tools."""
    return [
        {"type": "function", "name": t.name, "description": t.description, "parameters": t.schema()}
        for t in TOOLS.values()
    ]


def gemini_tools() -> list[dict[str, Any]]:
    """google-genai function declarations (full JSON Schema via ``parameters_json_schema``)."""
    return [
        {"name": t.name, "description": t.description, "parameters_json_schema": t.schema()}
        for t in TOOLS.values()
    ]
