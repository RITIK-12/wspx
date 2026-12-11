"""``wspx.toml``: project configuration (design §4.4).

Spend limits are deliberately *not* configurable here. Agents can edit files,
so limits live server-side in the gateway's ledger and change only through the
user's CLI or UI.
"""

from __future__ import annotations

import re
import tomllib
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, ValidationError, model_validator

from wspx.errors import ConfigError

CONFIG_FILENAME = "wspx.toml"

_DURATION_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(ms|s|m|h|d)")
_DURATION_UNITS = {"ms": 0.001, "s": 1.0, "m": 60.0, "h": 3600.0, "d": 86400.0}


def parse_duration(value: str | float | int) -> float:
    """Parse ``"15m"``, ``"1h30m"``, ``"90s"`` or a number of seconds into seconds."""
    if isinstance(value, bool):
        raise ValueError("duration must be a string or a number of seconds")
    if isinstance(value, int | float):
        if value < 0:
            raise ValueError("duration must not be negative")
        return float(value)
    text = value.strip().lower().replace(" ", "")
    if not text:
        raise ValueError("empty duration")
    pos = 0
    total = 0.0
    for match in _DURATION_RE.finditer(text):
        if match.start() != pos:
            break
        total += float(match.group(1)) * _DURATION_UNITS[match.group(2)]
        pos = match.end()
    if pos != len(text):
        raise ValueError(f"invalid duration {value!r}; use e.g. '90s', '15m' or '1h30m'")
    return total


def format_duration(seconds: float) -> str:
    """Render seconds compactly: ``900`` → ``"15m"``, ``5400`` → ``"1h30m"``."""
    if seconds < 1:
        return f"{round(seconds * 1000)}ms"
    remaining = round(seconds)
    parts = []
    for unit, size in (("d", 86400), ("h", 3600), ("m", 60), ("s", 1)):
        count, remaining = divmod(remaining, size)
        if count:
            parts.append(f"{count}{unit}")
    return "".join(parts) or "0s"


Duration = Annotated[float, BeforeValidator(parse_duration)]


class _Section(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ProjectSection(_Section):
    name: str | None = None
    """Shown next to its sessions; defaults to the project directory's name."""
    exclude: list[str] = Field(default_factory=list)
    """Paths kept out of the upload to the lab (``.dockerignore`` patterns), on top of
    the defaults: version control, virtualenvs, caches, stores and weight files."""


class ModelSection(_Section):
    id: str | None = None
    revision: str | None = None
    dtype: Literal["bfloat16", "float16", "float32", "auto"] = "bfloat16"
    trust_remote_code: bool = False
    attn_implementation: str | None = None
    """transformers' attention kernel, e.g. ``"sdpa"``, ``"eager"``, ``"flash_attention_2"``."""
    experts_implementation: str | None = None
    """transformers' mixture-of-experts kernel, e.g. ``"grouped_mm"`` or ``"eager"`` (on
    Inkling the default ran about 3x faster than the per-expert loop)."""
    quant_scales: Literal["refit", "keep"] = "refit"
    """For a checkpoint stored quantized: edits re-fit the scales of the blocks they touch,
    or keep each block's scale and change only its codes."""
    code: str | None = None
    """Custom architecture, e.g. ``"git+https://…#pkg.module:Class"`` or ``"pkg.module:Class"``."""


_TOOL_NAME = r"^[a-zA-Z][a-zA-Z0-9_-]{0,47}$"


class ProjectTool(_Section):
    """A tool of the project's own for the driver: a Python function run in the lab."""

    name: str = Field(pattern=_TOOL_NAME)
    call: str = Field(pattern=r"^[^:]+\.py:[A-Za-z_][A-Za-z0-9_]*$")
    """``path/to/file.py:function``, relative to the project. The function takes the
    arguments as a dict and returns text or a JSON-ready dict; ``wspx.session()`` is the lab."""
    description: str = ""
    parameters: dict[str, Any] = Field(default_factory=lambda: {"type": "object"})
    """JSON Schema of the arguments."""


class McpServer(_Section):
    """A remote MCP server whose listed tools the driver may call (through the control plane,
    which holds its token: the driver never does)."""

    name: str = Field(pattern=r"^[a-zA-Z][a-zA-Z0-9-]{0,23}$")
    url: str = Field(pattern=r"^https?://")
    allow: list[str] = Field(min_length=1)
    """The server's tools offered to the driver; nothing else is."""
    token: bool = False
    """Send ``Authorization: Bearer`` with the token stored by ``wspx keys set mcp:<name>``."""


Effort = Literal["minimal", "low", "medium", "high", "xhigh", "max"]
"""How hard the driver model thinks; each provider takes the nearest it offers."""


class DriverSection(_Section):
    model: str | None = None
    effort: Effort = "high"
    """The driver model's reasoning effort (``wspx new --effort``)."""
    deny_tools: list[str] = Field(default_factory=list)
    """Tools the driver is not offered and may not call, e.g. ``["run", "export"]``."""
    images: Literal["auto", "off"] = "auto"
    """``off`` for a driver model without image input: images reach it as placeholders."""
    tools: list[ProjectTool] = Field(default_factory=list)
    """The project's own tools (``[[driver.tools]]``): an evaluator, a data browser, a scorer."""
    mcp: list[McpServer] = Field(default_factory=list)
    """Remote MCP servers (``[[driver.mcp]]``) and the tools of theirs the driver may call."""


class VllmSection(_Section):
    """The vLLM engine (``[lab] engine``, the default where vLLM serves the model), run next
    to the lab on the same machine."""

    memory: float | None = Field(default=None, gt=0, lt=1)
    """Share of its GPU vLLM may use (weights, KV cache, graphs). Unset: planned at start
    from what transformers already holds on that GPU."""
    max_model_len: int = Field(default=8192, ge=256)
    """Longest prompt plus answer, in tokens; it sets the KV cache vLLM reserves."""
    max_num_seqs: int = Field(default=64, ge=1)
    """Sequences decoded at once (continuous batching)."""
    speculative: bool = False
    """Use the checkpoint's draft heads (MTP), reporting their acceptance rate."""
    args: list[str] = Field(default_factory=list)
    """Further engine arguments, as on the ``vllm serve`` command line."""
    agreement_prompts: int = Field(default=4, ge=0, le=32)
    """Canary prompts compared between transformers and vLLM: greedy answers when the lab
    starts, and the first token after every push."""
    check_pushes: bool = True
    """Check every push of edited weights on the canary (text, and an image on a vision
    model): vLLM must move from the base as transformers did. A push that fails it is
    reported, and tests, evals and scripts refuse to generate on those weights. One forward
    pass per canary on each engine (transformers streams a weightless lab's checkpoint a
    layer at a time: seconds on a large model)."""
    max_disagreement: float = Field(default=0.05, gt=0)
    """First-token KL between the engines on the canary above which (and above five times
    their disagreement on the base weights) they are taken not to serve the same weights."""
    sleep_for_probes: Literal["auto", "always", "never"] = "auto"
    """vLLM's GPU memory for probes (trace, activations, contrast, attention, patch): ``auto``
    puts vLLM to sleep (its weights to host memory, its KV cache freed) when a probe runs out
    of GPU memory, and retries; ``always`` before every probe; ``never`` leaves it awake
    (and starts vLLM without sleep mode). Waking takes seconds; edits pushed stay."""
    batch_invariant: bool = False
    """vLLM's batch-invariant kernels (``VLLM_BATCH_INVARIANT=1``): a request's logits do not
    depend on what else is in its batch, so an item samples the same in a batch of 1 and of
    400. Slower, and only where this vLLM build has such kernels for the model's layers."""


GpuCount = Annotated[int, Field(ge=1, le=64)]


class OmniSection(_Section):
    """vLLM-Omni, when it renders a diffusion pipeline: how it renders faster and fits the
    GPU. Renders made under other settings are kept apart, except for ``offload``, which
    moves weights and leaves the frames as they are."""

    offload: Literal["auto", "none", "model", "layer"] = "auto"
    """Weights kept in host memory while they are not in use. ``model``: only the component
    running is on the GPU (one Wan2.2 expert at a time; the text encoder and VAE between
    them), seconds a render. ``layer``: one block at a time, slow, for a component too big
    for the GPU. ``auto``: ``model`` when the pipeline's weights take more than 60% of the
    GPU, ``none`` otherwise, and one step further when a render runs out of GPU memory
    (vLLM-Omni restarts and the render runs again)."""
    cfg_batching: bool = True
    """Both guidance branches (prompt and negative prompt) as one batched denoiser call on
    pipelines vLLM-Omni batches them for (Wan2.2): one call a step instead of two."""
    cfg_parallel: GpuCount | Literal["auto"] = "auto"
    """GPUs the guidance branches run on: ``auto`` is 2 when the lab has two GPUs or more
    and every render preset uses guidance, 1 otherwise."""
    sequence_parallel: GpuCount | Literal["auto"] = "auto"
    """GPUs each denoiser call is split over (Ulysses sequence parallelism): ``auto`` is
    the lab's GPUs left after ``cfg_parallel``, or the most of them that divides the
    attention heads."""
    cache: Literal["none", "cache_dit"] = "none"
    """``cache_dit`` reuses a block's output from the step before when it barely changes
    (Cache-DiT): faster, and approximate. Its settings go in ``cache_config``."""
    cache_config: dict[str, Any] = Field(default_factory=dict)
    compile: bool = True
    """torch.compile on the denoiser's blocks, done at the first render of each size."""
    vae_tiling: bool = False
    """Decode frames tile by tile: less GPU memory for large videos, seams possible."""
    options: dict[str, Any] = Field(default_factory=dict)
    """More ``Omni(...)`` arguments, as vLLM-Omni names them; they win over the above."""


class LabSection(_Section):
    engine: Literal["auto", "hf", "vllm", "vllm-omni"] = "auto"
    """What generates: ``generate``, test suites, check's smoke prompts and ``run`` scripts'
    batches. ``vllm`` serves the lab's weights and takes every edit as it is made, so what is
    tested is what vLLM serves; ``hf`` is transformers in the lab. ``auto`` is vLLM wherever
    it can serve the model (a GPU, an architecture this vLLM has, and weights wspx can write
    edits in) and transformers otherwise, saying why. Probes (trace, activations, contrast,
    grep) always use transformers. A diffusion pipeline renders on ``vllm-omni`` (``auto``:
    where it is installed and there is a GPU) or with Diffusers in the lab (``hf``)."""
    vllm: VllmSection = Field(default_factory=VllmSection)
    omni: OmniSection = Field(default_factory=OmniSection)
    device: str = Field(default="auto", pattern=r"^(auto|cpu|mps|cuda(:\d+)?)$")
    """Where transformers holds the lab's model: ``auto`` is CUDA, then Apple's MPS, then
    the CPU; or ``cpu``, ``mps``, ``cuda``, ``cuda:N``. ``WSPX_DEVICE`` overrides ``auto``."""
    cpu: float | None = Field(default=None, gt=0)
    """CPU cores reserved for the lab (transformers decoding is CPU-bound: one kernel launch
    per op per token). Unset: 4 with a GPU, Modal's default without."""
    memory: int | None = Field(default=None, gt=0)
    """Memory reserved for the lab, in MiB. Unset: Modal's default."""
    packages: list[str] = Field(default_factory=list)
    """Python packages installed into the lab image when it is built (the lab itself stays
    offline), e.g. ``["scikit-learn==1.8.0"]``."""
    gpu: str | None = None
    """``None`` runs on CPU; otherwise a Modal GPU spec such as ``"H100"`` or ``"H100:8"``."""
    grace: Duration = 15 * 60
    """How long an idle lab keeps its GPU before it is released."""
    keep_warm: Literal["auto", "always"] = "auto"
    max_gpu_time: Duration | None = None
    """GPU time a session may use over all its labs, load time included; then its driver and
    lab stop."""
    trace_records: int = Field(default=200, ge=1, le=100_000)
    """The open model's exchanges shown per tool call in the trace (every one is kept in
    full, for the UI to load)."""
    trace_chars: int = Field(default=8000, ge=200, le=1_000_000)
    """Characters shown per prompt or output in the trace: its start and its end."""
    output_chars: int = Field(default=12_000, ge=2_000, le=200_000)
    """Characters of a tool's answer the driver gets. A ``run`` script's full output is kept
    and paged (``run output=<id> page=N``)."""


class LoopGuardSection(_Section):
    """Repetition detection. Never looks at duration, turn count or spend (§5.14.4)."""

    enabled: bool = True
    repeat_threshold: int = Field(default=3, ge=2)
    window: int = Field(default=10, ge=2)


class CheckSection(_Section):
    max_rel_norm: float = Field(default=0.5, gt=0)
    """A relative norm change above this is a warning (W201); below it, check reports the
    number only. What an edit does to the model is measured on the canary (W301)."""
    max_canary_kl: float = Field(default=0.10, gt=0)
    max_denoiser_rel: float = Field(default=0.10, gt=0)
    """A diffusion model's canary: the predicted noise's relative change against the base on
    the recorded denoiser calls (W304 above this)."""
    subulp_error_at: float = Field(default=0.5, gt=0, le=1)
    warn_dense_fraction: float = Field(default=0.05, gt=0, le=1)
    max_ppl_increase: float = Field(default=0.10, gt=0)
    min_quant_survival: float = Field(default=0.25, ge=0, le=1)
    """An edit to a tensor stored quantized is refused when the change served keeps less
    than this share of it along its direction (rounding noise does not count)."""


class TestsSection(_Section):
    paths: list[str] = Field(default_factory=lambda: ["wtests/"])
    """Suite folders. Tools cannot read files in them, so a suite's answers stay hidden."""
    prompts: str = "prompts/"
    """Stored prompts tools may use: ``{"item": "<set>/<n>"}`` is line n of ``<set>.jsonl`` here."""


class PolicySection(_Section):
    protected_branches: list[str] = Field(default_factory=lambda: ["main"])


class RenderPreset(_Section):
    """One named way to render a diffusion model (``render --preset``): what a pipeline
    does not take (frames, for an image model) is left out of its call."""

    width: int = Field(default=480, ge=16, le=4096)
    height: int = Field(default=272, ge=16, le=4096)
    frames: int = Field(default=33, ge=1, le=1025)
    steps: int = Field(default=20, ge=1, le=500)
    guidance: float = Field(default=3.5, ge=0)
    fps: int = Field(default=16, ge=1, le=120)
    seed: int = 0
    """The noise seed (``render --seed`` overrides it)."""
    negative: str = ""
    """A negative prompt, for pipelines that take one."""


def _default_presets() -> dict[str, RenderPreset]:
    return {
        "loop": RenderPreset(),
        "final": RenderPreset(width=832, height=480, frames=81, steps=40),
    }


class WspxConfig(_Section):
    project: ProjectSection = Field(default_factory=ProjectSection)
    model: ModelSection = Field(default_factory=ModelSection)
    driver: DriverSection = Field(default_factory=DriverSection)
    lab: LabSection = Field(default_factory=LabSection)
    loop_guard: LoopGuardSection = Field(default_factory=LoopGuardSection)
    check: CheckSection = Field(default_factory=CheckSection)
    tests: TestsSection = Field(default_factory=TestsSection)
    policy: PolicySection = Field(default_factory=PolicySection)
    render: dict[str, RenderPreset] = Field(default_factory=_default_presets)
    """Named render presets (``[render.loop]``, ``[render.final]``) for diffusion models;
    a project's own are added to these two."""

    @model_validator(mode="after")
    def _keep_default_presets(self) -> WspxConfig:
        missing = {k: v for k, v in _default_presets().items() if k not in self.render}
        if missing:
            object.__setattr__(self, "render", {**missing, **self.render})
        return self

    @model_validator(mode="before")
    @classmethod
    def _normalise(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        if "limits" in data:
            raise ValueError(
                "wspx.toml has no [limits] section: limits are stored server-side so agents "
                "cannot change them. Use `wspx limits set` or the UI."
            )
        guard = data.get("loop_guard")
        if isinstance(guard, str):
            if guard.lower() != "off":
                raise ValueError("loop_guard must be a table or the string 'off'")
            data = {**data, "loop_guard": {"enabled": False}}
        return data

    @classmethod
    def from_toml(cls, text: str, *, source: str = CONFIG_FILENAME) -> WspxConfig:
        try:
            raw = tomllib.loads(text)
        except tomllib.TOMLDecodeError as exc:
            raise ConfigError(f"{source}: {exc}") from exc
        try:
            return cls.model_validate(raw)
        except ValidationError as exc:
            raise ConfigError(_format_validation_error(source, exc)) from None

    @classmethod
    def load(cls, path: str | Path) -> WspxConfig:
        path = Path(path)
        try:
            text = path.read_text(encoding="utf-8")
        except OSError as exc:
            raise ConfigError(f"cannot read {path}: {exc.strerror}") from exc
        return cls.from_toml(text, source=str(path))

    @classmethod
    def discover(cls, start: str | Path | None = None) -> WspxConfig:
        """Load the nearest ``wspx.toml`` at or above ``start``; defaults if there is none."""
        found = find_config(start)
        return cls.load(found) if found else cls()


def find_config(start: str | Path | None = None) -> Path | None:
    here = Path(start or Path.cwd()).resolve()
    for directory in (here, *here.parents):
        candidate = directory / CONFIG_FILENAME
        if candidate.is_file():
            return candidate
    return None


def _format_validation_error(source: str, exc: ValidationError) -> str:
    lines = [f"{source}: invalid configuration"]
    for err in exc.errors():
        where = ".".join(str(p) for p in err["loc"]) or "(root)"
        msg = err["msg"].removeprefix("Value error, ")
        lines.append(f"  {where}: {msg}")
    return "\n".join(lines)
