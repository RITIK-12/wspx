# wspx

[![PyPI](https://img.shields.io/pypi/v/wspx)](https://pypi.org/project/wspx/)

An agentic harness for weight space programming.

wspx gives an AI agent (or you) the tools to change a model's weights the way it
changes code: search them, make targeted edits, check each edit, run tests
against the base, and commit or revert. The agent can be Claude, GPT or Gemini,
through their APIs or their own CLIs. It runs in your own
[Modal](https://modal.com) account with your own provider keys.

## Install

From [PyPI](https://pypi.org/project/wspx/):

```bash
pip install wspx
```

## Set up

Once per machine and account:

```bash
wspx login                  # link your Modal account
wspx keys set anthropic     # or openai, gemini, hf
wspx deploy
```

Keys are stored as secrets in your Modal account and shared by every project
and session. `wspx keys list` shows which are set and checks that each works;
`wspx keys rm <provider>` removes one.

Or on your own machine (Linux, macOS or Windows):

```bash
pip install "wspx[all]"
wspx up                     # installs the vLLM build that fits this machine (asking first), opens the UI
wspx keys set anthropic     # kept in this machine's keychain
```

`wspx up` runs the control plane, the gateway and each session's lab on this
machine. `wspx engines list` shows the vLLM build that fits it (CUDA, ROCm, the
CPU build or vLLM-Metal on Apple silicon), and vLLM-Omni for diffusion models on
Linux GPUs, and `wspx engines install` installs them; elsewhere transformers
generates and Diffusers renders. Locally, drivers cannot use `run` or
project tools unless you start with `--allow-run`, and a lab whose model will not
fit beside a leader served on this machine (Ollama, LM Studio) says so as it
starts. `wspx use local` and
`wspx use cloud` switch the CLI between the two.

## Projects

A project is a directory with a `wspx.toml`. Sessions started inside it take
their defaults from it, and its files (test suites, prompt sets, scripts) are
uploaded to the session's lab.

```bash
mkdir loops && cd loops
wspx init --model Qwen/Qwen3-0.6B --driver anthropic:claude-opus-5-5 --gpu L4
wspx new "The model loops on 'Wait'. Find the direction responsible and remove it without hurting math."
wspx open                   # watch the session in the browser
```

`wspx sessions` lists the project's sessions (`--all` for every project). Each
project has its own current session, which the commands below act on; pass
`--session` to pick another. `wspx new --name … --experiment … --tag …` labels a
session (`wspx sessions rename` and `tag` change it later; the UI groups sessions
by experiment). `wspx sessions continue --hours 2` keeps going in the same
session, with more GPU time, the project's files uploaded again and the driver
restarted with its last report; `--from <commit>` continues from a commit.
`wspx sessions fork --from <commit>` starts a child session on a branch of its own.

A session keeps two traces from its start. The leader trace is the driver
model's: its prompt, each turn's reasoning, text and token counts, and every
tool call with its full result. The open model trace is the open-weight
model's: every prompt it was given, as it saw it after the chat template, and
what it wrote back, split into reasoning, tool calls and answer, with the
weights it ran on. Held-out and blind suite items appear there too, so it is
shown to you only, never to the driver. `wspx sessions export` writes
`leader.jsonl`, `leader.md`, `open-model.jsonl`, `open-model.md` and
`session.json`; the UI's Traces tab shows both, one tab each.

## Commands

Every tool the agent has is also a command:

```bash
wspx arch
wspx arch L19
wspx grep 'writes(" Wait") > 0.3' --in 'L*.mlp.down_proj' --top 5
wspx contrast data/loops.jsonl data/clean.jsonl --name loop
wspx edit project_out direction=dir:loop 'targets=["L15.mlp.down_proj","L19.mlp.down_proj"]' cols=@r1
wspx check
wspx test --vs base
wspx vcs commit -m "Project out the loop direction in L15/L19 down_proj"
```

| Group | Tool | Does |
|---|---|---|
| map | `arch` | The model's map: layer stack, how many times each layer runs, layer types, experts, config; with a scope, its tensors |
| inspect | `show` | Stats, histogram, spectrum and vocabulary of a slice |
| inspect | `grep` | Ranks weight units by an expression (no forward pass) |
| probe | `generate` | Samples from the current weights |
| probe | `render` | A diffusion model's video (or image) at a preset and seed, with a contact sheet and keyframes |
| probe | `trace` | Logit lens per layer call (each pass of a looped layer), routed experts and top writers; diff (`--vs`) and attribution traces |
| probe | `activations` | Ranks input features by how strongly they fire on prompts |
| probe | `contrast` | A direction from two prompt sets, and its top writers |
| probe | `attention` | Each head's attention on one pass of a layer (`L9@2`): strongest keys, sink share, entropy |
| probe | `patch` | Activation patching: one site's output (another pass, another prompt) in place of another's |
| edit | `edit` | Stages `ablate`, `set`, `scale`, `project_out`, `bake_steer`, `rank_one_write`, `transplant` (`source="base"` restores weights), `fit_write` (a rank-k change fitted to input/output pairs), `fit_lowrank` (low-rank changes on several layers by gradient steps), `concept_remap` (a diffusion model reads one phrase as another) or `placebo` (a random control edit) |
| edit | `check` | Static, numeric and smoke diagnostics, each with suggested fixes; with vLLM, whether vLLM took the edit |
| keep | `test` | Test suites, paired against another revision, at a size, with samples per item and a null band |
| keep | `compare` | The paired change between two weight states: CI, items fixed and broken, per category, against the null band |
| keep | `vcs` | `status`, `discard`, `diff`, `commit`, `log`, `checkout`, `branch`, `revert`, `bisect`, `blame`, `merge` (strategies include `orthogonalize`) |
| keep | `export` | A patch (the changed tensors only), merged safetensors, PEFT adapter, GGUF or a portable bundle |
| keep | `run` | A Python script in the lab, with the SDK loaded |

Every tensor has an exact key from the model's module tree: `L19.mlp.down_proj`
is the `mlp.down_proj.weight` of the layer stack's 19th child, `embed` and
`unembed` are the input and output embeddings, and anything outside the stack is
named by its parameter name. Slices pick units (`L19.mlp.down_proj[:, 8812]`,
`L12.mlp.experts.up_proj[5]` for expert 5, `embed[" Wait"]`), and raw parameter
names and globs work too. Results come back as handles (`@r1`, `dir:loop`,
`p_8f2a91c0`) that later commands accept.

## Drivers

The agent that works in a session is its driver, set with `--driver` or in
`wspx.toml`:

| Driver | Runs |
|---|---|
| `anthropic:<model>` | Claude, through the Messages API |
| `openai:<model>` | GPT, through the Responses API |
| `google:<model>` | Gemini, through the Gemini API |
| `hf-router:<repo>` | an open model, through Hugging Face Inference Providers |
| `openai-compatible:<name>#<model>` | an open model on your own server: `wspx keys set compat:ollama` (or `lmstudio`, `llamacpp`, `vllm`, `sglang`, any name with `--url`) |
| `claude-code:<model>` | Claude Code, headless on Modal |
| `codex:<model>` | Codex CLI, headless on Modal |
| `gemini-cli:<model>` | Gemini CLI, headless on Modal |

With `--hours`, a driver that stops early is told how much time is left and
keeps going (`wspx new --driver gemini-cli:gemini-3-pro --hours 2 "…"`);
`--effort` sets how hard it thinks (`minimal` to `max`, default `high`). An agent
CLI gets wspx's tools only and is stopped if it answers with another model.
Every driver's requests go through wspx's gateway, so your limits apply, and its
messages, reasoning and token use are the session's leader trace.

To drive a session from an agent on your own machine instead:

```bash
wspx connect claude         # or: wspx connect codex, wspx connect gemini
```

Adds the wspx MCP server, the wspx skill, and hooks that record the agent's
steps in the session trace. For Gemini CLI it writes `.gemini/settings.json`
and a wspx section in `GEMINI.md`; only calls to wspx's tools reach the trace.

## Python

With a GPU (or a small model on CPU) the lab can run in your own process:

```bash
pip install "wspx[lab]"
```

```python
import wspx

m = wspx.session("Qwen/Qwen3-0.6B", store="./wspx-store")
hits = m.grep('writes(" Wait") > 0.3', scope="L*.mlp.down_proj", top=50)
d = m.contrast("data/loops.jsonl", "data/clean.jsonl", name="loop")
p = m.edit.project_out(d, ["L15.mlp.down_proj", "L19.mlp.down_proj"], cols=hits)
print(m.check(p).summary())
print(m.commit("Project out the loop direction"))
```

## Tests

Suites live in `wtests/`, as Python or YAML:

```python
from wspx.testing import expect, load_jsonl, suite


@suite(split="dev")
def math_finishes(model):
    for item in load_jsonl("data/math_dev.jsonl"):
        out = model.generate(item["prompt"], max_tokens=4096)
        yield expect.regex(out, item["answer_regex"])
```

A benchmark extends `wspx.testing.Benchmark`: it gives its items, how an item
becomes a prompt, how an answer is read and scored, and each item's category.

```python
from wspx.testing import Benchmark


class Capitals(Benchmark):
    name = "capitals"
    temperature = 0.7

    def items(self):
        return load_rows()  # each {"id", "prompt", "label", "category"}

    def score(self, item, answer):
        return float(item["label"] in answer)
```

`wspx test capitals --size small --samples 4` runs its first 20 items (`subset`
is 100, `full` all) with four answers each, each sampled with a seed of its own.
Benchmarks are also found under the `wspx.evals` entry point. With
`labels = "external"`, the items carry no labels: `wspx evals labels set capitals
labels.jsonl` gives them to the control plane, which grades the lab's answers, so
nothing in the lab can read them. `wspx evals post run.json` adds results from a
scorer of your own.

`wspx test --vs <revision>` runs them item by item against another revision and
reports confidence intervals. `--null 3` adds three placebo edits (random
directions on the same tensors, at the same canary KL) to show how far noise
alone moves the score; `wspx compare <suite>` gives the paired change against
the parent with that band. Suites with `split="heldout"` show the agent only
aggregate scores. `@suite(blind=True)` does the same for a suite the agent may run
as often as it likes. A check's `group` (say, the class) adds a pass rate per
group and balanced accuracy. The built-in `canary` and `regression` suites need no
data.

Tools cannot read files in the test folders, so a suite's answers stay with the
suite. Prompts the agent may use go in `prompts/<set>.jsonl`, one per line, and
are referenced as `{"item": "<set>/<n>"}`.

On vision-language models, prompts can carry images and video as chat messages:

```python
q = {
    "messages": [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": "prompts/frame.png"},
                {"type": "text", "text": "Is the cup on the plate?"},
            ],
        }
    ]
}
out = model.generate(q, max_tokens=64)
answers = model.generate_many([q] * 8, max_tokens=64, watch=["yes", "no"])
```

A video is `{"type": "video", "video": "clip.mp4"}` or a list of frame files.
`generate_many` batches greedy answers and records the log-probability of the
watched tokens at each step.

On diffusion models, a suite renders and a judge model looks at the frames:

```python
@suite(split="dev")
def anime_look(model):
    r = model.render("a girl turns and smiles", image="prompts/girl.png")
    yield expect.judge_media(r, "Flat anime shading and clean line art in every frame")
    yield expect.true(r.frozen < 0.2, "few frozen frame pairs")
```

A render's `motion` (mean change between frames), `frozen` (share of frame
pairs that barely change) and `flicker` come from its frames. The judge is shown
the contact sheet and keyframes; `--null` sizes its placebo edits by how much
they change the denoiser's predictions.

## Export

```bash
wspx export                      # a patch: the changed tensors and a manifest
wspx export --kind merged --name full
wspx export get <name>           # download it
wspx apply base/ patch/ out/     # the base checkpoint with the patch in it
wspx export --hf-repo you/name   # also push it to the Hub (private; asks you to confirm)
```

Exports run outside the lab, on Modal, and are kept for you. A patch holds the
changed rows of the checkpoint tensors an edit touched, in the checkpoint's own
format, and `wspx apply` writes what a merged export would.

## Configuration

`wspx.toml`, all sections optional:

```toml
[project]
name = "loops"
exclude = ["data/raw"]      # kept out of the upload, on top of .git, venvs, caches and weights

[model]
id = "Qwen/Qwen3-0.6B"
dtype = "bfloat16"
quant_scales = "refit"      # stored NVFP4/MXFP8: edits are written in that format; or "keep"
experts_implementation = "grouped_mm"   # and attn_implementation, passed to transformers

[driver]
model = "anthropic:claude-opus-5-5"
effort = "high"             # minimal, low, medium, high, xhigh or max
deny_tools = ["run"]        # tools the agent is not offered
images = "auto"             # "off" for a model without image input

[[driver.tools]]            # the project's own tool, run in the lab
name = "score"
call = "tools/score.py:score"
description = "Score answers against the held-out labels"

[[driver.mcp]]              # a remote MCP server; only the tools in `allow` are offered
name = "papers"
url = "https://example.com/mcp"
allow = ["search"]
token = true                # `wspx keys set mcp:papers`; the control plane holds it

[lab]
gpu = "L4"
grace = "15m"               # keep the lab warm this long after the session goes idle
max_gpu_time = "2h"         # then the session's agent and lab stop
engine = "auto"             # vLLM, or vLLM-Omni for diffusion, wherever it can serve; or "hf"
device = "auto"             # where the lab computes: cuda, mps (Apple GPUs) or cpu
cpu = 8                     # cores for the lab (default 4 with a GPU)
memory = 65536              # MiB
packages = ["scikit-learn==1.8.0"]   # built into the lab image; the lab stays offline

[lab.vllm]                  # vLLM holds the only copy; the lab reads the checkpoint as it needs it
memory = 0.85               # share of its GPU; unset, all but what the lab keeps there
max_model_len = 8192
check_pushes = false        # compare transformers and vLLM after every push of edited weights

[lab.omni]                  # vLLM-Omni, when it renders a diffusion model
offload = "auto"            # weights in host memory when they crowd the GPU; or "model", "layer", "none"
cache = "cache_dit"         # reuse blocks that barely change between steps: faster, approximate

[render.loop]               # diffusion models; `final` is the other built-in preset
width = 480
height = 272
frames = 33
steps = 20
guidance = 3.5
seed = 0

[check]
max_rel_norm = 0.05
max_canary_kl = 0.10

[tests]
paths = ["wtests/"]
prompts = "prompts/"

[policy]
protected_branches = ["main"]
```

## Spend and safety

wspx sets no spend limits unless you ask for them. Every model call goes
through a gateway in your deployment, which meters it and enforces the limits
you set:

```bash
wspx limits set day dollars 50
wspx limits set session calls 400
wspx usage
```

Sessions that repeat themselves are nudged, then paused. Idle labs are shut
down. To stop everything:

```bash
wspx kill --all             # stop all sessions and halt model calls
wspx kill --hard            # with only your Modal token, even if the deployment is down
wspx resume
```

Labs run in Modal sandboxes with no network access and no secrets; each lab
checks this when it starts and the result is in the session's trace. The gateway
refuses model calls that ask for the provider's own tools (web search, web
fetch, code execution, MCP connectors), so an agent only has wspx's tools.
`wspx new --deny-tool run --max-gpu-time 2h --grace 5m` turns tools off and caps
GPU time for one session.

## Models

Any PyTorch model whose forward pass runs. When a model loads, wspx compiles a
map of it from its module tree and one traced forward pass: the layer stack, how
many times each layer runs, and every tensor's key, kind, shape and axes. `wspx
arch` prints it. Nothing in the map is guessed from names or patterns.

Vision-language checkpoints load with their vision tower and processor, and take
text, image and video prompts.

Diffusers pipelines (a folder or repo with `model_index.json`, such as
`Wan-AI/Wan2.2-I2V-A14B-Diffusers`) load as one model with every component
editable. The main denoiser's keys are bare (`L12.attn2.to_k`); every other
component's carry its name (`transformer_2:L12.attn2.to_k`, `vae:decoder.conv_in`).

```bash
wspx render "a girl turns and smiles" --image prompts/girl.png --preset loop
wspx grep 'prompt("photo") > 0.2' --top 20
wspx trace "a girl turns and smiles" --render '{"image": "prompts/girl.png", "steps": "t0.8-1.0"}'
wspx edit concept_remap 'targets=["*.attn2.to_k","*.attn2.to_v"]' concept=photo to=anime preserve=girl
```

Renders are kept, so the same weights, preset, seed and inputs render once.
`prompt("…")` ranks the rows of the layers that read the text by how they read a
phrase. Probes take `--render`: the images, preset, seed and the denoising steps
to look at (`5`, `0-9`, or `t0.8-1.0` for the noisiest fifth of the schedule).
`trace` adds a preview of the predicted clean frame, `attention` the frame-to-frame
and text-token attention, and `patch` the change at each step.

## Development

```bash
uv sync --extra all --group dev
uv run pytest
uv run ruff check && uv run ruff format --check
uv run mypy
cd ui && npm install && npm run build
```

`wspx deploy` run from a source checkout deploys that checkout.

## License

Apache-2.0, copyright 2026 Ritik Bompilwar. See `LICENSE` and `NOTICE`.

## Citation

If you use wspx in your research, please cite it as:

```bibtex
@misc{bompilwar2026wspx,
  author = {Ritik Bompilwar},
  title = {wspx: An Agentic Harness for Weight Space Programming},
  year = {2026},
  url = {https://github.com/RITIK-12/wspx},
}
```
