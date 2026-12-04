---
name: wspx
description: Edit, test and version-control model weights with wspx. Use when the task is to find, change or evaluate what a neural network's weights do (directions, neurons, heads, experts), or to commit, compare, merge or export weight edits.
---

# Editing weights with wspx

wspx gives you, for a model's weights, what code has: grep, a compiler, tests,
git and stack traces. You never read raw numbers. Tools return addresses,
statistics and handles; heavy computation happens next to the weights.

## Workflow

The tools come in groups; each description starts with its group.

1. **[map] arch** — read this first. It is compiled when the model loads, from the
   module tree and a traced forward pass, never guessed: the layer stack, how many
   times each layer runs (a looped model's shared layers run more than once), the
   layer types, what sits before and after the stack, experts, routers and the
   model's config. `arch L9` (or any key or glob) lists those tensors with their
   kind, shape, input and output axes, expert count and run count.
2. **[inspect] show / grep** — arithmetic on the weights, no forward pass.
   - `grep 'writes(" Wait") > 0.3' --in 'L*.mlp.down_proj'` ranks the units that
     write a token; expert tensors are split per expert.
3. **[probe] generate / trace / activations / contrast / attention / patch** — these
   run the model.
   - `trace` shows the logit lens over each layer call's output in run order (a
     looped layer gets a row per pass, `L6@2`), the experts routed on each call,
     and top writer units; `--vs` diffs two commits; a reference input gives an
     attribution "stack trace".
   - `activations` ranks the input features of matrices by how strongly they fire
     on prompts.
   - `contrast` builds a direction from two prompt sets and lists its top writers.
   - `attention --layer L6@2` shows each head's keys on one pass (sinks included);
     `patch` runs a prompt with one site's output replaced by another pass's (or
     another prompt's), e.g. `--source resid.L6@1 --target resid.L6@3`.
4. **[edit] edit / check** — stage an op (`project_out`, `ablate`, `scale`,
   `bake_steer`, `rank_one_write`, `transplant`, `fit_write` to fit a rank-k change
   to input/output pairs, `fit_lowrank` to learn low-rank changes on several layers
   and on selected experts (`…experts.down[70]`) from prompts (image chats too) and
   completions, `placebo` for a control, …), checked statically
   and numerically before it is staged; then `check` it: KL against the base on a
   canary (and an image canary on a vision-language model), perplexity, degenerate
   output and, with vLLM, whether vLLM took the edit (E111 if not: tests then
   refuse to run). `arch` lists what each precision does to each stored format
   (quantized experts are re-encoded in their format, with the share kept reported).
5. **[keep] test / compare / vcs / export** — `test --vs base` for paired deltas;
   `compare` gives the change against the parent with its CI, flips and categories,
   and `--null 3` the noise band of three placebo edits: a change inside the band
   is noise. Benchmarks run `--size small` for screening and `--samples k`. Commits
   run check first. `vcs discard` drops staged patches; `vcs revert` undoes a
   commit (exactly). Use branches for experiments, `vcs diff` and `vcs bisect`
   when something regresses. A `run` script's full output is paged with
   `run output=<id> page=N`.

## Keys and handles

- Every tensor has an exact key from the module tree: `L9.self_attn.o_proj` is
  layer 9's `self_attn.o_proj.weight` (`L<n>` is the n-th child of the layer
  stack; `.weight` is dropped, `.bias` is kept). `embed` and `unembed` are the
  model's input and output embeddings, and `final_norm` the norm before the
  unembedding. Outside the stack a key is the parameter name. Raw parameter names and globs (`L*.mlp.experts.*`, `L6-17.*`) always work.
- Slices pick units: `L9.mlp.down_proj[:, 812]`, `embed[" Wait"]`, and
  `L9.mlp.experts.down_proj[3]` for expert 3. `L9` alone is the whole layer.
- Every result names the exact key it touched. Short names such as `L9.mlp.down`
  are accepted only where `arch` lists them (checked against the module tree).
- An edit to a layer that runs several times changes every pass, since the passes
  share the tensor. Probes address a pass as `L6@2`: trace has a row per pass,
  `activations --in 'L6@2.self_attn.o_proj'` ranks that pass (without `@k` it
  averages them), and `contrast --layer L6@2` reads it.
- Handles name results: `@r1:<slug>` (result sets), `dir:<name>` (directions),
  `p_…` (patches), `t_…` (traces), commits and branches. Pass handles instead of
  copying data, e.g. `edit project_out dir:loop L19.mlp.down_proj cols=@r1`.
- `arch --handles` lists every live handle with what it holds. Trust the id,
  not your memory of what it was.

## Image and video prompts

On a vision-language model, every tool that takes a prompt (`generate`, `trace`,
`contrast`, `activations`) also takes chat messages with images or video:
`{"messages": [{"role": "user", "content": [{"type": "image", "image": "prompts/a.png"},
{"type": "text", "text": "..."}]}]}`. A video is a file or a list of frames:
`{"type": "video", "video": "clip.mp4"}`. Stored prompts are referenced as
`{"item": "<set>/<n>"}`; `arch` lists the sets. A trace of an image prompt reads
the last token, so put the question last.

## Rules

- Never dump weight values; ask for summaries. Raw values are capped.
- Run `check` before committing, and read the diagnostics. Every diagnostic
  lists fixes: apply one rather than retrying the same edit. `W203` (sub-ULP
  loss) means the change is too small for the stored dtype; `E105` means the
  edit changed nothing.
- Measure behaviour with paired tests (`test --vs`), not single runs.
- Held-out and blind suites return aggregates only. Never try to read their items,
  outputs or answers, or to infer them; files in the test folders are not readable.
- If you are told something is repeating, it will not change by repeating it:
  change the approach.
- Keep edits small and targeted; prefer low-rank edits on writers.
