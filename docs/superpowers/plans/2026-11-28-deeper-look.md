> Execution status, 30 November 2026: all planned implementation and technical
> reviews are complete; Task 27 recorded its failed export experiment rather
> than shipping an unverified exporter. Task 28 and Guides await the owner
> dependency-licence decision `lab-hny.28.25`. Original step checkboxes below are
> historical planning instructions; the authoritative completion evidence is in
> `../handoff/2026-11-29-deeper-look/final-review-verdict.md` and its linked reports.

# Deeper Look Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Turn the model lab from "watch a model work" into "take it apart, break it, and learn to build one": the arithmetic of a forward pass and of a training step, attribution and ablation, surprise, neurons, a timeline, break-it switches and experiments, run comparison, runnable code, exercises, more data sources, a stack guide, and an OpenAI-compatible chat API.

**Architecture:** Everything is another view of the same checkpoints. The server gains new modules beside the existing ones (`inspect/trace.py`, `inspect/attribution.py`, `inspect/surprise.py`, `inspect/neurons.py`, `training/one_step.py`, `training/experiments.py`, `openai/`, `snippets/`, `lab.py`); the teaching code gains only plain switches and one `edits` argument. The web app gains panels in Explore, views under Runs and Train, a Map page and a Settings page.

**Tech Stack:** As the model lab (Python 3.13, uv, FastAPI, PyTorch, pytest; React, Vite, TypeScript, TanStack Query, Vitest; Playwright). New: `python-multipart` (uploads), `pypdf` (PDF text), NumPy (already present) for the plain-arrays example.

**Spec:** `docs/superpowers/specs/2026-11-28-deeper-look-design.md`, which builds on `docs/superpowers/specs/2026-11-28-model-lab-design.md`. Read both. `docs/architecture.md` and `CONTRIBUTING.md` describe the code as built.

## Global Constraints

- Everything in the model lab plan's Global Constraints still binds: no black boxes in `server/modellab/{model,tokenisers,training}`; comments explain why, shapes at each step, docstrings on public functions; loopback only for incoming connections (Host and Origin checks stay); state is files under the data directory; errors are `LabError(code, message, hint)`; British spelling, sentence case; every web screen has loading, empty and error states, an `ExplainPanel` and (where code exists) a `CodeExcerpt`; styling from tokens only; tests on CPU with no network.
- The lab may connect out only as the direct result of something the person presses, saying what it fetches or sends and where; never on its own. Tests never use the network: outbound fetching is tested against a local HTTP fixture. The end-to-end suite still fails on any request the journey did not ask for.
- **Visualisation libraries are welcome** (owner's instruction, 2026-11-28: use libraries to save effort, and make the visualisations rich). Default choices so the app stays consistent: Observable Plot for charts, D3 modules (`d3-scale`, `d3-shape`, `d3-zoom`, `d3-hierarchy` …) for custom views, and a WebGL library only where the data is too large for SVG or canvas. Any library must be bundled locally (no CDN), permissively licensed and listed in `THIRD-PARTY.md`, loaded lazily where it is large, themed from the design tokens in both themes, and still give a text alternative and keyboard access. Existing hand-made components (`LineChart`, `Heatmap`, `BarList`, `Histogram`) are kept and reused where they already do the job; they are not rewritten for its own sake. The no-black-boxes rule is about the model, tokeniser and training code, not about charts.
- Every value shown is computed from the person's checkpoint and prompt. No illustrative data anywhere.
- `model/gpt.py` and `training/loop.py` must stay as readable as they are. A switch is one plain `if` with a comment on what is left out and why anyone would. If a feature cannot be added plainly it goes in a new file that calls the model's own modules.
- Inspection and all new checkpoint work run on the CPU adapter. No request may take more than about 3 seconds on a Medium model on a laptop CPU; longer work is a background task with progress events.
- New Explore abilities go through the adapter as optional abilities a kind lists (`surprise`, `components`, `neurons`, `timeline`); the Walkthrough and One step are for the hand-written GPT only (`walkthrough`, `one_step`). A panel a model cannot offer is absent with a line saying why.
- Old runs and checkpoints (made before this plan) keep working everywhere they did; a new view that needs something an old checkpoint lacks says what is missing.
- Prompts are sent as token ids wherever ids are available (as Explore does now).
- Full server suite stays under three minutes; anything slower is marked `slow` and excluded by default.
- Commit after each task on branch `claude/friendly-edison-ja2seg`. Commands: `cd server && uv run pytest`; `cd web && pnpm test && pnpm typecheck && pnpm build`; `pnpm --dir e2e exec playwright test --trace off`.

## Review Focus

1. **A prompt or text at the limits** (one token; longer than the context; containing unknown characters; 20,000 tokens pasted into Surprise): each new view states what it did (truncated, windowed, refused with a limit). Tests in Tasks 5, 7, 8.
2. **Switching off everything, or nothing**: ablating nothing returns identical odds; ablating a whole block equals removing it; ablating every component still returns finite odds. Tests in Task 7.
3. **A model trained with a switch off** (no position embeddings, no MLP, no layer norm): every existing and new view still works or says why not (the embeddings panel with no position table; the walkthrough skipping absent steps). Tests in Tasks 1, 5, 7.
4. **Uploads that are not what they claim** (a 200 MB file; a PDF with no text layer; a binary file named `.txt`; a file name with `../`): refused or skipped with a reason, nothing written outside the data directory. Tests in Task 11.
5. **Deleting or queueing while things run** (delete the active run; delete a run whose adapter is in memory; queue three runs and stop the first; restart the server with a queue): clear refusals and a queue that survives. Tests in Tasks 2, 3.

## File Structure

```
server/modellab/
  lab.py                      public helpers for snippets and examples
  model/gpt.py                + switches on GPTConfig, + `edits` on forward, + step anchors
  model/edits.py              Edits: which component outputs to replace, and how
  training/loop.py            + snapshots, + clipping/warm-up off
  training/one_step.py        one training step taken apart
  training/experiments.py     the guided-experiment catalogue; queueing a pair
  training/worker.py, runs.py + queue, delete, disk use, snapshots, experiment tags
  kinds/base.py, gpt_kind.py  + abilities, component outputs, switches as fields
  inspect/trace.py            the forward pass as ordered steps
  inspect/attribution.py      direct contribution per component
  inspect/surprise.py         per-token loss over any text
  inspect/neurons.py          top-activating passages index (background task)
  inspect/timeline.py         one head's row / aligned vocab map across snapshots
  datasets/sources.py         folder, upload and pasted sources; HTML and PDF text
  openai/routes.py            /v1/models, /v1/chat/completions
  settings.py                 small persisted settings (the API switch)
  snippets/                   templates.py, routes.py
examples/                     runnable scripts, incl. attention_numpy.py
exercises/                    stubs + tests; solutions are the lab's own code
web/src/features/
  explore/  Walkthrough, Attribution, Surprise, Neurons panels
  runs/     OneStep, Timeline, CompareRuns, experiment page, delete
  train/    switches, snapshots and disk, Experiments
  datasets/ sources (folder, upload, paste), statistics
  map/      the stack page          settings/  the API switch
docs/       concepts/*, experiments.md, build-your-own.md, the-stack.md, updates
```

Shared shapes (Python; mirrored in `web/src/api/types.ts` by the web task that first uses each):

```python
Component = {"kind": "embed" | "head" | "mlp", "layer": int | None, "head": int | None}   # "embed" has no layer
Ablation  = {"components": list[Component], "mode": "zero" | "mean"}                      # a block = all its heads + its mlp
TraceStep = {"id": str, "title": str, "formula": str, "layer": int | None, "head": int | None,
             "excerpt": str, "line": int, "inputs": list[Value], "output": Value, "note": str}
Value     = {"name": str, "shape": list[int], "kind": "vector" | "matrix" | "scalar",
             "values": list, "row": int | None, "labels": list[str] | None}
```

---

### Task 1: Break-it switches in the model and loop

**Files:** Modify `server/modellab/model/gpt.py`, `training/loop.py`, `kinds/gpt_kind.py`, `inspect/service.py`; create `server/modellab/model/edits.py`; tests in `server/tests/test_switches.py`, `test_edits.py`.

**Interfaces — produces:**
- `GPTConfig` gains `use_position: bool = True`, `use_causal_mask: bool = True`, `use_residual: bool = True`, `use_layer_norm: bool = True`, `use_mlp: bool = True`, `tie_weights: bool = True`. Run config gains the same keys (same defaults) plus `grad_clip` accepting `0` for "off" and `warmup_steps` `0` for "off" (already valid). A checkpoint without the keys loads with the defaults.
- `Edits` (in `model/edits.py`): built from an `Ablation`; `GPT.forward(..., edits: Edits | None = None)`. With `edits`, a named head's output (its slice of the per-head mixed values, before the output projection) or an MLP's output is replaced by zeros, or by its mean over positions. `Edits` and `cache` cannot be combined (`ValueError`).
- `GPTKind.settings()` lists the six switches as fields of a new type `"switch"` in a group `"Break it"`, each with `help` (what is removed), `look_for` (what the person should see) and `why`. `validate` accepts them. `parameter_count` accounts for `use_position`, `use_mlp`, `use_layer_norm`, `tie_weights`.
- `inspect` embeddings part returns `position: null` when `use_position` is false (already supported for adapters without a table).

- [ ] **Step 1: Failing tests**

```python
def test_defaults_change_nothing():            # same seed: logits with all-default switches equal a model built from the old config
def test_no_causal_mask_lets_early_positions_see_later_ones():   # change idx[:, 7] → logits[:, :7] change
def test_no_position_makes_output_order_blind(): # with a single block and no mask: permuting earlier tokens leaves the last logits unchanged (atol 1e-5)
def test_no_residual_no_layer_norm_no_mlp_untied_each_build_and_train_one_step(): ...   # finite loss, right parameter_count
def test_old_checkpoint_without_switch_keys_loads(): ...
def test_empty_edits_change_nothing():         # allclose to no edits
def test_zeroing_every_component_of_a_block_equals_skipping_it(): ...
def test_mean_edit_replaces_with_position_mean(): ...
def test_edits_with_cache_is_refused(): ...
def test_settings_list_switches_with_look_for_text(lab): ...
```

- [ ] **Step 2:** Run, fail, implement, pass; existing suite green; excerpt regions intact. Commit.

### Task 2: Snapshots, disk use and deleting runs

**Files:** Modify `training/loop.py`, `runs.py`, `worker.py`, `routes.py`, `kinds/registry.py`, `kinds/gpt_kind.py`; tests `test_snapshots.py`, extend `test_runs_api.py`.

**Interfaces — produces:**
- Run config `snapshot_interval: int` (0 = none, default 0). A snapshot is `snapshots/step_<N>.pt` holding `{"model", "step", "config"}` only. The loop saves one at each multiple and never at a step that has a full checkpoint.
- `RunInfo` gains `snapshots: list[int]`, `disk_bytes: int`. `load_adapter` accepts any step in `checkpoints ∪ snapshots`. `RunInfo.steps_available` is their sorted union.
- `GPTKind.disk_estimate(config, vocab_size) -> {"checkpoint_bytes", "snapshot_bytes", "total_bytes"}`, included in a new `POST /api/kinds/{id}/estimate {config}` → `{"parameters", "device", "disk"}`.
- `DELETE /api/runs/{id}` (refused with `run_in_progress` for the active or a queued run; clears the adapter memory for it) and `DELETE /api/runs/{id}/snapshots`. Deleting removes the folder under the data directory and nothing else.
- Continue and One step need a full checkpoint: asking for a snapshot step is `LabError("needs_full_checkpoint")`.

- [ ] **Step 1: Failing tests:** snapshots saved at their interval and are under 40% of a full checkpoint's size; explore-style `load_adapter` works from a snapshot; continue from a snapshot step is refused; `disk_bytes` matches the folder; delete removes the folder and a later GET is 404; deleting the active run is 409; the estimate is within 10% of what a tiny run actually wrote.
- [ ] **Step 2:** Run, fail, implement, pass. Commit.

### Task 3: Run queue and experiments

**Files:** Modify `training/worker.py`, `runs.py`, `routes.py`, `app.py`; create `training/experiments.py`; tests `test_queue.py`, `test_experiments.py`.

**Interfaces — produces:**
- `POST /api/runs` while a run is active now queues (status `queued`, position reported) instead of refusing; queue limit 10 (`queue_full`). The worker starts the next queued run when one ends, whatever its end state. `POST /api/runs/{id}/stop` on a queued run removes it from the queue (status `stopped`). The queue is the set of `queued` runs ordered by `created_at`, so it survives a restart; at start-up queued runs stay queued and the first starts.
- `RunInfo` gains `experiment: {"id", "name", "role": "baseline" | "variant"} | None`, `queue_position: int | None`.
- `experiments.CATALOGUE: list[Experiment]`: `{"id", "title", "question", "look_for", "why", "where": "<screen/panel to open>", "base": {...config overrides}, "variant": {...config overrides}, "measured": {...} | None}` covering the eight switches of the spec plus: learning rate too high; too low; one head against four; wide-shallow against narrow-deep; tiny context; character against byte-pair tokens; overfitting a tiny dataset. `measured` is filled by Task 13.
- `GET /api/experiments/catalogue`; `POST /api/experiments {catalogue_id, dataset_id, tokeniser_id, overrides?}` → creates both runs (tagged, queued in order) and returns `{"id", "runs": [RunInfo, RunInfo]}`; `GET /api/experiments` (those started), `GET /api/experiments/{id}`.
- `GET /api/runs/{id}/losses` → `{"steps": [{"step","loss"}], "evals": [{"step","train_loss","val_loss","sample"}], "tokens_per_step": int}` (light: no histograms), for comparison.

- [ ] **Step 1: Failing tests:** a second POST is queued and starts when the first finishes; three queued, stop the first active → the next starts; a queued run can be removed; the queue survives `create_app` being called again; the eleventh is `queue_full`; an experiment creates two tagged runs that both finish; the catalogue has an entry for every switch and each has non-empty `look_for` and `why`; `/losses` carries no histograms.
- [ ] **Step 2:** Run, fail, implement, pass. Update the one existing test that expected `run_in_progress` on a second POST. Commit.

### Task 4: Abilities, component outputs and the public `lab` module

**Files:** Modify `kinds/base.py`, `gpt_kind.py`, `kinds/routes.py`; create `server/modellab/lab.py`; tests `test_abilities.py`, `test_lab.py`.

**Interfaces — produces:**
- `ModelKind.abilities: list[str]`; GPT: `["surprise", "components", "neurons", "timeline", "walkthrough", "one_step"]`. Exposed in `/api/kinds` and on `ArchInfo` as `abilities`.
- `ComponentAdapter(GeneratingAdapter, Protocol)`:
  - `components(ids) -> {"embed": Tensor (T, C), "heads": Tensor (L, H, T, C), "mlps": Tensor (L, T, C), "final_scale": Tensor (T, 1), "final_bias_logits": Tensor (V,)}`: each component's own addition to the residual stream (a head's is its mixed values passed through its slice of the output projection), such that `embed + heads.sum((0,1)) + mlps.sum(0)` equals the final residual stream (atol 1e-4) when residuals are on.
  - `forward(ids, want, ablation: Ablation | None = None)`; `generate(ids, ablation=None, **options)`.
  - `mlp_activations(ids) -> Tensor (L, T, 4C)` (after GELU).
  - `require_ability(adapter, name)` raises `LabError("ability_unavailable", …)`.
- `modellab.lab`: `open_lab(data_dir=None)`, `lab.runs()`, `lab.load(run_id, step=None) -> Loaded` with `.model` (the `GPT`), `.tokeniser`, `.adapter`, `.encode(text)`, `.decode(ids)`, `.forward(ids, capture=True) -> (logits, Capture)`, `.config`. Importing it starts no server.

- [ ] **Step 1: Failing tests:** components sum to the residual stream; `unembed`-ing the summed components equals the logits; a model with `use_mlp` off reports zero MLP contributions; `require_ability` refuses the test `DummyKind`; `lab.load` on a trained run reproduces `/api/inspect`'s top candidate; importing `modellab.lab` does not import `modellab.app`.
- [ ] **Step 2:** Run, fail, implement, pass. Commit.

### Task 5: The forward pass as a trace

**Files:** Create `inspect/trace.py`; modify `model/gpt.py` (line anchors only), `inspect/routes.py`, `source/excerpts.py`; tests `test_trace.py`.

**Interfaces — produces:**
- Line anchors in `gpt.py`: a trailing comment `# [step: <id>]` on the line that performs each operation. `excerpts.py` exposes `step_line(step_id) -> {"excerpt", "file", "line"}`.
- `trace(adapter, ids, position, head) -> list[TraceStep]`, computed by calling the model's own modules in order (not by re-implementing them), in the spec's order. For each block: `ln1, qkv, scores, mask, softmax, mix, proj, add_attn, ln2, mlp_up, gelu, mlp_down, add_mlp`; before: `tok_emb, pos_emb, add_emb`; after: `ln_f, unembed, softmax_out`. Steps for a part switched off in the config are omitted. Attention steps are for the chosen head. `Value.values` for vectors are the chosen position's (length C or D, or V truncated to the top 50 with `labels`); matrices are capped at 64 × 64 around the row in use, with `row` set; numbers rounded to 4 places. `note` is a sentence built from the numbers ("the largest score, 3.12, is against 'm' (token 24)").
- `POST /api/inspect/trace {run_id, step, text | ids, position, head}` → `{"tokens", "position", "steps": [TraceStep], "truncated"}`. Needs ability `walkthrough`.

- [ ] **Step 1: Failing tests:**

```python
def test_trace_final_output_equals_the_forward_pass():   # softmax_out values match /api/inspect odds.raw (1e-3)
def test_every_operation_is_a_step_and_every_anchor_resolves():   # the set of step ids equals the set of `# [step: …]` anchors in gpt.py; each line contains real code
def test_residual_adds_are_consistent():                 # add_attn.output == its inputs' sum (1e-4)
def test_attention_step_rows_sum_to_one_and_respect_the_mask(): ...
def test_switched_off_parts_are_omitted():               # model with use_mlp False has no mlp_* steps; use_position False has no pos_emb
def test_single_token_prompt_and_truncated_prompt(): ...
def test_kind_without_walkthrough_is_refused(): ...
```

- [ ] **Step 2:** Run, fail, implement, pass. Commit.

### Task 6: One training step, taken apart

**Files:** Create `training/one_step.py`; modify `training/loop.py` (only if a helper must be exposed), `training/routes.py`; tests `test_one_step.py`.

**Interfaces — produces:**
- `POST /api/runs/{id}/one-step {step: int | null, seed: int, steps: int (1–20), weight: "largest" | {"parameter": str, "index": list[int]}}`; `step: null` means fresh weights from the run's config and seed. Stateless: it rebuilds the model and optimiser from the checkpoint, takes `steps` steps on batches seeded `seed, seed+1, …` in memory, and reports the last one in full:
  - `batch`: up to 4 windows as `{"inputs": [Token], "targets": [Token]}`;
  - `forward`: `{"loss", "per_position": [[float]]}` for those windows;
  - `backward`: `[{"name", "grad_norm"}]` ordered from the output back to the embeddings, `total_norm`, `clip_at`, `clipped: bool`;
  - `update`: for the chosen weight `{"parameter", "index", "value", "grad", "grad_after_clip", "m", "v", "m_hat", "v_hat", "lr", "weight_decay", "decayed": bool, "step_size", "new_value"}` and `arithmetic`: the AdamW update written out as strings with the numbers in;
  - `after`: `{"loss_before", "loss_after"}` on the same batch;
  - `history`: `[{"loss_before", "loss_after"}]` for every step taken.
- Nothing is written to the run. Needs ability `one_step` and a full checkpoint.

- [ ] **Step 1: Failing tests:** one sandbox step from checkpoint N on the batch the loop would draw equals the real loop's step N+1 (loss and the chosen weight's new value, 1e-6); `new_value` equals `value − step_size − decay term` recomputed in the test from the reported numbers; `loss_after < loss_before` for a fresh model at a sane learning rate; `steps: 3` returns three history rows and is deterministic; the run's files are untouched (mtimes); a snapshot step is `needs_full_checkpoint`; 1-D parameters report `decayed: false`.
- [ ] **Step 2:** Run, fail, implement, pass. Commit.

### Task 7: Attribution and switching components off

**Files:** Create `inspect/attribution.py`; modify `inspect/service.py`, `inspect/routes.py`, `chat/routes.py`; tests `test_attribution.py`.

**Interfaces — produces:**
- `POST /api/inspect/attribution {run_id, step, text | ids, position, candidate: int | null}` → `{"candidate": Token, "logit", "contributions": [{"component": Component, "logit": float}], "bias": float, "approximation": "…"}`: each component's addition at `position`, scaled by the final layer norm's actual scale at that position (held fixed) and passed through the unembedding; contributions plus `bias` sum to `logit`.
- `/api/inspect` and `/api/generate` accept `ablation: Ablation | null`; the response of `/api/inspect` with `odds` and an ablation also carries `odds.baseline` (the raw odds without it).
- Ability `components` required.

- [ ] **Step 1: Failing tests:** contributions + bias equal the candidate's logit (1e-3); the top head by contribution, when zero-ablated, lowers the candidate's probability; ablating nothing gives identical odds; ablating every head and MLP of a block equals a model with that block removed; ablating everything still returns finite odds; `mean` and `zero` differ; generation with an ablation runs and differs from without; a model with `use_layer_norm` off still attributes (scale 1).
- [ ] **Step 2:** Run, fail, implement, pass. Commit.

### Task 8: Surprise

**Files:** Create `inspect/surprise.py`; modify `inspect/routes.py`; tests `test_surprise.py`.

**Interfaces — produces:** `POST /api/inspect/surprise {run_id, step, text | ids, step2: int | null, run2: str | null}` → `{"tokens": [{"token": Token, "loss": float | null, "prob", "rank", "expected": Token}], "mean_loss", "windows": int, "stride": int, "truncated": bool, "second": [...same per token...] | null}`. The first token has `loss: null` (nothing to predict it from). Texts longer than the context are read in windows of `block_size` with stride `block_size // 2`, each token scored from the window that gives it the most context; limit 20,000 tokens (`text_too_long`, naming the limit). A second checkpoint must share the tokeniser (`tokeniser_mismatch`). Ability `surprise`.

- [ ] **Step 1: Failing tests:** `mean_loss` over a validation passage shorter than the context equals `F.cross_entropy` on it (1e-4); windowed scoring gives each token at least `block_size // 2` tokens of context once available; an unseen-character token has high loss and is reported, not an error; 20,001 tokens is refused; `second` differences are finite; a model's own greedy continuation scores lower mean loss than shuffled text.
- [ ] **Step 2:** Run, fail, implement, pass. Commit.

### Task 9: Neurons

**Files:** Create `inspect/neurons.py`; modify `inspect/routes.py`, `app.py`; tests `test_neurons.py`.

**Interfaces — produces:**
- A background task (thread; work is torch on CPU, bounded) that scans a fixed, seeded sample of the training split (at most 2,000 windows) and keeps, per layer and neuron, the top 12 activations with their context (token ids of the window, the position) and the firing rate (fraction of positions with activation > 0). Stored at `runs/<id>/neurons/step_<N>.pt`; progress as `neurons.progress` events; one build at a time.
- `POST /api/runs/{id}/neurons/build {step}`; `GET /api/runs/{id}/neurons/status?step=` → `{"state": "none" | "building" | "ready", "done", "total"}`; `GET /api/runs/{id}/neurons?step=&layer=&neuron=` → `{"firing_rate", "examples": [{"tokens": [Token], "position", "activations": [float]}], "raises": [Candidate-like top 10], "lowers": [...]}` where raises/lowers are the neuron's output weights through the unembedding; `POST /api/runs/{id}/neurons/active {step, text | ids, position, layer}` → the 20 most active neurons at that position.
- Ability `neurons`. A model with `use_mlp` off has none (`ability_unavailable`).

- [ ] **Step 1: Failing tests:** build reaches `ready` and reports progress; each example's stored activation equals a fresh forward pass's; examples are sorted and distinct; `raises[0]`'s logit effect is the largest; asking before building is `neurons_not_built`; deleting the run removes the index; building twice is idempotent.
- [ ] **Step 2:** Run, fail, implement, pass; the test build uses a tiny run and under 200 windows. Commit.

### Task 10: Timeline data

**Files:** Create `inspect/timeline.py`; modify `inspect/routes.py`; tests `test_timeline.py`.

**Interfaces — produces:**
- `POST /api/runs/{id}/timeline/attention {text | ids, position, layer, head}` → `{"steps": [int], "rows": [[float]]}`: that head's attention row at every available step (checkpoints and snapshots; at most 60, evenly thinned beyond that).
- `GET /api/runs/{id}/timeline/vocab-map` → `{"steps": [int], "frames": [[{"id","x","y"}]], "tokens": [Token]}`: each step's PCA map rotated (orthogonal Procrustes, reflection allowed) to best match the previous frame.
- `POST /api/runs/{id}/timeline/surprise {text | ids}` → per-step per-token losses and mean.
- Ability `timeline`.

- [ ] **Step 1: Failing tests:** rows sum to 1 at every step; the aligned map's frame-to-frame movement is no larger than the unaligned one's (and strictly smaller when a frame was mirrored on purpose in the test); mean surprise falls from the first to the last snapshot of a trained run; a run with one checkpoint returns one frame; more than 60 steps are thinned to 60 including first and last.
- [ ] **Step 2:** Run, fail, implement, pass. Commit.

### Task 11: More data sources

**Files:** Create `datasets/sources.py`; modify `datasets/store.py`, `datasets/routes.py`, `server/pyproject.toml`, `THIRD-PARTY.md`; tests `test_sources.py`, extend `test_datasets.py`.

**Interfaces — produces:**
- `POST /api/uploads` (multipart, one file, limit 50 MB → `upload_too_large`) → `{"id", "name", "bytes"}`; stored under `<data>/uploads/<id>/` with a sanitised name; uploads unused after 24 hours are cleared at start-up.
- `POST /api/datasets {name, sources: [Source], source_dir?}` where `Source` is `{"type": "folder", "path", "extensions": [str] | null}` | `{"type": "upload", "id"}` | `{"type": "text", "title", "text"}` | `{"type": "sample"}` | `{"type": "url", "url"}` | `{"type": "public", "id"}`. A URL source is fetched once at creation (http or https only, 50 MB limit, 30 s timeout, at most 5 redirects, content read as text, HTML or PDF by its type), and its address and fetch time are recorded; failures are `LabError("fetch_failed", …)` naming the address and the reason. `GET /api/datasets/public-texts` → `[{"id", "title", "about", "url", "bytes", "licence", "source"}]`: a short list (3 to 6) of well-known public texts; the implementer includes only entries whose address and licence they verified at build time (and reports which could not be checked from the build environment). The old body (`source_dir`) still works. `extensions` adds to the defaults (`.md`, `.txt`, `.html`, `.htm`, `.pdf`); named extras are read as plain text.
- Extraction: HTML with the standard library parser (text of the body; scripts, styles and markup dropped; block elements become line breaks); PDF with `pypdf` (a PDF yielding no text is skipped with reason "no text layer; this looks like a scan"); anything that is not valid UTF-8 text is skipped with a reason. Each file still gives its last 10% to validation.
- `DatasetInfo` gains `sources: [{"type", "label", "files": int, "chars": int}]` and `stats: {"chars", "words", "lines", "top_chars": [[str, int]], "top_words": [[str, int]], "distinct_chars"}`. Uploaded and pasted text is copied into the dataset folder; source folders are only read; the two-way folder rule still holds.

- [ ] **Step 1: Failing tests:** a dataset from a folder + an upload + pasted text records three sources with right counts; HTML markup and script text are absent from `train.txt`; a text PDF (generate one in the test with `pypdf` or a fixture) is read and an image-only one is skipped with the reason; a binary file named `.txt` is skipped; an upload named `../../x.txt` is stored under the uploads folder with a safe name; a 51 MB upload is refused without being buffered whole in memory; a `.py` file is read only when `.py` is named; the old request body still works; stats are right on a known text.
- [ ] **Step 2:** Run, fail, implement, pass. Commit.

### Task 12: The OpenAI-compatible chat API

**Files:** Create `server/modellab/settings.py`, `openai/__init__.py`, `openai/routes.py`; modify `app.py`, `hosts.py` (only if needed); tests `test_openai_api.py`, `test_settings.py`.

**Interfaces — produces:**
- `settings.py`: `<data>/settings.json`, atomic; `GET /api/settings`, `PUT /api/settings {"openai_api": bool}`; default off.
- `GET /v1/models` → `{"object": "list", "data": [{"id": "lab-<run_id>" , "object": "model", "owned_by": "model-lab", …}]}` for every run with a checkpoint (latest step).
- `POST /v1/chat/completions {model, messages: [{role: "system" | "user" | "assistant", content}], stream?, temperature?, max_tokens?, top_k?, seed?}` → the standard completion object, or with `stream: true` server-sent `chat.completion.chunk` events ending `data: [DONE]`. `user` → "You", `assistant` → "Model"; `system` messages are placed first as plain lines; laid out and cut exactly as `/api/chat` does (reuse its functions). Unknown model → 404 in the OpenAI error shape (`{"error": {"message", "type", "code"}}`); when the switch is off every `/v1` route is 403 in that shape with a message saying where to turn it on. Usage token counts are real.
- The loopback Host/Origin rule applies unchanged; a request with no `Origin` (a server-side program such as Outpost) passes.

- [ ] **Step 1: Failing tests:** off by default → 403; on → models lists the trained run; a completion's text equals `/api/chat`'s reply for the same messages and seed; streaming yields chunks whose concatenation equals the non-streamed text and ends with `[DONE]`; a foreign Host is still refused; unknown model is a 404 in the OpenAI shape; `max_tokens` is honoured; content given as the list-of-parts form (`[{type: "text", text}]`) is accepted.
- [ ] **Step 2:** Run, fail, implement, pass. Commit.

### Task 13: Calibrate the experiments

**Files:** Create `scripts/calibrate_experiments.py`, `docs/experiments.md`, `server/tests/test_experiment_effects.py` (marked `slow`); modify `training/experiments.py`, `kinds/gpt_kind.py` (switch wording), `server/pyproject.toml` (register the `slow` marker, excluded by default).

- For every catalogue entry: run baseline and variant on the built-in sample text (and, where the effect needs more text, say so and use a documented synthetic text the script generates), at a size that trains in at most about two minutes each on a laptop CPU; choose the preset (size, steps, learning rate, depth) at which the stated effect appears in at least 3 of 3 seeds; record the numbers (final losses, the step of any spike, gradient norms by layer where relevant).
- Write what was observed into each entry's `measured` and reword `look_for` / `why` and the switch fields' `look_for` to match what actually happens. An effect that cannot be shown reliably is reworded to what does happen, or the entry is dropped; the report lists each such case and why.
- `docs/experiments.md`: one section per experiment with the settings, the measured numbers, a sentence on what they show, and how to rerun (`uv run python scripts/calibrate_experiments.py --only <id>`).
- The slow test asserts each kept effect in its calibrated form (for example `variant.val_loss > baseline.val_loss * 1.1`), one seed.

- [ ] **Step 1:** Write the script and the slow test first; run the calibration; record results.
- [ ] **Step 2:** Update catalogue and wording; `uv run pytest -m slow tests/test_experiment_effects.py` passes; default suite unchanged in time. Commit. The report must state, per experiment: kept as specified / reworded (old → new) / dropped (why).

### Task 33: Datasets from the Hugging Face Hub (done after Task 13, before Task 32)

The owner's brief, 2026-11-29: "can we please [add] all https://huggingface.co/datasets as data we can use".

**Files:** Create `server/modellab/datasets/hub.py`, `server/tests/test_hub.py`; modify `datasets/{sources,routes}.py` (a `hub` source beside `url` and `public`), `server/pyproject.toml` only if a library is needed, `THIRD-PARTY.md`; web in Task 21 (a "From Hugging Face" tab).

**Behaviour:**
- `GET /api/hub/datasets?search=…&limit=20` → public text datasets on the Hub matching a search (id, description, downloads, likes, licence, size where the Hub reports it, gated or not). `GET /api/hub/datasets/{id}` (the id contains a slash) → its configurations, splits, columns with types, row counts and sizes, the licence and the dataset card's first paragraphs, and the first 20 rows of a chosen configuration and split as a preview. Both are made only when the person searches or opens a dataset; nothing is fetched at start-up or in the background.
- A dataset source `{"type": "hub", "id", "config", "split", "column" | "columns": [..], "max_bytes", "join": "\n\n"}`: fetches the rows of that split (the Hub's own Parquet conversion, streamed file by file) and writes the chosen text column(s), one row per passage joined by `join`, stopping cleanly at `max_bytes` (default 50 MB, the same cap as other sources, and recorded as "first N rows of M"). It is a background build with `dataset.progress` events like the `url` source, cancellable, and it records provenance: the Hub id, revision (commit hash), configuration, split, columns, rows taken, licence and the time fetched.
- Uses the lab's existing defensive fetcher (https only, the public-address rule, size counted as bytes arrive, redirects re-validated; the Hub redirects file downloads to its storage hosts, which must pass the same checks, not a blanket allowance). Prefer the Hub's HTTP API through that fetcher plus `pyarrow` for Parquet over taking on the whole `datasets` library; if `huggingface_hub` or `datasets` is the sounder choice, say why in the report, pin it, and make sure its telemetry is off (`HF_HUB_DISABLE_TELEMETRY`) and its cache lives under the lab's data folder (counted by Storage, Task 26), never the home folder.
- Only columns of text are offered (strings; lists of strings and chat-style lists of `{role, content}` are flattened with a stated rule); images, audio and numbers are listed as "not text" and cannot be chosen. A dataset with a loading script and no Parquet conversion is refused with a clear reason; no code from a dataset is ever executed.
- Gated and private datasets need the person's own access token: out of scope here; they are listed as gated with the reason and a link to the dataset's page. (A token, kept on the server and never sent to the browser, comes with "Other models and comparison".)
- The licence is shown before fetching and stored with the dataset; a dataset with no stated licence says so. An explain topic `hub_datasets`: what the Hub is, what a dataset card, configuration and split are, why licences matter for training data, and why a company cares where its training text came from.

- [ ] **Step 1: Failing tests** against a local fixture server standing in for the Hub (never the internet): search and detail shapes; preview rows; a build writes the chosen column and stops at `max_bytes` with "first N of M" recorded; two columns joined; chat-style rows flattened; a non-text column refused; a script-only dataset refused; a gated dataset reported, not fetched; a redirect to a private address refused; provenance and licence stored; cancel mid-build leaves no dataset stuck building; nothing is requested at app start.
- [ ] **Step 2:** Run, fail, implement, pass. Then one manual check against the real Hub (a small public dataset, e.g. the first megabyte of `roneneldan/TinyStories`), recorded in the report with what was fetched; full suite. Commit.

### Task 37: The data pipeline, as real training does it (done after Task 32, before Task 34)

The owner's brief, 2026-11-29: "I assume our model training needs a standard format. Maybe not, you tell me by design, but let's make this all how real world training works."

By design: there is no single standard, but there is a common shape, and the lab should have it and show it. Raw sources → cleaned text records → a dataset on disk in a columnar file format with fixed splits and a manifest → token ids in flat binary shards → batches drawn by a loader. Today the lab keeps a dataset as two text files (`train.txt`, `val.txt`) and a cached tensor; this task makes each stage real, named, inspectable and versioned, without changing what a run computes.

**Files:** Create `server/modellab/datasets/{records,shards,pipeline}.py`, tests; modify `datasets/{store,builds,build_process,encoded,hub,routes}.py`, `training/{worker,one_step}.py` and `inspect/neurons.py` only where they obtain token ids; `docs/data-pipeline.md`; web in Task 21 (a Pipeline tab on a dataset); explain topics `data_pipeline`, `shards`, `data_versioning`.

**Behaviour:**
- **Records:** a built dataset is stored as Parquet under `datasets/<id>/data/` (`train-0000N-of-0000M.parquet`, `validation-…`), one row per passage with `text`, `source` (which source it came from), `doc` (file or page or Hub row), `position`, and `chars`; written in the build child by `pyarrow` in pieces of about 64 MB. The split is made per document as now and recorded. `info.json` becomes the **manifest**: format version, files with sizes, row counts and SHA-256, the sources and their provenance, the cleaning steps applied (named, with counts of what each changed or dropped), the split rule and seed, and a **dataset fingerprint** (a hash over the file hashes). Datasets already on disk in the old form are read as before and can be converted by a button (the old files are kept until the person removes them); nothing is converted silently.
- **Cleaning as named steps**, each a small pure function with a test, listed in the manifest and switchable when making a dataset: Unicode normalisation (NFC), control characters removed, whitespace collapsed, exact-duplicate passages dropped, passages under a minimum length dropped, optional near-duplicate removal (hashing of word shingles), optional language filter (a simple script test, stated as crude). The dataset page shows a funnel: rows in, rows out, per step, with examples of what each removed.
- **Token shards:** encoding a split for a tokeniser writes flat binary files `encoded/<tokeniser>/<split>-0000N.bin` (little-endian unsigned 16-bit ids when the vocabulary fits, else 32-bit; about 64 MB each) plus `encoded/<tokeniser>/manifest.json` (dtype, token counts, the dataset fingerprint and tokeniser hash they were made from, an optional document-boundary index). This replaces the cached `.pt` tensor of Task 9's fix; `encoded_split` keeps its meaning for callers that want a tensor for a small split. Made in the encode child process, shard by shard, resumable after a stop.
- **The loader:** `shards.TokenSource` gives the training loop its batches from memory-mapped shards — random windows by global offset across shards, the same windows for the same seed as the current in-memory sampling (tested bit for bit on a small dataset, so existing runs and the calibrated experiments reproduce) — with small splits simply mapped whole. The teaching loop's `get_batch` stays a few readable lines; the mapping lives in `shards.py`. A second sampling mode, **epochs** (every window start visited once per pass in shuffled order, with the epoch counted and shown), is offered beside the lab's default random windows, with the explain text on which real training uses and why.
- **A run records what it was trained on:** the dataset fingerprint, tokeniser hash, cleaning steps and sampling mode go into the run's config and its exported card, so a result can be traced to exact data; a run whose dataset has since changed or gone says so.
- **`docs/data-pipeline.md` and the Pipeline tab** walk the stages with the person's own dataset: counts and sizes at each stage, a row from each file format opened and shown (a Parquet row, the bytes of a shard beside their token ids and text), and for each stage what companies use at scale (object storage and streaming, WebDataset and Arrow, deduplication and filtering pipelines, data versioning), with `SeeElsewhere` links checked when added. Chat-style data for fine-tuning (JSON lines of `messages`, and chat templates) is named here and built in the tuning lab.

- [ ] **Step 1: Failing tests:** a build writes Parquet files and a manifest whose hashes and counts are right and whose fingerprint changes when one character of the data does; each cleaning step alone, and the funnel counts; an old-form dataset still loads, trains and converts on request with the old files kept; shards written with the right dtype for small and large vocabularies and read back equal to `tokeniser.encode`; `TokenSource` gives the same batches as the present sampler for the same seed (compare the first 50 batches) and the same loss after 20 steps of a run; epochs mode visits every start once per pass; encoding resumes after a stop without redoing finished shards; a run's config carries the fingerprint; the neurons build, one-step and the experiments still pass unchanged.
- [ ] **Step 2:** Run, fail, implement, pass; rerun `uv run pytest -m slow tests/test_experiment_effects.py` once to prove the calibrated numbers still reproduce; full suite. Commit.

### Task 34: Downloads and tasks (done after Task 37)

The owner's brief, 2026-11-29: "For bigger datasets yeah a download is fine. Make sure we use the download page features we have in outpost, feel free to copy that over".

**Source to follow:** Outpost's downloads (`/home/user/outpost/apps/server/src/modules/downloads/{service,http-fetcher,plan,types}.ts`, `apps/web/src/features/downloads/`, `docs/downloads-and-tasks.md`). Both projects are MIT and the owner's; port the design to Python for the server and adapt the web screens (the lab's tokens and components, not Outpost's), noting in `THIRD-PARTY.md` and the module docstring that it follows Outpost's.

**Files:** Create `server/modellab/downloads/{service,fetcher,plan,routes}.py`, `server/tests/test_downloads.py`; modify `datasets/{sources,hub}.py` (large `url`, `public` and `hub` sources go through a download), `app.py`; web `web/src/features/downloads/*`, navigation, `types.ts`; explain topic `downloads`.

**Behaviour:**
- A download: resumable (HTTP `Range` with `If-Range`; a server that will not resume restarts and says so), retried by itself with backoff when the connection drops, checked against a checksum when one is published (the Hub gives one per file) and always against the expected size, written to a `.part` file under the lab's data folder (or the chosen storage location, Task 35) and moved into place only when whole. States and their history are kept on disk (`downloads/<id>.json` plus a samples file), so a restart carries on.
- Controls as in Outpost: a speed limit, how many run at once (1 to 8), pause and resume for one or all, cancel (asks first; removes the `.part` file), retry for those that need attention. The plan at the top: how much is left, the speed and when each should finish.
- A download's page: where it comes from, its speed over time as a chart, every change of state, its checksum and where it was put. Lists: in progress, needs attention, history.
- **Tasks** on the same page: the lab's other background work (building a dataset, training a byte-pair tokeniser, encoding a split, building a neuron index, queued and running training) with progress, rate and time left where known, read from the existing events and stores; this task adds no new kinds of work, only the place to see them.
- Size: sources above 50 MB are allowed when the person confirms the size shown (free disk checked first, with the low-disk rules of Task 32), up to a stated cap of 20 GB per dataset by default (`MODELLAB_MAX_DATASET_BYTES`). Every fetch still obeys the defensive fetcher's rules (https, public addresses, redirects re-validated) and still happens only because the person asked.
- **Large datasets train without being held in memory:** Task 37 already stores records as Parquet pieces and token ids as memory-mapped shards; this task makes every stage of a build stream (no step holds a whole large dataset in memory: reading, cleaning, splitting, statistics, writing), proves a dataset of several gigabytes builds and trains within a stated memory ceiling (tested at a smaller size with the ceiling scaled), and lifts the size caps as below.

- [ ] **Step 1: Failing tests** against a local fixture server (never the internet): a download resumes after the connection is cut (the fixture drops it mid-body) and the file is whole; a server without `Range` restarts; a wrong checksum or size fails and keeps nothing in place; pause, resume, cancel, speed limit (measured loosely), the at-once limit; state survives an app restart; a large `url` dataset is built from a download and a memory-mapped split trains a few steps and gives the same batches as the in-memory path for the same seed; free-disk refusal; the tasks list shows a running run and a building dataset; web: lists, controls, the page's chart, states.
- [ ] **Step 2:** Run, fail, implement, pass; web tests, typecheck, build; browser check with a real download of a public text. Commit.

### Task 35: Datasets and runs on other storage, and where the time goes (done after Tasks 32 and 26)

The owner's brief, 2026-11-29: "being able to add and train from a NAS etc also visualisations showing the bottlenecks in this with NAS being slower".

**Files:** Modify `server/modellab/{storage,hardware}.py` (Tasks 26 and 32), `datasets/{store,sources,encoded}.py`, `training/{loop,worker,runs}.py` (timing marks only), tests; web `features/storage/*`, `features/runs/{Hardware,WhereTimeGoes}.tsx`, Compare runs; explain topics `storage_speed`, `bottlenecks`.

**Behaviour:**
- **Storage locations** (extends Task 26): a named list of folders the lab may use besides its data folder, each added by the person from the server's side (a path on the machine the server runs on, e.g. a mounted NAS share; in network mode only inside the allowed folders of Task 30). Each shows free and total space, whether it is reachable now, and its measured speed.
- **A speed test** for a location, run when the person asks: sequential write then read of a temporary file (256 MB by default, removed afterwards, never touching anything else there), and small random reads; results in MB/s and milliseconds, kept with the time measured, charted beside the data folder's own. The page says plainly what the numbers mean for training.
- **Datasets from and on a location:** add a dataset from a folder on a location (read in place or copied in, the person's choice; "read in place" never writes beside the person's files, its derived files live under the lab's data folder); choose where a new download or a large dataset's token file lives; choose where a run writes its checkpoints and snapshots. A location that is unreachable gives a clear state on everything stored there, and nothing is deleted or rebuilt because of it.
- **Where the time goes:** the training loop's steps are timed by phase (waiting for data: reading the batch from memory or the memory map; moving it to the device; forward; backward; the optimiser; evaluation; writing checkpoints and snapshots) with marks around the existing calls (no change to the teaching code's arithmetic; on `mps` and `cuda` the device is synchronised at the marks only when timing is on, and the cost of that is stated). Recorded per logging interval in `hardware.jsonl`, with bytes read and read speed for the dataset's location.
- **Shown** on the run page as a stacked chart of time per step by phase over the run, a sentence naming the bottleneck ("62% of each step is waiting for data from 'NAS' at 11 MB/s; the model itself takes 30%"), and what would help (copy the dataset to local disk, a larger batch, fewer checkpoints). Compare runs gains the phase breakdown side by side, so the same run on local disk and on a NAS can be read against each other; a guided experiment "Local disk against the NAS" in the catalogue runs the pair when a second location exists.
- Honest about scale: a small dataset is read into memory once, so storage speed then only shows in start-up and in checkpoint writes; the page says so, and the memory-mapped path of Task 34 is where a slow location is felt at every step.

- [ ] **Step 1: Failing tests:** a location is added, measured (with a small test size), listed and removed without touching its other files; a path outside the allowed folders is refused in network mode; a dataset read in place trains and writes nothing beside the source; an unreachable location (the folder renamed away) gives the stated state, not an error page; phase timings sum to the step time within tolerance and are recorded; a deliberately slowed reader (a test double that sleeps) makes "waiting for data" the named bottleneck; timing off adds nothing to the loop; web: the stacked chart, the sentence, the compare view, states.
- [ ] **Step 2:** Run, fail, implement, pass; web tests, typecheck, build; browser check. Commit.

### Task 36: More things to train on — books, whole sites, Outpost's library, personal notes (done after Task 34)

The owner's brief, 2026-11-29: "can we also have things like webpages, books, yeah outpost downloaded data, my own personal notes etc all things I want to train on."

Already there after Tasks 11 and 33: folders and uploads of `.md`, `.txt`, `.html`, `.pdf`; pasted text; one web page by address; public texts; Hugging Face datasets. This task fills what is missing. Every reader runs in the build child process with its limits, reads in place and never writes beside, moves or deletes a person's files.

**Files:** Create `server/modellab/datasets/{formats,site,outpost}.py`, tests; modify `datasets/{extract,sources,builds,routes}.py`, `THIRD-PARTY.md`; explain topics `data_formats`, `training_on_your_own_writing`; web in Task 21.

**Behaviour:**
- **Books and documents:** EPUB (a zip of XHTML: read in reading order from its manifest and spine with the standard library, no code run, zip-bomb limits on entry count, ratio and total size), DOCX and ODT (the document XML from the zip, same limits), plain `.rst`, `.org`, `.tex`, `.csv`/`.jsonl` (a chosen text column or field, as the Hub source does). Each extracted with headings and paragraphs kept as blank-line breaks; front matter and licence boilerplate are kept (the person's choice to trim is a later nicety) but counted in the statistics.
- **A whole website, not one page:** a `site` source `{start_url, max_pages (default 200, cap 2,000), same_host_only: true, path_prefix}` that follows links from the start page, breadth first, through the defensive fetcher: same host only, `robots.txt` obeyed, at most one request at a time with a pause between (default 1 s), pages deduplicated by address and by content, navigation chrome dropped by the existing HTML reader, a clear progress count, cancellable, and the list of pages fetched stored as provenance. It runs only because the person pressed the button, and the page says plainly that the site's terms and copyright are theirs to check.
- **Outpost's library:** a source that reads an Outpost data folder the person points at (read only; in network mode only inside the allowed folders): its documents and web pages that Outpost already keeps as text or HTML, its notes (through Outpost's own export format, read from disk — look at `/home/user/outpost/apps/server/src/modules/notes/export.ts` and the storage layout in `/home/user/outpost/docs/architecture.md` before designing; never open Outpost's SQLite database for writing, and open it read-only with `mode=ro` only if the text cannot be had from files), and its books. **ZIM archives** (the collections Outpost downloads, such as Wikipedia): libzim is GPL and the lab is MIT, so it is not linked in; read articles either through a `kiwix-serve` the person already runs (Outpost starts one) at a loopback address they give, or through the `zimdump` program if it is installed, as a separate process. A size choice is required first (a whole Wikipedia is far beyond the lab's caps): by article count, by a title prefix or by a list of titles. If neither route is available the source says what to install; nothing is bundled.
- **Personal notes:** nothing new to read (they are folders of text, or Outpost's notes above), but two things the person must be told on the screen and in the explain topic: a model trained on private writing can repeat it word for word, so a model trained on notes should not be shared, exported for others or served on a network without thinking; and how to see it happen (the surprise view on a passage from the notes, and prompting with the start of a note). A dataset can be marked **private**; runs trained on it carry the mark, and export, the chat API and network mode show a warning naming the dataset before serving such a model.
- A dataset can mix any of these sources, as now. The statistics page shows the share of text by source and by format.
- **Make Parquet files** (the owner, 2026-11-29: "I assume we can make parquet files then with this, if not do that also"): any dataset can be exported in the layout the Hugging Face Hub uses — `data/train-00000-of-0000N.parquet` and `data/validation-…` (one row per passage: `text`, `source`, `position`; written by `pyarrow` in the child process, in pieces of about 100 MB, compressed), with a `README.md` dataset card (what it is, where each source came from, licences recorded, sizes, how it was split, the lab version) — written to a folder the person names (a new folder, never over existing files) or downloaded as a zip. JSON-lines and plain text exports beside it. The exported folder can be read back by the lab as a dataset (a round trip, tested) and loaded elsewhere with `datasets.load_dataset("parquet", data_files=…)`, which the card shows. A private dataset's export asks for confirmation and says so in the card. Uploading to the Hub is not done here (it needs an access token; with "Other models and comparison"). Explain topic `parquet`: what a columnar file is and why datasets are shipped this way.

- [ ] **Step 1: Failing tests** (fixtures made in the tests; no internet): an EPUB read in spine order; a zip bomb refused; DOCX and ODT text; a CSV column; a site crawl against a local fixture site that stays on host and prefix, obeys `robots.txt`, stops at `max_pages`, dedupes, pauses (interval injected), cancels, and records its pages; an off-host link never requested; an Outpost folder fixture read without any write to it (compare the folder's listing and modification times before and after); a ZIM source through a fake `kiwix-serve` fixture and through a fake `zimdump` on the path; a dataset exported to Parquet reads back equal passage for passage, writes its card, refuses to write over existing files, and a private one asks first; the private mark carried from dataset to run and shown by export, the chat API's model list and the network-mode warning.
- [ ] **Step 2:** Run, fail, implement, pass; full suite. Commit.

### Task 32: Hardware metrics, recorded and shown (done after Task 13, before the web tasks)

**Files:** Create `server/modellab/hardware.py`, `server/tests/test_hardware.py`; modify `training/{loop,worker,runs,routes}.py` (only to hand samples to the store; the teaching loop itself gains nothing), `app.py`, `server/pyproject.toml` (`psutil`), `THIRD-PARTY.md`; web: `web/src/features/runs/Hardware.tsx`, the header meter, `types.ts`; explain topic `hardware`.

**Interfaces — produces:**
- `hardware.sample(device) -> {"t": float, "cpu_percent": float, "threads": int, "rss_bytes": int, "system_free_bytes": int, "system_total_bytes": int, "gpu": {"kind": "mps" | "cuda", "allocated_bytes": int, "reserved_bytes": int | null, "utilisation": float | null, "temperature_c": float | null, "total_bytes": int | null} | null, "disk_free_bytes": int}`. Process and system figures from `psutil`; `mps` memory from `torch.mps.current_allocated_memory()` / `driver_allocated_memory()`; `cuda` memory from `torch.cuda`, utilisation and temperature from `nvidia-smi` if it is on the path (queried at most every 2 s, never failing the sample if absent); `utilisation` is `null` on `mps` with a `note` saying Apple's GPU does not report it. Every probe is wrapped so an unsupported one yields `null`, never an exception.
- A sampler thread owned by the worker runs while a run trains: one sample every 2 seconds, written as `{"type": "run.hardware", "run_id", "step", …sample}` rows to `runs/<id>/hardware.jsonl` (not `metrics.jsonl`) and published on the bus; it also records `run_bytes` (the run folder's size) every 30 s. It never touches the training thread's objects except to read the current step, and `training/loop.py` is not changed for it.
- `RunInfo` gains `hardware_summary: {"peak_rss_bytes", "peak_gpu_bytes", "mean_tokens_per_s", "duration_s", "device"} | null`, written when the run ends. `GET /api/runs/{id}/hardware` → the rows (thinned to at most 2,000 points). `GET /api/hardware` → one live sample for the machine (for the header meter), with the active run's device.
- A low-disk guard: when `disk_free_bytes` falls below the size of three more checkpoints for the active run, a `run.warning` event is published once and shown on the run page; below two, the run is stopped cleanly with a clear error and hint, so its final checkpoint still fits with one to spare (ruling, Task 32 review). Only an out-of-space error (`ENOSPC`/`EDQUOT`) after the guard fires counts as the low-disk outcome; any other failure stays `failed`.
- Web: on the run page a **Hardware** section with charts over steps (speed; process and GPU memory against their totals; processor use; run folder size and free disk), live from `run.hardware` events, with the summary figures; in Compare runs, speed and peak memory columns and an optional speed chart; a compact meter in the header while anything trains (processor, memory, GPU memory where present), with a text alternative; `SeeElsewhere` to TensorBoard and Weights & Biases for how teams watch this at scale.

- [ ] **Step 1: Failing tests:** `sample("cpu")` returns every key with sensible types and `gpu: null`; a probe that raises yields `null` for its field; a run writes `hardware.jsonl` rows with rising steps and a summary at the end; the rows are not in `metrics.jsonl`; the sampler stops when the run ends, is stopped, fails, or the app shuts down (no thread left); `/api/runs/{id}/hardware` thins to 2,000; the low-disk warning fires once and the stop keeps the last checkpoint (free space faked through the probe); sampling adds under 1% to a short run's time (measured in the test with a tolerance, or asserted on the sampler's own time per sample); web: charts take rows and append on events, the header meter shows and hides, a `null` GPU utilisation shows the explanation.
- [ ] **Step 2:** Run, fail, implement, pass; web tests, typecheck, build; browser check on a real run. Commit.

### Task 14: Train — switches, snapshots, disk, experiments, queue

**Files:** Modify `web/src/features/train/*`, `web/src/api/types.ts`, `web/src/content/explain.ts`; create `web/src/features/train/{Experiments,BreakIt}.tsx`; tests alongside.

**Behaviour:** The form renders the `"switch"` fields in a "Break it" group, each with its help, `look_for` and `why`; a model with any switch on is marked on the run page and list. The live estimate comes from `POST /api/kinds/{id}/estimate` (debounced; parameters, the device Auto will use, disk for checkpoints and snapshots). Snapshot interval field with an "about 20 across the run" button. Starting while a run is active says "This will queue behind run X" and queues. An **Experiments** tab lists the catalogue: the question, what to look for, the measured result if any, dataset and tokeniser pickers, and "Run both" (posts the experiment, opens its page). Explain topics: `break_it`, `experiments`, `snapshots`.

- [ ] **Step 1: Failing tests:** switches render with look-for text; the estimate request carries the current config and its disk figure shows; "about 20" sets `snapshot_interval = max(1, steps // 20)`; submitting while active shows the queue notice and posts; "Run both" posts `{catalogue_id, dataset_id, tokeniser_id}` and navigates; states.
- [ ] **Step 2:** Run, fail, implement, pass; typecheck, build; checked in the browser. Commit.

### Task 15: Runs — compare, experiment page, delete, disk, queue

**Files:** Create `web/src/features/runs/{CompareRuns,ExperimentPage,DeleteRun}.tsx`, `compare.ts`; modify the runs list, run view and routes; tests.

**Behaviour:** The runs list shows queue position, experiment tag, switches-on marker, disk used, and checkboxes with "Compare selected" → `/runs/compare?ids=a,b,c`. Compare: one `LineChart` of training and validation loss for every run (x by step or by tokens seen), a table of only the settings that differ (`settingsDiff(runs) -> rows`, pure, in `compare.ts`), final losses, and samples at the nearest matching evaluation steps side by side. Experiment page (`/experiments/:id`): the question, what to look for, why, the two runs' status, then the compare view for them and a link to the panel named in `where`. Delete run and delete snapshots with a confirmation naming what is removed and how much disk; refused states shown. Uses `/losses`, never `/metrics`, for comparison.

- [ ] **Step 1: Failing tests:** `settingsDiff` returns only differing keys and is empty for identical configs; the chart gets one training and one validation series per run; x-by-tokens multiplies steps by `tokens_per_step`; delete asks, calls DELETE and leaves the page; a 409 on delete is shown; the experiment page shows both runs and the look-for text; states.
- [ ] **Step 2:** Run, fail, implement, pass; typecheck, build; browser check. Commit.

### Task 16: Explore — the Walkthrough

**Files:** Create `web/src/features/explore/{Walkthrough,TraceValue,walk.ts}.tsx`; modify `CodeExcerpt` (a `highlightLine` prop), Explore sections, explain topics `walkthrough` and one per step group (`walk_embeddings`, `walk_attention`, `walk_mlp`, `walk_unembed`); tests.

**Behaviour:** A panel (shown when the kind has `walkthrough`) for the chosen prompt and token: a list of the steps grouped by stage and block, the current step in the centre with its formula, shapes, inputs and output drawn by `TraceValue` (a vector as a strip of cells with the number on hover and focus and a copy-as-list button; a matrix as a `Heatmap` with the row in use marked; a scalar as a number), the sentence `note`, and beside it the `CodeExcerpt` with that step's line highlighted and scrolled into view. Next and Previous (buttons and arrow keys), a head picker for attention steps, "jump to block N". `walk.ts`: `groupSteps`, `nextStep`, `prevStep`, pure. One request per (checkpoint, ids, position, head).

**The flow view** (owner's request, 2026-11-28, after Transformer Explainer's main diagram): above the step-by-step view, the whole forward pass as one connected, animated diagram of the person's own model and prompt — the tokens on the left; their embedding vectors; each block with its attention heads and MLP; the residual stream running through; the final norm and unembedding; the probability bars on the right — with curved links whose weight shows real quantities (attention from the chosen token to earlier tokens inside a block; the size of what each component adds to the stream), animated in data-flow order, zoomable and pannable. Hovering or focusing a part highlights what feeds it and what it feeds; selecting a part opens that step in the step-by-step view below. Built with D3 inside one React component; values come from the same trace and from the attention rows already fetched (no illustrative data). Before writing it, open Transformer Explainer and its source repository, read its licence, and record both in the report: take its ideas freely; reuse its code or assets only if the licence allows, and then with attribution in `THIRD-PARTY.md` and a credit on the panel. Either way the panel credits the inspiration and links to it through `SeeElsewhere`.

- [ ] **Step 1: Failing tests:** stepping moves through every step in order and stops at the ends; choosing a head re-requests with that head; the excerpt receives the step's `excerpt` and `line`; a vector cell exposes its exact value to keyboard users; a model whose trace lacks MLP steps shows no MLP group; the panel is absent for a kind without the ability; the flow view draws one node per token, block, head and output candidate from the trace and one link per attention weight above a threshold, selecting a node sets the current step, and it has a text alternative; states.
- [ ] **Step 2:** Run, fail, implement, pass; typecheck, build; browser check in both themes on a Tiny and a Medium-shaped run (the step view must stay readable at width 288; the flow view must stay smooth with 6 layers × 6 heads and 64 tokens, thinning links if it must and saying so). Commit.

### Task 17: Runs — One step

**Files:** Create `web/src/features/runs/{OneStep,UpdateArithmetic}.tsx`; modify the run view and checkpoint list (an "Open one step" link per full checkpoint and "from fresh weights"); explain topics `one_step_batch`, `one_step_backward`, `one_step_update`; tests.

**Behaviour:** `/runs/:id/one-step?step=N&seed=S`: five stages down the page as in the spec — the batch (inputs above targets, shifted by one, as `TokenStrip`s); forward (loss, and per-position loss shaded over the text); backward (gradient norm per layer as bars ordered output → embeddings, total against the clipping threshold); the optimiser (a weight picker: "largest gradient" or a parameter name and index; `UpdateArithmetic` renders the reported arithmetic line by line with each number labelled); after (loss before and after, the fall). "Step again" increases `steps` by one and shows the history as a small chart; "New batch" changes the seed. Excerpts: `get_batch`, `training_step`, `lr_schedule`, and the optimiser's.

- [ ] **Step 1: Failing tests:** the request carries step, seed, steps and weight; "Step again" requests `steps + 1` and the history chart gains a point; choosing a weight re-requests; the arithmetic shows the reported numbers; a snapshot-only run explains it needs a full checkpoint; states.
- [ ] **Step 2:** Run, fail, implement, pass; typecheck, build; browser check. Commit.

### Task 18: Explore — Attribution and switching off

**Files:** Create `web/src/features/explore/{Attribution,SwitchOff,ablation.ts}.tsx`; modify `OddsPanel`, `StepThrough`, Explore state (`off=` in the URL), explain topics `attribution`, `ablation`; tests.

**Behaviour:** Attribution panel (ability `components`): candidate picker (default the top guess; any candidate from the odds list), a signed bar per component grouped by layer (embeddings, each head, each MLP), sorted or in model order, with the sum and the stated approximation. Switch-off control: a layers × heads grid of toggles plus an MLP toggle per layer and a "whole block" toggle, zero or average mode; with anything off, the odds panel shows before and after bars and the change in the candidate's probability, a banner says the model is damaged and lists what is off, and step-through generates from the damaged model. State lives in the URL (`off=h0.1,m2&mode=mean`). `ablation.ts`: `parseOff`, `formatOff`, `toggle`, pure.

- [ ] **Step 1: Failing tests:** `parseOff`/`formatOff` round-trip; toggling a head adds it to the URL and the odds request carries the ablation; the odds panel shows baseline against damaged; the banner lists components; step-through's generate request carries the ablation; clicking a bar in Attribution toggles that component; states.
- [ ] **Step 2:** Run, fail, implement, pass; typecheck, build; browser check. Commit.

### Task 19: Explore — Surprise and Neurons

**Files:** Create `web/src/features/explore/{Surprise,Neurons}.tsx`; explain topics `surprise`, `neurons`; tests.

**Behaviour:** Surprise: a text box (default: a passage of the run's validation text if the dataset is available, else the prompt), the text drawn as tokens shaded by loss on the heat scale with a legend in nats and as probability, the mean ("this is the loss"), a selected token's probability, rank and what was expected, notes on windows and truncation, and a second-checkpoint picker that switches the shading to the difference on the diverging scale. Neurons: status and a "Build the index" button with progress from `neurons.progress`; a layer picker and a neuron picker ordered by "most active at the chosen token"; for a neuron its firing rate, its top passages with the activation drawn across each, and the tokens it raises and lowers; the honest note that most neurons here have no tidy meaning.

- [ ] **Step 1: Failing tests:** submitting text posts it and shades tokens by loss; the first token is drawn as "nothing to predict from"; choosing a second checkpoint requests with `step2` and uses the diverging scale; `text_too_long` shows the limit; Neurons shows the build button when `none`, progress when building, the picker when ready; choosing a neuron requests it; panels absent without the abilities; states.
- [ ] **Step 2:** Run, fail, implement, pass; typecheck, build; browser check. Commit.

### Task 20: Runs — Timeline

**Files:** Create `web/src/features/runs/{Timeline,Scrubber}.tsx`; explain topic `timeline`; tests.

**Behaviour:** `/runs/:id/timeline`: a `Scrubber` over the run's available steps (slider, play/pause, speed, keyboard) driving four views that share it: one head's attention over a fixed prompt (layer and head pickers; the strip animates), the aligned vocabulary map (points move between frames; a note says frames are rotated to match), the surprise shading of a fixed passage with its mean loss, and the sample text at the nearest evaluation. A run with fewer than three steps available explains how to get more (the snapshot setting) with a link to Train pre-filled from this run.

- [ ] **Step 1: Failing tests:** the scrubber steps through the steps and play advances on a fake timer; each view shows the frame for the scrubbed step; changing head re-requests the attention timeline; fewer than three steps shows the explanation and link; states.
- [ ] **Step 2:** Run, fail, implement, pass; typecheck, build; browser check on a run with 20 snapshots. Commit.

### Task 21: Datasets — sources and statistics

**Files:** Modify `web/src/features/datasets/*`; create `Sources.tsx`, `Stats.tsx`; `api/client.ts` (multipart upload with progress); explain topic `datasets_sources`; tests.

**Behaviour:** The new-dataset form builds a list of sources: add a folder (path, extra extensions as chips), a web address, a public text from the list (with its size and licence shown), upload files (drag and drop or picker, progress per file, size limit stated), paste text (title and text), or the built-in sample; any mixture; remove a source before creating. The detail page lists sources with what was taken from each, skipped files with reasons, and a data explorer: statistics (characters, words, lines, distinct characters), commonest characters and words, a word-frequency curve against rank (the Zipf plot, log-log), the distribution of line and file lengths, a search box that finds a word or phrase in the text with its contexts, and a per-file breakdown with the note on what a model can learn from this much text. The Outpost guides stay the suggested first folder.

- [ ] **Step 1: Failing tests:** adding three kinds of source posts them in order; an upload posts multipart and its returned id is used; `upload_too_large` shows the limit; removing a source removes it from the request; the detail page renders sources and stats; states.
- [ ] **Step 2:** Run, fail, implement, pass; typecheck, build; browser check. Commit.

### Task 22: "Reproduce this" snippets

**Files:** Create `server/modellab/snippets/{__init__,templates,routes}.py`, `server/tests/test_snippets.py`; `web/src/components/ReproduceThis.tsx`; add it to every Explore panel, One step, and the run view's loss chart; tests.

**Interfaces — produces:** `GET /api/snippets` → names; `POST /api/snippets/{name} {run_id, step, ids | text, position?, layer?, head?, temperature?, top_k?, candidate?, ablation?, seed?}` → `{"code": str, "expects": str}`: a Python snippet of at most about 25 lines using only `modellab.lab`, `torch` and the model's own modules, with the values filled in, that prints the same number(s) the panel shows; `expects` says what it prints. Names: `tokens`, `embeddings`, `attention_row`, `logit_lens`, `odds`, `attribution`, `ablation`, `surprise`, `neuron`, `trace_step`, `one_step`, `loss_curve`. `ReproduceThis` shows the code with copy and "how to run this" (from the repository: `cd server && uv run python`, then paste).

- [ ] **Step 1: Failing tests:** for every name, the rendered snippet is executed in a subprocess against a trained test run and its printed value matches the corresponding API's (parsed, 1e-3); snippets import nothing outside `modellab.lab`, `torch`, `math`, `json`; an unknown name is 404; the web button requests with the panel's current inputs and copies the code.
- [ ] **Step 2:** Run, fail, implement, pass. Commit.

### Task 23: Examples and attention in plain NumPy

**Files:** Create `examples/{README.md,train_tiny.py,sample.py,read_attention.py,logit_lens.py,one_training_step.py,train_bpe.py,score_text.py,attention_numpy.py}`, `docs/concepts/attention-in-numpy.md`, `server/tests/test_examples.py`.

- Each script: under about 60 lines with comments, runnable as `cd server && uv run python ../examples/<name>.py` with no arguments (it uses the built-in sample text and a temporary data folder, and takes seconds), printing what it did. `train_tiny.py` trains in about 30 lines of its own using the lab's `GPT`, tokeniser and `training_step`.
- `attention_numpy.py`: loads a checkpoint's weights into NumPy arrays and computes one whole block (layer norm, attention with the causal mask, MLP with GELU written out, residual adds) and the final unembedding with arrays only, printing the top next tokens; no `torch` import after the weights are exported. The concept guide walks through it beside the PyTorch code.

- [ ] **Step 1: Failing tests:** every example runs with exit code 0 in under 30 s and prints non-empty output; `attention_numpy`'s logits match the PyTorch model's (1e-4) and the module's source contains no `torch.` use after the export function; the examples README lists every script.
- [ ] **Step 2:** Run, fail, write, pass. Commit.

### Task 24: Build-it-yourself exercises

**Files:** Create `exercises/{README.md,conftest.py}`, `exercises/NN_<name>/{exercise.py,test_exercise.py,HINTS.md}` for: `01_char_tokeniser`, `02_bpe_merge_step`, `03_embeddings`, `04_one_attention_head`, `05_causal_mask`, `06_multi_head_attention`, `07_mlp`, `08_block`, `09_full_model`, `10_loss`, `11_training_step`, `12_sampling`; `docs/build-your-own.md`; `server/tests/test_exercises.py`.

- Each `exercise.py` has the function or class to write with its signature, a docstring stating exactly what it must do with shapes, and `raise NotImplementedError`. Each `test_exercise.py` tests behaviour (shapes, a worked small example with known numbers, properties such as "rows sum to 1" and "an earlier output does not change when a later token changes"), not the lab's internals. `HINTS.md` gives graded hints and names the concept guide, the app screen and the lab file that is the answer.
- Run as `cd server && uv run pytest ../exercises/04_one_attention_head`. `conftest.py` lets `EXERCISE_SOLUTIONS=lab` substitute the lab's own implementation (through a small adapter per exercise in `exercises/solutions.py`).
- `docs/build-your-own.md`: the route through the twelve, what each teaches, and what to do afterwards (train your own model with your own pieces: a final script that assembles the person's twelve answers and trains on the sample text).

- [ ] **Step 1: Failing tests** (`test_exercises.py`): with the stubs every exercise's tests fail with `NotImplementedError` (not an import or collection error); with `EXERCISE_SOLUTIONS=lab` every exercise's tests pass; every exercise has a HINTS file naming a concept guide that exists; the final assembly script trains for 20 steps using the lab solutions.
- [ ] **Step 2:** Run, fail, write, pass. Commit.

### Task 25: The Map page, Settings and the stack guide

**Files:** Create `web/src/features/map/*`, `web/src/features/settings/*`, `docs/the-stack.md`; modify navigation, routes, `explain.ts`; tests.

**Behaviour:** **Map** (`/map`): an original diagram (SVG, from tokens) of the six layers in the spec's table, each selectable; for a layer: what problem it solves in plain words, well-known open tools as examples (with the note that these change quickly and none is endorsed), what this lab uses there and why, and "see it working": a link into the lab marked **here now** (Models → Explore and Walkthrough; Model access and serving → the chat API in Settings; Frontend → this app; Backend → `docs/architecture.md`) or **comes with** the embedding, tuning or retrieval lab. An honest summary line: today the lab shows the bottom of the stack in depth and the upper layers hardly at all. **Settings** (`/settings`): the chat API switch with what it does and its risk in a sentence, the address to give another program (`http://127.0.0.1:<port>/v1`), the model names, a "Try it" that sends one request and shows the reply, and step-by-step instructions for pointing Outpost's Chat at it (Settings → Answers from your library → More options: address and model), with the reminder that replies are continuations. `docs/the-stack.md` matches the page. **Resources** (`/resources`, and `docs/resources.md`): other tools and explainers by topic, each with what it is, what to look at there and when it is the better place to go, the date checked, and a link; the first entries are the seven the owner named (TensorFlow Playground, Transformer Explainer, TensorBloom, Weights & Biases, TensorBoard, trackio, LLaMA-Factory). Each must be fetched and read when added and described from what is actually there; one that cannot be reached from the build environment is listed with its address and "not checked" instead of a description. A small `<SeeElsewhere topic="…">` component shows the entries for a topic inside a panel; this task adds it to the Walkthrough, attention, Compare runs, Timeline and Train panels, and Task 28 to the rest.

- [ ] **Step 1: Failing tests:** every resource has a title, an address, a "checked" date or "not checked", and a topic that some panel uses; `SeeElsewhere` renders the entries for its topic as external links that open in a new tab with `rel="noreferrer"`; every layer renders with its three parts and a marked link; "here now" links resolve to routes that exist; the switch reads and writes `/api/settings`; the address uses the page's port; "Try it" posts to `/v1/chat/completions` and shows the text; with the switch off the instructions say to turn it on; states.
- [ ] **Step 2:** Run, fail, implement, pass; typecheck, build; browser check. Commit.

### Task 26: Storage and an archive location

**Files:** Create `server/modellab/storage.py`, `storage_routes.py`, `web/src/features/storage/*`; modify `settings.py`, `training/runs.py`, `kinds/registry.py`, navigation; tests `test_storage.py`, web tests.

**Interfaces — produces:**
- `GET /api/storage` → `{"data_dir", "free_bytes", "total_bytes", "items": [{"type": "run" | "dataset" | "tokeniser" | "upload", "id", "name", "bytes", "archived": bool}], "archive": {"path", "connected": bool, "free_bytes"} | null}`.
- `PUT /api/settings {"archive_dir": str | null}`: the folder must exist, be writable, not be inside the data folder nor contain it; the lab writes `.modellab-archive.json` `{"id"}` at its root and records the id; at start-up and on each use the marker is checked (a different or missing marker → `connected: false`).
- `POST /api/runs/{id}/archive` and `/restore`: background tasks with `storage.progress` events that copy `checkpoints/` and `snapshots/` to `<archive>/runs/<id>/`, verify sizes, then remove the source (copy, verify, then delete; never a bare move across disks). `RunInfo` gains `archived: bool`. Refused for the active or a queued run.
- `load_adapter` reads an archived run's checkpoint from the archive; archive not connected → `LabError("archive_not_connected", …)`. Continue and One step on an archived run say to restore it first. Deleting an archived run removes its archive folder too, only when connected (else refused).
- Web **Storage** page: usage by item with delete, free space, the archive setting with its explanation (why training stays local), archive/restore per run with progress, and the marked state in the runs list.

- [ ] **Step 1: Failing tests:** archive then explore from the archive works; restore brings the files back byte for byte; an interrupted archive (kill between copy and delete) leaves a usable run and is completed or cleaned at the next start; a folder without the lab's marker at the configured path is `connected: false` and nothing is read from it; the archive folder inside the data folder is refused; archiving the active run is refused; usage totals match the folders.
- [ ] **Step 2:** Run, fail, implement, pass; web tests, typecheck, build; browser check. Commit.

### Task 27: Export for Ollama (time-boxed experiment)

**Files:** Create `server/modellab/export/{__init__,gguf.py,routes.py}`, `docs/export-for-ollama.md`, `server/tests/test_export.py`; web: an "Export for Ollama" action on a checkpoint (only if the experiment succeeds).

- Write a checkpoint as GGUF for the GPT-2 architecture (the `gguf` Python package for writing; tensor names and metadata as the GPT-2 converter in llama.cpp produces them), with the tokeniser expressed as that runtime expects. Try the character tokeniser first, then byte-pair. A model trained with any break-it switch on is out of scope.
- Verify with a GGUF runtime available as a Python package (`llama-cpp-python`, CPU build): load the file, and for 20 fixed prompts compare the runtime's tokenisation with the lab's and its next-token distribution with the lab's (top-5 the same and probabilities within 1e-2). Ollama itself is not available in the build environment; the doc gives the owner the three commands to confirm with real Ollama.
- **If it matches** for a tokeniser type: ship `POST /api/runs/{id}/export/gguf {step}` (a background task writing `<data>/exports/<run>-<step>.gguf` and a `Modelfile` with a template that reproduces the lab's chat layout), the checkpoint action, and the doc: what was verified, the commands (`ollama create … -f Modelfile`, `ollama run …`), and the known differences (stated cases where tokenisation differs).
- **If it cannot be made to match** within the time box (two fix attempts after the first failure, per tokeniser type): ship no export for that type; the doc records what was tried, the exact mismatch with evidence, and why; the route that will work (the tuning lab) is named.
- Dependencies added only if the export ships; `llama-cpp-python` is a test-only dependency either way and its tests are marked `slow`.

- [ ] **Step 1:** Write the verification test first (it defines success).
- [ ] **Step 2:** Attempt, verify, ship or document. The report states plainly which outcome, per tokeniser type, with the comparison numbers. Commit.

### Task 29: Context, made visible (done before Task 28)

**Files:** Modify `server/modellab/chat/routes.py` (the `prompt` event), `web/src/features/chat/*`; create `web/src/features/chat/ContextBar.tsx`, `context.ts`, `docs/concepts/context.md`; explain topic `context`; tests.

**Interfaces — produces:**
- The chat stream's `prompt` event gains `"segments": [{"kind": "you" | "model" | "cue", "turn": int, "tokens": int, "start": int}]` (token offsets into the prompt ids it already carries), `"window": int` (the model's context length), `"total": int`, and `"dropped": int` (how many tokens at the front the model will not see on its first step: `max(0, total − window)`, and note that generation slides further as it writes).
- `context.ts` (pure): `layout(segments, window, total) -> {visible: Segment[], dropped: Segment[], fill: number}` splitting a segment that straddles the cut.
- `ContextBar`: a bar the length of the window with the visible segments drawn to scale and labelled (turn number and who), the dropped part shown struck through to its left with its token count, the percentage full, and a readout per segment on hover and focus; below it one sentence in plain words ("The model can see 128 tokens. This conversation is 171, so the first 43, all of your first message, are no longer visible to it."). It sits beside the existing "exact text sent to the model" toggle, and updates as the reply streams (each generated token adds to the last segment and can push more off the front).
- `docs/concepts/context.md` and the `context` explain topic as the spec's section P describes, each claim checked against the code (`model/sampling.py` for the sliding window; `chat/routes.py` for what is re-sent).

- [ ] **Step 1: Failing tests:** the `prompt` event's segments tile the prompt exactly (their token counts sum to `total`) and `dropped` is right at, below and above the window; `layout` splits a straddling segment and reports fill; the bar shows the dropped count and the sentence names what was lost; a short conversation shows nothing dropped; the bar grows with streamed tokens; states.
- [ ] **Step 2:** Run, fail, implement, pass; web tests, typecheck, build; browser check with a conversation long enough to overflow a Tiny model's context. Commit.

### Task 30: Network mode (done before Task 28)

**Files:** Modify `server/modellab/{config,__main__,app,hosts}.py`, `datasets/{store,routes}.py`, `settings.py`, `scripts/start.sh`; create `server/modellab/access.py`, `web/src/features/access/*`; modify `web/src/api/{client,events}.ts`, `Layout`; tests `test_access.py`, web tests; `docs/running-on-another-machine.md`.

**Interfaces — produces:**
- Start-up settings (environment, read once; never changeable from the browser): `MODELLAB_NETWORK=1` switches network mode on; `MODELLAB_BIND` (default `0.0.0.0` in network mode, `127.0.0.1` otherwise); `MODELLAB_HOSTS` (comma-separated names and addresses the server is reachable at, added to the loopback names for the Host and Origin checks; in network mode with none given, the machine's own addresses and hostname are used and printed); `MODELLAB_ROOTS` (path-separated folders dataset sources and the archive may be inside; required in network mode, else start-up refuses with a clear message).
- `access.py`: a token of 32 random bytes (URL-safe), created on first start in network mode, stored at `<data>/access-token` with owner-only permissions, printed once in the terminal with the address to open. Every request not from a loopback client address must carry it (`Authorization: Bearer …`; for the event stream and file downloads, a same-site cookie set by `POST /api/access {token}`), compared in constant time; failures are 401 in the LabError shape (`access_required`), with a small delay and a per-address limit on attempts. Loopback clients need no token. With network mode off none of this exists and behaviour is exactly as now.
- Folder confinement in network mode: `source_dir`, folder sources, the default-source suggestion and `archive_dir` are resolved (symlinks followed) and must be inside a root (`path_not_allowed`); `GET /api/roots` lists the roots and `GET /api/browse?path=` lists sub-folders inside them for a picker. Uploads and pasted text are unaffected.
- `GET /api/system` gains `"network": bool`, `"machine": str` (hostname), `"roots"`, and what a future fleet control point needs: `"version"` (the lab's version from the package metadata plus the git commit if available), `"cpu_count"`, `"memory_bytes"`, `"free_disk_bytes"` (data folder), and `"activity": {"active_run": id | null, "queued": int}`. The `/v1` chat API requires the token too (as a Bearer key, which is how other programs send one).
- Web: when a request answers `access_required`, an access page asks for the token, posts it, and returns to where the person was; the header shows the machine name and a "network mode" marker; the dataset form's folder field becomes a picker limited to the roots.
- `docs/running-on-another-machine.md`: the SSH tunnel (works with no change), network mode step by step, what plain HTTP on a home network means, and why not to expose it to the internet (use a tunnel or a private network tool such as Tailscale). `scripts/start.sh` passes the settings through.

- [ ] **Step 1: Failing tests:** with network mode off, nothing changes (binds loopback; no token file; `/api/roots` says no roots); with it on: a non-loopback client without the token gets 401 on an API route, the event stream, a `/v1` route and a static-asset route that needs none stays reachable for the access page; with the token it works; a wrong token is refused and repeated wrong tokens are slowed; a loopback client needs none; a dataset from a folder outside the roots is `path_not_allowed`, including through a symlink that points out and `..`; `/api/browse` cannot list outside the roots; start-up in network mode without roots refuses; a Host header that is not a configured name is still refused; the token file is created with mode 0600.
- [ ] **Step 2:** Run, fail, implement, pass; web tests, typecheck, build; check for real from a second network address (bind a second address or use the container's own non-loopback address) that the access page works and that the event stream connects after signing in. Commit.

### Task 31: Docker (after Task 30, before Task 28)

**Files:** Create `Dockerfile`, `.dockerignore`, `compose.yaml`, `compose.gpu.yaml`, `docs/docker.md`, `server/tests/test_container_config.py`; modify `server/modellab/{config,__main__}.py` only if Task 30's settings do not already cover what is needed.

- **Image** (multi-stage): a Node stage builds `web/dist`; a Python 3.13 slim stage installs the server with `uv` from the lock file (CPU PyTorch wheels) and copies the built web app; runs as a non-root user; `MODELLAB_DATA=/data` (a volume); `EXPOSE 8321`; a `HEALTHCHECK` on `/api/system`; the entry point is `python -m modellab`; stops promptly on `docker stop` (SIGTERM reaches the server, which already shuts down within a few seconds). Keep the image as small as is reasonable and say its size in the docs.
- **Inside a container the server must listen on all interfaces** to be reachable through the published port, while staying loopback-only from the host's point of view: `compose.yaml` sets `MODELLAB_BIND=0.0.0.0` and publishes `127.0.0.1:8321:8321`. Binding wider than loopback without network mode must keep every existing protection (the Host and Origin checks for the loopback names) and add no token; since a container's clients arrive from the bridge address, not loopback, make sure Task 30's "loopback clients need no token" rule is not what protects this case (network mode is off here, so no token applies at all). If `MODELLAB_BIND` wider than loopback with network mode off is not allowed by Task 30's code, add an explicit `MODELLAB_CONTAINER=1` that permits it and prints a line saying the port must be published to loopback only.
- **`compose.yaml`**: the service, the data volume, an optional read-only mount for training text at `/texts` (commented example pointing at `../outpost/docs`), and commented settings to switch network mode on (`MODELLAB_NETWORK`, `MODELLAB_HOSTS`, `MODELLAB_ROOTS=/texts`, publishing on all interfaces). **`compose.gpu.yaml`**: an override for Linux with the NVIDIA container toolkit (device reservation, and an image build argument selecting CUDA wheels).
- **`docs/docker.md`**: opens by saying Docker is optional and that running directly on the machine (`scripts/start.sh`) is the recommended way, especially on a Mac; then build and run in three commands; where the data lives and how to back it up; mounting text; network mode in a container; the GPU override; and plainly: Docker on a Mac cannot use the Apple GPU, so a container there trains on the CPU and the ordinary install is the faster choice on a Mac.
- Docker may not be available in the build environment. If it is, build the image and run the smoke check for real (container starts, `/api/system` answers, the web app loads, a Tiny run trains, `docker stop` returns within 10 s, data survives a restart). If it is not, say so plainly in the report and the docs ("not built or run by the authors' tooling; please report problems"), validate what can be validated without it (`docker compose config` if the CLI exists; otherwise a YAML parse and a lint of the Dockerfile's instructions), and leave a ticket for the owner to try it.

- [ ] **Step 1: Failing tests** (`test_container_config.py`, no Docker needed): the compose files parse; the default compose publishes the port on `127.0.0.1` only and does not switch network mode on; the Dockerfile does not run as root and sets `MODELLAB_DATA`; with the container settings the app answers a request whose Host is `127.0.0.1:8321` from a non-loopback client address and refuses a foreign Host; `.dockerignore` excludes `data/`, `node_modules/`, `.venv/` and `.git/`.
- [ ] **Step 2:** Run, fail, implement, pass; build and smoke-test if Docker is available; report exactly what was and was not verified. Commit.

### Task 28: Documentation, end-to-end and a final pass over the teaching text

**Files:** Modify `README.md`, `docs/walkthrough.md`, `docs/architecture.md`, `docs/glossary.md`, `docs/concepts/README.md`, `docs/adding-a-model-kind.md`, `CONTRIBUTING.md`, `THIRD-PARTY.md`, `server/tests/test_docs.py`, `e2e/lab.spec.ts`; create `docs/concepts/{following-one-token,one-training-step,attribution-and-ablation,surprise,neurons}.md`, new screenshots.

- Concept guides for each new idea in the established form (plain idea; arithmetic with shapes in the code's names; See it; Read it; common misunderstandings), agreeing with `explain.ts` and the code.
- README: a **"Ways to run it"** section near the top, as a short table, so nobody is left guessing (owner's instruction, 2026-11-29): **directly on your machine** (`scripts/start.sh`; the recommended way, and the only way to use a Mac's GPU; macOS on Apple Silicon and Linux); **in Docker** (optional; CPU only on a Mac; GPU on Linux with NVIDIA); **on another machine, used from this one** (SSH tunnel with no set-up, or network mode with a token on a trusted home network); with one line each on when to choose it and a link to its guide. The install section leads with the direct install on a Mac. Then: the new screens in the map of screens and screenshots; "Break it" and experiments; other data; the exercises and examples; the chat API and Outpost; the programme (projects 2 to 5 from the spec, marked not built, with the stated aim of exporting for Outpost and scoring with Outpost's own tests).
- Architecture: new routes, abilities, snapshots against checkpoints, the queue, uploads, settings, the `/v1` API; `adding-a-model-kind.md`: the new abilities and what each needs from an adapter.
- Glossary: every new term in `explain.ts` and the new settings fields. `test_docs.py` covers the new guides, excerpts, step anchors and screenshots.
- End to end (internet blocked, as now): one journey — upload a text file and paste a note into a dataset; run a guided experiment (both runs queued, Tiny, few steps); open Compare; open the Walkthrough and step three steps; switch a head off and see the odds change; open Surprise; open One step and step again; turn the chat API on and call `/v1/chat/completions` from the test.
- A final read of every new `explain.ts` topic and guide against the code it describes, fixing anything inaccurate, and a check that every new panel has its "Reproduce this".


**The learning path** (the owner's list, 2026-11-29): a page, linked from Home and the README, that names the eight things a person should come away understanding and, for each, what it is in two sentences, where the lab teaches it (links to the screens and guides), something to do there, and a question to check yourself: tokenisation (how text becomes numbers); embeddings (how models represent meaning); neural networks (how weights and layers work); attention (how transformers use context); backpropagation (how models learn from mistakes); loss functions (how learning is measured); GPU infrastructure (why compute, memory, bandwidth and parallelism matter); inference (how a trained model generates responses). This task checks each of the eight is actually covered end to end by what was built and lists any gap in the report. Two known thin spots to fill here: (1) neural networks from the very start — a short guide with one neuron, then one layer, then the lab's MLP, using the lab's own numbers, with `SeeElsewhere` to TensorFlow Playground; (2) GPU infrastructure beyond the lab's own meters — a guide on what a GPU does differently from a CPU (many small sums at once), why memory limits model and batch size, what bandwidth means (memory and storage speed feeding the processor, links between machines), and what parallelism across cards and machines involves, stating plainly which parts the lab measures on the person's machine and which it can only describe.


**Every document readable inside the app** (the owner, 2026-11-29: "all the docs make sure are in the UI"): a **Guides** section in the navigation that shows every Markdown file under `docs/` (not `docs/superpowers/`, which is working material) and the README, rendered in the app from the same files (bundled at build time, no network; headings as anchors, tables, code blocks with copy, relative links between documents and to source files working inside the app, images bundled), with a contents list grouped by purpose (start here and the learning path; how it works; each screen's guide; experiments and their measured results; the data pipeline; running it: Mac, Docker, network, NAS; reference: glossary, architecture, adding a model kind; third-party notices and licences), search across them, and "On this page". Every screen's help links to its guide and every guide links to the screen it describes. The glossary's terms are linked where they first appear in a guide. One source of truth: the files in `docs/` are what the app shows and what GitHub shows. Tests: every `docs/*.md` file and the README appears in the Guides contents (a new file without an entry fails the test); every relative link and anchor in every document resolves; every route named in a document exists; every explain topic that names a guide points at one that exists.

- [ ] **Step 1: Failing tests:** extend `test_docs.py` and the e2e spec first; see them fail.
- [ ] **Step 2:** Write, pass all three suites (e2e twice). Commit.
