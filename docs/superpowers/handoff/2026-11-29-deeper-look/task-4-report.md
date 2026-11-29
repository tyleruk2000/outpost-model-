# Task 4 report: abilities, component outputs and the public `lab` module

Commit: `f5b4058 Abilities, component outputs and the public lab module` (branch `claude/friendly-edison-ja2seg`, not pushed).

## What I implemented

**Abilities (`kinds/base.py`, `gpt_kind.py`, `routes.py`)**
- `ABILITIES` in `base.py` maps each ability to a phrase for refusals: `surprise`, `components`, `neurons`, `timeline`, `walkthrough`, `one_step`.
- `ModelKind.abilities: list[str]` is what a kind can offer at best. The GPT's is `["surprise", "components", "neurons", "timeline", "walkthrough", "one_step"]`. `GET /api/kinds` returns it as `abilities`.
- `ArchInfo.abilities` holds what the loaded model's build allows. The GPT adapter drops `components` when `use_residual` is off and `neurons` when `use_mlp` is off.
- `require_ability(adapter, name)` returns the adapter, or raises `LabError("ability_unavailable", "This <kind> model cannot show <phrase>.", hint)`. An adapter whose `describe()` has no `abilities` key counts as offering none.
- `ComponentAdapter(GeneratingAdapter, Protocol)` declares `forward(ids, want, ablation=None)`, `generate(ids, ablation=None, **options)`, `components(ids)` and `mlp_activations(ids)`.
- The test `DummyKind` gained `abilities = []`, and `DummyAdapter.describe()` gained `"abilities": []`.

**Component outputs (`GPTAdapter` in `gpt_kind.py`)**
- `components(ids)` returns:
  - `embed (T,C)`: `resid[0]` from `Capture`;
  - `heads (L,H,T,C)`: the input to `attn.proj` (the joined mixed values) split by head, then `einsum("thd,chd->htc", z, W.view(C,H,D))`;
  - `attn_bias (L,T,C)`: `proj.bias` expanded to every position;
  - `mlps (L,T,C)`: each MLP module's output, or zeros for an attention-only model;
  - `final_scale`: `{"mean_removed", "std" (T,1), "weight" (C,), "bias" (C,)}`;
  - `final_bias_logits (V,)`: `head.weight @ bias`.
- The docstring writes out the arithmetic with shapes: logits = Σ_p ((p − mean(p)) / std · weight) @ head.weightᵀ + final_bias_logits. A test shows this is exact. With `use_layer_norm` off the scale is the identity (mean_removed False, std 1, weight 1, bias 0).
- With `use_residual` off it raises `ability_unavailable`, saying there is no running sum to split.
- `mlp_activations(ids)` returns `(L,T,4C)`: the input to each `mlp.proj`, which is the output after GELU. With `use_mlp` off it raises `ability_unavailable`.
- Both use forward hooks on the model's own modules, through a small `_Recorder` context manager that removes the hooks on exit. Each hook records only on the thread that registered it, because the cached adapter is shared between request threads. `gpt.py` gained no capture lines.
- `forward(ids, want, ablation=None)` builds `Edits` from the plain dict and turns its `ValueError` into `bad_ablation`. The prompt checks are now in `_check_ids`, shared with `components` and `mlp_activations`.
- `generate(ids, ablation=None, **options)` checks the ablation before anything runs (`bad_ablation`). With an ablation it runs `sampling.generate` on `_AblatedGPT`, a thin `nn.Module` that holds the same model and calls it with `edits=`, with `use_cache=False`. `sampling.py` is unchanged. Without an ablation it runs exactly as before.

**Edits (`model/edits.py`, `model/gpt.py`)**
- New component kind `"attn_bias"` (layer only; giving a head is refused). `LayerEdits` gained an `attn_bias` flag and `edit_attn_bias(out, bias)`, which subtracts the bias in "zero" mode. In "mean" mode it leaves the bias, because a constant's mean over positions is itself, and the docstring says so.
- `gpt.py` gained one line after `out = self.proj(out)` in `CausalSelfAttention.forward`:
  `out = edits.edit_attn_bias(out, self.proj.bias)  # (B, T, C): unchanged unless an edit names it (edits.py)`
  It sits inside the `attention` excerpt, next to the existing `edit_heads` line. I also updated two docstrings to mention the bias. No other change to `gpt.py`.

**`modellab/lab.py`**
- `open_lab(data_dir=None) -> Lab`: uses `MODELLAB_DATA` or the default through `config.default_data_dir()`. It registers the built-in kinds lazily, only if `gpt` is not registered yet, and reads nothing.
- `Lab.runs()` lists every run, newest first (`RunStore.list()`).
- `Lab.load(run_id, step=None)`: fixes the latest step first, then calls `registry.load_adapter(..., device="cpu")`, so it works for snapshots and shares the adapter cache.
- `load` returns a `Loaded` with:
  - `.run`, `.step`, `.model` (the `GPT`), `.tokeniser`, `.adapter` and `.config` (the `GPTConfig`);
  - `.encode` and `.decode`;
  - `.forward(ids, capture=True) -> (logits (B,T,V), Capture | None)`, under `no_grad`, taking a list or a (B,T) tensor.
- A run of another kind gets `LabError("not_a_gpt")`.
- The module docstring has a ten-line usage example, and a test runs it.
- Importing it does not import `modellab.app` and starts no threads (checked in a subprocess). It does import `modellab.errors`, and that imports fastapi.

**Docs**: `docs/architecture.md` (abilities, ComponentAdapter, the lab module) and `docs/adding-a-model-kind.md` (the `abilities` member, `ArchInfo.abilities`, ComponentAdapter, `require_ability`).

## Tests

- New `tests/test_abilities.py` (27 tests):
  - the kind's abilities, `/api/kinds` and per-model abilities;
  - `require_ability` accepts the GPT and refuses the `DummyAdapter` and a no-MLP model;
  - component shapes;
  - components sum to the final stream (atol 1e-4), for the full model and with no layer norm, no positions and untied weights;
  - unembedding the sum gives the logits;
  - contributions through the fixed final scale sum to the logits exactly, with and without layer norm;
  - the identity scale;
  - no MLPs gives zero MLP contributions;
  - no residuals is refused;
  - a last-layer head's contribution equals what zeroing it removes (attention-only model);
  - `bad_prompt`;
  - MLP activations are what `mlp.proj` reads, and are refused without MLPs;
  - forward with an ablation equals the model with those `Edits`;
  - a whole block, with its `attn_bias`, is skipped exactly;
  - bad ablations give `bad_ablation` from both forward and generate;
  - generate with an empty ablation gives the same greedy tokens, uncached;
  - generate with an ablation follows the damaged logits and leaves the model as it was.
  The models in these tests have every parameter randomised (std 0.2), so biases and norm weights are not trivial.
- New `tests/test_lab.py` (8 tests):
  - import starts nothing and does not import `modellab.app` (subprocess);
  - `open_lab` uses the `MODELLAB_DATA` default and reads or writes nothing;
  - `runs()` lists the trained run;
  - `load` reproduces `/api/inspect`'s top candidate (id, and probability within 1e-3);
  - the `Loaded` members, CPU and eval mode;
  - a snapshot step loads, with weights equal to the snapshot file;
  - a missing run gives `run_not_found`;
  - the docstring example runs.
- `tests/test_edits.py` (+3 tests, +2 parametrised cases): the block is skipped exactly with `attn_bias`; removing only the bias takes it away; mean mode leaves the bias; `attn_bias` with a head, or with a bad layer, is refused.
- `tests/test_kinds.py`: expected `/api/kinds` keys and `describe()` now include `abilities`; `DummyKind` has `abilities = []`.

## TDD evidence

RED, before implementation:
```
$ uv run pytest tests/test_abilities.py tests/test_lab.py ... -q
E   ImportError: cannot import name 'require_ability' from 'modellab.kinds.base'
E   ImportError: cannot import name 'lab' from 'modellab'
$ uv run pytest tests/test_edits.py tests/test_kinds.py -q
FAILED tests/test_edits.py::test_zeroing_a_blocks_heads_its_bias_and_its_mlp_skips_it_exactly
FAILED tests/test_edits.py::test_removing_only_the_attention_bias_takes_it_away_from_the_stream
FAILED tests/test_edits.py::test_the_mean_of_the_attention_bias_is_the_bias_itself
FAILED tests/test_edits.py::test_out_of_range_or_unknown_components_are_refused[ablation6-head 0]
FAILED tests/test_kinds.py::test_get_api_kinds_lists_gpt_with_its_settings
5 failed, 50 passed
```
These failures were expected: none of the code existed yet, and `attn_bias` was an unknown kind.

During GREEN, one test of mine was wrong: in the last layer of a model with MLPs, the MLP also reads the head's output. I fixed the test by using an attention-only model (`use_mlp=False`), where the claim really holds. I also updated `test_describe_embedding_table_and_generate` to expect `abilities`.

GREEN:
```
$ uv run pytest tests/test_abilities.py tests/test_edits.py tests/test_kinds.py tests/test_lab.py -q
93 passed in 10.33s
$ cd server && uv run pytest -q
464 passed in 83.77s (0:01:23)
```
Output is clean. The only extra line is uv's own `UV_NATIVE_TLS` deprecation warning from the environment.

## Files changed

- `server/modellab/kinds/base.py`, `server/modellab/kinds/gpt_kind.py`, `server/modellab/kinds/routes.py`
- `server/modellab/model/edits.py`, `server/modellab/model/gpt.py` (one line, plus two docstrings)
- `server/modellab/lab.py` (new)
- `server/tests/test_abilities.py` (new), `server/tests/test_lab.py` (new), `server/tests/test_edits.py`, `server/tests/test_kinds.py`
- `docs/architecture.md`, `docs/adding-a-model-kind.md`

## Self-review notes and concerns

- **`final_scale` is a dict, not the brief's single `(T,1)` tensor**, as the controller allowed. A later task should read `std`, `weight`, `bias` and `mean_removed` from it.
- **`require_ability` gives a generic message** ("This gpt model cannot show …"). The specific reason (no residuals, no MLPs) comes from `components()` and `mlp_activations()` themselves. The web's "line saying why" may want a per-model reason. I did not add one, to avoid building more than asked.
- **Abilities are not reduced for other switches.** `walkthrough`, `one_step` and `timeline` stay listed for every GPT build, including no layer norm and no causal mask. Later tasks may want to narrow them.
- **The edit line is inside the `attention` excerpt.** It is the same style as `edit_heads`, so the excerpt grows by one line.
- **Generating with an ablation never uses the cache, even with `use_cache=True`.** That is documented, and each step reports `cache_used: False`. `_AblatedGPT.forward` ignores its `cache` argument, because it is always called uncached.
- **`modellab.lab` imports `kinds.gpt_kind` at module level**, for the `GPTAdapter` type. Only registering the kind is lazy. The import test passes: no app, no threads.
- **`not_a_gpt` from `lab.load` is untested.** Testing it would need a non-GPT run, built from the dummy kind.
- **The web `ArchInfo` type** in `web/src/api/types.ts` does not list `abilities` yet. That is outside this task's files.
- **Ruff** (no project config, and errors already existed in the code) flags `RUF012` on the class-level lists and `PYI034` on `_Recorder.__enter__`. I only fixed import order.

## Fix round 1

Commit: `7c669f8 Task 4 fixes: say why an ability is missing; surprise needs the causal mask` (on top of 2dedf7b).

### What changed

**Important 1: refusals now say why.**
- `ArchInfo` gained `unavailable: {ability: reason}`. For the GPT the reasons are module constants, each a full sentence:
  - `NO_RESIDUAL`: "This model was trained without residual connections: each block replaces the stream instead of adding to it, so there is no running sum to split between its parts."
  - `NO_MLP`
  - `NO_CAUSAL_MASK`
- `GPTAdapter._ruled_out()` is now the single source for both `abilities` and `unavailable`. `components()` and `mlp_activations()` refuse with the same sentences.
- `require_ability`:
  - When the model gives a reason, the message is that reason. The hint is "Open a Text generator (GPT) model trained with every part switched on." (it names the kind by its name).
  - Otherwise the message is generic and grammatical, for example "A Counting dummy model cannot show how much each part of the model added to an answer, or what happens when parts are switched off." The hint then lists the registered kinds that offer the ability, or says none does yet.
  - It also checks that the adapter really has what the ability needs: `components` together with a `forward` that takes `ablation`, or `mlp_activations`.
  - It is `@overload`ed, so `require_ability(adapter, "components" | "neurons")` is typed as returning a `ComponentAdapter`.
- The `components` phrase in `ABILITIES` is reworded so that every phrase reads after "cannot show".

**Also in this round:**
- **Surprise needs the causal mask.** A model built with `use_causal_mask` off does not offer `surprise`, and its reason says it can see the token it is asked to predict.
- **gpt.py edit line.** The comment is now on its own line: "# Unchanged, unless an edit takes this layer's bias back out (edits.py)." The code line is `out = edits.edit_attn_bias(out, self.proj.bias)  # (B, T, C)`. Both are within the excerpt's existing width of 101 characters.
- **`components()` docstring.** It now says the mean and variance are taken over the norm's C numbers at each position.
- **Eval mode.** `components()` and `mlp_activations()` raise `ValueError` for a model in training mode.
- **Rename.** The GPT kind's list is now `GPT_ABILITIES`.
- **`Loaded` docstring.** It says `.model` is shared with the lab's memory of loaded checkpoints, and to use `copy.deepcopy(loaded.model)` to experiment.
- **`not_a_gpt` message.** `lab.load`'s refusal now names the kind by its name.
- **Ruff.**
  - `GPTKind.abilities` is annotated `ClassVar` (fixes RUF012).
  - `_Recorder.__enter__` returns `Self` (fixes PYI034).
  - The new test files are clean: each now has a local fixture that registers `DummyKind`, instead of importing the fixture.
  - Two RUF012 findings remain, on the existing `capabilities` and `explore_panels`. I did not touch those.
- **Docs.** `architecture.md` and `adding-a-model-kind.md` now mention `unavailable`.

### New and updated tests

- **Reasons, three cases** (no residual: "residual connections"; no MLP: "MLP layers"; no causal mask: "causal mask"). In each case the reason is in `describe()["unavailable"]`, `require_ability` raises with exactly that message, and the hint says "every part".
- **The dummy kind's refusal** is the exact generic sentence, and its hint names "Text generator (GPT)".
- **An adapter that lists `components` but lacks the method** is refused.
- **Every ability phrase reads after "cannot show"**: none starts with a capital, ends with a full stop or contains ", and ".
- **`/api/inspect` on a run trained without residuals** returns `arch.unavailable.components`, naming residual connections.
- **Training mode is refused** by both methods.
- **Two threads at once.** One thread calls `components()` 20 times while another calls a plain `forward` 20 times. Every result equals the result of running alone, and no hook is left on the model. I checked that this test does catch the problem: with the per-thread filter removed it failed in 3 out of 3 runs.
- **`lab.load` on a `DummyKind` run** is refused with `not_a_gpt`, and the message names "Counting dummy".
- **`test_kinds`** now expects `"unavailable": {}` in `describe()`.

### Commands and output

```
$ cd server && uv run pytest tests/test_abilities.py tests/test_lab.py tests/test_edits.py tests/test_kinds.py tests/test_source.py tests/test_docs.py -q
133 passed in 10.22s
$ uv run pytest -q
483 passed in 88.50s (0:01:28)
$ uv run ruff check tests/test_lab.py tests/test_abilities.py modellab/lab.py modellab/kinds/base.py
All checks passed!
```
