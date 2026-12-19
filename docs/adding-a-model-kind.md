# Adding a model kind

The lab is built so that other kinds of model (an embedding model, an open model to
fine-tune, a masked-word model) can be added later without changing the first. This
guide shows how, using the real interfaces in
[`server/modellab/kinds/base.py`](../server/modellab/kinds/base.py) and the smallest
kind that plugs into them: `DummyKind` in
[`server/tests/test_kinds.py`](../server/tests/test_kinds.py), which "trains" by counting
and brings its own tokeniser.

This guide is for extending the lab’s
[Train](http://127.0.0.1:8321/train) and
[Explore](http://127.0.0.1:8321/explore) paths. The separate
[standard-tools project](standard-tools.md) shows how to train and load a
Transformers GPT-2 outside those paths.

## What is shared and what a kind brings

Shared by every kind: datasets, tokenisers, runs and their files, checkpoints as files
named `step_<N>.pt`, the training worker (one run at a time, pause, resume, stop, carry
on), live events, the Train screen's form, and the adapter cache that Explore and Chat
load models through.

A kind brings, as a `ModelKind`:

| Member | What it is |
| --- | --- |
| `id` | A short name stored with each run, such as `"gpt"`, used to find the kind again. |
| `name` | What a person sees, such as `"Text generator (GPT)"`. |
| `capabilities` | What a trained model can do: `"generate"` for a text generator, or something of its own such as `"embed"`. |
| `explore_panels` | Which Explore panels apply, from `tokens`, `embeddings`, `attention`, `layers`, `odds`, `step`, `compare`. |
| `abilities` | Which optional views it can offer at best, from `ABILITIES` in `base.py`: `surprise`, `components`, `neurons`, `timeline` (and, for the hand-written GPT only, `walkthrough` and `one_step`). `[]` for none. |
| `settings()` | The settings form: `{"presets": {...}, "fields": [...]}`. |
| `validate(config, train_tokens, val_tokens)` | Raise a `LabError` if a run with these settings could not train on splits of these sizes. |
| `train(ctx)` | The training loop, given a `TrainContext`. |
| `load(run, checkpoint, data_dir, device)` | Load a saved checkpoint as a `ModelAdapter` for Explore and Chat. |

These are `typing.Protocol`s: a kind does not inherit from anything, it just has these
members. `GPTKind` in [`kinds/gpt_kind.py`](../server/modellab/kinds/gpt_kind.py) is the
full example; `DummyKind` is the smallest.

## 1. The settings form

```python
def settings(self) -> dict:
    return {"presets": {}, "fields": [{"name": "steps", "label": "Steps", "type": "int", "default": 3,
                                        "min": 1, "max": 10, "help": "How far to count.",
                                        "too_low": "Nothing happens.", "too_high": "It takes longer."}]}
```

Each field has a `name` (its key in the run's config), a `label`, a `type` (`"int"`,
`"float"`, `"text"` or `"choice"`, the last with a `choices` list), a `default`, a `min`
and `max` (or `None`), and three pieces of teaching text: `help` (what it does),
`too_low` and `too_high` (what goes wrong). The Train screen builds its form from these.
Presets map a name to a set of field values; the buttons fill them in.

Give the run a `steps` field: the run store takes the run's total from
`config["steps"]`, and the worker uses it to tell a run that *finished* from one that was
*stopped* early.

A field named `dataset_id` or `tokeniser_id` is special: the Train screen shows it as a
choice of the lab's datasets or tokenisers, and the worker loads them for you (below).

## 2. Checking a config

`validate` is called before a run is created, with the sizes in tokens of the training
and validation splits (both 0 for a kind with its own data). Refuse anything that
could not train, with a `LabError` whose message says what is wrong and whose hint says
what to do:

```python
def validate(self, config: dict, train_tokens: int, val_tokens: int) -> None:
    if config["steps"] < 1:
        raise LabError("bad_config", "steps must be at least 1.")
```

The GPT's `validate` checks every field's type and range, that the width divides between
the heads, and that each split is longer than one window.

## 3. Training

The worker builds a `TrainContext` and calls `train(ctx)` on its background thread:

| `ctx.` | What it is |
| --- | --- |
| `run` | The `RunInfo`: `id`, `kind`, `config`, `status`, `checkpoints`... |
| `store` | The `RunStore`; `store.checkpoint_path(run.id, step)` is where to save. |
| `data_dir` | The lab's data folder, for a kind that loads its own inputs. |
| `tokeniser`, `train_ids`, `val_ids` | The lab tokeniser and both splits as flat token-ID sources, which can be backed by tensors or encoded shards. Provided when the config names a dataset and tokeniser. |
| `device` | `"cpu"`, `"mps"` or `"cuda"`, already resolved from the config's `device`. |
| `report(row)` | Appends `row` to `metrics.jsonl` and publishes it as a live event. |
| `report_phases(row)` | Optional phase reporting, recorded apart from the training loss and progress rows. |
| `wait_if_paused()` | Returns at once, or blocks while the run is paused. |
| `should_stop()` | True once a stop has been asked for. |
| `resume_step` | The checkpoint step to carry on from, or `None` to start afresh. |

`DummyKind.train`, in full:

```python
def train(self, ctx: TrainContext) -> None:
    assert ctx.tokeniser is None and ctx.train_ids is None and ctx.val_ids is None
    steps = ctx.run.config["steps"]
    for step in range(1, steps + 1):
        ctx.report({"type": "run.step", "run_id": ctx.run.id, "step": step, "loss": 1 / step})
    table = torch.full((26, 4), float(steps))  # (V, C)
    torch.save({"table": table}, ctx.store.checkpoint_path(ctx.run.id, steps))
```

What a real loop must also do (see `train_gpt` in
[`training/loop.py`](../server/modellab/training/loop.py)):

- **Between steps**, call `ctx.wait_if_paused()` and then check `ctx.should_stop()`; on a
  stop, save a checkpoint and return. Never stop half-way through a step.
- **Report rows** with `type` and `run_id`. The Runs screen draws `run.step` rows
  (`step`, `loss`, and for the GPT `lr`, `grad_norm`, `tokens_per_s`) and `run.eval` rows
  (`step`, `train_loss`, `val_loss`, `sample`, `layers`); a row with a `step` moves the
  run's progress, and a `run.eval` row's losses are kept as the run's latest. After saving
  a checkpoint, report `{"type": "run.checkpoint", "run_id", "step"}` so screens refresh.
- **Save checkpoints** at `ctx.store.checkpoint_path(run.id, step)`; the run's list of
  checkpoints is read from those files. What goes in one is up to the kind; save through
  a temporary name and rename, as `save_checkpoint` does, so a half-written file is never
  listed. Use the run store’s placement and write helpers for named locations.
  A GPT snapshot keeps weights for inspection. A full checkpoint also carries
  the state needed for the optimiser and batch order to continue. See
  [Storage and training time](storage-and-timing.md).
- **Carry on** from `ctx.resume_step` when it is set, restoring whatever the kind saved.
- **Raise** to fail the run: a `LabError` is shown as it is; an out-of-memory error is
  turned into advice; anything else becomes `training_failed`. The worker records the
  status (`finished`, `stopped` or `failed`); the kind never sets it.

### A kind that brings its own tokeniser

If the config has no `dataset_id` and `tokeniser_id`, the worker passes `None` for the
tokeniser and both splits and `validate` gets sizes of 0. The kind finds its own inputs
from `ctx.run.config` and `ctx.data_dir`. Its adapter's `tokeniser` is then its own
object, which only has to have the members of the `Tokeniser` protocol in
[`tokenisers/base.py`](../server/modellab/tokenisers/base.py): `type`, `vocab_size`,
`unknown_id`, `encode`, `decode`, `token_text`, `to_json`, `from_json`. The dummy's
`LetterTokeniser` maps `a` to 0, `b` to 1 and so on. An open model loaded later would
wrap its own tokeniser the same way.

## 4. Loading: the adapter

`load` returns an adapter. Every adapter (`ModelAdapter`) has:

- `tokeniser`;
- `describe()`: an `ArchInfo` with `kind`, `n_layer`, `n_head`, `n_embd`, `block_size`,
  `vocab_size`, `parameters`, `abilities` (the kind's, less any this model's build
  rules out), `unavailable` (each ability ruled out, with a sentence saying why;
  `{}` for none) and `has_mlp` (whether its blocks have MLPs, which decides what can
  be switched off and attributed);
- `forward(ids, want)`: one forward pass over a list of ids, returning a dict of what
  was asked for;
- `embedding_table()`: the token embedding table `(V, C)`.

Every tensor it returns is on the CPU, detached from autograd, with no batch dimension.
`forward` may return:

| Key | Shape | Explore uses it for |
| --- | --- | --- |
| `"logits"` | `(T, V)` | Next-token odds; always present for a generating adapter |
| `"tok_emb"`, `"pos_emb"` | `(T, C)` each | Embeddings (`pos_emb` is optional: without it the panel shows the token vectors and says the model has no learned position table) |
| `"attn"` | a list of `(H, T, T)`, one per layer | Attention |
| `"resid"` | a list of `(T, C)`, after the embeddings and after each layer | Layers |

An adapter that can also write text is a `GeneratingAdapter`, with two more methods:

- `unembed(resid)`: the final norm and output projection, `(..., C)` to `(..., V)`, for
  the logit lens;
- `generate(ids, **options)`: an iterator of `GenStep`s with the options of
  `sampling.generate` (`max_new_tokens`, `temperature`, `top_k`, `seed`, `use_cache`,
  `forced`).

A kind whose `capabilities` include `"generate"` must return one.

A kind that offers `components` or `neurons` returns a `ComponentAdapter`, which adds
`components(ids)` (each part's own addition to the residual stream: `embed` (T, C),
`heads` (L, H, T, C), `attn_bias` (L, T, C) and `mlps` (L, T, C), summing to the final
stream, with `final_scale`, `final_bias_logits` and `unembedding` (V, C) to score one
part through the final norm and the output projection; see `GPTAdapter.components`), `mlp_activations(ids)` (L, T, 4C),
`neuron_readout(layer)` (the MLP's output weights (C, 4C), the final norm's weight and
the unembedding for a simplified projection onto token scores, with optional
`direct_path` indicating whether that block has a direct additive path to the final stream), and an `ablation`
argument to `forward` and `generate` (`model/edits.py`; a bad one is `bad_ablation`).
An adapter may also offer `mlp_activations_batch(batch)` ((B, T) to (B, L, T, 4C)),
which the neuron index uses to read its sample of the training text a batch at a time.
A view checks the ability with `require_ability(adapter, name)`, which raises
`ability_unavailable` when the model does not list it.

### What each view needs

| View | Needs |
| --- | --- |
| Tokens | `tokeniser`, `describe()` |
| Embeddings, heat strips | `forward` with `tok_emb` (and `pos_emb`, if the model has a position table) |
| Embeddings, neighbours and vocabulary map | `embedding_table()` only, so these work for any kind |
| Attention | `forward` with `attn` |
| Layers | `forward` with `resid`, and `unembed` |
| Next-token odds | `logits`, and a generating adapter |
| Step through, Compare, Chat | a generating adapter |
| Attribution, and any panel or generation with parts switched off | the `components` ability: a `ComponentAdapter` |
| Surprise | `surprise` with causal next-token logits. Can use `forward_logits_batch` when the adapter offers it. |
| Neuron index and active neurons | `neurons` with MLP activations and the neuron readout; the layer scan can also use batched activations. |
| Timeline | `timeline` and the ordinary inspection inputs needed for each view. The Surprise view also depends on `surprise`. |
| Walkthrough | `walkthrough` on the hand-written GPT, using its real modules. |
| One step | `one_step` on the hand-written GPT, with prepared data and a full checkpoint or fresh weights. A connected named weights location can supply the checkpoint. Restore an archived run first. |
| Learning path’s neuron arithmetic | The hand-written GPT with `neurons` enabled. Uses its selected linear weight row and actual GELU output. |

If a panel asks for something the adapter does not return, the server answers
`capture_unavailable`; if it needs a generating adapter and gets another, `not_a_generator`
(`require_generating` in `base.py`). Listing only the panels that apply in
`explore_panels` keeps Explore from asking: it shows just those.

Explore cuts a prompt into tokens through the run itself (`POST /api/runs/{id}/encode`
and `GET /api/runs/{id}/vocab`, both from the adapter's `tokeniser`), so a kind with a
tokeniser of its own needs no lab `tokeniser_id` for that.

The dummy's adapter describes itself and returns only `tok_emb` and the table, so a `dummy`
run can show tokens, embeddings (token vectors only), neighbours and the map, and nothing
else:

```python
class DummyAdapter:
    """An embedding-only adapter: no logits, no unembedding, no generation."""

    def __init__(self, table: torch.Tensor):
        self.tokeniser = LetterTokeniser()
        self.table = table  # (V, C)

    def describe(self) -> dict:
        return {"kind": "dummy", "n_layer": 0, "n_head": 0, "n_embd": self.table.shape[1],
                "block_size": 8, "vocab_size": 26, "parameters": self.table.numel(), "abilities": [], "unavailable": {}}

    def forward(self, ids: list[int], want: set[str]) -> dict:
        return {"tok_emb": self.table[ids]} if "tok_emb" in want else {}

    def embedding_table(self) -> torch.Tensor:
        return self.table
```

`load_adapter` in [`kinds/registry.py`](../server/modellab/kinds/registry.py) keeps the two
most recently used adapters in memory, keyed by run, step and device, so moving between
panels does not reload a checkpoint.

## 5. Registering the kind

Add it to `register_builtin` in `kinds/registry.py`, after the kinds the lab already
registers (the last two lines here are the new ones):

```python
def register_builtin() -> None:
    """Register the kinds that come with the lab."""
    # Imported here so that importing the registry does not pull in every kind.
    from modellab.kinds.embedding_kind import EmbeddingKind
    from modellab.kinds.gpt_kind import GPTKind

    from modellab.kinds.minilm_kind import MiniLMKind

    register(GPTKind())
    register(EmbeddingKind())
    register(MiniLMKind())
    from modellab.kinds.chat_tuning_kind import ChatTuningKind
    register(ChatTuningKind())
    from modellab.kinds.gpt2_kind import Gpt2Kind
    register(Gpt2Kind())
    from modellab.kinds.my_kind import MyKind
    register(MyKind())
```

`GET /api/kinds` then lists it with its settings form, and runs of it can be created,
trained, paused, stopped, carried on and opened.

## 6. Testing it

`test_a_second_kind_plugs_into_the_socket` in `server/tests/test_kinds.py` is the
pattern: register the kind with a fixture (and unregister it afterwards), check
`/api/kinds` lists it, create a run, train it through a `TrainContext` from the
`ctx_factory` fixture, then load it with `load_adapter` and check what the adapter
returns, and that `require_generating` refuses it if it cannot write. `test_inspect.py`
has tests of the Explore routes against the dummy kind
(`test_a_model_that_cannot_generate_has_no_odds_or_lens`).

## What the web app does not do yet

The web app was built with one kind. The known obstacles a second kind will meet:

- **Train** shows the form of the first kind listed (`kinds[0]` in
  `web/src/features/train/TrainScreen.tsx`); a picker between kinds is to be added with
  the second. The form itself is built from any kind's `settings()`, though its grouping
  of fields (`GROUPS` in `TrainForm.tsx`) and its estimate are the GPT's.
- **Chat** does not check `capabilities`: for a kind that cannot generate, the server
  refuses each message with `not_a_generator`, which the screen shows as an error. It
  should offer only runs that can generate.
- **The teaching text** in `web/src/content/explain.ts` describes the GPT’s
  causal mask, learned position embeddings and shared output projection.
  Check the topics and model-specific panels when introducing a new kind.
- **Compare** sends token ids to the second side only when both runs name the same lab
  `tokeniser_id`; two runs of a kind with its own tokeniser are given the text and
  lined up only if they read the same tokens.

The enabled panels follow `explore_panels` and the loaded model’s actual
abilities. A new kind should test the supported and unavailable paths with
a real saved step.
