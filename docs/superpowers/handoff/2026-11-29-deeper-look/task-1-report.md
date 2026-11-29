# Task 1 report: Break-it switches in the model and loop

Status: DONE_WITH_CONCERNS. Commit `68689f5` on `claude/friendly-edison-ja2seg` (not pushed).

## What I implemented

- **`model/gpt.py`**: `GPTConfig` gains `use_position`, `use_causal_mask`, `use_residual`,
  `use_layer_norm`, `use_mlp` and `tie_weights` (all `True`). Each is a plain `if` with a
  "Break it:" comment saying what is left out and why anyone would:
  - position off: `self.pos_emb = None` (no table); `forward` adds no position vector, and
    `Capture.pos_emb` is `None`;
  - mask off: the masking lines in attention sit under `if self.causal:`;
  - residual off: `x = (x + attn_out) if self.residual else attn_out`, same for the MLP;
  - layer norm off: `_layer_norm(config)` returns `nn.Identity()` for `ln_1`, `ln_2`, `ln_f`;
  - MLP off: `self.mlp = None`; `forward` skips it; `_init_weights` skips its projection;
  - tying off: `self.head.weight = self.tok_emb.weight` only under `if config.tie_weights:`.
  - `forward(..., edits=None)`: one edit point in attention (`out = edits.edit_heads(out)` on
    the (B, H, T, D) mixed values, before the heads are joined and projected) and one in the
    block (`mlp_out = edits.edit_mlp(mlp_out)`); `GPT.forward` hands each block
    `edits.layer(i)`. `forward` raises `ValueError` for a cache with the mask off, and for
    edits combined with a cache.
- **`model/edits.py`** (new): `Component`, `Ablation` (TypedDicts), `LayerEdits`, `Edits(ablation, config)`.
  Modes "zero" and "mean" (mean over the T positions, repeated). `ValueError` for an unknown
  mode or kind, a layer or head out of range, a head missing for a head (or given for an
  MLP), and an MLP edit on a model built without MLPs. The module docstring says what each
  mode means, and that zeroing every head still leaves the output projection's bias.
- **`model/sampling.py`**: `generate` turns the cache off for a model without the mask, with
  a comment; its steps report `cache_used: False`.
- **`training/loop.py`**: `model_config(config, vocab_size)` builds the `GPTConfig` from run
  settings with `config.get(switch, True)` (old runs and checkpoints keep every part);
  `train_gpt` uses it. `clip_gradients` with `max_norm` 0 measures but does not clip.
- **`kinds/gpt_kind.py`**: six `"switch"` fields (`_switch` helper) with `label`, `help`,
  `look_for`, `why`, `"removes": True`, `"group": "Break it"`, `min`/`max` None; `grad_clip`
  min is now 0 ("0 switches clipping off"), and the warm-up help says 0 is off.
  `validate` type-checks switches (must be `bool`) and accepts their absence.
  `parameter_count` and `load` build from `model_config`, so the count follows the
  switches. The adapter leaves `pos_emb` out when there is no table, so `inspect`'s
  embeddings part returns `position: null` and `sum: null`. `inspect/service.py` needed no
  change: it already handled a missing `pos_emb`.
- **`kinds/base.py`**: the `settings()` docstring describes switch fields.
- **Docs**: the glossary gains a "Break-it switches" entry, and each switch's label and key
  are added as aliases to the matching entry (needed by `test_the_glossary_has_every_setting`).
  Clipping and warm-up say that 0 is off. `CONTRIBUTING.md` adds `nn.Identity` to the
  PyTorch pieces the teaching code may use.
- **Web, smallest change**: `SettingRow.tsx` would not have crashed, but the form would have
  broken. An unknown type went to the numeric input, showed "true", got "A number, please."
  and disabled Start. The real server now sends switch fields, so every run would have been
  blocked. Changes: `form.ts` `isEditable` (int/float/text/choice); `formProblems` and
  `buildConfig` skip other types, so the server uses its default. `TrainForm.tsx` renders
  such a field read-only as an `<output>` holding its default. `FieldType` is widened with
  `(string & {})`. Tests are in `form.test.ts` and `Train.test.tsx`.

## Decisions and deviations

1. **The switch field's `default` is `True` (the config value), not `False`.** The instruction
   asked for `default False` meaning "the part is present", and for config keys named like
   the `GPTConfig` fields with default `True`. When the field name is the config key, those
   two conflict. I used the latitude in "decide the cleanest representation". Every other
   field's `default` is the value sent, and code already relies on that: the web form's
   `initialValue` → `buildConfig`, and the server test that validates a config built from
   the field defaults. With `default: False`, generic code would build a model with every
   part removed. So `default: True`, and `removes: True` tells the form to show the switch
   as on when the value is `False`. A comment above the switch fields documents this. The
   later web task should check that it agrees.
2. **The MLP switch is labelled "No MLP", not "Attention only (no MLP)".** The glossary test
   needs each label to be a glossary name. Its heading parser cannot hold a name with
   parentheses inside the bracketed aliases. "No MLP" also matches the other five "No …"
   labels. The help text says "attention alone".
3. **The order-blindness test keeps the causal mask on.** It uses one block with only
   `use_position` off, and also checks the contrast: with positions, the same permutation
   does change the output. With one block, the last token sees a bag of embeddings whether
   or not the mask is on, so this isolates the position switch. The brief said "single
   block and no mask".
4. **Zeroing every component of a block is not exactly "skipping it".** The attention's
   output projection still adds its bias. The test states both facts: the block adds just
   the bias, and with the bias at zero (as on a fresh model) the logits equal skipping the
   block. `edits.py` says so too. The attribution view (task C) may need to mention it.
5. **The default model is checked against the old model, not just against itself.**
   `test_defaults_change_nothing` compares with logits I recorded from the code before this
   change (same seed and prompt, atol 1e-4). This shows the default model and its
   weight-init order are unchanged.

## Readability

`gpt.py` stays linear. The parts that read slightly less directly than before:
- the embeddings excerpt now starts `x = tok` and adds `pos` under an `if`;
- the mask lines are indented under `if self.causal:`;
- `Block.forward` grew from 3 lines to about 10 (dropout on its own line, the residual
  conditional twice, the MLP `if` and its edit point).

I don't think this makes `forward` noticeably harder to follow, so I did not move anything
into a subclass. The controller may judge otherwise.

## Tests

- New `server/tests/test_switches.py` and `server/tests/test_edits.py` (35 tests together),
  including every test named in the brief. Extra tests cover the untied matrix, the cache
  refusal and cache-free generation without the mask, clipping at 0, switch validation,
  and a full run with every part removed (trains, saves, loads, inspect shows no positions).
- `tests/test_kinds.py`: the settings test checks the non-switch fields as before; the
  switches are checked in `test_switches.py`.

### TDD evidence

RED, before any implementation:
- `cd server && uv run pytest tests/test_switches.py tests/test_edits.py -q` gave
  `ModuleNotFoundError: No module named 'modellab.model.edits'`. Expected: the module did not exist.
- `uv run pytest tests/test_switches.py -q` gave `21 failed in 3.38s`, mostly
  `TypeError: GPTConfig.__init__() got an unexpected keyword argument` and
  `AttributeError: 'GPTConfig' object has no attribute 'use_position'`. Expected: no switches existed.
- Web: `pnpm exec vitest run src/features/train` gave `Tests 2 failed | 42 passed (44)`:
  `TypeError: isEditable is not a function` and `expected 'INPUT' to be 'OUTPUT'`.
  Expected: an unknown type went to the numeric input.

While going green, two failures were genuine. `_init_weights` touched a missing MLP, so
I fixed the code. The tied-weights assertion compared two separately built models, so I
fixed the test.

GREEN:
- `uv run pytest tests/test_switches.py tests/test_edits.py -q`: `35 passed in 1.99s`.
- `cd server && uv run pytest -q`: `353 passed in 61.61s`. Output is clean. Excerpt
  regions are intact (`test_source`), and the docs, glossary and black-box checks pass.
- `cd web && pnpm test`: `Test Files 33 passed, Tests 322 passed`; `pnpm typecheck` clean;
  `pnpm build`: built.
- `pnpm --dir e2e exec playwright test --trace off`: `3 passed (19.2s)`. The real form has
  switch fields now and still starts runs.

## Files changed

- `server/modellab/model/gpt.py`, `server/modellab/model/edits.py` (new),
  `server/modellab/model/sampling.py`, `server/modellab/training/loop.py`,
  `server/modellab/kinds/gpt_kind.py`, `server/modellab/kinds/base.py`
- `server/tests/test_switches.py` (new), `server/tests/test_edits.py` (new), `server/tests/test_kinds.py`
- `docs/glossary.md`, `CONTRIBUTING.md`
- `web/src/api/types.ts`, `web/src/features/train/form.ts`, `web/src/features/train/TrainForm.tsx`,
  `web/src/features/train/form.test.ts`, `web/src/features/train/Train.test.tsx`

## Concerns

- Decision 1, `default: True`: the representation differs from what the instruction literally said.
- The `look_for` text is a guess, written modestly, and a later task will rewrite it after
  measuring each effect.
- The web estimate (`estimate.ts` `parameterCount`) ignores the switches. That is harmless
  while switches are read-only in the form, but the web task that makes them editable
  should fix it.
- `edits.py` imports `GPTConfig` only under `TYPE_CHECKING`, to avoid a circular import;
  there is a comment saying so.
- Edits are not yet wired into `GPTAdapter` or the API; that belongs to the later
  attribution task.

---

## Fix round 1 (commit `656a247`, on top of `e6e1c2c`)

None of the files I touched were changed by `e6e1c2c` except `gpt_kind.py`, and I did
not need to edit `gpt_kind.py` this round.

### What changed

- **Important 1, edit points**:
  - `edits.py` gains `NO_EDITS`, a `LayerEdits` that changes nothing, and
    `Edits.layer()` now returns it for a layer with nothing named.
  - `CausalSelfAttention.forward` and `Block.forward` take `edits: LayerEdits = NO_EDITS`.
  - `GPT.forward` passes `edits.layer(layer) if edits is not None else NO_EDITS`. That
    line is outside the excerpts.
  - Each edit point is now one unconditional line:
    `out = edits.edit_heads(out)  # (B, H, T, D): unchanged unless an edit names a head (edits.py)`
    in attention, and `mlp_out = edits.edit_mlp(self.dropout(self.mlp(self.ln_2(x))))` in
    the block, with a one-line comment above it.
  - `Block.forward` follows the reviewer's suggested shape. No subclass.
- **Important 2, web**: `TrainForm.tsx` no longer renders a field of a type it has no
  control for. Such fields are filtered out of the groups, and still not sent by
  `buildConfig`. The read-only `<output>` is gone. The test is renamed to "does not show
  a setting of a type it has no control for, and leaves it out of the run". It asserts
  that neither the label nor the help is in the page, and that the posted config lacks
  the key.
- **`_layer_norm`** moved inside the `block` excerpt region, so the excerpt shows its definition.
- **The `Block` docstring** now names the exception: "(The one exception is a model built
  with `use_residual` off, to see exactly that.)"
- **`edits.py` input checks**: these now raise `ValueError` with a message:
  - an ablation that is not a dict, or is missing `components` or `mode`;
  - `components` that is not a list;
  - a component that is not a dict, or is missing `kind` or `layer`;
  - a layer or head that is a bool, a string or a float ("must be a whole number").
  Each case is in the parametrised refusal test.
- **`test_switches.py`**: a comment beside the recorded logits says they come from base
  commit `a66b771`, and that a PyTorch upgrade may need them re-recorded from it.
- **`types.ts`**: `FieldType = "int" | "float" | "text" | "choice" | "switch" | (string & {})`,
  with a doc comment.
- **`test_edits.py`**: new test
  `test_mean_ablating_a_head_changes_the_stream_differently_from_zeroing_it`, with T = 10.
  The embeddings are unchanged. The stream after block 0 differs from no edit, and the
  mean ablation differs from the zero ablation.

### Tests run

- `cd server && uv run pytest tests/test_switches.py tests/test_edits.py tests/test_gpt.py tests/test_source.py tests/test_docs.py -q`
  gave `86 passed in 2.41s`.
- `cd server && uv run pytest -q` gave `389 passed in 70.81s`. Output is clean.
- `cd web && pnpm test` gave `Test Files 33 passed (33)`, `Tests 322 passed (322)`.
- `pnpm typecheck` is clean (`tsc --noEmit`, no errors).

### The three excerpts, as served (`source/excerpts.py` `scan`), read as a learner would

I read each one through as a learner would:
- **attention**: the idea is unchanged. The only additions are the mask's "Break it"
  paragraph with its `if self.causal:` around the masking lines, and one edit line with
  its comment trailing the line.
- **block**: it opens with `_layer_norm`, a short plain helper. `forward` reads
  attention → add → MLP → add, and the residual conditional is commented once.
- **embeddings**: still lookup → add → dropout. The add sits under one `if` whose comment
  says why the table can be missing.

attention, from `forward`'s split into heads to the end (the class docstring and
`__init__` are unchanged except for `self.causal = config.use_causal_mask`):

```python
        q, k, v = self.qkv(x).split(C, dim=-1)  # each (B, T, C)
        # Split the C numbers of each token into H heads of D numbers, and move the
        # head dimension forward so each head is a separate (T, D) matrix.
        q = q.view(B, T, H, D).transpose(1, 2)  # (B, H, T, D)
        k = k.view(B, T, H, D).transpose(1, 2)  # (B, H, T, D)
        v = v.view(B, T, H, D).transpose(1, 2)  # (B, H, T, D)

        # With a cache, the new tokens' keys and values go after the earlier ones, so
        # the new tokens can attend to everything that came before them.
        if past is not None:
            past_k, past_v = past
            k = torch.cat([past_k, k], dim=2)  # (B, H, T_total, D)
            v = torch.cat([past_v, v], dim=2)  # (B, H, T_total, D)
        T_total = k.shape[2]

        # How well each query matches each key: one dot product per pair of tokens.
        # ...
        scores = q @ k.transpose(-2, -1) / math.sqrt(D)  # (B, H, T, T_total)

        # The causal mask: a token may not look at tokens after it, or predicting the
        # next token would be as easy as reading it. Query row i is the token at
        # position (T_total - T + i), so it may see columns 0 to T_total - T + i.
        # Setting the forbidden scores to minus infinity makes their weight exactly 0.
        # Built by comparing positions, which every device supports (`tril` on a
        # true/false matrix is not implemented on every GPU backend).
        # Break it: without the mask every token sees every other, later ones too.
        # Training like that shows why the mask is there: the model learns to copy
        # the next token instead of predicting it, and has nothing to copy when it
        # writes text of its own.
        if self.causal:
            offset = T_total - T
            rows = torch.arange(T, device=x.device).unsqueeze(1)  # (T, 1): query row i
            cols = torch.arange(T_total, device=x.device).unsqueeze(0)  # (1, T_total): key column j
            allowed = cols <= rows + offset  # (T, T_total)
            scores = scores.masked_fill(~allowed, float("-inf"))  # (B, H, T, T_total)

        # Softmax turns each row of scores into weights between 0 and 1 that sum to 1.
        pattern = F.softmax(scores, dim=-1)  # (B, H, T, T_total)

        # Each token's output is its weighted average of the values. Dropout here
        # randomly ignores some links between tokens while training, so the model
        # cannot come to rely on any single one.
        out = self.attn_dropout(pattern) @ v  # (B, H, T, D)
        out = edits.edit_heads(out)  # (B, H, T, D): unchanged unless an edit names a head (edits.py)

        # Put the heads side by side again, then mix them.
        out = out.transpose(1, 2).contiguous().view(B, T, C)  # (B, T, C)
        out = self.proj(out)  # (B, T, C)
        return out, pattern, (k, v)
```

block:

```python
def _layer_norm(config: GPTConfig) -> nn.Module:
    """A layer norm of the stream's width, or, with the switch off, a layer that passes
    its input on unchanged."""
    # Break it: without layer norm nothing holds the size of the numbers steady, so
    # training is fragile, and a learning rate that suits the full model can diverge.
    if not config.use_layer_norm:
        return nn.Identity()
    return nn.LayerNorm(config.n_embd)


class Block(nn.Module):
    """One transformer block: attention, then the MLP, each added to the residual stream.

    The block never replaces the residual stream, it only adds to it. So information
    from the embeddings can flow straight through to the end, and each block only has
    to learn a correction. This is what makes deep stacks trainable. (The one
    exception is a model built with `use_residual` off, to see exactly that.)
    """

    def __init__(self, config: GPTConfig):
        """Make the block's two layer norms, its attention and its MLP."""
        super().__init__()
        self.ln_1 = _layer_norm(config)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = _layer_norm(config)
        # Break it: a block can be built with attention only, to see what the MLP adds.
        self.mlp = MLP(config) if config.use_mlp else None
        self.dropout = nn.Dropout(config.dropout)
        self.residual = config.use_residual

    def forward(
        self, x: Tensor, past: tuple[Tensor, Tensor] | None = None, edits: LayerEdits = NO_EDITS
    ) -> tuple[Tensor, Tensor, tuple[Tensor, Tensor]]:
        """Update the residual stream `x` (B, T, C), with any heads or MLP that
        `edits` switches off replaced.

        Returns the new residual stream (B, T, C), the attention pattern, and the
        keys and values for the cache (see `CausalSelfAttention.forward`).
        """
        # Layer norm rescales each token's vector to mean 0 and spread 1 before the
        # layer reads it ("pre-norm"), so every layer sees inputs of a steady size
        # however much earlier blocks have added to the stream.
        attn_out, pattern, kv = self.attn(self.ln_1(x), past, edits)  # (B, T, C)
        attn_out = self.dropout(attn_out)  # (B, T, C)
        # Break it: without the residual connection each output replaces the stream
        # instead of being added to it. Training like that shows why the connection is
        # there: everything from the embeddings must pass through every layer, and the
        # gradient has no short path back to the first ones.
        x = x + attn_out if self.residual else attn_out  # (B, T, C)
        if self.mlp is not None:  # Break it: None in an attention-only block
            # `edit_mlp` passes the output on unchanged unless an edit names this MLP (edits.py).
            mlp_out = edits.edit_mlp(self.dropout(self.mlp(self.ln_2(x))))  # (B, T, C)
            x = x + mlp_out if self.residual else mlp_out  # (B, T, C)
        return x, pattern, kv
```

embeddings:

```python
# Look up each token's vector, and the vector for each position. Attention on
# its own cannot tell order ("dog bites man" and "man bites dog" contain the
# same tokens), so the position vector is what tells the model where each
# token is.
positions = torch.arange(past_length, past_length + T, device=idx.device)  # (T,)
tok = self.tok_emb(idx)  # (B, T, C)
x = tok  # (B, T, C)
pos = None
if self.pos_emb is not None:  # None when built without positions (see __init__)
    pos = self.pos_emb(positions)  # (T, C)
    # Adding them gives the start of the residual stream. The (T, C) position
    # vectors are added to every sequence in the batch.
    x = tok + pos  # (B, T, C)
x = self.dropout(x)  # (B, T, C)
```

### Remaining concerns

- These are unchanged from the first report: the switch field `default: True` with
  `removes: True`, the label "No MLP", and the provisional `look_for` text.
- The `block` excerpt now opens with the `_layer_norm` helper, ahead of the class. That
  is plain enough. If you would rather the excerpt open on `Block`, the other option you
  offered (a call-site comment instead) is a two-line change.
