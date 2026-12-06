# The residual stream: blocks that add, never replace

The model is a stack of identical **blocks**. Each block reads every token's vector,
works something out, and *adds* its result back to the vector. That running vector,
one per token, flowing from the embeddings to the end, is the **residual stream**. The
last stage turns it into a score for every token in the vocabulary. Applying that last
stage part-way through, the **logit lens**, shows what the model would guess if it had
to answer early.

## The idea

A block does two things, each to a normalised copy of the stream, and adds each result
back:

1. **Attention** (see [Attention](attention.md)) gathers information from earlier
   tokens.
2. **The feed-forward layer** (the MLP) then works on each token's vector on its own:
   it widens it to four times the width, bends it with GELU, and narrows it back.
   Attention moves information between tokens; the MLP is where each token works on
   what it gathered.

Adding instead of replacing has two big effects. Whatever the embeddings put in can
travel straight to the end, so each block only has to learn a *correction*. And during
training the gradient has a straight path back through the sums to every block, which
is what lets deep stacks train at all.

Before each of the two steps, **layer norm** rescales each token's vector to mean 0 and
spread 1, then applies a learned scale and shift. Blocks keep adding to the stream, so
it tends to grow with depth; layer norm means every layer still sees inputs of a steady
size. This model normalises *before* each step ("pre-norm"), as GPT-2 does.

At the end, a final layer norm `ln_f` and the output projection `head` turn each
token's vector into one score per vocabulary token: `logits = head(ln_f(x))`. The
**logit lens** applies those same two steps to the stream after the embeddings and
after each block, to ask "if the model stopped here, what would it say?".

## The arithmetic

One block, `Block.forward`, for `x` of shape `(B, T, C)`:

```
attn_out = attn(ln_1(x))                   (B, T, C)
x = x + dropout(attn_out)                  (B, T, C)
x = x + dropout(mlp(ln_2(x)))              (B, T, C)
```

The MLP, `MLP.forward`:

```
h = fc(x)          (B, T, 4C)    fc is nn.Linear(C, 4C)
h = gelu(h)        (B, T, 4C)    a smooth "keep positives, squash negatives"
h = proj(h)        (B, T, C)     proj is nn.Linear(4C, C)
```

Without the bend in the middle, two linear layers in a row would be no more powerful
than one.

Layer norm, for one token's vector `v` of `C` numbers:
`(v - mean(v)) / sqrt(var(v) + ε) × weight + bias`, where `weight` starts as all ones
and `bias` as all zeros.

Every layer that writes into the stream (`attn.proj` and `mlp.proj`) starts with weights
scaled down by `1 / √(2 × n_layer)` (`_init_weights`): each block adds two outputs, so
with many blocks an unscaled start would make the stream grow large.

The whole model, with `L = n_layer` blocks:

```
x_0 = tok_emb(idx) + pos_emb(positions)    (B, T, C)
x_l = block_l(x_{l-1})                     (B, T, C)   for l = 1 .. L
logits = head(ln_f(x_L))                   (B, T, V)
```

A `Capture` keeps the `L + 1` streams `x_0 … x_L`. The **Layers** panel shows each
one's norm, `sqrt(sum of its C numbers squared)`, and the logit lens is
`softmax(head(ln_f(x_l)))` for each `l`: `L + 1` lists of `V` probabilities. At
`l = L` the lens *is* the model's output (a server test checks that the two match).

Nearly all the parameters are in the blocks: about `4C²` in attention and `8C²` in
the MLP, so about `12C²` per block. Tiny (`C = 64`, 2 blocks) has about 0.11 M
parameters; Small (`C = 128`, 4 blocks) about 0.82 M; Medium (`C = 288`, 6 blocks)
about 6.1 M.

## See it

**Model microscope**, **Architecture**, open a layer and its **Feed-forward layer**: a
drawing of that block's MLP for the selected saved model, from its tensors' shapes. The
row enters at the stream's width, the expansion (`mlp.fc`) widens it to four times the
width, GELU bends each value, the projection (`mlp.proj`) brings it back, and the result
is added to the stream, or replaces it when residual connections are off. It gives the
real parameter count of each linear layer; inspect the expansion, GELU or projection with
a prompt to read the values for one token.

**Explore**, the **Layers** panel:

- **Size of the residual stream**: a bar per stage (after the embeddings, after each
  block) for the chosen token, with the average over the prompt beside it. It usually
  grows with depth, because every block adds to it.
- **Where the answer forms**: the model's final answer traced back through the stages,
  its rank among all `V` tokens and its probability under each stage's lens. Where it
  reaches the top and stays is roughly where the answer forms.
- A table of each stage's five likeliest next tokens.

Try a prompt whose next token is obvious, such as the middle of a common word, which
often settles early, and one that is not, which settles only in the last block if at
all. Straight after the embeddings the lens often guesses the chosen token itself:
with tied weights, a token's own vector tends to score highest against its own row.

![Explore's layers panel: residual stream sizes and the logit lens](../screenshots/explore-layers.png)

## Read it

- [`server/modellab/model/gpt.py`](../../server/modellab/model/gpt.py), excerpt `block`: one block, its two layer norms and two residual adds.
- [`server/modellab/model/gpt.py`](../../server/modellab/model/gpt.py), excerpt `mlp`: the feed-forward layer.
- [`server/modellab/model/gpt.py`](../../server/modellab/model/gpt.py), excerpt `unembed`: the final norm and projection, which the logit lens reuses.

## Common misunderstandings

- **"Each layer replaces the representation with a new one."** Each adds to it. The
  stream after block 2 is the embeddings plus everything blocks 0, 1 and 2 added
  (blocks are numbered from 0, as the screens and the saved weights number them).
- **"The logit lens shows what earlier layers really think."** It is an approximation
  people use to peek. Only the last layer is trained to be read through `ln_f` and
  `head`; earlier streams are work in progress in a form those were never fitted to,
  so their guesses can look worse, or stranger, than what those layers have worked out.
- **"Layer norm normalises across the batch."** That is batch norm. Layer norm works on
  each token's `C` numbers on its own, so a token's result never depends on other
  tokens or other sequences.
- **"The MLP is a detail; attention is the transformer."** About two thirds of each
  block's parameters are in the MLP, and much of what a model knows is thought to be
  stored there.

Next: [Loss and gradients](loss-and-gradients.md), how all these weights are learned.
