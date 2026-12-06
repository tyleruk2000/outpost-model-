# Attention: tokens gathering from the tokens before them

After the embeddings, each token's vector knows only which token it is and where it
stands. To predict what comes next, a token needs to know about the tokens before it:
after `"q"`, `"u"` is likely; after an opening bracket, a closing one will come.
**Attention** is the step where each token gathers information from earlier tokens. It
is the only place in the model where one position's vector is affected by another's.

## The idea

Every token makes three vectors from its own (layer-normed) vector:

- a **query**: what am I looking for?
- a **key**: what do I contain?
- a **value**: what do I pass on to whoever looks at me?

For a token at position `i`, compare its query with the key of every token `j` up to
and including itself. A good match gives a high score. The scores are turned into
weights that are each between 0 and 1 and sum to 1: the **attention pattern** for
token `i`. Its output is the weighted average of those tokens' values. If the weights
put 0.9 on the previous token, the output is mostly the previous token's value.

A token may not look at tokens *after* it: that is the **causal mask**. During
training every position predicts its own next token, and if a position could see the
next token, predicting it would be as easy as reading it.

There are several **heads** per layer, each with its own smaller queries, keys and
values, so different heads can look for different things at the same time: one may
learn to look at the previous character, another at the start of the word, another at
a matching bracket. Nobody tells a head what to do; whatever helps the loss is what it
ends up doing. The heads' outputs are put side by side and mixed by one more linear
layer before being added to the residual stream.

## The arithmetic

In `CausalSelfAttention.forward`, for `x` of shape `(B, T, C)` with `H` heads of
`D = C / H` numbers each (Tiny: `C = 64`, `H = 2`, `D = 32`):

```
q, k, v = qkv(x).split(C, dim=-1)              each (B, T, C)    qkv is nn.Linear(C, 3C)
q = q.view(B, T, H, D).transpose(1, 2)         (B, H, T, D)      and the same for k, v
scores = q @ k.transpose(-2, -1) / sqrt(D)     (B, H, T, T)
scores[j > i] = -inf                           the causal mask
pattern = softmax(scores, dim=-1)              (B, H, T, T)      each row sums to 1
out = pattern @ v                              (B, H, T, D)
out = out.transpose(1, 2).view(B, T, C)        (B, T, C)         heads side by side
out = proj(out)                                (B, T, C)         proj is nn.Linear(C, C)
```

Three details matter:

- **Dividing by `√D`.** A dot product of two `D`-number vectors grows with `D`. Without
  the division, wide heads would give huge scores and softmax would put nearly all the
  weight on one token, which makes learning slow.
- **The mask as minus infinity.** `exp(-inf)` is exactly 0, so softmax gives a masked
  position a weight of exactly 0, and the remaining weights still sum to 1. The code
  builds the mask by comparing positions: query row `i` may see key column `j` when
  `j <= i + (T_total - T)`. With no cache, `T_total = T` and it is the ordinary lower
  triangle.
- **Softmax over keys.** Each *row* (one query, all the keys it may see) sums to 1. A
  column can sum to anything: a token can be looked at a lot, or not at all.

With the key-value cache (see [the key-value cache](kv-cache.md)), `k` and `v` hold the
cached positions too, so `scores` and `pattern` are `(B, H, T, T_total)` with
`T_total` the cached length plus the new tokens.

Each block's attention has `3C² + 3C` numbers in `qkv` and `C² + C` in `proj`: for Tiny,
about 16,600 per layer.

## See it

**Explore**, the **Attention** panel. Choose a token in the strip at the top:

- The grid has one strip for every head in every layer, showing how much of the chosen
  token's attention goes to each token up to it, in a stronger colour for more. Each
  strip sums to 1. Most weights are small, so the colour scale is stretched (its first
  steps are narrow); a switch scales each head to its own largest weight instead.
- Hover over or focus a head to see its pattern laid over the prompt.
- Open a head to see its whole `(T, T)` pattern: row `i` is token `i` looking, column
  `j` the token looked at. Everything above the diagonal is drawn as a hole, not a
  small weight: a later token cannot be looked at.

Look for heads that put nearly all their weight on the previous token, or on the first
token (a common place for a head to rest when nothing else helps), and compare them
between an early and a late checkpoint with **Compare** at the bottom of Explore.

![Explore's attention panel with one head opened](../screenshots/explore-attention.png)

## Read it

- [`server/modellab/model/gpt.py`](../../server/modellab/model/gpt.py), excerpt `attention`: the whole of `CausalSelfAttention`, queries to projection, written as plain matrix arithmetic so the pattern can be captured and shown.

The patterns Explore shows are the `pattern` tensors, captured in a `Capture` before
dropout and copied to the CPU (`GPT.forward`, then `inspect/service.py`).

## Common misunderstandings

- **"The attention pattern explains the model's answer."** It shows where information
  was gathered *from*, not what was done with it. The value vectors, the projection,
  the feed-forward layer and every later block all transform what was gathered.
- **"Each head has a job assigned."** Heads are identical when training starts, apart
  from their random weights. Specialisations such as "previous token" emerge because
  they help, and many heads do something no one has a name for.
- **"The mask is only for training."** It is applied every time. When generating there
  is nothing after the last token to see anyway, but the earlier positions in the
  prompt are still masked, so every position computes exactly what it did in training.
- **"A token attends to the text."** It attends to vectors: in the first layer, the
  embeddings; in later layers, residual streams that already hold what earlier layers
  gathered. A head in layer 1 looking at token 5 sees token 5 *plus* everything token 5
  collected in layer 0 (layers are numbered from 0, as on every screen).
- **"Attention is cheap."** Its scores are `T × T` per head, so its cost grows with the
  square of the context. This is one reason the context length is limited.

Next: [The residual stream](residual-stream.md), where attention's output goes.
