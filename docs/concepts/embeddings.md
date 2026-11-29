# Embeddings: from ids to vectors

A token id is just a label: id 17 is not "more" than id 16 in any useful way, so the
model cannot do arithmetic with it directly. Its first step is to look each id up in a
table and swap it for a list of numbers, a **vector**. A second table adds a vector for
where the token stands. The sum of the two is what the rest of the model works on.

## The idea

The **token embedding** is a table with one row per token in the vocabulary. Each row
is `C` numbers (`C` is the model's width, `n_embd`: 64 in the Tiny preset). Token id 17
simply becomes row 17. Nothing says what any one of the numbers means: they start as
small random numbers and training moves them. Tokens that turn up in similar places get
pushed towards similar rows, because that helps predict what comes next.

Attention, the next stage, treats its input as a set: on its own it cannot tell
*dog bites man* from *man bites dog*. So the **position embedding** is a second table,
with one learned row for each position from 0 to `block_size - 1`. The token at
position 4 gets row 4, whatever the token is. The model works out for itself how to
mark where a token is; there is no formula. Because there is no row for position
`block_size`, the model can read at most `block_size` tokens at once.

The same token table is used again at the very end of the model, to turn vectors back
into scores for each token (**weight tying**): a token's score as the next token is the
dot product of the model's final vector with that token's row. So a row serves both to
read a token in and to recognise it as the answer.

## The arithmetic

`GPT.forward` calls `embed_tokens` and then applies dropout. For `B` sequences of `T` tokens the shapes are

```
idx                                         (B, T)       token ids
positions = arange(past_length, past_length + T)  (T,)
tok = tok_emb(idx)                          (B, T, C)    tok_emb.weight is (V, C)
pos = pos_emb(positions)                    (T, C)       pos_emb.weight is (block_size, C)
x   = dropout(tok + pos)                    (B, T, C)    the start of the residual stream
```

`tok + pos` adds the same `(T, C)` position rows to every sequence in the batch
(broadcasting). `past_length` is 0 except when generating with the key-value cache,
where new tokens carry on from the positions already cached.

Both tables start from a normal distribution with standard deviation 0.02
(`_init_weights`). At the end, `head` is an `nn.Linear(C, V, bias=False)` whose weight
*is* `tok_emb.weight`, so the model has `V × C` fewer numbers to learn, and the
parameter count includes the table once.

**Nearest neighbours** (Explore) compare rows by **cosine similarity**: scale every row
to length 1, `unit = normalize(table)` of shape `(V, C)`, then `unit @ unit[id]` gives
one similarity per token, shape `(V,)`: 1 for the same direction, 0 for unrelated, -1
for opposite.

**The vocabulary map** is principal component analysis (PCA): centre the table on its
average row, `centred = table - table.mean(0)` `(V, C)`; take its singular value
decomposition; the first two right singular vectors are the directions in which the
rows spread out most, `axes` `(2, C)`; each token's point is `centred @ axes.T`, shape
`(V, 2)`. Only two of the `C` directions survive, so closeness on the map is a hint; the
neighbours list, which uses all `C` numbers, is the measure.

## See it

**Explore**, the **Embeddings** panel. Choose a token in the strip at the top:

- Three heat strips, one cell per number: the token's row, its position's row, and
  their sum, lined up so each column is one of the `C` numbers. Red is above zero,
  blue below, grey near zero.
- **Nearest neighbours** of the chosen token, with their cosine similarities.
- **The vocabulary map**: every token as a point.

Try the same token at two positions in the prompt: its own strip stays the same and
only the position part changes. Then open an early checkpoint and the last one: early
on the map is a shapeless cloud; after training, digits, capitals, punctuation and
spaces start to gather.

On **Runs**, **Weights and gradients, layer by layer**, choose `tok_emb.weight` and
move through the evaluations: the table's histogram widens as tokens that behave
differently are pushed apart.

![Explore's embeddings panel: heat strips, neighbours and the vocabulary map](../screenshots/explore-embeddings.png)

## Read it

- [`server/modellab/model/gpt.py`](../../server/modellab/model/gpt.py), excerpt `embeddings`: the two lookups and their sum.
- [`server/modellab/model/gpt.py`](../../server/modellab/model/gpt.py), excerpt `unembed`: the same table used to score tokens at the end.

The neighbours and the map are in `neighbours` and `vocab_map` in
[`inspect/service.py`](../../server/modellab/inspect/service.py); they need only the
embedding table, so they work for any kind of model.

## Common misunderstandings

- **"Each number in a vector means something, like 'is a vowel'."** Nothing assigns
  meanings. Directions in the space can come to line up with useful properties, but
  only because they helped the loss, and usually spread across many numbers.
- **"Embeddings come from somewhere else, like word2vec."** Here they are part of the
  model, trained from random numbers by the same loss and the same optimiser as every
  other weight.
- **"Position is worked out from a formula."** The original transformer paper used
  fixed sine waves; GPT-2, and this model, learn a row per position like any other
  weight.
- **"Two points close on the map are similar tokens."** Perhaps. The map keeps only two
  of the `C` directions, so two rows can land together while being far apart in the
  others. Trust the neighbours list.
- **"The model can read any length if I give it more."** It has `block_size` position
  rows and no more. A longer prompt is cut to its last `block_size` tokens.

Next: [Attention](attention.md), where tokens start to share information.
