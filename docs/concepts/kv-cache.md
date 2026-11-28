# The key-value cache: not doing the same work twice

The generation loop (see [Sampling](sampling.md)) runs the whole text through the model
for every new token, though only one token is new. Most of that work repeats the last
step exactly. The **key-value cache** keeps the parts that cannot have changed, the
keys and values attention made for earlier tokens, so each step only runs the newest
token through the model. It changes how fast text is written, not what is written.

## The idea

In every block, attention makes a query, a key and a value for each token. A new token's
query is compared with the keys of every token up to it, and gathers their values.
Without a cache, every step makes every key and value again, though all but the newest
are what the last step made.

Why the earlier ones never need making again: attention is **causal**. A token's key
and value in a layer come from its own vector in that layer, which depends only on it
and the tokens before it, since no position can see a later one. Adding a token at the
end changes nothing at the positions before it. (Every other part of a block, layer
norm and the feed-forward layer, works on each token on its own, so the same holds.)

So with a cache, a step runs only the new token: its query is scored against the cached
keys with its own appended, and its own key and value are added to the cache.

There is one catch. Once the text is longer than the context, `block_size`, the model
reads only the last `block_size` tokens, and the window slides along by one each step.
Every token in it is now one position earlier than before, so its position embedding
has changed, and with it every key and value made from it. Everything cached would be
wrong, so the lab drops the cache and recomputes the whole window from then on.

## The arithmetic

The cache is a list with one entry per layer, each a pair of tensors `(k, v)` of shape
`(1, H, T_so_far, D)` (`KVCache` in `gpt.py`). On the first step it is empty and the
whole prompt runs; after that, in `_next_logits`:

```
cached = cache[0][0].shape[2]                     positions already in the cache
new    = sequence[cached:]                        usually one token
idx    = tensor([new])                            (1, T_new)
logits, _ = model(idx, cache=cache)               (1, T_new, V); the cache grows in place
```

Inside the model, positions carry on from `cached` (`arange(past_length, past_length +
T)`), and in each layer's attention:

```
q, k, v for the new tokens                        each (1, H, T_new, D)
k = cat([past_k, k], dim=2)                       (1, H, T_total, D)
v = cat([past_v, v], dim=2)                       (1, H, T_total, D)
scores = q @ kᵀ / √D                              (1, H, T_new, T_total)
mask: query row i may see columns 0 .. T_total - T_new + i
```

The new `(k, v)` pair replaces the layer's cache entry, now one position longer.

If the cache is off, or `len(sequence) > block_size`, the step instead runs
`sequence[-block_size:]` through the model from scratch, `(1, T)` to `(1, T, V)`, and
clears any cache.

**What it costs: memory.** The cache holds `2 × n_layer × T × n_embd` numbers, growing by
`2 × n_layer × n_embd` with every token. At 4 bytes a number, a Medium model (6 layers,
288 wide) needs about 14 KB per token, and a 6-layer model 384 wide about 18 KB. Long
texts in deep, wide models need a great deal of it, though the weights themselves
usually still take more.

**What it changes: speed, not the text.** Both ways compute the same numbers, but add
them in a different order, so they can differ in the last decimal places; only a near
tie between two tokens could ever tip the choice the other way. A server test generates
with and without the cache and checks the tokens are identical.

Each step reports how many positions it computed and how many it reused
(`computed_positions`, `reused_positions` in each `GenStep`), and its time.

## See it

**Explore**, **Step through**, the inference view under the candidates:

- A row of cells for the chosen step, one per position the model read, each
  *computed* this step or *reused* from the cache. The first step of a request computes
  the whole text; after that it is one position a step.
- The cache switch, which every step-through request follows.
- **Race: the cache against recomputing**: the same prompt, seed and length written
  twice, with the cache and without, each step timed, and whether the two texts came
  out identical.

Each **Next token** is a request of its own and the cache lasts only for one request,
so a single Next token always computes everything; **Run 20** and the race show the
reuse. Try the race with a length that runs past the context, and watch the cache's
line climb to meet the other once the window starts to slide.

![The inference view: computed and reused positions, and the race](../screenshots/explore-inference.png)

## Read it

- [`server/modellab/model/sampling.py`](../../server/modellab/model/sampling.py), excerpt `kv_cache`: `_next_logits`, with and without the cache, and why it is dropped past the context.
- [`server/modellab/model/gpt.py`](../../server/modellab/model/gpt.py), excerpt `attention`: where the cached keys and values are joined to the new ones (`torch.cat`) and the mask is offset.

## Common misunderstandings

- **"The cache stores earlier outputs, or earlier tokens."** It stores each layer's
  keys and values for earlier positions: `2 × n_layer` tensors. Queries are not kept: an
  earlier token's query is never needed again.
- **"The cache makes the model remember between messages."** It lasts for one request.
  In Chat each reply is a new request that sends the whole conversation again and
  starts with an empty cache.
- **"With a cache the output can be different."** Only through rounding, and only in a
  near tie. The lab's race shows it, and a test checks the tokens are identical.
- **"The cache works however long the text gets."** With learned position embeddings,
  only while the text fits the context. Past it the window slides, every position
  shifts, and the cache is useless; this model recomputes from then on.
- **"The cache saves memory."** It costs memory to save time.

Back to the [concept guides](README.md).
