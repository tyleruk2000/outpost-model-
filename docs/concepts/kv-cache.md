# The key-value cache: not doing the same work twice

The generation loop (see [Sampling](sampling.md)) runs the whole text through the model
for every new token, though only one token is new. Most of that work repeats the last
step exactly. The **key-value cache** keeps the parts that cannot have changed, the
keys and values attention made for earlier tokens, so each step only runs the newest
token through the model while the text fits its context and attention is causal.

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
Retained tokens move to earlier position rows if position embeddings are on.
Even with those embeddings off, losing the oldest token can change deeper layers’
inputs. The sampler recomputes the whole sliding window. GPT without a causal
mask recomputes even within the context because earlier positions can attend
to a newly appended token.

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

Both paths implement the same calculation. Floating-point rounding can differ,
which can change a choice at a sampling boundary. A server test generates with
and without the cache and checks that its selected tokens match.

Each step reports how many positions it computed and how many it reused
(`computed_positions`, `reused_positions` in each `GenStep`), and its time.

## See it

**Explore**, **Step through**, the inference view under the candidates:

- A row of cells for the chosen step, one per position the model read, each
  *computed* this step or *reused* from the cache. The first step of a request computes
  the whole text. When reuse is possible, later steps compute one position.
- The cache switch, which every step-through request follows.
- **Race: the cache against recomputing**: the same prompt, seed and length written
  twice, first requesting a cache and then turning it off. The results show recorded
  times and counts of computed and reused positions. If neither lap reused positions,
  these timings cannot measure the speed gained from reuse.

Each **Next token** is a request of its own and the cache lasts only for one request,
so a single Next token always computes everything; **Run 20** and the race show the
reuse when the model can use it. Try a length that runs past the context and read
the position counts alongside the measured times.

In [Chat](http://127.0.0.1:8321/chat), **Generation speed** under a reply gives the
time of its first step, which computes every prompt position it reads, beside the
rate of the later steps, each of which computes only the newest token when the cache
is used and the text still fits. The times are the server's own for each pass of the
sampling loop. [Chat and generation](../chat-and-generation.md) says exactly what is
timed.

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
- **"The cache changes the model’s weights."** Both paths use the same weights.
  The race reports whether they gave the same token sequence for your settings.
- **"The cache works however long the text gets."** With learned position embeddings,
  only while the text fits the context. Past it the window slides, every position
  shifts, and the cache is useless; this model recomputes from then on.
- **"The cache saves memory."** It costs memory to save time.

Measured with repetitions, the load beside each one, and the bytes the cache holds layer by
layer: [Inside a reply](inference-internals.md).

Back to the [concept guides](README.md).
