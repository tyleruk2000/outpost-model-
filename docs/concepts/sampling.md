# Sampling: how a model writes, one token at a time

A trained model answers exactly one question: given these tokens, how likely is each
possible next token? It never writes a sentence. Writing is a loop *around* the model:
ask it for the next token's odds, pick one, append it, ask again. How the token is
picked (always the favourite, or at random in proportion to the odds, and how those
odds are reshaped first) changes the text a great deal.

## The idea

The model's output at each position is one score, a **logit**, for every token in the
vocabulary. **Softmax** turns scores into probabilities: each between 0 and 1, all
summing to 1. Only the gaps between scores matter; adding the same number to every
score changes nothing.

Two settings reshape the probabilities before the pick:

- **Temperature** divides every score before softmax. Below 1 it widens the gaps, so
  the favourite takes more of the probability: cautious, predictable, repetitive text.
  Above 1 it narrows them and the probability spreads out: more surprising text, and
  more mistakes. At 1 the model's own probabilities are left as they are. The limit as
  the temperature falls to 0 is **greedy** decoding: all the probability on the single
  highest score.
- **Top-k** keeps only the `k` highest-scoring tokens. The long tail of unlikely tokens
  adds up, and sampling from it now and then picks something absurd that derails
  everything after it. Every other token's probability becomes exactly 0.

Then one token is picked **at random, in proportion to its probability**: a token at
30% is picked about three times in ten, so the favourite is not always the one chosen.

**The generation loop** is four steps, repeated:

1. Run the tokens so far through the model and keep only the scores for the position
   after the last one.
2. Reshape them with temperature and top-k.
3. Pick one token.
4. Append it, so the next step reads it as part of its input, and go back to 1.

The model reads at most `block_size` tokens, so once the text is longer it reads only
the last `block_size` and forgets the start.

## The arithmetic

In `generate` and `adjust`, with `V` the vocabulary size and one text at a time:

```
logits, … = _next_logits(model, sequence, cache)   (V,)    the last row of (1, T, V)
# top-k, if 0 < k < V
kept = topk(logits, k).indices                     (k,)
logits = logits + mask                             (V,)    0 for the kept, -inf for the rest
# temperature
if temperature < 0.0001:  probs = one_hot(argmax(logits))   greedy
else:                     probs = softmax(logits / temperature)   (V,), sums to 1
# the pick
ends  = probs.cumsum(-1)                           (V,)    where each token's stretch of 0..1 ends
point = rand() × ends[-1]                          a single number
token = searchsorted(ends, point, right=True)      the first token whose stretch ends beyond the point
```

Laying the tokens end to end along a line from 0 to 1, each as long as its
probability, a random point lands on a long (likely) token often, and a token with
probability 0 takes up no room and can never be hit. Scaling by `ends[-1]` rather than
assuming 1 keeps the point on the line when rounding leaves the total a hair short.

Top-k is applied before temperature, but neither changes the order of the scores, so the
same `k` tokens are kept either way. A `k` of 0, or at least `V`, keeps every token.
Any temperature below 0.0001 is treated as greedy: it already puts all but a vanishing
share of the probability on the top score, and an exact 0 cannot be divided by. The
routes accept temperatures up to 100; far above 1 every token heads towards `1 / V`.

The random numbers come from a `torch.Generator` of their own, created on the CPU and
seeded at the start of each request, so a seed means the same thing on any machine and
nothing else that uses randomness can change what is written. The same model, prompt,
settings and seed always give the same tokens. A **forced** token (the lab's branching)
still makes its random draw and then takes the forced token instead, so the draws for
later steps are the ones they would have been.

Each step reports its 20 likeliest candidates with their raw logits and the
probabilities the pick was made from (`candidates`, `CANDIDATE_COUNT = 20`).

## See it

- **Explore**, **Next-token odds**: the 20 likeliest tokens after the chosen token. The
  thin bar and right-hand number are the model's own probabilities; the thick bar is
  after temperature and top-k. Slide the temperature from 1 to 0.5 and watch the top
  token's share grow, then up to 2 and watch the tail fill in. Try `k` = 1, which is
  greedy.
- **Explore**, **Step through**: **Next token** asks for one step; **Run 20** for 20,
  streamed as they are made. Each step shows its candidates with the token drawn
  highlighted. Click another candidate to **branch** the text from there; **Undo the
  branch** puts the old text back. The same seed gives the same text again.
- **Chat**: choose any token of a reply to see its candidates in the side panel.

![Explore's step-through: the text so far and one step's candidates](../screenshots/explore-step-through.png)

## Read it

- [`server/modellab/model/sampling.py`](../../server/modellab/model/sampling.py), excerpt `temperature`: dividing the scores, and greedy at 0.
- [`server/modellab/model/sampling.py`](../../server/modellab/model/sampling.py), excerpt `top_k`: cutting the tail off.
- [`server/modellab/model/sampling.py`](../../server/modellab/model/sampling.py), excerpt `sample`: the pick, with `cumsum` and `searchsorted`.
- [`server/modellab/model/sampling.py`](../../server/modellab/model/sampling.py), excerpt `generate_loop`: the four steps, repeated.

## Common misunderstandings

- **"The model picks the next word."** The model gives probabilities. The pick is made
  outside it, by a few lines of code with a random number in them.
- **"Temperature 0 is the model's real answer."** Greedy text is often the most
  repetitive: always taking the favourite tends to fall into loops. It is one way of
  using the probabilities, not a truer one.
- **"Higher temperature makes the model more creative."** It flattens the
  probabilities. Below some point that helps variety; above it, the text turns to
  noise, because unlikely tokens are unlikely for good reasons.
- **"Top-k changes the model."** It changes only which tokens can be drawn. The model's
  own probabilities, the thin bars in Explore, are untouched.
- **"The same prompt should give the same text."** Only with the same seed and
  settings. In the lab, each **Next token** press is its own request seeded `seed + i`
  for step `i`, while **Run 20** from step `n` draws all its steps from one generator
  seeded `seed + n`, so twenty presses and one Run 20 can write different text; each is
  repeatable on its own.

Top-p, and what each setting did over many seeds on a trained model: [Inside a reply](inference-internals.md).

Next: [The key-value cache](kv-cache.md), how the loop avoids repeating its work.
