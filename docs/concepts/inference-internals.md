# Inside a reply: the key-value cache, batching, sampling and forced JSON

A model writes a reply one token at a time. For each token it runs the whole network once
and turns its scores into one choice. Four things decide what that work costs and what comes
out. The **key-value cache** lets the model skip the work it has done before. **Batching**
runs several replies in one pass. The **sampling** settings decide how the choice is made.
**Constrained decoding** forbids every token a grammar would not allow.

In the one set of measurements this guide is written from (28 December 2026, a Small GPT
trained in the lab, on a busy Mac), the cache made each later step about a third of the
uncached cost on the processor: 0.49 ms against 1.34 ms for a step's forward pass, and 34.3 ms
against 89.1 ms for a 64-token reply. On the Mac's GPU (MPS) the two ways' ranges overlapped,
so no difference could be measured there. Sixteen prompts written together gave a median of
8,318 tokens a second, against 1,780 for the same sixteen written one after another. A
byte-pair model forced to a record shape wrote 16 replies out of 16 that were valid and had
the shape, and none of them held the right values.

This guide goes with **Look closer → Inside a reply** (`/inference`). Everything it says
about the lab is what the code in `server/modellab/inference/` does. The figures are copied
from `server/tests/fixtures/inference/recorded.json`, which keeps every summary the lab
wrote for those records. A test (`server/tests/test_inference_guide.py`) checks every figure
below against that file.

## The idea

```mermaid
flowchart LR
  accTitle: One step of a reply in this lesson
  accDescr: The new token goes in. With the cache, only its position runs through the layers, reading every earlier position's stored keys and values; without it, every position runs again. The last position's scores go to the settings and, for a forced reply, the grammar's mask, then one token is drawn and fed back for the next step.
  T[New token] --> F[Forward pass]
  C[(Stored keys and values)] --> F
  F --> S[Scores for every token]
  S --> M[Mask: tokens the grammar forbids]
  M --> P[Temperature, top-k, top-p]
  P --> D[Draw one token]
  D --> T
  F --> C
```

The first step of a reply, the **prefill**, runs every prompt position through the model. In
each layer, attention gives every position a key and a value. With the cache those are kept,
so each later step, a **decode step**, runs only the one new position. That new position reads
the stored keys and values instead of working them out again. Without the cache, every step
runs the whole window again.

## The measurements

Both models are 4 layers, 4 heads, 128 wide, with a context of 128 tokens. Each was trained
for 1,500 updates on the lab's built-in sample. One has a character tokeniser of 57 tokens
(817,024 parameters). The other has a byte-pair tokeniser of 512 tokens (875,264 parameters).
Every section ran at its defaults in a process of its own, on the processor at 1 thread
unless said otherwise. The Mac has 12 hardware threads. Its 1-minute load average was between
13.4 and 16.3 at every reading: more processes were waiting for the processor than it has
threads, so small differences cannot be read as real. Every comparison of times below uses
the lab's rule: when two ways' ranges overlap, it says "no difference this machine could
measure", and otherwise it gives the ratio of their medians.

### Why the second token is cheaper (sections 2 and 3)

With a 126-token prompt, on the character model, the first step took a median of 2.393 ms
with the cache and 2.335 ms without: both compute every prompt position. The second step took
0.546 ms with the cache and 2.402 ms without, 4.4 times as long. With an 8-token prompt
there was no difference this machine could measure. The uncached first step costs about
0.427 ms whatever its length, plus 0.015 ms a position, by a straight line through its
medians.

Over a whole reply (a 32-token prompt, 64 tokens written greedily, 5 repetitions after a
warm-up), the cached reply took a median of 34.3 ms (33.6 to 35.6) and the uncached one
89.1 ms (85.4 to 93.5). At 4 threads the times were 45.4 and 120.7 ms, slower than at one
thread on this loaded machine. On MPS they were 367.6 ms (326.0 to 471.0) and 416.0 ms
(388.3 to 450.5): the ranges overlap, so there was no difference this machine could measure.

The two ways wrote the same tokens at every step. Their scores were not exactly equal: the
largest gap was 1.6e-5, beside a largest score of 7.25. The two ways compute the same sums
in matrices of different shapes, which add in a different order, and float32 rounds each
addition.

### What the cache holds (section 4)

The cache keeps one key tensor and one value tensor per layer, each of shape 1 × 4 heads ×
positions × 32. After the reply's 95 positions it held 389,120 bytes, which is 4,096 bytes a
token. That is the same as the lab's formula, 2 × layers × width × 4 bytes. At the full
context of 128 positions it would hold 524,288 bytes. The weights are 3,268,096 bytes.

### A changed prompt token (section 5)

Position 16 of a 32-token prompt was changed. Every stored key and value before position 16
stayed exactly the same, in every layer. Layer 0 changed only at position 16. Layers 1 to 3
changed at every position from 16 on, because each of those positions attends to the
changed one. Keeping the cache up to the change and running only the 16 positions after it
took a median of 0.716 ms. Building it all again took 0.787 ms, with no difference this
machine could measure. The first new token's scores were exactly equal both ways. This is
what a prompt cache reuses: the stored keys and values of a beginning that did not change.

### Several prompts at once (section 6)

**Static batching** runs several prompts as one batch from start to finish. Shorter prompts
are padded on the left, and the pads are masked from attention. With 16 prompts of 64 tokens
each (so none was padded) writing 64 tokens, the batch gave a median of 8,318 tokens a second (7,928 to 9,058).
Writing the same 16 one after another gave 1,780 (1,766 to 1,825), a ratio of 4.7. Each decode
step of the batch took a median of 1.62 ms, against 0.50 ms for a batch of 1. For a batch of 1
there was no difference this machine could measure between the two ways. Every reply had the
same tokens both ways. The largest gap in scores was 3.5e-5, because a batch of 16 and a batch
of 1 add their numbers in a different order.

### Sampling settings over many seeds (section 8)

Sixteen seeds, 48 new tokens each, from the same 16-token prompt, on the character model:

| Setting | Different replies | **Distinct-2** | Mean surprise (bits a token) |
| --- | --- | --- | --- |
| Greedy | 1 of 16 | 0.055 | 0.777 |
| Temperature 0.7 | 16 of 16 | 0.301 | 1.037 |
| Temperature 1 | 16 of 16 | 0.352 | 1.606 |
| Temperature 1, **top-p** 0.9 | 16 of 16 | 0.315 | 1.205 |

Greedy ignores the seed, so all 16 replies were the same. Raising the temperature spread the
draws: distinct-2 rose, and so did the median surprise, though from temperature 0.7 to 1 the
seeds' surprise ranges overlapped. Top-p 0.9 kept the likeliest tokens until their
probability reached 0.9 and drew only from those. That brought both figures down from
temperature 1 alone, the surprise again with overlapping ranges. The median **repeated 4-gram share** was 0 for every
setting. On a character model a 4-gram is four characters, so this figure means something
else for a word or byte-pair tokeniser.

### Forcing valid JSON (section 9)

The record shape has a text `name` and a whole-number `count`. Each prompt is a record card
such as `Name: Ada. Count: 3.` followed by `JSON: `. The character model's vocabulary has no
`{`, so the lesson's check refused before anything ran: "No token of this vocabulary begins
with `{`, so no reply from this model can be JSON." The byte-pair model can write every byte.
Its shortest complete record is 19 tokens, and working out every state's **allowed set** took
12.5 ms. Of 16 replies, 16 forced replies were valid for the lesson's grammar and had the
shape, none was cut off, and none held the card's values. The first was
`{"name":" a fi. N a b leav of sup comforts, sivel","count":-501189359}`. None of the 16
free replies was valid. The mask took a median of 0.022 ms a step, against 0.503 ms for the
forward pass. The grammar decides what can be written, and the model only chooses among it.
So a forced reply is always valid and can still be wrong.

Ollama's answers, as the lab asks for them, are text, not scores, so a Qwen3 model cannot be
forced token by token here. Section 9's last part asks one from the outside instead: each
record card once as a plain request and once with the record's schema in Ollama's `format`
field, counted by the same checks. The page says nothing about how Ollama makes a reply fit.

## See it

Open **Look closer → Inside a reply** and choose a saved GPT. Section 1 steps through one
token's journey with and without the cache. Sections 2 to 6, 8 and 9 each measure in a
process of their own when you press Measure, with the time limit and the load stated
first. Section 7 reads one next-token distribution and applies three settings to it in the
browser. Section 9's last part, **Look for Ollama**, asks the Qwen3 model from the outside.
Explore's **Step through** has the quick version of the cache race. See the
[glossary](../glossary.md) for the terms, [the key-value cache](kv-cache.md) and
[sampling](sampling.md).

## Read it

- [`server/modellab/inference/batched.py`](../../server/modellab/inference/batched.py), excerpt `batched_forward`: several prompts in one forward pass, with positions for each row and a mask over the pads.
- [`server/modellab/inference/sampling_lab.py`](../../server/modellab/inference/sampling_lab.py), excerpt `top_p`: keep the likeliest tokens until their probability reaches p.
- [`server/modellab/inference/json_grammar.py`](../../server/modellab/inference/json_grammar.py), excerpt `json_machine`: the record grammar as a machine, fed one character at a time.
- [`server/modellab/inference/constrained.py`](../../server/modellab/inference/constrained.py), excerpts `allowed_set` and `mask`: the budget rule, which keeps a token only if the reply can still finish, and the mask that gives every other token minus infinity.

## Common misunderstandings

- **"The cache makes the first token faster."** It does not. The first step computes every
  prompt position either way: 2.393 against 2.335 ms here.
- **"Cached and uncached replies are identical."** They wrote the same tokens, but their
  scores differed by up to 1.6e-5, from rounding.
- **"More threads are faster."** On this loaded Mac, 4 threads took 45.4 ms where 1 thread
  took 34.3 ms.
- **"Forced output is correct output."** All 16 forced replies were valid and shaped, and
  none was right.
