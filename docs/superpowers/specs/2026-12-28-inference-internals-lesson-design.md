# Going deeper: inference internals (the key-value cache, batching, sampling and forced JSON)

Draft for the owner, ticket `lab-asr.3` (epic `lab-asr`, "Going deeper"). Written 28
December 2026 by a design agent, with design and build delegated by the owner ("I trust
you to design and build all this so go with what you think") and no network connection.
Statements about the lab were read in the code on `main` at `c391f6eb`. Calls made for
the owner are listed under "Decisions taken, for the owner to overrule". Statements about
outside software could not be checked and are marked **(not checked)**; none may reach a
page until a later phase reads its source and quotes it with a date. The form follows
the [edge lesson](2026-12-26-edge-inference-lesson-design.md), the
[gateway lesson](2026-12-26-gateway-lesson-design.md) and
[train here, run there](2026-12-26-train-here-run-there-design.md).

## Intent

The owner's words: "Inference internals. Why the second token is cheaper than the first
(the key-value cache), what batching does to speed and latency, how sampling settings
change the output, and how forcing valid JSON actually works. The edge lesson measures
speed from the outside; this one would explain it from the inside."

**The question a learner asks:** "When my model writes a reply, what work does it
actually do for each token, and what do the cache, batching, the sampling settings and a
JSON constraint each change about that work and about the words that come out?"

**Afterwards the person can** (each on their own trained GPT, with the lab's numbers):

1. Say why the first token of a reply costs more than the second, and show it: the first
   step computes every prompt position, each later step computes one.
2. Draw what the key-value cache holds (one key and one value tensor per layer), give its
   bytes per token from their model's width and depth, and say which stored keys go out
   of date when one prompt token changes, and why only those.
3. Say what running several prompts together buys (tokens a second in total) and what it
   costs (padding, and every reply waiting for the slowest), with this machine's numbers.
4. Read a real next-token distribution and say what temperature, top-k and top-p each do
   to it, and what they did to diversity and repetition over many seeds.
5. Explain constrained decoding as a mask on the logits, step by step, and show that a
   forced reply can be valid JSON and still wrong.

**Who uses this outside the lab.** Anyone who serves a model: the cache decides memory per
conversation, batching decides cost per reply against how long each person waits,
sampling settings decide whether replies are dull or unreliable, and constrained decoding
is how a program gets JSON it can parse from a model that was never sure to write it.

## What the lab already has (audit, read at `c391f6eb`)

| Part | Where | What it shows today | What it lacks for this lesson | What this lesson does with it |
| --- | --- | --- | --- | --- |
| The model's own cache | `server/modellab/model/gpt.py`: `KVCache = list[tuple[Tensor, Tensor]]`; `GPT.forward(idx, cache=...)` appends each layer's `(k, v)` of shape `(B, H, T_total, D)` with `torch.cat`; positions carry on from the cached length; refuses with no causal mask, with edits, and past `block_size` | A working cache, written out by hand, with the reason in comments | No padding mask and one shared position range per batch (`embed_tokens` uses `arange(start, start + T)` for every row), so rows of different lengths cannot share a batch | Used unchanged for every cache measurement. Not source-locked (checked again in review: no `runtime/*/source-hashes.json` names any file under `server/modellab/model/`, `kinds/`, `edge/`, `agents/` or `child_exchange.py`). **(design review, 28 December 2026)** Both files' current SHA-256 (`cd0f929c…` and `39989b1e…`) are still the ones listed in the local GPT-2 product acceptances' frozen-file snapshots (`docs/superpowers/handoff/2026-12-03-local-gpt2/product-acceptance-round5` to `round8`, `frozen-*.json`) and `2026-12-02-fifth-batch/architecture-manifest.json`. No test or `relock.py` reads those snapshots and half of their 318 files have changed since, so this is not a lock; but it is one more reason, beside the excerpts every screen reads, to leave `gpt.py` byte for byte as it is (decision 2) |
| The sampler | `server/modellab/model/sampling.py`: `adjust` (top-k, then temperature; below `GREEDY_BELOW` = 1e-4 greedy), `sample` (`cumsum` and `searchsorted` on a CPU `torch.Generator`), `_next_logits` (excerpt `kv_cache`), `generate` (each `GenStep` has `ms`, `cache_used`, `computed_positions`, `reused_positions`) | One reply at a time; `ms` is one `perf_counter` span around forward pass, `.float().cpu()`, `adjust` and `sample` | **No top-p.** No batch. `ms` does not separate the forward pass from the sampling code, and there is no device synchronisation (all its callers run on the CPU) | `adjust` and `sample` are called, not copied; the lesson's top-p is its own function after them (decision 3) |
| Explore, Step through and the inference view | `web/src/features/explore/StepThrough.tsx`, `InferenceView.tsx` (`LoopDiagram`, `PositionCells`, `Race`, `describeRace`); `docs/concepts/kv-cache.md` | Per step: computed and reused positions as cells; the cache switch; **a race**: the same prompt, seed and length with the cache requested then off, a line chart of each step's `ms`, the speed-up, and "Identical"/"Different" by token ids; "Run past the context" | One run each way, in the server process, under whatever else the server is doing; no repetitions, no load recorded; tokens compared, not logits; nothing about what is stored, its bytes, or a changed prompt; first step not separated from the rest | Linked from section 3 as "the quick version"; not rebuilt. The lesson's own measurement repeats, records load and compares logits |
| Explore, next-token odds | `OddsPanel.tsx`, `SoftmaxByHand.tsx`; `docs/concepts/sampling.md` | The 20 likeliest tokens after the chosen token: thin bar the model's own probability, thick bar after temperature and top-k | 20 tokens only (`CANDIDATE_COUNT`), so no cumulative mass, no top-p, one setting at a time | Linked from section 7; the lesson shows the whole vocabulary's distribution |
| Chat's speed panel | `web/src/features/chat/generationSpeed.ts`, `GenerationSpeedPanel.tsx`, `InferenceMeasurements.tsx`; `server/modellab/chat/measurements.py` | First step's time and prompt positions, later tokens a second, and with the opt-in measurement time to first token, wall time, RSS samples and overlap flags. CPU only (`DEVICE = "cpu"` in `chat/routes.py`) | One reply; no comparison with the cache off; no batch | Its wording of first step and later tokens is reused; linked from section 2 |
| Chat's temperature experiment | `TemperatureExperiment.tsx`, `temperatureExperimentModel.ts` | Two replies to one message, seed 0, 24 tokens: temperature 0 against 0.5, 1 or 1.5, and where they first differ | One seed, so it cannot show diversity; no top-k or top-p | Linked from section 8 as the one-seed version |
| Microscope prompt generation | `server/modellab/inspect/model_prompt_generation.py` (`use_cache=False`, `record_draw=True`) | Each draw's interval on the line from 0 to 1 | No timing, no cache | Linked from section 7 for "how the pick is made" |
| Model debugger | `server/modellab/inspect/model_debugger_*` | Forward and backward of a training step | Nothing about generation | Not used |
| Memory estimate | `server/modellab/kinds/memory.py` `gpt_memory`: `bytes_per_context_token = 2 × n_layer × n_embd × 4`, on the Train screen (`MemoryEstimate.tsx`) | The cache's payload from the shapes, before a run exists | Never checked against a real cache | Section 4 shows the formula beside the bytes measured from the tensors, and a test holds them equal |
| Edge lesson | `server/modellab/edge/` (`bench.py`, `host.py`, `worker.py`, `service.py`, `store.py`, `quality.py`), designed in the edge design; its screen `/edge`, "Speed, size and quality", is on `main` since `9d511955` (phase 4) in "Build with models", after this worktree's base. **(design review, 28 December 2026)** `edge/host.run_child` and `run_timing` are the bench's own (they take a reference, a variant and windows as bytes and check the bench's `mode` and `variant`); what is reusable as it is: `child_exchange.exchange`, `edge.host.environment(threads)`, `edge.host.load_average()`, `STARTUP_SECONDS`, the service's `admission` lock and `excluded`/`observe` arguments, and `quality.open_held_back`. `inference/host.py` is its own small parent on `child_exchange.exchange`, not a call to `run_child` | From the outside: file sizes, number formats, cold start, warm replies, on CPU at 1 and 4 threads (`bench.THREADS`) and MPS, with the load average before and after each repetition and overlap flags | Says nothing about why a step costs what it does | The child-process pattern (`child_exchange.exchange`, ready byte, the parent reads the save and sends bytes, `THREAD_LIMITS`), `host.load_average`, the overlap flags, `quality.open_held_back` (the run's held-back windows) and the store's staging and limits are reused, not copied |
| Ollama with a JSON `format` | `server/modellab/agents/ollama_tools.py` `AgentOllama.chat(body)`; `agents/runner.py` `Run.body(..., format=...)` sends a schema in `format`; glossary "Structured output (format schema)" | The agents lab asks for JSON plans and checks them with code | Never measures how often a reply is valid with and without `format` | The black-box measurement in section 9 goes through `AgentOllama` (its local-only and loopback guards included); the knowledge lab's client is not changed |
| Ollama's cache count | `prompt_eval_cached_count` shown in `outpostChat/CompareView.tsx`, `agents/ContextInspector.tsx`, `GatewaySend.tsx` | How many prompt tokens Ollama read from its cache | Not explained from the inside | Section 5 (a changed prefix) is the inside view; the guide links it |
| Map cards | `web/src/features/map/patterns.ts`: `kv-cache` (runs, Explore), `prompt-caching`, `batched-serving` (**missing**: "The lab writes each reply on its own"), `latency` | Patterns and where the lab shows them | Batching and constrained decoding have nowhere to point | `kv-cache` and `prompt-caching` gain this page; `batched-serving` becomes partial (static batching measured, continuous batching not); a new card `constrained-decoding` |
| Glossary | `docs/glossary.md` has Key-value cache, Greedy, Temperature, Top-k, Softmax, Logit, Entropy (attention entropy), Seed, Surprise, Bit, Throughput, Time to first token, Latency, Padding (scratch encoder), Continuous batching, Prompt caching, Structured output, Schema, Hardware threads, MPS, JSON lines | | No Top-p, Constrained decoding, Prefill, Static batching, Distinct-n, Repeated n-gram share. **(design review, 28 December 2026)** Load average is on `main` already (edge phase 4, "the operating system's average number of processes running or waiting to run…"); this lesson links it and adds nothing | Added in phases 5 and 6, each with the sections that use them; Padding and Entropy widened |

**Nothing in the lab batches generation, samples with top-p, or constrains a reply token by
token.** The cache exists and is raced in Explore; this lesson measures it properly and
opens it up.

## Goals

1. Every number on the page is measured on the person's own saved GPT step, or computed
   from its shapes by code a test checks against the measurement.
2. The cache section answers "why is the second token cheaper" with the first and second
   step's computed positions and times against prompt length, both ways.
3. Batching is measured on this machine (CPU at 1 and 4 threads, MPS where present), with
   load and overlap recorded beside every result, and claims kept to what it showed.
4. Sampling is shown on the real logits at one position, over the whole vocabulary, then
   over many seeds with defined measures of diversity and repetition.
5. Constrained decoding is the lesson's own code, readable top to bottom, run on the
   person's model, with every step's allowed set and the model's wanted token kept.
6. Two flow diagrams, each driven by a measured run: one token's journey with and without
   the cache, and one constrained-decoding step.

## Non-goals

- Continuous batching (requests joining a running batch). Static batching is enough to
  show the trade-off; continuous batching needs a scheduler the lab does not have.
- Paged or preallocated caches, quantised caches, speculative decoding, flash attention.
  Named in the guide as what production servers do **(not checked)**, not built.
- Changing Chat, Explore or the Microscope. They keep their sampler, their limits and
  their controls; top-p is not added to them (decision 3).
- Explaining how Ollama implements `format`. It is measured from the outside only.

## Words used

New glossary entries (phases 5 and 6), each one sentence or two, with this guide:

- **Prefill**: the first step of a reply, which runs every prompt position through the
  model and fills the cache. **Decode step**: each later step, one new position.
- **Top-p (nucleus sampling)**: keep the smallest set of likeliest tokens whose
  probabilities add up to at least `p`, and draw from those.
- **Static batching**: several prompts run through the model as one batch from start to
  finish; a finished reply's row keeps being computed until the last reply ends.
- **Constrained decoding (grammar-constrained decoding)**: before each draw, give every
  token the grammar would not allow a score of minus infinity, so it can never be drawn.
- **Allowed set**: the tokens the grammar allows at one step.
- **Load average**: already in the glossary on `main` (edge phase 4); not added again
  **(design review, 28 December 2026)**.
- **Distinct-2**: the number of different pairs of neighbouring tokens in a set of
  replies, divided by the number of such pairs (1 when no pair repeats; near 0 when the
  replies keep saying the same thing) **(design review, 28 December 2026: the draft's "the
  share that are different from each other" could be read two ways)**.
- **Repeated 4-gram share**: of a reply's runs of four tokens, the share that already
  appeared earlier in the same reply.

Widened: **Padding** (also the pad positions of a generation batch, masked from attention);
**Entropy** (also of a next-token distribution).

## Approaches considered

**Where the cache measurement runs.** (a) In the server process, as Explore's race does;
(b) in a child process with one thread (or four), as the edge bench does. **(b)**: the
server process is shared with Chat, Explore and every route; a child with fixed threads is
the lab's existing way to time a model, and it can run on MPS.

**Where batched generation lives.** (a) Add an optional padding mask and per-row positions
to `GPT.forward` in `model/gpt.py`; (b) a batched forward of the lesson's own,
`inference/batched.py`, that calls the model's own modules (embedding tables, each
block's layer norms, `qkv`, `proj` and feed-forward layer, the final norm and head) with a
mask and per-row positions, held equal to `GPT.forward` by tests. **(b)**, decision 2.

**Where constrained decoding lives.** (a) A grammar library (none is in `server/uv.lock`
and none may be downloaded; also a black box); (b) the lesson's own JSON recogniser,
written out as a small pushdown machine. **(b)**: it is the point of the section.

**What model the JSON section runs on.** (a) The person's own GPT only; (b) also a Qwen3
model token by token (not possible: the server's environment has no `transformers`, and
Ollama's API as the lab uses it returns text, not logits); (c) the person's GPT token by
token, and Qwen3 through Ollama's `format` as a black box. **(c)**, decision 5.

## What the person sees (`/inference`, "Inside a reply")

A page in the "Going deeper" group (decision 1; the review recommends "Look closer" instead, for the owner). Nine numbered sections; each section's
**Measure** button starts one job for that section alone, so a person can do one without
the others. Every section opens on the last saved record for the chosen run and step, if
any, with its date, device and load.

**0. Choose a model.** A saved GPT step (the run picker the edge lesson uses), a device
(CPU 1 thread, CPU 4 threads, MPS if `torch.backends.mps.is_available()`), and a prompt:
the person's own text, or "a window of this run's held-back text" (the default, so the
example is the person's own data). Shows the model's shapes from the save: layers, heads,
width, context, vocabulary, parameters. Empty state: no saved GPT step ("Train a model
first", link to Train). A run trained without the causal mask is listed but sections 1 to
6 say why they cannot run on it (the model refuses the cache) and link to Explore's
uncached laps; sections 7 to 9 still run.

**1. One token's journey.** A flow diagram of one decode step, drawn twice side by side:
*without the cache* (all `T` positions enter the embedding box, every block computes `T`
queries, keys and values, the head scores `T` rows, one row is kept) and *with the cache*
(one position enters, each block computes one query, key and value, appends the key and
value to that layer's stored tensors, scores the one query against `T` keys, the head
scores one row). The person picks the reply's step with a step control beside the two
drawings (a number field with Back and Next; not the arrow keys, which the shared
component uses to move between boxes); each box shows that step's real numbers from
section 3's record: positions computed, keys computed and keys attended to (counts), and
in its detail the shapes (`(1, H, T, D)` against `(1, H, 1, D)` for the new keys). The
step's measured forward time is shown once, under each drawing, as the flow's total:
the lesson times the whole forward pass, not each box, so no box carries a time (the
shared component shows "not recorded" for a figure it is not given) **(design review, 28
December 2026)**. The idea: the cache does not skip attention over the past; it skips
recomputing the past's keys and values. Table twin: the shared component's own table.

**(design review, 28 December 2026)** Drawn with the shared `ProcessFlow` component of the
flow diagrams design (`2026-12-28-flow-diagrams-design.md`, written the same day in a sibling worktree) (`web/src/components/processFlow/`),
mode `recorded`, its `source` line naming the record, run, step and date; an adapter
`features/inference/journeyFlow.ts` turns section 3's record into two `FlowRecord`s.
Boxes: "Embed the new positions", one box per block (or, past 8 layers, one box with
`rounds` = `n_layer`), "Score the next token" (the head), "Pick" (settings and draw). Each
box is an operation the code ran, with what went in and what came out, as that design
requires; the model's 21 operations stay in Explore. With no section 3 record yet, the
two drawings are shown in `plan` mode ("Nothing has run yet"), their boxes from the
model's shapes and the order `GPT.forward` runs them, with the adapter's test naming
`model/gpt.py`, as the flow design's rule 2 requires.

**2. The first token and the second.** The person presses Measure. For prompt lengths
`P` in 8, 16, 32, ... up to `block_size − 2` (powers of two, plus `block_size − 2`), the
child writes two tokens greedily, cache on and cache off, `R = 5` repetitions interleaved
(on, off, on, off...). Shown: a line chart, prompt length across, milliseconds up, four
lines (first step with cache, second step with cache, first step without, second step
without), each point the median of the repetitions with its range as a band; and the
positions computed for each (`P`, `1`, `P`, `P + 1`). The idea: with the cache, the first
step's cost grows with the prompt and the second's barely does; without it, both grow.

**Will it be legible on a tiny model? (design review, 28 December 2026.)** Measured by the
reviewer on this Mac, one thread, random weights, vocabulary 100, load average 14 to 28,
median of 31 calls (not evidence; not shown on the page):

| Preset | `P` | Prefill | Second step, cached | Second step, uncached |
| --- | --- | --- | --- | --- |
| Tiny (2 × 64, context 64) | 8 | 0.59 ms | 0.23 ms | 0.25 ms |
| Tiny | 62 | 0.38 ms | 0.23 ms | 0.38 ms |
| Small (4 × 128, context 128) | 126 | 2.13 ms | 0.49 ms | 2.16 ms |
| Medium (6 × 288, context 256) | 254 | 16.9 ms | 1.93 ms | 19.0 ms |

So on Small and Medium the saving is far above the noise; on Tiny it is about 1.6 times at
the longest prompt and nothing at short ones, because a step of a Tiny model is mostly a
fixed cost (about 0.2 ms here: the Python and the dozens of small operations a forward
pass makes, whatever its length) and only a little work per position. The section
therefore shows three things that stay legible when the times are not:

1. **Positions computed** (exact, always shown first) and the **multiply-adds** each step
   does, worked out from the shapes and labelled "worked out": per new position
   `n_layer × 12 × C²` (the `qkv`, attention output and feed-forward layers; with
   `use_mlp` off `4 × C²`) plus `n_layer × 2 × C × K` for the scores and the mix against
   `K` keys, plus `V × C` for the head on every position the call scores (an uncached call
   scores all `T` rows; `GPT.forward` has no way to score only the last). A test computes
   them for Tiny by hand and against a count of the `nn.Linear` calls' shapes.
2. **A straight line through the uncached first-step medians against `P`** (ordinary least
   squares on the medians, `P` across): its value at 0 is "the fixed cost of a step on this
   machine" and its slope "the cost of one more position", both labelled "worked out from
   the measured points"; the cached second step is drawn beside the line's value at 1.
3. **A verdict per `P` by a stated rule**: if the min-to-max ranges of the kept repetitions
   for cached and uncached second steps overlap, the page says "no difference this machine
   could measure at this prompt length" for that `P`; otherwise it gives the ratio of the
   medians. On Tiny the page will say the first for short prompts, and that is the honest
   answer.

The page says the saving grows with the prompt and the model's width and depth only as far
as the person's own runs show it (each run measured is listed), and the multiply-adds are
the only figure it gives for shapes it did not time. No figure for any other model.

**3. Every step of one reply, both ways.** One reply from the chosen prompt, `N` new tokens
with `P + N ≤ block_size` (default `N` = 64, cut to fit), the person's temperature, top-k
and seed (default greedy), cache on and off, `R = 5` interleaved repetitions. Shown: a line
chart of forward milliseconds against position (median and range), the two totals, and
**are they the same?**: the token ids of the two ways compared one by one, and the largest
difference between their logits at any step (the "worst gap"), with the position where it
happened, against the largest logit at that step so its size can be read. Past-the-context
behaviour is not repeated here; a link opens Explore's race at "Run past the context".
The idea: the uncached step grows with position, the cached one stays nearly flat, and
both compute the same numbers up to rounding.

**4. What the cache holds.** From the cache of section 3's last cached repetition: a table,
one row per layer, with `k` and `v` shapes, dtype and bytes; the total; the bytes per token
measured (total over positions held) beside the formula `2 × n_layer × n_embd × 4` from
`kinds/memory.py`; a line of bytes held against position (measured at every step); the
cache at full context beside the weights' bytes; and "for a batch of 16, 16 times this".
The idea: the cache is memory traded for time, and it grows by a fixed amount per token.

**5. Change one token of the prompt.** The person picks one prompt token in a token strip
and a replacement (a list of the vocabulary's tokens, searchable). The child (a) runs the
original prompt with the cache and keeps it; (b) runs the changed prompt from nothing;
(c) runs the changed prompt keeping the original cache's first `p` positions (cut along
the position axis) and computing from `p`. Shown: a heatmap, layers down, positions across,
each cell the largest absolute difference between the original and the changed prompt's
stored keys at that layer and position (values likewise, in a second heatmap on a tab);
the times of (b) and (c) (median of `R = 5`), their positions computed (`P` and `P − p`),
and the worst gap between (b) and (c)'s first-token logits. The idea, read off the
heatmap: in layer 0 only position `p` changes (a layer-0 key depends only on its own
token and position), from layer 1 on every position after `p` changes (they all attended
to `p` in the layer before), and nothing before `p` changes, so the cache before the
change can be kept. That is what a prompt cache reuses; Ollama's
`prompt_eval_cached_count`, shown in the gateway and Outpost chat, counts such tokens on
the outside (link; what Ollama counts is an outside claim, listed below and read with a
date before the page says it).

**Is "exactly the same" definable? (design review, 28 December 2026.)** Yes, on the CPU,
because (a) and (b) are prompts of the same length `P`: every operation has the same
shapes; a key or value at position `j < p` comes from rows of scores whose entries for
positions `≥ p` are set to minus infinity before softmax, which makes their weights
exactly 0, and `0 × v` is exactly 0, so the changed token contributes no bit to them.
Layer 0's keys and values after `p` are exactly equal too (they depend only on their own
token and position). Measured by the reviewer (random Tiny, Small and Medium, CPU, one
thread, `p` = 10): the largest difference before `p` was 0.0 in every layer, and after
`p` from layer 1 on at least 0.0027. So phase 1's test asserts **exact equality**
(`torch.equal`) before `p` and in layer 0 after `p` on the CPU, and a difference above
1e-6 at every position from `p` in layers 1 and up on a random model (the floor). The page
still shows what was measured (MPS and four threads are not asserted) and says "exactly 0"
only when it was 0.0. The comparison (b) against (c) is not bitwise (different lengths
are computed), so it is a worst gap with a bound.

**6. Several prompts at once.** The person chooses batch sizes (default 1, 2, 4, 8, 16),
prompt lengths "equal" (every prompt the chosen length) or "uneven" (lengths spread
evenly from a quarter of it to all of it), reply lengths "equal" or "uneven" (likewise),
and presses Measure. Prompts are windows of the run's held-back text, drawn with a fixed
seed (or, if that text is gone, the person's prompt cut at the chosen lengths). For each
batch size `B`, the child writes the `B` replies greedily **one after another** (cache on)
and then **together** (the lesson's batched forward, cache on), `R = 3` interleaved
repetitions. Shown:

- a chart of total tokens a second against `B`, one line for one after another and one
  for together;
- a chart of each reply's time to first token at the largest `B`: one after another it
  climbs reply by reply (each waits for the ones before), together they are all equal;
- a chart of milliseconds per decode step against `B` (together only): what each person
  waits between tokens;
- the padding: pad positions over all prompt positions in the prefill, masked key slots
  over all key slots in the decode steps, and with uneven reply lengths, row-steps
  computed after their reply had finished over all row-steps;
- **are they the same?**: each reply's tokens together against alone, and the worst gap
  (the alone run is fed the together run's tokens, as in section 3, so the gap is per
  position even after a near tie flips a greedy pick) **(design review, 28 December 2026)**.

**Uneven reply lengths (design review, 28 December 2026).** Lab GPTs have no end token, so
no reply ends by itself: "uneven" means the lesson stops row `i` after `N_i` tokens, and
the page says the endings were set by the lesson, standing in for a model that writes an
end token.

**What the model's own forward would compute on a ragged batch (design review, 28
December 2026).** With `GPT.forward` unchanged, every row gets positions `0 … T − 1` and
every key is visible to every later query. Right padding: the prefill's logits at each
row's last real token are right (the pads come after it and the causal mask hides them;
the design probe saw 3e-7), but the first new token of a shorter row is appended after
its pads, at position `max(P_i)` instead of `P_i`, and attends to the pads: wrong from the
first decode step. Left padding: every real token is shifted by its row's padding and
attends to the pads: wrong from the start. Only equal lengths are computed correctly, and
then exactly as one at a time. With `batched.py` (left padding, row `i`'s real token at
column `c` given position `c − pad_i`, pad keys masked from every real query), each real
query in row `i` sees the same keys with the same positions as alone, and its masked
weights are exactly 0, so the result equals one at a time **in exact arithmetic**; in
float32 it is not bitwise equal, because the score rows and the matrix products are longer
by the padding and are summed in a different order. Hence "within 1e-5", not equality, for
ragged rows; and bitwise equality (`torch.equal`) for unpadded batches, which phase 2
asserts.

The idea: batching raises the machine's total output, the per-step wait rises with `B`,
and padding and uneven endings are paid for in computed positions nobody reads. The page
says only what this machine's numbers show, beside its load. A note names continuous
batching (glossary) as the fix for uneven endings and says the lab does not do it.

**7. One distribution, three ways.** The person's prompt; one forward pass (in the server,
CPU, like Explore's odds); the whole vocabulary's logits. Three columns, each with its own
temperature, top-k and top-p (defaults: `1, off, 1`; `0.7, off, 0.9`; `1.5, 20, 1`). Each
column shows the 30 likeliest tokens as bars after its settings (thin bar the model's own
probability, thick bar after the settings, as Explore's odds do), a cumulative-probability
curve over rank with markers where top-k and top-p cut, and four numbers: tokens left with
any probability, the top token's probability, the entropy in nats, and the probability the
cuts removed before the rest was scaled back up to 1. Recomputed in the browser as the
person moves the settings (the browser's arithmetic is a twin of the server's, held equal
by a fixture test). The idea: temperature reshapes every probability, top-k cuts at a
count, top-p cuts at a share of probability, so on a confident step top-p keeps few
tokens and on an unsure step many.

**8. A whole reply, many seeds.** The person picks up to four settings (default: greedy;
temperature 0.7; temperature 1; temperature 1 with top-p 0.9), `S` seeds (default 16) and a
reply length `N` (default 48). The child writes `S × settings` replies. Shown per setting:
distinct replies of `S`, distinct-2, repeated 4-gram share (median and range over the
replies), mean surprise under the model's own temperature-1 probabilities in bits per
token, and the earliest step at which any two replies differ; a small chart of each
measure across the settings; the replies themselves in a table (first four shown, all on
request), each with its seed. The idea: lower temperature and tighter cuts give replies
that agree with each other and repeat themselves; higher ones give variety that the
model itself finds more surprising.

**9. Forcing valid JSON.** The person chooses a shape: "a record with `name` (text) and
`count` (a whole number)" (default), or up to four keys of their own, each text, whole
number or true/false, or "any JSON object". The prompt is a record card the lab writes
(`Name: Ada. Count: 3.` then a line `JSON: `; 32 cards from fixed word lists, seeded), so
the correct values are known; or the person's own prompt, where correctness is "not
checked". Before anything runs, a check: can this vocabulary write a complete document of
this shape at all, and in how few tokens? If not, the page says what is missing and stops
("no token of this vocabulary begins with `{`; no reply from this model can be JSON"; for
a word tokeniser, possibly "no token can write the key `count`"). The check is a search
over the machine's states in tokens, not a list of characters (see `constrained.py`)
**(design review, 28 December 2026)**. Then `S` replies (default 16)
each way: **free** (the model's own draw) and **forced** (the mask), same seeds and
settings. Shown:

- a step-through of one forced reply, with the flow diagram of one constrained step
  (machine state → allowed set → mask the logits → settings → draw → feed the token to
  the machine), and at each step: the allowed set's size of `V`, the share of the model's
  own probability that fell on allowed tokens, the model's five likeliest tokens overall
  and the five likeliest allowed, the token drawn, and "forced" when only one token was
  allowed;
- a table over the `S` replies: free and forced, how many were valid JSON (`json.loads`),
  how many had the shape (keys and types), how many had the right values, how many forced
  replies were cut off by the token limit, and the medians of mask time and forward time
  per step;
- with Ollama running and `qwen3:0.6b` or `qwen3:1.7b` installed, the same cards sent to
  that model with and without a JSON schema in Ollama's `format` field, `S` seeds each:
  valid, shaped and right, with Ollama's version and the model's digest. The page says
  this is measured from the outside and says nothing about how Ollama does it.

The idea: the grammar decides what can be written and the model only chooses among it,
so a forced reply is always valid and can still be wrong; the share of probability on
allowed tokens shows how far the model was pushed. **(design review, 28 December 2026)**
That is the right point for a model trained on prose, and the step-through makes it from
the logits: "what it wanted" (its five likeliest tokens overall, with their share) beside
"what it was allowed" at every step. Two things the step-through must say where they
happen: with a character tokeniser the fixed text (`{"name":"`) is one allowed token per
step, marked "forced"; with BPE several tokens can be allowed even there (`{`, `{"`,
`{"n` if the vocabulary has them), so the grammar fixes the text but not how it is cut
into tokens.

## One worked example, end to end

A Small run (4 layers, 4 heads, width 128, context 128) on the person's text with a
character tokeniser of, say, 80 tokens. Section 2 at `P` = 64: the cached first step
computes 64 positions and the second 1; uncached, 64 and 65. Section 4: 4 layers × `k` and
`v` of `(1, 4, T, 32)` float32; per token `2 × 4 × 128 × 4` = 4,096 bytes; at the full
128 positions 524,288 bytes (both figures came out of the design-time probe below, on a
randomly initialised Small model, and match the formula). Section 5: change position 10;
layer 0's key heatmap has one changed column, layers 1 to 3 have every column from 10 on.
Section 9: if the text never contained `{`, the character tokeniser has no such token and
the section stops at the check, which is itself the answer for that model; with a BPE
tokeniser every byte exists, so the forced replies run and the free ones are almost
certainly not JSON **(expected, not verified)**.

## Every figure, and exactly how it is measured

All timings are taken in the child process (`inference/worker.py`) with
`time.perf_counter_ns()`. On MPS, `torch.mps.synchronize()` is called before each clock
reading, so a time covers the work and not only its queuing. Each step records
`forward_ms` (from just before the model call to logits copied to the CPU as float32) and
`pick_ms` (settings and the draw, and in section 9 the mask), separately, unlike Explore's
`ms`. Every raw repetition is kept in the record; medians and ranges are computed by the
page from the rows (and by a server function the tests use). Each job first runs one
warm-up repetition of each way, kept and marked, then the `R` repetitions the medians use
(decision 6). With fewer than 3 repetitions (a job stopped early) a chart shows the dots,
not a band, and says so.

| Figure | Section | How | Too few values |
| --- | --- | --- | --- |
| First- and second-step time against `P` | 2 | Greedy; `forward_ms` of step 0 and step 1, cache on (`model(idx, cache=cache)`) and off (`model(window)`), the same prompt window for both; `P` as listed | A `P` the model's context does not allow is left out and named |
| Positions computed | 2, 3, 5, 6 | Counted by the lesson's loop from the shapes it sends (`idx.shape[1]` per row); checked against `GenStep.computed_positions` by a test | — |
| Forward time against position | 3 | Each step's `forward_ms`, `R = 5` kept repetitions; median and min–max per position | `N` < 2: "one step only" |
| Same tokens | 3, 6 | Token ids compared one for one; the first position where they part | — |
| Worst gap | 3, 5, 6 | Max over steps and vocabulary of `abs(logits_a − logits_b)` in float32, for the same token sequence (the uncached run is fed the cached run's tokens, so the gap is per position even after a near tie flips a draw); shown with the largest absolute logit at that step | Tokens parted: the gap is shown up to the parting step and the page says so |
| Cache bytes | 4 | `sum(k.numel() * k.element_size() + v.numel() * v.element_size())` over the cache list, after every step | — |
| Bytes per token | 4 | Total bytes over positions held; beside `2 × n_layer × n_embd × 4` (`kinds/memory.py`); a test holds them equal for every preset | — |
| Weights' bytes | 4 | `sum(p.numel() * p.element_size() for p in model.parameters())` (tied weights counted once, as `parameters()` does) | — |
| Key and value change heatmaps | 5 | For each layer and position `< P`: `max abs(k_changed − k_original)` over heads and head width, from (b)'s full cache against (a)'s | Positions before `p` are expected to be exactly 0 **(not verified: a prefill of a different length may round differently)**; the page shows what was measured. Phase 1 asserts exactly 0 on the CPU, random Tiny and Small (both prefills have length `P`) |
| Reuse against rebuild | 5 | `forward_ms` of (b) and (c)'s first step, `R = 5`; positions `P` and `P − p` | `p` = 0: nothing to reuse, said |
| Tokens a second in total | 6 | `B × N` new tokens over the wall time from the first forward call to the last token of the last reply, per mode | `B` = 1: both modes are the same work, said |
| Time to first token per reply | 6 | One after another: from the mode's start to that reply's first token (so it includes the replies before it); together: from the start to the batched prefill's end | — |
| Per-step wait | 6 | Together only: each decode step's `forward_ms + pick_ms` | — |
| Padding shares | 6 | Prefill: pad positions over `B × max(P_i)`; decode: masked key slots over all key slots summed over steps; uneven endings: row-steps after a row's `N_i` over all row-steps | Equal lengths: 0, shown as 0 |
| Tokens left, top probability, entropy, mass cut | 7 | From the full logits: settings applied by `inference/sampling_lab.py` (top-k, then temperature, then top-p); "tokens left" is the count the cuts kept, not the count with `p > 0` (at a low temperature a kept token's probability can round to 0) **(design review, 28 December 2026)**; entropy `−Σ p ln p` over tokens with `p > 0`; mass cut is the probability (after temperature) of the tokens removed, before renormalising. `top_p` with `p ≥ 1` keeps every token without consulting the running total (a float32 running total can end a hair below 1). The browser computes in float64 from the float32 logits the route sends; the fixture's reference values are computed by the server in float64 from the same logits, so the drift test compares cut sets exactly and probabilities within 1e-12, with one tie case on the documented tie order. Section 8's draws use the server's float32 arithmetic, which the page says once | Greedy: one token left, entropy 0, said |
| Distinct replies, distinct-2 | 8 | Over the `S` replies' token ids (prompt excluded): distinct sequences; distinct bigrams over `S × (N − 1)` | `S` < 2: not shown |
| Repeated 4-gram share | 8 | Per reply: 4-grams (of token ids) equal to one starting earlier in the same reply, over `N − 3`; median and range over replies. Tokens, not words: the page says the number depends on the tokeniser | `N` < 8: not shown |
| Mean surprise | 8 | Per token, `−log2 p` under `softmax(logits)` at temperature 1 with no cuts (the model's own probability), averaged over the reply; median over replies | — |
| First difference | 8 | The smallest step at which any two replies' tokens differ | All identical: "never (greedy ignores the seed)" or "never" |
| Allowed set size, allowed share | 9 | Each step: count of allowed ids; `sum(softmax(logits)[allowed])` at temperature 1 | — |
| Wanted against allowed | 9 | The five highest `softmax(logits)` ids overall, and the five highest among allowed after the mask and settings | Fewer than five allowed: all of them |
| Valid, shaped, right | 9 | Free: leading spaces, tabs and line breaks removed, then `json.JSONDecoder().raw_decode(reply)` from the first remaining character, and **valid only if the value decoded is an object** (a `dict`): `raw_decode` alone would count a prose reply beginning "3 apples" as the valid JSON number 3 **(design review, 28 December 2026)**. A valid object followed by more text counts, so the model is not marked down for writing on, and the page says so. Forced: `json.loads` of the whole reply. Shaped: a separate checker of keys and types, not the grammar code. Right: values equal the card's (text exactly, numbers as integers). Each count is shown "k of S" through the evaluation lesson's shared `PassRate` with `repeats` = `seeds` (one prompt set, `S` seeds) once that component is on `main`; until then as plain counts, with no interval | Own prompt: "right" is "not checked" |
| Cut off | 9 | Forced replies whose machine had not reached a complete state at `N` tokens | — |
| Mask time | 9 | `pick_ms` minus the settings and draw, measured separately around the allowed-set computation | — |
| Ollama validity | 9 | `message.content` of each reply through the same checkers; Ollama's `eval_count` and durations kept as reported; version from `/api/version` and digest from `/api/tags` as `AgentOllama` reads them | Ollama not running, or neither Qwen3 tag installed: the row is absent and the page says why |
| Load and overlap | all jobs | `edge.host.load_average()` before and after each repetition; `os.cpu_count()`; the overlap flags the edge bench records (training, knowledge-base lab, Model tree, edge bench), seen at any point of the job | — |

### Design-time probe (not evidence; not shown on the page)

Run once while designing, 28 December 2026, on this Mac in the server's own environment
(PyTorch 2.15.0, offline), on **randomly initialised** Small and Medium models with a
vocabulary of 100, one thread, with the load average at about 85 (the machine was shared
with other agents). Script kept only in the session's scratch folder.

- Cached against uncached logits over a full context: worst gap 7.2e-7 (Small) and 1.5e-6
  (Medium); every position's highest-scoring token the same.
- Cache bytes after 128 positions on Small: 524,288 (4 layers, `k` shape `(1, 4, 128, 32)`);
  after 256 on Medium: 3,538,944. Both equal `2 × n_layer × n_embd × 4 × T`.
- Medium, one reply from 8 to 256 positions: cached steps about 1.1 to 1.3 ms, uncached
  steps from 2.7 ms to 21 ms; totals 0.39 s and 2.8 s.
- A right-padded batch of prompts of lengths 5, 9 and half the context through the
  unchanged `GPT.forward`: each prompt's last-position logits within 3e-7 of the same
  prompt alone (the causal mask keeps pads after a prompt from reaching it; this does not
  carry over to decode steps, which is why `batched.py` needs a mask).
- Batched decode with the cache, tokens a second: Small 775 / 5,900 / 5,238 for `B` 1 / 4 /
  16; Medium 833 / 1,111 / 3,049. `B` = 4 on Small taking less time per step than `B` = 1
  is not believable as a property of batching; it is what a load average of 85 does to
  single measurements, and it is why the lesson repeats, interleaves and records load.

## Visualisations (each driven by a record, never decorative)

| What | Section | Component | Data | Twin |
| --- | --- | --- | --- | --- |
| One token's journey, two ways | 1 | The shared `ProcessFlow` of the flow diagrams design (decision 7, design review, 28 December 2026), two side by side, with the lesson's own step control | Section 3's record: positions and keys as counts, shapes in each box's detail, `forward_ms` of the chosen step as the flow's total | `ProcessFlowTable` |
| First and second step against `P` | 2 | `LineChart` with a range band | Section 2's rows | `TableScroll` table: `P`, four medians, four ranges, positions |
| Forward time against position | 3 | `LineChart`, two series | Section 3's rows | Table by position |
| Cache bytes against position | 4 | `LineChart` with a reference line for the weights' bytes | Section 4 | Per-layer table plus a by-position table |
| Key and value change | 5 | `Heatmap` (layers × positions, heat scale) with the changed position marked | Section 5 | Table of layers × positions, non-zero cells in words ("layer 0: only position 10") |
| Batching | 6 | Three `LineChart`s; `BarList` for padding shares | Section 6 | One table per chart |
| Distribution three ways | 7 | `BarList` per column; `LineChart` of cumulative probability with markers | Full logits from the route, settings in the browser | Table of the 30 tokens with model and adjusted probabilities |
| Many seeds | 8 | `BarList` per measure across settings | Section 8 | Table of settings × measures; table of replies |
| One constrained step | 9 | `ProcessFlow` (forward pass → machine state → allowed set → mask the logits → settings → draw, and a `back` edge "feed the token to the machine" with `times` = tokens written) with the chosen step's numbers; `TokenStrip` of the forced reply | Section 9 step rows | `ProcessFlowTable`; table of steps |

Every chart carries a `VisualReading` (what, how to read, source, limits), as Chat's
measurements do.

## Models and data

- **The person's saved GPT steps**, opened with `kinds/gpt_kind.py load_verified_gpt` (the
  parent reads the file and sends bytes; the child never opens the data folder).
- **The run's held-back text**, through `edge/quality.py open_held_back`, for prompts.
- **`qwen3:0.6b` and `qwen3:1.7b` through Ollama**, only in section 9's black-box row, only
  if installed (listed on this Mac by the edge design on 26 December 2026; not run here).
- **No download.** Nothing new is needed: PyTorch, NumPy and the standard library's `json`.
- **A machine with none of them:** no saved GPT step gives the empty state in section 0;
  no Ollama gives section 9 without its Ollama row and a sentence saying so; no MPS removes
  that device from the picker with the reason. Server tests build small random GPTs in the
  test itself, so they need no model files; the Ollama tests use the agents lab's fake
  Ollama in process; tests of MPS timing skip with a stated reason
  (`server/tests/prerequisites.py`) when MPS is absent, as on GitHub's Linux runner.

## Server (new package `server/modellab/inference/`)

A teaching package: added to `TEACHING_PACKAGES` and `TEACHING_CODE` in
`server/tests/test_docs.py`, so every public function needs a docstring and no black box
may be imported. Nothing source-locked is edited: no file of this package or of those it
calls is named in any `runtime/*/source-hashes.json` (checked for `model/gpt.py`,
`model/sampling.py`, `kinds/gpt_kind.py`, `edge/*`, `agents/ollama_tools.py`; the phase 1
builder checks again).

| Module | What it holds |
| --- | --- |
| `cache_lab.py` | The measured loop: one reply with or without the cache, by calling `GPT.forward` exactly as `sampling._next_logits` does, with `forward_ms`/`pick_ms`, positions, cache bytes per step and logits kept for the worst gap; first and second step against `P`; the changed-prompt runs (a), (b), (c) and the key and value differences. `sampling.adjust` and `sampling.sample` are called, so one row with top-p 1 is the same draw as `sampling.generate` (test: same token ids for the same seed on the CPU) |
| `batched.py` | `batched_forward(model, idx, positions, key_mask, cache)`: embeddings with per-row positions, then for each block the model's own `ln_1`, `attn.qkv`, the scores, the causal mask **and** the key mask, softmax, `attn.proj`, `ln_2`, `mlp`, the residual adds, then the final norm and head. Each position may always attend to itself, so no row of scores is all minus infinity (a pad query's row would otherwise be NaN, and NaN values at pad positions would reach real rows through `0 × NaN`). Left padding: row `i`'s real tokens start at column `pad_i` with position 0. **(design review, 28 December 2026)** It calls `gpt.attention_scores`, `gpt.causal_mask`, `model.unembed` and each block's own `ln_1`, `attn.qkv`, `attn.proj`, `ln_2` and `mlp` (so `use_layer_norm` and `use_mlp` off work by themselves, and `use_residual` is one `if`, as in `Block.forward`); what it writes again is about 25 lines: the head split, the key mask, softmax and mix, and the loop. It accepts every switch combination with the causal mask on; a model without it is refused by name. Drift guards, each a test: (1) `torch.equal` with `GPT.forward` for unpadded batches at `B` = 1 and 3, with and without the cache, on every preset and with each switch off in turn (the reviewer's 30-line sketch of this forward gave `torch.equal` True on random Tiny and Small, CPU, one thread); (2) ragged rows within 1e-5 of each prompt alone at every step (the sketch: at most 4.5e-7, no NaN, with lengths 5, 12 and 20); (3) `dataclasses.fields(GPTConfig)` equal to the set of names `batched.py` declares it handles, so a new switch in `gpt.py` fails the test until `batched.py` handles or refuses it; (4) `Edits` and `Capture` are not accepted (the lesson needs neither). A source-hash check of `gpt.py` is not added: (1) and (3) fail on any change that matters and on none that does not |
| `sampling_lab.py` | `top_p(probs, p)`: sort by probability (ties by logit then id, as `sampling.candidates` orders them), keep through the first token at which the running total reaches `p`, zero the rest, divide by the kept total; `apply(logits, temperature, top_k, top_p)`: `sampling.adjust` then `top_p`; the seed sweep and its measures |
| `json_grammar.py` | A JSON recogniser as an explicit pushdown machine: a state and a stack, `feed(state, character) -> state or DEAD`, `complete(state)`, `shortest_completion(state)` (the characters that would close it). Shape mode: keys fixed in order, values text (printable ASCII without `"` or `\`, at most 40 characters), whole number (optional `-`, no leading zero, at most 9 digits) or `true`/`false`; no whitespace. "Any object" mode: objects, arrays, text, numbers, `true`/`false`/`null`, depth at most 4, one optional space after `:` and `,`. Bounded so every reply can finish |
| `constrained.py` | The allowed set (each token's text fed through the machine from the current state, along a trie of the vocabulary's texts so shared beginnings are fed once); the mask (`-inf` for every id not allowed, added to the logits); the budget rule; the feasibility check; the free and forced loops; the separate shape and value checkers. BPE tokens are fed as their bytes (UTF-8 JSON restricted to ASCII, so any byte of 128 or more is refused); character and word tokens as their text (`WordTokeniser.decode` joins pieces with nothing between, checked in review, so a reply's text is its tokens' texts in order); the unknown token never. **Budget rule and feasibility, in tokens (design review, 28 December 2026).** The draft counted the shortest completion in characters and allowed "tokens that shorten it"; that is unsound for word tokenisers (a key such as `name` may only be writable as one whole piece, or not at all) and loose for BPE (one token can close several characters). Instead: the machine's states are finite because of its bounds (text ≤ 40 characters, ≤ 9 digits, depth ≤ 4; the text's characters are not part of the state, only its length), so `distance(state)` = the fewest tokens from that state to a complete one, found by a breadth-first search backwards over the reachable states, whose edges are the allowed sets. **Feasibility**: `distance(start) ≤ N`; if infinite, the page names what is missing (the first character of the shortest character completion that no token can begin from that state, for example "no token begins with `{`"), and if finite but above `N`, it says the reply needs at least `distance(start)` tokens. **Budget**: at a step with `s` steps left, token `t` is allowed only if `1 + distance(next(state, t)) ≤ s`. By induction the allowed set is never empty and no forced reply is cut off; a test holds that on every tokeniser kind. If the set is ever empty anyway (a bug), the job fails naming the state; it never applies softmax to a row of minus infinity. Allowed sets are remembered per state for the job (what grammar libraries do ahead of time **(not checked)**), and the mask time is recorded both for a state's first visit and for a remembered one. Forced generation **stops when the top-level object closes** (no token is allowed after it), so a forced reply may be shorter than `N`; a free reply runs to `N`. The card prompt is encoded by the run's tokeniser; any of its characters the vocabulary lacks becomes the unknown token, and the page shows those positions |
| `cards.py` | The record cards: fixed lists of names and counts, a seed, the prompt template |
| `ollama_json.py` | Section 9's black-box row through `agents/ollama_tools.py AgentOllama.chat` (`stream: false`, `think: false`, `options.seed`, `options.temperature`, `num_predict`, and `format` set to the shape's JSON schema or left out) |
| `protocol.py`, `worker.py`, `host.py` | The child: one job per process, as the edge bench's (`child_exchange.exchange`, ready byte, `STARTUP_SECONDS` 120 as `edge/host.py`, the process group killed on every path), threads set by `edge.host.environment(threads)`, MPS when chosen |
| `service.py` | One job at a time (`app.state.inference`), refusing while an edge bench runs or a Model tree grows, and those two refuse while it runs (their `excluded` lambdas in `app.py` gain this service), through the edge's shared admission lock; overlap flags recorded as the edge bench records them; it does not take the lab's model slot (`training/auxiliary.py`), for the edge service's stated reason |
| `store.py` | Records: `data/inference/<id>/record.json`, version 1, written through a `.making-<id>` staging folder and published whole, as `edge/store.py` does |
| `routes.py` | Below |

**Routes** (all local; the private-run consent of `PrivateModelConsent` applies as on Chat
and Explore, `confirm_private`):

- `GET /api/inference/setup`: GPT steps available, devices, whether Ollama is reachable
  and which Qwen3 tags it lists (only when the person opens section 9 and presses
  **Look for Ollama**; nothing is sent to Ollama before that).
- `POST /api/inference/distribution` `{run_id, step, text, confirm_private?}`: one forward
  pass in the server on the CPU, through the adapter registry Explore uses; returns the
  prompt's tokens, the last position's logits (float32, `V` values) and the vocabulary's
  token texts. Synchronous, bounded by `block_size` and the vocabulary limit.
- `POST /api/inference/jobs` `{section, run_id, step, device, settings}` → `{job_id}`;
  `GET /api/inference/jobs/{id}` (progress: repetition, step, phase); `POST
  /api/inference/jobs/{id}/stop`.
- `GET /api/inference/records?run_id=&step=`, `GET /api/inference/records/{id}`.

**Record contents** (`section`, run, step, device, threads, PyTorch version, platform, the
settings, the prompt's ids, load average rows, overlap flags, started and finished times,
and the section's raw rows). **Limits**: at most 40 records and 64 MiB of them, at most 4
MiB a record (section 3 at Medium, full context, both ways, `R = 5` and a warm-up, times
alone are a few thousand numbers; logits are not kept, only the worst gap per step; the
phase 1 builder measures the largest record and sets the limit at twice it, with the
measurement in the code's comment). A new record past a limit is refused with the oldest
named, not deleted silently.

**Deletion**: kind `inference-record` in `deletion_kinds.py`, a Storage row "Inside a reply
measurements", deleting a run's steps lists its records too. **Stop**: the job's child is
killed, the staging folder removed, nothing kept. **Restart**: a `.making-` folder left by
a stopped lab is listed as unfinished in Storage, as the edge bench's are; no job resumes.
**Time limits**: each job kind has a work limit counted from the ready byte. Until phases 1
to 3 measure the worst case of their sections on the owner's Mac in process (Medium, full
context, the largest settings) with its load, the design fixes no number; the phase 4
builder measures them again in the child and sets each limit
at three times the worst measured, records the measurement and load beside the constant,
and the page states the limit before Measure. Section 6 at `B` = 16 on Medium with uneven
lengths and section 8 at 32 seeds × 4 settings are expected to be the longest **(not
measured)**.

## Web (`web/src/features/inference/`)

- `InsideAReplyScreen.tsx` and one component per section; `inferenceApi.ts`;
  `samplingMath.ts` (temperature, top-k, top-p, entropy, mass cut) with
  `samplingMath.test.ts` against `inferenceFixture.json`.
- **Fixture made by the server code**: `server/tests/test_inference_fixture.py` runs the
  real routes and jobs on a small random GPT in the test (and the agents lab's fake
  Ollama), writes `web/src/features/inference/inferenceFixture.json` with
  `MODELLAB_WRITE_INFERENCE_FIXTURE=1`, and otherwise makes it again and compares shapes,
  counts and the sampling arithmetic exactly (the gateway fixture's pattern). Times in it
  are from the machine that made it and no claim is made from them.
- **No new shared component (design review, 28 December 2026).** The draft's own
  `FlowDiagram` is dropped; both diagrams use `web/src/components/processFlow/`
  (`ProcessFlow`, `ProcessFlowTable`, `FlowRecord`), which the flow diagrams design owns
  and builds in its phase 1. This lesson writes two adapters, `journeyFlow.ts` and
  `constrainedStepFlow.ts`, each tested against `inferenceFixture.json`. What it needs from
  that component, all within its stated shape unless marked: (1) two flows side by side
  in one section, each with its own `source` (as that design's MCP pair, its phase 4; two
  instances suffice, no new prop); (2) counts as figures (`unit: "count"`, labels
  "positions computed", "keys attended to", "tokens allowed"); (3) **a share unit**: the
  constrained step's "share of the model's probability on allowed tokens" is a number
  from 0 to 1, and `Figure.unit` has no such unit, so the flow design is asked to add
  `"share"` (shown as a percentage); until it does, the share goes in the box's
  `detail()`, not on the box; (4) a `back` edge with `times`, for the constrained loop;
  (5) re-rendering the same nodes with other figures when the person changes step, which
  that design's memoised layout (keyed on ids and edges only) already allows. Its arrow
  keys move between boxes, so this lesson's step control is a separate control, not the
  diagram's keys. Ordering: the flow design's phase 1 must be on `main` before this
  lesson's screen phase.
- **Intervals.** Timings are medians and min-to-max ranges over at most five kept
  repetitions; no interval is computed for them (five repetitions on a shared machine are
  neither many nor independent, and the evaluation design's intervals are for pass rates).
  Section 9's "k of S" counts use that design's `PassRate` (`repeats: "seeds"`), owned by
  the evaluation design.
- **Controls registry**: `web/src/content/controls/inference.ts` and
  `registry/inference.json`, every control with its source line, as the other screens.
- **Glossary**: the terms above. **Map cards**: `kv-cache`, `prompt-caching`,
  `batched-serving` (to partial), `latency`, new `constrained-decoding`.
- **Guide**: `docs/concepts/inference-internals.md` with "See it" and "Read it" (excerpt
  markers in the new modules: `batched_forward`, `top_p`, `json_machine`, `allowed_set`,
  `mask`), listed in the concepts index; `kv-cache.md` and `sampling.md` link to it.
- **States**: each section has loading (the job's progress in words), empty (no record
  yet: what Measure will do and how long its limit is), error (`ErrorState` with retry),
  stale (a record for other settings, marked as Explore's race marks one), and refused
  (another job, a bench or a tree is running: named). Keyboard: every control, the flow
  diagram's steps, the heatmap's cells (as `Heatmap` already does), the token picker.
  390 px: sections stack, charts take the width, tables scroll in `TableScroll`, three
  distribution columns become tabs.

## Limits and failure modes

- **A busy machine.** Every record shows its load average before and after each
  repetition beside `os.cpu_count()`, and the overlap flags. Above a load of one per
  hardware thread the page says, in words, that other processes were waiting for the
  processor during the measurement, so differences smaller than the range band cannot be
  read as real. Repetitions are interleaved so both ways share any drift.
  **(design review, 28 December 2026)** What a job does when the machine is too busy: it
  never refuses on load (the owner's Mac is shared with other agents most of the day, and
  a lesson that refuses would never run). Before Measure, the page shows the current
  1-minute load beside `os.cpu_count()` and, above one per hardware thread, says the
  result will be noisy. Every comparison on the page is worded by the overlap rule of
  section 2 (ranges overlap: "no difference this machine could measure"), so a busy
  machine produces a weaker sentence, not a false one. Load only adds time, so the page
  shows the minimum beside the median. Phase 7's real runs, which the guide quotes, are
  taken only when the 1-minute load at every repetition's start and end is below half
  the hardware threads; a phase 7 builder who cannot get that within the run records the
  measurements with their load, quotes no ratio whose ranges overlap, and says in the
  ledger which figures are still to be taken quietly.
- **Context.** Sections 2, 3, 5 and 6 keep `P + N ≤ block_size`; past it the cache is
  dropped by design (`_next_logits`), shown in Explore.
- **No causal mask**: sections 1 to 6 refused, with the model's own reason.
- **MPS**: timings need `torch.mps.synchronize()`; worst gaps on MPS are shown as measured
  and never asserted; MPS tests skip without it.
- **Vocabulary**: section 7 sends `V` logits and texts (bounded by the GPT's vocabulary
  limit); section 9's allowed set costs about `V ×` token length machine steps a step
  before the trie's sharing **(the mask time is measured, not estimated)**.
- **A tokeniser that cannot write JSON**: the feasibility check stops section 9 with the
  missing characters. A word tokeniser may lack punctuation pieces **(not verified)**.
- **Free replies that never stop**: lab GPTs have no end token, so a free reply runs to
  `N`; validity is judged on its first complete JSON value, said on the page.
- **Ollama**: absent, not local-only (`MODELLAB_OLLAMA_LOCAL_ONLY`), a tag missing, a model
  changed during the job (digest checked before and after, as the agents lab does): each
  is a named refusal; nothing is retried silently.

## Outside claims (to be read and quoted with a date in phase 7; none on the page before)

- What `os.getloadavg` reports (Python's documentation; macOS `getloadavg(3)`).
- What Ollama's `prompt_eval_cached_count` counts (prompt tokens whose keys and values it
  reused from an earlier request with the same beginning) **(not checked; design review,
  28 December 2026)**: section 5 links to it only after this is read and quoted.
- Ollama's `format` field accepting `"json"` or a JSON schema (the glossary already cites
  <https://docs.ollama.com/capabilities/structured-outputs>; to be read again).
- The order in which common libraries apply temperature, top-k and top-p (Hugging Face
  `transformers` generation documentation), only to say "the lab's order is X; library Y
  documents Z", if at all.
- The nucleus sampling paper (Holtzman et al., "The curious case of neural text
  degeneration") for the name and definition of top-p.
- That production servers page or preallocate their caches and batch continuously (vLLM's
  documentation, already cited by the Map's `batched-serving` card).

## Deliberately left out

- **Top-p in Chat, Explore and the Microscope**: it would touch the limits registry, every
  route's settings, recorded receipts and their tests, for a setting this page teaches
  fully on its own (decision 3).
- **Logits from Ollama**: not part of the API as the lab uses it; guessing would break the
  rule that the page says only what was measured.
- **A preallocated cache** to measure what `torch.cat` reallocation costs: interesting, but
  a second cache implementation to keep correct; named as a question in the guide.
- **Repetition penalties**: not in the lab's sampler and not asked for.
- **Training a model on JSON** so the free replies have a chance: decision 5 keeps it out
  of the first build.

## Decisions taken, for the owner to overrule

1. **Where the page lives.** (a) A new page `/inference`, "Inside a reply", in a "Going
   deeper" group of the navigation with the other `lab-asr` lessons; (b) a tab of Explore;
   (c) part of the edge lesson. **Taken: (a).** Explore is already long and works on one
   request at a time in the server; the edge lesson is the outside view, and the owner
   asked for this as its own lesson. The group's name is for the coordinator of `lab-asr`
   to settle with the other four designs.
   **Review's recommendation for all five, for the owner (design review, 28 December
   2026).** The five designs placed themselves three ways: evaluation and distillation in
   "Build with models", intervening in "Look closer", agent safety as `/agents/safety`
   inside the Agents lab, and this one in a new "Going deeper" group. `web/src/app/nav.ts`
   groups screens by what the person is doing (Make a model, Look closer, Build with
   models), not by when a lesson was written, so a "Going deeper" group would put a page
   about the person's own GPT's cache beside an Ollama agent's guards. Recommended: **no
   new group**; each lesson goes where its subject is: this page and intervening in
   **"Look closer"** (both open up the person's own GPT, beside the Model microscope and
   the Model tree), evaluation and distillation in **"Build with models"** (both work
   with Ollama models, beside the Agents lab and `/edge`), and agent safety as a part of
   the Agents lab, as its design says. "Going deeper" stays the epic's name and becomes a
   short list on the Learning path linking the five. If the owner prefers one group, all
   five go in it, including agent safety as a top-level item, so that the choice is
   consistent either way. Routes do not change between the two options.
2. **Batched generation: the model file or the lesson's own forward.** (a) Add a padding
   mask and per-row positions to `GPT.forward`; (b) `inference/batched.py` calling the
   model's own modules, held equal to `GPT.forward` by tests. **Taken: (b).** `gpt.py` is
   the file every screen and every excerpt reads; a change there reaches Explore, Chat, the
   Microscope, training and the edge bench, while a mismatch in (b) fails one test file.
   The cost is a second forward pass to keep in step, which the equality tests guard.
   **Review (28 December 2026): agreed, (b).** Checked: `GPT.forward` is called by
   training, Explore, Chat, the Microscope, the Model tree, LoRA, Tiny, the edge bench and
   others; its excerpts `embeddings`, `attention`, `block`, `mlp` and `unembed` are read on
   screens and in guides; its hash is still the one the local GPT-2 acceptances'
   snapshots list (not a lock). An optional mask and position argument would leave those
   callers' numbers unchanged but lengthen the excerpts every learner reads first for an
   idea only this page uses. (b) duplicates about 25 lines, reuses the rest of the model's
   own functions and modules, and is held to `GPT.forward` bit for bit on unpadded batches
   and by the `GPTConfig` field test, which together fail on any change to `gpt.py` that
   matters (see `batched.py`). If a second lesson ever needs a padded batch, move the mask
   into `gpt.py` then, as its own ticket.
3. **Top-p only in this lesson.** (a) Here only; (b) in `sampling.adjust` and every screen.
   **Taken: (a)**, for the reasons under "Deliberately left out". If the owner wants (b), it
   is a ticket of its own after this lesson.
4. **Devices.** CPU at 1 and 4 threads (as the edge bench) and MPS where present. **Taken.**
   One thread shows the work without parallelism; four is what a small server might give
   one model; MPS is what this Mac offers.
5. **The JSON model.** (a) The person's GPT token by token and Qwen3 through Ollama's
   `format` as a black box; (b) also train a Tiny GPT on JSON record cards so the free
   replies are sometimes valid; (c) the person's GPT only. **Taken: (a)**, with (b) as a
   later ticket if the owner wants it. The person's own model, which has probably never
   seen JSON, makes the "valid and wrong" point most plainly; Qwen3 shows a model that
   knows JSON, from the outside.
6. **Warm-up.** The first repetition of each job is kept and marked but left out of
   medians. **Taken**, because the first forward pass in a new process includes one-off
   work (allocations, kernel choice) **(not verified how much; the record will show it)**.
7. **The flow diagrams.** **Settled in review (28 December 2026): the shared
   `ProcessFlow` of the flow diagrams design (`2026-12-28-flow-diagrams-design.md`, written the same day in a sibling worktree)**, which
   owns the component; this design adds no component of its own and asks that design for
   one thing, a `"share"` figure unit (see "Web"). The draft's options were a new shared
   `FlowDiagram` or a copy of Explore's `LoopDiagram`.
8. **Greedy for batching.** Section 6 writes greedily so "together" and "alone" can be
   compared token for token without one seed stream per row. **Taken.**

## Phases (each one builder and one reviewer)

1. **The cache, measured (server core, in process).** `cache_lab.py`; first and second step
   against `P`; one reply both ways with `forward_ms`/`pick_ms`, positions, bytes and the
   worst gap; the changed prompt (a), (b), (c) and its differences. Tests on random Tiny and
   Small GPTs built in the test: tokens equal to `sampling.generate` for the same seed;
   bytes equal the `kinds/memory.py` formula for every preset; positions as counted by
   `GenStep`; keys and values before `p`, and layer 0's after `p`, `torch.equal` on the CPU,
   and deeper layers' above 1e-6 at every position from `p` (design review: measured exact
   on random Tiny, Small and Medium); (c)'s first-token logits within 1e-5 of (b)'s on
   the CPU (the bound justified in the test by the probe's 1.5e-6); the worked-out
   multiply-adds of section 2 against a hand count for Tiny; the overlap rule and the
   straight-line fit on hand-made rows; the package in `test_docs.py`'s teaching lists.
   Measures each section's worst case on the owner's Mac for the time limits. No routes.
   Each test of phase 1 fails if the code it names is wrong: in particular the tokens test
   compares with `sampling.generate` at a temperature above 0 with a seed, not only greedy
   (greedy agrees even if the draw were called wrongly) **(design review, 28 December
   2026)**.

   **As built (28 December 2026).** `server/modellab/inference/cache_lab.py`, tests in
   `server/tests/test_inference_cache_lab.py`; `inference` added to `TEACHING_PACKAGES` and
   `TEACHING_CODE`. `gpt.py` and `sampling.py` are unchanged. What phase 4 builds on:
   - `run_reply(model, ids, max_new_tokens, temperature, top_k, seed, use_cache, feed)` is
     the measured loop: per step `forward_ms` (from just before the model call to the
     last position's logits on the CPU as float32, MPS synchronised before each clock
     reading), `pick_ms` (`sampling.adjust` and `sampling.sample`), positions computed and
     reused, `cache_bytes` after the step, the step's worked-out `multiply_adds`, and
     `drawn` beside `token`: with `feed` the step draws its own token from the same
     random numbers but appends the fed one, which is how the uncached run follows the
     cached run's tokens and still says whether it would have drawn the same. It refuses
     `P + N > block_size` and, with the cache, a model without the causal mask (the
     model's own words). Logits are kept in memory for comparisons, never in a result.
   - `first_and_second` (section 2), `reply_both_ways` (sections 3 and 4: `same` with
     `tokens_equal`, `parted_at`, `worst_gap` and `gap_by_step`; `cache` with the per-layer
     table, bytes measured and by formula, full-context bytes and the weights' bytes) and
     `changed_prompt` (section 5: (a), (b) "rebuild", (c) "reuse", `difference` from (a)'s
     cache against (b)'s, `worst_gap` (b) against (c)) each return plain JSON-ready
     dicts: every raw repetition with `warmup` marked and `load_before`/`load_after`
     (`edge.host.load_average`, the only edge piece phase 1 needed), a `machine` entry
     (device, PyTorch threads, `os.cpu_count()`, version) and a summary computed by the
     pure functions. One warm-up of each way per job; in section 2, one at every length
     **(review, 28 December 2026)**: on MPS (random Medium, load about 50) the first
     kept repetition after the length changed was slower than the median of the rest in
     15 of 15 cached prefills over three passes in one process (1.1 to 5.4 times), so
     not a first-time-for-this-shape cost; on the CPU no such pattern showed. One slow
     repetition widens the range the verdict reads.
   - Pure functions, each tested against hand-worked values: `median`, `spread`,
     `overlap_verdict` (ranges overlap, touching included: "no difference this machine
     could measure"; otherwise the ratio of the medians, uncached over cached),
     `straight_line` (least squares; None without two lengths), `multiply_adds` (split
     into linear, attention, head; also checked against forward hooks on every
     `nn.Linear`, with the MLP and without), `bytes_per_token_formula` (read from
     `kinds/memory.gpt_memory`, not copied), `cache_bytes`, `cache_table`,
     `weights_bytes`, `worst_gap`, `parted_at`, `prompt_lengths`, `cache_difference`,
     `keep_first`.
   - Tests ask for a random model whose token table is drawn with standard deviation
     0.05 (as `test_sampling.py`'s "opinionated" model), so a random model's draws
     depend on the context: at 0.5 the logits were so peaked that two seeds wrote the
     same reply and the sampled-settings comparison could not have caught a wrong draw;
     a test now holds that two seeds part. Tokens equal `sampling.generate`'s for greedy,
     temperature 0.9, and temperature 1.3 with top-k 5, cached and not. The 1e-5 bound
     on the worst gap stands (measured below: at most 1.5e-6 on Medium). **(review, 28
     December 2026)** With the tests' token table (standard deviation 0.05, largest
     logits 3 to 5.5), section 3 at `P` = 8 to the full context, vocabulary 100: worst
     gap 1.2e-6 Tiny, 1.9e-6 Small, 3.8e-6 Medium on the CPU at one thread and at four,
     and 1.2e-6, 2.4e-6, 3.8e-6 on MPS; tokens equal throughout. The gap grows with the
     logits' size, so a trained run's may be larger; the page shows it as measured. Keys
     and values before `p`, and layer 0's after it, were `torch.equal` on all three
     presets on the CPU at one and four threads and on MPS (asserted on the CPU only).
   - **Measured worst cases, in process, random weights, vocabulary 100, `R` = 5 and a
     warm-up, on the owner's Mac (Mac14,5, 12 hardware threads, PyTorch 2.15.0), 28
     December 2026, 1-minute load average 36 to 42 at one thread and 36 to 50 at four (other agents' work).**
     Wall time of the whole section call, at one thread / four threads:

     | Section | Tiny | Small | Medium |
     | --- | --- | --- | --- |
     | 2, every `P` up to `block_size − 2` | 0.04 s / 0.33 s | 0.17 s / 1.32 s | 0.97 s / 3.56 s |
     | 3, `P` = `block_size − 64` (8 on Tiny), `N` to the context | 0.30 s / 2.52 s | 1.39 s / 16.7 s | 10.4 s / 46.5 s |
     | 3, `P` = 1, `N` = `block_size − 1` (the longest) | 0.32 s / 2.61 s | 2.38 s / 12.2 s | 20.3 s / 159 s |
     | 5, `P` = `block_size`, `p` = 1 | 0.01 s / 0.06 s | 0.07 s / 0.26 s | 0.32 s / 2.63 s |

     Four threads were slower than one on this loaded machine (threads waiting for a
     processor), which is why phase 4 must measure again in the child and keep the load
     beside every limit. Worst gaps, section 3 at `P` = 1 to the full context: Tiny
     3.0e-7, Small 7.2e-7, Medium 1.5e-6 (largest logits about 1); section 5's (b)
     against (c) at `p` = 1: 0.0 on all three. **Record size**: the largest result, section
     3 on Medium at `P` = 1 and `N` = 255, is 570,732 bytes at one thread and 572,625 at four as JSON (`json.dumps`, no
     indentation); section 2 on Medium 17,747; section 5 on Medium 61,427. So the store's
     limit of 4 MiB a record is about seven times the largest phase 1 record; phase 4
     sets it at twice the largest record of all sections once phases 2 and 3 have
     measured theirs. **No time limit is fixed in phase 1** (no job runs yet): phase 4
     measures these again in the child, under its load, and sets each limit at three
     times the worst, as above.
2. **Batching and sampling (server core).** `batched.py` (`torch.equal` with `GPT.forward`
   on unpadded batches at `B` = 1 and 3, cached and not, each switch off in turn; each
   padded row's logits equal to the same prompt alone within 1e-5 at every step; no NaN
   with a fully padded first column in every layer; the `GPTConfig` field test; a model
   without the causal mask refused by name) **(design review, 28 December 2026)**, the
   batch measures;
   `sampling_lab.py` (`top_p` edge cases: `p` = 1 keeps all, a tie at the cut, greedy; the
   sweep's measures on hand-made token lists); the distribution's arithmetic.

   **As built (28 December 2026).** `server/modellab/inference/batched.py` and
   `sampling_lab.py`, tests in `server/tests/test_inference_batched.py` and
   `test_inference_sampling_lab.py`. `gpt.py` and `sampling.py` are unchanged, and so is
   `inference/__init__.py` (left alone so phase 3's branch merges cleanly). What phase 4
   builds on:
   - `batched_forward(model, idx, positions, key_mask, cache=None)`: no `edits` or
     `capture` parameter (a test reads the signature). It calls the model's own
     `tok_emb`, `pos_emb`, `dropout`, each block's `ln_1`, `attn.qkv`, `attn.attn_dropout`,
     `attn.proj`, `dropout`, `ln_2` and `mlp`, `gpt.attention_scores`, `gpt.causal_mask`
     and `GPT.unembed`; it writes again the head split, the key mask (`key_mask` or the
     query's own column, so no row of scores is all minus infinity), softmax, the mix,
     the residual `if` and the cache update. `HANDLED_CONFIG` names every `GPTConfig`
     field and how it is handled; a model without the causal mask is refused with a
     message naming `use_causal_mask`. `left_pad(prompts, pad_id=0, width=None)` gives
     `idx`, `positions` (`c − pad_i`, pad columns 0), `key_mask` and `pads`.
   - Drift guards, each a test: `torch.equal` with `GPT.forward` (logits and caches, the
     prefill and three decode steps, and once without the cache) at `B` = 1 and 3 on
     Tiny, Small and Medium, by default and with each of `use_position`, `use_residual`,
     `use_layer_norm`, `use_mlp`, `tie_weights` off and with `dropout` 0.1 in eval mode
     (42 cases); ragged rows (lengths 5, 12, 20, six greedy steps, Tiny and Small)
     within 1e-5 of each prompt alone at every step, with no NaN and the same tokens; a
     batch padded to a fully padded first column, with no NaN in any layer's keys or
     values; the `GPTConfig` field test; and a test that `GPT.forward` itself gets the
     left-padded short row wrong (above 1e-3), which is why the file exists. Mutations
     tried by hand (no self-attention in the mask, wrong positions, the residual `if`
     dropped, the causal mask dropped) each failed 5 to 47 tests.
   - `write_together(model, prompts, reply_lengths=...)`: greedy (decision 8), static
     batching (a finished row is still computed and fed its own picks), per step
     `forward_ms` (the batched call to the last column's logits on the CPU, MPS
     synchronised, rows copied after the clock), `pick_ms` (every row through
     `sampling.adjust` and `sampling.sample`), `computed_positions`, `key_slots`,
     `masked_key_slots`, `rows_finished`. `batching(model, prompts, batch_sizes=...,
     prompt_length=..., reply_length=..., uneven_prompts, uneven_replies, repetitions=3)`
     is section 6: per batch size one warm-up and `R` repetitions, each together first
     and then each reply alone through `cache_lab.run_reply` fed the batch's tokens (so
     the gap is per position), load before, between and after; summary per batch size:
     tokens a second and total, time to first token per reply, the decode-step wait,
     `overlap_verdict` of the totals, the padding shares and `same` (tokens equal, first
     parting, worst gap overall and per reply). The alone runs' step times are kept as
     two columns per reply: as rows of dicts the Tiny record was 840,033 bytes. Pure
     functions tested by hand: `padding_shares`, `spread_lengths` (a quarter to all of
     it, rounded half to even, at least 1), `summarise_alone`, `summarise_together`.
     "Tokens a second" counts the tokens the replies keep (`Σ N_i`), not the row-steps
     computed, over the measured time (`forward_ms + pick_ms` summed), not the wall time
     with the Python between calls.
   - `sampling_lab.py`: `likeliest_first` (probability, then logit, then id),
     `top_p_keep`, `top_p` (`p` = 1 returns the probabilities untouched; `p` must be in
     (0, 1]), `apply` (`sampling.adjust` then top-p; with `p` = 1 `torch.equal` to
     `adjust`), `kept_by_cuts` and `distribution` (`kept` in that order, `tokens_left`,
     `top_probability`, `entropy` in nats, `mass_cut`: the probability after temperature
     alone, no cut, of every token top-k and top-p removed; 0 for greedy), all in the
     logits' own dtype so phase 4's fixture can use float64. The sweep: `write_reply`
     (with the cache; with `top_p` = 1 the same tokens as `sampling.generate` for greedy,
     0.9, and 1.3 with top-k 5, seed 4; a top-p of 1e-9 at temperature 1.5 writes the
     greedy reply for every seed), which keeps each token's `ln p` under the model's own
     temperature-1 softmax (a float32 probability can round to 0 when its log is
     finite); `distinct_replies`, `distinct_2`, `repeated_4gram_share`,
     `mean_surprise_bits`, `first_difference`, `summarise_setting` (the design's "too
     few" rules: fewer than 2 replies, replies under 8 tokens) and `seed_sweep`.
   - **Worst gaps measured, together against alone, random weights with the tests'
     token table (standard deviation 0.05), vocabulary 100, CPU:** 1.4e-6 Tiny, 4.8e-6
     Small, 6.2e-6 Medium (`P` = `N` = half the context, `B` up to 16, equal and uneven),
     the same at one and four threads; tokens equal throughout. Larger than the
     review's 4.5e-7, which was ragged rows against alone at `B` = 3 with a smaller
     token table: the gap is there even for equal lengths, because a batch of 16 and a
     batch of 1 run matrix products of different shapes, which sum in a different
     order. The test's 1e-5 bound holds with room on Tiny and Small at `B` = 3; Medium
     at `B` = 16 is within a factor of two of it, and a trained run's larger logits may
     pass it, so the page shows the gap as measured and the tests assert only the
     cases above.
   - **Measured worst cases, in process, random weights, vocabulary 100, on the owner's
     Mac (12 hardware threads, PyTorch 2.15.0), 28 December 2026, 1-minute load average
     32 to 48 at one thread and 45 to 71 at four (other agents' work).** Wall time of the
     whole call, one thread / four threads:

     | Section | Tiny | Small | Medium |
     | --- | --- | --- | --- |
     | 6, `B` 1, 2, 4, 8, 16, `P` = `N` = half the context, equal lengths, `R` = 3 and a warm-up | 2.05 s / 16.7 s | 8.86 s / 49.5 s | 67.2 s / 491 s |
     | 6, the same with uneven prompt and reply lengths | 1.37 s / 11.0 s | 5.93 s / 55.8 s | 59.2 s / 320 s |
     | 8, 4 settings × 32 seeds, `P` = 16, `N` = 48 | 2.39 s / 16.4 s | 4.16 s / 28.9 s | 17.3 s / 85.8 s |
     | 8, the same with `N` = context − 16 (48 Tiny, the row above; 112 Small, 240 Medium) | — | 11.1 s / 104 s | 70.0 s / 987 s |
     | 7, one forward at full context and three settings | 0.00 s / 0.02 s | 0.00 s / 0.06 s | 0.03 s / 0.32 s |

     Four threads were again far slower than one on this loaded machine, and the
     together-against-alone tokens a second were noisy at both (on Medium at four threads
     29 to 211 together and 31 to 96 alone; at one thread together was not always ahead),
     so no claim is made from them here. **Record size** as JSON: section 6 at most
     756,005 bytes (Medium, equal lengths, four threads), section 8 at most 801,199
     (Medium, `N` = 240), section 7 1,145: sections 6 and 8 are larger than phase 1's
     largest (572,625), so twice the largest record of all sections is about 1.6 MB on
     these figures, until phase 3's are in; phase 4 sets the store's limit. **No time
     limit is fixed**: phase 4 measures again in the child and sets each at three times
     the worst, with the load beside it.
3. **Forced JSON (server core).** `json_grammar.py` (every prefix of 500 valid documents
   accepted, made by `json.dumps` from a seeded generator; mutations rejected; the shortest
   completion always reaches a document `json.loads` accepts); `constrained.py` (on
   character, word and BPE tokenisers built in the test: every forced reply passes
   `json.loads` and the shape checker; `distance` equals a brute-force search on a small
   vocabulary; the allowed set is never empty and no reply is cut off whenever
   `N ≥ distance(start)`, including a word vocabulary that can write `name` only as one
   whole piece and one that cannot write it at all; the feasibility check names what is
   missing; the free checker counts "3 apples" as not valid; the mask time on the
   largest BPE vocabulary the lab allows (8,192) measured, first visit and remembered,
   with the numbers in the test's comment) **(design review, 28 December 2026)**;
   `cards.py`; `ollama_json.py` against the agents lab's fake Ollama.

   **As built (28 December 2026).** `inference/json_grammar.py`, `constrained.py` and
   `cards.py`, tests in `server/tests/test_inference_json_grammar.py`,
   `test_inference_constrained.py` and `test_inference_cards.py`. `gpt.py` and
   `sampling.py` unchanged. **`ollama_json.py` is not built** (the coordinator moved
   Ollama's `format` to the later black-box phase; nothing calls Ollama). No excerpt
   markers yet: `json_machine`, `allowed_set` and `mask` need titles in
   `source/excerpts.py` and go in with the guide. What later phases build on:
   - `ObjectGrammar` and `ShapeGrammar(fields)`: `start()`, `feed(state, character)` →
     a `State` (a named tuple: mode, stack, detail) or `DEAD`, `complete`,
     `shortest_completion`, `describe` (words for a message); `run(grammar, text)` gives the
     state and the index of the first refused character. Kinds `TEXT`, `WHOLE_NUMBER`,
     `TRUE_FALSE`; at most 4 keys. **Decision:** in "any object" mode only the depth is
     bounded (4 containers, the top-level object included); strings and numbers have no
     length bound there, because the state holds no count (only where the machine is and
     which containers are open), so its states are finite anyway (494 reachable with an
     8,192-token vocabulary) and the budget rule closes every reply. Shape mode keeps the
     design's 40 characters and 9 digits, as counts in the state (72 states for the
     default record). Both write ASCII only: any other character is refused, even inside a
     string where JSON allows it; in "any object" strings DEL (0x7F) is allowed raw, as JSON
     allows. Tested: every prefix of 500 `json.dumps` documents (both spacings, escapes,
     `\uXXXX` with surrogate pairs, exponents, depth 4) accepted and only the whole
     complete; 38 hand-picked bad texts (and 15 in shape mode) refused at a stated index; `shortest_completion`
     always read by `json` as an object and as short as a character-level search finds;
     against `json` both ways on about 3,000 mutated documents and 20,000 random texts
     (what the grammar completes `json` reads as an object; what `json` reads as an object
     the grammar refuses only for its own spacing, depth or ASCII rule, checked by
     regular expressions, not the grammar).
   - `Constraint(grammar, token_texts(tokeniser))`: `transitions` (the trie walk,
     remembered per state, grouped by next state so 8,192 ids × 494 states stay small),
     `transitions_simple` (every token fed alone), `distance` (breadth-first search
     backwards over every state reachable from the start; None when none finishes),
     `allowed(state, steps_left)` (the budget rule; raises `NoAllowedToken` naming the
     state), `feasibility(N)` (`feasible`, `fewest_tokens`, `stuck_after`, `missing`,
     `message`: "No token of this vocabulary begins with `{`, so no reply from this model can
     be JSON."; for a missing key, the furthest text a reply can reach and the character
     the shortest finish needs that no allowed token there begins with; or "needs at least
     D tokens; the limit is N"). `mask(ids, V)`. `forced_reply` and `free_reply` (same
     seed and settings; the mask is added before `sampling.adjust`, so top-k counts among
     allowed tokens; a model without the causal mask runs uncached; `P + N ≤ block_size`
     refused; `NotFeasible` before any step). Each forced step records the allowed count
     (after the budget rule), `budget_removed` (tokens the grammar allowed there that the
     budget rule took away, 0 until the steps left run short),
     `forced`, `allowed_share` (the model's own temperature-1 probability on allowed
     tokens) and `removed_share`, `wanted` (the five likeliest overall) and `allowed_top`
     (the five likeliest allowed after mask and settings, with the model's own
     probability), `forward_ms`, `mask_ms` (budget rule and mask, remembered sets),
     `first_visit_ms` (that state's trie walk) and `pick_ms` (mask, settings and draw).
     Every state's set is first computed while `distance` is worked out, so a job's
     "first visit" cost is paid once, before the first step. Checkers: `free_value`
     (leading spaces, tabs and line breaks removed, `raw_decode`, objects only, so "3
     apples" is not valid; `NaN` and `Infinity`, which Python's `json` reads, are not
     valid either), `forced_value` (`json.loads`, objects only), `has_shape` (exact
     key set in any order; an integer that is not a boolean), `is_right` (exactly the card's
     keys, each equal and of the same type, so 3.0 and true are not 3), `tally` (a reply
     counts as right only if it is also shaped, so right, shaped and valid nest; phase 2's
     review). `cards.py`: 32 seeded cards from fixed
     lists of 26 names and 31 counts, `Name: Ada. Count: 3.\nJSON: `.
   - Held by tests: the trie equals the simple method on every reachable state for each
     tokeniser kind and both grammars, and at four states on an 8,192-token byte-pair
     vocabulary; `distance` equals a brute-force search over every sequence of up to four
     tokens and a forward search from every state; every forced reply (character, word and
     byte-pair, both grammars, budgets from exactly `distance(start)` to the context,
     greedy and sampled) is complete, passes `json.loads` and the shape checker, and is
     never cut off; at exactly `distance(start)` it is that long; a word vocabulary that has
     `name` only as one piece needs 14 tokens for `{"name":"","count":0}`, and one without
     `count` is refused naming `c` and `count":0}`. A test with the budget rule turned off
     fails on all six kind-and-grammar pairs (checked once by hand, not kept). **(Review,
     28 December 2026)** a stand-in model that always scores highest the token furthest
     from finishing (or any token of letters) is closed within the budget on every
     tokeniser kind and both grammars; with the budget rule turned off all 12 cases fail
     (checked once by hand).
   - **Mask cost, 8,192-token byte-pair vocabulary** (made from random merges of printable
     ASCII, at most 12 bytes a token, since training one that size is slow; letters inside
     a string are the hard case), one state at a time: inside a text value about 7,000
     tokens allowed, every token fed alone 25 to 41 ms, the trie 22 to 40 ms (inside a
     string nearly every branch is walked, so the trie saves little), remembered 0.4 ms;
     after `{` 29 allowed, 6.9 ms against 0.2 ms. Load about 40.
   - **Measured worst cases, in process, random weights, on the owner's Mac (Mac14,5, 12
     hardware threads, PyTorch 2.15.0), 28 December 2026, 1-minute load average 40 to 50
     at one thread and 42 to 60 at four (other agents' work).** Section 9 as the design
     sets it: 16 cards, a forced and a free reply each, temperature 1, `N` = the context
     left after the card prompt; tokenisers: character (vocabulary 77), whole-word and
     byte-pair of 8,192 (random). Wall time of the 16 forced / 16 free replies at one
     thread; the preparation (every state's allowed set and the distances) is at most
     1.5 s in every case and is included in nothing else:

     | Model | Character, record | Character, any object | Word 8,192, record | Word 8,192, any object | BPE 8,192, record | BPE 8,192, any object |
     | --- | --- | --- | --- | --- | --- | --- |
     | Tiny | 0.3 / 0.2 s | 0.2 / 0.2 s | 1.0 / 0.4 s | 1.2 / 0.4 s | 0.6 / 0.3 s | 2.6 / 0.4 s |
     | Small | 0.8 / 1.2 s | 0.9 / 1.2 s | 1.2 / 1.7 s | 1.6 / 1.9 s | 0.8 / 1.5 s | 10.2 / 1.8 s |
     | Medium | 1.8 / 6.8 s | 2.1 / 6.6 s | 1.7 / 8.2 s | 3.8 / 8.4 s | 1.3 / 7.6 s | 20.2 / 7.4 s |

     Medium at four threads: 9.0 / 53.8, 14.2 / 49.7, 7.8 / 64.5, 17.6 / 82.3, 8.3 / 72.2
     and **114.5 / 73.8 s** (byte-pair, any object: the longest), slower than one thread on
     this loaded machine, as in phase 1. Per step at one thread on Medium, byte-pair, any
     object: forward median 1.85 ms, mask median 2.1 ms (largest 24 ms); the rest of a
     forced step (the sorts and listings of about 7,000 allowed ids) is most of the gap to
     the free reply. The record shape stops near 30 tokens; "any object" replies inside a
     string run until the budget closes them. Every forced reply was valid and shaped, no
     reply was cut off, no free reply was valid, and no reply was right (random weights).
     **No time limit is fixed** (phase 4 measures in the child). Records are not built in
     this phase; a forced step carries two lists of five tokens and a state description, so phase 4 should measure section
     9's record size with the others.
4. **The child, the service, the store and the routes (server).** `protocol.py`,
   `worker.py`, `host.py` (real children in tests, Stop, limits), `service.py` and its
   wiring in `app.py` with the edge bench and Model tree, `store.py`, `routes.py`, the
   deletion kind and Storage row, reset; the fixture test writing
   `inferenceFixture.json`. Server tests run again under `scripts/server-tests-py313.sh`.

   **As built (28 December 2026).** `inference/protocol.py`, `worker.py`, `host.py`,
   `limits.py`, `jobs.py`, `service.py`, `store.py`, `routes.py`; tests
   `test_inference_child.py`, `test_inference_limits.py`, `test_inference_routes.py`,
   `test_inference_fixture.py`. No web screen and no Ollama.
   - **Routes** (prefix `/api/inference`; bodies are strict, extra keys refused):
     `GET /setup` (devices, threads 1 and 4, the default 1, hardware threads, load
     average, each section's defaults, caps and repetitions, the limits, what is kept,
     whether a section or other timed work is running, the GPT runs); `POST /plan`
     (the settings as they will run, the limit and the work it rests on, whether there
     is room; opens no save); `POST /distribution` (section 7: one forward pass in the
     server on the CPU, the last position's logits as float32 numbers and every token's
     text, for the page to apply its settings; held-back text by default, 32 tokens);
     `POST /jobs`; `GET /jobs/{job_id}`; `POST /jobs/{job_id}/stop`;
     `GET /records?run_id=&step=`; `GET /records/{record_id}?confirm_private=`. A body
     names a run, a step (the last by default), the device, the threads, an optional
     typed prompt (at most 2,000 characters) and a `settings` object of at most 8 keys,
     checked per section. Every error is a `LabError`.
   - **The child.** `python -B -P -m modellab.inference.worker`, through
     `child_exchange.exchange` as edge's bench children: the parent opens the step and
     sends a float32 weight file (`edge.variants.make_file`) and the request; the child
     writes its ready byte, builds the model, calls `torch.set_num_threads(threads)`
     and `set_num_interop_threads(1)`, runs the section's own phase 1 to 3 function and
     returns JSON with its own timings, thread count, CPU seconds and peak memory. The
     server never sets a thread count (a test reads every module of the package). On a
     failure the child writes only a fixed code (`protocol.ERRORS`). The limit runs
     from the ready byte; start-up has edge's 120 seconds.
   - **Threads.** One thread is the default: under this machine's load (30 to 90 all
     day) four threads were slower than one in phase 1 and again here. Medium at its
     caps at four threads (loads 37 to 55): section 6, 226 s; 8, 353 s; 9, 55 and
     82 s. At one thread soon after (loads 42 to 45): 30 s, 18 s, 6 and 7 s.
   - **Caps, set before measuring.** Section 3: reply at most 128 tokens (and cut to
     the context). Section 6: batch sizes from 1, 2, 4, 8, 16; prompt and reply at most
     64 each. Section 8: at most 4 settings, 32 seeds, 64 tokens. Section 9: at most 32
     record cards and 64 tokens; a typed shape of at most 4 fields. Repetitions after
     the warm-up: 5 (sections 2, 3, 5), 3 (section 6), none (8 and 9, which repeat by
     seed and card).
   - **Limits.** A limit is 60 seconds plus three times the counted work at the rates
     measured: `limits.work` counts forward calls, block calls, multiply-adds, picks,
     vocabulary entries read by picks and mask entries from the model's shape and the
     settings (a test runs each section on a small model with hooks and holds the counts
     equal to the real calls), and `limits.RATES` holds seconds per unit for each device
     and thread count and each section, fitted from the child's own runs of every
     section at its caps on random models: six shapes at one thread (Tiny, Small,
     Medium, Medium with 8,192 tokens, two layers with a 1,024-token context, twelve
     layers; loads 51 to 83 on 12 hardware threads), Tiny, Small and Medium on MPS
     (loads 30 to 82) and at four threads (32 to 55). For each section the rates keep
     the over-prediction of the slow cases as small as a search finds, then are raised
     until no case took longer than predicted. MPS and four threads, measured only up
     to Medium, predict the larger of their own and the one thread's time. On MPS the
     fit is a fixed cost per call or pick: Tiny took as long as Medium there (section 3,
     75 s; 8, 183 s), while another project's Ollama server was running a model. The
     slowest at one thread: section 2, 4.5 s (Medium); 3, 78 s (the long context, a
     reply of 128); 5, 1.3 s; 6, 454 s (Medium with 8,192 tokens); 8, 154 s (Medium);
     9, 72 s (Medium). The same case measured twice differed by up to 2.7 times (twelve
     layers, section 6: 70 s and 26 s at loads of 66 and 65). So every measured case's
     limit is at least three times what it took (3.0 to 12.2 times for the 27 cases of more
     than a minute, more for short ones, where the 60 seconds count most), and 20 to
     49 times what Medium took at one thread at a load of 45. A limit over 30 minutes
     (`MAX_LIMIT_SECONDS`) is refused before the child starts, naming what to make
     smaller. No case measured on its own device reaches it (the longest is 1,586 s,
     section 6 on Medium on MPS, which took 226 s), but larger runs do: for example
     section 3 at its caps with the prompt filling a 1,024-token context on twelve
     layers. (Medium with 8,192 tokens, measured on random models, cannot open in the
     lesson: its weights pass 32 MiB; Medium opens with at most 8,055 tokens.) Review:
     every section's defaults plan under the ceiling on every preset at every vocabulary
     a run of it can have and still open, on the CPU at one and four threads and on MPS
     (`test_inference_limits.py`); MPS section 9's rate was refitted as a fixed cost a
     pick (73.5 s for 2,304 picks on Tiny), since the mask is built on the CPU: the first
     fit put it all on mask entries, measured only at 100 tokens, and refused section 9's
     defaults on MPS for any vocabulary of 2,000 tokens or more. A stopped section keeps nothing, frees the slot and says
     the load average read then against the hardware threads, and whether the machine
     was busy (load above the hardware threads).
   - **Records.** `data/inference/<id>/record.json`, at most 40 and 64 MiB, each at
     most 3.2 MB: twice the largest measured, section 9 at its caps on Medium with 8,192
     tokens ("any object": a 1,542,882-byte result, about 1.58 MB with the record's own
     fields). A record holds floats, ints, strings and small lists, never tensors:
     `version`, `id`, `section`, `made_at`, `started_at`, `run` (id, step, private,
     dataset, tokeniser, architecture, parameters), `device`, `threads`, `settings`
     (as run, defaults filled in), `prompt` (source and ids; for section 9 the
     cards), `repetitions`,
     `warmup`, `conditions` (load before and after, hardware threads, Python, PyTorch,
     machine, platform, whether training or a knowledge job overlapped), `limit`
     (seconds, work, base, margin, the rates used by rate key, start-up), `child` (its timings, threads,
     peak memory), `inputs` (without the token texts), `meanings` (one sentence per
     measure) and `result` (the section function's own dictionary). Sections 3 and 5
     carry the measured gap beside the largest logit, `tokens_equal` and `parted_at`;
     no field or text says "identical" (tests read every record). Section 9's result
     adds each reply's text decoded by the run's tokeniser, its checks and the tally;
     right, shaped and valid nest, `allowed_share` and `wanted` are at temperature 1
     without cuts, `allowed_top` after the mask and settings, `budget_removed` per
     step, and `meanings.wall_ms` says a forced reply's wall time includes the listing
     sorts, so it is not the mask's cost. Server text says "valid for this lesson's
     grammar", never "valid JSON".
   - **Model source, slot and other screens.** A run's step opens through
     `load_verified_gpt` with the edge bench's checkpoint size limit and its 32 MiB
     weight limit, so a run trained without the causal mask is refused for every
     section (the design let it into sections 1 and 7). Private runs need the person's
     confirmation, as in edge. The service holds the shared `heavy_gpt_work` lock, not
     a model slot: a section, a Model tree growing, an edge bench and Ollama's edge
     reference refuse each other, each saying which is running; `/api/system` counts a
     section as busy; Storage and reset refuse while one runs. Unlike edge, progress is
     by stage (opening, reading held-back text, measuring with its limit, saving), since
     the child reports once. A job's status names its `run_id`; deleting that run, or its
     snapshots, waits while its section is measured (review), so no record outlives its run.
   - **Deletion.** Storage kind `inference-record` ("Inside a reply measurements"),
     unfinished staging folders listed as `unfinished-<id>`; deleting a run deletes its
     records with it, and deleting a run's snapshots deletes the records of the steps
     that go; reset removes `data/inference`.
   - **The fixture** (`web/src/features/inference/inferenceFixture.json`, about 190 KB):
     `about`, `real_model` (false), `runs` (`char`, `bpe`), `setup`, `plan` (section 3),
     `distribution`, `sampling_reference` (`columns`: for the distribution's logits read
     as float64, `sampling_lab.distribution` and `apply` under the three default columns,
     each with `kept`, `tokens_left`, `top_probability`, `entropy`, `mass_cut` and
     `probabilities`; `ties`: the same for a hand-written row with tied scores),
     `records` (keyed `"2"`, `"3"`, `"5"`, `"6"`, `"8"`, `"9"`: one whole record each,
     one repetition after the warm-up and small settings), `job_running`,
     `job_completed`, `record_list`, `storage`; and (review) `plan_refused` (each reason
     a plan is refused, and `no_room`, a plan whose `room` names the oldest record),
     `job_stages` (`opening`, `reading held-back text`, `measuring`), `job_stopped`,
     `start_refused` (`busy`, `excluded`, `excluded_setup`), `setup_while_measuring`,
     `job_timed_out` (`busy`, `not_busy`, `load_unknown`) and `job_failed`
     (`private_unconfirmed`, `child_wrote_no_result`, `record_too_large`, `no_room`),
     each the routes' reply with one thing made to happen by the test, as `about` says. Tiny GPTs trained in the tests (a
     character tokeniser, and a 300-token byte-pair one for section 9); every time in
     it is this machine's. Without `MODELLAB_WRITE_INFERENCE_FIXTURE=1` the test makes
     it again and compares facts and field names, and recomputes the sampling
     reference from the saved logits exactly.
5. **The screen, first half (web).** Needs the flow diagrams design's phase 1 on `main`.
   The shell and section 0, sections 1 to 5 (the journey adapter on `ProcessFlow`, the
   cache charts, the heatmaps), `inferenceApi.ts`, the controls registry and glossary
   entries for what it shows, the nav item, every state, keyboard and 390 px, one
   end-to-end spec on its own port (a random-weight GPT run made by the test harness).

   **As built (28 December 2026).** `web/src/features/inference/`: `InsideAReplyScreen.tsx`
   (the shell, section 0 and the order of sections), `SectionMeasure.tsx` (each section's
   plan, Measure, Stop, stage line and record picker), `Journey.tsx` with `journeyFlow.ts`
   (section 1), `FirstSecond.tsx` (2), `ReplyBothWays.tsx` (3 and 4), `ChangedPrompt.tsx`
   (5), `timings.ts` (medians, ranges, the overlap rule and every timing sentence),
   `timeSeries.ts` and `inferenceApi.ts`; the registry in `content/controls/inference.ts`;
   `e2e/inference.spec.ts`. Decisions taken while building:
   - Fewer than 3 kept repetitions draw each repetition as a dot and compare nothing
     (`timings.ts MIN_TO_COMPARE`); the fixture keeps 1, so its screen tests see that state.
   - Section 4's bytes chart draws its reference line at the full context's bytes, not at
     the weights' size (the weights are said in the sentence beside it): in the fixture's
     model the weights are 6.6 times the full-context cache (431,360 against 65,536
     bytes), so a line at their size would squash the measured curve to the axis.
   - Section 5's position picker reads the prompt's tokens through `POST /distribution`
     only when the person presses "Read the prompt's tokens"; until then the server's
     defaults (the middle position, the next token id) apply.
   - The ceiling refusal keeps the code `inference_too_long` it shares with a prompt past
     the context (phase 4 review's question): the page shows only the server's message
     and hint, which differ, so a code of its own would change nothing a person sees.
   - The fixture gained `setup_without_mps`, `distribution_refused.no_held_back` and
     `job_failed.no_held_back`, written by `server/tests/test_inference_fixture.py`.
   - The closing caption says sections 6 to 9 are still to be built (phase 6).
   - **(Review, 28 December 2026.)** Read from screenshots of a real run (2 layers × 32,
     context 32, load 80 to 90 on 12 hardware threads) and of every fixture state. Changed:
     section 1's cached lane gains a box the uncached lane has not, "Read the cache"
     (`run_reply` sends only the positions the cache does not hold; figure: positions
     reused), so what is reused shows as a box, and every box carries one measured figure
     (the keys attended to, worked out, moved to the box's detail); a space token is drawn
     `␣` (`TokenStrip.visibleText`), never as empty quotes; Measure waits for a plan of the
     choices on the screen now that the server accepted (a refused or stale plan starts
     nothing); `GET /setup`'s `busy.job` (`{id, section}` or null, `InferenceService.running`)
     lets a page opened while a section runs follow it, with its stage and Stop; a timed
     verdict says "on this run"; section 2's straight line says no cost can be read when its
     slope or its value at 0 is not positive (measured: −0.006 ms a position at load 84);
     section 5's heatmap uses the square-root curve and marks every cell that is not exactly
     0 (a change of 0.01 beside 5.1 was the page's colour, while the list said "every
     position from 16 on changed"); section 5's meaning says the reuse gap "need not be
     exactly 0" (it was measured 0.0, which "not bit for bit" contradicted); with fewer than
     3 kept repetitions section 2 fits no straight line (it did, through one run a length);
     the journey's median forward time is printed to three figures as its range is (the
     shared component's one decimal printed a median of 0.43 ms as "0.4 ms" beside a range
     from 0.409 ms).
   - **Section 4's reference line (review).** Kept at the full-context bytes, now labelled
     with the positions and the number; the design's sense of scale is met by bars under
     the chart: the cache after the reply (measured), at the full context and 16 of them
     (worked out), and the weights (measured from the parameters).
   - **The end-to-end spec (review)** waits for each section's own end (start-up 120 s and
     its limit), and skips with the server's words when a section ran past its time limit on
     a loaded runner, rather than failing the gate.
   - **For phase 6 (review).** Reuse `SectionMeasure` (plan gating, Stop, stages, focus, record
     picker; add a `MeasureButton` and `RecordPicker` branch and registry ids per section),
     `RecordFacts`, `staleWords`, `useShown`, `timings.ts` (`compareWords`, `spreadWords`,
     `loadWords`, `sameWords`, `MIN_TO_COMPARE`), `timeSeries.ts` (`timedSeries`, `tooFew`,
     `wholeTokens`), `shownToken` for any token text, and `useSectionJob` (one job for the
     page; `follow` already takes sections 6, 8 and 9). `Device`, `JobSection` and the record
     types are in `inferenceApi.ts`; sections 6, 8 and 9's result types are not written yet.
     Section 7 runs in the server (`readDistribution`), with `samplingMath.ts` checked against
     `sampling_reference`. The closing caption naming sections 6 to 9 goes.
6. **The screen, second half (web).** Sections 6 to 9, `samplingMath.ts` and its drift
   test, the constrained-step adapter, `PassRate` if the evaluation design's is on `main`
   (plain counts otherwise), the rest of the registry and glossary, the Map cards, and the
   spec extended (no Ollama). **(design review, 28 December 2026: the draft's single screen
   phase held nine sections, two diagrams, a drift test, the registry, the glossary and
   the Map, too much for one builder and one reviewer.)**

   **As built (28 December 2026, not yet reviewed).** `web/src/features/inference/`:
   `Batching.tsx` with `batchFlow.ts` (section 6), `OneDistribution.tsx` with
   `samplingMath.ts` (7), `ManySeeds.tsx` (8), `ForcedOutput.tsx` with
   `constrainedStepFlow.ts` (9); the forms for sections 6, 8 and 9 sit in
   `InsideAReplyScreen.tsx`, `ManySeeds.tsx` and `ForcedOutput.tsx`; the closing caption
   no longer names sections still to come. Decisions taken while building:
   - Section 6's flow is `batched.py write_together`'s path: pad on the left, per-row
     positions, the key mask, one forward pass, the greedy pick, the reply lengths, with a
     back edge to the positions for every decode step; each box carries one figure summed
     over the drawn repetition's steps (`steps[0].masked_key_slots` for the padding). The
     "same" sentence gives the gap beside the largest score, `tokens_equal` and
     `parted_at`, never "identical"; a batch of 1 says it is the same work both ways.
   - Section 7 reads one distribution and works the three settings in the browser, so a
     changed setting needs no new request. One setting editor serves the column chosen
     (Setting A, B, C) and a table compares all three. `samplingMath.test.ts` holds every
     cut set, probability, top probability, entropy and mass cut to the fixture's
     `sampling_reference` to the printed digit, including its ties case.
   - Section 8's per-reply measures (distinct-2, repeated 4-gram share, mean surprise,
     first difference) are worked out again in the browser for the charts and held to the
     record's summaries by test; under 3 seeds each reply is a dot and nothing is compared.
   - Section 9 counts with `PassRate`: unit "cases" (one per record card), "seeds" for a
     typed prompt, "same-request" when greedy. `allowed_share` and `wanted` are labelled
     temperature 1, no cuts; `allowed_top` after the mask and settings; per-step mask time
     is shown, the forced replies' wall time is not.
   - **Read from screenshots** of every fixture state (empty, planned, refused, running,
     timed out, complete, fewer than 3) at 1440 and 390 px, both themes, normal and twice
     the text size. Changed: one explanation for the five batch-size boxes (it was repeated
     under each); a bar's name wraps, and at the shared small width (640 px) and below it takes its own line, so
     section 7's compared bars and section 8's bars fit 390 px at twice the text size (they
     reached 516 and 429 px); the shared `LineChart`'s dots grew from radius 2.5 to 4 (a
     batch chart of three points was hard to read); "records card" became "cards".
   - The Map's batched-serving card is now "Runs here" as static batching (continuous
     batching is not built), with a new constrained-decoding card; the key-value cache and
     prompt caching cards link to `/inference`.
   - **(Review, 28 December 2026.)** `samplingMath.ts` was held to the server on 3,034 random
     rows (greedy and near-greedy, top-k 1 to past the vocabulary, top-p 1e-9 to 1, equal
     scores): every row matched except where top-k cuts through equal scores, where
     `torch.topk` kept neither the lowest nor the highest ids on this Mac. The fixture now
     carries 160 such rows (`sampling_reference.random`, those ties left out) and section 7
     says when its cut falls in a tie. The same search found `sampling_lab.kept_by_cuts`
     leaving 0 tokens for greedy after such a cut (it took the first highest score overall,
     which top-k may have removed); it now takes the first among those kept, as
     `sampling.adjust` does. The shared `LineChart` keeps radius 2.5 where a series' points
     are under 16 px apart (a loss curve's dots), 4 elsewhere. Read from screenshots of a
     real 300-step run and every fixture state: a batch of 1 is compared like the others,
     since its two ways run different code (on that run the chart showed
     together several times slower at one prompt, under a load of 47 on 12 hardware threads); a rate's range lines are
     its lowest and highest; a share or time on a flow box prints as the words beside it
     (the mask's 0.268% read 0.3%); a running total under 1 never prints as 100%; section
     9's record state says "0 characters written" where it said "so far: None"; the Map
     says the lab measures a batch and does not serve requests in batches; the glossary no
     longer says a forced reply always fits its grammar in general (a token limit can cut
     one off; the lesson's budget rule is what prevents it).
7. **Real runs and the guide (needs a quiet machine and a real trained run; see "A busy
   machine" for what to do without one).** Each section
   measured on the owner's Small and Medium runs on CPU 1 and 4 threads and MPS, with the
   load recorded; Ollama's row with `qwen3:0.6b`; the guide `inference-internals.md` written
   from those records only; screenshots; the outside claims read and quoted with dates (or
   dropped). Any sentence the measurements do not support is removed, including any in
   this design.

   **As built (28 December 2026, not yet reviewed).** Built without the owner's runs (the
   owner's `data/` is not touched) and without a quiet machine:
   - **Section 9's Ollama row.** `inference/ollama_json.py` (`look`, `request_body`, `check`,
     `tally`, `run_row`, `OllamaJsonRow`), routes `POST /ollama/look` and `POST /ollama/jobs`
     (page-only, `hosts.require_page`), `GET /ollama/jobs/{id}`, `POST /ollama/jobs/{id}/stop`,
     and `ollama` in `GET /setup` (tags, defaults, caps, the instruction, the latest job; Ollama
     is not asked). Each card is sent twice through `AgentOllama.chat`, plain then with the
     record's schema in `format`, `stream: false`, `think: false`, `options` seed (the card's
     index), temperature and `num_predict` (64); the two bodies differ only in `format` (a test
     holds it). **Decision:** the one user message carries an instruction naming the keys in
     words before the card, both ways, because a chat model given only the card could not know
     them without the schema; the page shows the message. **Decision:** both ways are counted by
     the free replies' rule (`free_value`), so they are counted alike, with "the whole reply one
     object" (`forced_value`) beside it; shaped and right as section 9's. The digest is read
     before and after (a change refuses the row). Only the record shape is offered (the cards
     are records). **Decision:** the row is kept in the server's memory until the lab stops, as
     the edge lesson's Ollama reference, not saved: no deletion kind, and reset forgets it; a
     page opened again follows `ollama.latest`. It holds `heavy_gpt_work` and refuses while a
     section, a bench, a tree, the edge reference, the distillation teacher or student, an
     evaluation run or other Ollama work runs; a section, a bench, a tree, the edge reference
     and an evaluation run refuse while it runs. Stop takes effect after the reply being
     written. Tests: `test_inference_ollama_json.py` against `fakes/ollama.py`; the fixture
     gains `ollama` (look, look with neither tag, Ollama not running, a completed row, a model
     that changed, a refused start), answered by the scripted stand-in; the screen's row
     (`OllamaRow.tsx`) counts through `PassRate` (unit cases, of card); the end-to-end spec
     asks it by keyboard with the lab's Ollama routes answered from the fixture.
   - **Real runs.** Two Small GPTs (4 × 4 × 128, context 128) trained for 1,500 updates on the
     built-in sample in a scratch copy of the lab, one with a character tokeniser (57 tokens),
     one byte-pair (512); every section at its defaults at 1 thread on the CPU, section 3 also
     at 4 threads and on MPS. The 1-minute load was 13.4 to 16.3 on 12 hardware threads at every
     reading, above the design's "half the hardware threads", so the guide quotes no ratio
     whose ranges overlap and says the load. Not measured: Medium, section 2 to 9 at 4 threads
     and on MPS beyond section 3; those are still to be taken on a quiet machine. Records,
     reduced to the summaries the guide quotes, in `server/tests/fixtures/inference/recorded.json`.
     A trained run's worst gap was larger than the random models': 1.6e-5 cached against
     uncached (largest score 7.25) and 3.5e-5 together against alone at a batch of 16, tokens
     equal throughout, above the 1e-5 that the phase 1 and 2 tests assert on random models
     (those tests are unchanged; the page shows the gap as measured).
   - **The guide** `docs/concepts/inference-internals.md` (concept 33), from those records only,
     with `server/tests/test_inference_guide.py` (every number in its prose is in the records or
     worked out from them; the lead's sentences are rebuilt from them). Excerpt markers
     `batched_forward`, `top_p`, `json_machine`, `allowed_set` and `mask`; `kv-cache.md` and
     `sampling.md` link to it; the constrained-decoding Map card's manual is the guide.
   - **Review, 28 December 2026: the row run for real.** In a scratch lab (port 18695, a
     temporary data folder, `MODELLAB_OLLAMA_URL=http://127.0.0.1:11434`,
     `MODELLAB_OLLAMA_LOCAL_ONLY=1`), driven by keyboard in a throwaway spec on the two installed
     models, Ollama 0.40.16, nothing downloaded; 16 cards, temperature 1, 64 tokens, the row's
     defaults. qwen3:0.6b (digest 7df6b6e09427, 20:09 UTC, 6.9 s, 1-minute load 21.3 before and
     20.6 after on 12 hardware threads): without the schema 2 of 16 valid, shaped and right (the
     other 14 wrapped the object in a Markdown fence, which the free rule does not read past);
     with it 16 of 16 right and each one whole object. qwen3:1.7b (digest 8f68893c685c, 20:11 UTC,
     9.6 s, load 18.8 and 19.3): 16 of 16 right both ways. One row each, at one seed per card, on
     a loaded machine: what was seen, not a rate for either model, and not in the guide. The
     screenshots (1440 and 390 px, both themes, normal and twice the text size) showed every
     state drawn; the fixes the review made: section 9's two replies tables are one block a
     reply at 390 px, each cell named by its column, replies keeping their spaces and new lines
     (before, the free reply's column was a few letters wide and the table scrolled sideways);
     a reply Ollama sent that the lab cannot read as a chat answer is refused
     (`inference_ollama_unreadable`) instead of counted as one that failed every check; a page
     opened again follows the kept row without taking the focus, and a setup read again starts
     no second chain of reads. Memory is bounded: one row, at most 32 cards × 2 replies of at
     most 2,000 characters. The lab's busy flag is on while it is asked, and a reset is refused
     then (its thread's name). Not changed: pressing Ask disables the button, so the focus is
     not moved to the "Asking" line until the row ends.
   - **Outside claims: none read** (no network in this run), so none is on the page or in the
     guide: no sentence about what Ollama's `prompt_eval_cached_count` counts, how libraries
     order the settings, the nucleus sampling paper, or what production servers do.

## Risks, and what a reviewer should press on

- **`batched.py` drifting from `gpt.py`.** Press on whether the equality tests cover every
  switch it accepts and whether a change to `gpt.py` fails them. Should it instead refuse
  any model whose `gpt.py` source hash differs from the one it was checked against? (That
  would be stricter and more brittle.)
- **The NaN trap in padded attention** (above). Press for a test with a fully padded first
  column in every layer.
- **Timings small enough to be noise.** Tiny models step in about a millisecond; on a
  loaded machine the range bands may swamp the difference. Press on whether the page's
  wording follows the numbers when they do (for example, "no difference this machine could
  measure").
- **The worst gap's meaning.** It is computed on a shared token sequence; press on whether
  "the same up to rounding" is said only when the gap is below a stated bound and the
  tokens agree.
- **Positions before `p` in section 5** may not be exactly 0. The page must show what was
  measured; the guide must not say "unchanged" unless it was 0.
- **Mask cost on BPE vocabularies.** Press on the measured mask time on the largest
  vocabulary the lab allows before the page calls the price of constraints "small" or
  "large".
- **Validity of free replies** depends on the `raw_decode` rule; press on whether it is
  fair and stated.
- **Ollama row**: the schema sent, think off, the digest check, and that the page names it
  a measurement of one model at one version.
- **Section 8's measures in tokens**: a character model's repeated 4-grams mean something
  different from a BPE model's; press on whether the page says so at the number.

## What could not be verified while designing

- Every timing on a real trained run (only random weights were probed, under a load of
  about 85).
- Whether positions before a changed token have exactly zero difference in their keys: measured
  exact (0.0) by the review on random models, CPU, one thread; not on MPS or a trained run.
- The mask's cost per step on a BPE vocabulary, and whether a word tokeniser can write JSON.
- How much of the first repetition in a new process is one-off work.
- MPS behaviour of every section (nothing was run on MPS).
- Every outside claim listed above.
