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
| The model's own cache | `server/modellab/model/gpt.py`: `KVCache = list[tuple[Tensor, Tensor]]`; `GPT.forward(idx, cache=...)` appends each layer's `(k, v)` of shape `(B, H, T_total, D)` with `torch.cat`; positions carry on from the cached length; refuses with no causal mask, with edits, and past `block_size` | A working cache, written out by hand, with the reason in comments | No padding mask and one shared position range per batch (`embed_tokens` uses `arange(start, start + T)` for every row), so rows of different lengths cannot share a batch | Used unchanged for every cache measurement. Not source-locked (checked: no `runtime/*/source-hashes.json` names `model/gpt.py` or `model/sampling.py`) |
| The sampler | `server/modellab/model/sampling.py`: `adjust` (top-k, then temperature; below `GREEDY_BELOW` = 1e-4 greedy), `sample` (`cumsum` and `searchsorted` on a CPU `torch.Generator`), `_next_logits` (excerpt `kv_cache`), `generate` (each `GenStep` has `ms`, `cache_used`, `computed_positions`, `reused_positions`) | One reply at a time; `ms` is one `perf_counter` span around forward pass, `.float().cpu()`, `adjust` and `sample` | **No top-p.** No batch. `ms` does not separate the forward pass from the sampling code, and there is no device synchronisation (all its callers run on the CPU) | `adjust` and `sample` are called, not copied; the lesson's top-p is its own function after them (decision 3) |
| Explore, Step through and the inference view | `web/src/features/explore/StepThrough.tsx`, `InferenceView.tsx` (`LoopDiagram`, `PositionCells`, `Race`, `describeRace`); `docs/concepts/kv-cache.md` | Per step: computed and reused positions as cells; the cache switch; **a race**: the same prompt, seed and length with the cache requested then off, a line chart of each step's `ms`, the speed-up, and "Identical"/"Different" by token ids; "Run past the context" | One run each way, in the server process, under whatever else the server is doing; no repetitions, no load recorded; tokens compared, not logits; nothing about what is stored, its bytes, or a changed prompt; first step not separated from the rest | Linked from section 3 as "the quick version"; not rebuilt. The lesson's own measurement repeats, records load and compares logits |
| Explore, next-token odds | `OddsPanel.tsx`, `SoftmaxByHand.tsx`; `docs/concepts/sampling.md` | The 20 likeliest tokens after the chosen token: thin bar the model's own probability, thick bar after temperature and top-k | 20 tokens only (`CANDIDATE_COUNT`), so no cumulative mass, no top-p, one setting at a time | Linked from section 7; the lesson shows the whole vocabulary's distribution |
| Chat's speed panel | `web/src/features/chat/generationSpeed.ts`, `GenerationSpeedPanel.tsx`, `InferenceMeasurements.tsx`; `server/modellab/chat/measurements.py` | First step's time and prompt positions, later tokens a second, and with the opt-in measurement time to first token, wall time, RSS samples and overlap flags. CPU only (`DEVICE = "cpu"` in `chat/routes.py`) | One reply; no comparison with the cache off; no batch | Its wording of first step and later tokens is reused; linked from section 2 |
| Chat's temperature experiment | `TemperatureExperiment.tsx`, `temperatureExperimentModel.ts` | Two replies to one message, seed 0, 24 tokens: temperature 0 against 0.5, 1 or 1.5, and where they first differ | One seed, so it cannot show diversity; no top-k or top-p | Linked from section 8 as the one-seed version |
| Microscope prompt generation | `server/modellab/inspect/model_prompt_generation.py` (`use_cache=False`, `record_draw=True`) | Each draw's interval on the line from 0 to 1 | No timing, no cache | Linked from section 7 for "how the pick is made" |
| Model debugger | `server/modellab/inspect/model_debugger_*` | Forward and backward of a training step | Nothing about generation | Not used |
| Memory estimate | `server/modellab/kinds/memory.py` `gpt_memory`: `bytes_per_context_token = 2 × n_layer × n_embd × 4`, on the Train screen (`MemoryEstimate.tsx`) | The cache's payload from the shapes, before a run exists | Never checked against a real cache | Section 4 shows the formula beside the bytes measured from the tensors, and a test holds them equal |
| Edge lesson | `server/modellab/edge/` (`bench.py`, `host.py`, `worker.py`, `service.py`, `store.py`, `quality.py`), designed in the edge design; no screen yet (`web/src/features/edge/edgeApi.ts` only) | From the outside: file sizes, number formats, cold start, warm replies, on CPU at 1 and 4 threads (`bench.THREADS`) and MPS, with the load average before and after each repetition and overlap flags | Says nothing about why a step costs what it does | The child-process pattern (`child_exchange.exchange`, ready byte, the parent reads the save and sends bytes, `THREAD_LIMITS`), `host.load_average`, the overlap flags, `quality.open_held_back` (the run's held-back windows) and the store's staging and limits are reused, not copied |
| Ollama with a JSON `format` | `server/modellab/agents/ollama_tools.py` `AgentOllama.chat(body)`; `agents/runner.py` `Run.body(..., format=...)` sends a schema in `format`; glossary "Structured output (format schema)" | The agents lab asks for JSON plans and checks them with code | Never measures how often a reply is valid with and without `format` | The black-box measurement in section 9 goes through `AgentOllama` (its local-only and loopback guards included); the knowledge lab's client is not changed |
| Ollama's cache count | `prompt_eval_cached_count` shown in `outpostChat/CompareView.tsx`, `agents/ContextInspector.tsx`, `GatewaySend.tsx` | How many prompt tokens Ollama read from its cache | Not explained from the inside | Section 5 (a changed prefix) is the inside view; the guide links it |
| Map cards | `web/src/features/map/patterns.ts`: `kv-cache` (runs, Explore), `prompt-caching`, `batched-serving` (**missing**: "The lab writes each reply on its own"), `latency` | Patterns and where the lab shows them | Batching and constrained decoding have nowhere to point | `kv-cache` and `prompt-caching` gain this page; `batched-serving` becomes partial (static batching measured, continuous batching not); a new card `constrained-decoding` |
| Glossary | `docs/glossary.md` has Key-value cache, Greedy, Temperature, Top-k, Softmax, Logit, Entropy (attention entropy), Seed, Surprise, Bit, Throughput, Time to first token, Latency, Padding (scratch encoder), Continuous batching, Prompt caching, Structured output, Schema, Hardware threads, MPS, JSON lines | | No Top-p, Constrained decoding, Prefill, Static batching, Load average, Distinct-n, Repeated n-gram share | Added in phase 5; Padding and Entropy widened |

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

New glossary entries (phase 5), each one sentence or two, with this guide:

- **Prefill**: the first step of a reply, which runs every prompt position through the
  model and fills the cache. **Decode step**: each later step, one new position.
- **Top-p (nucleus sampling)**: keep the smallest set of likeliest tokens whose
  probabilities add up to at least `p`, and draw from those.
- **Static batching**: several prompts run through the model as one batch from start to
  finish; a finished reply's row keeps being computed until the last reply ends.
- **Constrained decoding (grammar-constrained decoding)**: before each draw, give every
  token the grammar would not allow a score of minus infinity, so it can never be drawn.
- **Allowed set**: the tokens the grammar allows at one step.
- **Load average**: what `os.getloadavg()` returns, the operating system's averages over
  1, 5 and 15 minutes of how many processes were running or waiting to run (wording to be
  read in Python's and macOS's documentation and quoted with a date, phase 6).
- **Distinct-2**: of all the pairs of neighbouring tokens in a set of replies, the share
  that are different from each other.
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

A page in the "Going deeper" group (decision 1). Nine numbered sections; each section's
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
scores one row). The person steps through it with Next/Back or the arrow keys; each box
shows that step's real numbers from section 3's record: positions computed, the shapes
(`(1, H, T, D)` against `(1, H, 1, D)` for the new keys), and the step's measured forward
time. The idea: the cache does not skip attention over the past; it skips recomputing the
past's keys and values. Table twin: an ordered list of the boxes with the same numbers.

**2. The first token and the second.** The person presses Measure. For prompt lengths
`P` in 8, 16, 32, ... up to `block_size − 2` (powers of two, plus `block_size − 2`), the
child writes two tokens greedily, cache on and cache off, `R = 5` repetitions interleaved
(on, off, on, off...). Shown: a line chart, prompt length across, milliseconds up, four
lines (first step with cache, second step with cache, first step without, second step
without), each point the median of the repetitions with its range as a band; and the
positions computed for each (`P`, `1`, `P`, `P + 1`). The idea: with the cache, the first
step's cost grows with the prompt and the second's barely does; without it, both grow.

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
the outside (link).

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
- **are they the same?**: each reply's tokens together against alone, and the worst gap.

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
checked". Before anything runs, a check: can this tokeniser write every character the
shape needs? If not, the page lists the missing characters and stops ("this tokeniser has
no token for `{`; no reply from this model can be JSON"). Then `S` replies (default 16)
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
allowed tokens shows how far the model was pushed.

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
| Key and value change heatmaps | 5 | For each layer and position `< P`: `max abs(k_changed − k_original)` over heads and head width, from (b)'s full cache against (a)'s | Positions before `p` are expected to be exactly 0 **(not verified: a prefill of a different length may round differently)**; the page shows what was measured |
| Reuse against rebuild | 5 | `forward_ms` of (b) and (c)'s first step, `R = 5`; positions `P` and `P − p` | `p` = 0: nothing to reuse, said |
| Tokens a second in total | 6 | `B × N` new tokens over the wall time from the first forward call to the last token of the last reply, per mode | `B` = 1: both modes are the same work, said |
| Time to first token per reply | 6 | One after another: from the mode's start to that reply's first token (so it includes the replies before it); together: from the start to the batched prefill's end | — |
| Per-step wait | 6 | Together only: each decode step's `forward_ms + pick_ms` | — |
| Padding shares | 6 | Prefill: pad positions over `B × max(P_i)`; decode: masked key slots over all key slots summed over steps; uneven endings: row-steps after a row's `N_i` over all row-steps | Equal lengths: 0, shown as 0 |
| Tokens left, top probability, entropy, mass cut | 7 | From the full logits: settings applied by `inference/sampling_lab.py` (top-k, then temperature, then top-p); entropy `−Σ p ln p` over tokens with `p > 0`; mass cut is the probability (after temperature) of the tokens removed, before renormalising | Greedy: one token left, entropy 0, said |
| Distinct replies, distinct-2 | 8 | Over the `S` replies' token ids (prompt excluded): distinct sequences; distinct bigrams over `S × (N − 1)` | `S` < 2: not shown |
| Repeated 4-gram share | 8 | Per reply: 4-grams (of token ids) equal to one starting earlier in the same reply, over `N − 3`; median and range over replies. Tokens, not words: the page says the number depends on the tokeniser | `N` < 8: not shown |
| Mean surprise | 8 | Per token, `−log2 p` under `softmax(logits)` at temperature 1 with no cuts (the model's own probability), averaged over the reply; median over replies | — |
| First difference | 8 | The smallest step at which any two replies' tokens differ | All identical: "never (greedy ignores the seed)" or "never" |
| Allowed set size, allowed share | 9 | Each step: count of allowed ids; `sum(softmax(logits)[allowed])` at temperature 1 | — |
| Wanted against allowed | 9 | The five highest `softmax(logits)` ids overall, and the five highest among allowed after the mask and settings | Fewer than five allowed: all of them |
| Valid, shaped, right | 9 | Free: `json.JSONDecoder().raw_decode(reply)` from the reply's first character (a valid object followed by more text counts, so the model is not marked down for writing on); forced: `json.loads` of the whole reply. Shaped: a separate checker of keys and types, not the grammar code. Right: values equal the card's (text exactly, numbers as integers) | Own prompt: "right" is "not checked" |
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
| One token's journey, two ways | 1 | New shared `FlowDiagram` (decision 7): boxes and arrows from a list of stages, the current stage marked, keyboard step-through | Section 3's record: positions, shapes, `forward_ms` of the chosen step | Ordered list of stages with the same numbers |
| First and second step against `P` | 2 | `LineChart` with a range band | Section 2's rows | `TableScroll` table: `P`, four medians, four ranges, positions |
| Forward time against position | 3 | `LineChart`, two series | Section 3's rows | Table by position |
| Cache bytes against position | 4 | `LineChart` with a reference line for the weights' bytes | Section 4 | Per-layer table plus a by-position table |
| Key and value change | 5 | `Heatmap` (layers × positions, heat scale) with the changed position marked | Section 5 | Table of layers × positions, non-zero cells in words ("layer 0: only position 10") |
| Batching | 6 | Three `LineChart`s; `BarList` for padding shares | Section 6 | One table per chart |
| Distribution three ways | 7 | `BarList` per column; `LineChart` of cumulative probability with markers | Full logits from the route, settings in the browser | Table of the 30 tokens with model and adjusted probabilities |
| Many seeds | 8 | `BarList` per measure across settings | Section 8 | Table of settings × measures; table of replies |
| One constrained step | 9 | `FlowDiagram` (machine → allowed set → mask → settings → draw → machine) with the step's numbers; `TokenStrip` of the forced reply | Section 9 step rows | Ordered list; table of steps |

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
| `batched.py` | `batched_forward(model, idx, positions, key_mask, cache)`: embeddings with per-row positions, then for each block the model's own `ln_1`, `attn.qkv`, the scores, the causal mask **and** the key mask, softmax, `attn.proj`, `ln_2`, `mlp`, the residual adds, then the final norm and head. Each position may always attend to itself, so no row of scores is all minus infinity (a pad query's row would otherwise be NaN, and NaN values at pad positions would reach real rows through `0 × NaN`). Left padding: row `i`'s real tokens start at column `pad_i` with position 0. Only models with every switch on except `tie_weights`/`use_position` either way are accepted; others are refused by name (their forward differs, and Explore covers them) |
| `sampling_lab.py` | `top_p(probs, p)`: sort by probability (ties by logit then id, as `sampling.candidates` orders them), keep through the first token at which the running total reaches `p`, zero the rest, divide by the kept total; `apply(logits, temperature, top_k, top_p)`: `sampling.adjust` then `top_p`; the seed sweep and its measures |
| `json_grammar.py` | A JSON recogniser as an explicit pushdown machine: a state and a stack, `feed(state, character) -> state or DEAD`, `complete(state)`, `shortest_completion(state)` (the characters that would close it). Shape mode: keys fixed in order, values text (printable ASCII without `"` or `\`, at most 40 characters), whole number (optional `-`, no leading zero, at most 9 digits) or `true`/`false`; no whitespace. "Any object" mode: objects, arrays, text, numbers, `true`/`false`/`null`, depth at most 4, one optional space after `:` and `,`. Bounded so every reply can finish |
| `constrained.py` | The allowed set (each token's text fed through the machine from the current state, along a trie of the vocabulary's texts so shared beginnings are fed once); the mask (`-inf` for every id not allowed, added to the logits); the budget rule (when the steps left are no more than the shortest completion, only tokens that shorten it are allowed); the feasibility check; the free and forced loops; the separate shape and value checkers. BPE tokens are fed as their bytes (UTF-8 JSON restricted to ASCII, so any byte of 128 or more is refused); character and word tokens as their text; the unknown token never |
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
- **Shared component** `web/src/components/FlowDiagram.tsx` (decision 7), with its test.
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

## Outside claims (to be read and quoted with a date in phase 6; none on the page before)

- What `os.getloadavg` reports (Python's documentation; macOS `getloadavg(3)`).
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
2. **Batched generation: the model file or the lesson's own forward.** (a) Add a padding
   mask and per-row positions to `GPT.forward`; (b) `inference/batched.py` calling the
   model's own modules, held equal to `GPT.forward` by tests. **Taken: (b).** `gpt.py` is
   the file every screen and every excerpt reads; a change there reaches Explore, Chat, the
   Microscope, training and the edge bench, while a mismatch in (b) fails one test file.
   The cost is a second forward pass to keep in step, which the equality tests guard.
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
7. **A shared `FlowDiagram` component.** (a) New shared component; (b) copy Explore's
   `LoopDiagram`. **Taken: (a)**, since both diagrams here and the other `lab-asr` designs
   want boxes and arrows; if another design of the epic has already specified one, phase 5
   uses that instead.
8. **Greedy for batching.** Section 6 writes greedily so "together" and "alone" can be
   compared token for token without one seed stream per row. **Taken.**

## Phases (each one builder and one reviewer)

1. **The cache, measured (server core, in process).** `cache_lab.py`; first and second step
   against `P`; one reply both ways with `forward_ms`/`pick_ms`, positions, bytes and the
   worst gap; the changed prompt (a), (b), (c) and its differences. Tests on random Tiny and
   Small GPTs built in the test: tokens equal to `sampling.generate` for the same seed;
   bytes equal the `kinds/memory.py` formula for every preset; positions as counted by
   `GenStep`; layer 0's keys differ only at `p` and deeper layers' at every position from
   `p`, by an amount above a stated floor; (c)'s first-token logits within 1e-5 of (b)'s on
   the CPU (the bound justified in the test by the probe's 1.5e-6); the package in
   `test_docs.py`'s teaching lists. Measures each section's worst case on the owner's Mac
   for the time limits. No routes.
2. **Batching and sampling (server core).** `batched.py` (equal to `GPT.forward` at `B` = 1
   within 1e-5; each padded row's logits equal to the same prompt alone within 1e-5 at every
   step; no NaN with a pad query row; refused switches named), the batch measures;
   `sampling_lab.py` (`top_p` edge cases: `p` = 1 keeps all, a tie at the cut, greedy; the
   sweep's measures on hand-made token lists); the distribution's arithmetic.
3. **Forced JSON (server core).** `json_grammar.py` (every prefix of 500 valid documents
   accepted, made by `json.dumps` from a seeded generator; mutations rejected; the shortest
   completion always reaches a document `json.loads` accepts); `constrained.py` (on
   character, word and BPE tokenisers built in the test: every forced reply passes
   `json.loads` and the shape checker; the budget rule never cuts off a reply when `N` is at
   least the shortest document; the feasibility check names missing characters);
   `cards.py`; `ollama_json.py` against the agents lab's fake Ollama.
4. **The child, the service, the store and the routes (server).** `protocol.py`,
   `worker.py`, `host.py` (real children in tests, Stop, limits), `service.py` and its
   wiring in `app.py` with the edge bench and Model tree, `store.py`, `routes.py`, the
   deletion kind and Storage row, reset; the fixture test writing
   `inferenceFixture.json`. Server tests run again under `scripts/server-tests-py313.sh`.
5. **The screen (web).** The feature folder, `FlowDiagram`, `samplingMath.ts` and its drift
   test, the controls registry, glossary entries, Map cards, every state, keyboard and 390 px;
   one end-to-end spec on its own port (a random-weight GPT run made by the test harness,
   no Ollama).
6. **Real runs and the guide (needs a quiet machine and a real trained run).** Each section
   measured on the owner's Small and Medium runs on CPU 1 and 4 threads and MPS, with the
   load recorded; Ollama's row with `qwen3:0.6b`; the guide `inference-internals.md` written
   from those records only; screenshots; the outside claims read and quoted with dates (or
   dropped). Any sentence the measurements do not support is removed, including any in
   this design.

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
- Whether positions before a changed token have exactly zero difference in their keys.
- The mask's cost per step on a BPE vocabulary, and whether a word tokeniser can write JSON.
- How much of the first repetition in a new process is one-off work.
- MPS behaviour of every section (nothing was run on MPS).
- Every outside claim listed above.
