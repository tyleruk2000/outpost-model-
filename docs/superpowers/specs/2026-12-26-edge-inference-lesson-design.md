# Industry track: running a model close to the person (speed, size and quality)

Draft for the owner, ticket `lab-4gh.9` (epic `lab-4gh`, the industry track). Written 26
December 2026 by a design agent with the owner away and no network connection. Calls made
for him are marked **(call)** and listed under "Decisions for the owner" with the options,
a recommendation and the reason. Statements about the lab were read in the code on `main`
at `f1ab4991`. Statements about outside products could not be checked (no page was
opened) and are marked **(not checked)**; none may reach a page until a networked session
reads its source (phase 5). The teaching standard is the epic's (`lab-sf8`, carried by the
[industry track design](2026-12-25-industry-track-design.md)); the form follows the two
designs of the same day, [an agent that sleeps](2026-12-26-agent-as-an-actor-design.md)
and [MCP on both sides](2026-12-26-mcp-both-sides-design.md).

## Intent

The owner's idea (26 December 2026): an edge-inference lesson on the person's own trained
models: time to first token, cold start, quantisation and model size against quality. He
wants it partly to show that he understands what running a model close to the person, as
an edge network does, costs and what it buys.

**Who uses this outside the lab, before any term.** A developer adding a small model to
something people use: a notes app that suggests how a sentence goes on, a form that fills
in a field, a game character that answers. They must decide where the model runs: on the
person's own device, on a server in a city near them, or in one large data centre far
away. Each place changes three things the person feels or the developer pays for:

1. **How long the person waits** before the first word appears, and how fast the rest
   comes. Part of that wait is the distance to the machine; part is the machine's own
   work.
2. **What the first request after a quiet spell costs.** A machine that has not got the
   model in memory must start a program, read the file and set the model up before it can
   answer. A machine close to the person is one of many such machines, so each one is
   quiet more often (reasoning, not measured).
3. **How much of the model fits.** A device or a small server has less memory and slower
   processors than a data centre, so the model is often made smaller: fewer layers, or the
   same layers stored with fewer bits. Smaller can mean worse answers, and how much worse
   has to be measured.

**The real problem this solves in the lab.** The lab already times every Chat reply and
already stores 8-bit and 4-bit copies of a fine-tune on the Model tree, but no screen puts
these together on one model, nothing measures a start from nothing, nothing runs a smaller
model *in* its smaller number format, and nothing says which part of a wait the lab can
measure on one Mac and which it cannot. This lesson does that, on a GPT the person
trained.

## What exists today (read in the code at `f1ab4991`)

| Part | Where | What this lesson takes from it |
| --- | --- | --- |
| The person's models | `server/modellab/model/gpt.py` (`GPT`, `PRESETS`: Tiny 2 layers × 64 wide, context 64; Small 4 × 128, context 128; Medium 6 × 288, context 256) | The models measured. Every layer the size depends on is an `nn.Linear` (`qkv`, `proj`, `fc`, `proj`, `head`) or an embedding table. |
| Saved formats | `training/loop.py` `_save_tensors` (`torch.save` of a dict), `storage.py` (`checkpoints/step_N.pt`, `snapshots/step_N.pt`), `kinds/gpt_kind.py` `_step_bytes` | A full checkpoint holds the weights and AdamW's two averages ("3 * weights" plus fixed bytes); a snapshot holds the weights only; both carry the frozen tokeniser. What a person would ship is the weights, not the training file: the lesson shows both sizes. |
| Loading a step | `kinds/gpt_kind.py` `load_verified_gpt` (CPU, checks the run's recorded input evidence and the architecture settings), `kinds/registry.py` (keeps the two most recent adapters in memory) | Opening a step exactly; the registry's cache is why Chat's second reply is "cached". |
| Chat timing | `chat/measurements.py` `ReplyMeasurement` (opt-in **Measure native inference for new replies**): `model_load` (`loaded` or `cached`), `model_load_ms`, `token_preparation_ms`, `time_to_first_token_ms`, `later_tokens_wall_ms`, `process_cpu_ms`, sampled RSS with its peak, and whether training or the knowledge lab overlapped; `web/src/features/chat/GenerationSpeedPanel.tsx`, `generationSpeed.ts` | The meanings and wording of time to first token and later tokens per second, and the overlap flags. Chat runs on the CPU only (`DEVICE = "cpu"` in `chat/routes.py`). |
| Step times | `model/sampling.py` `generate` (each `GenStep` carries `ms`; temperature below `GREEDY_BELOW` is greedy) | The same sampler, greedy, so two number formats can be compared token by token. |
| Teaching quantiser | `model/quantise.py` (excerpt `quantise_affine`): per-row affine 8 and 4 bits, NumPy, packed two per byte at 4 bits; its docstring says it turns the codes back into 32-bit weights before the model runs | The storage-only variants. It saves file space, not memory or time, and the page says so, as the Model tree guide does. |
| Model tree | `model_tree/build.py` (`_quantised_model`, `held_back` with `estimate_loss` on the run's own evaluation windows, `_max_logit_difference`), `model_tree/files.py` (safetensors by hand; dtypes `F32` and `U8` only), `docs/concepts/model-tree.md` (one tree measured 6 December 2026: 116,320 B at 32 bits, 38,758 B at 8, 24,934 B at 4; held-back loss 3.0756, 3.0761, 3.0782) | The quality measures and the file writer. The tree works only from a native fine-tune; this lesson works from any saved GPT step. |
| Held-back text for any GPT run | `training/one_step.py` calls `training/worker.py` `prepare_inputs(data_dir, config)`; `training/loop.py` `estimate_loss` (`EVAL_BATCHES = 20` and `EVAL_SEED_OFFSET` from `training/lesson.py`) | The run's own held-back windows, so, where the run recorded an evaluation at that step (every `eval_interval` steps and the last), the 32-bit loss is compared with it, within a tolerance the test states if the run evaluated on another device (a check, as the tree's test does with a 1e-6 tolerance on the CPU). |
| Child processes | `child_exchange.py` `exchange` (`on_ready` after a ready byte, start-up deadline, the whole group killed on every path, `THREAD_LIMITS` set to one thread); `inspect/model_debugger_process.py` (the parent reads the save and sends it as bytes; its comment cites the continued-training proof's child start (lab-l23), Python and PyTorch importing, at "3 to 6 seconds on the owner's Mac under a load average of 30 to 56 on 25 December 2026") | Each cold start is a real new process; the parent reads the file and the child never opens the data folder. |
| Devices | `config.py` `pick_device` (`mps`, else `cuda`, else `cpu`); `hardware.py` `_mps_gpu` (`torch.mps.current_allocated_memory`, `driver_allocated_memory`, `recommended_max_memory`) | MPS memory figures for the MPS variant; CPU memory from `psutil` and `resource.getrusage`. |
| Ollama | `knowledge/ollama.py` (`METRICS`: `prompt_eval_count`, `eval_count`, `total_duration`, `load_duration`, `prompt_eval_duration`, `eval_duration`; `/api/show` details `parameter_size`, `quantization_level`); `outpost_chat/replay.py` `_memory` (`/api/ps` `size`, `size_vram`) and `_warm_up` | A reference row for an outside runtime, read as Ollama reports it. On this Mac `~/.ollama/models/manifests/registry.ollama.ai/library/qwen3/` holds `0.6b` and `1.7b` (listed, not run). |
| GGUF export | `examples/standard_tools/chat_export/` and `runtime/chat_export/toolchain.json`: F16 GGUF of a tuned Qwen3-0.6B through llama.cpp's converter at tag v1.1.1; the reference build turns `LLAMA_BUILD_TOOLS` off; `docs/CURRENT-STATE.md`: "No quantised file (Q4_K_M) is made" | Not used: it covers Qwen only, it is source-locked, and the lab's own GPT is not an architecture llama.cpp knows. |
| MiniLM ONNX export | `embeddings/export_routes.py`, `examples/embeddings/minilm/` (ONNX Runtime `quantize_dynamic`, in its own optional environment) | Not used: an encoder that writes no text. Named in the guide as the lab's other 8-bit path. |
| Map cards | `web/src/features/map/patterns.ts`: `quantisation` (status runs), `latency` (runs), `batched-serving` (missing) | Updated to point here. |
| Glossary | `docs/glossary.md` already has Cold start, Time to first token (TTFT), Throughput, Latency, FP32, F16, Affine quantisation, Dynamic quantisation, Held-back loss, Page cache, Unified memory, Safetensors, GGUF, Q4_K_M, Greedy, Hardware threads, Logit | Linked, and Cold start widened (below). |

**What the locked dependencies hold (checked on this Mac, 26 December 2026, in the server's
own environment from `server/uv.lock`, offline):** PyTorch 2.15.0, NumPy 2.5.5, psutil
7.2.2. Not present: `torchao`, `onnxruntime`, the `safetensors` package, `bitsandbytes`.
No `llama-quantize` or `llama-cli` is on the path, and the pinned llama.cpp checkout's
`build-cpu/bin` holds libraries only. So **nothing outside PyTorch and NumPy can quantise
here, and nothing may be downloaded**. What PyTorch 2.15.0 offers, tried on this Mac:

- `model.to(torch.float16)` and `model.to(torch.bfloat16)`: the lab's GPT and `generate`
  run in both on the CPU (tried with a randomly initialised preset model).
- `torch.ao.quantization.quantize_dynamic(model, {nn.Linear}, dtype=torch.qint8)`: works
  with the lab's GPT and `generate` once `torch.backends.quantized.engine = "qnnpack"` is
  set; the default engine is `none` and the first call fails with "Didn't find engine for
  operation quantized::linear_prepack NoQEngine". `supported_engines` is `['qnnpack']`.
  It warns, word for word as printed by the installed package: "torch.ao.quantization is
  deprecated and will be removed in 2.10." (it is still present in 2.15.0), and that
  quantised tensor types "are deprecated and will be removed in a future PyTorch release".
  Which engine a Linux CPU build offers was not checked.

**Source locks.** None of the files this design edits is named in a
`runtime/*/source-hashes.json` (checked for `model/quantise.py`, `model/gpt.py`,
`model/sampling.py`, `chat/routes.py`, `chat/measurements.py`, `model_tree/build.py`,
`model_tree/files.py`, `kinds/gpt_kind.py`, `kinds/registry.py`, `child_exchange.py`,
`training/loop.py`, `training/one_step.py`, `knowledge/ollama.py`, `hardware.py`,
`storage.py`, `training/runs.py`). `training/worker.py` (where `prepare_inputs` lives) is locked by `runtime/gpt2_product/`; this design **calls**
`prepare_inputs` as `one_step.py` does and never edits it. The chat export files are
locked by `runtime/chat_export/` and are not touched. No locked edit is needed.

## Goals

1. On one saved step of a GPT the person trained, make up to six **variants**: 32-bit (as
   trained), 16-bit (F16), 16-bit brain float (BF16), 8-bit and 4-bit storage (the
   teaching quantiser), and 8-bit compute (PyTorch dynamic quantisation, where this
   computer's PyTorch has an engine for it). Save each as a weights-only file.
2. Measure each on this computer: file size; **the cold-start ladder** (a new process; a
   running process without the model; the model in memory); time to first token and later
   tokens per second over repeats; peak memory.
3. Measure each against the 32-bit model on quality: held-back loss on the run's own
   windows, how often the most likely next token is the same, the largest score
   difference, and where a greedy reply first differs.
4. Compare sizes: up to three of the person's runs on the same dataset and tokeniser
   (Tiny, Small, Medium, for example) on the same held-back windows.
5. Say plainly what one Mac cannot measure (the distance to the person, many locations,
   many people at once, another device's processor) and let the person add their own
   round-trip figure, labelled as theirs.
6. Optionally, a reference row for a small Ollama model, read as Ollama reports it, only
   when the person presses the button.

## Non-goals

Deploying anything (that is `lab-4gh.10`, train here and run there); any network request
beyond `127.0.0.1`; GGUF, llama.cpp or a Q4_K_M file; quantising a Qwen chat model or
GPT-2; training that is aware of quantisation; batching many requests (the
`batched-serving` card stays missing); money (the industry track's cost chapter);
emptying the operating system's file cache.

## Anti-goals (failure even if it works)

- A figure that reads as measured for the distance to the person, an edge platform's
  cold start or a phone's speed.
- Saying that fewer bits make a model faster without the measurement on this computer
  showing it. (A probe below found the opposite for some cases.)
- Calling the teaching quantiser's 8-bit copy an 8-bit *model at run time*: it computes
  at 32 bits.
- A quality figure for an Ollama model set beside the person's GPT as if comparable (a
  different tokeniser and different text).
- Opening the screen sends anything to Ollama or starts a process.

## Approaches considered

**Where the timing runs (call).** (a) In the lab's server process, as Chat does: simple,
but a cold start from nothing cannot happen there (PyTorch is already imported and
`registry.py` may hold the model), and setting PyTorch's quantised engine or thread count
would change the whole server. (b) **One new child process per variant per repetition,
through `child_exchange.exchange`** (chosen): the parent's clock from just before the
process starts to the child's ready byte is a real start from nothing (the interpreter,
then PyTorch and the lab's code importing); the child holds nothing else; its thread count
and engine are its own. The parent reads the saved file and sends the bytes, as the model
debugger does, so the child never opens the data folder. (c) A long-lived benchmarking
process: hides the cold start, which is half the lesson.

**Which quantisation (call).** (a) The teaching quantiser only: exists, but measures file
size alone. (b) **PyTorch casts and dynamic quantisation beside the teaching quantiser**
(chosen): F16 and BF16 compute in 16 bits, dynamic int8 computes its matrix products in 8
bits, and the teaching quantiser shows what the stored codes look like; together they
separate "smaller on disk" from "smaller and different while running". (c) llama.cpp:
nothing on the machine can do it for the lab's GPT, and a build or download is ruled out.

**Where it lives (call).** (a) A tab on Chat; (b) a section of the Model tree; (c) **a
screen of its own, `/edge`, in Build with models** (chosen): it works from any saved GPT
step, not only a fine-tune, and it needs room for the ladder, the variants and the honest
"what one Mac cannot show" panel. Chat's Generation speed and the Model tree link to it
with the run preserved.

## Words used

Before terms, the page says "where a model runs, how long the person waits, what the
first request after a quiet spell costs, and what shrinking it changes". Then:

- **Edge** (new glossary entry, "Edge inference (edge location)"): running a model on
  machines close to the people using it, on their own device or in a data centre in a
  nearby city, rather than in one central place. The page states it as the general idea;
  any provider's description is a sourced quotation.
- **Variant**: one copy of the same trained model in a different number format.
- **Cold start** (existing entry, widened; its present sense, a new process or a new
  instance of a service, and the Agents lab's measured wake stay, since the gateway and
  train-here-run-there drafts use it as it is): the lesson's three rungs. **New process**: from
  starting the program to it being ready (the interpreter and imports). **Loaded process**:
  a running process that must read the file and build the model. **Warm**: the model is
  already in memory.
- **Time to first token**, **throughput** (later tokens per second), **latency**: the
  existing entries.
- **BF16 (bfloat16)** (new entry): 16 bits with FP32's range and fewer digits.
- **Storage-only quantisation** against **compute quantisation**: whether the small
  numbers are turned back into 32-bit numbers before the model runs.
- **Top-token agreement** (new entry): the share of held-back positions where two variants
  give the same most likely next token.
- **Round trip** (new entry, "Round trip (round-trip time)"): the time for a request to
  reach a machine and the first reply to come back over the network; not measured here.
- **Resident memory** (new entry, "Resident memory (resident set size, RSS)"): the memory
  a process holds in physical memory, as the operating system reports it.

## What the person sees (`/edge`, "Speed, size and quality")

**1. Where a model can run** (text and one diagram before any control). The notes app
example (below) in three places: on the device, in a nearby city, in one central region.
SVG diagram with a text alternative and a table twin, labelled **illustration**: each
place drawn with what this lesson can measure on it (the machine's own work, on this Mac)
and what it cannot (the line to the person). A short table of what each place buys and
costs, every row marked **reasoning, not measured** or with a sourced quotation:

| | On the device | A nearby data centre | One central region |
| --- | --- | --- | --- |
| Network round trip | None | Short (not measured here) | Longer (not measured here) |
| Who pays for the machine | The person | The provider, per location | The provider, in one place |
| How big the model can be | What the device holds | What the location's machines hold | Largest |
| How often a copy sits idle | Only when the person stops | Often, if few people are near it | Least |
| Measured on this page | This Mac stands in for it | Only the machine's own work | Only the machine's own work |

**2. Choose your model.** The person's saved GPT runs, newest finished run trained from
scratch first (the run course 2 reads); a step (the last save by default); a private run
needs the same confirmation Chat asks for. Up to three runs for the size comparison; the
list greys out runs on another dataset or tokeniser with the reason.

**3. Before you start.** The variants with their file sizes **worked out from the shapes**
before anything runs (the formulas in "Worked out before measuring"), the original save's
own size (a full checkpoint is about three times the weights), the total disk the bench
will write, and the settings: device (CPU; MPS where present), threads (1 or 4)
**(call)**, the prompt (the first 32 tokens of the run's held-back text by default
**(call)**, or text the person types, encoded with the run's tokeniser), 64 new tokens,
greedy. **Start** runs everything; **Stop** kills the current child and keeps nothing
half-made.

**4. The cold-start ladder** (diagram and table). Three rungs per variant, each the median
and the range of its repetitions. The ladder follows what the code does (settled by the
builder, 26 December 2026): the parent reads the variant's file before it starts the
child; the child imports, writes its ready byte, and only then receives its request and
the file's bytes on its pipe (`child_exchange` sends nothing before the ready byte); it
builds the model from those bytes, makes its first token, then drops the model and builds
it again from the bytes it still holds, and finally makes its warm replies.

```text
parent: read file ─► start process ─► ready byte ─► bytes received ─► model built ─► first token ─► (drop, build again) ─► first token ─► warm replies
        |<─ file read ─>|<── new process ──────>|
                                                 |<── first load in a new process ─────────>|
                                                                                             |<── loaded process ──────────────────>|
                                                                                                                                     |<─ warm ─>|
```

- **New process** (parent's clock): from just before the process starts to its ready byte.
- **File read** (parent's clock): reading the variant's file into memory, before the process
  starts; after the first bench usually from the operating system's page cache.
- **Bytes received** (child's clock): from writing the ready byte to holding the whole
  request and file; a copy through a pipe on one machine, shown so it is not hidden in
  another rung.
- **Loaded process** (child's clock, plus the parent's file read): a process that has
  imported everything builds the model again from bytes already in memory and makes a
  first token; the page shows it as that measured build and first token plus the measured
  file read, labelled as a sum of two measurements, because a real process that stays up
  would read its file itself.
- **Warm**: first token and later tokens from a model already built and already used.

The page draws the rungs to scale for the selected variant (a bar per rung, values
printed, a table twin), then says which rung dominates.

**5. Speed and memory by variant.** One row per variant: file bytes (measured), worked-out
bytes, time to first token warm, later tokens per second warm, cold start from a new
process, from a loaded process, peak resident memory, and on MPS the MPS driver's
figures. A variant this computer cannot run says why ("PyTorch here has no engine for
8-bit matrix products") instead of a blank.

**6. Quality by variant**, against the 32-bit model on the same windows: held-back loss
(and, where the run recorded an evaluation at that step (every `eval_interval` steps and the last), the 32-bit loss is compared with it, within a tolerance the test states if the run evaluated on another device), top-token agreement, largest score difference, and the greedy reply of each
variant with the first differing token marked. With the run's dataset or tokeniser gone,
this section says "Not available: the held-back text this run trained against is no longer
in the lab" and the speed sections still work.

**7. Size against quality** (with two or three runs). Parameters, file bytes, warm time to
first token, later tokens per second and held-back loss on shared windows (the shortest
context of the chosen runs) **(call)**, with a scatter of bytes against loss (axes,
units and the source of each point printed; table twin).

**8. Near or far: what one Mac cannot show.** A table, each row labelled:

| Part of the person's wait | Here | Label |
| --- | --- | --- |
| The model's own work (first token, later tokens) | From section 5 | Measured, this Mac |
| A cold start, if the copy was idle | From section 4 | Measured, this Mac, Python and PyTorch |
| The lab's own HTTP and the browser | One reply through Chat's route, timed in the browser and on the server | Measured, over `127.0.0.1` |
| The network between the person and the machine | A field: "Your round trip in milliseconds, and how you measured it" | Your figure (kept in this browser tab only) |
| Waiting behind other people's requests | Not measured: the lab answers one request at a time | Unavailable |
| A phone's or another device's processor | Not measured | Unavailable |
| An edge platform's own start (its runtime, fetching the model) | Not measured; `lab-4gh.10` would measure one | Unavailable |

With a round trip typed, the page adds it to the measured times to show "the wait for the
first token if the machine were that far away", labelled **worked out from your figure and
this Mac's measurement**. Without one it shows nothing in that row but the field.

**9. An Ollama model for reference** (optional, collapsed). **Time one reply in Ollama**
with a model from Connect (for example `qwen3:0.6b`): whether it was already loaded
(`/api/ps` before the call), `load_duration`, `prompt_eval_duration`, `eval_count` over
`eval_duration`, `size` and `size_vram` from `/api/ps`, `parameter_size` and
`quantization_level` from `/api/show`, each labelled **reported by Ollama**. No quality
figure; the page says why.

**10. Read it** (progressive disclosure): the saved `bench.json`, the exact request sent to
each child, the excerpts (`quantise_affine`, new `edge_variants`, `edge_ladder`), and a
`curl` command that starts the same bench through the lab's own route.

## One worked example, end to end

**The person and the question.** A small team is adding "suggest the rest of the sentence"
to a notes app that works offline. They have one model: the person's Small GPT trained in
course 2 on the built-in sample ("Being ready", `server/modellab/datasets/sample.txt`:
19,779 characters, 57 distinct; the character tokeniser makes 58 tokens of it, checked on
26 December 2026). They ask: can it run on the device, how long will the first suggestion
take, what does the first suggestion after the app wakes cost, and can we ship it at 8 or
4 bits without worse suggestions?

| Stage | Source | Operation and why | Output | Next consumer |
| --- | --- | --- | --- | --- |
| Choose | The run's saved last step | The person picks it; the server opens it with `load_verified_gpt` | 817,152 parameters (worked out: Small, vocabulary 58) | Variants |
| Variants | The 32-bit weights | Cast to F16 and BF16; teaching quantiser at 8 and 4 bits; dynamic int8 if an engine exists; each written to `<data>/edge/<bench>/` | Six files; worked-out bytes in the next table | Ladder, quality |
| Ladder | Each file's bytes | For each variant, three new processes: the parent reads the file, then times start to ready; the child times receiving the request and bytes after its ready byte, building the model and the first token; then drops the model and builds it again from the bytes it holds (loaded process, shown with the parent's file read added); then five warm replies | Medians and ranges per rung | Speed table |
| Speed | The children's reports | Medians of time to first token and later tokens per second, peak resident memory | One row per variant | Near or far |
| Quality | The run's held-back windows | Each variant on the same 20 windows; the 32-bit loss checked against the run's recorded validation loss where one exists at that step; top-token agreement; largest score difference; greedy reply compared | One row per variant | Decision |
| Near or far | Speed table, the person's typed round trip | Adds the round trip to the measured first-token time | "If the machine were that far away" row | Decision |
| Decision | All of it | The team reads off whether 8-bit storage is worth it (smaller download, same speed) and whether F16 or int8 compute changes the speed on this processor | A sentence the person writes in their notes (not stored) | Size comparison |

**Worked out before measuring** (exact for Small with vocabulary 58, computed on 26
December 2026 from the shapes with PyTorch's `meta` device; a saved file adds its header):

| Variant | Rule | Bytes of numbers | Label |
| --- | --- | ---: | --- |
| 32-bit | 4 × 817,152 | 3,268,608 | Worked out |
| F16 or BF16 (whole model cast) | 2 × 817,152 | 1,634,304 | Worked out |
| 8-bit storage | per 2-D matrix: rows × columns + 5 bytes a row (scale and zero point); 1-D at 4 bytes | 861,858 | Worked out |
| 4-bit storage | per 2-D matrix: rows × ⌈columns ÷ 2⌉ + 5 bytes a row; 1-D at 4 bytes | 456,738 | Worked out |
| 8-bit compute | PyTorch's own packed format | Measured only | — |
| The run's full checkpoint | about 3 × the weights, plus the tokeniser and evidence (`_step_bytes`) | From the run's file | Measured |

Everything else in the example is the path the code takes, not a value. Phase 6 records one
real run of it on the owner's Mac and the page's example then shows those numbers, labelled
"recorded on the owner's Mac, [date]", beside the person's own bench.

## What is measured, how, and how it is labelled

| Shown | How | Label |
| --- | --- | --- |
| New-process start | Parent: `time.perf_counter()` just before `Popen` to the ready byte (`on_ready`); the child writes ready after `import torch` and the lab's modules | Measured |
| File read | Parent: time to read the variant's file into memory, before the child starts (after the first bench this is usually served from the operating system's page cache, which the lab cannot empty; said on screen) | Measured |
| Bytes received | Child: from writing the ready byte to holding the request and the file's bytes from its pipe | Measured |
| Model built | Child: bytes to tensors, `GPT(...)`, `load_state_dict`, `.to(device, dtype)`, `eval()`; for int8 compute, the quantised modules rebuilt from their saved state | Measured |
| First token | Child: from calling `generate` to its first `GenStep`; on MPS, the first call includes PyTorch's own first-use work, so cold and warm are shown apart | Measured |
| Later tokens per second | Child: (tokens − 1) over the time from the first to the last `GenStep`, as `generationSpeed.ts` defines it | Measured |
| Repetitions | 3 new processes per variant, 5 warm replies in each (`call`) | Median and range of the measured values |
| Peak resident memory | Child: `resource.getrusage(RUSAGE_SELF).ru_maxrss` (bytes on macOS, KiB on Linux) and `psutil` RSS after imports, after the bytes are received and after the model is built; the last less the one before is shown as "what the model added" (so the file's bytes the child holds are not counted as the model; phase 2 review) | Measured |
| MPS memory | Child: `torch.mps.current_allocated_memory()` and `driver_allocated_memory()` after building | Measured; unified memory may be counted twice if added to RSS, said on screen |
| Processor time | Child: `time.process_time()` beside wall time per rung | Measured |
| Conditions | `os.getloadavg()` before and after (the bench and each repetition), thread count, device, PyTorch and Python versions, `platform.machine()`, whether a lab training run or knowledge job was active (the overlap flags Chat already uses; for each repetition, read just before and after it, and for the bench, seen at any stage) | Recorded with every bench and every repetition |
| File sizes | `stat` of each written file | Measured; beside the worked-out figure |
| Held-back loss | `estimate_loss` on the run's own windows (`EVAL_BATCHES` 20, seed plus `EVAL_SEED_OFFSET`), run in the quality child at each variant's own number format on the CPU | Measured; the 32-bit figure checked against the run's record where it has one |
| Top-token agreement, largest score difference | Every position of the same windows, each variant against 32-bit | Measured |
| Greedy reply | 64 tokens from the same prompt at temperature 0; first differing position | Measured |
| Size comparison loss | Shared windows: 20 batches of 8 at the shortest chosen context, from the first run's held-back split | Measured; labelled "shared windows, not the runs' own" |
| Ollama row | Ollama's own fields, `/api/ps`, `/api/show` | Reported by Ollama |
| Through the lab's HTTP | One Chat reply with inference measurements on: the browser's `performance.now()` from sending to the first token event, beside the server's `time_to_first_token_ms` | Measured, loopback only |
| Round trip | Typed by the person with how they measured it | Your figure |
| Places, distances, the buys-and-costs table | Authored | Illustration or reasoning |

### Design-time probes (not evidence; not shown on the page)

To choose the settings above, the design agent ran short probes in the server's
environment on the owner's Mac on 26 December 2026, with **randomly initialised** preset
models, not trained ones, while about ten other agents worked (load average 34 to 52).
They are recorded here only as reasons for the calls, and phase 6 replaces them with real
measurements.

- A fresh Python process took 0.9 to 1.8 s to import PyTorch. The model debugger's comment cites 3 to 6 s for the continued-training proof's child start (lab-l23) under similar load on 25 December. **So the
  new-process rung will dominate on this machine; the page must show it to scale.**
- Small, CPU, 1 thread, 32-bit: first token 23.8 ms on the first call in the process and
  1.2 ms on the second; later tokens about 1,100 to 1,500 a second. With 8 threads under
  this load: 73 to 100 a second. **So threads default to 1 and the load average is
  recorded.**
- Small on MPS: the first call's first token took 1,168 ms, the second 9.0 ms; later
  tokens 74 to 80 a second, slower than the CPU for a model this small. **So cold and warm
  are separate rungs and MPS is offered, not assumed better.**
- Medium, CPU, 1 thread: 32-bit later tokens 514 to 619 a second; F16 722 to 837;
  dynamic int8 499 to 524. On one feed-forward block alone (288 → 1,152 → 288, one token)
  32-bit took 44.5 µs, F16 475.6 µs, BF16 1,247.1 µs and dynamic int8 374.6 µs a call.
  **So fewer bits did not mean faster on this processor in every case; the lesson must
  measure, not assume.**
- Medium state dictionaries saved with `torch.save`: 32-bit 24,377,535 B, F16 12,201,471 B,
  dynamic int8 6,499,071 B.

### Limits, measured (phase 1 builder, 26 December 2026; settles the reviewer's point on the 60 s limit)

The draft's 60 s work limit was sized for one timing child, not for a quality pass. To set
the quality child's limit, a Medium GPT (6 × 288, context 256, batch 32, character
tokeniser on the built-in sample, 6,085,440 parameters) was trained for 20 steps on the CPU
in a scratch folder outside the owner's `data/`, and the quality child's work was timed in
one process at one thread on the owner's Mac (PyTorch 2.15.0, Python 3.15, load average
50 to 97 while about ten other agents worked): 20 held-back windows of 32 × 256 (163,840
positions) through the 32-bit model and each variant, plus a 64-token greedy reply. Wall
seconds for the pair (32-bit plus variant; the 32-bit row is the 32-bit model twice), with
processor seconds in brackets:

| Variant | Wall s | Processor s | Held-back loss |
| --- | ---: | ---: | ---: |
| 32-bit | 53.6 | 36.4 | 2.956920 (the run's recorded 2.956920, equal) |
| F16 | 157.8 | 138.9 | 2.956923 |
| BF16 | 251.4 | 169.2 | 2.956863 |
| 8-bit storage | 109.9 | 34.5 | 2.956946 |
| 4-bit storage | 110.6 | 38.4 | 2.961572 |
| 8-bit compute (dynamic) | 120.3 | 61.7 | 2.957080 |

These are evidence for limits only, not lesson figures (random-like weights after 20
steps, a loaded machine). So a BF16 pass on a Medium model takes about four minutes here,
not one, and the limit grows with the work: `bench.quality_limit` is 60 s plus positions ×
parameters × (the variant's rate + the 32-bit rate) × 8, with each rate the processor
seconds per position per parameter above, rounded up (32-bit 2.0e-11, F16 1.3e-10, BF16
1.6e-10, 8-bit storage 2.0e-11, 4-bit storage 2.1e-11, dynamic 8-bit 4.5e-11). Wall time
was up to 2.9 times processor time at this load; the margin of 8 allows about 2.75 times
more. A BF16 Medium pass at batch 32 gets about 25 minutes; a pass whose limit would pass
30 minutes (BF16 Medium at batch 64 or more) is not run, and its row says why. The whole
quality bench of one Medium model took about 13 minutes of work here. The timing child's
limit (phase 2) is to be set the same way, from its own measurement.

The same Medium weights' held-back loss on MPS differed from the CPU's by 1.2e-8, so a run
that evaluated on another device is checked within 1e-4 (CUDA not measured); a run that
evaluated on the CPU within 1e-6, as the Model tree's test. (Tightened in phase 2: next
section.)

### Limits and tolerances, measured (phase 2 builder, 26 December 2026)

The phase 1 reviewer measured a narrow model with a long context (width 32, context 1,024)
at 25.5 s of processor time against an 88 s limit, about 3.5 times where the formula meant
8: the rate counted parameters only, and attention's cost grows with heads and context,
not parameters. Re-measured on the owner's Mac (PyTorch 2.15.0, one thread, load average
10 to 13 on 12 cores while other agents worked; randomly initialised models, since the work
does not depend on the weights): each variant's processor time per position on ten shapes
(width 32 at context 1,024 with 1, 4 and 8 heads; width 128 at 1,024; Tiny; Small; Medium;
4 × 384 at context 64; vocabularies of 58 and 4,096). At the same parameters and context,
8 heads cost 7.8 times 1 head (32-bit, 0.25 s against 1.97 s), so the cost per position is
now `a × parameters + b × layers × heads × context + c × vocabulary + d × layers × context
× width` (the weights' products; the attention scores, each scaled, masked and softmaxed;
the scores over the vocabulary; attention's own products). The four rates per variant were
fitted, raised until no shape was under-predicted (by at most 1.34 times) and rounded up;
they are in `bench.QUALITY_RATE`. BASE (60 s) and MARGIN (8) stay. Checked through real
quality children (20 windows, the variant against the 32-bit model, load average 31 to 58),
the limit's work before the margin over the child's measured processor time was:

| Shape | 32-bit | BF16 | 8-bit compute |
| --- | ---: | ---: | ---: |
| 4 × 32, context 1,024, batch 8 | 1.10 (12.0 s, limit 166 s) | 1.09 (35.5 s, limit 368 s; the old limit was 80 s, wall 78 s) | 1.08 (22.8 s, limit 257 s) |
| 4 × 384, context 64, batch 32 | 1.62 (2.3 s) | 1.20 (28.6 s) | 1.27 (11.0 s) |
| Medium, batch 8 | 1.40 (3.5 s) | 1.08 (36.2 s) | 1.21 (12.4 s) |

So every limit is at least 8.6 times its child's processor time plus BASE.

The timing child's limit (`bench.timing_limit`) counts steps of `generate`: two first tokens
and five replies of 64 tokens, each step at most a window of the prompt and the tokens so
far (never more than the context) through the model at the same rates, plus a fixed cost a
step (`STEP_SECONDS`: 3 ms on the CPU, 30 ms on MPS, from up to 2.1 ms and 26 ms measured),
times MARGIN 8, plus BASE 60 s. Of 39 timing children on five shapes (CPU and MPS, load
average 24 to 56) each finished in under an eleventh of its limit.

**The recorded-loss check (phase 1 reviewer's point).** 1e-4 would miss a fault of about
1e-5 (one wrong window in 640). Measured on 20 models (Tiny, Small, Medium, the narrow-long
and wide-short shapes, two seeds, vocabularies 58 and 4,096): on the CPU at 1, 4 and 8
threads `estimate_loss` and the bench's child gave the same number exactly whenever a batch
was computed whole, so a run that evaluated on the CPU must now match **exactly**. When the
child computes a batch in chunks (large vocabularies) the largest difference was 4.3e-8 of
the loss, and MPS against the CPU 4.4e-8 of the loss; both are bounded by four float32
rounding steps of the loss (4 × 2⁻²³ of it, 1.4e-6 at a loss of 3, about ten times the
largest measured). That finds a fault that moves the mean loss by more, such as one wrong
window among 640 whose own loss moved by more than about 0.001; it cannot find a smaller
one. CUDA and runs that record no device were not measured and keep 1e-4, and the check
says so (`tolerance_basis`). (Phase 2 review, 26 December 2026: all of this was measured with one PyTorch build on
macOS on Apple silicon, so exact and the measured bound apply only where the run's
`environment.json` records the bench's PyTorch version, operating system and processor
type, and either the same thread count or the Mac where 1, 4 and 8 threads were measured;
otherwise, as for a run made before that record existed, the bound is 1e-4, labelled not
measured, and `environment_matches` says which. A correct run on another build, such as
GitHub's Linux runner at another thread count, is not reported as differing.)

## Quality: which evaluation the lab already has

The lab's measure of a GPT's quality is held-back loss on the run's own validation split,
on the same windows every evaluation uses (`training/loop.py`), and the Model tree already
uses it before and after its 8-bit and 4-bit copies. This lesson uses exactly that, plus
the tree's largest-score-difference measure, plus two that a person can read without
knowing what a loss is: top-token agreement and the greedy reply side by side. It does not
invent a new score or ask a model to judge. A difference in loss in the third decimal place
on one small model is a single measurement, and the page says that a change this small may
not be visible in the replies (and shows the replies so the person can see).

## How it fits the architecture

### Server (new package `server/modellab/edge/` unless named)

- `variants.py`: from a loaded `GPTAdapter`'s model, make each variant's state and its file
  bytes; worked-out sizes from the shapes (the formulas above, one function, tested against
  the files); int8 compute only when `"qnnpack"` or another engine is in
  `torch.backends.quantized.supported_engines`, else a stated reason. Uses
  `model/quantise.py` unchanged.
- `model_tree/files.py` (shared, unlocked): add dtypes `F16` (NumPy `<f2`) and `BF16`
  (written from PyTorch as 16-bit patterns) to the hand-written safetensors writer and
  reader; the tree's own files are unchanged. That `F16` and `BF16` are safetensors dtype
  names was checked by the phase 1 builder in the installed safetensors package itself
  (version 0.8.0, `safetensors/torch.py`'s dtype table, in the examples environment, 26
  December 2026; no README copy is in the repository).
- `worker.py`: the child (`python -B -P -m modellab.edge.worker`), modes `timing` and
  `quality`; imports PyTorch and the lab's model code; writes the ready byte; then reads one length-prefixed request and the variant
  bytes from standard input (`child_exchange` sends nothing before the ready byte); sets threads and the
  quantised engine for itself; runs the rungs or the quality measures; writes one JSON
  report. It never opens the data folder.
- `host.py`: the parent side, one `child_exchange.exchange` per variant (per repetition for
  timing), `on_ready` for the new-process rung, start-up 120 s as the model debugger's,
  Stop through `check_stop`, the whole group killed and collected on every path. Built in
  phase 1 for the quality child, so that phase is testable on its own; phase 2 adds the
  timing mode and the file read. Work limits are set from measurement (above, "Limits,
  measured"), not one figure for both modes.
- `quality.py`: the held-back windows from `prepare_inputs` (as `one_step.py` calls it) and
  `get_batch` with the run's evaluation seed; the shared windows for the size comparison;
  sent to the quality child as bytes (bounded: Medium at batch 32 is about 0.7 MB).
- `ollama_reference.py`: one chat call through the transport's synchronous `client` and `stream_chat`
  (`knowledge/ollama_transport.py`, unlocked) with its own named `Limits`, and the same local-only rule as every Ollama
  screen (`knowledge/ollama.py`'s asynchronous client allows only version, tags, show and chat, so it cannot read
  `/api/ps`; `replay.py` `_memory` reads it on the synchronous client); `/api/ps` before, `/api/show` details, the
  `METRICS` fields; nothing else.
- `service.py`: one bench at a time (as `model_tree/service.py`), progress by stage,
  Stop; refuses while a tree is growing or another bench runs; does not refuse while a run
  trains but records it.
- `store.py`: `<data>/edge/<bench id>/bench.json` and the variant files, written in a
  `.making-<id>` folder and renamed when complete, as the tree does.
- `routes.py` (`APIRouter(prefix="/api/edge")`): `GET /overview` (devices, engines, cores,
  limits, eligible runs; starts nothing, contacts nothing); `GET /plan?run_ids=` (the disk
  before Start, added in phase 2); `POST /benches` (`run_ids` 1 to
  3, `step`, `device`, `threads`, `prompt`, `confirm_private`); `GET /jobs/{id}`;
  `POST /jobs/{id}/cancel`; `GET /benches`; `GET /benches/{id}`; `POST /ollama-reference`
  (`model`, `prompt`; only from the button).
- Shared files touched: `app.py` (router, service, `stop_services`), `deletion_kinds.py` (a
  kind `edge-bench`: the folder), `reset_data.py` (the description names it),
  `storage_routes.py` if Storage lists kinds explicitly, `source/excerpts.py` (excerpts
  `edge_variants`, `edge_ladder`), `docs/glossary.md`, `knowledge/ollama_transport.py`
  (the reference call's named `Limits` in its constants block, with the reason; if the
  call is sent with `stream: false`, its read wait, not its overall limit, is what ends a
  slow reply, as `test_ollama_silent_daemon.py` shows).

### `bench.json` (version 1)

`id`, `made_at`, `runs` (each: `run_id`, `step`, `private`, `architecture`, `parameters`,
`dataset_id`, `tokeniser_id`, `original_file_bytes`, `original_kind` `checkpoint` or
`snapshot`), `settings` (`device`, `threads`, `prompt_ids`, `prompt_source`,
`max_new_tokens` 64, `temperature` 0, `repetitions` 3, `warm_replies` 5), `conditions`
(`load_before`, `load_after`, `python`, `torch`, `machine`, `overlap`), `variants` (each:
`id`, `format`, `computes_in`, `available` or `reason`, `file`, `file_bytes`,
`worked_out_bytes`, `ladder` with every raw repetition and its rungs in milliseconds,
`memory`, `warm` raw rows), `quality` (per run per variant: `held_back_loss`,
`recorded_validation_loss`, `top_token_agreement`, `positions`, `max_score_difference`,
`greedy_ids`, `first_difference`; or `unavailable` with the reason), `size_comparison`
(shared windows' description and each run's loss), `ollama` (optional, raw fields). Medians
are computed by the web app from the raw rows, so a test can recompute them.

### Web (`web/src/features/edge/`)

`EdgeScreen.tsx` (sections 1 to 10), `WherePanel.tsx` (diagram, table twin, buys and
costs), `BenchForm.tsx`, `ColdStartLadder.tsx` (to-scale bars, table twin),
`VariantSpeed.tsx`, `VariantQuality.tsx` (replies with the first difference marked by an
outline and a word, not colour alone), `SizeAgainstQuality.tsx`, `NearOrFar.tsx` (the
round-trip field, kept in component state only), `OllamaReference.tsx`, `edgeApi.ts`,
`edgeMath.ts` (medians, ranges, the round-trip sum), `edge.css` (tokens only),
`edgeFixture.json` (made by the server code against a fixture run in tests),
`edgeEvidence.json` (phase 6). Reused: `TableScroll`, `StateViews`, `GlossaryTerm`,
`CodeExcerpt`, the run picker and private confirmation used by Chat. Shared:
`web/src/app/nav.ts` (one item in Build with models), the router, `patterns.ts` (the
`quantisation` and `latency` cards gain `/edge`; a new card `edge-inference` with status
`runs` for the on-device part and its `scale` saying the network part is not measured),
`GenerationSpeedPanel.tsx` and `ModelTree.tsx` (one link each, carrying the run).

## States, keyboard and 390 px

Loading, empty ("No saved GPT yet: train one on Train, or read the recorded example"),
and error with retry for every query; a run with no causal mask (refused, as
`load_verified_gpt` does); a private run awaiting confirmation; dataset or tokeniser gone
(quality unavailable, speed available); int8 compute not available here (with the reason);
MPS absent (the choice hidden with a sentence, not just missing); a bench running
elsewhere or a tree growing (busy); Stop pressed (nothing kept); a child that never became
ready (start-up limit, said in words); Ollama not answering, not local-only, or no model
(as other Ollama screens); a saved bench whose run was since deleted (the bench still
opens, the run link says it is gone). Every control in reading order, live regions for job
progress, tables in `TableScroll`, no page scroll at 390 px, both themes, reduced motion
(the ladder does not animate), colour and type tokens only.

## Rules that bind it

- **Connecting out.** Nothing leaves `127.0.0.1`. Ollama is contacted only by **Time one
  reply in Ollama**; opening the screen, the overview and saved benches contact nothing.
  The lesson never unloads a model from Ollama (decision 2).
- **Source locks.** None edited; `python scripts/relock.py --check` unchanged after each
  phase. `prepare_inputs` is called, not changed.
- **Fresh clone on Linux.** Every test uses fixture runs and the CPU. MPS tests and the
  int8-compute tests skip with a stated reason through `server/tests/prerequisites.py` when
  MPS or a quantised engine is absent; the real-Ollama test skips without Ollama.
- **Teaching text.** British spelling, sentence case, plain words; only what was measured,
  worked out or coded; outside claims only as dated quotations after phase 5; new terms in
  `docs/glossary.md`.
- **Ports.** End-to-end runs set `MODELLAB_E2E_PORT`, never 8321 or 8399.

## Outside claims the lesson would like (all not checked)

Each is what the agent believes. None goes on a page until phase 5 reads its source in a
networked session the owner allows; any that cannot be sourced is dropped.

- Edge networks run code in data centres in many cities so that it runs near the person
  making the request; Cloudflare describes its network this way and runs models on GPUs in
  it as Workers AI **(not checked)**.
- A shorter network distance lowers the round trip; light in fibre covers roughly 200 km a
  millisecond **(not checked)**.
- Ollama keeps a model loaded for a while after a request and accepts a `keep_alive` field,
  where 0 unloads it at once **(not checked)**.
- llama.cpp's quantisation types and their bits per weight: already quoted in
  `docs/concepts/model-tree.md` from `tools/quantize/README.md`, read 6 December 2026.
- `torch.ao.quantization` is deprecated in favour of `torchao`: read on this Mac in the
  installed package's own warning (above); the PyTorch documentation was not read.
- The safetensors format lists `F16` and `BF16` among its dtypes: read in the installed
  safetensors 0.8.0 package's own dtype table on 26 December 2026 (the format's README
  itself was not read).
- macOS offers a command to empty the file cache, which needs administrator rights
  **(not checked)**; the lab does not use it either way.

## Risks

- **A busy machine.** Ten agents on the owner's Mac move every number (probes above). The
  load average is recorded and shown beside every bench; phase 6's evidence is recorded on
  a quiet machine if the owner can give one, and says which.
- **The page cache.** After the first bench a file read comes from memory, so the
  loaded-process rung understates a first read from disk. Said on screen; not hidden.
- **Deprecated int8 compute.** PyTorch may remove `torch.ao.quantization`; the variant then
  reads "not available in this PyTorch" and the lesson still stands on the other five.
- **Tiny differences.** On small models, quantised losses may differ in the fourth decimal
  place (the tree's 3.0756 against 3.0761). The page shows the replies and agreement so a
  person sees what such a difference does.
- **Disk.** Six variants of a Medium model are about 65 MB per bench (worked out: 24.3 +
  12.2 + 12.2 + 6.2 + 3.2, plus about 6.5 for int8 compute from the probe). Shown before Start; Storage deletes a bench.
- **Python start counts as the cold start.** An edge platform's runtime starts differently;
  the page says the ladder is this lab's Python and PyTorch, not a platform's.
- **Shared files with other tickets.** `nav.ts`, `patterns.ts`, `app.py`, `glossary.md`,
  `deletion_kinds.py`: a few lines each.

## Testing and acceptance

- **Server, in process** (`test_edge_variants.py`): each variant's worked-out bytes equal
  its file's tensor bytes; F16 and BF16 files read back equal to the cast; the teaching
  quantiser's files match `model_tree`'s layout; on a fixture run saved at an evaluation step, the 32-bit held-back loss equals the run's recorded validation loss within the stated tolerance; a variant against itself has agreement
  1.0 and difference 0; greedy replies are deterministic; private runs refused without
  confirmation; a run whose dataset is gone gives `quality.unavailable` and timing still
  runs; sizes and quality for three runs with shared windows.
- **Server, real processes** (`test_edge_process.py`): each child becomes ready, reports
  rungs in order (start before build before first token), `ru_maxrss` read in the right
  unit per platform; Stop kills the group and leaves no `.making-` folder; the int8 variant
  reports its reason when no engine exists (forced by a test seam); MPS skipped with a
  reason off a Mac; one child per repetition (counted through the `subprocess` seam, as the
  debugger's tests do).
- **Routes**: overview contacts no Ollama (a fake transport that fails if called); the
  Ollama reference against the scripted fake (`server/tests/fakes/ollama.py`); deletion
  preview and confirmation; reset.
- **Web** (Vitest): every section's states against `edgeFixture.json`; medians and ranges
  recomputed from raw rows; the round-trip sum; keyboard paths; the first-difference mark
  has text, not colour only.
- **End to end** (`e2e/edge.spec.ts`): a seeded bench folder at 1440 and 390 px, both
  themes, by keyboard; no request to Ollama on opening; the round-trip field never sent to
  the server.
- **Real runs on the Mac** (phase 6): the worked example on the person's own Small run,
  then Tiny, Small and Medium on the built-in sample for the size comparison, CPU 1 thread
  and MPS, and one Ollama reference with `qwen3:0.6b`; recorded in `edgeEvidence.json` and
  the ledger with the conditions.
- **Acceptance (`lab-sf8`)**: a second agent follows the worked example on a real saved
  bench, recomputes every median and size from `bench.json` and the files, checks every
  label (measured, worked out, your figure, reported by Ollama, illustration, unavailable),
  and records what a first-time reader would not understand.

## Phases (each one builder and one reviewer)

1. **Variants, sizes and quality** (server). `variants.py`, `files.py` dtypes, the quality
   child (`worker.py` in `quality` mode) **and its parent** (`host.py`'s exchange, limits
   and Stop, `protocol.py`), `quality.py`, `store.py`, the bench itself (`bench.py`) and
   `service.py` (one bench at a time, not yet wired into the app). Six variants on CPU,
   held-back loss with its check, agreement, difference, greedy replies, shared windows.
   Tested in process and through real children; no routes, no screen. (Reordered by the
   builder on 26 December 2026: the draft put `host.py` in phase 2, which left phase 1's
   child with no parent to test it through.)
2. **The cold-start ladder and the routes** (server). `worker.py` `timing` mode on the same
   host, the file read, three rungs, repetitions, memory, conditions, MPS where present;
   process tests; then the routes except Ollama, the service in `app.py` (refusing while a
   tree grows, stopped at shutdown), the deletion kind and reset, so the routes serve the
   whole `bench.json`. As built (26 December 2026), with the phase 1 reviewer's points:
   - The child times one more span, `rebuild_and_first_token_ms` (from starting the second
     build to its first token, one clock), so the loaded process is exactly a sum of two
     measurements: that span and the parent's file read. Every rung also has processor
     milliseconds, and `marks` gives each rung's end from the ready byte (the tests check
     their order, never their size). The quality pass stays on the CPU; the ladder runs on
     the chosen device, and on MPS the 8-bit compute variant is listed as not timed
     (PyTorch's dynamic 8-bit layers run on the CPU only).
   - A tree growing and a bench refuse each other, through a lock they share so both cannot
     start at once: each is a long processor-bound pass over a lab GPT's save that would
     change the other's timings. A data reset refuses while a bench runs, and Storage
     deletes no bench then. A training run or the knowledge-base lab is not refused but
     recorded (`conditions.overlap`, seen at any stage). The bench does not take the
     lab's one model slot (`training/auxiliary.py`): the slot is for jobs whose model
     process a training run must wait for, the bench reads its save into memory when it
     opens it and writes nothing a run reads, and holding the slot would keep queued runs
     waiting for a bench's minutes.
   - A `.making-<id>` folder a stopped lab left is not removed at start-up: it is listed as
     an unfinished bench by the `edge-bench` deletion kind (its ID `unfinished-<id>`),
     counted in what is kept, and deleted there or by a data reset (collection `edge`).
   - At most 20 benches and 1 GiB of them are kept (unfinished ones included), and the disk
     must keep 256 MiB free after the bench. `GET /api/edge/plan` (a route the list above
     did not have) gives, before Start, each file's worked-out bytes and an "at most" figure
     (a safetensors header allowance of 64 KiB a file; for 8-bit compute, its numbers worked
     out from the shapes, now possible, plus 128 KiB for PyTorch's layout, measured 17 to
     48 KB on five shapes), the total, what is kept and free, and whether it fits; a bench
     that does not fit fails at once with the reason (`edge_no_room`).
   - Every file in `<data>/edge/` is read, written, listed and removed through
     `downloads/safefs.py` (by descriptor, following no link; a hard-linked record is
     refused); the run's own save is still opened by `load_verified_gpt`.
   - Not done here, left to phase 4 with the screen: the `edge_variants` and `edge_ladder`
     excerpts and the Storage screen's row for the new deletion kind (the server lists it
     at `/api/deletions/edge-bench`).
3. **Ollama reference and the loopback row** (server and a little web). `ollama_reference.py`
   and its route; the browser-timed Chat reply helper in `edgeApi.ts`; fakes only, plus one
   skipped-without-Ollama real test. As built (27 December 2026):
   - `POST /api/edge/ollama-reference` (`model`, `prompt`; the lab's own page only,
     `hosts.require_page`, as other routes that connect to another program) makes four calls and
     nothing else: `/api/show` (details and capabilities; a model with any cloud or remote field
     is refused here, before any generation), `/api/ps` (was it listed in memory; a model another
     lab loaded with other options, such as a larger context, may be loaded again for the reply,
     which `load_duration` shows, so phase 4 says "already loaded" only beside `load_duration`),
     one **streamed** reply
     (greedy, `num_predict` 64, and `think: false` for a model whose capabilities include
     thinking, so the 64 tokens are the answer's), then `/api/ps` again, because a model loaded
     by the reply is listed with its `size` and `size_vram` only afterwards. Streamed rather than
     `stream: false`, so the transport's overall limit, not the read wait alone, ends a slow
     reply, and the lab's own clock (first byte, first text, last byte, labelled the lab's)
     sits beside Ollama's durations. Ollama's METRICS are returned as reported (nanoseconds and
     counts), a value that is not a whole number as null; tokens per second is worked out from
     them in `edgeApi.ts`. The limits are the transport's `EDGE_REFERENCE` (120 s for the next
     bytes, 4 minutes in all, 1 MiB) and `EDGE_METADATA` (30 s, a minute), and the silent-daemon
     tests run the reply on real sockets.
   - **Not saved.** The reply is returned and kept by the page; `bench.json`'s optional `ollama`
     field is not written (a saved bench is not changed after it is made). Phase 4 shows it
     beside the bench; phase 6 records one in `edgeEvidence.json`.
   - **The model list** is not a new route: phase 4 uses the agents lab's Connect
     (`POST /api/agents/connect`), which lists local models with `parameter_size` and
     `quantization` and leaves cloud aliases out. The reference checks the tag again itself.
   - A reference and a bench **refuse each other** (each would change the other's timings),
     through the lock the bench shares with the Model tree, so neither starts between the
     other's check and its start; a second reference at once is refused. A training run, the
     knowledge-base lab or a tree growing is recorded (`conditions.overlap`, before and after),
     with the load average before and after.
   - There is no Stop: the call runs to its end or its limit (4 minutes at most for the reply,
     a minute for each of the three metadata calls, so a bench can be refused for up to 7
     minutes). It runs on if the page goes away. The shared lock is held only while it checks
     and starts; what refuses a bench meanwhile is an in-memory flag, cleared on every path
     (a `finally`), and a restart clears it.
   - `edgeApi.ts` `timeChatReplyThroughLab` sends one Chat reply (greedy, seed 0, 64 tokens at
     most, `measure_inference` on), times it on the browser's clock from just before sending
     to the first step's event and to the last event, and gives `outside_server_ms` (the
     browser's first token less the server's `time_to_first_token_ms`) only when both exist.
     Chat ends a reply at a newline, so it can be shorter than 64 tokens.
   - The `edge_variants` and `edge_ladder` excerpts and the Storage screen's row for
     `edge-bench` stay with phase 4, the screen, as phase 2 recorded.
   - Run once against the real local Ollama (`qwen3:0.6b`, already installed; nothing
     pulled) on the owner's Mac, load average about 12 on 12 cores: the opt-in test passed.
     Its figures are not evidence; phase 6 records them.
4. **The screen** (web). `/edge`, sections 1 to 10, every state, `edgeFixture.json` from
   phases 1 to 3, nav, Map cards, links from Chat and the Model tree, `e2e/edge.spec.ts`, and the glossary entries
   for the terms the screen uses (the glossary test needs them when it ships). As built
   (28 December 2026), not yet reviewed by a second agent:
   - **The fixture** is made by the server's own code through its routes
     (`server/tests/test_edge_fixture.py`, on two small trained runs with repetitions and
     warm replies cut to 2 and the network refused); it compares field names and facts, not
     figures, and `MODELLAB_WRITE_EDGE_FIXTURE=1` rewrites `edgeFixture.json`. Its Connect
     and Ollama reference answers come from the stand-in Ollama the phase 3 tests use.
   - **`bench.json` keeps each child's request** (beside each quality row and each timing),
     so "Read it" shows exactly what each process was sent. A bench made before this has
     no `request` and "Read it" says so.
   - **The default run** is the first the overview lists (it carries no date), or the run
     the address names; links from Chat's generation speed and from the Model tree name it
     (`/edge?run=`). The Model tree links the tree's fine-tune.
   - **Greedy replies** are shown token by token from the run's vocabulary
     (`GET /api/runs/{id}/vocab`), and as `#id` when it cannot be read (a run no longer in
     the lab). The first difference is outlined and named in words; token positions are
     numbered from 0, as on every screen.
   - **The loopback reply** sends the bench's own prompt, written out from its tokens.
   - **Only the chosen run is timed**; the size section says the other runs were not.
   - **Ollama**: "List Ollama's models" calls the agents lab's Connect; "already loaded" is
     said only in the `load_duration` row; the reply is shown, labelled "Reported by Ollama",
     and never saved. Opening the page sends no request to Ollama or Connect, and the round
     trip the person types is never sent (both checked in the Vitest and browser tests).
   - Map: `quantisation` and `latency` gain `/edge`; a new card `edge-inference` (runs) whose
     scale says the network part is not measured; its guide link is the serving guide's
     "Measure a request from both ends" until phase 5's guide exists. Storage lists
     `edge-bench`. No image concept was made; the screen follows the existing design system.
   - `e2e/edge.spec.ts` seeds a bench the fixture holds rather than running a real bench.
5. **The guide and the sources** (docs). `docs/real-world/edge-inference.md` in the Guides
   group "Real-world AI systems" (the industry track's place for it), any further glossary entries the guide needs,
   `docs/CURRENT-STATE.md`, the guide catalogue; outside claims read and quoted with dates
   in a networked session the owner allows, or left off the page. As built (28 December
   2026), not yet reviewed by a second agent:
   - **The guide** `docs/real-world/edge-inference.md`, chapter 12 of Real-world AI
     systems (catalogue, the group's README table), linked from `/edge`'s first section,
     from the Map card `edge-inference` (which until now pointed at the serving guide) and
     from `docs/CURRENT-STATE.md`. It follows the screen's sections in words, with the
     Small sizes worked out by `variants.worked_out_bytes` (817,152 parameters at
     vocabulary 58; the figures in "Worked out before measuring" above, recomputed).
   - **Sources**, read on 28 December 2026 with a plain request under a generic client
     name: Cloudflare's How Workers works and Workers AI, PyTorch's ExecuTorch overview and
     Quantization page (2.16; the stable address redirected there), the safetensors
     README, Ollama's FAQ. They are recorded as the remote-run lesson records Cloudflare's
     (`workers_ai_rules.json`): `web/src/features/edge/edgeSources.json` gives each page's
     address, its own date where it states one, and the SHA-256 and length of the copy each
     quotation was checked against; `server/tests/test_edge_sources.py` checks that every
     quotation is in the guide word for word and that the guide links outside the lab only
     to listed pages. The screen itself quotes no outside page.
   - **Claims of the "Outside claims" list, settled.** Cloudflare's network and Workers AI:
     quoted (its own words, nothing measured). Ollama's keep-alive: quoted (5 minutes by
     default; `keep_alive` 0 unloads), and the lab still never sends it. torch.ao's
     deprecation: now quoted from PyTorch's own page as well as the installed warning.
     safetensors' `F16`: quoted from the README's header example. **Left off:** light in
     fibre (no page read; no distance figure anywhere), the macOS cache command, any
     platform's cold-start time, any phone's or browser's speed, any vendor figure; the
     file's `not_checked` says so.
   - Glossary: **Keep-alive (Ollama keep_alive)** new; **Edge inference** now quotes one
     provider with its date.
6. **Real runs and acceptance**. The runs listed above on the owner's Mac, `edgeEvidence.json`,
   the ledger rows, the second agent's learner-journey review. As built (28 December 2026),
   not yet reviewed by a second agent; the ledger rows are the coordinator's:
   - **The writer.** `scripts/record_edge_evidence.py` drives a running lab on a spare
     port with scratch data through its own routes only: it makes the Sample dataset and a
     character tokeniser, trains a Tiny and a Small GPT for 500 updates with the Train
     screen's defaults (`POST /api/runs`), benches Small with Tiny beside it on the CPU at
     one thread and then Small alone on MPS, and with `--ollama-only` adds one reply from a
     model Ollama already holds (the screen's own reference route; nothing pulled, with
     `MODELLAB_OLLAMA_LOCAL_ONLY=1`). Every bench and every repetition carries the load
     average before and after; the file names no machine path (the writer refuses one, and
     `server/tests/test_edge_evidence.py` checks the file and the lab's settings in it).
     Remake it after any change to the bench, the variants or PyTorch.
   - **A fault the real run found.** The first recording reported the 32-bit loss as
     outside its bound: 1.19e-8 from the run's recorded validation loss where an exact match
     was required. The run trained at 6 threads (the lab's default on this 12-core Mac) and
     the bench evaluates at 1; the rule treated every thread count on the Mac as adding in
     the same order, but only 1, 4 and 8 had been measured. `quality.exact_threads` now
     requires an exact match only at a measured count and otherwise allows four float32
     rounding steps of the loss, with that basis stated (aefba754). The record was remade
     on the fixed code. **Review of phase 6 (28 December 2026):** four steps (9.5e-7 at
     1.98) were about 80 times the one difference measured and let planted export faults
     through (one MLP weight or one layer-norm bias set to 0 moved a Small GPT's loss by
     4.5e-7 to 9.5e-7). Measured at 2 to 12 threads against 1 on a Tiny, a byte-pair Tiny
     and a Small GPT: 31 of 33 exact, two differing by 1.19e-8 (one batch loss of 20 one
     float32 step off). The bound at another thread count is now `THREAD_TOLERANCE`, 2^-23
     of the loss (every batch one or two steps off in the same direction; 2.4e-7 at 1.98),
     and `test_planted_export_faults_are_found_at_another_thread_count` plants faults the
     check must find; what it still misses is in `quality.py`. The recorded example kept
     the bound its bench stated that day (9.5e-7) until it was recorded again (below).
   - **The recorded examples.** `web/src/features/edge/edgeEvidence.json` is built into the
     screen. With no bench of the person's own the first recorded example opens, labelled
     with the machine, the date, Python and PyTorch, and the load ("The machine was busy"
     when the lowest load exceeds the cores), what was and was not measured, and that its
     runs are not in this lab; the picker lists them after the person's benches; they have
     no delete button, no loopback timing and no curl; the greedy replies are written out
     from the vocabulary the record holds. The CPU example shows the Ollama reply beside it.
   - **The bench path** as a `ProcessFlow` in recorded mode under the ladder, one figure
     per box from the saved bench (file size, quality agreement, the median of each rung,
     the median later-token time); a step the record says did not run is "skipped" with the
     record's reason.
   - **Learner-journey review** (screenshots at 1440 and 390 px, both themes, twice the
     text size, built app): no page scroll at any of them. Fixed: the plan table's "Run"
     column broke "Chosen run" mid-word at twice the size and is now shown only with two
     runs or more; the loopback row of a recorded bench no longer claims a loopback label;
     the flow's heading appeared twice. Figures and load are in the guide's "Recorded on
     the owner's Mac" section; `test_edge_evidence.py` works every one of them out again
     from the record (review of phase 6). The guide's worked-out sizes are now the recorded
     Small GPT's (vocabulary 57, 817,024 parameters: the character tokeniser made 57 tokens
     of the sample on 28 December, not the 58 above), and the screen shows PyTorch's own
     deprecation warning for the 8-bit compute variant beside the speed table.
   - **Not recorded:** a Medium GPT (the acceptance list above names Tiny, Small and
     Medium for the size comparison; the record has Tiny and Small only), and the
     worked example followed on a person's own Small run. (The Medium GPT was recorded
     later that day: below.) **Built later (28 December 2026, the leftovers builder; not yet
     reviewed; no bench was run for it):** a person's own saved bench now opens with **The
     worked example, on your bench** (`WorkedExample.tsx`, `benchBeside.ts`): the worked
     example's question, then "Measured the same way?" (each setting the bench records,
     the same or yours against the recorded one with what the difference changes: shape,
     device, threads, repetitions and warm replies, reply length and temperature, held-back
     batches, Python and PyTorch, the computer; and both load ranges), then one table of the
     stages (parameters; each variant's measured file; from nothing and loaded process for
     32-bit; warm first token and later tokens a second for 32-bit, 8-bit storage and 8-bit
     compute; the 32-bit held-back loss; agreement of F16, 8-bit and 4-bit storage), the
     person's figure beside the recorded bench timed on the same device (the first if none),
     each through the screen's own `edgeMath` from the raw rows, a missing figure given its
     reason (not made, not timed, not measured); then what the person's bench says (sizes as
     shares of the 32-bit file, whether the 32-bit and 8-bit storage warm times overlap in
     range, where near or far and the decision are). Times are said not to be the same
     measurement when the device or threads differ. The bench records no text identity, so
     losses are "the same kind of figure, not a loss on the same text". `edgeEvidence.json`
     is unchanged. `benchBeside.test.ts` recomputes every stage figure from both benches'
     raw rows (the one summed figure within a written bound of 8 × 2^-53 of the sum); the
     section is not drawn inside a recorded example. The coordinator's two earlier
     leftovers were already on `main` (205cf140): runs listed newest first, and focus moved
     to the status line after Start, Stop and the end; a test now checks the same status
     element keeps focus while polls bring new stages. What remains: the acceptance
     (`lab-sf8`) on a real bench, which needs a real run.
   - **Recorded again under the new bound (28 December 2026, not yet reviewed by a second
     agent).** The writer now trains Tiny, Small and Medium (`PRESETS`; `--presets
     tiny,small` leaves Medium out) and benches Small on the CPU with Tiny and Medium beside
     it (`cpu_runs`, Small first), then Small alone on MPS; a test checks both. Made on a
     disposable lab on port 18675 with a scratch data folder, holding the model-runs lock.
     One-minute load when it started 56.1 (12 cores; the rule was to wait above 60), during
     training 42.6 to 82.1 (before and after each run), the CPU bench 41.32 to 43.96, the
     MPS bench 37.79 to 42.58, the Ollama reply 73.69 before and after. Training took 131 s
     (Tiny), 507 s (Small, on the CPU by Auto, under 1,000,000 parameters) and 254 s
     (Medium, 6,085,152 parameters, which Auto puts on the graphics processor); the benches
     179 s and 233 s. The evidence now states the bound the lab uses (`recorded_check.tolerance`
     2.4e-7 at the Small GPT's loss, 1.2e-8 measured), and the guide's sentence about the
     old bound is gone (`test_edge_evidence.py` checks both). The Tiny and Small GPTs' sizes,
     losses and agreement came out as in the first record (the same seed and data); every
     time changed, and 32-bit was ahead of F16 on later tokens a second where the first
     record had F16 ahead, which the guide now says. On the shared windows Tiny 1.86863,
     Small 1.97256, Medium 2.19146: each larger model's loss higher after 500 updates, the
     Medium GPT's training loss 0.794 against 2.518 on validation. The screen names a
     recorded bench's runs by size ("Chosen run, the Small GPT", the scatter's "Medium GPT")
     and the picker's label reads "Small with Tiny and Medium". One run of each; nothing
     here generalises. Review (28 December 2026): the label now reads "Small GPT on the CPU,
     compared for size with Tiny and Medium"; the recorded view says what the runs were
     (17,802 training tokens, 1,977 held back, about 58, 115 and 230 passes over the text
     in 500 updates, each run's training against validation loss) and that they show only
     how these runs did; the guide says the same and keeps the first record's 32-bit and F16
     speeds beside the second's (`test_edge_evidence.py` checks both).

Order: 1, 2, then 3 and 4 in either order (4 can start on 1 and 2's fixture), then 5 and
6. Phase 5 can be written without the network, with every outside claim kept off the page.

## Decisions for the owner

1. **An Ollama model in the comparison.** (a) A reference row for speed, cold start and
   size, reported by Ollama, no quality; (b) left out; (c) a quality comparison too.
   **Recommendation: (a).** It shows what a production runtime does with a 0.6 billion
   parameter model in its own number format beside the person's 0.8 million, which is the
   point of "model size"; (c) would set losses from different tokenisers and texts side by
   side, which mean nothing together.
2. **Forcing a cold load in Ollama.** (a) Never unload; report whether the model was already
   loaded (`/api/ps`) and Ollama's `load_duration`; (b) a button that unloads it first
   (`keep_alive` 0, not checked). **Recommendation: (a).** Unloading changes a program other
   screens, other agents and the owner's own work share.
3. **PyTorch dynamic int8, which PyTorch itself marks deprecated.** (a) Include it where an
   engine exists, labelled deprecated; (b) leave it out. **Recommendation: (a).** It is the
   only real 8-bit compute available without a download, and the contrast with storage-only
   8 bits is the lesson's sharpest point.
4. **Keep each bench's variant files, or only their sizes.** **Recommendation: keep**, with
   the total shown before Start and Storage deleting a bench, so a person can open the files
   and a later bench can reuse them.
5. **Where the screen sits and its name.** **Recommendation: `/edge`, "Speed, size and
   quality", in Build with models**, linked from Chat's Generation speed, the Model tree and
   the industry track's index when it exists.
6. **The person's round-trip figure.** (a) A field kept in the browser tab only, labelled
   "your figure"; (b) no field. **Recommendation: (a)**, as the industry track does with
   prices: it keeps the arithmetic real and the distance honestly the person's.
7. **MPS in the bench.** **Recommendation: offer it where present**, with cold and warm
   shown apart, because the probe suggests it is slower than the CPU for these small models
   and that is worth seeing.
8. **Threads.** **Recommendation: 1 by default, 4 as a choice**, with the load average
   recorded; more threads on a shared machine made things slower in the probe.
9. **Repetitions.** **Recommendation: 3 new processes and 5 warm replies per variant**;
   about two minutes for six variants of a Small model on a busy machine (estimate from the
   probes, not measured).
10. **A real network hop.** The fleet (`MODELLAB_FLEET_PEER=1`) puts a second lab on the
    home network. **Recommendation: not in this ticket**; a later one could time a
    generation on a peer, which is one hop, not an edge network. `lab-4gh.10` is where a
    remote model is measured, and this page links to it once it exists.
11. **A Q4_K_M or other GGUF quantisation.** It needs `llama-quantize`, which the pinned
    reference build leaves out, applies only to Qwen exports, and touches the chat export
    lock. **Recommendation: not in this lesson.**
12. **Shared windows across sizes.** **Recommendation: yes**, at the shortest context of the
    chosen runs, labelled, beside each run's own-window loss, because losses on different
    context lengths measure different things (as `docs/CURRENT-STATE.md` already warns).

## What could not be established

- Every outside claim above: no page was opened.
- Which quantised engine PyTorch 2.15.0 offers on a Linux CPU build, so whether the int8
  variant runs on GitHub's runners (the tests skip if not).
- Real numbers for any trained model: only randomly initialised presets were probed, on a
  busy machine.
- How long a whole bench takes on a quiet machine.
- Whether a quantised Ollama model's `size` from `/api/ps` matches its file on disk.
