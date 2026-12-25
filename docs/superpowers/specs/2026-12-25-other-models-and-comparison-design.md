# Other models and comparison: design

Draft for the owner. Not approved. Nothing in it is built.

Epic `lab-5rj` ("Project 2: Other models and comparison"), under the programme in
[the deeper-look design](2026-11-28-deeper-look-design.md), item 2. The teaching standard
of 1 December 2026 in the epic's notes (`lab-sf8`) is the acceptance standard for every
learner-facing part. Written on 25 December 2026 by a design agent without the owner
present. Where the repository's brainstorming skill would ask the owner a question, the
question is written under "Decisions for the owner" with the options, a recommendation
and the reason, and the design carries on with the recommendation. Calls made for the
owner are marked **(call)**.

Everything said here about the code was read in the code on 25 December 2026 at
`ba9dbfb7`. Anything not checked is marked **(not verified)**. No web page, model server
or hosted service was contacted while writing it.

## Intent

The person has trained a small GPT in the lab and seen inside it. They know that the
models people actually use (a local Qwen in Ollama, GPT-2, Claude) are the same kind of
thing at a far larger size, but they have never put one beside the other. They want to
type one prompt, see what each model writes, and understand why the answers differ:
what each model was trained on, how big it is, what it was actually sent, what each
program running it lets you see inside, how long it took and what it cost.

Who does this outside the lab: anyone choosing a model for an application. Outpost's
own trials file (`packages/shared/src/model-trials.ts` in the Outpost checkout, read
only, commit `e72ea925`) is exactly this work done by hand: several models, the same
questions, right answers counted, first word and whole answer timed, memory and download
size recorded, a recommendation with a reason. A team choosing between a local model and
a hosted one does the same, adding cost per request and what data leaves the machine.

The real problem the screen solves is that a comparison is easy to get wrong. Two
models given "the same prompt" are rarely given the same tokens: a chat model has its
prompt wrapped in a template, each model cuts text into its own tokens, and settings
such as temperature mean different things, or cannot be set at all. A fair comparison
records exactly what each model was sent and under which settings, and says which
numbers were measured, which were reported by the program running the model and which
are not available.

## What exists today

Much of the epic is built. All seven child tickets are closed (`bd show lab-5rj`, read on
25 December 2026). What the lab does now towards this project:

| Part of the epic | What exists | Where |
| --- | --- | --- |
| Ollama connector | Three separate HTTP clients to the one loopback Ollama, each with the same guards (numeric loopback address only, no proxy from the environment, no redirects, generation refused without `MODELLAB_OLLAMA_LOCAL_ONLY=1`): the knowledge lab's streaming `OllamaProvider`, the agents lab's tool-carrying `AgentOllama`, and the Outpost chat replay's own client. Thinking on and off reuses the first. | `server/modellab/knowledge/ollama.py`, `knowledge/ollama_transport.py`, `agents/ollama_tools.py`, `outpost_chat/replay.py`, `thinking/runs.py` |
| Compare models | Recorder → **Compare models**: recorded Outpost turns frozen into a case set; each saved request sent again to other installed Ollama models with only `model` changed; reply, Outpost-rule grade, prompt and output tokens, load time, time to first token and memory from `/api/ps`. Ollama models only, Outpost requests only. | `server/modellab/outpost_chat/`, `web/src/features/outpostChat/CompareView.tsx`, [context and comparison](../../concepts/context-and-comparison.md) |
| Compare lab models | Two saved lab GPTs on the same written prompt (Runs → Compare selected), and on the same held-back targets. Lab GPTs only. | README, "Compare what two saved models predict" |
| Context inspector | Four views, each for its own requests: Chat's context bar for the lab GPT (exact); the recorder's **What was in the context** for Outpost's requests to Ollama (tokens counted with the model's own GGUF tokeniser and a hand-written Qwen3 template, checked against Ollama's `prompt_eval_count`; tool definitions derived from Ollama's total); the agents lab's per-call inspector (reuses the recorder's part kinds); the knowledge lab's answer input. | `web/src/features/chat/ContextBar.tsx`, `outpostChat/ContextView.tsx`, `agents/ContextInspector.tsx`, `knowledge/Context.tsx`; `server/modellab/outpost_chat/{context,template,tokeniser}.py` |
| Thinking models | `/knowledge/thinking`: one fixed question to an installed Ollama model with thinking on and off; worked steps on the lab's Tiny GPT. | `server/modellab/thinking/`, [thinking models](../../concepts/thinking-models.md) |
| Which tool runs which model | A reader guide. | [which tool runs which model](../../which-tool-runs-which-model.md) |
| Hub model through transformers | `/hub-model`: CLIPSeg read, explained and run on the person's picture in a sandboxed child from the optional `examples/hub_models` environment, with a pinned manifest and a planned download. SAM 3 explained, not run. | `server/modellab/hub_lesson/`, `examples/hub_models/` (source lock `runtime/hub_models`) |
| Local open chat model through transformers | Qwen3-0.6B in sandboxed children: the chat-tuning lesson's held-back replies, own-example comparisons, and the Qwen arms of Learn or look up. Not open to arbitrary prompts. | `server/modellab/tuning/`, `fine_tuning/qwen_*`, `learn_lookup/` |
| GPT-2 | Only as **local GPT-2 fine-tuning**: built and accepted, off until the owner activates it, inside a guarded lifecycle that refuses any other use (`kinds/gpt2_kind.py` raises "uses checked saved-state comparisons" for Explore and Chat). Its files come from folders named by `MODELLAB_GPT2_SOURCES_FILE`. | `server/modellab/fine_tuning/gpt2_*` (source locks `gpt2_product`, `gpt2_tuning`) |
| The lab's own model as a server | `/v1` OpenAI-compatible chat API serving lab runs; refuses `logprobs`. | `server/modellab/openai/routes.py` |
| Claude | Nothing. The owner decided on 6 December 2026: "Hosted API (for example Claude) in any lab feature: No. Everything stays local" (ledger, "Owner decisions, 6 December 2026"). The README's roadmap says "no hosted model API is planned". | |

What is missing:

1. **One prompt, several kinds of model, side by side.** No screen found in the code
   sends one prompt to the lab's GPT, to GPT-2 and to an Ollama model and lays the
   results out together. Each comparison that exists stays inside one runtime.
2. **GPT-2 as a model to compare and look inside.** GPT-2 exists only as a base to
   fine-tune, and that path is locked and off.
3. **Next-token chances from a model the lab did not train.** None of the Ollama clients
   asks for log probabilities, and the lab's own `/v1` refuses them.
4. **Parameters, training-data scale and cost in one table**, with each value's source.
5. **A context inspector for a request the person writes**, as opposed to a recorded
   Outpost request, an agent call or a chat turn.
6. **Explore views on a pretrained model** ("local open models get every Explore view
   their adapter can support", programme item 2).

What in the epic's description is now out of date:

- "Context inspector for any request" is built for every kind of request the lab makes
  today. What remains is a fifth view for the new comparison, and the choice whether to
  merge the four existing views (below).
- "Claude through an API key" contradicts the owner's decision of 6 December 2026. It is
  kept here only as an optional, last phase, for the owner to confirm or drop.
- "Open models through transformers, GPT-2 first" predates the GPT-2 fine-tuning
  product and the Hub lesson. Both show that a transformers model runs here only in a
  sandboxed child from an optional, pinned environment; the server itself has no
  `transformers` dependency (`server/pyproject.toml`).
- Thinking models, which tool runs which model, the Hub lesson and Outpost chat through
  the lab were sections of this epic and are now built under their own tickets.
- All seven children are closed and `bd` reports the epic eligible to close. The work
  below is not in any ticket.

## Scope

In scope, in the order of the phases:

- A new screen, **Other models** (`/other-models`), with three tabs: **Which models**
  (what each connected model is, what runs it, what it lets you see), **Same prompt**
  (one prompt to several models, results side by side) and **What was sent** (the
  context inspector for any result).
- Connectors for the lab's own GPT (in-process), Ollama (the existing loopback guards)
  and GPT-2 run with transformers in a sandboxed child.
- GPT-2 loaded into the lab's own GPT code, so that Explore, Chat and the Microscope's
  read-only views work on it (a later phase, its own decision).
- A shared context inspector component, then the four existing views moved onto it (a
  later, optional phase).
- Claude through the person's own key, off by default, only if the owner reverses the
  6 December decision.

Out of scope:

- Training, fine-tuning or changing any of the other models (the tuning labs do that).
- Grading answers. The Outpost comparison grades by Outpost's rules; this screen shows
  outputs and measurements and leaves judgement to the person. A later phase could add
  the Falcon checks from the thinking lesson.
- Any model server other than Ollama, the lab and the transformers child: llama.cpp's
  server and LM Studio speak the OpenAI-compatible API that Outpost now uses
  (`apps/server/src/modules/answers/provider.ts` in the Outpost checkout), and a later
  phase could add them through one OpenAI-compatible connector.
- Hosted models other than Claude.
- Any claim about a hosted model's weights, activations or internal computation.
- SAM 3 (`lab-5rj.4`'s remaining choice; it needs a gated download).

## Approaches considered

**A. One new screen with a connector for each runtime (recommended).** A small server
package defines what a connector must say about itself and how it answers one prompt,
and every result is saved with its exact request and reply bytes. The screen is new;
the existing comparisons stay where they are and link to it. It teaches the comparison
once, in one place, and lets each connector be built and reviewed alone.

**B. Widen the recorder's Compare models.** It already has case sets, replay, timings
and memory. But it is built around Outpost's recorded `/api/chat` requests, Outpost's
grader and Ollama's fields; a lab GPT or GPT-2 cannot replay an Ollama request body, and
the Outpost lesson would lose its focus.

**C. Add other models to Chat and Explore only.** Good for looking inside GPT-2, but it
says nothing about Ollama or hosted models, whose insides cannot be seen, and it has no
place to set models side by side.

A is chosen, with C's part (GPT-2 inside the lab's own views) as its own later phase.

## Words used

- **Connector**: the lab's code that sends a prompt to one kind of model and brings back
  its reply and measurements. One per runtime: the lab itself, Ollama, the transformers
  child, and (if approved) Claude's API.
- **Continue this text**: the prompt is sent as plain text, with no chat template; the
  model writes what it predicts comes next. For Ollama, the `raw` option of
  `/api/generate` **(not verified for Ollama 0.40.16)**.
- **Answer as a chat**: the prompt is sent as a user message, and the runtime wraps it in
  the model's chat template before tokenising.
- **Hosted model**: a model run on someone else's computers and reached over the
  internet, paid for by the token.

Each needs a glossary entry when teaching text uses it (`docs/glossary.md`, enforced by
`test_the_glossary_has_every_term_the_teaching_text_uses`). "Chat template", "greedy",
"runtime", "parameter", "throughput", "time to first token" and "token pricing" already
have entries.

## The screens and the person's path

The screen sits in the menu's "Build with models" group beside **Use a model from the
Hub**. It opens on **Which models**. Nothing on the screen sends a prompt or contacts a
model when it loads: the Ollama model list is the existing loopback lookup, which needs
the header only the lab's own pages send, and is made when the tab opens.

### Which models

One card per model the lab can reach now, then a short list of what could be added.
Each card says, in this order: what the model is for and who made it; which program runs
it and where (this computer's CPU, Ollama on this computer, a sandboxed child, a hosted
service); its size in parameters and the source of that number; what it was trained on,
as far as is published, with the source; what the lab can show of it (text, token IDs,
next-token chances, the context counted by part, attention and other insides); and its
status (ready, needs a download, needs Ollama, needs the local-only setting, refused in
network mode, off).

The cards for the first release:

| Model | Runs in | The lab can show |
| --- | --- | --- |
| A lab GPT (the newest finished run, or one the person picks) | The lab's own PyTorch code, CPU | Everything: token IDs, chances over the whole vocabulary, every Explore view |
| Each installed Ollama model | Ollama on this computer | Text, thinking text, Ollama's token counts and timings; counted parts only for the Qwen3 template the lab has checked; chances only if Ollama returns them |
| GPT-2 (124M) | transformers in a sandboxed child | Text, token IDs, chances over the whole vocabulary; insides only after phase 4 |
| Claude (only if approved) | Anthropic's servers | Text, a thinking summary where the model gives one, Anthropic's token counts and the cost; nothing inside |

The empty state (no finished run, no Ollama, no GPT-2 files) says which of the three is
missing and links to the step that adds it: train a run, set up Ollama
(`components/OllamaLocalOnly`), or plan GPT-2's download.

### Same prompt

1. **The prompt.** A text box, prefilled with nothing. A button **Use a line from your
   dataset** fills it from the chosen run's own training text and says so; this is the
   worked example below. The byte count and limit come from `GET /api/limits`.
2. **How it is sent.** **Continue this text** or **Answer as a chat**. Each card shows
   whether its model can take the chosen way; one that cannot is left out with the
   reason (GPT-2 has no chat template; Claude takes no raw text).
3. **Settings.** Greedy (temperature 0) by default **(call)**, so that a repeat gives the
   same text where the runtime allows it; new tokens, at most 64 in the first release
   **(call)**; seed. A model that cannot take a setting says so beside it and the result
   records what was actually sent.
4. **The models.** Tick two or more ready cards.
5. **Run comparison.** The models run one after another, never at once, so that their
   timings do not compete for the CPU and memory **(call)**. Stop is offered while it
   runs; the line before it says that results already finished are kept.

The result is a table, one column per model, with rows in this order:

| Row | Meaning | Source |
| --- | --- | --- |
| What it wrote | The new text | The reply |
| Prompt tokens | How many tokens the model read, in its own tokeniser | Counted by the lab, or reported by the runtime; labelled which |
| The first new token's chances | The five likeliest next tokens with their chances, and the share left for all others | Whole-vocabulary softmax for the lab GPT and GPT-2; the runtime's top log probabilities if given; otherwise "not given by this runtime" |
| Time to first token, total time, tokens per second | Measured by the lab's clock | The lab; Ollama's own durations beside them |
| Includes loading the model | Yes when loading is a quarter or more of the time | The same rule as the thinking and Outpost lessons |
| Memory | What the model held | `/api/ps` for Ollama; sampled for the child; parameter bytes for the lab GPT |
| Parameters | The model's size | Counted from the weights where the lab loads them; Ollama's `/api/show` **(field not verified)**; "not published" for Claude |
| Training text | How much text it learnt from | The run's own counts for the lab GPT; the published paper for the others, quoted with its source |
| Cost | Money charged for this request | "None: it ran on this computer" for local models; for Claude, Anthropic's reported tokens times the price list the lab was given, dated |

Under the table, one paragraph says what the table can and cannot show: the models
were given the same words, not the same tokens; each chance is over its own model's
vocabulary, so the five rows of one column are not the same tokens as the next column's
and are never drawn on one axis; and a model's reply depends on what it was trained on,
which for the hosted model is not published.

Each column has **What was sent**, which opens the third tab on that result, and, for
the lab GPT (and GPT-2 after phase 4), **Look inside in Explore**, which opens Explore
with the same model and prompt, as Chat's links already do for a lab run.

### What was sent

The context inspector for one result. It draws the request as a bar the length of the
model's context window, split by part, with the part kinds and colours the recorder and
agents lab already use (`web/src/features/outpostChat/types.ts`): the template's own
tokens, the system line, the person's prompt, the cue for the reply, and the reply
itself. Each part opens its exact bytes and token IDs. Every count says who made it:

- **Counted by the lab**: the lab GPT (its own tokeniser), GPT-2 (its tokeniser, in the
  child), and Ollama Qwen3 models through the existing GGUF tokeniser and template
  (`outpost_chat/tokeniser.py`, `template.py`), checked against `prompt_eval_count` as the
  recorder does.
- **Reported by the runtime**: Ollama's total for a model whose template the lab has not
  checked; Claude's `usage.input_tokens`.
- **Not available**: parts of a Claude request. The lab does not have Claude's
  tokeniser, so it shows the parts in bytes and the total Anthropic reported.

The table under the bar gives the same as text, and the raw request and reply bytes are
one disclosure further. For **Continue this text** the bar has one part; switching the
same comparison to **Answer as a chat** and running again shows what the template adds,
which is the lesson's main point about chat models.

## A worked example, end to end

**Source.** The built-in sample text (`server/modellab/datasets/sample.txt`, 19,779
bytes) contains the sentence "You check the batteries when the clocks change." The
person has a finished Small GPT run trained on that sample. On **Same prompt** they
press **Use a line from your dataset**, which fills in "You check the batteries when the"
and says that the line is from the run's training text.

**Operation, and why.** **Continue this text**, greedy, 12 new tokens, to four models:
the lab's Small GPT, GPT-2 (124M), `qwen3:0.6b` and `qwen3:1.7b` in Ollama (the two
installed and recorded in the ledger on 6 December 2026). The lab GPT has read this
sentence during training, while the others almost certainly have not: the sample was
written for the lab, and is not known to be in any of their training data **(not
verified: whether the sample was published anywhere before)**. So the comparison shows
the difference between a model repeating text it was trained on and a model predicting
from general text.

**Output.** The table below shows the shape of the result. Values not yet measured are
written as *to measure*; the rest come from the model's configuration or the lab's code.

| Row | Lab Small GPT | GPT-2 (124M) | `qwen3:0.6b` | `qwen3:1.7b` |
| --- | --- | --- | --- | --- |
| Prompt tokens | 32 with a character tokeniser (one per character); otherwise its own count | *to measure* | *to measure*, counted by the lab and checked against Ollama | *to measure*, the same tokeniser as 0.6B |
| What it wrote | *to measure* ("clocks change." is what its training text holds) | *to measure* | *to measure* | *to measure* |
| First new token's chances | Top five and the rest, from all of its vocabulary | Top five of 50,257 and the rest | Only if Ollama returns log probabilities | As 0.6B |
| Time to first token, tokens per second | *to measure* | *to measure*, the first run includes loading | *to measure* | *to measure* |
| Parameters | Counted from the checkpoint | About 124 million (Hugging Face's count for `gpt2`; the GPT-2 paper says 117 million) **(to recheck)** | About 0.6 billion (Ollama's listing) | About 1.7 billion |
| Training text | The run's own count of tokens trained on | WebText, about 40 GB from 8 million web pages (the GPT-2 paper, 2019) **(to recheck)** | Qwen3 technical report **(to read before quoting)** | As 0.6B |
| Cost | None: it ran on this computer | None | None | None |

The four-model table is the measurement phase 2 records on the owner's Mac and saves
as evidence; until then, the lesson's text uses no number from it.

**Next consumer.** The person presses **What was sent** under `qwen3:0.6b`. The bar has
one part, the prompt, with its token IDs from the GGUF tokeniser and the check against
`prompt_eval_count`. They switch to **Answer as a chat** and run the two Qwen models
again: the bar now shows the template's tokens before and after the prompt, and the
thinking part if the model thought. Last, **Look inside in Explore** under the lab GPT
opens Explore on the same run and prompt, where the person can follow how "clocks"
became the likeliest next token.

## Real values, and what is marked as illustration

Measured and saved, per result: the exact request and reply bytes and their SHA-256;
the lab's clock (first token, last byte); the settings actually sent; the runtime's own
fields (for Ollama `prompt_eval_count`, `eval_count`, `load_duration`,
`prompt_eval_duration`, `eval_duration`; for the child its own step times and sampled
memory); the model's identity (run and step; Ollama tag and digest; GPT-2's file
SHA-256s and revision; Claude's model ID from the reply).

Counted by the lab: token IDs and part sizes where the lab has the tokeniser; chances
from a full softmax where the lab or the child computes the logits.

Quoted with a source, never presented as measured: published parameter counts and
training-data sizes, and prices.

Marked as unavailable: anything the runtime does not return. A hosted model's
insides, its tokeniser, its training data and its parameter count. Ollama's chances,
if it does not return them. Thinking text from a model that gives only a summary.

Marked as illustration: any explanatory diagram on the screen, such as the bar's legend
before a result exists, labelled "an example, not your result", as the Learning path's
worked examples are.

## Data, routes and modules

### Server

A new package `server/modellab/other_models/`:

| Module | What it does |
| --- | --- |
| `connectors.py` | The `Connector` protocol: `describe()` (name, runtime, where it runs, the ways it can be sent a prompt, what it can show, status with a reason) and `run(prompt, settings, check_stop) -> Result`. A `Result` holds the text, the exact bytes, the timings, the runtime's own fields, the token IDs and chances where available, and the counts with who made each. |
| `lab_gpt.py` | Through the same path as `/api/generate` (`chat/routes.py`, `work`, `reply_steps`) and the adapter cache, so the lab GPT's result matches Chat and Explore. **Answer as a chat** uses `prepare_chat`. |
| `ollama.py` | Built on `knowledge/ollama_transport.py` and the shared guards (`endpoint`, `_local_tag`, `_remote_fields`, the local-only check). `/api/generate` with `raw` for **Continue this text** and `/api/chat` for **Answer as a chat**; asks for log probabilities only if the installed Ollama is shown to support them. |
| `transformers_child.py` | Starts `examples/other_models/child.py` under the sandbox profile from `tuning/chat_process.seatbelt_profile` (imported, not changed: it is source-locked), with the hub lesson's pattern: take the model slot through `worker.auxiliary_operation`, check free memory, re-hash the model files, no network, no Hub token, `HF_HUB_OFFLINE=1`, kill the whole group on Stop. |
| `hosted.py` | Phase 6 only. |
| `context.py` | Builds the **What was sent** parts for a saved result, reusing `outpost_chat/context.py`'s part kinds and `tokeniser.py` for Qwen3. |
| `store.py`, `runs.py` | One comparison at a time; each saved as `<data>/other_models/<id>/` with a manifest and one folder per result. |
| `routes.py` | Below. |

Routes, under `/api/other-models`:

- `GET /connectors`: every card's description and status. Lists Ollama's models with
  the existing loopback lookup; contacts nothing else.
- `POST /comparisons`: start one (prompt, way of sending, settings, models,
  `confirm_private` when the prompt comes from a dataset marked private). Refused while
  another comparison runs, or while a training run holds the model slot (for the child).
- `GET /comparisons`, `GET /comparisons/{id}`, `POST /comparisons/{id}/stop`.
- `GET /comparisons/{id}/results/{n}/context`: the inspector's parts.
- Progress as `other_models.*` events on the lab's existing event bus (`events.py`).
- Deletion through the shared preview-then-confirm deletion (`deletion.py`), a new kind
  in `deletion_kinds.py`; Storage lists comparisons under Other saved records; Delete lab
  data removes them.

GPT-2 files: a manifest pinning `openai-community/gpt2` at one revision with each
file's size and SHA-256, planned and downloaded only when the person presses the
button, as the hub lesson does for CLIPSeg (`hub_lesson/assets.py`, `manifest.json`).
See the decision below on whether to read an operator's existing GPT-2 folder instead.

### Optional environment

`examples/other_models/`: a pinned `uv` project with `transformers` and `torch` (the
same pins as `examples/hub_models` where possible **(call)**), `child.py` (load, tokenise,
one greedy or seeded generation with logits for each new token, report step times and
the top chances), and `reproduce.py`, the same steps runnable from a terminal for the
lesson's **Run it yourself**. It becomes a new source lock, `runtime/other_models`, with
a recorded first measurement that sets its time and memory limits, as `runtime/hub_models`
did.

### Web

`web/src/features/otherModels/`: `OtherModels.tsx` (three tabs), `ModelCards.tsx`,
`SamePrompt.tsx`, `ResultTable.tsx`, `ChancesCell.tsx`, `WhatWasSent.tsx`, `api.ts`,
`types.ts`, tests beside each. A new nav entry in `app/nav.ts`. The context bar is a new
shared component `web/src/components/ContextParts.tsx` built from the agents lab's
inspector (which already reuses the recorder's part kinds); phase 5 moves the other
views onto it.

### Phase 4: GPT-2 in the lab's own code

The lab's GPT (`server/modellab/model/gpt.py`) is GPT-2's shape: learned position
embeddings, one fused query-key-value projection, a four-times-wide feed-forward layer
with GELU, layer norms and a head tied to the token embedding. GPT-2's weights can be
copied into it as nanoGPT does, with two things the lab does not have: GELU's tanh
approximation as a config choice (GPT-2 uses it; the lab uses PyTorch's exact form, the
default of `F.gelu`) and GPT-2's byte-level BPE tokeniser with its splitting pattern.
Both would be checked against transformers in the optional environment: the same token
IDs on a fixed text, and logits within a tolerance set before the check. Then GPT-2
appears as a read-only model in Explore, Chat and the Microscope's read-only views,
which is where "a hundred times larger" can be seen. This is the largest phase and the
first that changes core model code (`model/gpt.py` is not source-locked; checked with
`scripts/relock.py`'s lock lists on 25 December 2026), so it has its own decision.

## Rules that bind it

- **Connects out only as the direct result of the person's action.** Nothing runs on
  page load. Each comparison is one press of **Run comparison**; GPT-2's download is one
  press after its size is shown; Claude (if approved) is reached only from its own
  press, never as part of "all models".
- **No downloads or keys without the person.** GPT-2's files are planned first (size,
  SHA-256, licence) and fetched on a press. A Claude key, if approved, is typed for the
  session and held in memory only, as the owner decided for gated Hub tokens on
  6 December 2026; never written to the data folder, a log or an error.
- **Private text.** A prompt filled from a dataset marked private needs the existing
  confirmation (`require_private_training_confirmation`) for local models, and is
  refused outright for a hosted model **(call)**.
- **Network mode.** The hosted connector is refused in network mode, because the key
  would cross the home network in plain HTTP.
- **Loading, empty and error states** for every card, the table, each cell and the
  inspector: no Ollama, the local-only setting missing, a model not installed, no GPT-2
  files, the model slot held, a child that ran out of memory or time, a stopped
  comparison, a result whose model has since changed digest.
- **Keyboard**: tabs, model choice, the table and the bar (roving tabindex, as
  `ContextBar.tsx` does). **390 px**: the results table scrolls in its own box
  (`components/TableScroll`), with no page scroll; colour and type tokens only
  (`DESIGN.md`); both themes; reduced motion.
- **Words**: British spelling, sentence case, plain words; "token", never another word
  for it; every control explained through `ControlHelp`, with an entry in the settings
  inventory.
- **Source locks**: no locked file is edited. `chat_process.py`, `hub_lesson/process.py`,
  `hub_lesson/jobs.py`, `training/worker.py` and the `gpt2_*` files are imported or
  copied in pattern only. `python scripts/relock.py --check` must report every lock
  unchanged after each phase.
- **Teaching standard (`lab-sf8`)**: who uses this and why before any term; one example
  carried through text, diagram and real tables; what is measured, counted, reported,
  quoted and unavailable labelled as such; the raw bytes and the terminal steps one
  disclosure away.

## Risks, and what could make it wrong

- **Unequal comparisons that look equal.** Different tokenisers, templates and settings.
  The table must lead with what was sent, and the chances must never share an axis.
- **Ollama's fields.** Whether Ollama 0.40.16 offers `raw` on `/api/generate` and
  log probabilities is not verified; Ollama's documentation and a real request must be
  checked before phase 2. If it does not, the Ollama column says "not given by this
  runtime", and **Continue this text** goes through `/api/chat` with the template, said so.
- **Greedy is not always deterministic.** Ollama and transformers can differ run to run
  on some hardware; the result records a second run's agreement only when asked.
- **Timings on a shared machine.** One measurement, conditions recorded; the first run
  of each model includes loading and is marked.
- **Memory.** GPT-2 in float32 is about 0.5 GB of weights; with Ollama holding a model
  too, a small machine may run short. The child checks free memory first, as the hub
  lesson does.
- **Published figures drift.** Parameter counts, training-data sizes and prices change or
  are quoted wrongly. Each is quoted with its source and date, and a test keeps them in
  one file.
- **Three Ollama clients.** A fourth copy would add drift. The new connector reuses the
  transport and guards; merging the three is left to the refactoring tickets (`lab-hhq`),
  as the owner asked for refactors when the code is next touched.
- **GPT-2 in the lab's code** could disagree with transformers in small ways (GELU form,
  layer-norm epsilon, tokeniser edge cases). The agreement check is the guard; until it
  passes, GPT-2 runs only in the child.
- **A hosted model** costs money, sends the prompt off the machine, and changes without
  notice. Its sampling settings may not be settable: the reference read for this design
  (an Anthropic API guide cached on 3 November 2026) says requests on the newest API
  version that set `temperature` are refused, that current models' thinking cannot be
  turned off on some models, and that the raw thinking text is never returned, only a
  summary **(not verified against Anthropic's documentation on the day)**. Next-token
  chances are not offered by Anthropic's Messages API as far as this reference says
  **(not verified)**.

## How it is tested and accepted

- **Server**: each connector against fakes (an `httpx` mock transport for Ollama as the
  existing tests do; a fake child that speaks the protocol; the lab GPT on a tiny
  authored checkpoint). Exact bytes saved and read back; settings refused or recorded;
  Stop at each stage; the model slot refused while a run trains; private-text and
  network-mode refusals; deletion through the shared preview. Real-Ollama tests opt in
  with `MODELLAB_TEST_REAL_OLLAMA=1` and skip with a stated reason otherwise
  (`server/tests/prerequisites.py`); GPT-2 tests skip without the files.
- **Agreement**: the lab GPT's result equals `/api/generate`'s for the same run, prompt
  and seed. The Qwen3 counts equal `prompt_eval_count`. In phase 4, GPT-2's token IDs and
  logits in the lab's code agree with transformers within the tolerance set beforehand.
- **Web**: each tab's loading, empty and error states; keyboard through tabs, cards,
  table and bar; the chances never drawn on a shared axis; e2e specs at 1440 and 390 px,
  light and dark, on a spare `MODELLAB_E2E_PORT`.
- **Docs**: a concept guide, "Comparing models", with the worked example's real saved
  values; glossary entries; the guide index; `uv run pytest tests/test_docs.py`.
- **Acceptance**: one real comparison on the owner's Mac (lab GPT, GPT-2, two Qwen
  models), saved as evidence and quoted in the guide; a newcomer's walk of the three
  tabs reviewed against `lab-sf8` by a second agent; every claim's source checked.

## Phases

Each phase is built, reviewed by a second agent and merged before the next.

| Phase | What | Rough size |
| --- | --- | --- |
| 1 | The package, the `Connector` protocol, the lab GPT connector, the store, routes, deletion; **Which models** and **Same prompt** with only lab GPTs (two runs side by side, which already teaches tokeniser and training differences). | Medium: about a week of agent work |
| 2 | The Ollama connector, both ways of sending; check `raw` and log probabilities against the installed Ollama first; the first real measurement with two Qwen models. | Small to medium |
| 3 | **What was sent**: the shared `ContextParts` component and the inspector for the lab GPT and Ollama results. | Small to medium |
| 4a | GPT-2 in the sandboxed child: manifest, planned download, `examples/other_models/`, the source lock and its measurement; GPT-2 joins the table and the inspector. | Medium |
| 4b | GPT-2 in the lab's own code: tanh GELU option, byte-level BPE, weight copy, agreement check; GPT-2 in Explore, Chat and the Microscope. | Large: split into tokeniser, weights and views |
| 5 | Optional: move Chat's, the recorder's, the agents lab's and the knowledge lab's context views onto `ContextParts`. | Medium; touches four reviewed screens |
| 6 | Only if the owner approves: the Claude connector. | Medium |

The concept guide and glossary entries are written in the phase that ships the screen
they describe; the README and `docs/CURRENT-STATE.md` are updated when a phase ships.

## Decisions for the owner

1. **A hosted model (Claude) at all.** The owner decided on 6 December 2026 that no lab
   feature uses a hosted API. Options: (a) keep that decision, and the screen explains
   hosted models in text only; (b) build phase 6, off by default: switched on by a
   start-up setting the operator sets, refused in network mode, a key typed per session
   and held in memory only, a separate **Send to Claude** press per request with the
   most it could cost shown first, private-marked text refused, every request's bytes
   and Anthropic's reported usage saved. Recommendation: **(a), keep the decision.** The
   lab's purpose is to show what can be measured, and a hosted model shows only text and
   counts; the lesson that its insides are unavailable can be taught from the cards'
   "what the lab can show" column without spending money or sending text away. Revisit
   if the owner wants the cost and quality gap shown with real numbers.
2. **If (b): how the lab talks to Anthropic.** Anthropic's Python SDK (a new
   dependency in `server/pyproject.toml`) or plain `httpx`, which the server already
   uses. Recommendation: the SDK, which Anthropic's own guidance prefers, behind the
   start-up setting; the new dependency is the owner's call.
3. **Where GPT-2's files come from.** (a) A planned download of `openai-community/gpt2`
   pinned in a manifest (about 0.5 GB **(not verified)**; licence to read before
   pinning, believed to be MIT **(not verified)**); (b) read a GPT-2 folder the operator
   already named in `MODELLAB_GPT2_SOURCES_FILE`; (c) both. Recommendation: **(a)**, the
   same pattern as CLIPSeg, independent of the GPT-2 fine-tuning product, whose locked
   lifecycle should not be bent for a second use.
4. **GPT-2 inside the lab's own code (phase 4b).** It changes `model/gpt.py` (a new GELU
   option) and adds a second tokeniser kind. Options: build it; or leave GPT-2 in the
   child only, with text and chances. Recommendation: build it, after 4a, because it is
   the programme's "same shape, a hundred times larger" lesson and the only way to look
   inside a real pretrained model here.
5. **One context inspector (phase 5).** Moving four reviewed screens onto one component
   reduces drift but risks regressions. Recommendation: do it only when one of those
   screens is next changed, as for the refactoring tickets.
6. **Default settings.** Greedy and 64 new tokens at most. Recommendation: yes; sampling
   is one choice away and recorded.
7. **Grading.** Leave answers ungraded, or add the Falcon checks. Recommendation:
   ungraded in the first release; the Outpost comparison already teaches grading.
8. **The epic.** All seven children are closed. Options: close `lab-5rj` and open a new
   epic from this design, or keep it open with these phases as new children.
   Recommendation: keep `lab-5rj` open and add one child per phase, each carrying the
   `lab-sf8` acceptance text and this design's page-specific evidence.

## Not established while writing

- Whether Ollama 0.40.16 supports `raw` generation and log probabilities, and which
  `/api/show` field gives a parameter count.
- GPT-2's file sizes, SHA-256s, revision and licence on the Hub today.
- Qwen3's published training-data size.
- Whether the built-in sample text has been published elsewhere.
- Anthropic's current prices, sampling rules and token-counting terms (from a cached
  reference only).
- Whether GPT-2 files are already on the owner's Mac.
