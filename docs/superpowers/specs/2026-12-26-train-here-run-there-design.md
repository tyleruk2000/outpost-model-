# Industry track: train here, run there (a lab adapter on Workers AI)

Design for ticket `lab-4gh.10` (epic `lab-4gh`). Written 26 December 2026 by a design
agent with the owner away. It is a design only: no product code. Where the brainstorming
skill would ask the owner a question, the call is made, marked **(call)**, and listed
under "Decisions for the owner" with the options and the reason. Every statement about
the lab is read from the code on `main` at `f1ab4991` or measured on this Mac on 26
December 2026 (named where it is). Statements about Cloudflare were read from its public
developer documentation on 26 December 2026 through a fetch tool that returns a summary
with quotations, not the page as served; each is marked in the table below, and phase 1
re-reads every one, verbatim, before it reaches a page. Nothing about this project, its
owner or this machine was sent in any request; the searches used generic terms only.

## Settled by the builder, 26 December 2026

The reviewer left three points to the builder of phase 1. They are settled here and the
rest of this design is read with them.

**(a) The rules are read once and kept in the repository; nothing is read at build or run
time.** Phase 1 no longer "re-reads every page" as part of building or running anything.
The builder read each Cloudflare page once, on 26 December 2026, as served (the page
address with `index.md`, which Cloudflare's documentation serves as Markdown), with a
plain GET that sent nothing about this project. Every fact the lab relies on is copied
word for word into one small file, `server/modellab/remote_run/workers_ai_rules.json`:
for each fact the quotation, the page's address, the page's own `dateModified` where it
has one, and the date it was read. Each machine value the code uses (the largest rank,
the file size limit, the two file names, the allowed `model_type` values, the accepted
model IDs, the adapter count) names the fact it rests on, and a test checks that the
quotation holds the value. What could not be read or is not stated is listed in the same
file under `not_checked`, with why; nothing is filled in from memory. The product and
every test read only this file, offline. The file has a due date (read date plus 90 days
**(call)**); after it the screen says the record is due for a fresh check, and it still
works. Refreshing it is a deliberate act by a person or an agent allowed to read the
pages, in its own commit, never a step of the build, a test or the server.

**(b) Deleting what was deployed, after a restart, without keeping the token.** A deploy
record keeps the fine-tune's **name** in full (the lab makes it, `modellab-<run>-step-<n>`;
it holds no secret), the fine-tune's id as a SHA-256 with its last four characters, and
the account ID as a SHA-256 only. It never holds the token. **Delete on Workers AI**
asks for the account ID and a token again, then: (1) checks the typed account ID hashes
to the recorded one, and refuses before any request if not; (2) on the press, lists the
account's fine-tunes (`GET .../ai/finetunes`), finds the one with the recorded name, and
refuses unless its id hashes to the recorded id; (3) sends `DELETE
/accounts/{account_id}/ai/finetunes/{finetune_id}`, the endpoint the API reference
documents (read 26 December 2026, recorded in the rules file). So a restart loses
nothing a deletion needs. If the fine-tune is no longer listed, the record says it was
not found and offers to forget the record. The page always shows the equivalent `cf ai
finetunes delete <FINETUNE_ID>` command and the dashboard route as text. Deleting an
export locally (Storage) keeps its deploy record until the fine-tune is deleted or the
person chooses to forget it, and Storage says so.

**(c) An overall time limit for every request and every action.** `cloudflare.py` keeps
httpx's per-operation limits (connect 10 s, read, write and pool 30 s each) and adds an
overall deadline that httpx does not have: 120 s for each request, from just before it
is sent to the end of the reply, and 300 s for a whole action (a deploy's three
requests, or a delete's two) **(call)**. The lab enforces them itself: the upload body is
sent from a generator that checks the deadline between chunks, and the reply is read
in chunks that check the deadline and the byte cap, so a slow trickle cannot hold the
request open. Passing a deadline closes the client and ends the action; the result says
which request was under way, that it may already have reached Cloudflare, and what was
already created on the account and how to delete it. Nothing retries by itself.

**Also decided for phase 1.** The screen is **Train → Run elsewhere**
(`/train/run-elsewhere`), a sixth Train tab, as decision 4 recommends. The eligibility
check in phase 1 assesses each saved adapter by the fixed recipe of the kind of run that
made it (rank, target layers, number type, worked-out size), which each kind's own
saved-file checks already enforce; it does not open the saved files. Phase 2's export
reads the file's header when it actually reads the file. The check needs only the base to
refuse, and says so first; the shape checks are still shown, so a person sees that the
Qwen adapter's shape would fit and only its base does not.

**What the record of 26 December 2026 changed in the table below.** The table was made
from a summarising tool; the rules file supersedes it, and where they differ the file is
right. Read as served: the REST delete endpoint is documented; the Mistral LoRA model's
input schema lists `stream`, and its output schema gives `usage` as `prompt_tokens`,
`completion_tokens` and `total_tokens`; of the 53 model pages in the catalogue, four show
"LoRA | Yes" (`@cf/mistral/mistral-7b-instruct-v0.2-lora`,
`@cf/qwen/qwen2.5-coder-32b-instruct`, `@cf/meta/llama-3.2-11b-vision-instruct`,
`@cf/meta/llama-guard-3-8b`); several other pages list a `lora` input without that row,
and the rules file counts only the row; the AutoTrain tutorial names
`mistralai/Mistral-7B-Instruct-v0.2` as the Hugging Face base for Mistral (no revision);
the page's example requests now use `messages`, while the model's input schema requires
`prompt`.

## The short answer first

**Nothing the lab trains today can run on Workers AI.** The lab makes LoRA adapters for
three bases: its own small GPT (`server/modellab/model/lora.py`), GPT-2 (local GPT-2
fine-tuning, still off) and Qwen3-0.6B (the chat lesson and own chat examples). Workers AI
accepts adapters only for its own list of base models, and none of those three is on it
(table below, read 26 December 2026). An adapter is a correction to one exact set of
base weights; it cannot be moved to another base.

**The smallest real path** is to train a new adapter on the smallest base Workers AI
accepts adapters for, `@cf/mistral/mistral-7b-instruct-v0.2-lora`, whose public weights
are Mistral-7B-Instruct-v0.2 (Apache 2.0). Those weights are **not on this Mac**
(searched 26 December 2026: no Hugging Face cache of them, and Ollama holds only
`qwen3` models, which are quantised GGUF files and could not be trained on anyway). The
safetensors files are 14.48 GB (three shards, Hugging Face file list, read 26 December
2026). The Mac is an M2 Max with 32 GiB of memory and had 45 GiB of disk free when
checked. Training a rank-8 adapter on a 7-billion-parameter model in bfloat16 is an
**estimate** of about 15 to 18 GB at its peak (worked out below); it has not been tried
here, and the lab's chat recipe, which runs in float32 on the CPU, would need about
29 GB for the weights alone, so the recipe cannot simply be pointed at the bigger model.

So the design is in two halves. Everything up to the last phase is local and needs no
account: the eligibility check that says *why* the Qwen adapter cannot go, the export
format and its checks, the deploy plan that shows every byte that would be sent, the
recorded-evidence lesson, and (after the owner approves one download) a Mistral adapter
trained on this Mac. The last phase alone connects to Cloudflare, with the owner's own
account and token, and only when the person presses **Deploy** or **Run on Workers AI**.

## Intent

The owner's idea (26 December 2026): train a LoRA in Model lab and run it on Cloudflare
Workers AI, "deployed only when the person presses a button". He hopes to work at
Cloudflare; he wants to understand serverless inference with custom adapters from
having done it with his own model, not from a diagram.

**Who does this outside the lab.** A small team that has a few hundred examples of the
answers they want (a support desk's tone, a product's form-filling rules, a narrow
classification) and does not want to run GPUs. They fine-tune an adapter, a file of a few
megabytes, on a machine they control, then upload only that file to a provider that
already serves the base model to many customers. The provider keeps the large base in
memory once and applies each customer's small adapter per request. The questions they
face are this lesson's: is my base accepted, does my file have the shape the provider
wants, what exactly leaves my machine, does the provider's copy answer as mine did, how
long does a request take there against here, and what does it cost.

**The real problem this solves in the lab.** The lab shows training and local use in
depth, and one export (to Ollama, `docs/export-for-ollama.md`) that stays on the machine.
It has no lesson on the step most real fine-tunes take next: handing a small artefact to
someone else's servers, under their rules, and checking it came out the same.

## What exists today (read in the code)

| Part | Where | What this lesson takes from it |
| --- | --- | --- |
| Lab GPT adapters | `server/modellab/model/lora.py`, Model tree | The lesson's own LoRA explanation and maths (W = W0 + (alpha / r) B A). The architecture is the lab's own, so no provider can serve it. |
| Chat lesson adapter | `runtime/chat_tuning/policy.json` (`recipe.adapter`), `examples/standard_tools/chat_tuning/` | Qwen3-0.6B, `r` 8, `lora_alpha` 16, `target_modules` `q_proj`, `v_proj`, no dropout, no bias, float32 on the CPU, 12 updates. Source-locked; read only. |
| Own chat examples | `server/modellab/tuning/chat_run.py`, `chat_saved.py` | Saves `step-<n>.safetensors` with a `manifest` in the header metadata and tensors named `adapter.base_model.model.model.layers.<i>.self_attn.{q,v}_proj.lora_{A,B}.default.weight`, float32. `chat_saved.py` has the bounded header reader to copy the style of. |
| Export to Ollama | `examples/standard_tools/chat_export/merge.py` and the rest of `chat_export/` | The shape of an export: checked steps, each with a receipt, a refusal for a file whose names or values are wrong (`read_adapter`), an independent check of the result. Source-locked (`runtime/chat_export/`); read only, nothing in it is changed. |
| Asset download | `server/modellab/tuning/chat_assets.py`, `chat_asset_manifest.json` | How the Qwen3-0.6B files are downloaded only when asked, each file's size and SHA-256 pinned, the total shown first. The Mistral download follows the same pattern with its own manifest. |
| Outbound rule | `docs/architecture.md`, "Explicit outbound actions"; `hosts.require_page` | A request that connects out is a POST (Origin checked) or a GET carrying `X-Modellab-Page: 1` (`hosts.require_page`). The deploy and remote run routes are POSTs. |
| Secrets the lab holds | `fleet/identity.py` (fleet key on disk), Hub requests send fixed headers only "whatever `HF_TOKEN` says" (`hub_lesson/hub_check.py`) | The lab already refuses to read a provider token from the environment for the Hub. This design holds the Cloudflare token in memory only (decision 3). |
| Latency words | glossary: Latency, Cold start, Time to first token, Bearer token, Adapter, LoRA, Merge, Safetensors, Chat template | Reused; new words are listed under "Glossary". |
| Sister tickets | `lab-4gh.8` (gateway: cost and latency in front of Ollama), `lab-4gh.9` (edge inference: time to first token, cold start) | Both drafted on 26 December 2026 (`2026-12-26-gateway-lesson-design.md`, `2026-12-26-edge-inference-lesson-design.md`). This lesson measures latency the same way so the three can be read together; it does not wait for them. |

## What Cloudflare's documentation says (read 26 December 2026)

Every row was read through the fetch tool on 26 December 2026. "Summary" means the tool
returned its own summary with quoted phrases; phase 1 re-reads each verbatim. Pages'
`dateModified` is given where the tool found one.

| Fact | Page | Status |
| --- | --- | --- |
| Only two files are accepted, named exactly `adapter_model.safetensors` and `adapter_config.json`. | Using LoRA adapters, `https://developers.cloudflare.com/workers-ai/features/fine-tunes/loras/` (dateModified 2026-12-08) | Summary |
| `adapter_config.json` must carry `"model_type"`, one of `mistral`, `gemma` or `llama`; the example also shows `target_modules` (`q_proj`, `v_proj`) and `"task_type": "CAUSAL_LM"`. | Same page | Summary |
| Rank: "r <= 8", with larger ranks up to 32 allowed. Each adapter file must be under 300 MB. Up to 100 adapters per account. Asset files cannot be edited after upload; a change means a new fine-tune. | Same page | Summary. The rank sentence reads oddly in the summary; phase 1 must quote it. The changelog of 11 April 2025 (`https://developers.cloudflare.com/changelog/post/2025-04-11-new-models-faster-inference/`) says the maximum rank became 32 and the file limit 300 MB, "previously limited to rank of 8 and 100MB". |
| The base model must not be quantised. | Same page | Summary |
| LoRA support is in open beta and "free during this period". | Same page | Summary |
| Upload by REST: `POST https://api.cloudflare.com/client/v4/accounts/{ACCOUNT_ID}/ai/finetunes` with JSON `model`, `name`, optional `description`; then, per file, `POST .../ai/finetunes/{FINETUNE_ID}/finetune-assets/` as `multipart/form-data` with fields `file_name` and `file`. List with `GET .../ai/finetunes`. Wrangler (`npx wrangler ai finetune create <model> <name> <folder>`) and a `cf ai finetunes` CLI do the same. | Same page | Summary |
| Delete: the `cf ai finetunes delete <FINETUNE_ID>` command exists. | Same page | Summary. The REST delete endpoint was **not checked**. |
| Calling: the run request carries `lora` (the fine-tune's id or name) and `raw: true` to skip the provider's chat template; the page recommends the template the adapter was trained on. REST: `POST https://api.cloudflare.com/client/v4/accounts/{ACCOUNT_ID}/ai/run/<model>`. | Same page | Summary |
| Authentication: a Cloudflare API token with Workers AI edit permission (the page names the accepted permissions as "Workers AI Write" among others); `Authorization: Bearer <token>`. The getting-started page says a custom token needs "Workers AI - Read" and "Workers AI - Edit", and that the account ID is copied from the Workers AI page of the dashboard. | Same page; REST API getting started, `https://developers.cloudflare.com/workers-ai/get-started/rest-api/` (dateModified 2026-12-24) | Summary |
| `@cf/mistral/mistral-7b-instruct-v0.2-lora`: LoRA "Yes"; context window 15,000 tokens; inputs include `prompt` (required), `lora`, `raw` (default false), `max_tokens` (default 256), `temperature` (default 0.6), `seed`; output `response` and a `usage` object whose fields the page does not list. No price shown. | `https://developers.cloudflare.com/workers-ai/models/mistral-7b-instruct-v0.2-lora/` (no dateModified found) | Summary. `usage` fields **not checked**. |
| Other models whose page shows LoRA "Yes" and a `lora` input: `@cf/qwen/qwen2.5-coder-32b-instruct` ($0.66 and $1.00 per million input and output tokens), `@cf/meta/llama-3.2-11b-vision-instruct` ($0.0485 and $0.676; needs a first request accepting Meta's licence). `@cf/meta/llama-guard-3-8b` shows LoRA "Yes" but no `lora` input. | Each model's page under `https://developers.cloudflare.com/workers-ai/models/` | Summary |
| Pages showing no LoRA: `@cf/google/gemma-4-26b-a4b-it`, `@cf/mistralai/mistral-small-3.1-24b-instruct`. The 2025 changelog's Gemma 3 12B and the older Gemma 2B and 7B LoRA models no longer have pages (404 on 26 December 2026); Gemma 3 12B still has a row on the pricing page. | Model pages; pricing page | Summary. **The models page did not expose its LoRA filter to the tool, so a complete current list was not obtained.** Phase 1 records the list from each model page. |
| Price: 10,000 neurons a day free; $0.011 per 1,000 neurons beyond that, on the Workers Paid plan only ("N/A - Upgrade to Workers Paid" on Workers Free). The per-model table has no row for `mistral-7b-instruct-v0.2-lora`, and the page does not say whether adapter requests are billed. | Pricing, `https://developers.cloudflare.com/workers-ai/platform/pricing/` (dateModified 2026-12-23) | Summary |
| Rate limit: 300 requests a minute for text generation unless the model needs Workers Paid; nothing specific to LoRA or fine-tunes. | Limits, `https://developers.cloudflare.com/workers-ai/platform/limits/` (dateModified 2026-12-11) | Summary |
| Which exact upstream weights (repository and revision) Cloudflare's Mistral LoRA base uses. | None found | **Not checked.** The model page names no upstream revision. |
| The tensor names Cloudflare expects inside `adapter_model.safetensors`, and whether float32 is accepted. | None found | **Not checked.** The design writes PEFT's own `save_pretrained` names and float16 (below); the first real deploy is the test. |

Outside Cloudflare, read the same day: Mistral-7B-Instruct-v0.2 on Hugging Face
(`https://huggingface.co/mistralai/Mistral-7B-Instruct-v0.2`): Apache 2.0, 7B parameters,
BF16, no access gate shown, prompts wrapped in `[INST]` and `[/INST]`; its file list gives
three safetensors shards of 4.94, 5 and 4.54 GB (14.48 GB) and the same weights again as
`.bin` files, which the download skips; its `config.json`: hidden size 4096, 32 layers,
32 attention heads, 8 key-value heads, vocabulary 32,000, `model_type` `mistral`.

## Can the lab's adapters go? The eligibility check

The check is the first thing the lesson shows, and it is real code run on the person's
own saved adapters. It answers one question per saved adapter, with every reason:

| Saved adapter | Base | Accepted base? | Shape fits the provider's rules? | Verdict |
| --- | --- | --- | --- | --- |
| A Model tree adapter | The lab's GPT | No: not a model the provider serves | Not asked | Cannot run there |
| A GPT-2 fine-tune (when switched on) | GPT-2 | No | Not asked (a full fine-tune, not an adapter) | Cannot run there |
| Own chat examples, step 12 | Qwen3-0.6B | No | Yes: rank 8, `q_proj` and `v_proj`, about 4.6 MB in float32 (worked out: 28 layers x 8 x ((1024 + 2048) + (1024 + 1024)) = 1,146,880 numbers, from the shapes the chat lesson's contract requires, `(8, 1024)` and `(2048 or 1024, 8)` in `tuning/chat_lesson_contract.py`, and the total `examples/standard_tools/chat_tuning/recipe.py` checks) | Cannot run there: wrong base |
| A Mistral adapter (phase 4) | Mistral-7B-Instruct-v0.2 | Yes, as `@cf/mistral/mistral-7b-instruct-v0.2-lora` | Rank 8 at most 32; about 13.6 MB float32, 6.8 MB float16 (below); names written in PEFT's form | Can be exported |

The page says plainly, in the first lines: "Your adapters were trained on Qwen3-0.6B.
Workers AI does not offer that model, so it cannot apply them. An adapter only works on
the exact model it was trained on." The accepted list is a dated record in the lab
(`remote_run/workers_ai_rules.json`, below), not fetched: the page says "list read 26 December
2026 from Cloudflare's documentation" and shows when it is due for a fresh check.

**Worked size of the Mistral adapter** (worked out from the published `config.json`, not
measured): a query projection is 4096 x 4096 and a value projection 4096 x 1024 (8 key-value
heads of 128). At rank 8, A and B for one query layer hold 8 x (4096 + 4096) = 65,536
numbers, for one value layer 8 x (4096 + 1024) = 40,960; for 32 layers, 32 x 106,496 =
3,407,872 numbers, which is 13,631,488 bytes in float32 or 6,815,744 in float16, plus a
small header. Under the 300 MB limit by a factor of 22 even in float32.

**Worked memory for training it** (an estimate, to be replaced by phase 4's measurement):
7.24 billion weights x 2 bytes = about 14.5 GB in bfloat16; the 3.4 million trainable
numbers with AdamW's two moments in float32 add about 55 MB; activations for one example
of 128 positions are well under 1 GB by the same arithmetic as the glossary's Activations
entry. So about 15 to 18 GB at the peak. In float32 the frozen weights alone are about
29 GB, which this 32 GiB Mac cannot hold beside the system.

## Goals

1. Say first, with the person's own saved adapters, whether each can run on Workers AI,
   and why not when it cannot.
2. An export that writes exactly the two files Workers AI asks for, checked locally:
   names, shapes, rank, data type, size limit, config fields, and a round trip that
   reloads the exported files and gets the same logits as the lab's own adapter.
3. A deploy plan that lists every request that would be sent: method, address, the
   fields and their values, each file with its size and SHA-256, and the token shown only
   as "Bearer" and its last four characters. Nothing is sent to make the plan.
4. A Deploy button that sends that plan and nothing else, only when pressed, only with
   the owner's own account ID and token, which the lab never writes anywhere.
5. The same prompt, as the same text, run here and there: replies side by side, latency
   measured at both ends, tokens counted, and a price worked out from the published
   rate, labelled as worked out, or "no published rate" when there is none.
6. A lesson that teaches all of it to a person with no account, from a recorded run that
   says it is recorded, when and where.

## Non-goals

- Training on Cloudflare, or any provider's fine-tuning service.
- Uploading a full or merged model. Workers AI's custom-model routes, if any, were not
  checked and are not in scope.
- Any base other than `mistral-7b-instruct-v0.2-lora` in the first release. Qwen 2.5
  Coder 32B and Llama 3.2 11B Vision are accepted bases but are about 4.4 and 1.5 times the size of Mistral 7B (worked out from their names); their training memory on 32 GiB was not
  estimated.
- A Worker script, Wrangler, or the `cf` CLI inside the lab. The lab calls the REST API
  itself so it can show each request; the lesson shows the equivalent commands for
  people to run by hand (progressive disclosure).
- Remembering a token between sessions (decision 3).

## Anti-goals (failure even if it works)

- Any connection to Cloudflare without a press on Deploy, Run on Workers AI or Delete on
  Workers AI, including on page load, in a test, in a check or in a retry after a restart.
- A token, an account ID or a fine-tune ID in a log line, an error message, a saved
  record, a trace, evidence shipped in the repository, or the browser's storage.
- An export that "probably works": a file sent without the local round trip passing.
- A comparison that compares different prompts: the local and remote side must be given
  the same text, with the chat template applied once by the lab (`raw: true` remotely).
- A price that looks measured. Every price is "worked out from the published rate read
  on <date>", or "no published rate for this model on <date>".
- Implying the lab can see inside the remote model. The remote side is a black box: the
  lesson says it cannot check Cloudflare's weights, only compare what comes back.

## Approaches considered

1. **Export the existing Qwen3-0.6B adapter anyway.** Refused by the provider's rules; no
   accepted base. Kept only as the eligibility lesson's first example.
2. **Train a Mistral-7B-Instruct-v0.2 adapter on this Mac (chosen).** The smallest
   accepted base; Apache 2.0, ungated as shown; fits the Mac in bfloat16 by estimate; the
   adapter is far under the size limit. Costs a 14.48 GB download (owner's decision) and a
   new training runner, because the chat lesson's runner and policy are source-locked
   and pinned to Qwen.
3. **Train elsewhere (a rented GPU) and only deploy from the lab.** Defeats "train here".
4. **A Worker script the person deploys with Wrangler.** More real-world, but puts code
   on the person's account and needs Node tooling; the lesson shows it as text instead.
5. **Wait for a smaller accepted base.** Possible later; the eligibility list is data,
   so a new base is a new row and a check, not a redesign.

## Words used

The lesson uses these words, each in the glossary before it is used (existing entries
are reused where they exist):

- **Base model** (existing sense): the fixed weights an adapter corrects.
- **Accepted base (for a provider)** (new): a base model a provider serves and allows
  adapters for. Each provider keeps its own list; the lab's copy is dated.
- **Serverless inference** (new): running a model on a provider's machines per request,
  paying per use, without renting or managing a machine.
- **Fine-tune (Workers AI)** (new): Cloudflare's name for an uploaded adapter: a named
  record on the account that holds the two asset files.
- **Deploy plan** (new): the list of requests the lab would send, made and shown before
  anything is sent.
- **API token (Cloudflare)** (new, beside Access token and Hub token): a secret from the
  person's Cloudflare account that lets a program act on it. The lab never stores it.
- **Account ID** (new): the identifier of a Cloudflare account, part of every request
  address. Not a secret, but it identifies the person, so it is treated like one.
- **Neuron (Workers AI)** (new; distinct from the existing **Neuron**): Cloudflare's unit
  of billing for Workers AI. The entry says it has nothing to do with a network's neurons.
- **Round trip (of an export)** (new): reloading the exported files and checking they
  give the same numbers as the original.
- **Recorded evidence** (new, if `lab-4gh.9` has not added it): a saved real run shown
  to people who cannot run it themselves, with when, where and by whom it was made.

## What the person sees

One new screen, **Train → Run elsewhere** (`/train/run-elsewhere`) **(call)**, and a
link to it from each saved adapter step (own chat examples, the chat lesson, and the
Mistral run). It is reached from the industry track's serving chapter as well. It has
four parts, top to bottom, each a section with a heading; at 390 px they stack, tables
scroll in their own boxes.

**1. Where this sits (always shown, no account needed).** A diagram (SVG, tokens only,
text alternative beside it): "Your Mac: examples → training → adapter file (6.8 MB)" →
"Export: two files, checked" → "Cloudflare: base model already loaded + your adapter" →
"A request: your prompt → reply". Under it, one paragraph on who does this and why, and
what stays fixed (the base, on both sides) and what moves (the adapter only).

**2. Can it run there?** The eligibility table above, built from the person's own saved
adapters. States: loading (skeleton rows); empty ("No saved adapters yet. Train one in
Own chat examples or the Mistral lesson.", with links); error (the server's message and
Retry); a row per adapter with its verdict and, under a disclosure, each check with its
value and the rule it was checked against and that rule's source and read date.

**3. Export (local).** For an eligible adapter: an **Export** button. Progress, then each
check as a row (passed or failed, the value, the rule). On success: the two files, each
with its size and SHA-256, the `adapter_config.json` shown in full, the tensor list under
a disclosure, and the export folder's path, to copy (the lab has no Show in Finder control), for people who want to
upload by hand, with the matching `curl` and Wrangler commands as text. For an ineligible
adapter the button is absent and the reason is shown instead.

**4. Deploy and compare (connects out).**

- Before any account details: "This part sends your adapter to Cloudflare. It needs
  your own Cloudflare account and API token. Nothing is sent until you press Deploy."
  Then **What a recorded run looked like** (below) is open by default when no deploy has
  been made.
- **Account ID** and **API token** fields (the token is a password field). Under them:
  "The token stays in this page's memory and the lab server's memory for the length of
  one action (a deploy is three requests). It is not saved, logged or shown again. Closing or reloading the page
  forgets it."
- **Show what will be sent** (local; no connection) turns the export into the deploy
  plan: a numbered list of the three requests, each with method, full address (account
  ID shown), headers (`Authorization: Bearer ••••` and the last four characters),
  the JSON body or the form fields with file name, size and SHA-256. Also: "This
  creates a fine-tune named `modellab-<run>-step-<n>` on your account. Cloudflare allows
  100; you have used: unknown." (Phase 3 as built says the lab does not know: it asks
  Cloudflare nothing before or during a deploy. The plan also lists the headers the client
  adds to every request, `User-Agent: modellab`, `Accept: application/json` and
  `Accept-Encoding: identity`, and the client sends no other; review of 27 December 2026.)
- **Deploy** is enabled only while the plan on screen is the plan the server holds (the
  request carries the plan's SHA-256). A confirmation states the address host and the
  bytes to be sent. Progress per request; each reply's status and Cloudflare's error
  text (with the token and account ID removed) on failure; on success, the fine-tune's
  name and id.
- **Compare here and there**: one prompt field, prefilled with a held-back example of
  the run's own data **(call)**, `max_tokens` and `seed` fixed and shown. **Run here**
  needs no account. **Run on Workers AI** connects out. The result table is described
  under "What is measured".
- **Delete on Workers AI**: removes the fine-tune from the account by the documented
  `DELETE .../ai/finetunes/{finetune_id}`, found again by its recorded name after a
  restart (settled point (b)); the `cf ai finetunes delete` command is shown as text too.

States for part 4: no export yet (the plan button is disabled, with why); plan shown;
deploying (progress, Stop does not unsend a request already sent, and says so); deployed;
failed (which request, Cloudflare's status and its message cleaned of secrets, what was
already created on the account and how to delete it); offline (a connection error says
the lab could not reach `api.cloudflare.com`, nothing else). Keyboard: every control in
reading order, the plan list is a real list (phase 3 as built: the confirmation is the
lab's in-page question, `AskFirst`, as every other "ask first" in the lab: its heading takes
focus, Escape or Not now closes it and gives focus back, and no stray Enter confirms it,
since the focused heading has no action), the confirmation was designed as a dialog that traps
focus and returns it. Both themes, tokens only.

## One worked example, end to end

The figures here are illustrations of the shapes until phase 4 and phase 6 replace them
with measured values; the page shows only measured ones.

1. The person has a Mistral adapter run (phase 4) trained on the lab's authored
   support-desk examples, saved at step 12.
2. **Can it run there?**: "Mistral-7B-Instruct-v0.2 → accepted as
   `@cf/mistral/mistral-7b-instruct-v0.2-lora` (list read 26 December 2026); rank 8 ≤ 32;
   `q_proj`, `v_proj`; 6,815,744 bytes of tensors < 300 MB". Verdict: can be exported.
3. **Export** writes `adapter_model.safetensors` (128 tensors, float16: 32 layers, A and B for `q_proj` and `v_proj`) and
   `adapter_config.json`:
   ```json
   {"base_model_name_or_path": "mistralai/Mistral-7B-Instruct-v0.2", "model_type": "mistral",
    "peft_type": "LORA", "task_type": "CAUSAL_LM", "r": 8, "lora_alpha": 16,
    "lora_dropout": 0.0, "bias": "none", "target_modules": ["q_proj", "v_proj"]}
   ```
   The round trip loads the base plus the exported files with PEFT and compares logits
   with the lab's own saved adapter on three fixed prompts: largest difference shown, the
   tolerance and why (float16 rounding of the adapter), the top token at every position.
4. **Show what will be sent**: three requests, 6.8 MB plus about 400 bytes in all.
5. **Deploy**: the three requests, each with its status and time.
6. **Compare** with the prompt `[INST] My order arrived damaged. What do I do? [/INST]`:
   the table below fills in; the lesson then asks the person to read the two replies:
   the same adapter on the same base should give close but not necessarily identical
   text (different hardware, kernels and number formats; Cloudflare's sampling at the
   same seed is not the lab's), and where they differ.

## What is measured and how it is labelled

One table per comparison, each value with its label:

| Row | Here (this Mac) | There (Workers AI) | Label |
| --- | --- | --- | --- |
| Prompt text and its SHA-256 | the same value | the same value | Measured (the bytes sent) |
| Prompt tokens | Mistral tokeniser's count | `usage` field if present, else "not reported" | Measured; remote as reported by Cloudflare |
| Reply tokens | counted | `usage` if present, else counted by the lab from the reply text, marked "counted here" | Measured, or counted here |
| Total time | from request to last token, in the lab's process | from just before the request leaves the lab to the end of the reply, by the lab's clock | Measured; remote includes the network and any cold start, and says so |
| Time to first token | with streaming here | with `stream: true` there [`stream` is not among the inputs read above: not checked] | Measured |
| Load time | the base's load, measured once, shown apart | not visible: "Any loading on Cloudflare's side is inside the total" [whether Cloudflare keeps the base loaded: not checked] | Measured here; not observable there |
| Price | electricity not worked out: "no price" | worked out from the published rate: neurons per million tokens x tokens x $0.011 per 1,000 neurons, only if Cloudflare publishes a rate for this model; otherwise "No published rate for this model on 26 December 2026; LoRA inference was described as free during the open beta" | Worked out, with the rate's source and date; never measured |
| The replies | text | text | Measured; side by side, differences highlighted by words |

Three runs each way by default **(call)**, all shown, median beside them, with the note
that three runs are not a benchmark. Network time is not split out, because the lab
cannot see inside it; the lesson says so instead of guessing.

## What a person with no account sees

The recorded evidence: one file, `server/modellab/remote_run/evidence/recorded.json`,
made by phase 6 from the owner's own real run, then cleaned: the account ID, fine-tune
ID and any request IDs replaced by `<account>`, `<finetune>` and `<request>`; the
token was never in it. It holds the export's checks and hashes, the deploy plan as sent
(with the placeholders), each reply's status and timing, and the comparison table.

It is shown in parts 3 and 4 under a heading **Recorded on 2026-12-<dd> on the owner's
Mac and Cloudflare account**, with a band saying "Recorded run: not made by you, not live.
Cloudflare may have changed since." Its numbers carry the label "recorded". Until phase 6
exists the band says "No recorded run yet" and the section shows the deploy plan from the
person's own export (or the test fixture's, labelled "example plan from the lab's test
adapter, not a real model") so the requests can still be read. A test checks the file
has no value that looks like a token, a 32-character hexadecimal account ID or a
fine-tune UUID.

## How it fits the architecture

### Server (all new files)

- `server/modellab/remote_run/workers_ai_rules.json`: the dated record of what was read from
  Cloudflare: accepted bases (id, upstream name, `model_type`, the source page and the
  read date), the rank and size limits, the required file names and config fields, the
  published rate if any. The page reads it; nothing is fetched.
- `remote_run/eligibility.py`: given a saved adapter's header (read with a bounded
  safetensors header reader in the style of `chat_saved.py`, without loading tensors),
  returns the verdict and each check.
- `remote_run/export.py`: reads the saved step, maps the tensor names (drop the
  `adapter.` prefix and the `.default` segment: PEFT's `save_pretrained` writes
  `base_model.model.model.layers.<i>.self_attn.q_proj.lora_A.weight`), converts to
  float16 **(call; decision 5)**, writes `adapter_model.safetensors` with a hand-written
  safetensors writer (the format is an 8-byte length, a JSON header and the bytes) and
  `adapter_config.json`, into a hidden folder renamed into place when every check has
  passed, as `merge.py` does.
- `remote_run/roundtrip.py`, run as a child process under the standard-tools
  environment (it needs `transformers` and `peft`, which the server does not have), in a
  new folder `examples/standard_tools/remote_run/`: loads base plus exported adapter with
  PEFT and base plus the lab's adapter applied by hand, and compares logits. On the
  Mistral base it needs the downloaded weights; its tests use a tiny random
  `MistralConfig` model built in the test (two layers, width 64) so it runs anywhere.
- `remote_run/plan.py`: builds the deploy plan from an export and the account ID; pure,
  no network; its SHA-256 is over its canonical JSON with the token excluded.
- `remote_run/cloudflare.py`: the only module that connects out. An `httpx.Client` made
  per action with a fixed base `https://api.cloudflare.com/client/v4/`, no redirects
  followed, per-operation time limits and an overall deadline per request and per action (settled point (c)), a cap on reply bytes, no proxy from the
  environment (`trust_env=False`), and the transport passed in (tests pass
  `httpx.MockTransport`). Every exception and every reply body passes through one
  `redact()` that replaces the token, the account ID and the fine-tune ID before it
  can reach a log, an error or a record.
- `remote_run/routes.py`, registered in `app.py`:
  - `GET /api/remote-run/adapters`: saved adapters with verdicts. Local.
  - `POST /api/remote-run/exports`: `{run_id, step}` → export id; job with progress.
  - `GET /api/remote-run/exports/{id}`: files, hashes, checks, round trip receipt.
  - `POST /api/remote-run/exports/{id}/plan`: `{account_id}` → the plan and its SHA-256.
    Local; the account ID is held in server memory with the plan for 10 minutes
    **(call)** and not written.
  - `POST /api/remote-run/exports/{id}/deploy`: `{plan_sha256, api_token}`. Refused
    unless the plan is current and the export's files still have their hashes. Connects
    out. Writes a deploy record.
  - `POST /api/remote-run/compare`: `{export_id, prompt, side: "here" | "there",
    api_token?}`. `there` connects out.
  - `POST /api/remote-run/deploys/{id}/delete`: `{api_token}`. Connects out.
  - `GET /api/remote-run/evidence`: the recorded evidence file.
  All POSTs, so the Origin check of "Explicit outbound actions" applies; the token is
  read from the body, never a header the access log records, never a query string.
- Deletion and storage: a new kind `remote-run-export` in `deletion_kinds.py` style, so
  Storage lists exports and deletes them; deleting locally says it does not delete the
  fine-tune on Cloudflare and points to Delete on Workers AI.
- The Mistral training (phase 4) is a new runner, `examples/standard_tools/mistral_lora/`,
  with its own `runtime/mistral_lora/policy.json` and a new lock
  `runtime/mistral_lora/source-hashes.json` (new files; `scripts/relock.py` finds locks by
  globbing, so nothing existing changes). It copies the chat lesson's guarded-process
  pattern but not its files. Its download manifest, `server/modellab/remote_run/
  mistral_manifest.json`, pins the three safetensors shards, tokeniser and config by size
  and SHA-256 at a fixed Hugging Face revision, downloaded only when the person presses
  Download on the Mistral lesson's setup step, as the Qwen files are.

### Stored formats (under `<data>/remote-run/`)

- `exports/<id>/adapter_model.safetensors`, `adapter_config.json`, `export.json`
  (`version`, source run, step and the saved file's SHA-256, base, rules record version,
  each check with value and outcome, round-trip receipt, both files' sizes and SHA-256).
- `deploys/<id>.json` (`version`, export id, the plan's SHA-256, the account ID as a
  SHA-256 only, each request's method, path with `<account>` placeholder, status, time
  in milliseconds, the fine-tune name in full (settled point (b)), the fine-tune id as a SHA-256 plus its last four
  characters for display, created and deleted times). Never the token.
- `compares/<id>.json`: the table above, the prompt, the replies, the settings. **Not
  built in phase 3, by decision of its review (27 December 2026):** a comparison is shown
  on the page and not saved. Until phase 4 the two sides are different models (here a tiny
  random-weight model with Mistral's layout, there Mistral 7B), so a saved table would keep
  numbers that teach nothing about the adapter, and reply text from Cloudflare that the lab
  has no use for. Phase 4, with the real base on both sides, decides whether to keep them,
  and phase 6's recorded evidence holds the one comparison the lesson shows.
- All written whole with the lab's durable write, as the agents lab does.

### Web

`web/src/features/remoteRun/` with the screen, the four sections, the plan list, the
comparison table and a `remoteRunApi.ts`. The token lives in a React ref inside the
section, not state that a dev tool persists, not `localStorage`, cleared on unmount and
after each request **(call; decision 3)**. Uses existing table, disclosure, dialog and
progress components and design tokens.

## Source locks

No locked file is edited. Read but not changed: `runtime/chat_tuning/policy.json` and the
chat tuning runner (lock `chat_tuning`), `examples/standard_tools/chat_export/*` (lock
`chat_export`), `chat_protocol.py`, `chat_process.py` and the other members of
`chat_tuning_device` and `chat_tuning_evaluator`. `chat_saved.py` and `chat_run.py` are
not locked, but the design does not edit them either; it reads their saved files. The
new Mistral runner is a new lock; its first acceptance is phase 4's real run. `python
scripts/relock.py --check` must report every existing lock unchanged after every phase.

## Glossary

New entries in `docs/glossary.md`: Accepted base, Serverless inference, Fine-tune
(Workers AI), Deploy plan, API token (Cloudflare), Account ID, Neuron (Workers AI),
Round trip (of an export), Recorded evidence (unless added first by `lab-4gh.9`). Each
provider-specific entry quotes Cloudflare with the page and read date, as the Ablation
entry does with Google's. The existing LoRA entry gains one sentence: an adapter works
only on the base it was trained on.

## Tests (none may connect out)

- A module-level guard in the new test files patches `socket.socket.connect` and
  `httpx.HTTPTransport.handle_request` to fail the test, so any real connection fails
  rather than passes silently; every Cloudflare test passes a `MockTransport`.
- `cloudflare.py` refuses to build a client without an explicit transport unless called
  from a route handler (a flag the routes set), so a test cannot reach the network by
  forgetting one.
- Eligibility: a fixture Qwen-shaped header is refused for its base; a Mistral-shaped
  fixture passes; rank 33, a 300 MB header, a missing `v_proj`, a float64 tensor, a
  duplicate name and an oversized header are each refused with their reason.
- Export: names mapped exactly; float16 values equal the rounded float32 ones; the
  written file parses with the bounded reader and with `safetensors` in the
  standard-tools environment; a failure leaves no folder.
- Round trip (standard-tools suite): the tiny random Mistral model, a hand-made adapter,
  export, reload with PEFT, logits within the stated tolerance; a deliberately wrong name
  makes it fail. On the real base it skips with a stated reason when the weights are
  absent (`server/tests/prerequisites.py`).
- Plan: deterministic for the same inputs; contains every byte count and hash; contains
  no token; changing one exported byte changes its SHA-256 and the deploy refuses.
- Deploy and compare against the mock: requests are exactly the plan's; the token
  appears only in the `Authorization` header; a 4xx reply, a 5xx, a time-out, a redirect
  (refused), an oversized body and a body echoing the token are each handled, and the
  saved record, the error message and captured logs (`caplog`) contain neither token
  nor account ID.
- Evidence: the shipped file has no secret-looking values (patterns above) and every
  number carries a label.
- Routes: GET routes never call `cloudflare.py`; a deploy without a current plan, or from
  another Origin, is refused before any transport is touched.
- Web (Vitest): every state of the four sections; the token field is cleared after a
  request and never in `localStorage` or `sessionStorage`; the plan's numbers match the
  fixture; Deploy is disabled until a plan is shown.
- End to end (Playwright, with the server's Cloudflare transport replaced by a local fake
  through a test-only setting refused outside the e2e harness): the whole path at 390 px
  with no page scroll, by keyboard, both themes.
- Glossary test, docs test, CSP spec unchanged and passing.

## Risks

- **The upstream revision is unknown.** If Cloudflare's base is not the public
  Mistral-7B-Instruct-v0.2 at the revision the lab downloads, the remote replies drift
  for reasons the lab cannot see. The lesson says so; the comparison is how it shows.
- **Tensor names and data type not stated by Cloudflare.** The first real deploy tests
  them. If refused, the error is shown cleaned, and the export changes; nothing in
  phases 1 to 5 depends on the guess beyond one function.
- **Mistral 7B on this Mac is unmeasured.** bfloat16 on MPS may be slow, may need
  operations PyTorch does not support on MPS, or may exceed memory with the system's
  other work (about ten agents share the machine). Phase 4 starts with a probe of one
  forward and backward pass and stops with a recorded reason if it does not fit.
- **Disk.** 45 GiB free on 26 December; the download takes 14.48 GB and the export a few
  more MB. The download's plan shows the space left after it.
- **The service changes.** The LoRA feature is in beta; models have come and gone since
  2025 (the Gemma LoRA pages are gone). `workers_ai_rules.json` has a read date and due date;
  the page says when it is due.
- **Spending.** On the Workers Paid plan, usage beyond the free allowance is charged.
  Decision 2 keeps the owner on an account where it cannot be.
- **The token in memory.** A crash dump or a debugger could see it. The token's scope is
  Workers AI only (decision 3), and the lesson tells the person to delete it in the
  dashboard after the lesson.

## Phases

Each small enough to build and review on its own (S about a day of agent work, M two
to three). Phases 1 to 5 need no Cloudflare account; phase 4 needs the owner's approval
of one download.

1. **Rules record and eligibility** (S to M). Read every Cloudflare page above once,
   as served, and record the facts word for word in `workers_ai_rules.json` (settled
   point (a)); the eligibility check, `GET /api/remote-run/adapters`, part 2 of the
   screen, the glossary entries. Shows today's honest result: every saved adapter
   "cannot run there", with why.
2. **Export and its checks** (M). `export.py`, the safetensors writer, the round trip in
   the standard-tools environment on the tiny random Mistral, the export routes and part
   3, Storage's new kind. Tested on fixtures only.
3. **Deploy plan and the client, offline** (M). `plan.py`, `cloudflare.py` with the
   mock transport, the deploy, compare and delete routes, part 4 with all states, the
   no-account recorded-evidence slot showing the fixture plan, the "Run here" side of the
   comparison on the tiny model. End to end with the fake Cloudflare.
4. **A Mistral adapter trained here** (M, after decision 1). The pinned download, the
   new runner and lock, the probe first (one update: time and peak memory), then the run,
   the export and round trip on the real base, the "Run here" side on the real base, all
   measured on this Mac and recorded in the ledger. Stops with the measured reason if
   the probe shows it does not fit.
5. **Lesson text and the serving chapter** (S). The "where this sits" diagram and text,
   the guide page `docs/run-an-adapter-elsewhere.md`, links from the industry track's
   serving chapter and from each saved step, CURRENT-STATE and README lines.
6. **The real deploy** (S, needs decisions 2 and 3, the owner present). The owner enters
   his account ID and token, presses Deploy, runs the comparison three times each way,
   presses Delete. The cleaned record becomes `evidence/recorded.json`; any correction to
   the guessed tensor names or format goes into `export.py` with a test; the second
   agent's review; the learner-journey audit.

### Phase 4 as built (28 December 2026)

The owner approved the download on 26 December. Built, and measured only where it says so:

- **The pinned download.** `server/modellab/remote_run/mistral_manifest.json` lists the 12
  files of `mistralai/Mistral-7B-Instruct-v0.2` at revision
  `f34bdf28eac2f42ef39caa783a0790ca99ba9bc8` (not gated, licence Apache-2.0), each with its
  size and SHA-256: 14,485,829,002 bytes in all. The builder fetched them once, with plain
  GETs and no token, into `~/.cache/modellab-mistral/f34bdf28…/` (outside git and any lab's
  data), and every file matched the Hub's own LFS SHA-256 or git object id. In the product,
  `mistral_assets.py` downloads them only when the person presses Download on Train, Run
  elsewhere (`POST /api/remote-run/mistral/download`, which needs the page's header), through
  Downloads, and refuses before queuing anything if less than 25 GiB would stay free. The
  files are moved into `<data>/remote-run/mistral/`, hashed again, made read-only and
  published with a receipt; Storage deletes them (`remote-run-mistral-files`).
- **The runner and its lock.** `examples/standard_tools/mistral_lora/` (`run.py probe|train`,
  `recipe.py`, `generate.py`, `common.py`) with `runtime/mistral_lora/policy.json` and a new
  lock, `runtime/mistral_lora/source-hashes.json`, which also names `remote_run/roundtrip.py`.
  The recipe: LoRA rank 8, alpha 16, on `q_proj` and `v_proj`, float32 adapter on bfloat16
  weights on MPS, AdamW at 2e-4, 12 updates on 8 authored support-desk examples, answers
  only in the loss, saves at steps 4, 8 and 12, a held-back loss on 3 examples before and
  after. A watch thread stops the run if available memory falls below 2 GiB or swap grows
  by more than 3 GiB. The lab does not start the run: the page shows the two commands.
  Finished runs (`<data>/remote-run/mistral-runs/<id>/`) are listed on the page and under
  Your saved adapters, each save can be exported, and Storage deletes them
  (`remote-run-mistral-run`).
- **The real shapes**, read from the safetensors headers of the downloaded files (not from
  a run): 291 tensors, all BF16, 7,241,732,096 parameters, 32 layers; `q_proj` and `o_proj`
  4096 × 4096, `k_proj` and `v_proj` 1024 × 4096, the MLP 14336 × 4096, embeddings and
  `lm_head` 32000 × 4096, not tied. The adapter on `q_proj` and `v_proj` at rank 8 is
  3,407,872 numbers, which matches the worked-out 6,815,744 bytes in float16.
- **The probe**, run once on 28 December at 00:49 on the owner's Mac with other work
  running (load about 50, 3.75 of 5 GiB swap in use, 11.05 GB available at start): the watch
  stopped it while the model was loading, before any update. Swap grew by 3,371,433,984
  bytes, past the 3 GiB limit; the MPS driver's allocation reached 14,489,649,152 bytes within
  about 10 s (transformers reserves the whole bfloat16 model before it reads the shards); the
  least available memory was 3,087,302,656 bytes. So no update was timed and **the real
  training has not run**: no adapter, loss, export or round trip on the real base is
  measured. It should be tried again on a quiet machine.
- **The round trip and "Run here" on the real base** exist as code, not measurements:
  `roundtrip.py --base` compares the lab's adapter applied by hooks with PEFT's reading of
  the export on the real model (tolerance chosen, not worked out: a tenth of the adapter's
  own effect on the logits), and `mistral_lora/generate.py` runs the export on the real base
  with time to first token. Neither is wired into the server; both are tested on a tiny
  random Mistral.
- **Decisions.** Comparisons stay unsaved (the page shows them; phase 6's recorded evidence
  holds the lesson's one comparison). The 120 s per-request limit is unchanged: the only
  exportable adapter is about 6.8 MB. float16 stays the export's number type (decision 5).

### Phase 5 as built (28 December 2026)

Built without the real training (phase 4's probe was stopped; nothing has been retried) and
without contacting Cloudflare or Hugging Face. No Cloudflare page was read again: every
Cloudflare statement in the guide is quoted from `workers_ai_rules.json` (read 26 December
2026), with its page address.

- **Where this sits** is the screen's first part. Its text says who does this, what stays
  fixed (the base) and what moves (the two files, about 6.8 MB worked out), and what has
  not been run on the Mac the lesson was built on. The design's hand-drawn SVG was replaced
  by the shared `ProcessFlow` (lab-e5i) in `recorded` mode (see the review below), fed by the server's own list of
  steps: `GET /api/remote-run/journey` (`remote_run/journey.py`) returns download, train,
  export, check, send to Cloudflare and run on Workers AI, with arrows, where each step
  runs, and a `record` per step from this lab's data folder: `done`, `not_done`,
  `changed` (Mistral's files), `test_adapter_only` (exports of `fixture.py`'s adapter are
  counted apart from exports of a Mistral run), `stand_in_only` (deploys the stand-in
  answered) and `not_recorded` (run there, after a real deploy, since comparisons are not
  saved). Only a deploy record whose `created_on_account` is true counts; "unknown" does
  not. The web adapter (`journeyFlow.ts`) gives each box its state from the record and the
  step's note in the detail. **Review (28 December 2026):** the builder drew it in `plan`
  mode, which always says "Nothing has run yet" and draws every box not started, while a
  mark could say "done in this lab": a contradiction on one screen. It is now `recorded`
  mode: `done` is drawn done; `not_done`, `test_adapter_only` and `stand_in_only` are drawn
  not reached, the last two with the mark "test adapter only" or "stand-in only"; `changed`
  is drawn failed with the mark "files changed"; `not_recorded` is drawn waiting with the
  mark "not recorded" (the component has no "unknown" state, and the lab cannot say whether
  a comparison was run). An arrow is taken only when both its steps are done.
- **The guide** `docs/run-an-adapter-elsewhere.md`: what has and has not been run (the probe's
  measured figures from phase 4), why only one base can go, the path in eight steps as the
  code does them, Cloudflare's quoted rules, what could not be checked, and where the code
  is. It is listed under "Screens and experiments". It is linked from the serving chapter
  (`docs/real-world/serving.md`, a "Try in this lab" paragraph), from each saved Qwen step's
  export (`ChatTuningExport.tsx`, which serves the chat lesson and own chat examples; it says
  Workers AI cannot apply a Qwen3-0.6B adapter) and from the saved Mistral runs.
  `/train/run-elsewhere` was added to the guides' screen paths. README, CURRENT-STATE and
  the Accepted base glossary entry still said that no adapter the lab trains could go; they
  now name the Mistral path. Five entries link to the guide.
- **Not built:** the `curl` and Wrangler commands beside an export (part 3) are still not on
  the page; the guide quotes Cloudflare's own examples only through the screen's record.
  **Built later (28 December 2026, the leftovers builder; not yet reviewed):** each saved
  export now has **Upload by hand instead** (closed until opened): Cloudflare's own example
  commands for `cf` (create, upload each file, list, delete), Wrangler (create with the
  folder, list) and `curl` (create, upload each file, list), with only the export's model id,
  the fine-tune name Deploy would use (`plan.finetune_name`) and the file names put in; the
  account ID, the token and the fine-tune id stay as Cloudflare's page writes them, in its own
  two styles (`$ACCOUNT_ID`, `{ACCOUNT_ID}`). `remote_run/by_hand.py` writes each command as a
  template and `test_remote_run_by_hand.py` checks every fixed part of it is in the quotation
  it names, so no command says more than the page; `GET /api/remote-run/exports` adds
  `by_hand` to each listed export (the saved report is unchanged). Seven quotations were added
  to `workers_ai_rules.json` from the saved copy of the LoRA page read on 26 December 2026
  (its SHA-256 is the record's; the opt-in saved-copy test passed with it): `cli_choice` (use
  `cf` for new projects), `cli_create`, `cli_asset_config`, `cli_asset_model`, `cli_list`,
  `wrangler_create`, `wrangler_list`. The design's "Wrangler (`npx wrangler ai finetune
  create <model> <name> <folder>`)" was a summary; it is now quoted. No command has been run,
  by the lab or against Cloudflare; the page says so. Glossary: **Wrangler (cf, the
  Cloudflare command-line tools)**.
- **The fault:** a damaged export could not be deleted in Storage. A missing or unparseable
  report was already handled. What failed was a report that parses, with the right version
  and id, but whose `source` was not an object, whose `created_at` was missing, or whose
  `files` was not a list: the exports list and Storage's list returned a 500. `export._report`
  now rejects these as damaged, so Storage lists them as "its report cannot be read" and
  deletes only that folder.

Order: 1, 2, 3 (any agent, any time), 4 when the owner approves the download, 5, then 6.
If the owner declines the download, phases 1 to 3 and 5 still ship as a complete lesson
on why the lab's adapters cannot go and what an export and a deploy would send, with the
recorded-evidence slot saying no run has been made.

## Decisions for the owner

1. **Download Mistral-7B-Instruct-v0.2 (14.48 GB, Apache 2.0, from Hugging Face).**
   (a) yes, from the screen when phase 4 starts; (b) no: ship phases 1 to 3 and 5 only;
   (c) wait for a smaller accepted base. **Recommendation: (a)**, but only after phases
   1 to 3 are merged and only if at least 25 GiB would remain free afterwards; it is the
   only way the lab's own training reaches Workers AI today, and phases 1 to 3 do not
   depend on it.
2. **Which Cloudflare account and spending.** (a) the owner's account on the Workers
   Free plan, so requests past 10,000 neurons a day are refused, not charged (the pricing
   page shows no paid option on Workers Free; to be confirmed verbatim in phase 1);
   (b) Workers Paid with a spending notification; (c) no account: recorded evidence
   only, recorded by nobody. **Recommendation: (a).** The lesson needs about ten requests
   in all, and LoRA inference was described as free in beta; nothing can be charged.
3. **How the token is held.** (a) typed into the page for each action, in memory for that
   one request, never written; (b) as (a), plus read from an environment variable the
   owner sets when starting the lab; (c) saved in the macOS Keychain. **Recommendation:
   (a)**, with a custom token limited to Workers AI read and edit on one account, deleted
   in the dashboard after the lesson. (b) puts it in process listings and shells' history
   files; (c) is a new kind of stored secret for one lesson.
4. **Where the lesson lives.** (a) Train → Run elsewhere, linked from saved steps and the
   industry track; (b) a section inside Own chat examples. **Recommendation: (a)**: it
   reads adapters from more than one place, and the serving chapter needs a page to
   point at.
5. **Adapter data type in the export.** (a) float16, the base's own precision family and
   half the size; (b) float32, exactly as trained. **Recommendation: (a)**, with the
   round trip's tolerance shown; switch to (b) if the real deploy shows Cloudflare
   accepts float32 and the difference matters.
6. **Shipping the recorded evidence.** The file would carry replies from the owner's
   adapter and timings from his account, with identifiers removed. (a) ship it in the
   repository; (b) keep it in the owner's `data/` only, so others see "no recorded run".
   **Recommendation: (a)**, after he reads it; without it a person with no account sees
   no real remote result at all.

## What could not be established

- The complete current list of Workers AI models that accept adapters: the models page
  did not expose its LoRA filter to the fetch tool. The list above is from each model's
  own page, for the models checked.
- The tensor names and data types Cloudflare accepts inside `adapter_model.safetensors`.
- Which upstream weights and revision Cloudflare's Mistral LoRA base runs.
- The `usage` fields of a Mistral LoRA reply, and whether adapter requests are billed in
  neurons during the beta.
- The REST endpoint for deleting a fine-tune.
- Whether Mistral 7B LoRA training fits and how long an update takes on this Mac: an
  estimate only, until phase 4's probe.
- Every Cloudflare fact here came through a summarising fetch tool, not the page as
  served; none reaches a page before phase 1 quotes it verbatim.
