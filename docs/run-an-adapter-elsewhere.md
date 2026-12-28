# Run an adapter elsewhere

A small team with a few hundred examples of the answers it wants (a support desk's
tone, a narrow set of form-filling rules) may not want to run its own graphics cards.
It can train a small adapter on a machine it controls, then upload only that file to a
provider that already serves the base model, and send its requests there. The questions
it then faces are this lesson's: is my base accepted, does my file have the shape the
provider asks for, what exactly leaves my machine, and does the provider's copy answer
as mine did.

The screen is **Train → Run elsewhere** (`/train/run-elsewhere`). The provider is
Cloudflare Workers AI. Everything up to the deploy is local and needs no account; the
deploy, the run there and the deletion each connect out to `api.cloudflare.com` only
when you press their button, with your own account ID and API token.

## What has and has not been run here

Status on 28 December 2026, on the Mac the lesson was built on:

- **The Mistral training has not run.** The one probe, which loads the model and makes
  one update, was started on 28 December while the Mac was busy with other work. Its
  memory guard stopped it while the model was still loading, before any update: swap
  grew by 3.37 GB against a limit of 3 GiB, and the GPU's allocation had reached
  14.49 GB. So no update's time, loss or peak memory has been measured, and no Mistral
  adapter exists here.
- **No real export, round trip on the real base or deploy has been made.** Without a
  Mistral adapter there is nothing eligible to export. The export and its checks have
  run in the lab's tests on its test adapter, which has Mistral's attention layout in
  small and was never trained. The deploy, the comparison and the deletion have run only
  against the lab's stand-in for Cloudflare, in the tests and the browser tests.
- **Nothing has been sent to Cloudflare.** No result on this page or in the lab comes
  from Workers AI. The steps below that connect out are described as what the code
  does when you press the button, not as something observed.
- **What was measured:** the shapes of Mistral 7B Instruct v0.2, read from the
  safetensors headers of its downloaded files (291 tensors, all BF16, 7,241,732,096
  parameters, 32 layers), and the sizes and SHA-256 of its 12 files, 14,485,829,002
  bytes in all, which the lab's download pins. The builder fetched those files once,
  with plain requests and no token, into a folder outside the lab's data, to read them.

The screen's first part, **Where this sits**, draws the path as a flow from the server's
own list of steps (`server/modellab/remote_run/journey.py`). Each box's state is what
*your* lab's records hold about that step: done only when the lab holds a record of the
real step (a Mistral run, an export of one, a deploy that created a fine-tune on
Cloudflare); otherwise not reached, with the words "test adapter only" or "stand-in only"
when only the lab's test adapter or its stand-in for Cloudflare did it.

## Why only one base can go

An adapter is a correction to one exact set of base weights, so it works only on the
base it was trained on. Workers AI applies adapters only to its own accepted bases.
The lab trains adapters for its own small GPT, for GPT-2 and for Qwen3-0.6B (the chat
lesson and own chat examples); none of those is on Cloudflare's list, so **Can it run
there?** refuses each for its base. The lab's record of Cloudflare's pages (read 26
December 2026) lists four models whose page shows `| LoRA | Yes |`; the smallest by name
is `@cf/mistral/mistral-7b-instruct-v0.2-lora`, whose public weights are
Mistral-7B-Instruct-v0.2 (Apache 2.0). That is the lab's smallest real path.

Worked out from the base's shapes, not measured: a rank-8 adapter on `q_proj` (4,096 ×
4,096) and `v_proj` (1,024 × 4,096) in 32 layers holds 32 × 8 × ((4,096 + 4,096) +
(4,096 + 1,024)) = 3,407,872 numbers, 6,815,744 bytes in float16, plus a small header.
The base stays where it is on both sides; only those two files move.

## The path, step by step

1. **Download Mistral 7B** (**Download Mistral 7B (14.5 GB)**, under *Mistral 7B on this
   computer*). Fetches the 12 pinned files at revision `f34bdf28` from huggingface.co,
   with no token or account, through Downloads. Refused before anything is queued if it
   would leave less than 25 GiB of disk free. Each file is checked against its recorded
   size and SHA-256, then published read-only with a receipt.
2. **Train the adapter.** The lab does not start this itself: the screen shows two
   commands for a terminal, with this computer's paths. The first is the probe (load the
   model, make one update, report its time and peak memory); the second trains: 12
   updates of a rank-8 adapter (alpha 16) on `q_proj` and `v_proj`, the base frozen in
   bfloat16 on the GPU (MPS), saved at steps 4, 8 and 12. A watch thread stops either if
   available memory falls below 2 GiB or swap grows by more than 3 GiB. The runner is
   `examples/standard_tools/mistral_lora/`, source-locked as `runtime/mistral_lora`; the
   lock has no recorded acceptance yet.
3. **Export for Workers AI** (under *Export (local)*). Writes one saved step as exactly
   `adapter_model.safetensors` (float16, PEFT's own tensor names) and
   `adapter_config.json`, into `<data>/remote-run/exports/<id>/files/`. Every recorded
   rule is checked first: the base, `model_type`, the rank, each layer's two halves, the
   values fit float16, the file size limit, the two file names. Sends nothing.
4. **Read them back and check.** The written files are read back: exactly the two names,
   each under the limit, the tensors and their float16 bytes, the config as planned,
   and the [round trip](glossary.md#round-trip-of-an-export). Only when every check has
   passed is the hidden folder renamed into place; otherwise nothing is kept. The check
   on the real base (`examples/standard_tools/remote_run/roundtrip.py --base`) exists as
   code, tested on a tiny random Mistral, and has not been run here. Each saved export
   also shows **Upload by hand instead**: Cloudflare's own example commands for
   [Wrangler, `cf`](glossary.md#wrangler-cf-the-cloudflare-command-line-tools) and `curl`,
   with the export's model, fine-tune name and file names put in and the account ID, token
   and fine-tune id left as Cloudflare's placeholders (`server/modellab/remote_run/by_hand.py`;
   a test checks that every fixed word of each command is in the quotation it names). The
   lab runs none of them, and none has been tried against Cloudflare from this lab.
5. **Show what will be sent** (under *Deploy and compare*). Makes the deploy plan from
   the export's files and your account ID: three requests, each with its method,
   address, headers (the token shown only as a placeholder) and body, with every size
   and SHA-256. Sends nothing.
6. **Deploy, then Send to Cloudflare.** Deploy asks once more, naming the host and the
   bytes; Send to Cloudflare sends exactly that plan: create the fine-tune, then upload
   each file. The token stays in the page and the server's memory for that one action
   and is never written. The record kept in the lab holds the fine-tune's name, its id as
   a SHA-256 with its last four characters, and the account ID as a SHA-256 only.
7. **Run here, and Run on Workers AI.** Run here runs the prompt three times on a tiny
   model on this computer with the export's own files applied; it is not a language
   model and its reply means nothing (the real base on this side is not wired into the
   server yet). Run on Workers AI sends the prompt three times with your fine-tune and
   times each reply by the lab's clock, network included. Comparisons are shown, not
   saved.
8. **Delete it on Cloudflare,** then delete the export in **Storage**. Deleting on
   Cloudflare lists your fine-tunes, finds the one with the recorded name, checks its id
   against the recorded one, then deletes it; it works after a restart because the lab
   keeps the name, not the token. Deleting the export in Storage deletes nothing on
   Cloudflare. The command `cf ai finetunes delete <FINETUNE_ID>` is shown as text too.

## What Cloudflare's documentation says

Quoted word for word from the lab's record, `server/modellab/remote_run/workers_ai_rules.json`,
which a builder read from each page as served on **26 December 2026**. The lab does not
fetch these pages; the record is due for a fresh check by 26 March 2027, and the screen
says when it is overdue.

- "LoRA adapter files must be named `adapter_config.json` and `adapter_model.safetensors`
  exactly" and "LoRA adapter file must be < 300MB" (Using LoRA adapters,
  <https://developers.cloudflare.com/workers-ai/features/fine-tunes/loras/>, page dated
  8 December 2026).
- "Adapter must be trained with rank `r <=8` as well as larger ranks if up to 32." (same
  page); the changelog of 11 April 2025 says ranks "of up to 32 with a 300MB
  safetensors file limit"
  (<https://developers.cloudflare.com/changelog/post/2025-04-11-new-models-faster-inference/>).
- "This feature is in open beta and free during this period." (same LoRA page)
- "You can test up to 100 LoRA adapters per account" (same page).
- "Right now, you can't edit a fine tune's asset files after you upload it." (same page)
- Workers AI "is priced at **$0.011 per 1,000 Neurons**", and "Our free allocation
  allows anyone to use a total of **10,000 Neurons per day at no charge**" (Pricing,
  <https://developers.cloudflare.com/workers-ai/platform/pricing/>, page dated 23 December
  2026). The pricing page has no row for the Mistral LoRA model and says nothing about
  adapters, so whether adapter requests are counted in neurons is not known.
- `DELETE /accounts/{account_id}/ai/finetunes/{finetune_id}` (API reference,
  <https://developers.cloudflare.com/api/ai/finetunes/methods/delete/>).

Every quotation the lab relies on, with its page, is listed on the screen under
*Cloudflare's rules, as recorded*.

## What could not be checked

The record lists what Cloudflare's pages did not state, so nothing here is filled in
from memory. Among them: the tensor names and number type Cloudflare expects inside
`adapter_model.safetensors` (the lab writes PEFT's names in float16; the first real
deploy will test them); which revision of Mistral-7B-Instruct-v0.2 Cloudflare serves;
whether a run with `raw: true` takes `prompt` or `messages`; the shape of the reply that
lists fine-tunes; and what happens on Workers Free past 10,000 neurons in a day.

## Where the code is

- `server/modellab/remote_run/`: the rules record and eligibility (`rules.py`,
  `eligibility.py`), the export and its checks (`export.py`, `peft_format.py`,
  `roundtrip.py`), the plan (`plan.py`), the only module that connects out
  (`cloudflare.py`), the deploy records (`deploys.py`), the stand-in
  (`fake_cloudflare.py`) and the path's steps (`journey.py`).
- `examples/standard_tools/mistral_lora/` and `examples/standard_tools/remote_run/`: the
  training runner and the round trip on a real or tiny Mistral.
- The design, with each phase's notes on what was built and measured:
  `docs/superpowers/specs/2026-12-26-train-here-run-there-design.md`.
