# Industry track: design

Draft for the owner. Not approved. Nothing in it is built.

Epic `lab-4gh`, "Project 7: Industry track" (programme item 8 of the
[Deeper look design](2026-11-28-deeper-look-design.md)); the teaching standard is the owner's
note of 1 December 2026 on the epic (`lab-sf8`), which is this design's acceptance
standard. Written on 25 December 2026 by a design agent working without the owner and
without a network connection. Where the repository's brainstorming skill would ask the
owner a question, the question is written under "Decisions for the owner" with the
options, a recommendation and the reason, and the design carries on with the
recommendation. Those calls are marked **(call)**.

**Outside facts in this document are not checked.** The agent could not open any web page.
Every statement here about a product, a paper, a price, a law or industry practice is
marked **[unverified]**: it is what the agent believes, written so that a later step can
check it, and it must not be copied into teaching text until the source register below
holds a checked source for it. Statements about the lab's own code were read in the code
on 25 December 2026 at commit `ba9dbfb7`; where something was not read, it says so.

## Intent

**Who it is for.** A person who has used the lab (trained a small GPT, finished a course or
two, run a search or an agent) and now asks how that work is done for a living: what is
different when a team trains a model a thousand times larger, what it costs to answer a
million questions, how a company decides that a model is good enough and safe enough to
ship, who in a team does which part, and how they would explain all of this in an
interview. They may be changing career, preparing for a first job in the field, or
managing people who do it.

**The real problem.** The lab teaches on one small model on one computer, with every
number measured. Writing about industry is the opposite: it is about systems the reader
cannot see, its numbers are large, and it goes out of date within months (prices, product
names, which library does what). Most material on the subject is written from memory and
never dated. The lab's promise ("say only what was measured or what the code does") breaks
the moment it describes a cluster it does not have. So the track needs two things the lab
does not have together today:

1. A **bridge from the person's own measured values to the industrial case**: start from
   their run, their reply, their agent's tokens, and scale the arithmetic, with every
   scaled number labelled as a projection and the outside fact that justifies the scaling
   named and dated.
2. A **way to keep outside claims honest over time**: each claim tied to a source, the day
   it was read, the words that support it, and a date after which the lab says plainly that
   it is due for a fresh check.

**Where it sits in an application.** In a real organisation the work this track describes
sits around the model: the data and training pipeline before it, the serving system and its
bill after it, the evaluation and safety checks that gate each release, and the experiment
records that let a team say which run became the product. The lab already has small,
working versions of most of these (below); the track names the industrial versions and
shows where the lab's version stops.

## What exists today (read in the code and docs, 25 December 2026)

The epic was written on 29 November 2026. All seven of its children are closed, and much
of what it describes now exists. The table sets each part of the epic's description beside
what the lab has.

| Epic item | What exists | What is missing |
| --- | --- | --- |
| A written curriculum tied to the labs | The real-world manual, `docs/real-world/` (`README.md` and 11 chapters: system overview, data workflow, training and fine-tuning, search, chat with evidence, agents, evaluation, serving, a first project, AI-assisted coding, data platforms), in the Guides group "Real-world AI systems" (12 paths in `web/src/features/guides/guideCatalogue.json`). `docs/engineering-patterns.md` and the Map's **Engineering patterns** tab (`web/src/features/map/patterns.ts`: each pattern marked runs, explained or missing). `docs/concepts/what-runs-this-in-real-work.md` (frameworks, durable execution, orchestrators, cloud agent platforms, MCP, tracing). `docs/concepts/gpu-infrastructure.md` and `docs/concepts/a-fleet-of-machines.md`. | A path that reads as a track (an order, a start, an end), and the four subjects below. |
| Training at scale | `gpu-infrastructure.md` has one paragraph on data, tensor and pipeline parallelism and sharding, linked to the PyTorch distributed overview (no read date in the page). The fleet trains on other machines and records honest, measured tokens per second across unlike hardware. Train's estimate shows parameters, tokens per step and tokens seen (`web/src/features/train/Estimate.tsx`). `forward_macs` in `server/modellab/inspect/model_prompt_forward.py` is "the lab's one estimate of a GPT's work" (used for the 600 million and 1.2 trillion multiply-add limits). | No lesson that starts from the person's run and scales it: compute, memory, time and the number of machines, each labelled. |
| Serving and cost | `docs/real-world/serving.md` (streams, queues, measuring a request, reproducible deployments). Chat's **Generation speed** panel: per-token step times, later tokens per second, and with inference measurements on, the wall-clock time to the first token (`server/modellab/chat/measurements.py`). Agents and Workflows record Ollama's `prompt_eval_count`, `eval_count` and durations for every call; `docs/concepts/agentic-workflows.md` says "Not measured: money". One recorded figure: qwen3:1.7b on "Open a product page" read 1,302 prompt tokens over two calls with every page sent and 1,178 with only the latest (`docs/concepts/browser-agents.md`, committed 6 December 2026). Quantised copies in the model tree are measured for size and held-back loss. | Money. Nothing in the lab turns measured tokens and time into a cost, and no page says how hosted serving is billed. |
| Evaluation and safety | `docs/real-world/evaluation.md`; held-back loss everywhere; the knowledge-base comparisons; Outpost chat replays graded by a re-implementation of Outpost's own judge; the agents' code-checked outcomes; the browser agent's injected page (30 real runs, none followed the injected instruction, with the guide saying this does not show resistance); approval points; course 3's injection lesson quoting OWASP LLM01:2025 (read date in `Step.sources`). | Safety as a subject of its own (what a release review checks, red teaming, model and system cards, the policy frameworks companies cite), and a page that joins the lab's existing safety evidence into one story. |
| Roles | Nothing. No guide names job roles. | All of it. |
| Interview-style exercises | The courses' exercise kinds (`choose`, `several`, `order`, `fill`, `predict`, `doit`; `web/src/content/courses/types.ts`), with feedback that says why for each option and no scores (owner's choice of 6 December). "Check your understanding" questions at the end of `data-platforms.md`. Twelve build exercises in `exercises/` with hints. | Open questions of the "explain this" or "design this" kind, which no current exercise kind can hold, and a set of them tied to the lab's own numbers. |
| Experiment tracking with TensorBoard, trackio, Weights & Biases | Links only: the Resources page (`web/src/features/resources/catalogue.ts`, `docs/resources.md`) has Weights & Biases, TensorBoard, trackio, W&B system metrics and the TensorBoard Profiler, each "Checked 2026-11-29", shown from Compare runs and Timeline (`SeeElsewhere`). MLflow is built: `examples/data_tools/mlflow/` copies two finished runs' settings and losses into a local MLflow, with its own lock file, tests and guide (`docs/mlflow-tracking.md`); the Patterns tab marks "Experiment tracking" as **explained only**. | Sending a run's metrics to TensorBoard, trackio or Weights & Biases "and seeing what those tools add", as the programme asked. |
| Claims sourced and dated | Three separate mechanisms. Courses: `Step.sources` (publisher, title, https address, `read` date), with `courses.test.ts` checking the form and that a named publisher has a link. Resources: `checked` date per entry, with `Resources.test.tsx` checking the guide prints it. Guides: prose lines such as "External technical references were checked on 30 November 2026" (`docs/real-world/README.md`) and "Sources" sections (`what-runs-this-in-real-work.md`, "opened on 6 December 2026, and opened again by a second agent"); glossary entries such as "read 6 December 2026". | Any notion of a source going stale. Nothing records when a claim should be checked again, which words of the source support it, or what happens when the page changes. Nothing lists every outside claim in one place. |

**Also related, and kept as they are:** the courses feature and its design of 6 December
(`2026-12-06-courses-design.md`): three courses, 18 lessons, 128 steps, progress on the
server with no scores, computed answers, server-checked do-its, content as typed data with
a generated manifest. The glossary (`docs/glossary.md`, enforced by `test_docs.py` for terms
emphasised in the teaching text and by the courses' own test for `terms`). Grading in the
browser (`2026-12-06-grading-in-the-browser-design.md`): a person grades by keyboard, each
grade's meaning stated, drafts saved on the server, nothing invented. The track reuses all
of these rather than building beside them.

**What in the epic is now out of date.**

- "Needs its own design": its children were each designed and built (the classic models,
  the patterns cookbook, the manual, Spark, Delta Lake, MLflow, the Databricks lifecycle).
  `bd` reports the epic as "eligible for close" on its children alone; its own description
  is not done (the rows marked missing above).
- "Experiment tracking with TensorBoard / trackio / Weights & Biases": MLflow, which the
  epic does not name, was built first and is the model for the other three.
- "A written curriculum": most of it exists as the real-world manual. The track should
  extend that manual, not start a second one; `lab-4gh.2`'s note says the same ("avoid a
  duplicate cookbook").
- "Claims sourced and dated": done at the moment of writing, but not kept. The Resources
  entries were checked on 29 November and the manual's references on 30 November 2026; by
  this design's date nothing says whether they still hold.
- One wording found on the way, outside this design's scope: `docs/real-world/README.md`
  says "A token is a piece of text with a numeric ID", which the lab's rule ("token", never
  "piece") forbids. It should be reworded when that file is next touched.

## Goals

- A person can follow one ordered track of five subjects (training at scale, serving and
  cost, evaluation and safety, who does what, tracking experiments), each starting from
  something they made or measured in the lab.
- Every number on a track page is one of: measured by the lab (with where and when),
  computed from measured values by named code, projected (a measured value scaled by a
  stated rule, the rule's source named), the person's own figure (a price they typed), or
  an illustration. Each is labelled as such on screen.
- Every outside claim is in one register, with its source, the day it was read, the words
  that support it, the kind of claim it is and the day it is due for a fresh check; the
  Guides reader shows a claim that is due as due, without hiding it.
- A person can send their own two runs to TensorBoard and trackio on their own computer,
  and see what each adds over the lab's Compare runs.
- A person can practise explaining each subject, interview style, against a written
  rubric, with no score and no model doing the grading.

## Non-goals (first release)

- Training anything at scale, renting a machine, or connecting to a cloud provider.
- Live prices. The lab never fetches a price list.
- Sending anything to the Weights & Biases service, or any hosted tracker (see decision 4).
- Grading open answers with a language model.
- Advice on salaries, hiring markets or which employer asks what.
- Replacing the real-world manual's chapters; the track adds chapters and links to the
  existing ones.

## Anti-goals (failure even if it works)

- A price, a product feature or a market statement shown without its date.
- A projected number that reads as a measurement.
- A stale claim that silently disappears, or one that silently stays without its date.
- A track page that only talks: every chapter has at least one thing to run, read from
  the person's lab, or calculate.
- A second copy of something the manual, the patterns tab or the concept guides already
  explain.

## Approaches considered

1. **More chapters in the real-world manual only.** Cheapest; fits "a written
   curriculum". But the arithmetic from the person's own run, the cost table and the
   interview practice need live values, which Markdown cannot compute, and the epic's
   teaching standard asks for actual tables from the person's lab.
2. **A new screen, `/industry`.** Room for everything, but it duplicates Guides (reading)
   and Courses (exercises, progress), and the owner's 6 December course design already
   chose the courses feature as the place for short interactive lessons.
3. **Chapters in the manual, a fourth course for the live parts, small optional examples
   for the trackers, and one source register shared by all of them (recommended).** Each
   part goes where the lab already does that kind of thing: reading in Guides, live
   arithmetic and practice in Courses, outside tools in `examples/data_tools/` beside
   MLflow, and claims in one register that Guides, Courses and Resources can all read.

The design below is approach 3 **(call)**.

## Words used

- **Claim**: one sentence of teaching text that states an outside fact (about a product, a
  paper, a price, a law or how companies work), as opposed to what the lab measured or what
  its code does.
- **Source**: the published document that supports a claim.
- **Read date**: the day a person opened the source and checked the claim against it.
- **Due date**: the read date plus the claim kind's shelf life; after it, the claim is
  shown as due for a fresh check.
- **Projection**: a measured value scaled by a stated rule (for example, multiplying the
  person's tokens per update by a larger model's size).

New glossary entries when each part ships, not before: Projection (projected value),
Experiment tracker, Event file (TensorBoard), Data parallelism, Tensor parallelism,
Pipeline parallelism, Sharding, Red teaming, Model card, System card, Rubric. Each entry
says what the lab does with the term, as current entries do. "Time to first token (TTFT)"
already has an entry and is linked, not added.

## The source register: how claims stay honest

This is the part the epic calls "claims sourced and dated". It is designed first because
every other phase depends on it, and because it is the one part that can be built and
fully tested offline.

### One register

A single file, `docs/sources.json` **(call; decision 1)**, holds every outside claim the
track makes. Each entry:

| Field | Meaning |
| --- | --- |
| `id` | A short stable name, for example `tensorboard-logdir`. Never reused. |
| `claim` | The claim as the teaching text states it, word for word. |
| `kind` | One of `paper` (a published result), `standard` (a specification, a law, a framework with a version), `product` (what a named tool or service does), `price` (what a named service charges), `practice` (how organisations commonly work). |
| `scope` | `general` (true of the pattern whoever provides it) or `provider` (true of one named product). The epic's note asks to "separate general patterns from provider-specific claims"; the reader sees this as "General" or the provider's name. |
| `source` | Publisher, title, https address, and where the source has one, its version or revision (a paper's arXiv version, a tool's release, a law's official reference). |
| `support` | The exact words of the source that support the claim (short; a sentence or two), and where they are (section heading or page). |
| `read` | The day the source was opened and the claim checked, `YYYY-MM-DD`, or `null` while unverified. |
| `reviewed` | Whether a second person or agent opened the same page and checked the same words (the practice of `what-runs-this-in-real-work.md`), and when. |
| `due` | The day a fresh check is due: `read` plus the kind's shelf life (below) unless the entry states a shorter one. |
| `state` | `unverified`, `checked`, `due` (computed, never stored), `changed` (a re-check found the source no longer says it), `withdrawn`. |
| `used_in` | Computed by the test from the documents and course files that cite it; not stored. |
| `history` | Every check: date, who, outcome (`same`, `reworded`, `moved`, `changed`, `gone`), and the address it was found at. |

**Shelf life by kind (call; decision 2):** `price` 90 days; `product` 180 days; `practice`
365 days; `standard` until a newer version is known to exist (checked yearly); `paper`
never due for the result itself (a paper does not change), but its address is checked
yearly. These are judgements, not measurements, and the register says so.

### How a chapter cites a claim

A chapter writes the claim in plain text and links it to the generated list of sources:
`... can write runs to a local folder without an account ([source](../sources.md#wandb-offline)).`
`docs/sources.md` is **generated** from `docs/sources.json` by a web test, in the way the
courses' `manifest.json` is generated and compared (`courses.test.ts`): the test fails if
the committed file differs from what the register makes. So the link works on GitHub and in
any Markdown reader, and Guides can do more with it (below). A course step cites the same
register by id (`Step.sources: ["owasp-llm01-indirect"]`) instead of repeating the source;
the existing `Source` objects move into the register in a later phase (decision 1).

### What the reader sees

- In Guides, a link to `sources.md#<id>` is drawn as a small source mark after the claim:
  the publisher, "read 25 December 2026" (or "not yet checked"), and "General" or the
  provider's name. Pressing it opens the entry in place (publisher, title, address, the
  supporting words, the history), one disclosure away, as the courses' sources are.
- The state is worked out **in the browser from its own clock** against `due`, so a lab
  that is never updated still says honestly that a claim is due. A due claim keeps its text
  and gains a line: "Due for a fresh check since …; this may have changed." A `changed`
  claim is shown struck through with the reason and the date, until the text is rewritten.
  An `unverified` claim says "not yet checked" and cannot appear in a course step (the
  courses test refuses it).
- `docs/sources.md` itself is in the Guides catalogue (group "Reference"), so "every
  outside claim in one place" is a guide a person can read, grouped by state and kind.
- With no network the page works the same: nothing is fetched to show a source; the
  address opens in a new tab only when the person chooses it, as Resources already does.

### What the tests check (deterministic; offline; Linux and Mac)

- Every `sources.md#<id>` link in the docs and every course `sources` id names a register
  entry; every entry is cited somewhere or is `withdrawn`.
- The form: https address; `read` a real date, not after the day the test runs; `due`
  after `read`; `support` not empty when `read` is set; `kind` and `scope` from the lists;
  `claim` appears word for word in each citing document within the sentence before its
  link (so the text and the register cannot drift).
- A provider-scoped claim names its provider in the citing sentence.
- A course step cites no `unverified` or `changed` claim.
- `docs/sources.md` equals what the register generates.

The gates **do not fail because time has passed** **(call; decision 3)**: a test that
fails on 1 April because a price became due would break a fresh clone with no change to
the code, which the gate rules forbid. Staleness is shown to the reader and listed by a
script instead.

### What happens when a source goes stale

1. **Noticed.** The Guides reader marks it due. `scripts/sources.py due` (offline, reads
   the register only) lists every claim due by a given day, with the documents that use
   it, so the owner or an agent can plan the check.
2. **Checked, only when a person asks.** `scripts/sources.py check <id>` opens the source's
   address on the machine of the person who runs it (the lab itself never does), and reports
   the HTTP status, the final address after redirects, and whether the `support` words
   still appear in the page's text. It writes a report to stdout and changes nothing. This
   is the only part that connects out, and it does so as the direct result of the person
   running it; it is a repository script, not a lab feature, and it is never run by a test.
3. **Decided by a person.** A check that finds the words still there renews `read` (and
   `due`) with a history line. One that finds them reworded or moved updates `support` or
   the address and asks for a second reviewer. One that finds the claim no longer true sets
   `changed`, and the teaching text is rewritten in the same commit or the claim is
   withdrawn: its sentence is removed from the teaching text and the entry stays in the
   register as `withdrawn`, with the reason and date, so the history is not lost. A page
   that has gone records `gone`; the claim is withdrawn unless another source supports it.
4. **Never silently.** A claim cannot be removed from the register; withdrawing it is a
   state change with a history line, and the test keeps withdrawn entries out of the
   teaching text.

The check script cannot tell that a page still means the same thing; it only finds the
words. A human or second agent reads the page for every renewal of a `price` or `product`
claim. This is a known limit and is stated in the script's output.

### Outside claims this track would need (all [unverified])

Each line is what the agent believes, for the builder to source or drop. None may be
written into teaching text in this form.

**Training at scale**

- Training a dense transformer costs roughly 6 × parameters × training tokens
  floating-point operations, of which the forward pass is about a third (Kaplan et al.,
  "Scaling laws for neural language models", 2020) [unverified]. *(paper)*
- A compute-optimal model is trained on roughly 20 tokens per parameter (Hoffmann et al.,
  "Training compute-optimal large language models", 2022) [unverified]. *(paper)*
- Data parallelism, tensor parallelism, pipeline parallelism and sharded optimiser state
  (ZeRO, PyTorch FSDP) are the main ways to spread training over many accelerators
  (PyTorch distributed overview; Rajbhandari et al., ZeRO, 2019; Shoeybi et al.,
  Megatron-LM, 2019) [unverified]. *(paper, product)* The PyTorch overview is already
  linked from `gpu-infrastructure.md` without a read date.
- Mixed-precision training in bfloat16 is common for large models [unverified]. *(practice)*
- AdamW keeps two extra numbers per weight (stated in `gpu-infrastructure.md`; the lab's
  code can confirm this one, so it needs no outside source).
- What a GPU hour costs to rent from named providers [unverified]. *(price; recommended
  not to state at all, decision 5)*

**Serving and cost**

- Hosted model APIs commonly bill per token, with different prices for input and output
  tokens, and some discount input tokens read from a cache [unverified]. *(practice for
  the pattern; price for any figure)*
- Time to first token and the time between later tokens are the usual latency measures
  of a serving system [unverified]. *(practice)*
- Serving engines batch requests continuously and page the key-value cache (vLLM,
  Kwon et al., "Efficient memory management for large language model serving with
  PagedAttention", 2023) [unverified]. *(paper, product)*
- Quantising weights to 8 or 4 bits reduces memory and can reduce quality; the lab measures
  its own case in the model tree, so the general statement is sourced and the lab's numbers
  are measured [unverified for the general statement]. *(paper)*

**Evaluation and safety**

- Benchmark contamination (test items present in training data) inflates scores
  [unverified]. *(paper)*
- Using a language model as a judge has known biases, such as preferring the first
  answer shown or longer answers (Zheng et al., "Judging LLM-as-a-judge", 2023)
  [unverified]. *(paper)*
- OWASP Top 10 for LLM Applications 2025, LLM01 prompt injection (already sourced in
  course 3 with a read date; to move into the register).
- NIST AI Risk Management Framework 1.0 (January 2023) and its Generative AI Profile
  (NIST AI 600-1, 2024) [unverified]. *(standard)*
- The EU AI Act and the dates its obligations apply [unverified]. *(standard; legal text,
  shelf life to be decided by the owner, decision 6)*
- Model cards (Mitchell et al., "Model cards for model reporting", 2019) and published
  system cards from model providers [unverified]. *(paper, practice)*
- Red teaming: deliberately trying to make a system fail or misbehave before release, done
  by internal teams and outside testers [unverified]. *(practice)*

**Who does what**

- Common job titles (machine learning engineer, research scientist, data engineer, data
  scientist, MLOps or platform engineer, applied scientist, AI engineer, evaluation or
  safety researcher, product manager) and what each usually does [unverified]. *(practice;
  titles differ by company, decision 7)*

**Tracking experiments**

- TensorBoard reads event files from a log folder (`tensorboard --logdir <folder>`) and
  serves its pages from the person's own computer; PyTorch writes those files with
  `torch.utils.tensorboard.SummaryWriter` [unverified]. *(product)*
- trackio is a Hugging Face library that keeps runs in a local database, offers an
  interface close to `wandb`'s (`import trackio as wandb`) and can optionally sync to a
  Hugging Face Space [unverified]. *(product)*
- Weights & Biases is a hosted service that needs an account; its client can run offline
  (`WANDB_MODE=offline`) and upload later with `wandb sync`; a self-hosted server exists
  [unverified]. *(product, provider)*
- The licences of TensorBoard, trackio and the `wandb` client [unverified]. *(product)*
- The version numbers to pin, and the size of each environment (measured when built, not
  sourced).

**Interviews**

- That interviews for these roles include system-design questions about ML systems
  [unverified]. *(practice; recommended not to claim, decision 8)*

## The track: what the person sees and their path

### Where it starts

The real-world manual's index (`docs/real-world/README.md`) gains a second table, "The
industry track", after its eleven chapters: five chapters in order, each with the lab
screen it starts from. The fourth course, **From the lab to real work**, appears on
`/courses` beside the three that exist, after "From model to assistant", and its first
lesson says it expects course 2 done (a finished run of the person's own) **(call)**. The
Map's Patterns tab changes "Experiment tracking" from explained to runs when the tracker
examples ship (its status rules are in `patterns.ts`).

### The five chapters (new files in `docs/real-world/`, registered in the Guides catalogue)

12. **Training at scale: from your run to a cluster** (`training-at-scale.md`). Starts
    from the person's newest finished run. Measured: parameters, tokens per update,
    updates, tokens seen, tokens per second, peak memory (the run's own records). Computed:
    the run's multiply-adds per forward pass at its context length (`forward_macs`, the
    lab's own estimate). Projected: the same arithmetic for a model a thousand times
    larger, with the 6 × N × D rule and the tokens-per-parameter rule each cited from the
    register, and the number of the person's own computers it would take at their measured
    speed, labelled "projected, not measured". Then what changes when one machine is not
    enough: the four ways of splitting (extending, not repeating, `gpu-infrastructure.md`),
    checkpoints and restarts (the lab's own resume), and what the fleet's measured
    differences between machines already show about unlike hardware.
13. **Serving and cost: what one answer costs** (`serving-cost.md`). The worked example
    below. Extends `serving.md` (which stays the chapter on streams, queues and tracing).
14. **Evaluation and safety: deciding a model may ship** (`release-checks.md`). Joins the
    lab's existing evidence into one release review: held-back loss, labelled cases, the
    knowledge-base comparisons, Outpost's judge, the agents' code-checked outcomes, the
    injected page and the approval point. Each is a row: what it checks, where the lab
    measured it, what it cannot show (for example "30 runs where none followed the
    injected instruction do not show resistance", as the browser agents guide already
    says). Then the outside practice (red teaming, model and system cards, the frameworks
    companies cite), each claim from the register, each marked General or by provider.
15. **Who does what** (`roles.md`). Not a list of job titles first: a diagram of the lab's
    own pipeline (data, tokeniser, training, evaluation, serving, tracking, safety review)
    with the screen that does each step, then the kinds of work a team divides it into,
    then the common titles for each kind, marked as "names used by some organisations;
    they differ between companies" with any source in the register (decision 7).
16. **Tracking experiments: MLflow, TensorBoard, trackio and Weights & Biases**
    (`experiment-tracking.md`). The same two runs the MLflow lesson uses (the paired
    request with the feed-forward block on and off), sent to each tracker, and a table of
    what each adds over Compare runs: what it stores, where it runs, what it needs (an
    account or none), what leaves the computer, what it shows that the lab does not (for
    example TensorBoard's histograms of weights, if the exporter writes them; to be
    measured, not assumed). Links to `docs/mlflow-tracking.md` rather than repeating it.

Each chapter follows the teaching standard: who uses it and why first, one concrete
example through text, a diagram (Mermaid with `accTitle` and `accDescr`, as the manual's
are) and an actual table, what is fixed and what changes, how to check the result, then
the advanced detail (the arithmetic in full, the request bytes, the commands) behind
progressive disclosure. Each ends with **Practise explaining it**: three to five
interview-style questions, the same ones the course holds, so a reader without the course
still has them.

### The fourth course: From the lab to real work

Five lessons, one per chapter, built from the existing exercise kinds and widgets plus
one new kind. Live views read the person's own lab through routes that exist (runs,
metrics, hardware, the Agents run records, Chat's measurements), except the one new
read-only route in "Routes and modules".

**The new exercise kind, `explain` (call; decision 9).** The step asks an open question
("A colleague says doubling the context only doubles the cost. What would you tell
them?"). The person types an answer in a box (kept in the browser tab only, never sent or
saved, because it may hold anything). **Compare with the rubric** then shows four to six
points a good answer covers, each with why it matters, and the person ticks the ones their
answer covered. The step counts as done when they have compared, whatever they ticked:
nothing is scored, as the owner chose. Points they did not tick go to Review, the same way
wrong answers do now. The rubric's points are authored and, where they state an outside
fact, cite the register. This borrows the grading-in-the-browser pattern (a person judges
against stated meanings, by keyboard: Up and Down between points, Space to tick, Enter to
continue) without any model doing the judging.

### Worked example, end to end: what one agent task costs

Followed through chapter 13 and lesson 2 of the fourth course.

**Source.** One saved Browser agent run of "Open a product page" made with a local Ollama
model. The run record holds, for each call, the prompt tokens and output tokens Ollama
reported (`prompt_eval_count`, `eval_count`) and its durations (`prompt_eval_duration`,
`eval_duration`), and the lab's own time from request to last byte (the measures listed in
`docs/concepts/agentic-workflows.md` and `docs/concepts/agents.md`; the exact field names in
the saved record were not read for this design and must be before building). If the person
has no model run, the step uses the one recorded figure the lab already publishes:
qwen3:1.7b, 1,302 prompt tokens over two calls with every page sent and 1,178 with only the
latest, on the owner's Mac (committed 6 December 2026), labelled "recorded on the owner's
Mac, not your lab". A fixed-script run has no model and no tokens, and the step says so
rather than showing zeros.

**Operation, and why.** A team deciding whether to run this agent for its customers needs
two numbers: what one task costs, and how many tasks one machine can do. The lesson works
both out from the person's run:

1. **Tokens per task**: the sum of prompt tokens and of output tokens over the run's calls
   (measured).
2. **Machine time per task**: the sum of Ollama's durations (measured on this computer).
   Tasks per machine-hour: 3,600 seconds divided by it (computed). This is for one request
   at a time on this computer; the page says that a serving engine running many at once
   changes it (claim from the register: continuous batching).
3. **Hosted cost per task**: the person types a price per million input tokens and per
   million output tokens and the date they read it (the lab ships no price, decision 5).
   Cost = input tokens × input price ÷ 1,000,000 + output tokens × output price ÷
   1,000,000 (computed; the price is "your figure, read on the date you gave").
4. **What trimming saves**: the same task with **Pages sent on each call** set to only the
   latest page. With the recorded figure: 1,302 − 1,178 = 124 prompt tokens, 9.5% of the
   prompt tokens, for two calls on pages of about a kilobyte (computed from the recorded
   figures). The page then says why it would matter more on real pages, which are far
   longer (already in `browser-agents.md`), and that the saving grows with the number of
   calls, because every call resends the conversation (the lab's own loop does this; read
   in its guide).

**Output.** A table the person can read and copy:

| Row | Every page sent | Only the latest page | Label |
| --- | --- | --- | --- |
| Prompt tokens per task | 1,302 | 1,178 | recorded (owner's Mac, 6 December 2026) or measured (your run) |
| Output tokens per task | from the run | from the run | measured |
| Machine seconds per task | from the run | from the run | measured, this computer, one at a time |
| Tasks per machine-hour | computed | computed | computed |
| Hosted cost per task | computed | computed | your price, read on your date |
| Hosted cost per 100,000 tasks | computed | computed | projected from one task |

With no price typed, the cost rows say "type a price to see this" rather than a number.

**Next consumer.** Three: the **decision** the team makes (keep trimming on: the lesson
asks the person to say what it costs in quality, which the run's pass or fail shows); the
**capacity plan** (how many machines for a stated number of tasks a day, a projection the
person makes in a `fill` step from their own table); and an **interview question** in the
`explain` kind: "Your agent's cost per task doubled after a release. Where do you look
first?", whose rubric points are the prompt tokens per call, the number of calls, the
output length, a lost cache, and a changed price, each tied to a row of the table they
just built.

### A second, shorter example: tracking two runs

**Source**: the two runs of the paired request (feed-forward block on and off) that the
MLflow lesson already uses. **Operation**: an exporter in `examples/data_tools/tensorboard/`
reads both runs from the practice lab over its HTTP API, as the MLflow recorder does, and
writes TensorBoard event files to a folder outside the checkout; `tensorboard --logdir`
then shows the two loss curves together. The same runs go to trackio's local store.
**Output**: the two curves in each tool, and a table of what each kept (settings, losses,
any hardware readings) compared with the lab's own Compare runs, checked by the
exporter's tests against the lab's numbers to the last digit stored. **Next consumer**: the
person deciding which tool their team would use, with what each needs and what leaves the
computer.

## What is measured and shown, and what is illustration

| Value | Where it comes from | Label on screen |
| --- | --- | --- |
| Parameters, tokens per update, tokens seen | The run's configuration and the estimate route | measured (from your run's settings) |
| Tokens per second, peak memory | `metrics.jsonl` and `hardware.jsonl` of the run | measured, this computer, with the run's date |
| Multiply-adds per forward pass | `forward_macs` | estimated by the lab's code (it counts the matrix products only) |
| Training work for a larger model | 6 × N × D or the lab's count × 3, the rule cited | projected |
| Tokens and durations per agent call | The saved run record | measured (Ollama's own report) |
| The 1,302 and 1,178 figures | `docs/concepts/browser-agents.md` | recorded on the owner's Mac |
| Prices | Typed by the person, with their date | your figure |
| Costs | Computed from tokens and the typed price | computed, or projected when multiplied out |
| Diagrams of clusters, serving fleets and teams | Authored | illustration |
| Role names | Register | outside claim, with its date |
| TensorBoard and trackio views | The person's own runs, in the tool | the outside tool's own display |

No page shows a measured-looking number for anything the lab did not measure. Empty,
private and unsupported cases say what is missing ("no finished run yet: finish course
2's run, or read the recorded example") and never fill in a value.

## Data, routes and modules

Fits the present architecture; most of it is content.

- **Content.** Five Markdown chapters in `docs/real-world/`, added to the "Real-world AI
  systems" group of `web/src/features/guides/guideCatalogue.json` (`server/tests/test_guides.py`
  already fails when a reader file is not listed). `docs/sources.json` and the generated
  `docs/sources.md` ("Reference" group). The fourth course as
  `web/src/content/courses/industry.ts`, listed in `web/src/content/courses/index.ts`, with
  its ids in the regenerated `server/modellab/courses/manifest.json`.
- **Web.** `web/src/features/guides/sources.ts` (loads the register, works out each
  claim's state from the browser's clock, draws the source mark); `GuideMarkdown.tsx`
  decorates links to `sources.md#…`. `web/src/content/courses/types.ts`: `Step.sources`
  accepts register ids; a new `explain` exercise; new widgets in
  `web/src/features/courses/widgets/` for the scale table, the cost table and the tracker
  comparison, each with loading, empty and error states, keyboard use and a narrow layout.
  Colour and type tokens only (`DESIGN.md`).
- **Server.** One read-only route **(call)**: `GET /api/runs/{id}/work`, returning the
  run's parameters, tokens per update, tokens seen and `forward_macs` at its context
  length, so the one estimate stays in one place (`inspect/model_prompt_forward.py`); it
  reads the run's settings only, writes nothing and needs no model files. Everything else
  reads routes that exist. No new course check is needed in the first release (the
  `scratch_runs_finished` check covers the paired runs, to be confirmed when building).
- **Examples.** `examples/data_tools/tensorboard/` and `examples/data_tools/trackio/`,
  each with its own `pyproject.toml`, `uv.lock`, a recorder modelled on
  `examples/data_tools/mlflow/record.py` (same input checks, same bounded HTTP reads from
  the practice lab, output folder outside the checkout), tests that run against a stand-in
  lab, and a README; listed in the Guides catalogue's literal example folders in
  `catalogue.ts`. Neither is a dependency of the server or the web app. Weights &
  Biases: an explained section first (decision 4).
- **Scripts.** `scripts/sources.py` with `due` (offline) and `check <id>` (connects out
  when the person runs it; never run by a test or by the lab).
- **Source locks.** No locked file is touched. The MLflow example is not locked; the new
  examples need no lock unless their measurements are later recorded as acceptances, in
  which case each gets one with its first measurement, as the Hub lesson design did.

## Rules that bind it

- **Connecting out.** The lab connects to nothing for the track. Source addresses open in
  a new tab when the person chooses one. The tracker examples run on the person's
  computer against the practice lab on `127.0.0.1`; their `uv sync` downloads packages,
  which the README says before the command, as the MLflow lesson does. trackio's optional
  sync to a Hugging Face Space and any W&B upload are not used in the lesson; where
  mentioned, the page says what would leave the computer and that the lesson does not do it.
- **No downloads or keys without the person.** No API key is asked for, stored or read.
  No price list is fetched.
- **States.** Every new widget and the sources view have loading, empty, error and
  offline states; the cost table's "no price typed" and "no model run" states are empty
  states with a next step.
- **Keyboard and 390 px.** The `explain` kind and every table work by keyboard; tables
  scroll inside their own frame at 390 px, never the page, as the existing tables do.
- **Wording.** British spelling, sentence case, plain words; "token", never "piece".
- **Teaching text.** Says only what was measured, what the code does, or what a checked
  register entry supports.
- **Glossary.** Every new term gets an entry when it ships.

## Risks and what could make it wrong

- **The register becomes a chore and is skipped.** Mitigation: the test makes an uncited
  outside claim visible only where it uses the link form; a plain sentence with no link is
  not caught. A reviewer checklist item ("every outside fact links the register") is the
  only guard for that, and is a weak one.
- **Words match, meaning changed.** The check script finds the supporting words but cannot
  read meaning; renewals of prices and products need a person.
- **Projection read as fact.** "A model a thousand times larger would take N of your
  computers for M years" is striking and wrong in many ways (no such machine runs alone;
  efficiency differs). The label and a list of what the projection ignores sit beside the
  number, not in a footnote.
- **Prices from the person.** A typed price may be wrong or old; the table shows the date
  they gave beside every cost.
- **Roles and interviews.** The most likely place for unsourced generalisation; kept to
  the kinds of work the lab shows, with titles as dated outside claims (decision 7), and
  no claim about what employers ask (decision 8).
- **Tracker packages are large and change quickly.** Sizes and versions are measured when
  the examples are built; the examples suite does not run on GitHub, so they need running
  by hand when touched, as the AGENTS rules say for `examples/`.
- **The `explain` kind may feel like homework without feedback.** The rubric's "why it
  matters" lines are the feedback; the owner's review of the first lesson decides whether
  it works (acceptance below).
- **The agent's own beliefs in this document may be wrong.** Every [unverified] item may
  turn out false or out of date; the first build step for each chapter is checking its
  claims, and a claim that cannot be sourced is dropped, not softened.

## How it would be tested and accepted

- **Unit and drift tests (run on GitHub):** the register tests above; the generated
  `sources.md`; the courses test extended for register ids, the `explain` kind (every
  rubric point has a why, no unverified claim cited) and the new course's facts; Vitest for
  each new widget's states with fixtures of real recorded runs; the new route tested
  against `forward_macs` on a fixture run; `test_guides.py` and `test_docs.py` for the new
  chapters' links and catalogue entries; the glossary tests.
- **Numerical agreement:** the cost table recomputed by a test from a saved fixture run
  record; the scale table from a fixture run; the tracker exporters' tests compare every
  value written to the tracker with the lab's API reply.
- **End-to-end (one spec per screen changed):** the fourth course's lessons at 1440 and
  390 px in both themes, by keyboard, with a fresh lab (empty states) and a lab with a
  finished run; the Guides source mark in its four states, with the browser clock set
  forward to show "due"; no outbound request on opening any track page.
- **Examples suite:** the tracker examples' tests, run by hand with `uv run --locked
  --offline`, and one real run of each on the owner's Mac, recorded with versions and sizes.
- **Source check:** before any chapter ships, every claim it cites is opened and checked
  by one agent and opened again by a second (the practice of 6 December), with both read
  dates in the register. This needs the network and therefore the owner's say-so for that
  session.
- **Acceptance (the owner's teaching standard of 1 December):** a full learner-journey
  audit of the track against the standard (purpose first, one example through text,
  diagram and table, measured versus projected versus illustration, empty and error cases),
  usability evidence from the owner reading at least the serving-and-cost chapter and
  lesson, and the questions that remain recorded in the ledger. A test that a paragraph
  renders does not count as acceptance.

## Phases

Each small enough to build and review on its own; sizes are rough (S about a day of agent
work, M two to three, L four or more).

1. **The source register** (M). `docs/sources.json`, the generated `docs/sources.md`, the
   tests, the Guides source mark and its states, `scripts/sources.py due` and `check`. Moves
   no existing source yet. Seeded with the claims of phase 3 only, as `unverified`.
2. **Move existing sources into the register** (S to M; decision 1). The courses'
   `Step.sources`, the Resources `checked` dates, the dated "Sources" sections of
   `what-runs-this-in-real-work.md` and the manual's "checked on 30 November" line. Can wait
   or be skipped; phases 3 to 8 do not need it.
3. **Serving and cost** (M). Chapter 13, the cost table widget, the course lesson with its
   `explain` step (which brings in the `explain` kind, phase 3's largest part), sources
   checked (needs a networked session).
4. **Tracking experiments** (M, plus S per tracker). The TensorBoard and trackio examples
   with tests and one real run each, chapter 16, the course lesson, the Patterns tab
   status. Needs decision 4 and the new-dependency approval.
5. **Training at scale** (M). `GET /api/runs/{id}/work`, the scale table, chapter 12, the
   course lesson.
6. **Evaluation and safety** (M). Chapter 14 and its lesson, reusing existing evidence;
   no new measurement.
7. **Who does what** (S). Chapter 15 and its lesson. Needs decision 7.
8. **Track assembly and acceptance** (M). The manual index's track table, the course's
   place on `/courses`, the learning path link, README and CURRENT-STATE lines, the
   learner-journey audit, the owner's reading and the second agent's review.

Order: 1, then 3 (the worked example, which also proves the `explain` kind), then 4, 5, 6,
7 in any order, then 8.

## Tickets to create (the coordinator writes them; this agent cannot)

One child of `lab-4gh` per phase above, each carrying the epic's learner-facing acceptance
text unchanged and this phase's page-specific evidence: for phase 3, the cost table
recomputed from a fixture, both empty states, the owner's reading; for phase 4, each
tracker's value-for-value test and one real run; and so on.

## Decisions for the owner

1. **One register for all outside claims, or one for the track only.** (a) `docs/sources.json`
   for the track now, and the courses, Resources and older guides moved into it later
   (phase 2); (b) the track only, leaving the three existing mechanisms as they are;
   (c) move everything at once before any new chapter. **Recommendation: (a).** One place
   to see every claim's state is the point of the register, but moving the old sources is
   not needed to start and should not hold up the track.
2. **Shelf lives.** 90 days for prices, 180 for products, 365 for practice, yearly checks
   for standards' versions and papers' addresses. **Recommendation: accept these as a
   starting point** and change them after the first round of checks shows how often
   sources move.
3. **Whether a gate fails when a claim falls due.** (a) never: shown in Guides and listed
   by `scripts/sources.py due`; (b) a test that fails on due claims, skipped on GitHub;
   (c) a test that fails everywhere. **Recommendation: (a)**, because a gate that fails
   with no change to the code breaks the fresh-clone rule; (b) adds a warning on the Mac
   only and could be added later.
4. **Weights & Biases.** (a) explained only, with what it would send where; (b) an example
   that uses its client in offline mode, writing files locally and uploading nothing;
   (c) an example that uploads to the person's own account. **Recommendation: (b) if a
   check of the current client confirms offline mode works with no account [unverified];
   otherwise (a).** (c) sends the person's runs to an outside service and needs their key,
   which the lab handles nowhere today.
5. **Prices.** (a) the lab ships no prices; the person types one with its date; (b) ship
   example prices from named providers in the register, 90-day shelf life; (c) ship
   illustrative round numbers marked as illustration. **Recommendation: (a).** Prices are
   the fastest-changing claim; (a) keeps the arithmetic real and the price honestly the
   person's own. (c) is acceptable as the empty state's example if the owner prefers a
   number on the page, provided it is labelled.
6. **Law and policy (the EU AI Act, NIST frameworks).** (a) name them, say what they are
   and link them, with no advice; (b) leave them out. **Recommendation: (a)**, with a
   yearly check and the line "this is not legal advice" stated once.
7. **Roles.** (a) teach the kinds of work, by the lab's own pipeline, and give common titles
   as dated outside claims; (b) kinds of work only, no titles; (c) a fuller account of
   titles and career paths. **Recommendation: (a)**: titles are what a person searches for,
   but they vary, so they come after the work and carry their dates.
8. **Interview claims.** (a) call the exercises "practise explaining it" and make no claim
   about what interviews contain; (b) say interviews commonly include such questions, with
   a source. **Recommendation: (a)**: the exercises are useful whatever an employer asks,
   and a durable source for interview practice is unlikely.
9. **The `explain` exercise kind.** (a) typed answer kept in the tab, self-check against a
   rubric, unticked points to Review, no score; (b) no typed answer, only the rubric to
   read; (c) a local model compares the answer with the rubric. **Recommendation: (a).** It
   keeps the owner's "progress and checks only" rule and needs nothing installed; (c)
   would need Ollama and would grade with a model whose judgement the lab cannot check.
10. **New dependencies.** The TensorBoard and trackio examples each add an optional
    environment with its own lock (sizes to be measured). **Recommendation: approve both
    as optional examples**, isolated as MLflow's is, with nothing added to the server or
    the web app.
11. **Where the live parts go.** (a) a fourth course; (b) new tabs on existing screens
    (a cost tab under Agents, a scale tab under Runs). **Recommendation: (a)**, with links
    from those screens to the lessons; (b) may follow if the owner finds the course too far
    from the numbers.

## What this design could not establish

- Every outside fact above: no page was opened.
- The exact fields of a saved Agents run record that hold per-call token counts and
  durations (the guides describe them; the code was not read).
- Whether `scratch_runs_finished` is the right check for the paired runs the tracking lesson
  needs.
- How the source mark fits the Guides renderer in detail. `GuideMarkdown.tsx` draws every
  link through one `a` component that receives the link's `href` and resolves it with
  `resolveGuideLink`, so a link to `sources.md#…` can be recognised there; how
  `resolveGuideLink` treats a fragment into another guide was not read.
- The sizes and versions of the TensorBoard and trackio environments.
