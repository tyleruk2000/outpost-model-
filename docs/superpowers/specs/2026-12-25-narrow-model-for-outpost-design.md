# A narrow model for Outpost: design

**Draft for the owner. Not approved. Nothing in it is built.**

**Superseded on 28 December 2026** by the [second draft](2026-12-28-narrow-model-for-outpost-design.md),
written after the distillation lesson measured a small student against a rule. Where they
differ, the second draft governs; this one is kept as the record of what was read in
Outpost on 25 December.

Epic `lab-6t3`, "Project 8: A narrow model for Outpost" (programme item 9 in the
[deeper look design](2026-11-28-deeper-look-design.md)). Its teaching standard is
`lab-sf8` and the owner's note of 1 December 2026 on the epic. That note is the
acceptance standard here, and it adds a point for this epic: show why search correction
and completion are narrow tasks, how inputs and targets are built, the real predictions,
the evaluation and the export boundary, and say that a proposed use in Outpost is not
the same as Outpost adopting it.

A design agent wrote this on 25 December 2026 without the owner present. Wherever the
repository's `brainstorming` skill would have asked the owner something, the question
is written below as a decision, with the options and a recommendation, and the design
goes on with the recommendation. Those choices are marked **(call)** and gathered under
"Decisions for the owner". Facts about Outpost come from a read-only look at the owner's
checkout at `/Users/tylerallen/Documents/projects/outpost`, revision
`e72ea925f6cfca497474dbe42e1656dc60011348` (committed 25 December 2026). Nothing in
Outpost was run or changed. Facts about the lab come from this repository at `ba9dbfb7`.
Anything not checked says so.

## The short answer first

Outpost already corrects typing slips and completes the last word, without a model.
Its "Did you mean" (`apps/server/src/modules/search/suggest.ts`) finds the nearest word
in the person's own library, at most two edits away, and prefers a word with the same
first letter and then a commoner one. Its keyword search lets the last word typed match
as the start of a word (`query.ts`, `prefixLast`). Both use the library's own word list,
so they know every word that library holds the moment it is indexed, and no word it
does not hold.

A tiny model trained in the lab cannot know a person's library. Free-running, it can
spell a word no passage holds. For a single misspelt word, **the plain rule is likely to
beat the model, or at best tie it**: most slips are one or two edits from a word the
library holds, and when two words are equally near the rule's tie-break (same first
letter, then commoner) is hard to improve on with a model a fraction of a megabyte in
size. For completing the last word, a prefix index sorted by how many passages hold
each word is close to the best a model of that size can do. The case a model might win
is the one the rule cannot see: a real word typed for another ("navigate with a compose"
for "compass", in the owner's own typed questions), where only the words around it give
it away. A model this small, trained on this little text, is unlikely to manage that
either. Measuring it is part of the lesson.

So this design proposes a **lesson about narrow models and baselines**, built on
Outpost's real search box, whose honest outcome may be "the rule wins, and here is
exactly where and why". It is not a proposal to replace Outpost's rule. Exporting a
model in a form Outpost's runtime can load is a separate, later phase with its own
boundary: the lab can check that the file runs in the same runtime Outpost uses; it
cannot make Outpost use it.

## Who it is for and the real problem

**The person in the lab** has trained small GPTs on text and seen them write. They have
not yet seen a model built for one narrow job, judged by whether it does that job,
against the cheapest thing that could do it instead. This is the question every team
shipping a model asks first ("would a rule do?") and the lab does not yet teach it on a
real product.

**The person in Outpost** types into a search box on a phone or a laptop, often in a
hurry, sometimes in an emergency ("how to purify water"). They make slips
("purifiy"), or type a real word they did not mean ("compose" for "compass"). Outpost
must not change what they typed without saying so (it offers, never replaces:
`suggest.ts`'s header), must answer within the 140 ms after typing stops that the quick
search waits (`TYPING_SETTLE_MS = 140`, `apps/web/src/components/command-palette.tsx`),
must run offline on a Raspberry Pi as well as a laptop (`deploy/pi`), and must never
offer a word that only another household's private passages hold (`suggest.ts`,
`hidden`).

**Where it sits in the application.** Outpost's server is Fastify on Node, TypeScript
throughout. `GET /api/search` (`apps/server/src/modules/search/index.ts`, line 37)
takes `q` (at most 500 characters), `mode`, `limit` and other fields and returns a
`SearchResponse` (`packages/shared/src/search.ts`) whose `didYouMean` is
`{ query, words } | null`. The quick search palette asks it after 2 or more characters,
and shows "Did you mean" only when no screen matched. The full search page shows it
too. A narrow model would sit inside the server behind `didYouMean` (correction) or
behind a new completion field (completion, which has no field today).

## What exists today

### In Outpost (read only, revision above)

| What | Where | What it does |
| --- | --- | --- |
| Damerau–Levenshtein distance | `apps/server/src/modules/search/suggest.ts`, `editDistance(a, b, limit = 2)` | Counts letters added, dropped, changed and two side by side swapped; gives up beyond the limit |
| "Did you mean" | same file, `createSuggester` | For a word in no passage, or in fewer than 2, offers the nearest library word: at most 2 edits (1 for words of 4 letters or fewer), held by at least 2 passages, same first letter first, then commoner; a special case for a wrong first key ("vattery" → "battery"); words in `SPELT_RIGHT` are never slips; another household's passages are taken off the counts |
| The word list it reads | `chunks_words` (FTS5, words as written), `apps/server/src/db/migrations/0044_search_words.sql`, read through `fts5vocab` | Every word in the person's library with the number of passages holding it |
| Last-word completion | `apps/server/src/modules/search/query.ts`, `prefixLast`, `termExpression` | The last word also matches as a beginning ("clov" → "clove") when few items hold the word itself (`docs/search.md`) |
| Spelling and naming tables | `synonyms.ts`, `forms.ts`, `stem.ts`, `stop-words.ts` (search module) | About 250 hand-written variants; irregular forms; stemming |
| A model runtime | `onnxruntime-web` 1.31.1 (WebAssembly, `executionProviders: ["wasm"]`) and `@huggingface/tokenizers` 0.2.0, in a server worker thread, `apps/server/src/modules/semantic/embed.worker.ts` | Runs one model: all-MiniLM-L6-v2, 8-bit, `onnx/model_quantized.onnx` (22,972,370 bytes), for search by meaning |
| The model manifest | `apps/server/src/modules/semantic/built-in-model.json`, loader `built-in-model.ts` | Name, licence, source, `dimensions`, `maxTokens`, `pooling`, and files with bytes and SHA-256. It describes an encoder that returns one vector; there is no field for a model that writes text |
| Tests that name the rule | `apps/server/test/search-understanding.test.ts` (`editDistance("purifiy", "purify")` is 1; "purifiy water" → "purify water"; "filter water with sand", "zzqx flurble" and "water" get none), `household-papers*.test.ts` ("warfarn", "levothyroxin") | Outpost's own checks of the rule |
| Evaluation questions | `scripts/search-eval/`: `queries.json` (174), `held-out.json` (32), `blind-c.json` (40), `owner-29-nov.json` (23), `what-to-do.json` (14), `nonsense.json` (30 strings) | Graded questions; `owner-29-nov` is the owner's own typing "slips and all" and says it must **never be tuned against**; `nonsense` must find nothing |
| Search history | None. The request log names the route, never the query (`apps/server/src/app.ts`, `serializeRequest`; README "Privacy and security in brief") | There is no log of real searches to train on, by design |

Outpost has no model that writes text, no completion of whole queries, no trigram
index and nothing that mentions Model lab. Its web app has no model runtime; only the
server does. There is no native app (the phone uses the web app).

### In the lab

| What | Where | Use here |
| --- | --- | --- |
| The GPT and its presets | `server/modellab/model/gpt.py`, `PRESETS` | Tiny is 2 layers, 2 heads, 64 wide, 64 positions: **108,672 parameters with a 70-token vocabulary** (counted with `GPT.parameter_count()` on 25 December 2026), about 425 KB as 32-bit floats |
| A trainer outside the run queue | `server/modellab/thinking/steps.py` (worked steps) | The precedent: trains the Tiny GPT on the CPU from text the lab writes, with `training/loop.py`'s `training_step`, AdamW and schedule, and checks answers by greedy decoding on held-back problems. `training/worker.py` is source-locked and is **not** used or changed |
| Character tokeniser | `server/modellab/tokenisers/char.py` | One token per character, as these tasks need |
| N-gram models | `server/modellab/ngram/` | A counting model: a character trigram is a fair second baseline |
| Outpost as a data source | `datasets/outpost.py` (`OutpostSource`: an Outpost data directory, read only), `datasets/outpost_mcp.py` (search over MCP, read only) | Reads a person's own library; the lab can already read Outpost's SQLite index read-only |
| Outpost's documentation | `embeddings/outpost_docs.py`, `embeddings/outpost-selection.json` | A pinned copy of Outpost's `docs/` at `2ff2e7f1…`, MIT, "Copyright (c) 2026 tyleruk2000" |
| Running Outpost's own code | `runtime/embeddings/hybrid-eval.mjs` | Loads Outpost's `buildApp` at a pinned revision (`ddee6baf…`, `runtime/embeddings/worker-pins.json`) and calls `/api/search` by `app.inject`, offline under `sandbox-exec`, and already reads `didYouMean` |
| ONNX export and a check in Outpost's runtime | `server/modellab/embeddings/export_routes.py`, `examples/embeddings/minilm/export.py`, `runtime/embeddings/worker-compare.mjs` | Writes an ONNX graph in a separate pinned environment (`onnx` 1.23.2, `onnxruntime` 1.31.1), then checks it in a staged copy of Outpost's worker with Node 26.13.1, offline. macOS only; set up by four `MODELLAB_MINILM_EXPORT_*` paths |
| The built-in sample | `server/modellab/datasets/sample.txt` (3,678 words, "Being ready") | Written for this repository, MIT (`THIRD-PARTY.md`); household-preparedness text, the same subject as Outpost |

**What is missing:** an edit-distance rule or prefix index in the lab; a way to build
input and target pairs for a narrow task; an evaluation that scores a narrow task by
exact answers against baselines; an export of a GPT (as opposed to an encoder); and any
lesson on this.

**What in the epic is now out of date.** The epic (29 November) says "exported for
Outpost" as if Outpost had a slot to load it into. It has not: its only runtime loads
one encoder from a manifest with no place for a text-writing model, and its search box
already does correction and completion by rule. "Typo correction and search-box
completion" are also two tasks, not one, with different baselines. And since the epic
was written the lab gained the parts it would reuse (the worked-steps trainer, the
ONNX export and the Outpost worker check, the Outpost route harness), so most of this is
assembly, not new machinery.

## Scope

### In (first release, phases 1 to 4)

1. A lesson page that starts from Outpost's search box and its two jobs, and says what
   Outpost does today, with the real rule's code one disclosure away.
2. **Correction of one word**: from a word as typed to the word meant. Training pairs
   built by code from a word list and a stated set of slips.
3. **Completion of one word**: from the first letters typed to the whole word.
4. Training the Tiny GPT on those pairs on the CPU, in the lab, in a few minutes.
5. Evaluation against plain baselines on held-back words and on Outpost's own
   questions, with every prediction in a table.
6. Size, time per answer and what changes and stays fixed, measured.

### Out of the first release

- Changing Outpost, or saying Outpost uses the model. A proposed use is not adoption.
- Completion of whole queries (next word after a finished word). There is too little
  query-like text (about 313 questions across the Outpost sets) to train it fairly; see
  "Later".
- Real-word errors ("compose" for "compass"). Measured and shown on the owner's
  questions as the rule's blind spot, but no model is trained for them in the first
  release.
- Wikipedia or other ZIM text as training data (licence, below).
- A GPU. The Tiny preset trains on the CPU.
- Any download. Nothing here needs one.

### Phase 5 (export, behind setup the person does)

An ONNX file of the trained model, a manifest written in the style of Outpost's, and a
check that the same inputs give the same top answers in `onnxruntime` and in
`onnxruntime-web` 1.31.1 under Node, as the MiniLM export already does. The boundary
said in words on the page: "This checks the file runs in the runtime Outpost uses. Outpost
has no code that loads it."

## Where the training text comes from, and whose it is

The task needs **words** (what the person meant) and **slips** (what they typed). There
is no record of real searches: Outpost keeps none, by design. So the slips are made by
code from clean words, and the page says so in those words: "These slips were made by
the lab's code, not typed by people."

| Source | What it gives | Whose it is | Use |
| --- | --- | --- | --- |
| The built-in sample, `server/modellab/datasets/sample.txt` | About 3,678 words of household-preparedness text | Written for this repository, MIT | **Default word list** (on every machine, including a fresh Linux clone and the gates) |
| Outpost's documentation at the lab's existing pin (`2ff2e7f1…`, via `embeddings/outpost_docs.py`) | A few thousand more words about Outpost itself | MIT, copyright the owner (`outpost-selection.json`) | Optional second word list where the Outpost checkout is present |
| The person's own Outpost library, through the existing `outpost` dataset source (read only) | The words their own library holds, with counts: the same list Outpost's rule uses | The person's own data; private | Optional, and the fairest test, because both rule and model then know the same words. Kept private, as other private datasets are |
| Outpost's question sets, `scripts/search-eval/*.json` (Outpost checkout, read only) | 313 real-style questions; the owner's 23 typed "slips and all"; 30 nonsense strings | Outpost's repository, MIT, the owner's | **Testing only, never training.** `owner-29-nov.json` says it must never be tuned against; this design honours that by reading it only after training and never choosing a setting by it |
| Wikipedia and other ZIM archives | Many more words | CC BY-SA and others (`catalog/manifests/*.json`) | **Not used** in the first release (call: whether share-alike reaches a model trained on it is the owner's question) |

**How slips are made (stated on the page, and a table of each kind with counts).** For
each word of 3 letters or more: one letter dropped, one doubled, two side by side
swapped, one replaced by a neighbouring key on a UK QWERTY keyboard, and one replaced by
any letter. One slip per word for training; the kinds and their shares are recorded.
This is an assumption about how people slip, not a measurement; the page says so. Real
slips are the owner's five or so in `owner-29-nov.json` and Outpost's test words
("purifiy", "warfarn", "vattery"), which are too few to train on and are used to test.

**Held back.** The word list is split by word (not by slip), so a test word was never
seen in training in any form. Default 10 per cent of distinct words, fixed seed.

## What the model reads and writes

Both tasks are written as one line of characters, which the Tiny GPT learns to continue.
The arrow and the colon are tokens of their own.

| Task | Training line | At answer time the model is given | It writes until |
| --- | --- | --- | --- |
| Correction | `fix:purifiy>purify` + line break | `fix:purifiy>` | a line break |
| Completion | `end:puri>purify` + line break | `end:puri>` | a line break |

One model learns both, told apart by the first four characters **(call)**. Loss is
counted on the whole line, as the worked-steps exercise does (`training/loop.py` has no
way to count only the answer, and adding one would change shared teaching code; see
decisions). Vocabulary: lower-case letters, the digits, `:`, `>`, space and the line
break, about 40 tokens, so the model has roughly 105,000 parameters (estimate from the
70-token count above; the page shows the real count).

**Two ways to answer** **(call: show both)**:

- **Free**: greedy decoding, the likeliest character each time. Can spell a word no
  passage holds; the page counts how often.
- **Held to the word list**: at each character only the characters that keep the
  answer the start of a word in the list are allowed, and the three likeliest whole
  words are kept (a small beam). This is how a product would use a model like this,
  and it makes the model a ranker over real words, like the rule.

## The baselines

| Baseline | What it is | Why it is fair |
| --- | --- | --- |
| **Outpost's rule** (correction) | The rule in `suggest.ts`, written again in Python in the lab and checked against Outpost's own test cases and a recorded run of Outpost's `editDistance` over the test words **(call)** | It is the thing a model would replace |
| **Prefix index** (completion) | The word list sorted by how many passages (or, for the sample, lines) hold each word; the three commonest words starting with what was typed | The simplest index that answers completion; Outpost's FTS5 prefix match does the same job inside search |
| **Character trigram** (both) | The lab's N-gram code on the same training lines, answered the same two ways | Counting, not learning: shows what the transformer adds, if anything |

Outpost's rule is rewritten, not run, in the lab's own process because it needs only the
word list and counts, and because running Outpost's TypeScript needs the pinned Node and
a staged checkout that most machines will not have. The rewrite is checked in two
ways: every case in Outpost's tests above is a lab test, and a recorded file of
`editDistance` and `nearest` outputs for the held-back words, made once with Outpost's
own code through the existing Node harness on the owner's Mac, must match the rewrite
exactly. A mismatch is a failing test, not a footnote.

## What is measured and shown

All from real values; nothing is estimated on the page except where it says "estimate".

- **Correct at 1 and at 3**: the share of held-back slips whose intended word is the
  first answer, and among the first three, for each arm, with counts ("412 of 500").
- **Offered nothing when it should**: on `nonsense.json`'s 30 strings and on held-back
  words typed correctly, how often each arm offers a change. Outpost's rule offers
  nothing for "water", "zzqx flurble" and "filter water with sand"; a model that
  "corrects" a right word is worse than none.
- **Not a word**: free answers that are in no word list.
- **By kind of slip**: the same scores split by dropped, doubled, swapped, near key,
  any letter, so the person sees where each arm wins.
- **On Outpost's questions**: every word of the 313 questions that the word list does
  not hold, with each arm's answer beside it, and the owner's 23 typed questions shown
  with what each arm would offer. Labelled "read after training; never used to choose a
  setting".
- **Completion: letters saved**: for each held-back word, how many letters must be typed
  before it is the first answer, against its length.
- **Size**: parameters, bytes as 32-bit floats, and (phase 5) the ONNX file's bytes,
  beside MiniLM's 22,972,370.
- **Time per answer**: measured in the lab on the CPU per answer (free and held), with
  the computer named; compared with Outpost's 140 ms wait as a fact about Outpost, not as
  a measurement of Outpost. Time on a Raspberry Pi is **not measured** and the page says
  so.
- **Training**: the loss curve and the held-back scores at each check, as the worked
  steps exercise draws them.

Marked as illustration: the keyboard drawing of neighbouring keys; the diagram of where
a model would sit in Outpost's search route (a proposal, labelled "not in Outpost").

## Screens and the person's path

One page, `/narrow-model`, under **Build with models** in the menu, in five steps on one
route with the step in the address (`?step=2`), as the Hub model lesson does. Each step
has loading, empty and error states, works by keyboard, fits 390 px with tables
scrolling in their own box, and uses the design tokens only.

1. **The search box and its two jobs.** Who types, what goes wrong, what Outpost does
   today. A drawing of the route: typed text → words → "Did you mean" (rule) and
   prefix match (rule) → results. Outpost's `nearest` function one disclosure away,
   quoted with file and revision. The claim, in plain words: "A rule does this today. We
   will see whether a tiny model does it better."
2. **Build the examples.** Choose the word list (sample, Outpost documentation if
   present, or a dataset made from your Outpost library). A table of the first rows:
   word, slip, kind of slip, training line. Counts: distinct words, held back, lines per
   task. What stays fixed (the held-back words, the seed) and what the person may change
   (the word list, the share held back).
3. **Train.** The Tiny preset, its parameter count, the number of updates (default
   2,000 **(call)**), Start and Stop. The loss curve and held-back scores at each check.
   Runs on the CPU; the page says how long it took.
4. **Compare with the rule.** The score table above, one row per arm, then the
   per-word table: slip, meant, rule, trigram, model free, model held, each marked right
   or wrong. Filter by kind of slip and by "arms disagree". Then Outpost's questions.
   Then a plain conclusion written from the numbers by fixed sentences (for example
   "Outpost's rule was right more often than the model on 3 of 5 kinds of slip"),
   never by hand.
5. **What it would take to ship it.** The model's size and time beside Outpost's
   limits; what Outpost would need (a second model slot, a manifest field for a
   text-writing model, a word list kept in step with the library, the household rule);
   and, when the export tools are set up, the export and its check (phase 5). Ends with
   the boundary sentence.

Advanced detail one disclosure away on each step: the raw training lines, the model's
chances for each character of one answer, the beam's kept words with their summed log
chances, the rule's distance table for one pair, and the Terminal commands to run the
same thing outside the app.

## One example followed end to end

The page carries this example through every step, with the lab's own values in place of
the illustrative ones below when they exist.

1. **Source.** The word "battery" in the built-in sample, where 2 of its 82 non-empty
   lines hold it (counted 25 December 2026); the example pins it to the held-back words,
   so the model never sees it. The slip "vattery", the wrong first key that Outpost's
   own `suggest.ts` names, typed in "change car vattery" (after "how to change car
   battery", the first of the owner's typed questions). ("purify", Outpost's other test
   word, is not in the sample.)
2. **Operation and why.** The rule: "vattery" is in no line. Of the sample's 1,078
   distinct words, two are within 2 edits: "battery" (1, a changed first letter) and
   "matters" (2), computed with the Damerau–Levenshtein rule on 25 December 2026.
   "battery" is nearer and held by 2 lines, Outpost's `MIN_PASSAGES`, so the rule offers
   it through its wrong-first-key search. The model: given `fix:vattery>`, it chooses
   one character at a time; held to the word list, only letters that keep a word
   possible are allowed, and the three likeliest whole words are kept.
3. **Output.** A row of the per-word table: `vattery | battery | rule: battery ✓ |
   trigram: … | model free: … | model held: …`, with each arm's top three on opening the
   row. (Illustration until a run fills it in: the design does not predict the model's
   answer.)
4. **Next consumer.** In Outpost, `didYouMean` would carry `{ query: "change car
   battery", words: ["battery"] }` to the quick search palette, which shows "Did you mean"
   with **battery** in bold when no screen matched. In the lab, the row feeds the score
   for "near key", and in phase 5 the same input is given to the exported file in both
   runtimes and must give the same three words.

The second example, carried the same way on step 4 only: "how to navigate with a
compose" from the owner's questions. "compose" is a real word, so Outpost's rule offers
nothing; the page shows that no arm in the first release can see this slip, and why.

## Data, routes and modules

A new package `server/modellab/narrow/`, following `thinking/steps.py` and
`thinking/steps_runs.py`:

| Module | Does |
| --- | --- |
| `words.py` | Reads a word list from the sample, the pinned Outpost documentation or a ready dataset, with counts; lower-cases and removes accents as `suggest.ts` does (`NFKD`, marks dropped) |
| `slips.py` | Makes slips by kind with a fixed seed; the neighbouring-key table |
| `examples.py` | Splits words, writes training lines for both tasks |
| `rule.py` | Outpost's rule and the prefix index, written again, with the file, function and revision they follow named in the docstring |
| `train.py` | Trains the Tiny GPT with `training/loop.py`, as `thinking/steps.py` does; the run's settings and seed recorded |
| `answer.py` | Free and held-to-the-list decoding for the GPT and the trigram |
| `evaluate.py` | Every arm on every held-back slip, Outpost's questions and the nonsense strings; the scores |
| `runs.py`, `routes.py` | One record per run under `<data>/narrow/<id>/` (settings, word list digest, lines digest, weights, every prediction); `GET /api/narrow`, `POST /api/narrow/runs`, `GET /api/narrow/runs/{id}`, `POST /api/narrow/runs/{id}/stop`, `POST /api/narrow/runs/{id}/answer` (one typed word, read only) |

Fits the present architecture: a background thread with the shared model slot, as the
worked-steps run uses; events on `/api/events`; deletion through the shared preview
(`deletion.py`, a new kind `narrow-run`); listed in Storage under Other saved records;
the folder added to `reset_data.py`'s `COLLECTIONS`; limits in `text_limits.py` and
`GET /api/limits` (a typed word at most 32 characters **(call)**). Outpost's question
sets are read from the checkout beside the lab or `MODELLAB_OUTPOST_CHECKOUT`, as
`outpost_chat` does; absent, step 4 says the sets are not on this computer and shows
the rest. The recorded `editDistance` file lives in `server/modellab/narrow/` with its
Outpost revision.

Web: `web/src/features/narrow/`, one screen and its five steps, reusing the loss chart,
`ControlHelp`, `ConfirmDeletion` and the table styles. Every control gets an entry in
the settings inventory. New glossary terms: **narrow model**, **edit distance**
(Damerau–Levenshtein), **prefix index**, **constrained decoding** (held to the word
list), **beam**, **real-word error**, **correct at k**. "Token" throughout, never
"piece".

Phase 5 (export): `examples/narrow_model/export.py` in the existing pinned MiniLM export
environment (`onnx` 1.23.2, `onnxruntime` 1.31.1; whether that environment also holds
the PyTorch it needs was not checked) **(call)**, and a Node check beside
`runtime/embeddings/worker-compare.mjs` that loads the file with the same
`onnxruntime-web` 1.31.1 files the MiniLM check stages, offline under `sandbox-exec`. No
new dependency; macOS only, like the MiniLM export, and the page says so elsewhere.

No source-locked file is edited. `training/worker.py` is not used. `training/loop.py`,
`model/gpt.py` and `tokenisers/char.py` are called, not changed.

## Rules that bind it

- **No connection out.** Everything runs on the machine. Reading the Outpost checkout or
  an Outpost data directory is reading local files, only when the person chooses that
  source. Nothing is downloaded.
- **No keys, no accounts.**
- **Private data stays private.** A word list from the person's library is marked
  private, its words are not shown on shared or exported pages, and deleting the run
  deletes them.
- **States.** Loading, empty (no run yet; Outpost sets absent; export tools not set up),
  error (training failed; checkout at an unexpected revision) on every step.
- **Keyboard, 390 px, both themes, reduced motion**: the per-word table has a numerical
  list alternative; no animation is needed.
- **Teaching text** says only what was measured or what the code does; British spelling,
  sentence case, plain words; "token", never "piece".
- **Outpost's rule for tuning**: nothing is chosen with `owner-29-nov.json` in view.

## Risks and what could make it wrong

- **The rewrite of Outpost's rule drifts** from Outpost as Outpost changes. Mitigation:
  pin the revision, record outputs from Outpost's own code, and say which revision on
  the page.
- **Made-up slips flatter the model.** It learns the slip generator, not people. The page
  says so, and the real slips (few) are scored apart.
- **The sample is small.** Its 3,666 words (letters-only count) are 1,078 distinct
  words; the held-back tenth is about 105. Scores will be on small counts and are shown as
  counts, not only percentages, and with two or more seeds **(call: three)**.
- **Unfair comparison.** If the rule and the model see different word lists the result
  means nothing. Both always use the same list, recorded by digest.
- **The model wins for the wrong reason**, for example by learning the held-back words
  from completion lines. The split is by word across both tasks; a test checks no
  held-back word is in any training line.
- **Thread counts change results** (as `thinking/steps.py` records). The record names
  them and the page says another computer will differ.
- **Export differences.** The 8-bit MiniLM export missed a cosine floor with one recipe
  (`docs/embedding-training.md`). For this model the check is the top three words, not a
  cosine, and the first export is 32-bit only.
- **Saying more than was shown.** "Exported for Outpost" must never read as "used by
  Outpost".

## How it would be tested and accepted

- Unit tests: slips by kind on fixed words; the split leaves no held-back word in
  training; the rule rewrite passes every Outpost test case named above and matches the
  recorded `editDistance` and `nearest` outputs; the prefix index; held-to-the-list
  decoding never returns a word outside the list; scores recomputed by hand on a tiny
  authored list of 20 words.
- A short real training (100 updates on the sample, seed 0) in the server suite, which
  checks shapes and that the record is complete, not the scores; the full run is
  measured once on the owner's Mac and recorded with its conditions.
- Route tests for every state; deletion and reset; limits.
- Web tests for each step's states; an end-to-end spec on a temporary lab at 1440 and 390
  px, both themes.
- Outpost checkout absent: every test that needs it skips with the reason
  (`server/tests/prerequisites.py`), never fails.
- Acceptance to the 1 December standard: a learner-journey review on a real run,
  every number on the page traced to the record, a second agent's review, the owner's
  feedback on whether "why the rule wins" is understood, and README, Guides and glossary
  updated when shipped.

## Phases

| Phase | What | Rough size |
| --- | --- | --- |
| 1 | `words.py`, `slips.py`, `examples.py`, `rule.py` with Outpost's test cases and the recorded outputs; the prefix index; no screen | 2 days |
| 2 | `train.py`, `answer.py`, `evaluate.py`, `runs.py`, routes, deletion, Storage, reset, limits; one measured run recorded | 3 days |
| 3 | The page, steps 1 to 4, glossary, settings inventory, browser checks | 4 days |
| 4 | Outpost's question sets and the nonsense set on step 4; the owner's-typing view; the conclusion sentences; the learner-journey review | 2 days |
| 5 | Export to ONNX, the Node check in `onnxruntime-web` 1.31.1, step 5's export part; macOS only, behind the export setup | 3 days |
| Later | Whole-query completion; real-word errors with context; the person's library as the default list | Each its own design |

Each phase is reviewed by a second agent before the next builds on it.

## Decisions for the owner

1. **Go ahead at all, knowing the rule will probably win?** Options: (a) build it as a
   lesson about narrow models and baselines, with whatever result it measures; (b)
   build only phases 1 and 2 and decide on the page after seeing the numbers; (c) drop
   the epic. **Recommendation: (b)**, because the numbers decide whether a page about
   them is worth four more days, and phases 1 and 2 are needed for either.
2. **One model for both tasks, or two?** (a) one, told apart by `fix:` and `end:`; (b)
   two. **Recommendation: (a)**: half the training, and the comparison is the same.
3. **Count the loss on the answer only?** (a) the whole line, as worked steps does; (b)
   the answer only, which needs an ignore option in `model/gpt.py`'s loss (shared
   teaching code, not locked). **Recommendation: (a)** for the first release; (b) as a
   later experiment the page could show.
4. **How Outpost's rule is run.** (a) rewritten in Python and checked against Outpost's
   own outputs recorded once; (b) Outpost's TypeScript run live through the pinned Node
   harness every time. **Recommendation: (a)**: it works on every machine and in the
   gates; (b) only on a Mac set up for the MiniLM check.
5. **Which word list is the default.** (a) the built-in sample; (b) Outpost's pinned
   documentation; (c) the person's own library. **Recommendation: (a)** by default, with
   (b) and (c) offered; (c) is the fairest test and private.
6. **Wikipedia and other ZIM text as training words.** Options: never; allowed with the
   licence named on the run; later. **Recommendation: later**, after the owner decides
   whether share-alike reaches a model trained on it.
7. **Use `owner-29-nov.json` at all?** It says it is never to be tuned against. (a) read
   it after training, for display only; (b) leave it out. **Recommendation: (a)**: it is
   the only real typing there is, and reading it after training is not tuning.
8. **Updates and seeds.** Default 2,000 updates and three seeds. **Recommendation:**
   keep, and change after phase 2's measured time.
9. **Phase 5 at all**, given Outpost has no slot for it. **Recommendation: only if phase
   4 shows the model beating the rule anywhere**; otherwise step 5 shows size, time and
   what Outpost would need, without an export.
10. **Telling Outpost.** Whether any of this becomes an Outpost ticket is the owner's
    call in Outpost's own tracker; the lab writes nothing there.

## What could not be established

- The model's actual scores: no run was made. The design does not predict them beyond
  "the rule is likely to win or tie" for single slips, which is a judgement, not a
  measurement.
- Time per answer on the CPU, on a Raspberry Pi, or inside Outpost's worker: not
  measured.
- Whether the pinned MiniLM export environment holds the PyTorch the GPT export would
  need (its requirements file lists `onnx`, `onnxruntime` and `numpy`; `export.py`
  imports `torch` from elsewhere): not checked.
- How far Outpost's search has moved since the revision the lab's harness pins
  (`ddee6baf…`): between it and `e72ea925…`, `suggest.ts` is unchanged and `query.ts`
  changed in two lines (`git diff --stat`, not read further).
- How many distinct words the pinned documentation gives: not counted. The sample gives
  1,078 distinct words (1,056 of 3 letters or more), counted with a simple letters-only
  split on 25 December 2026, so a tenth held back is about 105 words.
