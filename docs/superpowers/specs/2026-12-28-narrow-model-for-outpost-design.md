# A narrow model for Outpost: design, second draft (after the distillation result)

Draft for the owner, epic `lab-6t3` ("Project 8: A narrow model for Outpost"; `bd show
lab-6t3`: no dependencies, no child tickets, nothing built: there is no
`server/modellab/narrow/`). Written 28 December 2026 by a design agent with the owner away.
The owner delegated design and build, so calls made for him are marked **(call)** and
gathered under "Decisions taken, for the owner to overrule", most consequential first.

**What this draft replaces.** The [first draft of 25 December](2026-12-25-narrow-model-for-outpost-design.md)
(not approved) planned the same two jobs and was written before the lab had measured a small
student against a rule. Since then the [distillation lesson](2026-12-28-distillation-lesson-design.md)
(`lab-asr.4`) has. This draft keeps the first draft's facts about Outpost and its two jobs,
and changes four things: it is built around that measurement; it puts the rule and a counted
model first and the GPT third; it takes its evaluation discipline from the
[evaluation lesson](2026-12-28-evaluation-lesson-design.md) (one read of a held-out set, the
lab-wide count of looks, paired intervals, a rule for "better" written before the read); and
it moves every export out of the build to an owner-approved later phase. Where the two
drafts differ, this one governs.

**Where the facts come from.** About the lab: the code and records on `main` at `0bf649c6`.
About Outpost: **only what this repository already holds**. No file of the Outpost
repository was opened for this draft. The Outpost facts below are cited from this
repository's documents, mostly the 25 December draft, whose author read Outpost's checkout
read-only at revision `e72ea925f6cfca497474dbe42e1656dc60011348`; they are marked "(as
recorded on 25 December)" and were **not checked again**. Outside claims (papers, vendor
pages) were not read; nothing connected out. The teaching standard is `lab-sf8` and the
owner's note of 1 December 2026 on `lab-6t3`, which adds for this epic: "Show why search
correction/completion is a narrow task, how inputs/targets are built, real
prediction/evaluation and export boundary. A proposed Outpost use is not deployed adoption."

## The short answer first

Outpost already does both jobs the epic names, by rule and with no model (as recorded on 25
December): "Did you mean" finds the nearest word in the person's own library at most two
edits away (`apps/server/src/modules/search/suggest.ts`), and keyword search lets the last
word typed match as the start of a word (`query.ts`, `prefixLast`). Both read the library's
own word list.

The lab has now measured, once, what a small model trained from nothing does on a narrow
search-box job. On the 210 authored test queries of the topic task the teacher
`qwen3:1.7b` was right on 175, a word counter trained on the teacher's 1,067 labelled lines on
126 (127 with soft targets), a keyword rule with no training on 93, and the lab's GPT trained
on the same lines on 61, 66 and 74 (three seeds): **below the rule on every seed**
([`docs/concepts/distillation.md`](../../concepts/distillation.md), from
`server/tests/fixtures/distil/students/final.json`). The same GPT scored 75 to 79 of 117 on
the teacher's own held-back lines, and 28% of the words in the test queries never occur in its
training lines against 4.6% for the held-back lines. The lab has also measured the opposite
case: the Tiny GPT learnt three-digit sums from code-made worked steps and got 200 of 200
held-back problems right in all three seeds
([`docs/concepts/thinking-models.md`](../../concepts/thinking-models.md),
`server/modellab/thinking/steps_recorded.json`).

So a design that assumes a small neural model will serve Outpost has the lab's own evidence
against it on the one search-box task measured. What the evidence does **not** settle is
correction of one word, where the targets can be made exactly by code in any number (like
the sums) and the model has to copy letters, not know words (unlike the topics). That is an
open question the lab can answer cheaply on this Mac, and the answer is worth a lesson
whichever way it goes. This draft therefore designs **a lesson about choosing the smallest
thing that does a narrow job**, measured on Outpost's two search-box jobs, with the rule and a
counted model as the first arms and a small GPT as the third. It is not a plan to put a model
in Outpost; the lab stops at its own boundary.

## What "narrow model" means for Outpost, from what this repository holds

A narrow model does one job with a small, checkable answer, and is judged only on that job.
Outpost is the owner's offline home library: it indexes the person's own documents, searches
them by keyword and optionally by meaning, and answers questions in a chat that quotes
passages with a local Ollama model ([`docs/real-world/rag.md`](../../real-world/rag.md#what-outpost-does-today),
[`docs/real-world/search.md`](../../real-world/search.md),
[`docs/outpost-recorder.md`](../../outpost-recorder.md)). The jobs inside it that a narrow
model could be asked to do, and what this repository records about each:

| Job | What Outpost does today (as this repository records it) | Where recorded | A narrow model's input → output | Exact target by code? |
| --- | --- | --- | --- | --- |
| **Correct a slip** ("vattery" → "battery") | Rule: nearest library word, at most 2 edits (1 for words of 4 letters or fewer), held by at least 2 passages, same first letter first, then commoner; a wrong-first-key case; offers, never replaces | 25 December draft, "What exists today" (`suggest.ts`, `createSuggester`) | One typed word → one library word or nothing | **Yes**: a slip made by code from a known word has that word as its answer |
| **Complete the last word** ("puri" → "purify") | Rule: the last word also matches as a beginning when few items hold the word itself | 25 December draft (`query.ts`, `prefixLast`) | A prefix → a library word | **Yes**: the word a prefix was cut from |
| **Sort a query by topic** ("boil water notice how long" → water) | Nothing: this repository records no topic or shelf feature in Outpost. The distillation lesson chose it "in Outpost's subject without claiming Outpost needs it" (its decision 1) | Distillation design, decision 1 | A query → one of seven labels | No: a person or a teacher has to label it |
| **Decide whether a follow-up needs a new search** | Rule in Outpost's chat runner: "Outpost can reuse the previous search for a follow-up with no new subject" | [`docs/outpost-recorder.md`](../../outpost-recorder.md#try-a-question-the-library-cannot-answer) (links `run.ts` at `2ff2e7f1…`) | A follow-up and the previous turn → search again or reuse | No; and this repository does not record the rule's details |
| **Answer a question from the library** | Retrieval, then a local Ollama model writes from the passages; Outpost's own answer evaluation is `apps/server/test/eval/questions.ts`, which the lab reads read-only and judges by a copy of Outpost's rules | [`server/modellab/outpost_chat/outpost_eval.py`](../../../server/modellab/outpost_chat/outpost_eval.py), [glossary, "Evaluation set"](../../glossary.md#evaluation-set-case-set-frozen-case-set) | Not a narrow job: open text | No |

The two jobs the epic names, correction and completion, are the only ones on this list where
code can make the right answer for every example, in any number, with no model and no
person labelling. That is the property that separated the lab's measured success (sums) from
its measured failure (topics), so this draft builds on them. The topic job is not rebuilt: its
measured result is shown and linked. The follow-up job is left out (no data, and its rule is
only linked from this repository). Answering is retrieval's job, not a narrow model's (below).

**Facts about Outpost's search box that bind the design** (all as recorded on 25 December):
the quick search waits 140 ms after typing stops (`TYPING_SETTLE_MS = 140`,
`apps/web/src/components/command-palette.tsx`) and asks after 2 or more characters; the
server must run offline on a Raspberry Pi as well as a laptop (`deploy/pi`); it must never
offer a word only another household's private passages hold (`suggest.ts`, `hidden`);
Outpost keeps no log of searches (`app.ts`, `serializeRequest`), so there is no record of
real typing to train on; its only model runtime is `onnxruntime-web` 1.31.1 in a server
worker, which runs one encoder, all-MiniLM-L6-v2 8-bit (22,972,370 bytes), from a manifest
with no field for a model that writes text (`built-in-model.json`); its search evaluation
sets are `scripts/search-eval/` (`queries.json` 174, `held-out.json` 32, `blind-c.json` 40,
`owner-29-nov.json` 23, `what-to-do.json` 14, `nonsense.json` 30), and `owner-29-nov.json` is
the owner's own typing "slips and all", which it says must never be tuned against; the
rule's own tests name "purifiy" → "purify", "vattery" → "battery", "warfarn", "levothyroxin",
and no offer for "water", "zzqx flurble" and "filter water with sand"
(`apps/server/test/search-understanding.test.ts`, `household-papers*.test.ts`); "how to
navigate with a compose" in the owner's typing is a real word typed for another, which the
rule cannot see.

## Audit: what the lab already has, what it lacks, what this lesson reuses

| Part | Where (file, screen) | What this lesson does with it |
| --- | --- | --- |
| The measured topic task: teacher, keyword rule, word counter, GPT student | `server/modellab/distil/` (`rule.py`, `counts.py`, `train.py`, `students.py`, `student_jobs.py`); `/distil`; record in `server/tests/fixtures/distil/`; `web/src/features/distil/distilRecorded.json` | **Shown, not re-run.** Section 2 reads `distilRecorded.json` (kept in step with the record by `test_distil_recorded.py`) and links `/distil`. Its test split is not read again |
| The GPT student's trainer for one answer position | `distil/train.py` (own forward pass and loss; `training/loop.py` `make_optimiser`, `update_weights`; `training/schedule.py` `lr_at`), `distil/student_jobs.py` (a thread, Stop between updates, own lock) | **The pattern followed.** The correction answer is several characters, not one position, so `narrow/train.py` is the same loop with the loss on every answer character (below) |
| Training on code-made lines with checks on held-back problems | `server/modellab/thinking/steps.py` (`train_arm`), `thinking/steps_runs.py`; `docs/concepts/thinking-models.md` | The contrast on the page (200 of 200), and the recorded time of Tiny training (66 to 81 s for 4,000 updates) |
| The lab's GPT and presets | `server/modellab/model/gpt.py` | Called, not changed. Tiny with the distillation alphabet of 44 tokens: 107,008 parameters (counted by the lab's code, distillation design, 28 December) |
| Character tokeniser | `server/modellab/tokenisers/char.py` | Reused with the distillation lesson's fixed alphabet (`a`–`z`, `0`–`9`, space, `'`, `-`, `?`, `,`, `.`, `>`, padding at id 0), so the parameter count above holds |
| Counting models | `server/modellab/ngram/` (character and word n-grams, `evaluation.py`) | A character three-gram model is the **counted arm** for correction and completion |
| Intervals and paired tests | `server/modellab/evaluation/stats.py` (`wilson`, `paired`, `bonett_price`, `mcnemar_exact`, `bootstrap_rate`, `cases_needed`, `paired_power`), `web/src/components/PassRate.tsx`, `IntervalChart.tsx` | **Reused** for every figure with a denominator |
| The lab-wide count of looks at held-out cases | `server/modellab/evaluation/looks.py` (`LookLedger`, `key`, `<data>/evaluation/looks.json`) | **Reused**: each read of this lesson's test records one look per case (identity below) |
| Test-set protection | `distil/funnel.py` (exact and near-duplicate checks with a protected set) | Reused to prove no training slip equals or nearly equals an authored test slip |
| Outpost's question reader | `server/modellab/outpost_chat/outpost_eval.py` `read_questions` (reads the checkout read-only, `MODELLAB_OUTPOST_CHECKOUT`) | **Not used** in the first release (decision 5). Outpost's search sets are another file in the same checkout |
| A person's own Outpost library as a dataset | `server/modellab/datasets/outpost.py` (reads an Outpost data directory read-only), `datasets/outpost_mcp.py` | Optional word list, private, from a dataset the person already made (decision 11) |
| Retrieval over Outpost's own route, measured | `docs/embedding-training.md` "Compare retrieval on fixed development questions" (the pinned Outpost route through `runtime/embeddings/hybrid-eval.mjs`) | Cited as the evidence for "retrieval, not a model" |
| A tuned local chat model | Train → Fine-tune (chat tuning of Qwen3-0.6B, `tuning/`, `examples/standard_tools/chat_tuning/`, locked under `runtime/chat_tuning*`), own examples (`MODELLAB_QWEN_PREPARATION=1`, off by default), export to Ollama | Evidence for the costs of that arm; **not an arm** (decision 7) |
| The built-in sample | `server/modellab/datasets/sample.txt` ("Being ready", 19,779 characters, 82 non-empty lines, MIT, written for this repository) | **The default word list**, on every machine including a fresh Linux clone |
| Flow diagrams | `web/src/components/processFlow/` (`ProcessFlow`, `ProcessFlowTable`), used by `/distil` | Reused for the search-route and pipeline figures |
| Tables, states, terms | `TableScroll`, `StateViews`, `GlossaryTerm`/`GlossedText`, `ControlHelp`, `ConfirmDeletion`, `LineChart`, `BarList` | Reused |

**What the lab lacks** and this lesson builds: an edit-distance rule and a prefix index; slips
made by code by kind; a word-level split that keeps test words out of training; decoding held
to a word list; a correction score with "offered nothing when it should"; one screen that
sets the cheapest arms beside a trained one on the same cases.

**Words counted for this draft** (28 December 2026, a letters-only split, lower-cased, of
`sample.txt`): 3,666 words, 1,078 distinct, 1,056 of 3 letters or more; of those, **430 are
in at least 2 of the 82 non-empty lines and 626 in exactly one**. The rule offers only a word
held by at least 2 passages, so with lines as passages it can offer at most 430 words. That
small list sets the size of the test (below).

## What the lab has measured that bears on each approach

Every figure here is recorded in this repository; none is new.

| Measurement | Figure | Source |
| --- | --- | --- |
| Topic task, authored test of 210, one read | Teacher 175; word counter 126 (hard), 127 (soft); keyword rule 93; GPT student (Small, 1,000 updates, dropout 0.2) 61, 66, 74; untrained 32 | `distil/students/final.json`; `docs/concepts/distillation.md` |
| Same, paired | GPT minus rule −0.152, −0.129, −0.090; word counter minus rule +0.157; teacher minus rule +0.390; soft minus hard (seed 0) +0.038, interval −0.016 to 0.091 | same |
| Why the GPT fell short there (one measured difference) | 28% of test-query words unseen in training against 4.6% for the teacher's held-back lines | `docs/concepts/distillation.md` |
| Tiny GPT on code-made targets | Worked steps: 200, 200, 200 of 200 sums; answer only: 146, 196, 194 | `thinking/steps_recorded.json` |
| Retrieval on Outpost's pinned route | Tuned MiniLM against shipped: known-gain nDCG@5 0.879 → 0.912 over 129 eligible queries, 12 wins, 115 ties, 2 losses; development measurement on fixture texts | `docs/embedding-training.md` |
| A prompted 2-billion model's time per short reply | `qwen3:1.7b` labelling one query: median 215 ms reported by Ollama on its GPU runner, 284 ms on the lab's clock (210 queries, busy machine) | `distil/students/final.json` `trade` |
| A small student's time per query | GPT student (815,360 parameters): median 67.7 ms, range 8.9 to 452 ms, 4 threads, load average 64 to 69 on 12 cores; word counter: median 0.11 ms | same |

What these say for Outpost's 140 ms wait: on this Mac, a prompted `qwen3:1.7b` took longer
than the whole wait for a one-word JSON reply (median 215 ms by Ollama's report); a small
student and a counter fit inside it on this Mac's processor. Neither was measured on a
Raspberry Pi.

## The learner's question, and what they can do afterwards

**The question:** "Outpost's search box corrects slips with a rule. Would a small model I
train do it better, and how would I know?"

Afterwards the person can say, from their own numbers: what a narrow job is and why
correction and completion are narrow (one input, one checkable answer); how the training
pairs were built and why the test words were kept out of them; how the rule, a counted
model and a small GPT did on the same cases, with intervals, paired; which kinds of slip
each got right; what none of them can see (a real word typed for another); what each costs
in bytes and milliseconds against Outpost's 140 ms; why the lab read its test once and what
a second look would mean; and what would have to be true, and who would have to agree,
before a model went anywhere near Outpost.

## The candidate approaches, with the lab's evidence for each

| Approach | What it would be here | The lab's evidence | Expected (a judgement, not a measurement) | In the lesson |
| --- | --- | --- | --- | --- |
| **A rule** | Outpost's correction rule written again in Python (`narrow/rule.py`), and a prefix index sorted by passage count | The keyword rule beat the GPT student on topics by 0.090 to 0.152; Outpost's rule already ships | Hard to beat on non-word slips one or two edits from a library word | **Arm 1**, the baseline every other arm is scored against |
| **A counted model** | A character three-gram model (the lab's `ngram/` code) on the same training words, used two ways: to rank the rule's candidates within 2 edits, and to complete a prefix | The word counter beat the rule on topics by +0.157 and beat the GPT student on every seed | Likely to tie the rule on correction and may win on ties between equally near words | **Arm 2** |
| **A small GPT from scratch** | Tiny, trained on code-made `slip>word.` lines, answered free (greedy) and held to the word list (a beam of 3) | Failed against a rule on topics (61 to 74 of 210, few word-level examples, many unseen words); succeeded on sums (200 of 200, code-made targets in any number) | Unknown. Free, it can spell a word no passage holds; held to the list, it is a ranker over the rule's own candidates | **Arm 3**, two answer modes, three seeds |
| **A tuned local chat model (Tune lab)** | A LoRA adapter on Qwen3-0.6B from own examples, exported to Ollama | Chat recipe: 12 updates on 4 authored rows; own examples only in a practice lab switched on by `MODELLAB_QWEN_PREPARATION=1`; merge up to 5.3 GB of memory; F16 GGUF 1,198,182,240 bytes (`docs/CURRENT-STATE.md`, measured 6 December); Qwen3-0.6B files are a download not on every machine | Too large and slow for a keystroke job: the file alone is 52 times Outpost's MiniLM file (worked out from the two byte counts); a prompted 1.7-billion model already took 215 ms | **Not an arm** (decision 7); its costs are shown in section 7 as what this route would take |
| **A prompted local chat model** | `qwen3:0.6b` or `qwen3:1.7b` in Ollama, asked to correct the query, scored by exact match | `qwen3:1.7b` was right on 175 of 210 topics, the best arm there, and took 215 ms median | Probably good at correction, and over the 140 ms wait on this Mac | **Optional reference** (phase 5, decision 8): a ceiling, not a candidate |
| **Retrieval instead of a model** | For correction the rule **is** retrieval: a lookup of the nearest words in the library's list. For questions, Outpost's keyword search and optional MiniLM search | Tuned MiniLM on Outpost's pinned route: nDCG@5 0.879 → 0.912, 12 wins, 2 losses (a development measurement) | A narrow model does not replace retrieval for answering; for correction, "retrieval" and "the rule" are the same arm | Said in section 1; no separate arm |

## The tasks, the examples and the splits

### Task A, correction of one word (the main task)

The trigger is shared by every arm, so the arms differ only in what they propose: a word of
the typed query that is in no passage, or in fewer than 2, is a candidate for correction (the
rule's own trigger, as recorded on 25 December). For it each arm proposes one word from the
word list, or nothing. A query is right when the corrected query equals the intended one;
a clean query is right when nothing is offered.

**Format** (one line per example, the distillation alphabet): `vattery>battery.` The model
is given `vattery>` and writes until `.`. The loss is counted on the answer characters and
the `.` only (`narrow/train.py`, as `distil/train.py` counts only its answer position)
**(call)**. A word longer than 30 letters is not used (the line must fit Tiny's 64 positions).

**Slips made by code** (`narrow/slips.py`, fixed seed), each kind named on the page: one letter
dropped; one doubled; two side by side swapped; one replaced by a neighbouring key on a UK
QWERTY keyboard; the first letter replaced by a neighbouring key (Outpost's "vattery" case);
one replaced by any letter; two slips of the above. For each training word, one slip of each
kind. This is an assumption about how people slip, not a measurement, and the page says so in
those words.

### Task B, completion of the last word (second, smaller)

`puri>purify.`: given the first 2 or more letters of a word, the word. Made by code from
every prefix of 2 letters up to one short of the word. Scored by correct at 1 and at 3, and
letters saved (how many letters must be typed before the word is the first answer).
Completion has no authored set: its cases are made by code from the test words, never from
training words.

### Task C, sort a query by topic (shown, not run)

The distillation lesson's recorded result, read from `distilRecorded.json`, with the link to
`/distil`. Its test split stays read once.

### The word list and the splits

Default: the sample's words (decision 11). Only the 430 words in at least 2 of the 82 lines
can be answers, since the rule can offer nothing else; the other 626 are training words only.
The 430 are split by word, fixed seed: **130 test words, 65 development words, 235 training
words** **(call)**, so no test word is in any training line in any form; a test checks it.
The split's word lists are committed in phase 1 with their SHA-256.

**Two ways to split, both shown** (decision 6): **new words** (the headline): test words
never appear in training, as for a word a library gains after training. **Known words**: every
word appears in training as `word>word.` and with code-made slips, but no training slip
equals or nearly equals any authored test slip (the distillation protect step, its removals
counted and shown). The rule and the counted model are the same in both; only the GPT's
training changes. A model that wins only on known words has learnt the list, not the job,
and the page says which happened.

### The authored test (read once)

Written for this repository by the builder of phase 1, **before any model is trained**, and
committed with its SHA-256; a test fails if it changes after a recorded run names it (the
distillation precedent). Each item is a short household query with one slip in one test word,
made by hand, tagged with its kind:

| Part | Count | Scored |
| --- | --- | --- |
| One non-word slip in a test word, two per test word, kinds spread evenly | 260 (130 words × 2) | Yes: the headline, by query, intervals by word |
| Clean queries (every word in the list) | 40 | Yes: right when nothing is offered |
| A real word typed for another ("navigate with a compose") | 20 | No: shown as what no arm here can see, by construction |
| Nonsense strings | 30, the distillation lesson's own (`server/modellab/distil/outside.json`) | Yes: right when nothing is offered |

The page says: "These queries and slips were written by an AI agent (the coding agent that
built this lesson) on {date}, and checked by a second agent. No person typed them into a
search box." The five real slips this repository records from Outpost's own tests and the
owner's typing ("purifiy", "vattery", "warfarn", "levothyroxin", "compose") are shown after
training with each arm's offer, unscored, labelled with where they come from; "purify",
"warfarn" and "levothyroxin" are not in the sample, so the page says each arm offers nothing
or another word, as measured.

**What 260 cases can show** (worked out with `evaluation/stats.py` on 28 December 2026): at a
rate of 0.8 the 95% Wilson interval is about ±0.055 on 200 independent cases and ±0.045 on
300. Two cases per word are not independent, so beside each Wilson interval the page shows
the bootstrap over words: `bootstrap_rate` and `paired_bootstrap` take each case's outcomes
as a list and resample whole cases with all of them (read in `evaluation/stats.py`, 28
December 2026), so giving them one entry per word with its two outcomes resamples words. As
the lab's convention says, the bootstrap is a picture and never chooses a sentence; the
verdict comes from `paired` (below). To tell 0.80 from 0.90 with two
separate sets needs 199 cases each (`cases_needed`); a paired comparison on the same cases
needs fewer, how many depending on how often the arms disagree (`paired_power`, not computed
here). A gap of 0.05 near 0.85 to 0.90 needs 686 unpaired cases, more than this set has, so
the page reads such a gap as "cannot tell". Per-kind figures (about 37 cases each) are shown
with their intervals and read as "cannot tell" unless the interval says otherwise.

## The evaluation discipline

Taken from the evaluation lesson and the distillation lesson's practice, so a result here
means what the same words mean on `/evaluation` and `/distil`.

1. **Development decides, test reports.** Every setting (updates, seed count, beam width,
   loss on the answer only, the counted model's smoothing) is chosen on the development words
   and their code-made slips. The settings are then frozen in a commit with the SHA-256 of the
   configuration, and only after that is the authored test opened.
2. **One read.** The recorded run reads the authored test once (`test_reads.json`, as
   `distil/students/test_reads.json`). A person's own run reads it through its own record
   once; a second read needs a written reason kept beside it.
3. **The lab-wide count.** Each read records one look per scored case in the evaluation
   lesson's `LookLedger`. A case's identity is `key({"question": "correct: " + query})`
   **(call)**: the prefix keeps a correction case apart from the same words in another task,
   and the ledger's own folding of capitals and spaces applies. The page shows "The authored
   test has been looked at {n} times in this lab". Deleting a run keeps the count; only the
   data reset clears it (`looks.py`).
4. **Paired, with intervals.** Every arm is compared with the rule on the same cases:
   Bonett and Price's interval for the paired difference and McNemar's exact test
   (`evaluation/stats.py` `paired`), with `paired_bootstrap` over words beside it as a picture.
   Every rate is shown as "k of n" with its interval (`PassRate`).
5. **What counts as a real improvement, written now, before any run** **(call)**: an arm is
   "better than the rule" only if, on the one read over the 260 slip cases, `stats.paired`
   gives the verdict that the arm is right more often (its interval excludes zero and its
   exact p is below 0.05) **for every one of the three GPT seeds** (once for the counted
   model, which has no seed), and the same arm was ahead of the rule on the development
   cases. Anything else is "not shown to be better", including a higher rate whose interval
   crosses zero, and `paired`'s "edge" verdict. "Worse" is the mirror rule. The clean and
   nonsense parts are reported beside it: an arm that offers a change to more clean queries
   than the rule is said to, whatever its slip score. The page's conclusion is made from these
   verdicts by fixed sentences, never written by hand.
6. **Seeds.** Three seeds of one setting; the page names the median seed and gives the range.
   A spread across seeds wider than the interval over cases is said in words: an interval
   over cases says nothing about another training run (the evaluation lesson's point).
7. **What the page shows of a test read.** Counts by kind and by part, the paired table, and
   the confusion of "offered the right word, another word, nothing". It does not list which
   test query an arm got right, so the page cannot be used to tune on the test. The
   development cases are shown in full, word by word.

## The teaching sequence (`/narrow`, "A narrow model for a search box")

One page under **Build with models**, sections in order, the step in the address. Each
section has loading, empty and error states, works by keyboard, scrolls its tables in their
own box at 390 px and uses the design tokens only. The worked example "change car vattery" is
carried through every section.

1. **The job, in Outpost's search box.** *Does:* reads. *Sees:* who types and why (a person in
   a hurry, "how to purify water"), the flow of Outpost's search route as this repository
   records it (typed text → words → a word in no passage? → "Did you mean" by rule → results),
   labelled "Outpost at `e72ea925`, as recorded in this repository; not run by the lab", and
   the rule's steps in a table. *Measures:* nothing. *Idea:* a narrow job has one input and one
   checkable answer, and a rule already does this one.
2. **What the lab already measured on a narrow job.** *Sees:* the topic table (175, 126, 93,
   61 to 74 of 210, with intervals) from `distilRecorded.json`, and the sums (200 of 200) from
   `steps_recorded.json`, side by side, with the one measured difference for each (28% unseen
   words; code-made targets in any number). *Idea:* a small model can learn a narrow job when
   the examples cover what the test asks and fail when they do not; which one correction is,
   this page measures.
3. **Build the examples.** *Does:* chooses the word list (the sample, or a dataset of their
   own) and the split. *Measures:* distinct words, words in 2 or more passages, the split's
   counts, slips by kind, lines per task. *Sees:* the first rows (word, kind, slip, training
   line) and a table of kinds with counts; what stays fixed (test words, seed) and what they may
   change. *Idea:* the inputs and targets are made by code, so every answer is exact, and the
   test words never appear in training.
4. **The baselines, with no training.** *Does:* presses Score on development. *Measures:* the
   rule and the counted model on the development slips. *Sees:* rates with intervals; the
   per-word table (slip, meant, rule's offer, counted model's offer); the rule's distance table
   for one pair one disclosure away. *Idea:* measure the cheapest thing first; this is the bar.
5. **Train the student.** *Does:* Start, Stop. *Measures:* loss on every 250 updates and the
   development rate for both answer modes, three seeds, the time each took and the machine's
   load. *Sees:* the curve with the rule's development rate as a line across it. *Idea:* a
   falling loss is not a better corrector; the development rate against the rule is.
6. **Score it once.** *Does:* presses Score once, after reading what a read means. *Measures:*
   every arm on the authored test; the look count before and after. *Sees:* the paired table
   (each arm against the rule, interval, verdict by the rule in "The evaluation discipline");
   counts by kind; clean and nonsense queries offered nothing; the real-word part as what no
   arm sees; the five real slips with each arm's offer, unscored. *Idea:* one read of a set
   nothing was chosen on is the only number that says how it would do on new typing like this.
7. **What it costs and what it would take.** *Measures:* parameters and bytes of each arm, time
   per answer (median and range, batch of 1, threads and load recorded). *Sees:* those beside
   Outpost's 140 ms and MiniLM's 22,972,370 bytes (facts about Outpost, labelled as such); the
   Tune lab route's recorded costs; what Outpost would need to use any of it (a second model
   slot, a manifest field for a model that writes text, a word list kept in step with the
   library, the household rule), each "not in Outpost" (as recorded on 25 December). Ends with
   the boundary sentence: "This lesson measures a model in the lab. Nothing here is in
   Outpost, and nothing here sends a model to it."
8. **Read it.** The raw training lines; the model's probabilities for each character of one
   answer; the beam's kept words with their summed log-probabilities; `narrow/rule.py` and
   `narrow/train.py` excerpts; Terminal commands that run the same scoring offline.

### One worked example, end to end

| Step | Input | Operation and why | Output | Next |
| --- | --- | --- | --- | --- |
| Source | "battery" in `sample.txt`, in 2 of the 82 non-empty lines (counted 28 December) | One of the 430 offerable words; pinned to the test words by the example, so no model sees it | A test word | The authored test |
| Slip | "change car vattery" (authored, tag "wrong first key") | Written by hand before training | One test case | Trigger |
| Trigger | "vattery" | In no passage, so every arm is asked | A word to correct | Each arm |
| Rule | "vattery" against the 430 words | Damerau–Levenshtein within 2; "battery" at 1 (on 25 December "matters" was the only other within 2 in the sample) | "battery" | Score |
| Counted model | The rule's candidates | Ranked by the three-gram model's probability of the word | Its first word | Score |
| GPT, held | `vattery>` | One character at a time, only letters that keep a list word possible, 3 kept | Its first word and two more | Score |
| GPT, free | `vattery>` | Greedy until `.` | Any string; "not a word" counted | Score |
| Score | Each arm's corrected query | Equal to "change car battery"? | Right or wrong, by code | The counts; no per-case row on the page |

Every "output" cell is filled from the run; the design does not predict the model's answer.
On the development words the same table is shown with real rows.

## Every figure, and how it is measured or derived

| Figure | How | Too few values |
| --- | --- | --- |
| Distinct words, words in ≥2 passages | `narrow/words.py`: lower-case, `NFKD` with marks dropped, letters a to z only, 3 letters or more; a passage is a non-empty line of the sample, or a passage of a dataset | — |
| Slips by kind | Counted from the generated lines | — |
| Rate (right of n) | Code: corrected query equals the intended query; for clean and nonsense items, nothing offered | `PassRate` shows k of n from n = 1 with the interval, as the evaluation lesson's rule says |
| Interval | Wilson for a rate; bootstrap over words (2,000 resamples, seed 0) for the clustered headline | As `PassRate` |
| Paired difference | `stats.paired` on the same cases; Bonett–Price interval, McNemar's exact p | Shown with the counts of disagreements |
| Correct at 1, at 3 (completion) | The word is first, or among the first three | — |
| Letters saved | Word length minus the fewest letters typed before the word is first; mean and range | — |
| Not a word (free GPT) | Its answer is in no word list | — |
| Loss | Mean cross-entropy over answer characters of one batch, every 250 updates | — |
| Parameters, bytes | `GPT.parameter_count()`; × 4 for 32-bit floats; the counted model's numbers stored | — |
| Time per answer | Batch of 1, each development case once after 5 warm-up answers, `time.perf_counter`, the server's own thread count recorded (`torch.get_num_threads()`), load average before and after (the distillation lesson's convention) | Median and range of n |
| Look count | `LookLedger.counts` for the read's cases | Server's words if the ledger cannot be read |

Not on the page until measured: time on a Raspberry Pi or a phone; time inside Outpost's
worker; any speed ratio between arms run on different processors.

## Visualisation

- **Outpost's search route as a flow** (section 1): `ProcessFlow` in `plan` mode, nodes from
  this repository's recorded facts, a table twin; labelled as Outpost's, not the lab's.
- **The pipeline as a flow** (section 3): word list → split → slips → lines → train → score,
  each node with its measured count (`recorded` or `live` mode), a table twin.
- **Kinds of slip** (section 3): a keyboard drawing of neighbouring keys, marked "illustration";
  the kinds table carries the numbers.
- **Training curve** (section 5): `LineChart`, loss and development rate against updates, the
  rule's rate as a horizontal line; table twin.
- **Paired results** (section 6): `IntervalChart` of each arm minus the rule, zero marked;
  table twin with the counts.
- **One answer, step by step** (section 8): the characters of one held answer with the allowed
  letters and the three kept words at each step; a table, no animation.

## How it fits the architecture

### Server: new package `server/modellab/narrow/`

| Module | Does |
| --- | --- |
| `words.py` | Word lists with passage counts from the sample or a ready dataset; `NFKD`, marks dropped |
| `slips.py` | Slips by kind, fixed seed; the UK QWERTY neighbour table |
| `examples.py` | The split by word, both split kinds, training lines for tasks A and B, the protect step through `distil/funnel.py` |
| `rule.py` | Outpost's correction rule and the prefix index, written again; the docstring names the file, function and revision they follow (as recorded on 25 December) and says they were not re-read |
| `counted.py` | The three-gram arm on `ngram/core.py` |
| `train.py`, `answer.py` | The GPT trainer (loss on answer characters) and free and held decoding |
| `evaluate.py` | Every arm on development, the authored test (once), completion cases; scores through `evaluation/stats.py`; looks through `LookLedger` |
| `authored_test.json` | The authored test, committed in phase 1 |
| `jobs.py`, `store.py`, `routes.py`, `deletion_kind.py` | One run at a time in a thread with its own lock; records; routes; deletion |

**Routes:** `GET /api/narrow` (word lists, splits, runs, the recorded run); `POST
/api/narrow/runs` (settings; 202); `GET /api/narrow/runs/{id}`; `POST
/api/narrow/runs/{id}/stop`; `POST /api/narrow/runs/{id}/score` (`{"part": "dev"}` or
`{"part": "test", "reason"?}`; the second test read needs a reason); `POST
/api/narrow/runs/{id}/answer` (one typed word, at most 32 characters, development use only,
read only). Events on `/api/events`.

**Stored formats** under `<data>/narrow/runs/<id>/`: `settings.json` (with the word list's and
split's SHA-256), `curve.json`, `weights-seed-<n>.pt` (Tiny is 428,032 bytes as 32-bit
numbers, worked out; at most 4 MB each, refused above), `dev.json` (every development
prediction), `test_reads.json`, `test.json` (counts only). Limits **(call; each measured in
phase 2 before it is fixed)**: a word list of at most 20,000 distinct words; at most 8,000
updates; at most 3 seeds; at most 20 runs kept; a time limit per seed set from phase 2's
measured time with the load beside it.

**The model slot.** Like the distillation students, a run does not take the lab's model slot
(`training/auxiliary.py`, for jobs with a native child process); it keeps its own lock and
refuses a second narrow run. A Train run alongside is recorded in the run's conditions, not
refused. `training/worker.py` and `training/auxiliary.py` (locked) are not called.

**Stop and restart.** Stop takes effect between updates; the stopped seed is kept as stopped
with its curve and is not resumed (the distillation lesson's decision 13). A run in progress
when the server stops is marked "ended by a restart" when it starts again.

**Deletion and Storage.** A deletion kind `narrow-run` through the shared preview, a Storage
row under Other saved records, `narrow` added to `reset_data.py`'s collections. The look count
is the evaluation lesson's and is kept, as there.

**Fresh clone on Linux.** Everything in phases 1 to 4 runs on the CPU with the sample: no
Ollama, no Outpost checkout, no download. Tests that need Ollama (phase 5) skip with a stated
reason through `server/tests/prerequisites.py`.

### Web: `web/src/features/narrow/`

One screen and its eight sections; `narrowFixture.json` made by the server's code
(`MODELLAB_WRITE_NARROW_FIXTURE=1`) with a drift test `server/tests/test_narrow_fixture.py`;
`narrowRecorded.json` reduced from the committed record; a controls registry file
`web/src/content/controls/registry/narrow.json`; a Map card; the guide
`docs/concepts/narrow-models.md`. Glossary entries: **Narrow model**, **Edit distance
(Damerau–Levenshtein)**, **Prefix index**, **Beam (beam search)**, **Real-word error**,
**Correct at k**; linked, not added: Baseline, Constrained decoding, N-gram model, Word
counter (naive Bayes), Held-out cases.

### States

Loading; empty (no run yet: the recorded run is shown; no dataset for a word list of one's
own; development scored but test not read); error (training failed; the look ledger cannot be
read, in the server's words; the authored test's SHA-256 is not the committed one, so scoring
is refused); offline is the normal case (nothing connects out).

## Costs on this Mac, from recorded measurements

| Item | Figure | Source |
| --- | --- | --- |
| Tiny GPT training | 66 to 81 s for 4,000 updates, 8 threads, other work running | `docs/concepts/thinking-models.md` |
| Small GPT training (for comparison) | 859 to 878 s for 1,000 updates, 4 threads, load average 64 to 72 on 12 cores | `distil/students/final.json` |
| Estimate for this lesson's default | 3 seeds × 2 splits of Tiny at 4,000 updates: about 7 to 8 minutes at the worked-steps rate (worked out from the line above; **not measured** for this task) | — |
| Tiny weights | 428,032 bytes per seed (107,008 parameters × 4) | distillation design |
| Run record on disk | Under 2 MB per seed with weights; the sample's lines under 1 MB (estimates, to be measured in phase 2) | — |
| Counted model | The word counter kept 1,389 numbers and answered in 0.11 ms median; the three-gram model's size is measured in phase 1 | `final.json` |
| Optional prompted reference | `qwen3:1.7b`: 1,451,533,270 bytes in memory (`/api/ps` after the check), 215 ms median per short reply; `qwen3:0.6b`: 0.52 GB listed by Ollama | `final.json`; evaluation design |
| Tune lab route (not built here) | 42.6 s for 12 updates of own examples; merge up to 5.3 GB of memory, 23 to 32 s; two F16 GGUF files of 1,198,182,240 bytes each | `docs/CURRENT-STATE.md` |
| Free disk on this Mac | 33 GiB free of 460 GiB (`df -h`, 28 December 2026) | measured for this draft |

Measurements on this Mac are taken with other agents working. Every time on the page has the
load average and the thread count beside it, and the page says another computer, or this one
when quiet, will give other times.

## The boundary: what is not in scope without the owner

The design stops at the lab's boundary. None of the following is built, planned in a phase,
or done by the lab without the owner's explicit approval, and none is implied by anything on
the page:

- **Anything that touches the Outpost repository**: reading its checkout for this lesson
  (decision 5), writing to it, opening tickets or notes in its tracker.
- **Exporting a model for Outpost**: an ONNX file, a manifest in Outpost's style, a check in
  `onnxruntime-web`. Described below as a later phase only.
- **Adopting one in Outpost**: changing its search, adding a model slot, or saying Outpost
  uses, will use or should use a model.
- **Using the teacher's outputs outside the lab** (the distillation lesson's licence note,
  28 December 2026: the local licence text is Apache 2.0 with no term on outputs; outside
  terms unread).

**A later phase, owner-approved, only if earned.** If, and only if, the one read shows an arm
better than the rule by the rule written above, the owner may approve an export phase: the
trained Tiny GPT written to ONNX in the existing pinned export environment
(`examples/embeddings/minilm/`, `onnx` 1.23.2, `onnxruntime` 1.31.1; whether it holds the
PyTorch a GPT export needs was not checked), and a check beside
`runtime/embeddings/worker-compare.mjs` that the same inputs give the same three words in
`onnxruntime-web` 1.31.1 under Node, offline. Its page sentence: "This checks the file runs
in the runtime Outpost uses. Outpost has no code that loads it." If no arm is better, section
7 says what Outpost would need and that the lab has no reason to export.

## Deliberately left out, and why

- **Whole-query completion** (the next word after a finished word): no exact target by code
  and too little query-like text (the first draft counted about 313 questions in Outpost's
  sets); the distillation set's raw query lines are the one possible source, and they are the
  teacher's writing.
- **Real-word errors with context** ("compose" for "compass"): no arm here can see them; they
  are shown as the blind spot, not trained for.
- **The follow-up routing job**: no data in this repository and its rule only linked.
- **Re-running the topic task** or reading its test again.
- **A tuned Qwen3-0.6B arm** (decision 7) and **a teacher writing slips** (a code-made slip
  has an exact target; a teacher's guess would make it worse: the distillation design's
  decision 16).
- **Wikipedia and other ZIM text** as words (share-alike; the first draft's decision 6
  stands).
- **A GPU.** Tiny trains on the CPU in minutes.

## Risks and what a reviewer should press on

- **Made-up slips flatter the model.** It learns the slip generator. The authored test is
  hand-made, but by an agent that knows the generator's kinds. Press on: are the authored
  slips more varied than the generator's?
- **The test is small and clustered.** 130 words, two cases each, and `paired` treats the
  260 cases as independent, so its verdict can be a little surer than the words allow. Press
  on: is the bootstrap over words shown beside every verdict, should the verdict instead
  need both to exclude zero (the owner may overrule decision 4), and is every per-kind gap
  inside its interval called "cannot tell"?
- **The rewrite of Outpost's rule drifts or is wrong.** It is written from the 25 December
  record, not from Outpost's code now, and it cannot be checked against Outpost's own outputs
  without reading the Outpost checkout (decision 5). Press on: every rule case this
  repository records is a test; the page says "Outpost's rule as recorded on 25 December".
- **Unfair candidate lists.** All arms must choose from the same 430 offerable words and the
  same trigger. Press on: a test that the held GPT and the counted model never offer a word
  the rule could not.
- **The known-words split leaks.** Press on: the protect step's removals and the ten closest
  kept slips are on the page, as in `/distil`.
- **Tuning on the test by the back door.** A person who reads the test, changes a setting and
  reads again. The look count and the reason field are the defence; the page never lists which
  test case was right.
- **Saying more than was shown.** "Better than the rule here" must never read as "better for
  Outpost", and a proposed use is not adoption. Press on every sentence of section 7.
- **A busy machine.** Load averages of 52 to 72 were recorded in the distillation runs. Times
  are shown with their load; no time is a benchmark.

## Phases (each one builder and one reviewer)

1. **Server core, no model, no screen.** `words.py`, `slips.py`, `examples.py`, `rule.py`,
   `counted.py`, the prefix index; the split committed with its SHA-256; `authored_test.json`
   written and committed, every item checked by the reviewer; scoring through
   `evaluation/stats.py`, the bootstrap given one entry per word. Development
   figures for the rule and the counted model recorded in the ledger. *Tests prove:* every
   rule case this repository records passes ("vattery" → "battery"; "water", "zzqx flurble",
   "filter water with sand" offer nothing; the 4-letter limit of 1 edit); slips by kind on
   fixed words; no test word in any training line under the new-words split; the protect
   step on planted copies; scores by hand on a 20-word authored list.
2. **The GPT arm, routes and records.** `train.py`, `answer.py`, `jobs.py`, `store.py`,
   routes, deletion, Storage, reset, limits; development scores for three seeds and both
   splits. One measured run on the owner's Mac (real CPU time, no Ollama) that sets the time
   limit and the update count on development only, then the settings frozen in a commit.
   *Tests prove:* held decoding never returns a word outside the list; a 100-update run on
   the sample completes with a whole record (shapes and record, not scores); Stop between
   updates; restart marks a run ended; every route's states; refused limits.
3. **The one read and the recorded run.** The authored test read once by the frozen settings
   on the owner's Mac, preferably quiet; the record committed under
   `server/tests/fixtures/narrow/` (no Outpost text in it); the looks recorded;
   `narrowRecorded.json` reduced from it with a drift test. *Tests prove:* the record's
   figures recompute from its predictions; `test_reads.json` holds one read; the look count
   rose by one per case.
4. **The screen.** Sections 1 to 8 with flows, charts and table twins; glossary entries;
   controls registry; Map card; an end-to-end spec on a temporary lab at 1440 and 390 px, both
   themes, `MODELLAB_E2E_PORT` set. *Tests prove:* every state of every section; keyboard
   order; no page scroll at 390 px; the conclusion sentences follow the paired verdicts.
5. **Optional reference arms and completion.** The prompted `qwen3:0.6b` and `qwen3:1.7b`
   correction arm (127.0.0.1 only, from a press, timed against 140 ms), and task B's scores on
   the page. Needs the real local Ollama; tests use the scripted fake and skip the real one
   with a reason. This arm's cases are the development cases plus one more read of the test,
   counted by the ledger and said on the page **(call)**.
6. **Guide and learner-journey review.** `docs/concepts/narrow-models.md`, every figure
   checked against the record by a test (as `test_distil_guide.py`), a learner-journey review
   on the real run, README and `docs/CURRENT-STATE.md` updated.

Later, each owner-approved and with its own design: the export phase above; a word list from
the person's own Outpost library as the default; Outpost's own search sets read from the
checkout; the owner's own typing as a second test with its own read count.

## Decisions taken, for the owner to overrule

Most consequential first. Each can be answered in a line.

1. **Build a lesson whose honest result may be "the rule wins", not a path to put a model in
   Outpost?** Recommended: **yes**, through phase 4 whatever phase 3 shows, because the
   distillation lesson's negative result is what made it worth reading, and the comparison is
   the lesson.
2. **Export anything for Outpost?** Recommended: **no, not in this build**; a later phase
   only with your approval, and only proposed if an arm beats the rule by the rule written
   above.
3. **Correction as the main task, completion second, topics shown not re-run?** Recommended:
   **yes**: only correction and completion have exact targets by code, and the topic test must
   stay read once.
4. **What counts as better**: `paired`'s verdict on the one read, on every GPT seed, and
   ahead on development. Recommended: **keep it**, written before any run so no result can
   move it.
5. **Read Outpost's checkout at run time** (its search sets, the owner's typing)?
   Recommended: **no** in the first release; this repository's five recorded real slips are
   shown unscored. It touches the Outpost repository, and `owner-29-nov.json` is never to be
   tuned against.
6. **Both splits (new words as the headline, known words beside it)?** Recommended: **yes**,
   so the model gets its fairest case and the page can say which it won, if either.
7. **A tuned Qwen3-0.6B arm through the Tune lab?** Recommended: **no**: a locked lesson off
   by default, a download, 1,198,182,240 bytes per F16 file, for a job with a 140 ms wait.
8. **A prompted local Ollama model as a reference arm?** Recommended: **yes, optional, phase
   5**, as a ceiling and a timing against 140 ms, with its one extra test read counted.
9. **Who writes the authored test?** Recommended: **the phase 1 builder, checked by a second
   agent, committed before training**, said plainly on the page; your own typing welcomed
   later as a second test.
10. **Look identity `"correct: " + query` in the lab-wide ledger?** Recommended: **yes**, so
    the count is lab-wide but a correction case is not confused with another task's text.
11. **Default word list: the sample (430 offerable words)?** Recommended: **yes**, with a
    dataset of one's own library offered and kept private; the sample runs on every machine.
12. **Tiny, 4,000 updates, three seeds, beam 3, loss on the answer only?** Recommended:
    **yes, re-set on development in phase 2**.
13. **Write anything in Outpost's tracker?** Recommended: **no**; that is your call in
    Outpost's own repository.

## What could not be established

- Every Outpost fact: taken from this repository's 25 December record, not re-read.
- Whether the GPT arm beats, ties or loses to the rule on correction: no run was made.
- Any time on a Raspberry Pi, a phone or inside Outpost's worker.
- The time of this lesson's own training and answers (estimated from the worked-steps record
  only).
- Whether the pinned export environment holds the PyTorch a GPT export needs.
- Terms of use of Qwen3's outputs published outside the local licence text.
