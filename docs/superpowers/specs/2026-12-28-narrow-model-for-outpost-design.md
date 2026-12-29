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
case: the Tiny GPT learnt sums of two two-digit numbers ("24+72") from code-made worked steps
and got 200 of 200 held-back problems right in all three seeds
([`docs/concepts/thinking-models.md`](../../concepts/thinking-models.md),
`server/modellab/thinking/steps_recorded.json`).

So a design that assumes a small neural model will serve Outpost has the lab's own evidence
against it on the one search-box task measured. What the evidence does **not** settle is
correction of one word, where the training targets can be made exactly by code in any number
(like the sums) and the model has to copy letters, not know words (unlike the topics). A test
of people's own typing cannot be made that way; what this lesson's test does and does not show
is said under "What this test shows, and what it does not". That is an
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
| Counting models | `server/modellab/ngram/` (character and word n-grams, `evaluation.py`) | A character three-gram model is the **counted arm** for completion. For correction the counted arm is a noisy-channel count in `narrow/counted.py` (below), which `ngram/` does not provide (design review, 28 December 2026) |
| Intervals and paired tests | `server/modellab/evaluation/stats.py` (`wilson`, `paired`, `bonett_price`, `mcnemar_exact`, `bootstrap_rate`, `cases_needed`, `paired_power`), `web/src/components/PassRate.tsx`, `IntervalChart.tsx` | **Reused** for every figure with a denominator |
| The lab-wide count of looks at held-out cases | `server/modellab/evaluation/looks.py` (`LookLedger`, `key`, `<data>/evaluation/looks.json`) | **Reused**: each read of this lesson's test records one look per case (identity below) |
| Test-set protection | `distil/funnel.py` (exact and near-duplicate checks with a protected set) | Its record format (`Removals`, closest kept pairs) reused for the known-words split; its three-gram thresholds are not, since they were set on whole queries (see "The word list and the splits"; design review, 28 December 2026) |
| Outpost's question reader | `server/modellab/outpost_chat/outpost_eval.py` `read_questions` (reads the checkout read-only, `MODELLAB_OUTPOST_CHECKOUT`) | **Not used** in the first release (decision 3). Outpost's search sets are another file in the same checkout |
| A person's own Outpost library as a dataset | `server/modellab/datasets/outpost.py` (reads an Outpost data directory read-only), `datasets/outpost_mcp.py` | Optional word list, private, from a dataset the person already made (decision 12) |
| Retrieval over Outpost's own route, measured | `docs/embedding-training.md` "Compare retrieval on fixed development questions" (the pinned Outpost route through `runtime/embeddings/hybrid-eval.mjs`) | Cited as the evidence for "retrieval, not a model" |
| A tuned local chat model | Train → Fine-tune (chat tuning of Qwen3-0.6B, `tuning/`, `examples/standard_tools/chat_tuning/`, locked under `runtime/chat_tuning*`), own examples (`MODELLAB_QWEN_PREPARATION=1`, off by default), export to Ollama | Evidence for the costs of that arm; **not an arm** (decision 10) |
| The built-in sample | `server/modellab/datasets/sample.txt` ("Being ready", 19,779 characters, 82 non-empty lines, MIT, written for this repository) | **The default word list**, on every machine including a fresh Linux clone |
| Flow diagrams | `web/src/components/processFlow/` (`ProcessFlow`, `ProcessFlowTable`), used by `/distil` | Reused for the search-route and pipeline figures |
| Tables, states, terms | `TableScroll`, `StateViews`, `GlossaryTerm`/`GlossedText`, `ControlHelp`, `ConfirmDeletion`, `LineChart`, `BarList` | Reused |

**What the lab lacks** and this lesson builds: an edit-distance rule and a prefix index; slips
made by code by kind; a word-level split that keeps test words out of training; decoding held
to a word list; a correction score with "offered nothing when it should"; one screen that
sets the cheapest arms beside a trained one on the same cases.

**Words counted for this draft** (28 December 2026, a letters-only split, lower-cased, of
`sample.txt`; every figure here recounted in design review the same day and the same): 3,666 words, 1,078 distinct, 1,056 of 3 letters or more; of those, **430 are
in at least 2 of the 82 non-empty lines and 626 in exactly one**. The rule offers only a word
held by at least 2 passages, so with lines as passages it can offer at most 430 words. That
small list sets the size of the test (below).

## What the lab has measured that bears on each approach

Every figure here is recorded in this repository; none is new. Each was checked against the
file named in design review, 28 December 2026; the three GPT-minus-rule differences are worked
out from the counts (61, 66 and 74 against 93, of 210), since `final.json`'s
`comparisons.gpt_hard_minus_rule` is empty and the guide states them.

| Measurement | Figure | Source |
| --- | --- | --- |
| Topic task, authored test of 210, one read | Teacher 175; word counter 126 (hard), 127 (soft); keyword rule 93; GPT student (Small, 1,000 updates, dropout 0.2) 61, 66, 74; untrained 32 | `distil/students/final.json`; `docs/concepts/distillation.md` |
| Same, paired | GPT minus rule −0.152, −0.129, −0.090; word counter minus rule +0.157; teacher minus rule +0.390; soft minus hard (seed 0) +0.038, interval −0.016 to 0.091 | same |
| Why the GPT fell short there (one measured difference) | 28% of test-query words unseen in training against 4.6% for the teacher's held-back lines | `docs/concepts/distillation.md` |
| Tiny GPT on code-made targets | Worked steps: 200, 200, 200 of 200 sums; answer only: 146, 196, 194 | `thinking/steps_recorded.json` |
| Retrieval on Outpost's pinned route | Tuned MiniLM against shipped: known-gain nDCG@5 0.879 → 0.912 over 129 eligible queries, 12 wins, 115 ties, 2 losses; development measurement on fixture texts | `docs/embedding-training.md` |
| A prompted `qwen3:1.7b`'s time per short reply (2,031,739,904 parameters by Ollama's count, `final.json` `teacher_before`) | `qwen3:1.7b` labelling one query: median 215 ms reported by Ollama on its GPU runner, 284 ms on the lab's clock (210 queries, busy machine) | `distil/students/final.json` `trade` |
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
| **A counted model** | For correction, the classic counted corrector (a "noisy channel"): each of the rule's candidates within 2 edits is scored by log P(word) + log P(slip given word), where P(word) is the word's passage count over all passages (add one), and P(slip given word) multiplies, for the fewest edits that turn the word into the slip, each edit's share counted from the training slips (dropped letter by letter, doubled letter, swapped pair, replaced letter by pair of letters; add one). For completion, a character three-gram model (`ngram/`) on the training words ranks the words a prefix starts. **(design review, 28 December 2026:** the draft ranked correction candidates by a three-gram's probability of the word alone, which never looks at the slip and is weaker than the rule's own "commoner first"; a counted arm that a reader could call a straw man would make any GPT win meaningless) | The word counter beat the rule on topics by +0.157 and beat the GPT student on every seed | Likely to tie the rule on correction and may win where two candidates are equally near; it learns the slip generator's habits, so its edge on code-made slips may not hold on authored ones | **Arm 2** |
| **A small GPT from scratch** | Tiny, trained on code-made `slip>word.` lines, answered free (greedy) and held to the word list (a beam of 3) | Failed against a rule on topics (61 to 74 of 210, few word-level examples, many unseen words); succeeded on sums (200 of 200, code-made targets in any number) | Unknown. Free, it can spell a word no passage holds; held to the list, it is a ranker over the rule's own candidates | **Arm 3**, two answer modes, three seeds |
| **A tuned local chat model (Tune lab)** | A LoRA adapter on Qwen3-0.6B from own examples, exported to Ollama | Chat recipe: 12 updates on 4 authored rows; own examples only in a practice lab switched on by `MODELLAB_QWEN_PREPARATION=1`; merge up to 5.3 GB of memory; F16 GGUF 1,198,182,240 bytes (`docs/CURRENT-STATE.md`, measured 6 December); Qwen3-0.6B files are a download not on every machine | Too large and slow for a keystroke job: the F16 file alone is 52 times Outpost's MiniLM file (worked out from the two byte counts, the MiniLM one as recorded on 25 December); even Ollama's 4-bit `qwen3:0.6b` model file, 522,640,096 bytes (its layer in the local manifest, read in design review, 28 December 2026), is 23 times; a prompted `qwen3:1.7b` already took 215 ms | **Not an arm** (decision 10); its costs are shown in section 7 as what this route would take |
| **A prompted local chat model** | `qwen3:0.6b` or `qwen3:1.7b` in Ollama, asked to correct the query, scored by exact match | `qwen3:1.7b` was right on 175 of 210 topics, the best arm there, and took 215 ms median | Probably good at correction, and over the 140 ms wait on this Mac | **Optional reference** (phase 5, decision 9): a ceiling, not a candidate |
| **Retrieval instead of a model** | For correction the rule **is** retrieval: a lookup of the nearest words in the library's list. For questions, Outpost's keyword search and optional MiniLM search | Tuned MiniLM on Outpost's pinned route: nDCG@5 0.879 → 0.912, 12 wins, 2 losses (a development measurement) | A narrow model does not replace retrieval for answering; for correction, "retrieval" and "the rule" are the same arm | Said in section 1; no separate arm |

## The tasks, the examples and the splits

### Task A, correction of one word (the main task)

The trigger is shared by every arm, so the arms differ only in what they propose: a word of
the typed query that is in no passage, or in fewer than 2, is a candidate for correction (the
rule's own trigger, as recorded on 25 December). For it each arm proposes one word from the
word list, or nothing. A query is right when the corrected query equals the intended one;
a clean query is right when nothing is offered.

**What every arm is given, and what "nothing" is** (design review, 28 December 2026):

- **The library is known to every arm at answer time**, as in Outpost: the whole word list
  with each word's passage count, test words included (the rule could not offer a test word
  otherwise). What the test words are kept out of is the GPT's and the counted model's
  *training lines* (slip and answer pairs), not the list.
- **Words shorter than 3 letters never trigger** (the list holds words of 3 letters or more;
  how Outpost treats them is not recorded here, so this is the lab's choice, said on the
  page). Splitting is `narrow/words.py`'s, so "9x7y5z" is the words "x", "y", "z" and
  triggers nothing.
- **The offer is from the 430 offerable words** for every arm. The rule and the counted model
  look only within its distance limit; the held GPT may offer any of the 430, further away
  included, and the page counts how many of its right answers lay beyond the rule's limit.
- **The GPT can offer nothing.** Its training lines include code-made strings with no
  offerable word within 3 edits, answered with nothing (`zqxv>.`), as many as one kind of
  slip has; held, the empty answer is one of the beam's choices; free, it writes `.` at once.
  Without this the GPT would offer a word for every nonsense string by construction.

**Format** (one line per example, the distillation alphabet): `vattery>battery.` The model
is given `vattery>` and writes until `.`. The loss is counted on the answer characters and
the `.` only (`narrow/train.py`, as `distil/train.py` counts only its answer position)
**(call)**. A word longer than 30 letters is not used (the line must fit Tiny's 64 positions).

**Slips made by code** (`narrow/slips.py`, fixed seed), each kind named on the page: one letter
dropped; one doubled; two side by side swapped; one replaced by a neighbouring key on a UK
QWERTY keyboard; the first letter replaced by a neighbouring key (Outpost's "vattery" case);
one replaced by any letter; two slips of the above. For each training word, one slip of each
kind. This is an assumption about how people slip, not a measurement, and the page says so in
those words. A slip that comes out as an offerable word (the trigger would not fire), or as
the same string as another kind's slip of that word, is dropped and counted by kind
(design review, 28 December 2026). Development cases are the same kinds of slip of the 65
development words, made with a seed of their own.

### Task B, completion of the last word (second, smaller)

`puri>purify.`: given the first 2 or more letters of a word, the word. Made by code from
every prefix of 2 letters up to one short of the word. Scored by correct at 1 and at 3, and
letters saved (how many letters must be typed before the word is the first answer).
Completion has no authored set: its cases are made by code from the test words, never from
training words. Settings are chosen on the development words' prefixes; the test words'
prefixes are scored only in the same one read as the authored test (phase 3), each counted
in the ledger as `"complete: " + prefix`, and phase 5 only shows that recorded result
(design review, 28 December 2026: the draft scored completion in phase 5, after the one
read, which would have been a second look at the test words).

### Task C, sort a query by topic (shown, not run)

The distillation lesson's recorded result, read from `distilRecorded.json`, with the link to
`/distil`. Its test split stays read once.

### The word list and the splits

Default: the sample's words (decision 12). Only the 430 words in at least 2 of the 82 lines
can be answers, since the rule can offer nothing else; the other 626 are training words only.
The 430 are split by word, fixed seed: **130 test words, 65 development words, 235 training
words** **(call)**, so no test word is in any training line in any form; a test checks it.
The split's word lists are committed in phase 1 with their SHA-256.

The 626 one-passage words include other forms of some test words ("batteries" is offerable,
in 5 lines; a form of a test word may be a training word): that is not a leak of the test word
itself, and the page counts the test words with another form in training.

**Two ways to split, both shown** (decision 8): **new words** (the headline): test words
never appear in training, as for a word a library gains after training. **Known words**: every
word appears in training as `word>word.` and with code-made slips (another seed), but no
training slip equals or nearly equals any authored test slip or any development slip. "Nearly"
is fixed here (design review, 28 December 2026): a training line is removed when its slip
equals an authored or development slip, or is one Damerau–Levenshtein edit from one, except
the line `word>word.` itself. The removals are counted and shown with the closest kept pairs,
in the format of the distillation protect step (`distil/funnel.py` `Removals`), but not with
its three-gram thresholds: those were measured on whole queries of three to eight words, and
on one word they remove the correct spelling as "near" some slips and miss others (computed
with `funnel.three_grams` and `jaccard` in review: "batery" against "battery" 0.625 and
"batttery" 0.875, over the 0.6 threshold; "battrey" 0.273 and "purifiy" against "purify"
0.444, under it). The rule is the same in both splits; the
counted model's edit counts and the GPT's training change. A model that wins only on known
words has learnt the list, not the job, and the page says which happened.

### The authored test (read once)

Written for this repository **before any arm is run on it and before any model is trained**,
and committed with its SHA-256; a test fails if it changes after a recorded run names it (the
distillation precedent). Each item is a short household query with one slip in one test word,
made by hand, tagged with its kind. It belongs to the sample's word list and split only: a run
on a word list of one's own has no authored test and scores development cases only, and the
page says so (design review, 28 December 2026).

**Who writes it** (decision 5): an agent that has **not** written `narrow/slips.py`, from a
brief that gives the test words, the kinds as names with one example each, and the rules
below, and nothing of the generator's code or seed; checked by a second agent. The builder of
phase 1 commits it. This keeps the slips from being the generator's output copied by hand,
which the risk below names.

| Part | Count | Scored |
| --- | --- | --- |
| One non-word slip in a test word, two per test word of two different kinds: each of the generator's seven kinds about 30 times (210), and 50 of kinds the generator does not make, tagged "outside the generator" (an extra letter that is not a double, such as "bastery" for "battery", one edit, which the generator never makes; a spelling by sound three or more edits away, such as "sizzers" for "scissors", four, which the rule cannot reach) | 260 (130 words × 2) | Yes: the headline, by query, intervals by word |
| Clean queries with one correctly spelt word held by only one line (the trigger fires on it; the rule may "correct" a right word) | 20 | Yes: right when nothing is offered |
| Clean queries with every word offerable (the trigger never fires, so every arm is right by construction) | 20 | No: shown as the check that the trigger is shared |
| A real word typed for another ("navigate with a compose") | 20 | No: shown as what no arm here can see, by construction (the trigger does not fire on an offerable word) |
| Nonsense strings | 30, the distillation lesson's own (`server/modellab/distil/outside.json`, kind "nonsense"); those that trigger nothing (every word under 3 letters, or offerable) are counted apart as right by construction | Yes: right when nothing is offered |

**Rules each item is checked against by code before it is committed** (design review, 28
December 2026): every other word of a slip query is offerable and spelt right, so exactly one
word triggers; the slipped word triggers (it is held by fewer than 2 lines); its intended word
is a test word; the slip's Damerau–Levenshtein distance from it is recorded, and the page
shows how many slips lie beyond the rule's limit (2 edits, or 1 for a word of 4 letters or
fewer) and how many have another offerable word as near as the intended one or nearer (a
case no arm can be sure of). Those two counts are the ceiling every arm shares, computed
before the read and committed with the test.

The page says: "These queries and slips were written by an AI agent on {date}, and checked
by a second agent. No person typed them into a search box." The five slips this repository
records from Outpost ("purifiy", "vattery", "warfarn" and "levothyroxin" from Outpost's own
tests, written by its developer; "compose" from the owner's typing) are shown after training
with each arm's offer, unscored, labelled with where they come from; "purify", "warfarin",
"levothyroxine" and "compass" are not in the sample (counted in review), so the page says each
arm offers nothing or another word, as measured.

### What this test shows, and what it does not

"Code can make the exact answer" holds for every **training and development** example: the
slip is made from a known word, so that word is the answer. It does not hold for a person's
real typing, where the intended word is known only to the person. So the lesson measures one
thing: **how well each arm recovers a word from slips of the kinds named, written by an agent,
in words the sample holds.** It does not show how any arm would do on people's typing: which
slips people make and how often was not measured (Outpost keeps no search log), the authored
slips are an agent's idea of them, and the 50 "outside the generator" cases are the only part
that tests anything the generator does not make. The page says this beside the headline, and
shows that part's rate apart. Real-word errors and words the library does not hold are outside
every arm here by construction; slips of three or more edits are outside the rule and the
counted model, and a GPT that gets some of them right has done something neither can.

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
the page reads such a gap as "cannot tell". Per-kind figures (about 30 cases each, 50 outside the generator) are
shown with their intervals and read as "cannot tell" unless the interval says otherwise.

## The evaluation discipline

Taken from the evaluation lesson and the distillation lesson's practice, so a result here
means what the same words mean on `/evaluation` and `/distil`.

1. **Development decides, test reports.** Every setting (updates, beam width, loss on the
   answer only, the counted model's smoothing) is chosen on the development words and their
   code-made slips. As the distillation lesson did, **at most four candidate settings are
   written down before any is run**, each trained at seeds 0, 1 and 2, and the one with the
   highest median development rate (held answers, new-words split) at the last update is
   chosen, a tie going to the earlier candidate; the seeds are not a setting (design review,
   28 December 2026). The settings are then frozen in a commit with the SHA-256 of the
   configuration, and only after that is the authored test opened.
2. **One read.** The recorded run reads the authored test once (`test_reads.json`, as
   `distil/students/test_reads.json`). A person's own run reads it through its own record
   once; a second read needs a written reason kept beside it.
3. **The lab-wide count.** Each read records one look per case it reads, scored or not (all
   350 authored items and every completion case), in the evaluation lesson's `LookLedger`,
   before any figure is shown, as `views.held_out` does. A case's identity is
   `key({"question": "correct: " + query})` (completion: `"complete: " + prefix`)
   **(call)**: the prefix keeps a correction case apart from the same words in another task,
   and the ledger's own folding of capitals and spaces applies. This departs on purpose from
   the evaluation lesson's rule that a case is its question alone (`looks.py`): the same words
   as a question in an evaluation set are another problem, and a person who copies these
   queries into an evaluation set starts at 0 there, a limit the page says. The page shows "The authored
   test has been looked at {n} times in this lab". Deleting a run keeps the count; only the
   data reset clears it (`looks.py`).
4. **Paired, with intervals.** Every arm is compared with the rule on the same cases:
   Bonett and Price's interval for the paired difference and McNemar's exact test
   (`evaluation/stats.py` `paired`), with `paired_bootstrap` over words beside it as a picture.
   Every rate is shown as "k of n" with its interval (`PassRate`).
5. **What counts as a real improvement, written now, before any run** **(call)**: there are
   exactly **two primary comparisons**, fixed now (design review, 28 December 2026: the draft
   left five GPT variants, each of which could have been "the arm", a forking path): **the
   counted model against the rule**, and **the GPT held to the list, new-words split, against
   the rule**. Free answers and the known-words split are reported beside them as secondary,
   with the same verdicts, and never make the conclusion sentence or the export condition. A
   primary arm is "better than the rule" only if, on the one read over the 260 slip cases,
   `stats.paired` gives the verdict `a-more` (its interval excludes zero and its exact p is
   below 0.05) **for each of seeds 0, 1 and 2** (once for the counted model, which has no
   seed), and on the development cases it was right more often than the rule at each of those
   seeds. The verdict is `paired`'s alone; `paired_bootstrap` over words is shown beside it
   and never changes it (the lab's convention), and the page says the 260 cases are 130 words
   twice, so the verdict is a little surer than the words allow. Anything else is "not shown to be better", including a higher rate whose interval
   crosses zero, and `paired`'s "edge" verdict. "Worse" is the mirror rule. The clean and
   nonsense parts are reported beside it: an arm that offers a change to more clean queries
   than the rule is said to, whatever its slip score. The page's conclusion is made from these
   verdicts by fixed sentences, never written by hand.
6. **Seeds.** Seeds 0, 1 and 2 of one setting, fixed now; the page names the median seed and gives the range.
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
   arm sees; the five recorded slips with each arm's offer, unscored. *Idea:* one read of a set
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
| Rule | "vattery" against the 430 words | Damerau–Levenshtein within 2; "battery" at 1 is the only offerable word within 2 ("matters", at 2, is in only one line, counted in review) | "battery" | Score |
| Counted model | The rule's candidates | Each scored by its passage count and the counted share of a "b" typed as "v" in the training slips | Its first word | Score |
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
| `examples.py` | The split by word, both split kinds, training lines for tasks A and B (and the "nothing" lines), the known-words protect step by edit distance, its record in `distil/funnel.py`'s format |
| `rule.py` | Outpost's correction rule and the prefix index, written again; the docstring names the file, function and revision they follow (as recorded on 25 December) and says they were not re-read |
| `counted.py` | The noisy-channel corrector (edit counts from the training slips, passage counts) and the three-gram completer on `ngram/core.py` |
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
**Correct at k**, **Noisy channel (spelling correction)**; linked, not added: Baseline, Constrained decoding, N-gram model, Word
counter (naive Bayes), Held-out cases.

### States

Loading; empty (no run yet: the recorded run is shown; no dataset for a word list of one's
own; development scored but test not read); error (training failed; the look ledger cannot be
read, in the server's words; the authored test's SHA-256 is not the committed one, so scoring
is refused); offline is the normal case (nothing connects out).

## Costs on this Mac, from recorded measurements

| Item | Figure | Source |
| --- | --- | --- |
| Tiny GPT training, sums | 66 to 81 s for 4,000 updates, 8 threads, other work running (the same shape: block 64, batch 32) | `docs/concepts/thinking-models.md`, `thinking/steps_recorded.json` |
| Tiny GPT training, distillation alphabet (this lesson's exact model) | 333 to 398 s for 2,000 updates and 77 to 89 s for 500, 4 threads, load average 54 to 57 on 12 cores, checks every 250 updates included | `distil/students/development.json` (candidates `tiny-2000`, `tiny-500`) |
| Small GPT training (for comparison) | 859 to 878 s for 1,000 updates, 4 threads, load average 64 to 72 on 12 cores | `distil/students/final.json` |
| Estimate for this lesson's default | 3 seeds × 2 splits of Tiny at 4,000 updates: **about 7 to 8 minutes** at the sums rate (6 × 66 to 81 s), **about 67 to 80 minutes** at the distillation rate (6 × 2 × 333 to 398 s), the busy machine's case; phase 2's choice among up to four candidates at three seeds adds up to twice that again. Worked out, **not measured** for this task (design review, 28 December 2026: the draft gave only the faster figure, from a run with twice the threads) | — |
| Memory of a Tiny run | Not recorded in this repository. Estimate: weights, gradients and AdamW's two moments are 4 × 428,032 bytes, under 2 MB, and a batch's activations a few MB; the server process around it is far larger. Phase 2 records the process's peak resident memory before and after | estimate |
| Tiny weights | 428,032 bytes per seed (107,008 parameters × 4) | distillation design |
| Run record on disk | Under 2 MB per seed with weights; the sample's lines under 1 MB (estimates, to be measured in phase 2) | — |
| Counted model | The word counter kept 1,389 numbers and answered in 0.11 ms median; the three-gram model's size is measured in phase 1 | `final.json` |
| Optional prompted reference | `qwen3:1.7b`: 1,451,533,270 bytes in memory (`/api/ps` after the check), 215 ms median per short reply; `qwen3:0.6b`: model file 522,640,096 bytes (local manifest, read in review; the evaluation design's "0.52 GB" from `/api/tags`), memory and time not recorded | `final.json`; evaluation design |
| Tune lab route (not built here) | 42.6 s for 12 updates of own examples; merge up to 5.3 GB of memory, 23 to 32 s; two F16 GGUF files of 1,198,182,240 bytes each | `docs/CURRENT-STATE.md` |
| Free disk on this Mac | 33 GiB free of 460 GiB (`df -h`, 28 December 2026, for this draft); 31 GiB at review the same evening | measured; other agents write to the same disk |

Measurements on this Mac are taken with other agents working. Every time on the page has the
load average and the thread count beside it, and the page says another computer, or this one
when quiet, will give other times.

## The boundary: what is not in scope without the owner

The design stops at the lab's boundary. None of the following is built, planned in a phase,
or done by the lab without the owner's explicit approval, and none is implied by anything on
the page:

- **Anything that touches the Outpost repository**: reading its checkout for this lesson
  (decision 3), writing to it, opening tickets or notes in its tracker.
- **Exporting a model for Outpost**: an ONNX file, a manifest in Outpost's style, a check in
  `onnxruntime-web`. Described below as a later phase only.
- **Adopting one in Outpost**: changing its search, adding a model slot, or saying Outpost
  uses, will use or should use a model.
- **Using the teacher's outputs outside the lab** (the distillation lesson's licence note,
  28 December 2026: the local licence text is Apache 2.0 with no term on outputs; outside
  terms unread).

**A later phase, owner-approved, only if earned.** If, and only if, the one read shows the held
GPT better than the rule by the rule written above, the owner may approve an export phase (a
counted model better than the rule would be a change to Outpost's rule, not a model to export,
and is for the owner to raise in Outpost; design review, 28 December 2026): the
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
- **A tuned Qwen3-0.6B arm** (decision 10) and **a teacher writing slips** (a code-made slip
  has an exact target; a teacher's guess would make it worse: the distillation design's
  decision 16).
- **Wikipedia and other ZIM text** as words (share-alike; the first draft's decision 6
  stands).
- **A GPU.** Tiny trains on the CPU in minutes.

## Risks and what a reviewer should press on

- **Made-up slips flatter the model.** It learns the slip generator. The authored test is
  hand-made, by an agent that has not written the generator but knows its kinds' names, and
  50 of its cases are kinds the generator never makes. Press on: are the authored slips more
  varied than the generator's, and is the "outside the generator" rate shown apart?
- **The test is small and clustered.** 130 words, two cases each, and `paired` treats the
  260 cases as independent, so its verdict can be a little surer than the words allow. Press
  on: is the bootstrap over words shown beside every verdict, and is every per-kind gap
  inside its interval called "cannot tell"? The verdict stays `paired`'s alone (decision 4);
  requiring the bootstrap too would let a picture choose a sentence.
- **The rewrite of Outpost's rule drifts or is wrong.** It is written from the 25 December
  record, not from Outpost's code now, and it cannot be checked against Outpost's own outputs
  without reading the Outpost checkout (decision 3). Press on: every rule case this
  repository records is a test; the page says "Outpost's rule as recorded on 25 December".
- **Unfair candidate lists.** All arms must choose from the same 430 offerable words and the
  same trigger. Press on: a test that no arm offers a word outside the 430, and that the
  counted model offers only words within the rule's limit (the held GPT may go further, and
  the page counts when it did).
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
   written by a second agent that has not written `slips.py` (from the brief in "The authored
   test") and committed with its ceiling counts, every item checked by the reviewer; scoring
   through `evaluation/stats.py`, the bootstrap given one entry per word. Development
   figures for the rule and the counted model given in the phase's report. *Tests prove:* every
   rule case this repository records passes ("vattery" → "battery"; "water", "zzqx flurble",
   "filter water with sand" offer nothing; the 4-letter limit of 1 edit); slips by kind on
   fixed words, and dropped slips counted; no test word in any training line under the
   new-words split; the known-words protect step on planted copies (an equal slip and a slip
   one edit away removed, `word>word.` kept); every authored item passes the code checks
   above; **no code path scores `authored_test.json` while no frozen configuration exists**
   (the test part is refused); scores by hand on a 20-word list written for the test, not the
   authored test (design review, 28 December 2026).
2. **The GPT arm, routes and records.** `train.py`, `answer.py`, `jobs.py`, `store.py`,
   routes, deletion, Storage, reset, limits; development scores for three seeds and both
   splits. The candidates (at most four) and the choosing rule written down first, then the
   measured runs on the owner's Mac (real CPU time, no Ollama; up to 12 seed runs, between
   about 15 minutes and 2.7 hours by the two recorded rates), which set the time limit and the
   update count on development only, with load, threads and peak memory recorded, then the
   settings frozen in a commit. *Tests prove:* held decoding never returns a word outside the
   list and can return nothing; a 100-update run on
   the sample completes with a whole record (shapes and record, not scores); Stop between
   updates; restart marks a run ended; every route's states; refused limits.
3. **The one read and the recorded run.** The authored test read once by the frozen settings
   on the owner's Mac, preferably quiet; the record committed under
   `server/tests/fixtures/narrow/` (no Outpost text in it); the looks recorded;
   `narrowRecorded.json` reduced from it with a drift test. The same read scores completion
   on the test words' prefixes and times each arm's answers. *Tests prove:* the record's
   figures recompute from its predictions; `test_reads.json` holds one read; the look count
   rose by one per case read, completion cases included.
4. **The screen.** Sections 1 to 8 with flows, charts and table twins; glossary entries;
   controls registry; Map card; an end-to-end spec on a temporary lab at 1440 and 390 px, both
   themes, `MODELLAB_E2E_PORT` set. *Tests prove:* every state of every section; keyboard
   order; no page scroll at 390 px; the conclusion sentences follow the paired verdicts.
5. **Optional reference arms and completion on the page.** The prompted `qwen3:0.6b` and
   `qwen3:1.7b` correction arm (127.0.0.1 only, from a press, timed against 140 ms), and task
   B's recorded scores from phase 3's read on the page. Needs the real local Ollama with the
   model already installed: the lab never pulls one, and a missing model is a stated reason,
   not a download; tests use the scripted fake and skip the real one with a reason. Its prompt
   is fixed on the development cases; then one more read of the test, counted by the ledger and
   said on the page **(call)**. It is a reference only and never enters the verdicts above.
6. **Guide and learner-journey review.** `docs/concepts/narrow-models.md`, every figure
   checked against the record by a test (as `test_distil_guide.py`), a learner-journey review
   on the real run, README and `docs/CURRENT-STATE.md` updated.

Later, each owner-approved and with its own design: the export phase above; a word list from
the person's own Outpost library as the default; Outpost's own search sets read from the
checkout; the owner's own typing as a second test with its own read count.

### As built, phase 1 (28 December 2026, not yet reviewed by a second agent)

- `server/modellab/narrow/`: `words.py`, `rule.py`, `slips.py`, `examples.py` (with
  `split.json`), `counted.py`, `authored.py`, `evaluate.py`. The sample gives 1,056 words of 3
  or more letters, 430 offerable and 626 in one passage; the split is 130 test, 65 development
  and 235 training words, with "battery" pinned to the test words.
- The distance is the optimal-string-alignment form of Damerau–Levenshtein (no letter edited
  twice), so "sizzers" is 4 from "scissors". `rule.py` was written from the 25 December
  record, not from Outpost's code.
- The authored test (`authored_test.json`, 320 items, with the distillation lesson's 30
  nonsense strings: 350) was written by one sub-agent (Claude) that had not seen the slip
  generator, from a brief, and checked item by item by a second that had not either, which
  rewrote or replaced 10. The builder did not write it. The brief's total was first given as
  360 by mistake and corrected to 320; its example of an extra letter, "bastery", is a changed
  letter, so the brief used "basttery". Its ceiling (`ceiling.json`: 260 slips, 32 beyond the
  rule's limit, 84 with another offerable word as near) was committed before any arm read it.
- "filter water with sand" offers "and" for "sand" on the sample ("sand" is in fewer than 2
  of its lines, and "and" is one edit away), so that Outpost case is tested on a hand-made
  list instead.

### As built, phase 2 (28 December 2026, not yet reviewed)

- `train.py`, `answer.py`, `store.py`, `jobs.py`, `routes.py`, `deletion_kind.py`, Storage and
  reset wiring (`narrow-run`), `experiment.py`. The GPT is Tiny (107,008 parameters) on the
  distillation alphabet, loss on the answer and full stop only; held decoding is a beam of 3
  over the offerable words or nothing.
- The candidates were written down after one timing run (500 updates: held 208 and the rule
  362 of the 444 development cases) and before any other: tiny-2000, tiny-4000, tiny-8000,
  tiny-8000-batch-64. Development (`server/tests/fixtures/narrow/development.json`, 8 threads,
  load average 12 to 50 on 12 cores, checks included), held to the list, of 444: tiny-2000 251,
  253, 264 (74 to 127 s a seed); tiny-4000 226, 234, 251 (176 to 301 s); tiny-8000 219, 201, 203
  (156 to 309 s); tiny-8000-batch-64 193, 196, 204 (165 to 248 s). The rule: 362. More updates
  gave fewer right. The choosing rule picked tiny-2000; `frozen.json` was committed on its own
  (commit "the settings frozen before the one read"). A seed's limit stays 30 minutes: 8,000
  updates at the slowest rate this repository records for the model (0.2 s an update) is about
  1,590 s.
- The overview at first listed the known-words removals with the authored slip each was near,
  and the committed fixture held some authored slip strings before the read; it now shows a
  pair only when the slip it was near is a development slip, with a test. The stand-in read
  of the web fixture at first scored completion on the test words, so the builder saw the
  rule's completion count before the one read (no setting of either completion arm is chosen
  on anything); stand-in reads now use training words, with a test.

### As built, phase 3 (28 December 2026, not yet reviewed)

- `record.py` trained the frozen setting (both splits, seeds 0, 1, 2) through `NarrowLab.start`
  in a lab of its own and read the authored test once (`fixtures/narrow/final.json`,
  `test_reads.json`; `test_narrow_final_record.py` recounts every figure). 8 threads, load
  average 8.6 to 25 on 12 cores, 227 s for six models, peak resident memory of the process
  1.30 GB. The development figures of the new-words seeds came out as in phase 2 to the case.
- On the 260 authored slips: the rule 204; the counted corrector 207 (new words) and 205 (known
  words); the GPT held to the list 158, 156, 145 (new words) and 175, 177, 175 (known words);
  free 33, 34, 29 and 45, 48, 40. Counted against the rule: cannot tell apart, so not shown to be
  better. The GPT held to the list against the rule: the rule right more often at every seed,
  and behind on development at every seed, so worse by the pass rule. The rule wins this test.

### As built, phase 4 (28 December 2026, not yet reviewed)

- `web/src/features/narrow/`: nine sections (the recorded read first), `narrowFixture.json`
  made by the routes (`test_narrow_fixture.py`), `narrowRecorded.json` (counts only), the
  controls registry, navigation beside the distillation lesson, Storage, a Map card and
  glossary entries. "Counted corrector" is the glossary's name for the counted arm: the outside
  name for it could not be checked against a source offline.
- Not built: the distance table for one pair, the character-by-character view of one held
  answer, and code excerpts (section 9 names the files and the Terminal command instead); a
  word list from the person's own dataset; the GPT is not trained for completion.

### As built, phase 5 (29 December 2026, not yet reviewed)

The owner decided on 29 December 2026 to build phases 5 and 6. The plan, kept here as the
brief asked: (1) a reference module with one fixed prompt, tested against the scripted
stand-in; (2) routes and the lab's wiring; (3) one real measurement on development slips with
its committed record and a test that recomputes it; (4) the page's section, its fixture
states, controls and an end-to-end spec; (5) the guide with its test. Each step was checked by
its tests before the next.

- **No second read of the authored test.** The design asked for the prompt to be fixed on the
  development cases and then "one more read of the test". The lesson's rule since the one read
  (1ef185a3) is that the authored test is never scored again, so the reference arm is measured
  on development slips only, and the page, the guide and the record each say its figures are
  not comparable with the one read and are not part of the pass rule. `narrow/reference.py`
  imports nothing that reads the authored test (a test checks its imports).
- **Two development slips equal authored slips.** 2 of the 444 code-made development slips are
  the same strings as 2 authored slips (made from a development word, not a test word). The
  real run sent them; they were then taken out of the committed record without their replies
  being read, and `NarrowLab.reference_cases()` now leaves them out before any call (442). The
  same 2 strings are among the development cases every other arm was scored on in phases 1 to
  4, and the baselines' per-case table shows the rule's and counted corrector's offers for
  them; nothing of phases 1 to 4 was changed then (see the amendment of 29 December below).
- **The arm.** `reference.py`: only `qwen3:0.6b` and `qwen3:1.7b`, and only when Ollama
  already lists them (nothing is downloaded); the agents lab's loopback client
  (`AgentOllama`, `AGENTS` limits) with its local-only refusal; both buttons need the page's
  header. One call a slip, the slip alone as the user message, a fixed system prompt (SHA-256
  kept), temperature 0, seed 0, thinking off, at most 24 tokens, the reply held to `{"word":
  ...}`. The model is not given the word list. The prompt was written before any call and not
  changed after; it was not chosen on the development slips. 5 warm-up calls on the first
  development slips, not scored (the timing convention of `scoring.timing`). Right when the
  offer is the slip's word, paired against the rule on the same slips by `stats.paired_shared`;
  times on the lab's clock and Ollama's `total_duration`, counted against 140 ms.
- **Kept in memory only**, the latest of each model until the lab stops or its data is reset;
  no files, so no deletion kind or Storage row.
- **The real run**: 29 December 2026, 05:18 UTC, a lab of its own on port 18724, the shared
  model lock held, 444 slips and 5 warm-ups for each model (36 s and 72 s; load average 4.15 to
  23.71 on 12 cores). Of 442 kept: `qwen3:0.6b` 98, `qwen3:1.7b` 121, the rule 362; the rule
  right more often for both. The commonest answer was the slip given back unchanged (209 and
  184). Record `server/tests/fixtures/narrow/reference.json`; the page's copy
  `narrowReference.json` is `reference.reduce` of it (`test_narrow_reference_record.py`).
- **Completion on the page** was already shown by phase 4 (section 1, with the note that it
  was not a blind read); nothing was added.
- **No export.** The design puts the export in a later, owner-approved phase, only if the GPT
  held to the list beat the rule; it was worse, so nothing is exported and nothing is written
  for Outpost.

### As built, phase 6 (29 December 2026, not yet reviewed)

- `docs/concepts/narrow-models.md`, concept 35, leads with the one read and reports the
  reference arm on development slips apart; `server/tests/test_narrow_guide.py` checks every
  number in its prose against the two records or the code, rebuilds its two tables' rows and
  its result sentences from the records, and refuses "as good as the rule" before the
  misunderstandings. The Map card links it; README and `docs/CURRENT-STATE.md` updated. The
  guide does not call the counted corrector a noisy channel (phase 4's note: the outside name
  could not be checked offline).
- Learner-journey review, by eye on screenshots of the built page against a lab of its own
  (1440 and 390 px, both themes, normal and twice the text, Verdana): the model choice's
  radios had been stretched to the full width (fixed in `narrow.css`); the table's rates
  wrapped one word a line at 390 px (now the shared brief form with one note under the
  table); a closing sentence pointed to a guide section that does not exist (rewritten). No
  page scroll in any of those. The whole journey on the real run was not walked by a person.

### Amendment, 29 December 2026 (after the read, the owner's decision; reviewed the same day)

- **What changed.** `examples.development_cases` now leaves out any development slip that is
  the same string as a word of a query the read scores (`authored.held_out_words`: the 320
  authored items and the 30 nonsense strings), where the cases are made, for every arm, so
  development and held-out data share no string: 444 made, 441 kept (ids `dev-360`, `dev-361`
  and `dev-385` gone; ids are not renumbered). 2 are authored slips' strings; the builder took
  those out first (442), and the reviewer found the third, a word of one of the 30 nonsense
  strings (the distillation lesson's own, not authored for this test, but scored by the read as
  right when nothing is offered: the same kind of overlap, a word the read scores inside a
  query it scores), and took it out by the same mechanism. `NarrowLab.reference_cases()` is now
  the development cases themselves. Record: `server/modellab/narrow/amendment.json` (the cases'
  SHA-256 before and after), checked by `server/tests/test_narrow_amendment.py`.
- **The freeze is kept as it was.** `frozen.json` (f67da95f) and its `development_sha256`
  name the development record of 28 December, made on 444 cases; neither is rewritten, and
  `final.json` stays the record of the read on 444. The training lines are unchanged (both
  splits' SHA-256 as frozen): `NarrowLab.protected` keeps out every development slip made, the
  3 included, and every authored slip.
- **Worked out again on the 441** from the offer each arm made on each development case,
  which `final.json` keeps, by `record.on_development`; nothing trained or run, the authored
  test not read: the rule 361 (362 on 444), the counted corrector 394 and 392 (396, 394), the
  GPT held to the list on new words 251, 253, 264 (unchanged) and on known words 279, 289, 300
  (281, 291, 301). tiny-2000's median stays 253 in the recorded run, whose new-words seeds have
  the development record's curves at every check; whatever the development record's own runs
  offered case by case, 3 cases out lowers each count by at most 3, so their median is at least
  250. The other settings' medians are at most 234, 203 and 196, so the choice stands. The
  development margins are 33 and 31 for the counted corrector and -110, -108, -97 and -82,
  -72, -61 for the GPT held to the list: every conclusion of the pass rule is as before. The
  page's `narrowRecorded.json` and the guide carry the 441 figures and say once that no result
  changed direction.
- **The prompted reference** (`fixtures/narrow/reference.json`): its row for `dev-361` was
  taken out of both models' records with the reply unread, as the 2 before it were; its figures
  are worked out again from the rows on 441 (98 and 121 right, the rule 361).
- **Not worked out again:** the curves at each check, the other settings' medians and the
  times per answer were counted on all 444 and are kept as measured; the offers behind them
  were not kept, and only training again could count them on 441.
- **A person's own runs.** Scoring on development now uses the 441; a run scored before keeps
  its `dev.json` on 444 and shows its own count (each rate carries its `n`, each curve point its
  `dev_n`).

### Trained again on clean lines, 29 December 2026 (lab-jr5, the owner's decision; not yet reviewed)

- **The finding and its cause.** Counted by code, no string printed: the frozen new-words lines
  held 7 lines whose typed word is one of 5 authored slips (each answered with a training word,
  never the word the authored item expects) and 1 whose typed word is a word of a scored
  nonsense string; the known-words lines held 2 whose typed word is a word of a scored nonsense
  string (the review had counted the 7 and the 2; the 1 was found here). Cause:
  `examples.training_lines` applied `protect` to the known-words split only, and the new-words
  split kept out test and development *words* but not a training word's slip that is the same
  string as a test word's authored slip; and `protect`'s set (`authored.protected_slips` and the
  development slips) never held the 30 nonsense strings' words, so neither split kept them out.
- **The fix at the source.** Both splits now leave out, after the protect step, every line but
  `word>word.` whose typed word equals a word of a query the read scores
  (`authored.held_out_words`), and no nothing string is such a word (`Lines.withheld` counts
  them). **Exact equality only, for both splits**: the owner asked for the leaked lines to be
  removed, and the one-edit rule was designed for the known-words split, where every word is
  trained; widening it to the new split would change more than the leak. `word>word.` lines stay:
  they are the word list itself, which every arm (the rule too) is given, and 20 of them are the
  clean rare queries' words in both splits, as designed. No line holds any other word of a held-out
  query. New lines: 7,502 (new words, 8 left out and 2 nothing lines fewer) and 7,534 (known).
  `training_lines(..., withheld=())` still makes the lines of 28 December 2026, which `frozen.json`
  names; `test_narrow_clean_lines.py` proves by count that no generated line pairs a held-out word
  with an answer.
- **A person's runs.** A run trains on today's lines; `NarrowLab.lines_of` gives an older run the
  lines its record's SHA-256 names, so its counted correctors and completer are its own, and the
  page says "Trained on the lines of 28 December 2026" (`lines_from`). `experiment.development`
  would now make the clean lines; the development record of 28 December is kept, not made again.
- **One mechanism, a sibling record.** `server/tests/fixtures/narrow/retrained.json`, beside
  `final.json`, because it is the same kind of record (a whole run with every development offer)
  and too large for `amendment.json`, which stays the record of the development cases' change.
  `record.py --retrain` made it through `NarrowLab.start` (the page's Start; no second trainer):
  tiny-2000 as frozen, both splits, seeds 0 to 2, scored on the 441 development cases; the lab
  was given no authored item and the test was not read. 136.9 s, 8 threads, load 4.23 to 5.96 on
  12 cores. `record.reduce` puts `retrained_summary` in `narrowRecorded.json`;
  `test_narrow_retrained_record.py` recounts every figure and makes the rule's and the counted
  correctors' offers again.
- **What it showed, on development only, one run per seed.** The rule 361 and the counted
  correctors 394 and 392, as before (the counted corrector is built from the lines' slips, so it
  was made again; the completer counts the lines' answers, which did not change). GPT held to the
  list: new words 243, 243, 246 (251, 253, 264 before), known words 295, 283, 283 (279, 289,
  300). Every arm is on the same side of the rule, so the pass rule's development clause is
  unchanged. Taking lines out changes which line every update draws, so the differences mix the
  lines taken out with other draws; that split was not measured. The setting was not chosen again.
- **The read.** Its figures stay as recorded, with the caveat said once on the page's lead, the
  guide, the README, `docs/CURRENT-STATE.md`, the Map card and `docs/engineering-patterns.md` (added in
  review; `test_narrow_guide.py` checks all five). Which way the lines moved any count
  on the test was not measured and cannot be: the test is not read again.

## Decisions taken, for the owner to overrule

Most consequential first. Each can be answered in a line. (Design review, 28 December 2026:
the draft's thirteen are twelve here. Writing in Outpost's tracker is merged into decision 2;
"Tiny, 4,000 updates, beam 3" is dropped as a decision, since phase 2 chooses those on
development by the rule written above; decision 7 is new.)

1. **Build a lesson whose honest result may be "the rule wins", not a path to put a model in
   Outpost?** Recommended: **yes**, through phase 4 whatever phase 3 shows, because the
   distillation lesson's negative result is what made it worth reading, and the comparison is
   the lesson.
2. **Export anything for Outpost, or write anything in Outpost's repository or tracker?**
   Recommended: **no, not in this build**; an export is a later phase only with your approval,
   and only proposed if the held GPT beats the rule by the rule written above.
3. **Read Outpost's checkout at run time** (its search sets, the owner's typing)?
   Recommended: **no** in the first release; this repository's five recorded slips are
   shown unscored. It touches the Outpost repository, and `owner-29-nov.json` is never to be
   tuned against.
4. **What counts as better**: two primary comparisons (counted model, held GPT on new words,
   each against the rule), `paired`'s verdict alone on the one read, at each of seeds 0, 1
   and 2, and ahead on development at each. Recommended: **keep it**, written before any run
   so no result can move it.
5. **Who writes the authored test?** Recommended: **an agent that has not written the slip
   generator, checked by a second agent, committed before any arm reads it, with 50 of its 260
   slips of kinds the generator never makes**, said plainly on the page; your own typing
   welcomed later as a second test.
6. **Correction as the main task, completion second, topics shown not re-run?** Recommended:
   **yes**: only correction and completion have exact targets by code, and the topic test must
   stay read once.
7. **The counted arm for correction: the noisy-channel count (passage counts and edit counts
   from the training slips) rather than a three-gram ranking of the words?** Recommended:
   **yes** (a review change): the three-gram ranking never looks at the slip, and a weak
   counted arm would make a GPT win mean little.
8. **Both splits (new words as the headline, known words beside it)?** Recommended: **yes**,
   so the model gets its fairest case and the page can say which it won, if either.
9. **A prompted local Ollama model as a reference arm?** Recommended: **yes, optional, phase
   5**, models already installed only, as a ceiling and a timing against 140 ms, with its one
   extra test read counted.
10. **A tuned Qwen3-0.6B arm through the Tune lab?** Recommended: **no**: a locked lesson off
    by default, a download, 1,198,182,240 bytes per F16 file, for a job with a 140 ms wait.
11. **Look identity `"correct: " + query` (and `"complete: " + prefix`) in the lab-wide
    ledger, rather than the question alone?** Recommended: **yes**, so the count is lab-wide
    but a correction case is not confused with another task's text.
12. **Default word list: the sample (430 offerable words)?** Recommended: **yes**, with a
    dataset of one's own library offered and kept private (development cases only, no
    authored test); the sample runs on every machine.

## What could not be established

- Every Outpost fact: taken from this repository's 25 December record, not re-read.
- Whether the GPT arm beats, ties or loses to the rule on correction: no run was made.
- Any time on a Raspberry Pi, a phone or inside Outpost's worker.
- The time of this lesson's own training and answers (estimated from the sums record and
  the distillation development record, a tenfold range), and its memory (not recorded).
- Whether the pinned export environment holds the PyTorch a GPT export needs.
- Terms of use of Qwen3's outputs published outside the local licence text.
