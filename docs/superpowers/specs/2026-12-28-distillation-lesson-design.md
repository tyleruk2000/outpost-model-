# Going deeper: distillation and synthetic data (a large model teaches a small one)

Draft for the owner, ticket `lab-asr.4` (epic `lab-asr`, Project 10). Written 28 December
2026 by a design agent with the owner away. The owner delegated design and build, so
calls made for him are marked **(call)** and gathered under "Decisions taken, for the
owner to overrule", with the options, a recommendation and the reason. Statements about
the lab were read in the code on `main` at `c391f6eb`. Statements about Ollama were read
from the local Ollama on this Mac (three short requests to `127.0.0.1:11434`, listed under
"Design-time probes"; nothing pulled). Outside claims (papers, vendor pages) were not read:
nothing connected out. Each is marked **to be read and quoted with a date** and stays off
the page until a later phase reads it. The teaching standard is `lab-sf8` and the owner's
note of 1 December 2026 on `lab-6t3`; the form follows the
[edge inference design](2026-12-26-edge-inference-lesson-design.md) and the
[narrow model for Outpost design](2026-12-25-narrow-model-for-outpost-design.md).

**Design review, 28 December 2026** (a second agent, against the code at `6bfb10cd` and the
sibling designs for evaluation and flow diagrams): approved with changes. Material changes
are marked "(design review, 28 December 2026)"; the main ones are the word-count student,
the paired teacher gate, the loss over the whole vocabulary, exact similarity in the
protect step, intervals and the flow figure taken from the sibling designs instead of
copied, the correction about the model slot, and decisions 16 to 18.

## Intent

The owner, 28 December 2026: "Distillation and synthetic data. Use a large model to write
training data and teach a small one, then measure what the small one kept and lost. This
is how narrow models are really made, and it feeds directly into your open 'narrow model
for Outpost' project."

**The question a learner asks:** "If I let a big model write the training data for a tiny
one, how much of the big model's skill does the tiny one get, what does it lose, and how
do I know the data was any good?"

**Afterwards the person can** run a synthetic-data pipeline end to end on their own
machine and say, from their own numbers: how many of the teacher's examples survived each
cleaning step and why; how close the student came to the teacher on examples the teacher
never wrote, with an interval; how much better the student looks when graded on the
teacher's own writing, and why that number misleads; which of the teacher's mistakes the
student copied; what the student cannot do at all; and what it costs in size and time
against the teacher. They can also say when training on the teacher's probabilities
(soft targets) differs from training on its answers (hard labels), and when it does not.

**What was measured, and what the page leads with** (after phase 3's one read of the test
split, 28 December 2026; the coordinator's choice under the owner's delegation, not the
owner's, and the owner may overrule it). The design expected a student that keeps most of
the teacher's skill; the measurement did not show one. On the 210 authored test queries the
teacher (`qwen3:1.7b`) was right on 175, the keyword rule on 93, a word counter trained on
the teacher's 1,067 labelled lines on 126, and the lab's GPT trained on the same lines on 61,
66 and 74 (three seeds, median 66): below the keyword rule on every seed, while on 117 of
the teacher's own held-back lines it scored 75 to 79. So the page leads with that: a student
trained on a teacher's labels learnt the teacher's lines and did worse on queries the
teacher never wrote than a keyword rule, while a word counter trained on the same labels
beat the rule. It says the limits beside it: one teacher, one set of 1,067 training lines,
210 test queries, three seeds of one student setting chosen on 70 development queries.
The test split is not read again and no larger set is tuned against it; a later set is
scored on a new test or says plainly that it reuses this one. The questions below stay the
learner's questions; the page answers them with these numbers, not with the story the
design expected.

**Who does this outside the lab, before any term.** A team that wants a feature to run
on every keystroke, offline or cheaply: sorting a search query by topic so a search box
can offer the right shelf, routing a support message, tagging a note. A large model can
do the job but is too big and slow to call each time, and there is no labelled data. So
the team asks the large model to write and label examples, cleans them, trains a small
model on them, and checks the small model against examples nobody let the large model
see. That is the pipeline this lesson runs, at the lab's scale.

## Audit: what the lab already has, what it lacks, what this lesson reuses

| Part | Where (file, screen) | What this lesson does with it |
| --- | --- | --- |
| The lab's GPT and presets | `server/modellab/model/gpt.py` (`GPT`, `PRESETS`) | **Reused as the student.** Tiny with the lesson's 44-token character vocabulary has **107,008 parameters**; Small has 815,360 (counted with the lab's code on 28 December 2026). |
| Character tokeniser | `server/modellab/tokenisers/char.py` | Reused with a fixed alphabet, as `thinking/steps.py` does. `CharTokeniser(chars)` gives id 0 to "unknown" and ids 1 to 43 to the alphabet, so `vocab_size` is 44; the lesson uses **id 0 as its padding** (no line contains an unknown character after the parse step), not a new token (design review, 28 December 2026). |
| A trainer outside the run queue | `server/modellab/thinking/steps.py` (`train_arm`), `thinking/steps_runs.py` (one job, a thread, `knowledge.inspect(work)`, Stop between updates) | **The pattern followed.** `train_arm` cuts windows of one long text (`get_batch`) and `training_step` scores every position through `GPT.forward`'s own loss (plain `F.cross_entropy`, no ignored positions), so neither can train one answer position or a soft target. The lesson's `train.py` therefore does its own forward pass and loss (about 30 lines) and reuses `training/loop.py`'s `make_optimiser` and `update_weights` (clipping and the AdamW step), `training/schedule.py`'s `lr_at` and `steps.train_settings()` (the Train form's Tiny defaults: batch 32, learning rate 0.003, warm-up 50, weight decay 0.1, clipping 1.0, dropout 0). **Correction (design review, 28 December 2026):** `knowledge.inspect` is the knowledge-base lab's lease (`knowledge/service.py`: it refuses while that lab is busy and holds it off meanwhile); it is **not** the lab's model slot (`training/auxiliary.py`, taken only by jobs with a native model process). The worked-steps run does not take the model slot and neither does this lesson; a Train run alongside is recorded, not refused. `training/worker.py` and `training/auxiliary.py` (locked, `runtime/gpt2_product/`) are not called at all. None of the reused files is source-locked (checked 28 December 2026). |
| Train's queue and fine-tuning a saved GPT | `training/routes.py` `POST /api/runs`, `fine_tuning/native.py` | Not used for the lesson's student (it trains whole windows of one text and cannot train on soft targets). The cleaned set is offered as a **dataset** so a person can also train an ordinary run on it (below). |
| Chat fine-tuning of Qwen3-0.6B, GPT-2 fine-tuning, own Qwen examples | `tuning/`, `fine_tuning/qwen_*`, `fine_tuning/gpt2_*`, `examples/standard_tools/chat_tuning/` | **Not used.** Locked (`runtime/chat_tuning*`, `runtime/gpt2_*`), off by default (`MODELLAB_QWEN_PREPARATION`), and the Qwen files are a download not on every machine. Named in the guide as the bigger version of the same idea. |
| LoRA by hand, the model tree | `model_tree/`, `docs/concepts/model-tree.md` | Not used (it adapts a fine-tune; this student is trained from nothing). |
| Cleaning steps and their funnel | `server/modellab/datasets/cleaning.py` (`exact_duplicates`, `near_duplicates` by MinHash over five-word shingles, `minhash`, `similarity`, the counts-and-examples funnel), `web/src/features/datasets/PipelineCleaning.tsx` | **Reused**: `minhash` and `similarity` are called on **character three-grams** (five-word shingles do not work on queries of three to eight words); the funnel's record shape (count changed or dropped, three examples each) and its screen pattern are followed. `cleaning.py` itself is unchanged. |
| Making a dataset from text | `datasets/routes.py` `POST /api/datasets` (pasted text, 50 MB) | **Reused** for "Save as a dataset". |
| Ollama, its guards and limits | `knowledge/ollama_transport.py` (loopback only, no proxy, local-only setting required, named `Limits` such as `EDGE_REFERENCE`), `edge/ollama_reference.py` (`/api/show`, `/api/ps` before and after, Ollama's METRICS read as reported), `components/OllamaLocalOnly` | **Reused** for every teacher call, with two new named `Limits`. The teacher's size and memory are read the way the edge reference reads them. |
| Durable journals | `agents/durable.py`, `agents/actor_journal.py` (a journal written after each model call, replayed on resume) | **The pattern followed** for a generation job that survives Stop and a restart. |
| Held-back evaluation, confusion matrix, classifier, data leakage | `ngram/evaluation.py`; glossary entries Classifier, Confusion matrix, Data leakage, Baseline, Held-back problems, MinHash, Answer-only labels, Cross-entropy, Softmax, Temperature, Top-k, Structured output | Linked; the confusion matrix is drawn for teacher and student. |
| Intervals | Nothing on `main`: no Wilson interval, bootstrap or McNemar test anywhere in `server/modellab` or `web/src` (searched 28 December 2026) | **Taken from the evaluation lesson** (`lab-asr.1`): `modellab/evaluation/stats.py` and `web/src/components/PassRate.tsx`, `IntervalChart.tsx` (see "Intervals", revised in design review). |
| Flow diagrams | Nothing shared on `main`; the flow-diagram design of the same day (`2026-12-28-flow-diagrams-design.md`, `lab-e5i`) proposes `web/src/components/processFlow/` (`ProcessFlow`, `ProcessFlowTable`, a `FlowRecord` of nodes, edges and figures, modes `plan`, `live`, `recorded`) and names this lesson as a user | **Used for the funnel figure** instead of a lesson-only `PipelineFlow.tsx` (design review, 28 December 2026): the server records the funnel as `stages`, and `features/distil/distilFlow.ts` adapts it. |
| Classic models | `server/modellab/classic/` (logistic regression for **two** outcomes, trees, boosting, in NumPy) | Not reused: none is a seven-way text classifier. The word-count student below is new and small. |
| Edge measurements | `edge/` (variants, cold-start ladder; built to phase 3, screen not yet built), `docs/superpowers/specs/2026-12-26-edge-inference-lesson-design.md` | **Its conventions reused** (one thread, load average and overlap recorded beside every timing, Ollama's figures labelled "reported by Ollama"). Its bench is not run on the student: the bench opens a saved GPT *run*, and this student is not one (decision 9). |
| Synthetic questions in the knowledge-base lab | `knowledge/practice/inputs.json`, `learn-or-look-up` practice text | Authored by hand, not written by a model. **Nothing in the lab has a model write training data today.** |
| The narrow model for Outpost | `docs/superpowers/specs/2026-12-25-narrow-model-for-outpost-design.md` (epic `lab-6t3`, no child tickets, nothing built: there is no `server/modellab/narrow/`) | Related below. |
| The built-in sample | `server/modellab/datasets/sample.txt` ("Being ready", 19,779 characters, household preparedness: water, food, power, first aid, floods, storms, neighbours, news) | **The domain.** The task's topics are the sample's sections, so the lesson stays in the subject Outpost serves. |

**What the lab lacks** and this lesson builds: a model writing training data; a funnel for
generated examples (validity by code, near-duplicates of short lines, the teacher checking
itself, removing examples close to the test set, balance); a test set from a source other
than the teacher; soft targets; scores with intervals; a measure of what a distilled model
copied and lost.

## How this lesson and `lab-6t3` relate

The narrow model design (25 December) trains the Tiny GPT on **code-made** slips
(`fix:purifiy>purify`) from a word list; its phases 1 to 4 need nothing from here and are
not blocked by it. What it lists under "Later" is what it cannot do for lack of data:
**whole-query completion** ("about 313 questions across the Outpost sets", too few) and
**real-word errors in context** ("compose" for "compass"). Both need many realistic
search queries in Outpost's subject, which nobody has (Outpost keeps no search log, by
design).

This lesson builds (the designer's list; the review below corrects which of these
`lab-6t3` would really import):

1. **A teacher generation job** (`distil/generate.py`, `distil/journal.py`): a plan of
   calls, the prompt and sampling settings recorded per call, a journal that survives Stop
   and a restart, bounded in calls, bytes and time.
2. **The funnel** (`distil/funnel.py`): validity by code, exact and near-duplicate removal
   for short lines, removal of anything close to a protected test set, balance, coverage.
   It takes the test set to protect as an argument, so `lab-6t3` can pass Outpost's
   question sets (with `owner-29-nov.json` still never tuned against).
3. **The kept-and-lost evaluation** (`distil/evaluate.py`): scores with intervals on a
   test set the teacher never wrote, the teacher-written test beside it, copied mistakes,
   inputs outside the task, size and time.

`lab-6t3`'s later phases would ask the teacher for search queries about the household
library, run them through the same funnel, then let **code** put a slip into each
(so the target is exact, not the teacher's guess), and train on them. This lesson does
not build those phases or change the `lab-6t3` design.

**What `lab-6t3` would really import (design review, 28 December 2026).** Checked against
its design: its later items need *queries*, not topics, and score code-made targets with
its own `narrow/evaluate.py`. So of the three modules above only two are reusable, and
only if built task-free:

- `distil/generate.py` and `distil/journal.py`: the plan takes a list of prompts and
  settings, not labels; nothing in them names the seven topics.
- `distil/funnel.py`: the task-free steps (parse and check with the alphabet and length as
  arguments, exact and near duplicates, protect a given set) work on records
  `{text, group}` where `group` may be absent. The topic-specific steps (teacher labels
  again, balance) live in `distil/topics.py`.
- `distil/evaluate.py` is this task's evaluation (seven labels, copied mistakes) and is
  **not** what `lab-6t3` reuses; the shared scoring and intervals are the evaluation
  lesson's `evaluation/stats.py`, which both import.

A test imports `generate`, `journal` and `funnel` with a two-prompt plan that has no labels,
so the claim stays true. The ledger row names those three modules, not `evaluate.py`.
Whether the lesson's task should instead **be** one of `lab-6t3`'s tasks is decision 16.

## The task: sort a search query by topic

One narrow task, chosen so that code can check every answer and a 2-billion-parameter
teacher is reliably better than an untrained 107,008-parameter student:

> Given a search query typed into a household emergency library, give its topic: one of
> **water, food, power, medical, hazard, contact, other**.

| Label | Covers (the label guide, shown on the page and sent in every teacher prompt) |
| --- | --- |
| water | Storing, finding, purifying or rationing drinking water |
| food | Food that keeps, cooking without power, stores |
| power | Light, heat, batteries, generators, power cuts |
| medical | First aid, medicines, injuries, illness |
| hazard | Floods, storms, snow, heat, fire |
| contact | Neighbours, family plans, radios, news, messages |
| other | A search about something the library does not cover |

**Why this shape (call, decision 1).** A small closed label set means an answer is right
or wrong by string comparison, so the teacher's output can be filtered by code and scored
exactly; the topics are the built-in sample's sections; and the labels have **distinct
first characters** (w, f, p, m, h, c, o), so the student's answer is read from one
position, which is what makes soft targets possible (below). Open-ended outputs (rewriting
a query, answering a question) have no exact score, and grading them with a model is the
thing the evaluation lesson warns about.

**The student's format.** One line per example, `<query>>` then the label:
`boil water notice how long>water`. The alphabet is fixed: `a` to `z`, `0` to `9`, space,
`'`, `-`, `?`, `,`, `.`, `>`, and a padding token: 44 tokens. Queries are 3 to 60
characters after lower-casing and removing accents (`NFKD`, marks dropped), so every line
fits the Tiny preset's 64 positions.

## The three sources of examples, and why the test set is not the teacher's

| Set | Who wrote it | Labels by | Size | Used for |
| --- | --- | --- | --- | --- |
| **Synthetic** | The teacher (`qwen3:1.7b`) | The teacher | Up to 6,000 raw lines; about 2,000 to 3,000 after the funnel (estimate) | Training; a tenth held back as the **teacher-written test** |
| **Authored test** | Written for this repository by the lesson's builder, **not by the teacher**; each label checked by the phase 1 reviewer, and items the reviewer disputes removed (the count recorded) | Hand | 280: 40 per label, split by a fixed seed into **dev** (10 per label) and **test** (30 per label) | Dev: choosing the prompt, label guide and training settings. Test: the final scores only, read once per student, never used to choose anything |
| **Outside the task** | Authored | Code checks where there is an answer | 30 nonsense strings; 20 general requests with a code-checkable answer ("what is 12 times 7", "spell water backwards"); 20 searches that are clearly *not* in the library ("football results", "cheap flights") | What the student lost |
| **Outpost's typed questions** (optional) | The owner, "slips and all" (`scripts/search-eval/owner-29-nov.json` in an Outpost checkout, read only, as `outpost_chat` finds it) | None | 23 | Shown after training with teacher's and student's labels side by side; agreement only, no score; never used to choose anything |

The page says plainly, in the section that first shows the authored set: "These 280
queries were written by an AI agent (the coding agent that built this lesson) on {date},
and each label was checked by a second AI agent. No person typed them into a search box."
Their value is being **a different source from the teacher**: not the teacher, and written
before any teacher data existed. They are still a language model's writing, so they may
share habits with the teacher that real typing does not; the page says "a different
source", never "real users" (decision 3, wording fixed in design review, 28 December 2026).

**Written before the teacher writes anything (design review, 28 December 2026).** The
authored sets are committed in phase 1, before `generate.py` exists, and the set record
names that commit; a test fails if `authored_test.json` changes after a recorded set
names its SHA-256. So the builder cannot have written the test with the teacher's lines
in view, and the funnel's protect step is checking a fixed target.

**Tags on the authored test**, so robustness is measured, not assumed. A query may carry
several tags; `plain` means none of the others. `no keyword`: no word of the query is in
the keyword rule's list for any label (below), checked by code, so the rule answers
`other` on these by construction and the page says so; `slip`: one typing slip, made by
hand; `long`: 8 words or more. Each label has `no keyword`, `slip` and `long` at least
five times each in the test split, and `plain` at least five times.

**What 210 test items can show** (Wilson, worked out, design review): at an accuracy of
0.8 the 95 per cent interval is about ±0.05 on all 210, about ±0.14 on one label's 30, and
about ±0.13 on a tag of 35. The page shows these widths beside the numbers, so a
per-label or per-tag gap smaller than that is read as "cannot tell".

## Teacher, student and references (all on this machine, no download)

| Role | Model | Facts read on this Mac, 28 December 2026 |
| --- | --- | --- |
| **Teacher** | `qwen3:1.7b` in Ollama 0.40.16 | `/api/show`: `general.parameter_count` 2,031,739,904; `parameter_size` "2.0B"; `quantization_level` Q4_K_M; 28 blocks; width 2,048; capabilities completion, tools, thinking. `ollama list`: 1.4 GB. |
| **Student** | The lab's GPT, Tiny preset (Small offered), trained from nothing by the lesson | 107,008 parameters (Tiny, 44 tokens), 428,032 bytes as 32-bit numbers (worked out) |
| **Untrained student** | The same model at update 0 | Shown as the starting point on the training curve |
| **Keyword rule** | Code. Each label's list is its name plus the words of its line in the guide, lower-cased, split on anything not a letter, with a fixed stop list (`a`, `or`, `that`, `for`, `the`, `and`, `of`, `about`, `without`, `does`, `not`) removed and any word in two labels' lists removed from both (so `power`, in the food line, counts for neither until the guide is reworded); `other` has no list. A query's words are matched whole and exactly, no stemming; the label with most matches wins; none or a tie gives `other`. The lists are shown on the page (design review, 28 December 2026: defined so two builders get the same number) | The cheapest thing that could do the job with no data; the teacher must beat it |
| **Word-count student** (added in design review, 28 December 2026) | Code: multinomial naive Bayes over the words of each training line (split as the rule splits, no stop list), add-one smoothing, fitted on exactly the student's training lines and labels; for the soft arm each line adds its teacher probabilities as fractional counts. About 30 lines of plain Python, no seeds, under a second | **The obvious model trained on the same teacher data.** Set beside the GPT student so the page separates what *the teacher's data* bought (rule → word-count student) from what *the GPT* bought over counting words (word-count student → GPT student). Its ten heaviest words per label are shown, so the person sees what it learnt |
| **Smaller general model, prompted** (optional) | `qwen3:0.6b`, same prompt as the teacher, not trained | A model that kept its general skill but is smaller; contrasts with the specialist |

**The teacher must be shown better before anything else (phase 1 gate).** Phase 1
measures the teacher and the keyword rule on the authored **dev** split and records it.
The two are scored on the same 70 queries, so the comparison is **paired** (design
review, 28 December 2026; an interval on one side set against the other's bare number was
the wrong test): if the lower bound of the paired bootstrap interval for teacher minus
rule (`evaluation/stats.py`) is not above zero, the build stops and the label set or guide
is revised **on dev only**, before generation is built. Phase 1 also records, from the
same 70 replies, the teacher's mean label entropy and the share with top probability
below 0.9, so the soft-target arm's likely size is known before it is built (decision 6). The screen repeats the check on the person's machine as section 2 and,
if it fails there, says "The teacher is not better than a keyword rule on this task here;
a student would learn its mistakes" and still lets the person go on. A 1.7-billion
model is small: that is why the task is seven labels and not open writing.

## Soft targets: possible here, and only at the level of the labels

**Ollama 0.40.16 returns log-probabilities.** A chat request with `"logprobs": true,
"top_logprobs": 20` returned, for each generated token, its log-probability and the 20
likeliest tokens with theirs (probe 3 below). **The lab's transport passes them
(checked in design review, 28 December 2026):** `ollama_transport.stream_chat` sends the
caller's body bytes unchanged to `/api/chat` on the loopback address, with the
local-only guard, and filters no field; the only place the lab refuses `logprobs` is its
own OpenAI-compatible route (`openai/routes.py`), which is the lab acting as a server and
is not involved here. So the lab **can** read the teacher's distribution locally, within
three limits the page states:

1. **Only the top 20 tokens** at each position (20 was accepted; a larger number was not
   tried, **not verified**). A label whose first token is not among them gets no mass, and
   the record keeps the total mass the 20 cover.
2. **The quantised copy's distribution** (Q4_K_M), not the original model's.
3. **Over the teacher's tokens, not the student's.** The teacher's vocabulary (Qwen's, about
   150,000 tokens, **not verified** here) and the student's 44 characters share nothing, so
   token-by-token matching of whole replies (the usual soft-target distillation of a
   language model) is impossible between them. What *is* possible is matching the
   teacher's probabilities **over the seven labels**, read at the first token of its answer.

**How the teacher's label distribution is read.** The labelling prompt asks for the label
only, with thinking off (`think: false`), temperature 0, `num_predict` 4 (so a reply holds
at most four positions of 20 alternatives each, a few kilobytes; generation calls do not
ask for log-probabilities at all) (design review, 28 December 2026). Whether Ollama reports
log-probabilities before or after applying the temperature sent is **not verified**;
phase 1 labels five dev queries at temperature 0 and at 1 and records whether the top 20
differ. If they do, the soft target is defined at the temperature the record names. At the first answer position,
each of the 20 tokens is decoded from its `bytes`, stripped of leading spaces and
punctuation and lower-cased; it counts towards a label when it is a non-empty start of
exactly one label's name ("sh" would count for a label `shelter`, as probe 3 showed for
that word; `hazard` and the others are checked the same way). Tokens that start no label,
or more than one, go to **unmatched mass**. The seven sums are renormalised; the record
keeps the raw sums and the unmatched mass. An example whose unmatched mass is above 0.5 is
dropped as unreadable (counted). Phase 1 checks, on the dev split, that each label's own
first token is unique to it; a label set that fails is changed before generation.

**Why distinct first letters settle the tokeniser question (design review, 28 December
2026).** The rule credits a token when the token is a start of a label's name, not when a
label starts the token. Because the seven names begin with seven different letters, any
non-empty start belongs to at most one name, whatever pieces Qwen's tokeniser cuts
("haz", "Water", " medical" all map to one label). So no token can start two labels with
this set, and the "starts more than one" branch exists only for a label set someone edits.
What the letters do **not** settle, and phase 1 records on the 70 dev replies: how much
mass goes to tokens that start no label (a markdown mark, "The", "Topic"), and tokens that
start a label's name but begin another word (a token "co" from "communication" would count
for `contact`). The worst five by unmatched mass are shown in section 10's advanced part.

**How the student reads its own distribution.** Its next-character scores at the position
after `>`, restricted to the seven label initials and passed through a softmax. Its answer
is the label with the highest score ("held to the labels"). A free greedy answer is also
recorded, to show how often the student would write something that is not a label.

**The two training arms (call, decision 5).** The same model, data, updates, batch and
seeds. Both losses are taken over the student's **whole 44-token** next-character
distribution at the answer position, with the target putting zero on the 37 characters
that start no label (design review, 28 December 2026: a loss over the seven initials alone
never pushes the other characters down, so the "free greedy answer" figure would measure
the loss's blind spot, not the student):

- **Hard labels**: cross-entropy against the teacher's chosen label's initial (one-hot).
- **Soft targets**: cross-entropy −Σ pᵢ log qᵢ against the teacher's renormalised
  seven-label distribution placed on the seven initials, at temperature 1 (the
  distribution as read; a softening temperature is left out, decision 6). Check by hand:
  p = (0.9, 0.1) on two initials and a student giving them q = (0.5, 0.5) costs
  0.9·0.693 + 0.1·0.693 = 0.693 nats; the hard target costs 0.693 too, and they part once
  q moves (q = (0.8, 0.2): soft 0.362, hard 0.223).

**Fairness between the arms.** Seed *n* fixes the starting weights and the order of
batches in both arms, so arm pairs are matched by seed; only the target differs. The
sentence in section 10 says "the soft arm scored higher" (or lower) only when, for the
median seed, the paired interval for soft minus hard on the authored test excludes zero
**and** all seeds' differences have the same sign; otherwise "on this set the two kinds of
target cannot be told apart". With the relabel filter on (decision 8) the lines the teacher
was least sure of are the ones most often dropped, which brings soft and hard closer; the
uncertain share is shown before and after that step.

Loss is counted at the answer position only (the glossary's answer-only labels): the
student is not asked to learn to write queries. The page says, from the person's own run,
how often the teacher was uncertain: the mean entropy of its label distributions on the
training set and the share of examples whose top label had less than 0.9. Probe 3's
answer had probability 1.000 to three decimals, so **if the teacher is nearly always
certain, soft and hard targets are nearly the same data, and the page says so from the
numbers** rather than promising that soft targets help.

**Not designed: token-level soft targets with a Qwen student.** It would need the student
to share the teacher's tokeniser (Qwen3-0.6B does, **not verified**), the Qwen files (a
download), a new loss inside the locked chat-tuning worker, and the teacher's full
distribution, of which Ollama gives the top 20. The guide names it as the full-size version
and says why it is not here.

## The pipeline, with the count surviving each step

The page's central figure is this flow drawn as boxes and arrows (its table twin
beneath), each box carrying **the count from the person's own set** and each arrow the
count removed with the reason, as the dataset cleaning funnel does. Before a set exists
the boxes show the plan's figures labelled "planned" and no removal counts. It is drawn
with the shared `ProcessFlow` component of the flow-diagram design (`lab-e5i`): the
server's `funnel.json` holds `stages: [{id, label, state, started_ms, ended_ms, figures}]`
as that design asks, `plan` mode before a set, `live` while one is written, `recorded`
after; each step's removal count and reason are the edge's label and the box's figures,
and the removed examples open in the screen's own `detail` (design review, 28 December
2026).

```text
Task and label guide ─► Plan ─► Generate ─► Parse and check ─► Exact duplicates ─► Near duplicates
 (7 labels, 6 styles)   (calls)  (raw lines)   −invalid, by reason   −repeats              −near repeats (and conflicts)
                                                                                          │
   ┌──────────────────────────────────────────────────────────────────────────────────────┘
   ▼
Teacher labels again ─► Protect the test set ─► Balance ─► Split ─────────────► Train student ─► Evaluate
 −disagrees with itself   −close to an authored    −over the   train / teacher-     hard │ soft      authored test, teacher-written
 −unreadable              test or dev query        cap         written test         × seeds         test, outside, Outpost's 23
```

**As built (phase 2 and its review):** the protect step runs **before** the teacher labels
again, not after as drawn above, and its three-gram threshold is 0.6, not the
near-duplicate step's 0.7; phase 2's notes below say why. The page draws the order as
built: near duplicates, protect, the teacher labels again, balance, split.

| Step | What the code does | What is removed, and the reason shown |
| --- | --- | --- |
| **Plan** | Labels × styles × repeats calls, each asking for 10 queries; default 7 × 6 × 8 = 336 calls, 3,360 lines asked for **(call, decision 7)** | Nothing; the plan, the time estimate and the disk are shown before Start |
| **Generate** | One teacher call per planned call: the generation prompt (below), temperature 0.9, top-p 0.95, `seed` = the set's seed + call number, `num_predict` 400, thinking off. Raw reply bytes kept in the journal | Calls that failed or hit their limit, counted; their lines are absent |
| **Parse and check** (code) | Split the reply into lines; strip a leading number, bullet or quotes (counted as "tidied", not removed); lower-case; `NFKD` with marks dropped | Empty; a preamble or comment ("here are", "sure", a line ending in `:`); outside the alphabet; shorter than 3 or longer than 60 characters; more than 12 words; the prompt echoed (contains "search box" or "query"). Each reason counted with three examples |
| **Exact duplicates** | After removing punctuation and collapsing spaces | Repeats of a kept line. A repeat asked for under a **different** label is counted apart as a **conflict** |
| **Near duplicates** | `cleaning.minhash` and `cleaning.similarity` over character three-grams of the line with a space at each end; threshold 0.7 by default **(call: measured in phase 2 on dev pairs and fixed then)** | Lines too like a kept one; the closest pair for each of three examples shown with its similarity |
| **Teacher labels again** | The labelling prompt on every surviving line, temperature 0, top 20 log-probabilities; the hard label is the teacher's top label from this pass, the soft target its distribution | Lines whose relabel disagrees with the label they were written for (switchable, on by default, decision 8); lines whose unmatched mass is above 0.5 |
| **Protect the test set** | Every line against every authored dev and test query and every outside-task string (about 2,500 × 350 pairs, seconds in plain Python), with **exact** Jaccard similarity, not MinHash (design review, 28 December 2026: MinHash's 64 hashes estimate a similarity of 0.7 to about ±0.06, and this count is the leakage evidence, so it is computed exactly): character three-grams at the near-duplicate threshold, **and** the sets of words (stop list removed) at 0.8, which catches the same words in another order ("how long boil water" against "boil water how long"), which three-grams can miss | Lines too close to a protected query, with the pair, the measure and its similarity shown. **Its count is the evidence that the test is not leaked**; beside it, the ten closest *surviving* pairs, so the person can judge the threshold |
| **Balance** | Cap each label at the smallest label's count × 1.5 **(call)**, keeping the earliest by call number | Lines over the cap, by label |
| **Split** | A tenth of each label, by a fixed seed, held back as the teacher-written test | Nothing removed |

**Coverage, beside the funnel (nothing removed):** count per label after each step (a
small table under each box, so the person sees a label thinning); length in characters
(histogram, `Histogram.tsx`); distinct words; the ten commonest words per label; **the share
of lines containing their own label's name** (probe 2: 5 of 10 first-aid queries contained
"first aid"), set beside the same share in the authored test, which the tags fix; the
share of the authored test's words that appear anywhere in the training lines; and lines
surviving per style.

**The generation prompt** (default, editable within limits, decision 10):

> Write {count} different short search queries that a person might type into the search
> box of an offline home emergency library when they need information about {label}:
> {description}. Write them {style}. Lower case, one per line, no numbering, nothing else.

The six styles (authored): "as two or three words in a hurry", "as a full question",
"as a worried parent might", "with one typing mistake", "without using the word
{label}", "as someone in a small flat with no garden". For `other` the description is
"something an emergency library would not cover, such as sport, shopping or travel".
The editable prompt must contain `{count}`, `{label}` and `{description}`; the page shows
the exact text of call 1 before Start.

**The labelling prompt** (fixed, so every set and the teacher check use the same one):
the label guide table above, then "Which topic is this search query about? Answer with
the topic only." and the query.

## What the person sees (`/distil`, "Teach a small model")

One page in **Build with models**, sections in order, the section in the address
(`?section=4`), the selected set and student in the address so a reload or a link keeps
them. Every section has loading, empty and error states; tables sit in `TableScroll`;
no page scroll at 390 px; colour and type tokens only.

1. **Why a small model, and the job.** The search box example, the seven labels with the
   guide, and the trade the whole page measures. One illustration (labelled as one): a
   search box → topic → the right shelf; and a second, beside it, of the pipeline above
   with no numbers yet. Idea: *a big model can do this job; we want a small one that does
   it, and whether it does is measured below, not assumed.* (Changed after phase 3's read,
   the coordinator's choice: the earlier "nearly as well" is not what was measured.)
2. **Is the teacher any good? (measured first).** **Check the teacher** sends the authored
   dev split (70 queries) to `qwen3:1.7b` and runs the keyword rule. Shows accuracy with
   interval for both, per label, the confusion matrix, and the teacher's time per query
   (reported by Ollama). The untrained student's accuracy is shown when a student exists,
   measured at update 0 (design review, 28 December 2026: not "one in seven by
   construction"; an untrained model tends to give most queries the same label, which on
   a balanced split scores near one in seven, but that is a measurement, not a given).
   The teacher's licence as `/api/show` reports it, read at this press: its first line
   and SHA-256, the full text in a disclosure, labelled "as Ollama reports it, read on
   {date}" (see "Licence").
   Idea: *distilling a teacher that is not better than a rule teaches nothing but its
   mistakes.* Button only; opening the section contacts nothing.
3. **Write the data.** The plan, the prompt with call 1's exact text, the sampling
   settings, time and disk estimates, Start, Stop and Resume. Live: calls done, lines so
   far, the teacher's tokens per second (reported by Ollama), the load average.
4. **Clean the data: what survived and why.** The flow diagram with counts, each arrow
   opening its removed examples; the coverage panel; a **Re-run cleaning** with other
   switches or threshold (cheap: it reads the journal and the saved relabels, calls no
   model). Idea: *most of the quality of synthetic data is decided here, by plain code.*
5. **Teach the student.** Preset (Tiny; Small offered), updates (default 2,000, decision
   11), seeds (default 3), arms (hard, soft, both). Start, Stop, Resume. The training curve
   per arm (loss, and teacher-written validation accuracy at 8 checks, from update 0).
   Dev accuracy is shown; **test is not shown until training ends**.
6. **What it kept.** On the authored test: teacher, student (hard), student (soft),
   word-count student (hard and soft), keyword rule, `qwen3:0.6b` if run, in that order
   with a code-written sentence naming the two steps ("the teacher's data took a word
   counter from {rule} to {counter}; the GPT student reached {student}"); accuracy with 95 per cent intervals (median over
   seeds, every seed in the table); **student minus teacher with a paired interval**; per
   tag; per label; agreement with the teacher. Then the **same student on the
   teacher-written test** beside it, with the gap and a sentence written by code from the
   numbers (with phase 3's record: "On the teacher's own writing the student scored 76 of
   117; on queries the teacher never wrote, 66 of 210"). Idea: *a test set written by the
   teacher grades the student on the teacher's habits.* **As measured** (phase 3; the
   coordinator's choice of lead, not the owner's): the section opens with the order the
   record shows, not the one the design expected: teacher 175, word counter 126, keyword
   rule 93, GPT student 66 (the median of 61, 66 and 74), each paired verdict in words, and
   the limits (one teacher, 1,067 training lines, 210 queries, three seeds of one setting).
   The code-written sentence places the GPT student against the rule from the paired
   verdicts; with three seeds it says "on each of three seeds", never "always".
7. **What it copied.** Confusion matrices of teacher and student against the hand labels,
   side by side. For the authored-test queries the teacher got wrong: how many the student
   got wrong **with the teacher's same wrong label**, wrong with another label, and right;
   beside the count expected if its wrong answers on those queries were spread evenly over
   the six wrong labels (one sixth of the queries both got wrong, worked out, labelled so).
   Every such query listed (**superseded in phase 5**: counts only, no query listed; see phase 5's
   review). Idea: *a student learns its teacher's mistakes as faithfully as its
   skill.*
8. **What it lost.** The outside-task sets: the 20 general requests with the teacher's
   reply, checked by code, beside the student's label (the student can only give a label,
   and the page says that is a design fact, not a measurement); the 30 nonsense strings and
   20 out-of-library searches: share labelled `other` and mean top probability for teacher
   and student. Outpost's 23 typed questions, when present: both labels side by side,
   agreement only. Idea: *a narrow model is narrow; it says "hazard" to a poem.*
9. **The trade.** Parameters, bytes, time per query and memory for student and teacher, each
   labelled (below), with a bar on a log scale (`LineChart`'s log axis or a new bar list
   with `Logarithmic scale` named) and its table twin. A link to the edge lesson for what
   number formats do to a GPT's speed, without the run (decision 9).
10. **Soft or hard.** The two arms side by side on the authored test, the teacher's mean
    entropy and the share of uncertain examples, and the code-written sentence that says
    whether the arms differ by more than their interval. Advanced: the teacher's 20 tokens
    for one query and how they were mapped to labels.
11. **Read it** (disclosure): the set's `plan.json`, one journal entry with its exact
    request and reply bytes, the funnel record, excerpts (`distil_funnel`, `distil_soft_loss`,
    `distil_read_labels`), and `curl` commands for the same routes.

Also on section 4: **Save as a dataset** writes the cleaned training lines (with labels) as
a lab dataset through the ordinary dataset route, so the person can train an ordinary run
on it in Train or open it in `lab-6t3`'s later work; the dataset's note names the set and
the teacher.

### One worked example, end to end

| Stage | Source | Operation and why | Output | Next consumer |
| --- | --- | --- | --- | --- |
| Plan | Label `medical`, style "as two or three words in a hurry", repeat 3 | Call number 89; seed = set seed + 89 | The exact prompt | Generate |
| Generate | The teacher | Temperature 0.9, top-p 0.95 | Ten lines, e.g. "first aid for broken bones" (from probe 2) | Parse |
| Parse and check | The ten lines | Lower-case, alphabet, length, preamble | Ten kept (probe 2's reply had none to remove) | Duplicates |
| Near duplicates | "first aid for broken bones" against kept lines | Character three-gram MinHash | Kept or dropped against, say, "first aid broken bone" with its similarity | Relabel |
| Teacher labels again | The line | Top 20 log-probabilities at the first answer token | `medical` with its probability; soft target over seven | Protect |
| Protect the test set | Against 280 authored and 70 outside strings | Same check | Kept unless close to an authored query | Balance, split |
| Train | `first aid for broken bones>` | Loss at the answer position: hard target `m`, or the soft distribution over `w f p m h c o` | Updated weights | Evaluate |
| Evaluate | Authored test query tagged `no keyword`, e.g. "splint for a wrist" | Student's scores at the answer position, held to the labels | A label, right or wrong, and its probability | Section 6 table row |

Everything in the table that is not from a probe is the path the code takes, not a value;
phase 5 replaces the examples with a recorded set.

## Every figure, and how it is measured or derived

| Figure | How | Label on the page; too few values |
| --- | --- | --- |
| Accuracy (teacher, student, rule, `qwen3:0.6b`) | Right answers ÷ items on the named split; a teacher answer counts as its top label from the labelling pass; an unreadable teacher answer counts as wrong and is counted apart | Measured, with "k of n" always beside it |
| 95 per cent interval for an accuracy | Wilson score interval on k of n, `evaluation/stats.py` | Measured interval, shown from n = 1 with the counts beside it, as the evaluation design's `PassRate` does (design review, 28 December 2026: the earlier "n < 20: not shown" disagreed with it) |
| Student minus teacher | Same items, paired: the difference of accuracies, with the evaluation lesson's paired bootstrap interval (2,000 resamples of items, seeded) and its exact paired test (McNemar) on the items only one got right | Measured; "the interval includes zero" sentence when it does |
| Seeds | Each seed's student scored separately; the headline is the median seed, every seed in the table; the interval is per seed (items, not seeds) | Measured. One seed: "one seed; another may differ" |
| Teacher-written test accuracy | Student against the teacher's own labels on the held-back tenth of the set | Measured, labelled "graded against the teacher's labels" |
| Agreement with the teacher | Share of items where the student's label equals the teacher's | Measured |
| Copied mistakes | On authored-test items the teacher got wrong: student same wrong label / other wrong / right, as counts. Expected same-wrong count if the student's wrong answers there were spread evenly: (items both got wrong) ÷ 6, worked out. (Design review, 28 December 2026: the earlier expectation, fitted to the student's errors on other items, was itself learnt from the same teacher, so it already contained copying and would hide it.) Check: 12 items both wrong, 9 with the teacher's label → 9 against 2 expected | Measured counts; expected count "if spread evenly, worked out". Fewer than 5 teacher errors: listed, no expectation |
| Confusion matrix | Counts of (gold, predicted) on the authored test | Measured |
| Teacher entropy, uncertain share | Mean over training lines of −Σ p log p of the renormalised label distribution (natural log, nats); share with top p < 0.9; mean unmatched mass | Measured, from the labelling pass |
| Funnel counts | Lines entering and leaving each step, by reason, with three examples | Measured |
| Coverage | Counts per label and step; length histogram; distinct words; top words; own-label-name share; authored-test word coverage | Measured |
| Training curve | Loss at the answer position each update (averaged over 50 updates for display), teacher-written validation accuracy and dev accuracy at update 0 and 8 evenly spaced checks | Measured |
| General requests | 20 authored with a code check (a number in the reply, a word reversed); teacher's reply at temperature 0, thinking off, 64 tokens | Measured pass count. The student's row says "gives a label only (by design)" |
| Out-of-scope and nonsense | Share labelled `other`; mean top probability | Measured |
| Student size | `sum(p.numel())`; bytes = parameters × 4 | Measured count; bytes worked out |
| Teacher size | `general.parameter_count` and `quantization_level` from `/api/show` | Reported by Ollama; the file's size on disk is not shown (the lab does not read Ollama's store) |
| Teacher memory | `size` and `size_vram` from `/api/ps` after the check (as `edge/ollama_reference.py` `_memory`) | Reported by Ollama; absent if the model was unloaded |
| Student memory | Bytes of its weights (worked out); process memory is not measured (the student runs inside the lab's server process, decision 9) | Worked out |
| Student time per query | Batch of 1, CPU, at the server's own thread count (`torch.get_num_threads()`, recorded), each authored test query once after 5 warm-up queries; median and range. **Not** `torch.set_num_threads(1)` in a server thread (design review, 28 December 2026): the setting is process-wide and would slow every other request the server is serving; the lab sets one thread only in child processes (`edge/worker.py`, `inspect/model_debugger_worker.py`) | Measured, "this Mac's CPU, {n} threads, inside the lab's server", load average before and after |
| Teacher time per query | From the labelling pass on the authored test: `prompt_eval_duration` + `eval_duration` per call, median and range (reported by Ollama); and the lab's own wall clock per call; `load_duration` shown apart; the processor Ollama reports (`/api/ps` `size_vram` > 0 means its GPU) | Reported by Ollama and measured by the lab, each labelled |
| Conditions | Load average before and after each job; whether a lab training run, the knowledge-base lab or an edge bench was active (the overlap flags edge uses); other models listed in `/api/ps` before and after a teacher job; Ollama version; the teacher's digest from `/api/tags` | Recorded beside every result |

**Not on the page, and why:** a cost in money (no figure the lab measured); speed on a
phone or a Raspberry Pi (not measured); "the student is X times faster" as one number
(two different processors, CPU and GPU; the page shows both times with their processors
and no ratio, decision 12).

## Intervals: taken from the evaluation lesson (`lab-asr.1`)

**Revised in design review, 28 December 2026**, after reading the evaluation design
(`2026-12-28-evaluation-lesson-design.md`, sibling worktree, commit `bb9cf088`). That
design **owns** the statistics and their display; this lesson owns none of them:

| Piece | Owner | This lesson uses |
| --- | --- | --- |
| `modellab/evaluation/stats.py`: Wilson 95 per cent interval, the exact paired test (McNemar), the paired difference with its bootstrap interval (2,000 resamples of cases, seeded), Newcombe's unpaired interval, with `known_values.json` | Evaluation, its phase 1 (server only, no model) | Wilson for every accuracy; paired difference and McNemar for teacher against rule (the phase 1 gate), student against teacher, and soft against hard |
| `web/src/components/PassRate.tsx`, `web/src/lib/passRate.ts`, `IntervalChart.tsx` | Evaluation | Every accuracy on sections 2, 6 and 10 is a `PassRate` of kind `cases`; the kept table's interval column is an `IntervalChart` |
| Glossary entries: confidence interval, Wilson interval, bootstrap, paired comparison | Evaluation | Linked, not defined again |
| `ProcessFlow` and its `FlowRecord` | Flow diagrams (`lab-e5i`), its phase 1 | The funnel figure |
| The distillation pieces (teacher job, journal, funnel, label read-out, students, copied mistakes) | This lesson | — |

Seeds follow the evaluation design's rule: Wilson is applied to one call per item, so
each seed's student gets its own interval over the items, the headline is the median seed,
and no interval pools seeds as if they were more items.

**Order instead of a fallback.** The earlier draft planned a `distil/scores.py` copy if the
evaluation lesson had not merged. Two implementations of the same interval would drift, so
the order is fixed instead: evaluation phase 1 (statistics only, no model, no screen) merges
before this lesson's phase 1, and flow-diagram phase 1 before this lesson's phase 4. If the
owner wants this lesson first, the fallback returns as decision 17.

## Time, stopping and resuming

**Design-time probes** (not evidence, not shown; owner's Mac, 28 December 2026, load
average 55 to 103 with other agents working, Ollama 0.40.16, the teacher on Ollama's GPU
runner):

1. Labelling "how long does a car battery last for a radio" (six-topic draft guide):
   answer "communication", log-probability −0.37, "power" −1.17; 56 prompt tokens, 2
   generated; total 1.77 s of which loading 1.67 s.
2. Generation, "first aid", temperature 0.9, top-p 0.95, seed 1: ten clean lines, no
   preamble, 5 of 10 containing "first aid"; 63 tokens in 1.29 s of generation (about 49 a
   second); total 4.88 s of which loading 3.51 s (the model was loaded again between
   probes; another agent's model was in memory).
3. Labelling "tarp over a broken window" with 20 log-probabilities: 20 returned; first
   token "sh" (for "shelter") at log-probability −0.0 to two places; the next, "communication",
   at −15.65; total 3.24 s, again mostly loading.

**Estimates from these (not measured end to end):** a default set (336 generation calls,
then one labelling call per surviving line, about 2,500) takes about 15 to 25 minutes on
this busy Mac when the teacher stays loaded, and longer each time another program makes
Ollama load a different model (1.7 to 3.5 s a time in the probes). Training six students
(two arms × three seeds, Tiny, 2,000 updates at the Train form's Tiny batch size, loss at
the answer position) is
estimated at a few minutes on a quiet machine (a 100-step Tiny run took 1.51 s on the CPU,
30 November 2026; `docs/CURRENT-STATE.md`) and several times that on a busy one. Phase 2
and 3 measure both and set the limits from the measurements. 2,000 updates of 32 lines on
about 2,250 training lines is about 28 passes over the set, enough for a 107,008-parameter
model to learn the lines by heart; the training curve's dev and teacher-written accuracy at
each check shows whether it does, and decision 11's updates are re-set on dev from that
curve, never on the test (design review, 28 December 2026).

**Bounds (initial; each re-set from phase 2 and 3's measurements before the screen is
built):**

| Bound | Initial value | Measured how before fixing |
| --- | --- | --- |
| Calls per set | 600 | — (a count) |
| Raw lines per set | 6,000 | — |
| One generation call | New `Limits` `DISTIL_GENERATE`: 120 s for the next bytes, 4 minutes in all, 64 KiB reply | Phase 2: slowest of the default plan's calls ×4 |
| One labelling call | New `Limits` `DISTIL_LABEL`: 60 s next bytes, 2 minutes in all, 64 KiB | Phase 2: slowest of the labelling pass ×4 |
| A generation or labelling job | 90 minutes wall, then it stops as if Stop were pressed and can be resumed | Phase 2: the default plan's time ×3 |
| A training job | 60 minutes wall per job, Stop between updates | Phase 3: the default job's time ×5 |
| Journal | 16 MiB per set | 600 × 64 KiB would be 38 MiB; the real reply sizes are measured in phase 2 |
| Relabel journal (`relabel.jsonl`) | 32 MiB per set (added in design review) | About 3,000 replies of four positions × 20 alternatives, each alternative with its token, log-probability and bytes: estimated 5 KB a reply, 15 MB; measured in phase 2 |
| Sets kept | 20, and 256 MiB in all | — |
| Students kept | 50 (each arm and seed is one file of about 0.43 MB for Tiny, 3.3 MB for Small) | — |
| Edited prompt | 2,000 bytes; label guide is fixed | — |

**Stop and resume.** A generation or labelling job checks Stop between calls; the call in
flight finishes or reaches its limit (the page says "stopping after the current call",
up to the call's limit). Every finished call is appended to `journal.jsonl` (request body
SHA-256, the request's settings, the reply bytes, Ollama's durations, the lab's clock)
and flushed before the next call. **Resume** walks the plan and skips every call whose
entry is in the journal; the funnel is re-run from the journal. A restart of the lab
leaves a job marked `running` on disk; on start-up it is shown as **left running** (as the
agents lab's durable steps do) and can be resumed. Resume refuses, with the reason, if the
teacher's digest or Ollama's version differs from the set's record ("the teacher has
changed; start a new set"), because a set must have one teacher. Whether the same seed
gives the same text twice in Ollama is **not verified** and the design does not depend on
it: the journal, not regeneration, is the record.

A training job saves each arm and seed when it finishes; **Resume** trains only the
missing ones. A stopped arm is discarded (Tiny arms take a minute or so; saving mid-arm
would need the optimiser and random state, decision 13).

**What a quiet machine needs.** For phase 5's recorded evidence: Ollama with only the
teacher loaded, no lab training, no other agents (load average under 4 on 12 cores),
about an hour. The page shows the load average beside every result so a person can see
when theirs was not quiet.

## How it fits the architecture

### Server: new package `server/modellab/distil/`

| Module | Does |
| --- | --- |
| `task.py` | The task as data: labels, guide, alphabet, styles, prompts; the authored sets loaded from `distil/authored_test.json`, `outside.json` with a test that checks tags, counts and that no authored query is in another split |
| `teacher.py` | Generation and labelling calls through `knowledge/ollama_transport.py` (synchronous client, as the agents lab and edge reference use it), `think: false`, the new `Limits`; reading the top 20 log-probabilities into a label distribution (`read_labels`); `/api/show`, `/api/tags` digest, `/api/ps` before and after |
| `rule.py` | The keyword rule |
| `journal.py` | Append-only journal with flush, read back with a byte limit, digest check |
| `generate.py` | The plan and the generation and labelling jobs: one at a time, a thread, Stop, Resume, left-running state |
| `funnel.py` | The steps above, as pure functions over journal lines; reuses `datasets/cleaning.py` `minhash` and `similarity`; takes the protected set as an argument |
| `train.py` | The student trainer (`thinking/steps.py`'s pattern): per-example batches padded at the end with id 0, logits gathered at each example's answer position, hard or soft cross-entropy over all 44 characters (target zero outside the seven initials), `make_optimiser` and `update_weights` from `training/loop.py`, `lr_at`; runs inside `knowledge.inspect(work)` as the worked-steps run does (the knowledge-base lab's lease, not the model slot; see the audit) |
| `counts.py` | The word-count student (naive Bayes, hard and soft) |
| `topics.py` | The topic-specific funnel steps (teacher labels again, balance), kept out of `funnel.py` so `lab-6t3` can import the rest |
| `evaluate.py` | All sets, all arms, copied mistakes, speed, conditions; intervals from `modellab.evaluation.stats` |
| `store.py` | `<data>/distil/sets/<id>/` (`plan.json`, `journal.jsonl`, `relabel.jsonl`, `funnel.json`, `set.jsonl`) and `<data>/distil/students/<id>/` (`settings.json`, `arm-<arm>-seed-<n>.pt` weights only, `evaluation.json`), written in a `.making-<id>` folder and renamed, every file through `downloads/safefs.py` as edge does |
| `routes.py` | `APIRouter(prefix="/api/distil")`: `GET /overview` (Ollama reachable is **not** checked here; limits, task, counts; contacts nothing); `POST /teacher-check` (dev split; `require_page`); `POST /sets` (plan settings; starts the job), `GET /sets`, `GET /sets/{id}`, `POST /sets/{id}/stop`, `POST /sets/{id}/resume`, `POST /sets/{id}/clean` (re-run the funnel, no model), `POST /sets/{id}/dataset` (save as a dataset); `POST /students`, `GET /students/{id}`, `POST /students/{id}/stop`, `POST /students/{id}/resume`; `POST /students/{id}/evaluate` (`include_teacher_general`, `include_small_reference`: the only other calls that contact Ollama) |

Shared files touched, a few lines each: `app.py` (router, service, stop at shutdown),
`deletion_kinds.py` (kinds `distil-set`, refused while a student made from it exists
unless the preview lists and deletes them together, and `distil-student`), `reset_data.py`
(collection `distil`), `knowledge/ollama_transport.py` (the two `Limits`, with the
reason), `source/excerpts.py`, `text_limits.py` (the prompt limit, in `GET /api/limits`),
`docs/glossary.md`.

**Refusals.** One teacher job at a time; a teacher job and an edge bench or Ollama
reference refuse each other through the lock edge shares with the Model tree (each would
change the other's timings); a training job refuses while the knowledge-base lab is busy
and holds that lab's lease while it trains, exactly as the worked-steps run does; it does
not take the lab's model slot, so a Train run is neither refused nor held back by it, and
an overlapping Train run is recorded with the result (design review, 28 December 2026). A
teacher job is not refused while a lab run trains; it is recorded.

**What holds what, and for how long.** A teacher job holds no lab lease and keeps the
teacher loaded in Ollama only as Ollama itself decides (the lab never unloads a model,
as edge decided). A training job holds the knowledge-base lab's lease for its whole length
(estimated minutes, measured in phase 3). Evaluation of a student holds it for the
student's part (seconds) and not during teacher calls.

**Privacy.** A set holds no personal data unless the person writes it into the edited
prompt; the edited prompt is kept in `plan.json` and shown on the page only. Outpost's 23
questions are read from the checkout at evaluation time and **not stored**; only the
labels and agreement are kept, with the questions' file SHA-256. The `outpost`
checkout path is found as `outpost_chat` finds it, or `MODELLAB_OUTPOST_CHECKOUT`.

### Web: `web/src/features/distil/`

`DistilScreen.tsx` (sections 1 to 11), `distilFlow.ts` (the adapter from `funnel.json`'s
`stages` to the shared `ProcessFlow`'s `FlowRecord`, tested against the fixture; replaces
the earlier `PipelineFlow.tsx`, design review), `Coverage.tsx`, `TeacherCheck.tsx`,
`StudentTraining.tsx` (`LineChart`), `KeptTable.tsx`, `CopiedMistakes.tsx` (two
`Heatmap` confusion matrices with numbers in every cell, not colour alone),
`LostPanel.tsx`, `TradePanel.tsx`, `SoftOrHard.tsx`, `distilApi.ts`, `distilMath.ts`
(medians, the code-written sentences, recomputed from raw rows so a test can check them),
`distil.css` (tokens only), `distilFixture.json` made by the server code on a scripted fake
teacher with a drift test, `distilEvidence.json` (phase 5). Reused: `TableScroll`,
`StateViews`, `GlossaryTerm`, `ControlHelp` (every control in the settings inventory),
`ConfirmDeletion`, `CodeExcerpt`, `Histogram`, `Heatmap`, `LineChart`, `BarList`,
`OllamaLocalOnly`, and from the sibling designs `ProcessFlow`, `ProcessFlowTable`,
`PassRate`, `IntervalChart`. Shared: `nav.ts` (one item in Build with models), the router,
`patterns.ts` (a new Map card `distillation` with status `runs`, and `synthetic-data` with
status `runs`; the `evaluation-set` card gains `/distil`), the Datasets screen (a set saved
as a dataset shows its note).

### States

Loading, empty ("No set yet: check the teacher, then write a set" with the recorded example
from phase 5 beside it), and error with retry for every query; Ollama absent, not
local-only (`OllamaLocalOnly`) or without `qwen3:1.7b` (sections 2, 3, 8's teacher column
and the reference say so; sections 4 to 7 still open saved sets and students); a job left
running by a stopped lab; the teacher changed since the set was made (resume refused);
a set whose funnel left fewer than 20 lines for a label (training refused with the label
named); Outpost checkout absent (its rows say so); a stopped training (arms done kept,
Resume offered); a student whose set was deleted (refused by deletion; a reset removes
both). Keyboard order follows the sections; job progress in a live region; no animation.

## Rules that bind it

- **Connecting out.** Only `127.0.0.1` Ollama, and only from **Check the teacher**, **Start
  or Resume** a set, and **Evaluate** with the teacher's general requests or the
  `qwen3:0.6b` reference ticked. Opening the screen, the overview, saved sets and **Re-run
  cleaning** contact nothing. Nothing is downloaded.
- **Source locks.** None edited. `training/worker.py`, `training/auxiliary.py` and
  `datasets/cleaning.py` (unlocked) are called, not changed. `python scripts/relock.py
  --check` unchanged after each phase.
- **Fresh clone on Linux.** Every test uses the scripted fake Ollama
  (`server/tests/fakes/ollama.py`, extended with `logprobs`) and the CPU; the real-Ollama
  tests skip with a stated reason through `server/tests/prerequisites.py` when Ollama or
  the model is absent; the Outpost tests skip without the checkout.
- **Test set hygiene.** No setting is chosen with the authored test or Outpost's 23 in
  view; tests check that the dev split, not the test split, is what section 2 and the
  training curve read. The ledger row of each phase that chooses a setting (guide wording,
  threshold, cap, updates) names the dev figures it was chosen on.
- **Licence (design review, 28 December 2026).** The lab shows no Ollama model's licence
  today (it shows the MiniLM bundle's on Retrieval and the pinned Qwen3-0.6B checkpoint's
  in chat tuning, both from downloads). So the place is new: the teacher's card in section
  2 shows the `license` field of `/api/show` as Ollama reports it (first line, SHA-256,
  full text behind a disclosure, the date read), and nothing else. No sentence on the page
  or in the guide says what the licence permits, forbids or means for training on outputs
  until phase 5 quotes the exact words with the date and file read; until then the page
  says only "The teacher's licence, as Ollama reports it, is below; read it before using
  what a model writes outside this lab." The lab's earlier record that the Qwen3-0.6B
  checkpoint is Apache-2.0 (`2026-12-03-chat-model-fine-tuning-design.md`) is about other
  weights and is not quoted as this model's terms.
- **Teaching text.** British spelling, sentence case, plain words; only what was measured
  or what the code does; new terms in `docs/glossary.md`.

## The teacher's licence, read 28 December 2026

This note is a reading of a licence text by a coding agent. It is not legal advice, and
nothing in it says what the law allows. It closes the phase 1 item "read the local licence
text first" (decision 15) for the builder's decision only; no page or guide text is changed
by it (below).

**How it was read, contacting nothing.** No Ollama command was run and no request was sent,
not even to `127.0.0.1`. The manifest of the installed model in the local store,
`~/.ollama/models/manifests/registry.ollama.ai/library/qwen3/1.7b` (1,022 bytes), lists the
model's layers. The digest the recorded run names for its teacher (`students/frozen.json`),
`sha256:8f68893c…30e7`, is not the SHA-256 of that 1,022-byte file (which is `0f45bae8…`): it
is the manifest's last layer, an 859-byte blob that is the same manifest without that layer,
and whose SHA-256 matches its name (design review, 28 December 2026). Its layer of type
`application/vnd.ollama.image.license` is `sha256:d18a5cc71b84bc4af394a31116bd3932b42241de70c77d2b76d69a314ec8aa12`,
11,338 bytes. The blob of that name under `~/.ollama/models/blobs/` was read, and its SHA-256
computed with `shasum -a 256` matched its name. That this layer is what `/api/show` returns as
`license` was not checked (no call was made); it is the only licence layer the manifest has.

**Which licence.** The text is the **Apache License, Version 2.0** ("Apache License /
Version 2.0, January 2004"), sections 1 to 9 and the appendix, ending with the filled-in
notice "Copyright 2024 Alibaba Cloud / Licensed under the Apache License, Version 2.0". It is
the same name the ledger recorded from Ollama's web page on 6 December 2026 (the row "Second
local Ollama model chosen"); this note is the first reading of the text itself.

**What it says about outputs, training and datasets: nothing by name.** The words "output",
"train", "dataset" and "model" do not occur in it (counted with `grep -i -o`). "Generated"
occurs twice, neither time about a model ("generated documentation", in the definition of
"Object" form, and "a display generated by the Derivative Works", in section 4(d)). The
sentences that bear on the lesson, quoted exactly:

- Definition of "Work": "the work of authorship, whether in Source or Object form, made
  available under the License". The text does not say which of the files Ollama installed
  (the weights, the template, the parameters) the notice covers; this note takes it to cover
  at least the weights.
- Definition of "Derivative Works": "any work, whether in Source or Object form, that is
  based on (or derived from) the Work and for which the editorial revisions, annotations,
  elaborations, or other modifications represent, as a whole, an original work of authorship."
- Section 2: each Contributor grants "a perpetual, worldwide, non-exclusive, no-charge,
  royalty-free, irrevocable copyright license to reproduce, prepare Derivative Works of,
  publicly display, publicly perform, sublicense, and distribute the Work and such Derivative
  Works in Source or Object form."
- Section 4: "You may reproduce and distribute copies of the Work or Derivative Works thereof
  in any medium, with or without modifications, and in Source or Object form, provided that
  You meet the following conditions", of which (a) is "You must give any other recipients of
  the Work or Derivative Works a copy of this License" and (b) "You must cause any modified
  files to carry prominent notices stating that You changed the files".
- Section 7: "You are solely responsible for determining the appropriateness of using or
  redistributing the Work and assume any risks associated with Your exercise of permissions
  under this License."

**A plain reading.** The licence grants rights in the Work and its Derivative Works, and its
conditions (section 4) are on redistributing those; sections 3 and 6 add a patent clause and
a trademark clause, neither about outputs. It does not say whether text the model writes, or a
model trained on that text, is a Derivative Work, and it contains no term that forbids using
the model's outputs to train another model. So decision 15's stop condition ("if it forbids
training another model on outputs, the lesson stops") is **not met by this text**. Whether a
student or a synthetic set counts as a Derivative Work is a legal question the text leaves
open, and section 7 puts that judgement on the user. Terms the model's makers or Ollama may
publish elsewhere (a model card, terms of use) were not read: nothing connected out, and
they stay **to be read and quoted with a date**.

**What the lesson does that these sentences touch.**

- **On the person's own machine.** A set the teacher writes, its labels and readings, and
  the students trained on it are kept under `<data>/distil/` and never sent anywhere. "Save as
  a dataset" makes a lab dataset from the training lines, also local. Neither copies the Work
  (no weights are copied or changed), and nothing is redistributed.
- **The recorded run committed to this repository**, which is pushed to GitHub (the gates
  run there; whether the repository is public was not checked). No weights are committed,
  neither the teacher's nor any student's. What of the teacher's output is committed:
  - `server/tests/fixtures/distil/recorded_set/generation.jsonl`: all 336 generation replies'
    text, compacted (3,236 lines as split at Generate, 149 of them empty), with each call's
    settings and Ollama's metrics;
  - `recorded_set/labels.jsonl`: 1,923 labelling calls, each with the generated line, the
    label the teacher gave and its reading over the seven labels (not the raw reply);
  - `generation_replies.json` (10: the first generation call of each of the seven labels and
    three labelling replies) and `teacher_replies.json` (7): whole raw replies with the exact
    requests;
  - `teacher_check_dev.json`: the teacher's reply and reading on the 70 development queries;
    `teacher_check_dev_attempts.json`: the three failed attempts' rows, trimmed;
  - `students/teacher_test.jsonl` and `students/teacher_test_replies.jsonl.gz`: the teacher's
    replies on the 210 test queries and 50 outside-task strings (the 30 nonsense strings and
    the 20 searches the library does not cover; 260 rows), the second file whole, with
    Ollama's top 20 tokens at each position;
  - `students/final.json` (the teacher's label on each test query) and
    `students/development.json` (the students' figures on the teacher's held-back lines)
    (design review, 28 December 2026);
  - `web/src/features/distil/distilFixture.json` and `distilRecorded.json`, reduced from the
    above by the lab's code;
  - a few of the teacher's lines quoted as examples in documents and code comments (for
    example "how to cook without electricity" in `distil/funnel.py`'s docstring and in this
    design).

  The queries the teacher was asked about (the authored sets in `server/modellab/distil/`)
  were written for this repository, not by the teacher.

**Page and guide checked.** The page's dataset line ("The teacher's licence, as Ollama reports
it, was not read by the lab. Read it before using what a model writes outside this lab.",
`distil/lab.py`) and `teacher.py`'s note say the **lab's code** does not read the licence,
which is still true; the guide says nothing about the licence. Nothing on either contradicts
the text, so neither was changed. Showing the licence's name on the page is the phase 2 card
already designed above ("Licence" under the rules) and stays unbuilt.

**What the owner should decide** (each in a line; the recommendation is the coordinator's):

1. Keep the teacher's committed outputs (above) in a repository that is pushed? **Recommended:
   yes, while the repository is private or the owner is content with them public**; the text
   read forbids nothing here, and the outside terms are unread.
2. Add a provenance note beside the recorded run naming the teacher, its licence (Apache 2.0,
   the blob's SHA-256) and that the lines are the model's writing, and a line in
   `THIRD-PARTY.md` (which does not mention them today)? **Recommended: yes**; it costs a
   paragraph and section 4(a) shows the licence's own habit of travelling with the work.
   `THIRD-PARTY.md`'s "Text" section lists text in the repository and its licence, but every
   entry there has a licence its source states for that text, which the teacher's lines do
   not, so the line is not added without this decision. The line proposed for that section
   (design review, 28 December 2026): "The distillation lesson's recorded run
   (`server/tests/fixtures/distil/` and the files reduced from it) holds text written by the
   local model `qwen3:1.7b` (Ollama digest `8f68893c…`), whose local licence text is the
   Apache License 2.0 (blob `sha256:d18a5cc7…`, read 28 December 2026). That text says nothing
   about what the model writes; terms published elsewhere were not read."
3. Let the page name the licence ("Apache License 2.0, as Ollama's local copy reads") ahead
   of phase 2's card? **Recommended: no**, keep to the designed card, which shows the field
   as Ollama reports it and says nothing about what it permits.
4. Read the model makers' and Ollama's published terms in a phase allowed to connect, with
   the date? **Recommended: yes, before any student or set leaves this machine** (an export
   for Outpost included).

## Glossary entries this needs

Distillation (knowledge distillation); Teacher model; Student model; Synthetic data;
Hard labels (hard targets); Soft targets (teacher probabilities); Log-probability
(`logprobs`, top log-probabilities); Unmatched mass; Label guide; Test-set protection
(decontamination); Class balance; Data coverage; Copied mistakes; Out-of-scope input;
Top-p (nucleus sampling) if the inference lesson (`lab-asr.3`) has not added it;
Confidence interval and the paired method come from `lab-asr.1` and are linked, not added here.

## Outside claims the lesson would like (all to be read and quoted with a date)

None reaches the page until a phase with the owner's permission to connect reads it.

- Hinton, Vinyals and Dean (2015), "Distilling the knowledge in a neural network"
  (arXiv 1503.02531): soft targets, the softening temperature.
- Sanh and others (2019), DistilBERT (arXiv 1910.01108): a smaller model trained against a
  larger one's outputs.
- Wang and others (2022), "Self-Instruct" (arXiv 2212.10560): a model writing its own
  training data, with filtering of near-duplicates.
- A source for the owner's statement that narrow production models are made this way;
  none chosen yet. Without one, the page says what the lesson shows and not what industry
  does.
- Ollama's documentation of `logprobs` and `top_logprobs` and their limits (the lesson's
  use rests on the local probe, which stays the evidence).
- The terms of use of Qwen3's outputs for training another model (the licence of the
  weights is in Ollama's `/api/show` `license` field, **not read**); phase 1 reads it
  locally and the guide quotes it.

## Deliberately left out

- **Token-level soft targets** (above), and a **Qwen student** (locked, a download, off by
  default).
- **Training on the teacher's free text** (answers, explanations): no exact score.
- **A model as grader** of the student: the evaluation lesson's warning; every score here
  is code.
- **The softening temperature** (decision 6) and **mixing teacher labels with hand labels**:
  each is one more arm; later experiments.
- **Many teachers, or the teacher improving its own data over rounds.**
- **The edge bench on the student** (decision 9).
- **Changing `lab-6t3`'s design or anything in Outpost.**

## Risks and what a reviewer should press on

- **The authored test is the builder's, not people's.** Its habits may be closer to the
  teacher's (both are language models) than real typing is. Press on: is the gap between
  teacher-written and authored scores reported as "different source", never "real users"?
- **Leakage through near-duplicates.** Press on the protect step's threshold on short
  queries: a reviewer should look at the closest surviving pairs between training lines
  and the test split.
- **Tuning on the test.** Every choice (prompt, guide, threshold, cap, updates) must be
  traceable to dev. Press on the training curve's split.
- **Label readout.** The first-token mapping must not credit a label for a token that
  starts two labels; the uniqueness check must run on the real teacher in phase 1.
- **Soft ≈ hard.** If the teacher is nearly always certain, the soft arm shows no
  difference, and the page must not imply it should have. Press on the code-written
  sentence.
- **Copied-mistake expectation.** Changed in design review to an even spread over the six
  wrong labels, because an expectation fitted to the student's other errors already holds
  what it learnt from the teacher.
- **A busy machine and Ollama's other users.** Other agents load other models, so the
  teacher reloads; `load_duration` is shown apart and the conditions are recorded.
- **The teacher's licence for training** (above): read on 28 December 2026 (Apache 2.0, no
  term on outputs; see "The teacher's licence, read 28 December 2026"); outside terms unread.
- **Small numbers.** 30 per label on the test; per-tag cells of five or more items have wide
  intervals; the page shows counts.

## Testing and acceptance

- **Server, pure**: the funnel on authored fixture replies (every reason, counts, examples,
  conflicts, protect step finds an exact and a near copy of a test query); `read_labels`
  on recorded log-probability replies (including a token that starts two labels, and
  unmatched mass); the keyword rule and the word-count student against hand-worked values; the hard and soft
  losses against a hand computation on a 2-example batch; padding does not change the
  answer-position logits (a causal-mask test); held-to-labels readout.
- **Server, jobs**: generation against the scripted fake with Stop after call 3, Resume,
  and a restart in between (journal entries once each); a changed digest refuses Resume;
  limits; one job at a time; a 50-update training on a fixture set holding the knowledge-base lab's lease,
  Stop, Resume of missing arms; evaluation record complete.
- **Routes**: overview contacts no Ollama (a fake that fails if called); deletion preview
  and dependency refusal; reset; limits in `GET /api/limits`.
- **Real Ollama** (skips without it): the teacher check on dev, the first-token uniqueness
  check, one 7-call set.
- **Web**: every section's states against `distilFixture.json`; sentences and medians
  recomputed from raw rows; the flow's table twin equals the funnel record; matrices have
  numbers in cells; keyboard paths.
- **End to end**: a seeded set and student at 1440 and 390 px, both themes, by keyboard; no
  request to Ollama on opening.
- **Acceptance (`lab-sf8`)**: a second agent follows the worked example on the recorded set,
  recomputes every figure on sections 4 to 10 from the saved files, and checks every label.

## Phases (each one builder and one reviewer)

1. **Task, sets and the teacher check** (server core, real model; after evaluation phase
   1 has merged). `task.py`, the authored sets committed before anything else and their
   reviewer pass, `rule.py` with its word lists, `teacher.py` (labelling only),
   `read_labels`; the teacher and rule on dev through `evaluation/stats.py`, the
   first-token and unmatched-mass check, the temperature check on five queries, the
   teacher's entropy on dev, and the licence read, recorded in the ledger. **Gate:** the
   paired interval for teacher minus rule above zero, or the guide is revised on dev.
   Needs Ollama and `qwen3:1.7b` on the owner's Mac; tests run on fakes. Its tests prove
   what they claim only if the fake's replies are copies of real ones: the recorded
   `logprobs` replies come from the real teacher on dev queries, with the request that
   made them, not written by hand.

   **As built, 28 December 2026, reviewed the same day. Outcome: attempts 1 to 3 failed the
   gate; attempt 4 (below, added by the reviewer) passed it, so phase 2 may start.** Code in `server/modellab/distil/`: `task.py` (labels, guide, alphabet,
   the labelling prompt and request, the authored sets and their split), `rule.py`,
   `teacher.py` (labelling call, `describe`, `read_labels`), `check.py` (the teacher check);
   one new named limit, `DISTIL_LABEL`, in `knowledge/ollama_transport.py` (60 s for the
   next bytes, 2 minutes in all, 64 KiB; `describe` reuses `EDGE_METADATA`). Tests:
   `test_distil_task.py`, `test_distil_rule.py`, `test_distil_teacher.py`,
   `test_distil_check.py`, all on the scripted fake; one opt-in real check
   (`MODELLAB_TEST_REAL_OLLAMA=1`, skips without `qwen3:1.7b`).

   - **Authored sets** (`authored_test.json`, `outside.json`), written by the building
     agent and committed (`55af23a9`) before any teacher call on them: 40 queries per
     label, split by code (`task.split`, seed 20261228) into 10 dev and 30 test per label;
     every test-split label has each of `plain`, `no keyword`, `slip`, `long` at least five
     times (the lowest are 5: `power` and `other` long, `water` slip). Seven written rules
     decide the queries that are ambiguous on purpose; each such query names its rule.
     `no keyword` and `long` are computed by code and a test checks them. The outside
     set has the design's 30 nonsense strings, 20 general requests (each with its
     accepted answers, checked as a whole word) and 20 searches outside the library. **Every
     label still awaits the reviewer's check**; the file records that, and the sentence the
     page will show is built from it (`task.authorship_sentence`). One authored query,
     "splint for a wrist", is the design's own worked example.
   - **Keyword rule** exactly as the review defined it; its lists, read from the guide, are
     water: water, storing, finding, purifying, rationing, drinking; food: food, keeps,
     cooking, stores; power: light, batteries, generators, cuts; medical: medical, first,
     aid, medicines, injuries, illness; hazard: hazard, floods, storms, snow, fire;
     contact: contact, neighbours, family, plans, radios, news, messages. It gets 25 of
     the 70 dev queries right (and 119 of all 280).
   - **Statistics** from `modellab.evaluation.stats` only (`rate`, `paired` with the
     teacher as a and the rule as b). Where this design says "paired bootstrap interval"
     or "shown from n = 1", the shared contract wins: the interval is Bonett and Price's
     with McNemar's exact p, and the shared rule shows an interval from 5 cases. The gate
     passes only on the verdict `a-more` (interval above zero and p below 0.05).
   - **Read-out as built.** Leading spaces and punctuation stripped, lower-cased, a token
     counts for the one label it is a non-empty start of. `unmatched` is all the mass on no
     label, the unlisted mass beyond the top 20 included (kept apart as `unlisted`); a
     reply with unmatched above 0.5, or none on any label, is unreadable and counts as
     wrong. Entropy and the uncertain share are over readable replies only.
   - **The gate, on the dev split only** (the test split was never sent), `qwen3:1.7b`
     (Ollama 0.40.16, digest `8f68893c…30e7`, 2,031,739,904 parameters, Q4_K_M, on the GPU
     runner: `size_vram` equal to `size`, 1,451,533,270 bytes), load average 41 to 62 with
     other agents working. Three labelling prompts were tried; each change and its reason
     is in `task.py` beside `QUESTION`, and the failed records in
     `tests/fixtures/distil/teacher_check_dev_attempts.json`:

     | Prompt | Teacher | Rule | Both right, only teacher, only rule, both wrong | Teacher minus rule, interval, p | Verdict | Unreadable |
     | --- | --- | --- | --- | --- | --- | --- |
     | 1. Guide, "Answer with the topic only.", query | 37 of 70 | 25 of 70 | 14, 23, 11, 22 | +0.171, 0.008 to 0.325, 0.058 | edge | 23 |
     | 2. As 1, the question naming the seven answers | 23 of 70 | 25 of 70 | 13, 10, 12, 35 | −0.029, −0.161 to 0.105, 0.832 | cannot-tell | 16 |
     | 3. Library named first, query, then the question (kept) | 23 of 70 | 25 of 70 | 11, 12, 14, 33 | −0.029, −0.172 to 0.116, 0.845 | cannot-tell | 42 |

     Why they fail, from the replies: with prompt 1 the teacher often echoed words of the
     query ("family emergency plans", "bottled w"); with 2 it gave `other` to 38 of 70
     (including "how to stop a nosebleed"); with 3, 42 of 70 replies began "The search
     query", so the first answer position, the only one read, held no label. Prompt 3 was
     measured twice with the same result (temperature 0 is deterministic here). Its
     record is `tests/fixtures/distil/teacher_check_dev.json`; per label the teacher got
     water 1, food 1, power 1, medical 6, hazard 5, contact 2, other 7 of 10. I stopped
     after the third prompt, as decided before running it, so as not to tune the prompt
     to 70 queries.
   - **Read-out figures (prompt 3, 28 readable replies):** mean label entropy 0.021 nats;
     1 of 28 with top probability below 0.9 (0.036), so by decision 6 the soft arm would
     be **an advanced note**, though 28 readable replies are a thin basis. Mean unmatched
     mass 0.60, the worst five all 1.0 (preambles); mean unlisted mass 2×10⁻⁸. First tokens
     the teacher wrote: the label's whole name for six labels and "h" for hazard; "The"
     started no label; no listed token started two labels.
   - **Temperature.** Five dev queries labelled at temperature 1 as well: the same 20
     tokens in all 15 comparisons (5 per prompt); log-probabilities differed by at most
     0.142 nats (prompt 1), 0.030 (2) and 0.0 (3). A repeat at temperature 0 (prompt 3)
     gave identical log-probabilities. Whether the differences under prompts 1 and 2 come
     from the temperature was **not settled** (no same-temperature repeat was made for
     them).
   - **Time per call** (prompt 3): Ollama's prompt and generation time median 106 ms (62 to
     204); load 1.3 ms median, 2,096 ms once when the teacher was loaded; the lab's clock
     median 166 ms (98 to 2,318). The 75 calls took 15 seconds.
   - **Reference `qwen3:0.6b`** (not the gate; 751,632,384 parameters, Q4_K_M), same
     queries: 15, 15 and 31 of 70 with prompts 1 to 3 (rule 25); verdicts cannot-tell,
     edge (the rule ahead) and cannot-tell; 0 unreadable with prompt 3.
   - **Real replies for the fake:** `tests/fixtures/distil/teacher_replies.json`, seven
     replies from prompt 3 with their exact requests (four readable, three unreadable, one
     at temperature 1); `read_labels` and the fake are tested against them.
   - **Not done in phase 1:** the licence (`/api/show` `license`) was not read or recorded,
     as the brief for this phase said a later phase reads and quotes it, so decision 15
     is still open. No generation, funnel, trainer, route or screen.
   - **What it would take to go on (for the owner, decision 4):** the read-out reads only
     the first answer position, so a teacher that opens with a preamble cannot be read.
     Options, none tried: (a) constrain the reply with Ollama's `format` (a JSON schema
     whose one field is an enum of the seven labels) and read the label at the position
     where the value starts; (b) a few worked examples in the prompt, written apart from
     the dev and test splits; (c) a stronger teacher, which would need a download; (d) a
     label set or guide the teacher reads better. Each is another choice made on dev, and
     the dev split has already chosen among three prompts.

   **Review, 28 December 2026 (the phase 1 reviewer).** Labels checked blind: the reviewer
   labelled all 280 queries from the guide and the seven rules alone, shuffled, without ids
   or labels, then compared: 280 of 280 agree, none disputed or removed. Seven test queries
   were near-copies of dev ones ("sandbags for floods" against dev's "sandbags for
   floodds"); the test side was reworded, labels kept, so dev and its recorded replies are
   unchanged and attempts 1 to 3 stand as scored. The rule now gets 118 of 280 (25 of 70 on
   dev, unchanged).

   **Attempt 4, stated before it was run (the fourth and final attempt on these 70 dev
   queries).** Decided by the orchestrating agent under the owner's delegation, because
   16 to 42 of 70 replies in attempts 1 to 3 could not be read at all, so those failures
   measured the reading method as much as the teacher (with prompt 1, 37 of the 47 readable
   replies were right). Its only change is the reading method:
   - the prompt is prompt 1 (written before any result was seen): the guide, then the
     question, then `Query: {query}`, with only the sentence about the reply's form changed,
     from "Answer with the topic only." to "Answer with a JSON object whose label is the
     topic.";
   - the request adds Ollama's `format`, a JSON schema for an object whose one required
     field `label` is a string with the seven labels as its `enum`, and raises `num_predict`
     from 4 to 16 (the object for the longest label is under ten tokens, estimated; the
     schema's grammar allows white space between the parts; 16 still bounds the reply);
   - the hard label is read from the parsed reply; a reply that does not parse as that
     object is unreadable and counts as wrong, as before;
   - no worked examples, no label-set or guide change, no other wording change.
   It runs once, on dev only, with the same gate (`stats.paired` verdict `a-more`). If the
   verdict is `edge` or `cannot-tell`, the gate fails and stays failed: nothing else is
   tried on these 70 queries. The test split stays unsent either way.

   **Attempt 4's result (run once, 28 December 2026, 04:42 UTC).** Teacher 59 of 70, rule 25
   of 70; both right 24, only the teacher 35, only the rule 1, both wrong 10; teacher minus
   rule +0.486, interval 0.345 to 0.600, exact p 1.1×10⁻⁹: verdict `a-more`, **the gate
   passes**. No reply was unreadable: every reply parsed as the object, all 70 with the
   value at the fifth token (`{"`, `label`, `":`, ` "`, then the label), 7 or 8 tokens
   generated, the largest reply 10,747 bytes. Per label: water 5, food 9, power 8, medical
   9, hazard 9, contact 10, other 9 of 10. Of the 11 wrong, 8 are `other` given to a query in
   the library (four water queries such as "ceramic fliter for a jerrycan", "how long do
   tins last", two power queries, "reocvery position steps"); "drinking water after floods"
   went to hazard, which is rule 1's own example, so the teacher does not apply the
   authored rules it is never shown. Same `qwen3:1.7b` (digest `8f68893c…30e7`) on the GPU
   runner; load average 70 before and 75 after on 12 cores; Ollama's prompt and generation
   time median 221 ms (143 to 339), the lab's clock median 244 ms (162 to 2,129, the slowest
   with 1,867 ms of loading); the 75 calls in 21 seconds. The five temperature-1 repeats:
   the same 20 tokens, log-probabilities within 0.013 nats.

   **The soft arm, measured on the same 70 saved replies (no extra calls).** The replies
   still carry the top 20 log-probabilities at every position, and they are the model's own
   distribution **before** the format holds it: at the second token of every reply Ollama
   reports the written `label` near −21 and `topic` near 0. So the constraint decides what
   is written, not what is reported. At the answer position the distribution is the model's
   given the forced prefix: the label's first token there is the whole name for six labels
   and `h` for hazard (`azard` follows), no token started two labels, mean unmatched mass
   0.004 (worst 0.19), and its top label equalled the written label in 70 of 70. Mean label
   entropy 0.039 nats; 4 of 70 (0.057) with top probability below 0.9 ("preparing for a
   stomr" 0.61 and "family holiday deals" 0.62 the least sure). Under decision 6 that is
   fewer than one in ten, so the soft arm is **an advanced note, trained with one seed**,
   not a full arm. It stays feasible: the read-out is the design's, at position 4 instead
   of position 0. One caution for the page: if the model ever put most of its mass on a
   token the format forbids, the reported distribution would not describe what was
   written; that did not happen here (unmatched at most 0.19) and the check records it.

   **How far the development figure can be trusted.** Four attempts were made on the same
   70 queries, so the dev figures were used to choose, and the chosen attempt's 59 of 70 is
   an optimistic estimate of the teacher on new queries: some of its margin over the
   rule may be the choice itself. The margin is large (35 queries only the teacher got
   right against 1), and attempt 4 changed the reading, not the wording the teacher sees
   beyond one sentence, so a gap this size is unlikely to be the choice alone, but that is
   a judgement, not a measurement. The unseen check is the test split (210 queries, never
   sent); the teacher's accuracy there, measured once when phase 3 scores the students,
   is the figure the page should lead with.

   **For phase 2's builder: the labelling call's final form.** `task.labelling_request`:
   the guide, the question "Which topic is this search query about? Answer with a JSON
   object whose label is the topic.", then `Query: {query}`; `format` =
   `task.REPLY_FORMAT` (an object, one required string field `label`, enum of the seven);
   `think: false`, `logprobs: true`, `top_logprobs: 20`, temperature 0, `num_predict` 16.
   The hard label is `teacher.hard_label(content)`; the soft target is
   `read_labels(logprobs[value_position(...)])` (`Call.label`, `Call.position`,
   `Call.reading`). The relabel step and section 2 use this same call. The design's
   earlier text on `num_predict` 4 and "the first answer position" is superseded by this.
2. **Generation and the funnel** (server). `journal.py`, `generate.py`, `funnel.py`, the
   `Limits`, `store.py` for sets, the near-duplicate threshold measured on dev pairs; one
   real default set made and timed; the bounds re-set from the timing.

   **As built, 28 December 2026 (not yet reviewed).** Code in `server/modellab/distil/`:
   `journal.py`, `funnel.py`, `generate.py` and `store.py` are task-free (a test reads their
   imports and source: none imports `task`, `topics`, `rule`, `teacher` or `check`, none
   names a label, and a two-prompt plan with no labels runs through them); `topics.py`
   holds the plan and the steps that need the labels; `task.py` gained the generation
   prompt, the six styles and the `other` description. New limit `DISTIL_GENERATE`. No
   route, trainer or screen; no new `MODELLAB_*` variable. Tests:
   `test_distil_funnel.py`, `test_distil_journal.py`, `test_distil_topics.py`,
   `test_distil_generate.py` (the job on the scripted fake), `test_distil_recorded.py` (the
   real set below), with `tests/fakes/distil_teacher.py` answering labelling calls with
   phase 1's real replies (the label token swapped where a test needs another label).

   - **Changed from the design, and why.**
     1. **Protect runs before the teacher labels again**, not after. The labelling pass
        sends every line it labels to the teacher, and phase 1 settled that no query of the
        test split goes to any model; a generated line that copies one is such a query. So
        the labelling pass sees only lines the protect step kept, and
        `topics.labelling_body` refuses an exact test query whatever the funnel did. Tests:
        a full job on the fake with an exact and a one-letter copy of two test queries
        planted in a reply removes both, counts them (`leakage`), and no request the fake
        received holds a test query.
     2. **The protect thresholds are fixed** (as built: three-grams 0.7, words less the
        stop list 0.8, the design review's; phase 2's review lowered the three-grams to
        0.6, below); Re-run cleaning changes only the near-duplicate threshold and the
        relabel filter.
     3. **A set is not written in a `.making-<id>` folder**: its journals grow for many
        minutes and a stopped job must be resumable, so the folder is the set's from its
        first call and its state is in `plan.json`. `funnel.json` and `set.jsonl` are
        written whole.
     4. **Calls go repeat by repeat** (every label in every style, then the next repeat),
        so a set stopped early covers every label and style; call 1 is water, "as two or
        three words in a hurry". The worked example's "call number 89" is therefore call
        103 (medical, that style, repeat 3).
     5. **The soft target is the reading divided by its own sum.** `read_labels` divides by
        the label mass clamped at one, and Ollama's rounded log-probabilities put that mass
        up to 6×10⁻⁸ over one, so a reading could sum to a little over one; the training
        target may not. Phase 1's figures are unchanged.
     6. Parse also counts "here is" as a preamble, and the lines' meta keeps the style as
        written (`without using the word {label}`); the prompt sent has it filled in.
   - **The near-duplicate threshold, measured on dev pairs** (the test split was not used;
     `test_distil_funnel.py` recomputes it): of the 2,415 pairs of different dev queries the
     most alike share a third of their three-grams (exact; 0.375 by MinHash); of the 5,020
     copies of a dev query with one slip (a letter dropped, doubled, or swapped with the
     next) the least alike shares 0.636, the median 0.872, and 97.0 per cent share 0.7 or
     more (76 per cent for queries of 20 characters or fewer). So **0.7 is kept**: no pair
     of different hand-written queries comes near it, and it removes nearly every one-slip
     copy. The same figures say a protect threshold of 0.6 would catch every one-slip copy
     of a dev query and still none of the different ones; the brief fixed the review's 0.7,
     so that is left to the owner. The design's own example of the word measure, "how long
     boil water" against "boil water how long", shares 0.9 of its three-grams, so the
     three-grams catch it; the word measure catches the same words with a stop word changed
     ("candles or torches" against "torches and candles": three-grams 0.619, words 1.0).
   - **The labels of generated lines**: the teacher's hard label from phase 1's labelling
     call is the label trained on; the label the prompt asked for is kept as `written_for`;
     with the filter on (default) a disagreement is removed, with it off it is kept under
     the teacher's label and counted. Every disagreement is recorded as written-for to
     teacher counts, not only three examples.
   - **Bounds as built**: at most 600 calls and 6,000 lines asked for per set; an edited
     prompt at most 2,000 bytes with `{count}`, `{label}` and `{description}`; one job at a
     time; refused without the local-only statement, while other Ollama work named by the
     caller's `others()` is going, with 20 sets or 256 MiB kept; three failed calls in a row
     end a job `failed`; Stop finishes the call in flight; a lab that stops leaves the job
     `left_running`; Resume skips every call journalled `ok` and refuses a changed Ollama
     version or teacher digest. Re-set from the real set below by the design's rules:
     `DISTIL_GENERATE` 60 s for the first bytes, 2 minutes in all (slowest call 11.8 s × 4
     = 47 s), 64 KiB; `DISTIL_LABEL` 30 s and 2 minutes (slowest 0.91 s here and 2.3 s with
     loading in phase 1, × 4 = 9.3 s; the extra room is for the teacher loading again
     after another program's model, which the rule's measurement did not include); a job
     run 70 minutes (the set's 22.7 minutes × 3); the generation journal 4 MiB (1.5 KB an
     entry, so 600 calls need about 1 MB); the labelling journal 48 MiB (11.4 KB an entry;
     the largest plan would label about 3,600 lines, 41 MB, at this set's survival rate).
     At this set's 22.9 MB, the 256 MiB total holds about eleven default sets, fewer than
     the 20-set count: the bytes bound is the one that bites.
   - **The real default set** (`s-20261228-051601177-fa4217`; run 05:16 to 05:38 UTC, 28
     December 2026; `qwen3:1.7b`, digest `8f68893c…30e7`, Ollama 0.40.16; the lock folder
     held; nothing pulled). Every one of the 336 generation calls ended ok (median 1.86 s on
     the lab's clock, 0.36 to 11.8 s; a median of 68.5 tokens, 18 to 400; 37.8 tokens a
     second reported by Ollama; loading 2.1 s once), 12.2 minutes; then 1,923 labelling
     calls, all ok (median 307 ms, 178 to 906 ms; Ollama's prompt and generation time median
     255 ms), 10.0 minutes. Load average 52 at the start and 53 to 85 during, on 12 cores,
     with other agents working: not a quiet machine. The funnel:

     | Step | Entered | Left | Removed |
     | --- | --- | --- | --- |
     | Plan | | 336 calls | 3,360 lines asked for |
     | Generate | 336 calls | 3,236 lines | none failed |
     | Parse and check | 3,236 | 2,862 | empty 149, too long 97, prompt echoed 77, outside the alphabet 35, too many words 10, preamble 6 (224 tidied) |
     | Exact duplicates | 2,862 | 2,246 | repeat 600, conflict 16 |
     | Near duplicates (0.7) | 2,246 | 1,927 | near repeat 303, conflict 16 |
     | Protect | 1,927 | 1,923 | close to a test query 2, to a dev query 2 |
     | The teacher labels again | 1,923 | 1,610 | disagrees 291, unreadable 22 |
     | Balance (cap 181) | 1,610 | 1,188 | hazard 150, medical 122, water 55, power 52, contact 43 |
     | Split | 1,188 | 1,070 train, 118 held back | |

     The four protected removals: "cooking without power" against the test query "cooking
     without powr" (three-grams 0.78), "floods and what to do in a flood" against "what to
     do in floods" (words 0.83), "cooking without electricity", an exact copy of a dev query,
     and "family plans for emergency" against dev's "family emergency plans" (0.78). The
     closest surviving pair is "food that keeps in a fridge without power" against the test
     query "food that keeps without a fridge" at 0.698, just under 0.7: a reviewer should
     look at the ten closest pairs in `funnel.json`. Of the 291 disagreements, 208 were lines
     written for `other` that the teacher labelled as a library topic (109 medical, 53
     contact), so `other` is the smallest label after relabelling (121) and sets the cap;
     the teacher writes in-library queries when asked for ones outside it. Before the
     relabel step 68 of 1,901 readable lines (3.6 per cent) had top probability below 0.9,
     mean entropy 0.028 nats; after it 34 of 1,610 (2.1 per cent), 0.017 nats: the soft
     targets are even closer to the hard labels than on dev, as decision 6's note expects.
     Coverage: every kept `water` line contains the word "water" (181 of 181) against 18
     of 30 in the authored test split; `food` 136 of 162 against 7 of 30; 237 of the test
     split's 516 distinct words appear in the kept lines.
   - **What the repository keeps** (`server/tests/fixtures/distil/recorded_set/`, 1,435,015
     bytes): `generation.jsonl` (each reply's text, settings, Ollama's counts, the lab's
     clock and the SHA-256 of the original reply, 326,591 bytes), `labels.jsonl` (each
     labelling reply's hard label and its reading at the label's token, with the reply's
     SHA-256, 1,103,868 bytes) and `summary.json` (the counts above, the timings, the sizes
     and SHA-256 of the full files). `test_distil_recorded.py` runs the funnel again on it
     and gets the same counts, and checks every request against the plan. The full set
     (22,912,597 bytes, 21.9 MB of it the labelling replies' log-probabilities) was not
     committed; `fixtures/distil/generation_replies.json` (46,124 bytes) keeps whole real
     replies with their requests: the first generation call of each label and three
     labelling replies of generated lines.
   - **Not done in phase 2**: the training of any student, `counts.py`, `evaluate.py`,
     routes, deletion kinds, reset, Save as a dataset, wiring `others()` and the edge lock in
     `app.py`, the funnel's `started_ms`/`ended_ms` (the steps run in well under a second
     each; phase 4 can add them if the figure needs them). The test split was not sent
     to any model and chose nothing; the teacher's licence was not read.

   **Review, 28 December 2026 (the phase 2 reviewer).** Checked from the full journals of
   the real set (read in the scratch folder, not copied) and the compacted record:
   - **Nothing of the authored sets was sent.** Every one of the 336 generation requests,
     rebuilt from the plan, matches its journalled SHA-256, and the 42 distinct prompts
     hold no development or test query (they are the template, the guide's lines and the
     styles; no query is used as an example). Every one of the 1,923 labelling requests
     matches its hash; none holds a test query, as the line or anywhere in the body, and
     none is at or over the protect thresholds as the job ran them. The 118 (now 117) held
     back are generated lines labelled by the teacher, the teacher-written test; the
     near-duplicate step ran before the split, so no held-back line shares 0.7 of its
     three-grams (by MinHash) with a training line.
   - **The protect threshold is lowered to 0.6** (`funnel.PROTECT_THRESHOLD`; the words
     stay at 0.8), chosen on the development split and on copies planted in it, never on
     the test split. Planted copies of the 70 development queries (7,556 in all), share
     missed at 0.7 and at 0.6: one slip 3.0 and 0 per cent; a word added at either end 2.7
     and 0; a word dropped 11.8 and 3.7; one word swapped for a synonym from a hand-made
     list 60 and 24; word order changed, a plural or singular, capitals and a question
     mark, a comma: 0 at both; in all 3.6 and 0.4 per cent. No pair of different
     development queries reaches 0.5 of its three-grams or 0.6 of its words. Against the development
     split alone, on the 1,927 lines that entered protect, 0.6 removes two lines more than
     0.7, both copies ("how to cook without electricity" against "cooking without
     electricity", "food that keeps" against "food that keeps for yeras"); 0.5 removes 16,
     among them different questions ("what to do if someone is choking" against "what to do
     if someone faints"). So 0.6, not lower. What was seen before deciding, said plainly:
     the builder's notes above name the closest surviving pair to a test query (0.698),
     and the reviewer read them first; the figures that decide are the development ones
     here, which `test_distil_funnel.py` recomputes. The step compares letters and words,
     not meanings: a synonym is still missed about a quarter of the time, and the page says
     so beside the count.
   - **What 0.6 does to the recorded set**, the funnel run again on the record with no
     model call (`summary.json`; the job's own counts at 0.7 are kept there as `as_made`
     and a test reproduces both): protect removes 9, not 4 (test 5, development 4): the
     three new test-side removals are "food that keeps in a fridge without power",
     "first aid for a sprain" and "food that keeps without power". Then the teacher labels
     again 1,918 to 1,605 (disagrees 291, unreadable 22), balance (cap 181) 1,605 to 1,184,
     split 1,067 train and 117 held back; kept per label water, power, medical, hazard and
     contact 181 each, food 158, other 121; uncertain before the step 68 of 1,896 (3.6 per
     cent). Those five lines were sent to the teacher in the recorded run (they are
     generated lines, not test queries); a set made now never sends them.
   - **Protect before the teacher labels again** is kept: fewer lines near a held-back
     query reach a model, and no count changes meaning except that the relabel step's
     figures (disagreements, the uncertain share before it) are over the lines protect
     kept. The flow is drawn in this order (note under the pipeline's diagram).
   - **The 208 `other` disagreements**, 40 read at random (seed 7) by the reviewer against
     the guide, from the lines written for `other` that the teacher gave a library label: the teacher is right in 25 (the line is in the library and the label fits:
     "my child is sick", "weather warnings"); the prompt is right in 5, where the teacher
     put shopping, travel or a picnic under `contact` or `food` ("how to find local
     shopping deals during a crisis", "how to find a good place to stay in a quiet town");
     2 are in the library under another topic than the teacher's ("fire extinguishers"
     given `power`); 8 are general preparation that no one topic covers ("emergency kit
     list", "emergency shelter"). So the generation prompt mostly fails at `other` (the
     teacher writes library queries when asked for ones outside it), and the relabel
     filter removes those lines, so with it on they are not trained on. The `other` lines
     kept (121, prompt and teacher agreeing) still hold some the library does cover ("how
     to make a homemade remedy for a headache", "shelter in place guidelines", "how to
     report a missing person") and about eight that echo the prompt rather than being
     searches ("sports not covered by library", "shopping not included in library"): the
     student learns these as `other`. The record now keeps every disagreement's line with
     its pair (not only three), so the page can show them; with the filter off a set
     keeps them in `set.jsonl` under the teacher's label with `written_for`.
   - **The committed text** (3,087 generated lines in `generation.jsonl`) was searched
     for names, addresses, numbers, links and offensive words and 300 lines were read: none
     found; "drugs" appears only as medicine. Some replies hold the model's reasoning or the
     prompt echoed; the parse step removes those it can (outside the alphabet, "query"),
     and the record names the model and its digest and claims nothing about its licence.
3. **Student, evaluation and routes** (server). `train.py`, `counts.py`, `evaluate.py`, students in
   `store.py`, every route, deletion kinds, reset, Save as a dataset; one real training
   timed and the training bound set; `distilFixture.json` from the code.

   **As built, 28 December 2026 (not yet reviewed): the students and the one test read.
   Routes, the students' store and job, deletion kinds, reset, Save as a dataset and
   `distilFixture.json` are not built** (see "Not done" below). Code in
   `server/modellab/distil/`: `train.py` (the GPT student), `counts.py` (the word counter),
   `evaluate.py` (every score through `modellab.evaluation.stats`, and `TestReads`, the
   record of each opening of the test split), `experiment.py` (the development candidates,
   the choice, the frozen configuration and `final`). Tests: `test_distil_students.py`,
   `test_distil_evaluate.py`, `test_distil_final_record.py` (recomputes the record below).
   Record: `server/tests/fixtures/distil/students/`. No route, screen, `MODELLAB_*`
   variable or source-locked file touched.

   - **Training data**: the recorded set cleaned again at the protect threshold 0.6 (phase
     2's review): 1,067 lines `split: train`, 117 held back (the teacher-written test); the
     training rows' SHA-256 is in `frozen.json` and a test rebuilds it.
   - **The GPT student as built**: the lab's GPT and presets, the character tokeniser over
     the 43 characters and id 0 as padding, `make_optimiser`, `update_weights` and `lr_at`
     reused; the forward pass gathers the scores at ">" and the loss is −Σ target · log
     softmax over all 44 characters (hard: one-hot on the label's initial; soft: the
     teacher's seven-label distribution on the seven initials). Batches are drawn with
     replacement by a generator seeded with the seed; the seed also fixes the starting
     weights. Tests: the design's hand-worked losses (0.693, 0.362, 0.223), padding leaves
     the answer scores unchanged, the read-out is held to the labels, Tiny has 107,008
     parameters and Small 815,360, Stop and the time limit end between updates.
   - **The word counter as built**: multinomial naive Bayes over `rule.words` (no stop
     list), add-one smoothing, words never seen in training left out, ties to the label
     first in the task's order; soft adds the teacher's probabilities as fractional counts.
     "Heaviest words" are those whose log P(w | label) most exceeds its mean over the other
     six labels (the design did not define it).
   - **Shared statistics** (the contract wins over this design's older text): Wilson for
     every rate, Bonett and Price with McNemar's exact p for every paired difference (not a
     paired bootstrap), an interval from 5 cases. Seeds are never pooled: each seed is
     scored over the items and the headline is the median seed.
   - **No student trained on the development set alone**: the design has no such arm.

   **Every setting was chosen on the development split.** One timing run first (the design's
   default, Tiny, 2,000 updates, seed 0, 8 threads, 228 s at a load average of 46 to 62):
   16 of 70 development queries right at the end (18 to 21 at the checks between) while the
   loss fell to 0.001, so the student learnt its lines by heart. Then four candidates were
   declared in `experiment.CANDIDATES` with their rule and committed (`29a6139c`) before any
   was trained: the highest median over seeds 0, 1 and 2 of development right at the last
   update, a tie to the earlier candidate. Each trained its hard arm with 4 CPU threads,
   four processes at once, load average 54 at the start and 55 to 66 at the ends, on 12 cores:

   | Candidate | Development right, seeds 0, 1, 2 (of 70) | Median | Teacher-written held back right at the end (of 117) | Seconds a seed |
   | --- | --- | --- | --- | --- |
   | Tiny, 2,000 updates (the design's default) | 22, 19, 19 | 19 | 77, 76, 67 | 333 to 398 |
   | Tiny, 500 updates | 19, 20, 20 | 20 | 72, 63, 65 | 77 to 89 |
   | Tiny, 2,000 updates, dropout 0.2 | 22, 18, 20 | 20 | 73, 74, 75 | 424 to 485 |
   | **Small, 1,000 updates, dropout 0.2 (chosen)** | 23, 23, 22 | 23 | 75, 76, 79 | 689 to 758 |

   For comparison on the same 70: the keyword rule 25, the word counter 39 (hard) and 40
   (soft), the teacher 59 (an optimistic figure, phase 1). Four candidates were compared on
   70 queries and the gaps are a few queries, so the chosen median of 23 is itself optimistic
   and the choice could as well have gone another way; it is the rule's choice, not a
   finding that Small is better. Learning rate, batch, warm-up, decay and clipping are the
   Train form's defaults for the preset, not chosen. **Frozen at commit `6b17b17e`**
   (`frozen.json`: the candidate and its settings, seeds 0 to 2 for the hard arm, seed 0 for
   the soft arm, both word counters, the training rows' SHA-256, 4 threads, the teacher's
   model, version and digest, the labelling request, the authored files' SHA-256), before
   the test split was opened. `121dab59`, also before the read, only lets `final` take
   students trained in separate processes (the first try to train the four in one process
   was stopped after 25 minutes at a load average of 73, having used 7 minutes of CPU,
   before it opened the test split; `test_reads.json` shows no read from it).

   **The bounds as set**: one student at most 20,000 updates and 50 minutes (the slowest
   development student, 758 s, times four, rounded up; on this busy Mac a Small student
   can be starved past it, as above, so the record's students were trained with a longer
   limit in separate processes and `final` refuses any student that did not end
   complete). A training job, when phase 3b builds one, would hold four such students.

   **The test split is opened once.** `evaluate.TestReads` keeps every opening in
   `test_reads.json` with the configuration's SHA-256: a second opening with the same
   configuration is recorded as a repeat, with another it is refused unless the change and
   its reason are recorded. `final` trains (or takes) every student first and refuses to
   open the test if any ended short of its updates; a test reads the source of `train.py`,
   `counts.py` and `experiment.py` and finds no `.test` and no `load_authored` in them.

   **The one test read: 28 December 2026, 08:55 to 08:58 UTC**, `test_reads.json` holds
   exactly one opening, with `frozen.json`'s SHA-256 (`05ecc4c6…9dd3`). The four students
   were trained first, in four processes with 4 threads each (859 to 878 s each, load
   average 64 to 75); then the lock folder was taken and the teacher (`qwen3:1.7b`, Ollama
   0.40.16, digest `8f68893c…30e7` checked against `frozen.json`, on its GPU runner:
   `size_vram` equal to `size`, 1,451,533,270 bytes) labelled the 210 test queries and the
   50 nonsense and out-of-library strings with phase 1's labelling call, and answered the
   20 general requests; the lab's local-only setting on, nothing pulled. This was the only
   time the test split was sent to any model. The trained hard students' development
   scores (23, 23, 22) equal the development runs' at the last update, so the students
   scored are the ones the choice saw. Compacted replies: `teacher_test.jsonl` (each
   call's label, its reading at the label's token, its content and the SHA-256 of the
   request and the reply); the full replies are in `teacher_test_replies.jsonl.gz`
   (447,310 bytes, added in review: the read cannot be repeated, and a test remakes every
   compacted call from its reply). Every answer per item is in `final.json`, and
   `test_distil_final_record.py` recomputes every score from them, the keyword rule's and
   the word counter's answers exactly from the training rows, and the teacher's from its
   replies.

   | On the 210 authored test queries | Right | 95% interval (Wilson) | Minus the teacher, paired (Bonett and Price), verdict | Teacher-written held back (117, graded against the teacher's labels) | Agrees with the teacher |
   | --- | --- | --- | --- | --- | --- |
   | Teacher `qwen3:1.7b` | 175 | 0.777 to 0.878 | | (its own labels) | |
   | Keyword rule | 93 | 0.377 to 0.510 | −0.390, −0.460 to −0.314, teacher more | 77 | 103 of 210 |
   | Word counter, hard | 126 | 0.533 to 0.664 | −0.233, −0.308 to −0.154, teacher more | 106 | 120 |
   | Word counter, soft | 127 | 0.537 to 0.668 | −0.229, −0.302 to −0.151, teacher more | 106 | 122 |
   | GPT student, hard, seed 0 | 61 | 0.233 to 0.355 | −0.543, −0.610 to −0.466, teacher more | 75 | 69 |
   | **GPT student, hard, seed 1 (median seed)** | **66** | 0.255 to 0.380 | −0.519, −0.591 to −0.437, teacher more | 76 | 67 |
   | GPT student, hard, seed 2 | 74 | 0.291 to 0.419 | −0.481, −0.550 to −0.403, teacher more | 79 | 82 |
   | GPT student, soft, seed 0 (one seed) | 69 | 0.269 to 0.395 | −0.505, −0.577 to −0.423, teacher more | 74 | 70 |
   | GPT student, untrained (update 0, seed 0) | 32 | 0.110 to 0.207 | −0.681 | 12 | 35 |

   Paired on the same 210: teacher minus rule +0.390 (0.314 to 0.460, p 2×10⁻²⁰, `a-more`);
   word counter (hard) minus rule +0.157 (0.077 to 0.234, p 0.0002, `a-more`); GPT student
   (hard) minus word counter −0.310, −0.286, −0.248 for seeds 0, 1, 2 (every interval below
   zero, `b-more`); GPT student minus rule −0.152, −0.129, −0.090 (every seed `b-more`);
   soft minus hard, seed 0 against seed 0, +0.038 (−0.016 to 0.091, p 0.22): "On this set
   the two kinds of target cannot be told apart" (one seed; another may differ); the word
   counter's soft minus hard +0.005, cannot tell (they differ on 3 queries).

   - **Per label** (of 30; teacher, rule, word counter, GPT seed 1): water 19, 18, 24, 11;
     food 23, 10, 16, 11; power 28, 10, 17, 12; medical 29, 12, 23, 7; hazard 26, 12, 19,
     8; contact 25, 10, 17, 9; other 25, 21, 10, 8. **Per tag**: `no keyword` (118) 92, 21,
     57, 27; `slip` (52) 41, 18, 27, 18; `long` (53) 43, 17, 33, 13; `plain` (62) 55, 49,
     47, 26. A per-label count of 30 carries an interval of about ±0.15, so per-label gaps
     of a few queries cannot be told apart.
   - **What it copied** (the teacher got 35 of 210 wrong; 12 of them it called `other`,
     the phase 1 pattern): the median GPT student gave the teacher's same wrong label on 8,
     another wrong label on 20 and the right one on 7; even spread over the six wrong
     labels would give 4.7 of the 28 it got wrong, worked out. Seeds 0 and 2: 11 and 12
     same, against 5.3 and 5.2. The word counter: 9 same, 11 other, 15 right, against 3.3.
     The rule: 15 same against 5.0, which shows the comparison's limit: the rule learnt
     nothing from the teacher and still "copies" it, because both say `other` when they
     do not know. The eight the median student copied include three water queries about
     boiling the teacher called `power` and three `other` queries the teacher put in the
     library ("medical school entry requirements" as medical, "fire pit for the patio" as
     hazard, "light fittings for a kitchen" as power).
   - **What it lost** (outside the task). Labelled `other`: the teacher 29 of 30 nonsense
     strings (mean top probability 1.000) and 20 of 20 out-of-library searches; the GPT
     students 1, 9 and 2 of 30 nonsense (soft 3) and 3, 4 and 2 of 20 out-of-library (soft
     2), with mean top probabilities 0.75 to 0.90: they give a confident library label to
     strings they cannot read; the word counter (hard) 1 of 30 and 3 of 20, with mean top
     probabilities 0.15 and 0.28 (an unknown word has no count, so its answer is the prior).
     The teacher passed 12 of the 20 general requests by the code check. Corrected in
     review (the eight failed replies read in `final.json`): five are complete and wrong,
     all spelling a word backwards ("r t a w" for water, "rmso" for storm, "dloof" for
     flood, "elcda" for candle, "hcro" for torch); three ("what is 9 plus 16", "what is 15
     squared", "what is 25 plus 25") end mid-sentence, as a reply cut by the 64-token limit
     would (the record kept no token count for them), and each had already
     read the question as an unfinished division ("25 + 25 ÷ ?") before it was cut. So
     the limit did not visibly cut off a right answer, and 12 of 20 is what was measured
     with that limit, not a floor. The students give a label only, by design. Outpost's 23 questions were not read.
   - **The trade**, on this Mac with the load recorded: the GPT student (Small) 815,360
     parameters, 3,261,440 bytes as 32-bit numbers, a median of 67.7 ms a query (8.9 to
     452 ms) one at a time on the CPU with 4 threads, load average 69 before and 64 after;
     the word counter 868 words and 1,389 stored numbers, a median of 0.11 ms a query (0.03
     to 188 ms); the teacher 2,031,739,904 parameters (Q4_K_M, as Ollama reports), Ollama's
     prompt and generation time a median of 215 ms (135 to 377, reported by Ollama), the
     lab's clock a median of 284 ms (176 to 2,978, the slowest with 2,735 ms of loading), on
     Ollama's GPU runner. Two processors, so no ratio (decision 12).
   - **The teacher on the test**: 175 of 210 (0.833) against 59 of 70 (0.843) on
     development, so the development figure, chosen after four attempts, was not visibly
     optimistic here. 208 of 210 replies readable at the label's token; 12 with top
     probability below 0.9; no reply without a label.

   **What surprised me, said plainly.** The GPT student is the weakest trained model here:
   on queries the teacher never wrote it is below the keyword rule (every seed, intervals
   below zero) and far below a word counter fitted on the same 1,067 lines, while on the
   teacher's own held-back lines it scores 75 to 79 of 117 (64 to 68 per cent) against 29 to
   35 per cent on the authored test. The word counter shows the same gap more mildly (106
   of 117 against 126 of 210). So the lesson's central warning, that grading on the
   teacher's writing flatters the student, is measured here at full size; the design's
   earlier expectation that the student keeps most of the teacher's skill is not what this
   set shows, and the page does not say it (see "What was measured" under the intent).
   Likely reasons: 1,067 short lines are few for a character-level model trained from
   nothing, which must learn spelling before topics, and the teacher's lines use the
   label's own name far more often than the authored test does (phase 2: every kept water
   line contains "water", against 18 of 30 in the test). Nothing here was tuned after the
   read.

   **Review, 28 December 2026** (a second agent; from the committed record and the
   builder's scratch folder, no test query sent to any model, no test rescored). Checked
   for a fault that would put the GPT student below the rule, and found none: the answer
   is read at the ">" position the training loss used, held to the seven initials, in eval
   mode with no gradient (a test now fails if dropout is left on); every authored query
   fits the student's alphabet and length (no unknown character; the longest is 57
   characters, 58 positions with ">", of the Small preset's 128), and none is changed by the lab's normalising; the training lines are
   balanced (163 a label, food 143, other 109) and the student's answers are spread over
   all seven labels, not one; it is right on 1,034 of its 1,067 training lines (seed 0),
   so it fits them and does not carry over. Measured, and one of the likely reasons above:
   28 per cent of the words in the 210 test queries never occur in the training lines,
   against 4.6 per cent in the 117 held-back lines (`rule.words`, counted per occurrence).
   Retraining the hard student of seed 0 from `frozen.json` in a fresh process (4 threads)
   gave weights equal to the recorded student's to the last bit, development 23 of 70 and
   held back 75 of 117, as recorded. The phase 2 funnel compared generated lines with the
   test queries to remove close ones (text only, before phase 3); no vocabulary, tokeniser
   or statistic was fitted on the test text (the alphabet is fixed; the word counter's
   vocabulary is its training lines'). Every figure in this section was recomputed from
   `final.json` and `authored_test.json` through `stats.py`; a test now asserts them.
   "Below the rule on every seed" is three seeds of one setting, not a general result;
   soft against hard rests on one seed and "cannot tell" is the only fair reading.

   **Not done in phase 3, for a phase 3b before the screen** (the routes and their
   integration were left so the experiment could be done once and recorded): the students'
   store (`<data>/distil/students/`) and training job with Stop and Resume, every
   `/api/distil` route, the deletion kinds, the reset collection, Save as a dataset,
   `distilFixture.json`, wiring `others()` and the edge lock in `app.py`, and timing the
   Tiny student per query (the record times the chosen Small one). The students' weights
   were not committed (3.3 MB each); `frozen.json` and the code reproduce them on this
   machine's thread count. The teacher's licence was not read.

   For phase 3b (review): `POST /students/{id}/evaluate` scores a person's own student on
   the same 210 test queries. That is the person's own experiment, not a second read of
   this record's, but the page must say so and the route must still open the test only
   through a `TestReads` of that student's own folder, after its training ended. The
   general requests are sent under `DISTIL_LABEL`'s limits (sized for a 16-token label);
   their 64-token replies fitted on 28 December, but 3b should name a limit for them.

   **As built (phase 3b, 28 December 2026; not yet reviewed).** Nothing in phases 1 to 3's
   record changed; no test reads the authored test split.

   - *Students' store* (`students.py`): `<data>/distil/students/<id>/` holds
     `student.json`, `rows.jsonl` (the set's lines copied when the student is made, so a
     re-cleaned set does not change what it was trained on), `arm-<arm>-seed-<n>.pt`,
     `test_reads.json` and `evaluation.json`. Ids are the server's
     (`st-<date>-<time>-<6 hex>`); each file is written whole, under its bound (record
     1 MiB, weights 16 MiB, evaluation 8 MiB); at most 50 students and 1 GiB. A record that
     cannot be read (nested too deep, no creation time, a time of the wrong type, cut short,
     an unknown state or arm) is listed as damaged with a hint and can be deleted; a link
     named like a student, or a set, is not listed and not followed.
   - *Training job* (`student_jobs.py`): one at a time; refused while a teacher job or the
     knowledge-base lab is busy. It trains inside `knowledge.inspect`'s lease, the hard arm
     for 1 to 3 seeds and (arms `both`) the soft arm for seed 0, from candidate
     `small-1000-dropout-0.2` unless the person picks another of `CANDIDATES` or changes
     the updates. Stop ends between updates and discards the arm in flight; Resume trains
     only the missing arms, if the copied lines are intact. The job stops itself after
     four times `train.MAX_SECONDS` (200 minutes) with `distil_time_limit`. A record a
     stopped lab left training reads `left_running`.
   - *Scoring* (`POST /students/{id}/evaluate`): only after training completed, with the
     same teacher (digest and Ollama version) the set was written with. It opens the test
     split through the `TestReads` in that student's folder: once; a second read needs a
     reason (`change`), recorded beside it. The teacher labels the test queries (and, if
     asked, the general requests, now under their own `DISTIL_GENERAL` limits: 30 s a
     read, 60 s overall, 16 KiB, from 64 tokens at the measured 38 tokens a second plus
     load), then `experiment.final` scores every model inside the lease. The teacher check
     and everything that tunes or chooses use development only; `development_only`
     refuses a test id.
   - *Save as a dataset* goes through `POST /api/datasets`' own model and writer
     (`NewDataset`, `create_dataset`): one text source of the training split, as
     `query>label` lines or queries alone. Its title names the set, the count and the
     teacher ("written and labelled by qwen3:1.7b through this computer's Ollama"); the
     set's `datasets.json` keeps the provenance and says the licence was not read.
   - *Deletion*: `distil-student`, and `distil-set`, which lists the students made from it
     first and deletes them with it; both refused while that set or student is working.
     Reset: collection `distil`, refused while the lesson works.
   - *Timing* (owner's Mac, 12 cores, another project holding the load average at 62 to
     70): one Tiny student of 2,000 updates trained as the job trains it, at 6 threads, took
     892 seconds (phase 3's took 333 to 398 at 4 threads under a load of 54 to 55). The
     overview shows these and phase 3's times with their loads, not as an estimate.

   | Route | What it does |
   |---|---|
   | `GET /api/distil/overview` | task, defaults, candidates, chosen, limits, times, counts, busy, last teacher check; contacts nothing |
   | `POST /api/distil/teacher-check` (page) | the teacher on the 70 development queries |
   | `GET /api/distil/sets`, `POST /api/distil/sets` (page) | list (damaged listed); write a set |
   | `GET /api/distil/sets/{id}` | plan, funnel, datasets saved, students made from it |
   | `POST /api/distil/sets/{id}/stop`, `/resume` (page), `/clean`, `/dataset` | stop; resume; re-run cleaning (no call); save as a dataset |
   | `GET /api/distil/students`, `POST /api/distil/students` | list; start training |
   | `GET /api/distil/students/{id}` | record, progress, result, test reads |
   | `POST /api/distil/students/{id}/stop`, `/resume`, `/evaluate` (page) | stop; resume; score once |

   States. A set: `running` (phase `generating` or `labelling`), `stopping`, `stopped`,
   `complete`, `failed`, `left_running`. A student: `queued`, `training`, `stopping`,
   `complete`, `stopped`, `failed`, `left_running`; its `evaluation`: `running`,
   `complete`, `failed`. Every refusal carries a code, words and a hint (the fixture's
   `refusals`).

   Fixture keys (`web/src/features/distil/distilFixture.json`, made by
   `tests/test_distil_fixture.py`, with a drift test; the students in it are Tiny, 20
   updates, scored on 14 stand-in queries): `about`, `made_with`, `real_model`,
   `overview_empty`, `sets_empty`, `students_empty`, `teacher_check`, `set_started`,
   `set_generating`, `set_stopping`, `set_stopped`, `set_resumed`, `set_labelling`,
   `set_cleaned`, `clean_again_no_relabel_filter`, `dataset_saved`, `set_failed`, `sets`,
   `student_queued`, `student_training`, `student_stopping`, `student_stopped`,
   `student_resumed`, `student_finished`, `evaluation_started`, `student_evaluated`,
   `students`, `overview`, `deletion_sets`, `deletion_set_preview`, `deletion_students`,
   `refusals` (each `{status, body}`), and `recorded`: phase 3's one read (teacher 175,
   rule 93, word counter 126 and 127, GPT seeds 61, 66 and 74, soft 69, untrained 32, of
   210), with its intervals, paired verdicts, teacher, student, seeds and limits, labelled
   as recorded on 28 December 2026.
4. **The screen** (web). `/distil`, sections 1 to 11, every state, the flow diagram, Map
   cards, nav, settings inventory, glossary entries, `e2e/distil.spec.ts`.

   **As built (28 December 2026, not yet reviewed).** Eight sections, one at a time, named in
   the address (`?section=`, with `?set=` and `?student=`): 1 What was measured, 2 The job,
   3 Check the teacher, 4 Write the data, 5 Clean it, 6 Teach the student, 7 Score it once,
   8 Kept here. The planned eleven were folded: the funnel, kept lines, re-run cleaning and
   Save as a dataset are all in 5; the training loop flow is in 2 and the curve in 6. Without
   a set or student in the address the page opens the one going now, else the newest.
   Two routes were added, both contacting nothing: `POST /api/distil/plan` (the plan's calls,
   call 1's exact text, the funnel's steps in the code's order, time and disk worked out from
   the recorded set, `lab.SET_TIMES`) and `GET /api/distil/sets/{id}/lines` (a page of kept
   lines). Section 1 reads `web/src/features/distil/distilRecorded.json`, counts only,
   written from phase 3's record by `tests/test_distil_page_record.py` with a drift test
   (`MODELLAB_WRITE_DISTIL_RECORDED=1`). The fixture gained the states and refusals phase 3b's
   review named (left running, failed, time limit, scoring stages including waiting for the
   knowledge-base lab, a reference error, a failed second scoring, damaged records, the
   overview busy and its read count unreadable, the plan and kept lines). The time estimate
   scales each measured seed of the same preset to the chosen updates and warns when the
   slowest passes the 50-minute arm limit. The protect step stated its limit from a
   development measurement of one-word synonym copies; phase 5 removed that figure, as the
   hand-made synonym list it was measured on is not kept and no test recomputes it (see
   phase 5). Map cards were not added.
5. **Recorded runs, guide and sources**. On a quiet machine if the owner can give one: a
   default set, both arms × 3 seeds, full evaluation, `distilEvidence.json`;
   `docs/concepts/distillation.md`; outside claims read and quoted with dates, or left off;
   `docs/CURRENT-STATE.md`; the ledger row naming what `lab-6t3` reuses; the second agent's
   learner-journey review.

   **As built (28 December 2026, reviewed the same day; review below).** The recorded run
   itself was made in phase 3 (its one read of the test split); phase 5 added what is read from it and the person's own counterpart.
   - **Kept, lost and copied** (section 7 and the recorded detail): overall counts only, each
     through `PassRate` with its Wilson interval, the person's run beside the recorded one in
     one table per model (median GPT seed, word counter with hard labels, keyword rule), with
     the expected-if-spread-evenly figure marked worked out, and the limit: the keyword rule
     "copies" too, since both it and the teacher say `other` when unsure. **Deviation:** the
     design's "every such query listed" is not built; no test query and no per-query outcome
     is shown, so nothing on the page can be tuned on. The recorded file gained
     `copied_by_model`, `confusion` and `twenty_tokens`, reduced from the committed record by
     `test_distil_page_record.py` with drift tests.
   - **Confusion matrices**: teacher and median GPT student, recorded and the person's own; a
     table with a number in every cell, the diagonal bold with a hidden "right", a sentence
     of the commonest mistakes, and a "same counts as a list" disclosure as the twin; no
     colour carries meaning.
   - **Read it** (section 9, new): the teacher's 20 tokens for three recorded lines (from the
     committed labelling replies, labelled as recorded) and for any labelling call of the
     person's own set, one at a time, from `GET /api/distil/sets/{id}/entries/{kind}/{n}`,
     which reads the journal and rebuilds the exact request from the plan (its SHA-256 checked
     against the journal) and contacts nothing; the set's plan and funnel; three code
     excerpts (`distil_funnel`, `distil_read_labels`, `distil_soft_loss`); read-only `curl`
     commands. Nothing in it calls a model.
   - **Plan request** waits 400 ms after typing stops; Start stays disabled until the plan for
     the settings on screen has answered.
   - **Guide** `docs/concepts/distillation.md` (catalogued as concept 31 after the merge: the agent safety guide took 30), leading with the
     28 December figures; `test_distil_guide.py` checks every number in its prose against
     the recorded file, the set summary, the development check or the lab's constants, and
     rebuilds its lead sentences and tables from the record. Map cards `synthetic-data` and
     `distillation` (runs); `evaluation-set` links `/distil`. README and CURRENT-STATE lines.
   - **Not built:** the Outpost checkout's 23 questions (optional in this design; needs a new
     evaluate option and a read of another repository's file), `distilEvidence.json` as a
     separate file (the page record `distilRecorded.json` holds it), outside claims (none
     quoted), and the second agent's learner-journey review. The ledger row is the
     coordinator's.

   **Review, 28 December 2026 (the phase 5 reviewer).** Every new recorded figure was recomputed
   from `final.json`'s answers and `authored_test.json`: kept, lost and copied for all nine
   models (for example the median GPT seed kept 59 of the teacher's 175, lost 116, gave the same wrong label on 8 of
   the teacher's 35 mistakes against 4.7 if spread evenly; the rule 88, 87 and 15 against 5.0), and the
   six confusion matrices (every row 30, every column summing to the 210, the diagonals 175,
   93, 126, 61, 66 and 74). Fixed in review: the entries route showed a call tried again by its
   first, failed attempt (now its latest that ended ok) and rebuilt a labelling request without
   `labelling_body`'s refusal of a test query (now through it, refusing such an entry with
   `distil_entry_test_query`, 409); the page record's drift test compared the 20 tokens' floats
   (made with `math.exp` and `math.log`) to the last bit, which GitHub's Linux run would not
   reproduce (now within `same_call`'s derived bound); the guide's figures test passed with a
   figure changed to another number found anywhere in the record (it now rebuilds each figure's
   sentence); a matrix's and the 20 tokens' captions ran past their scroll boxes at 390 px; the
   page and guide said the hard label is the largest of the seven sums (it is the label written
   in the reply). What the new views can show, said plainly: the scoring section and the
   matrices are aggregate counts after the one read; the entries route reads only the set's own
   journals (`journal.jsonl`, `relabel.jsonl`), which hold generated lines, never the scoring's
   teacher calls (kept in the student's `evaluation.json`); the 20-token lines are generated
   lines; the protect step's pairs already show some test queries' text, and
   `authored_test.json` is in the repository, so the test queries are not secret. The
   discipline is that nothing the lab or a person chooses is chosen on the test split, and the
   page shows no per-query outcome to choose on; a matrix cell of 1 beside a visible test text
   does not say which query it is.

   **The owner's question (deviation), recommended: accept.** Listing every copied query would
   put test queries with their labels and the student's answers on the page, the one thing
   that invites tuning on them; the counts with the rule's comparison carry the lesson.
   **Outpost's 23 questions:** they need an evaluate option that reads
   `scripts/search-eval/owner-29-nov.json` from an Outpost checkout at scoring time without
   storing it, a skip when the checkout is absent, and a row showing agreement only; a later
   phase if the owner wants the link to Outpost on the page, otherwise drop it (it scores
   nothing). **Outside claims** (Hinton and others, DistilBERT, Self-Instruct, Ollama's
   documentation, Qwen3's terms): they need a phase with the owner's permission to connect,
   each read and quoted with its date; the teacher's licence (decision 15) is still unread and
   is the one that matters before anyone uses the data outside the lab. The guide and page make
   no outside claim, so nothing is wrong without them.

Order: evaluation phase 1, then 1, 2, 3; then 4 (it can start on phase 3's fixture, after
flow-diagram phase 1 has merged `ProcessFlow`), then 5.

## Decisions taken, for the owner to overrule

1. **The task.** (a) Topic of a search query, seven labels; (b) correcting a query; (c)
   answering questions. **Recommendation: (a)**: exact scores, a teacher of this size is
   good at it, labels with unique first characters make soft targets possible, and it sits
   in Outpost's subject without claiming Outpost needs it.
2. **The student.** (a) The lab's Tiny GPT from nothing, the lesson's own trainer; (b) an
   ordinary Train run on the set as a dataset; (c) a Qwen3-0.6B adapter. **Recommendation:
   (a)**, with (b) offered through Save as a dataset: only (a) can train on soft targets
   and score at the answer position; (c) is locked, off by default and a download.
3. **Who writes the test set.** (a) The builder writes it and a reviewer checks every
   label, said plainly on the page; (b) the owner writes or approves it; (c) take
   Outpost's question sets and label them. **Recommendation: (a)** now, and the owner's own
   additions welcome later as a tag `owner`; (c) would copy another repository's text into
   this one.
4. **The teacher gate.** Stop the build if the teacher does not beat the keyword rule on
   dev. **Recommendation: yes**; the screen repeats the check and warns, but lets the person
   go on.
5. **Soft targets at all.** (a) Label-level soft targets from Ollama's top 20; (b) hard
   labels only. **Recommendation: (a)**, because the lab can read the distribution locally
   (probe 3), with its three limits on the page.
6. **Softening temperature.** **Recommendation: leave it out** of the first release
   (temperature 1); an arm later if the measured teacher entropy shows enough uncertainty to
   soften. Reason, made exact in design review: softening divides log-probabilities by T,
   and in probe 3 the runner-up sat 15.65 nats below the top, so even T = 2 leaves it at
   e^−7.8, about 0.0004; and the labels outside the top 20 have no reading at all, so a
   larger T would mostly spread mass by guesswork. **Added in design review:** if phase 1
   measures fewer than one dev query in ten with top probability below 0.9, section 10
   becomes a short advanced note ("the teacher was almost always certain here, so its
   probabilities and its answers were nearly the same data") and the soft arm is trained
   with one seed only, not three; the owner may overrule.
7. **Default plan.** 7 labels × 6 styles × 8 repeats × 10 lines. **Recommendation: keep**,
   re-set after phase 2's timing.
8. **Drop lines the teacher relabels differently.** **Recommendation: on by default,
   switchable**, both counts shown; the difference is itself a lesson about label noise.
9. **Speed through the edge bench.** **Recommendation: no**; the student is not a saved run
   and the bench's cold-start ladder answers another question. The lesson times the student
   itself with edge's conventions and links to `/edge`.
10. **Editable generation prompt.** **Recommendation: yes**, within 2,000 bytes with its
    placeholders required; the labelling prompt and guide stay fixed so every set is scored
    alike.
11. **Updates and seeds.** 2,000 updates, 3 seeds, Tiny. **Recommendation: keep**, re-set on
    dev after phase 3.
12. **No speed ratio.** **Recommendation: show both times with their processors, no
    ratio**: the teacher runs on Ollama's GPU runner, the student on one CPU thread.
13. **Resume a stopped arm mid-way.** **Recommendation: no**; arms are short; saving mid-arm
    needs the optimiser and random state for little gain.
14. **`qwen3:0.6b` as a reference.** **Recommendation: yes, optional**, so the page can set a
    small general model beside the tiny specialist on both kept and lost.
15. **The teacher's licence.** Phase 1 reads the local licence text; **if it forbids
    training another model on outputs, the lesson stops** and this becomes the owner's
    question. Phase 1's reading is the builder's, for that decision only, and is recorded
    in the ledger; it is not page text (see "Licence" under the rules). **Read 28 December
    2026:** the local text is the Apache License 2.0 and forbids nothing about outputs, so
    the lesson does not stop; see "The teacher's licence, read 28 December 2026".
16. **Whether the task should be one of `lab-6t3`'s** (added in design review, 28 December
    2026). (a) Keep the topic task, and make generation, journal and funnel task-free so
    `lab-6t3` imports them (above); (b) make this lesson's task `lab-6t3`'s whole-query
    completion, so its output is directly that project's data; (c) make it word
    correction. `lab-6t3`'s design makes its targets **by code** so they are exact; a
    teacher's guess would make them worse, so (c) teaches distillation where it does not
    belong. (b) has no exact score for a completion and no seven-way distribution to
    soften. **Recommendation: (a)**, and the set's raw query lines (without labels) are
    saved by the same "Save as a dataset" so `lab-6t3`'s later whole-query work can start
    from them.
17. **Fallback intervals** if the owner wants this lesson built before the evaluation
    lesson's phase 1. **Recommendation: no**; wait, because evaluation phase 1 is small,
    has no model and no screen, and two copies of an interval drift.
18. **The word-count student** (added in design review). **Recommendation: yes**: without
    it, a GPT student scoring between the rule and the teacher cannot say whether the
    teacher's data or the model did the work, which is the lesson's question.

## What could not be established

- Every outside claim above.
- The teacher's accuracy on this task, the funnel's counts, the students' scores and every
  time: no set was made. (At design time; phases 1 to 3 have since measured them, above.)
- Whether `top_logprobs` above 20 is accepted, and whether Ollama's `seed` reproduces text.
- Whether Qwen3-0.6B and `qwen3:1.7b` share a tokeniser, and the size of Qwen's vocabulary.
- The licence terms on Qwen3's outputs. (The local licence text was read on 28 December
  2026 and has no term on outputs; terms published elsewhere are unread.)
- What the evaluation lesson will provide (written at the same time).
