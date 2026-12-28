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
| Character tokeniser | `server/modellab/tokenisers/char.py` | Reused with a fixed alphabet, as `thinking/steps.py` does. |
| A trainer outside the run queue | `server/modellab/thinking/steps.py` (`train_arm`), `thinking/steps_runs.py` (one job, a thread, `knowledge.inspect(work)` holding the lab's model slot, Stop between updates) | **The pattern followed.** Reuses `training/loop.py`'s `make_optimiser` and `training_step`-style update and `training/schedule.py`'s `lr_at`, and the Train form's Tiny defaults. `training/worker.py` and `training/auxiliary.py` are source-locked (`runtime/gpt2_product/`); they are **called through the existing lease, never edited**. |
| Train's queue and fine-tuning a saved GPT | `training/routes.py` `POST /api/runs`, `fine_tuning/native.py` | Not used for the lesson's student (it trains whole windows of one text and cannot train on soft targets). The cleaned set is offered as a **dataset** so a person can also train an ordinary run on it (below). |
| Chat fine-tuning of Qwen3-0.6B, GPT-2 fine-tuning, own Qwen examples | `tuning/`, `fine_tuning/qwen_*`, `fine_tuning/gpt2_*`, `examples/standard_tools/chat_tuning/` | **Not used.** Locked (`runtime/chat_tuning*`, `runtime/gpt2_*`), off by default (`MODELLAB_QWEN_PREPARATION`), and the Qwen files are a download not on every machine. Named in the guide as the bigger version of the same idea. |
| LoRA by hand, the model tree | `model_tree/`, `docs/concepts/model-tree.md` | Not used (it adapts a fine-tune; this student is trained from nothing). |
| Cleaning steps and their funnel | `server/modellab/datasets/cleaning.py` (`exact_duplicates`, `near_duplicates` by MinHash over five-word shingles, `minhash`, `similarity`, the counts-and-examples funnel), `web/src/features/datasets/PipelineCleaning.tsx` | **Reused**: `minhash` and `similarity` are called on **character three-grams** (five-word shingles do not work on queries of three to eight words); the funnel's record shape (count changed or dropped, three examples each) and its screen pattern are followed. `cleaning.py` itself is unchanged. |
| Making a dataset from text | `datasets/routes.py` `POST /api/datasets` (pasted text, 50 MB) | **Reused** for "Save as a dataset". |
| Ollama, its guards and limits | `knowledge/ollama_transport.py` (loopback only, no proxy, local-only setting required, named `Limits` such as `EDGE_REFERENCE`), `edge/ollama_reference.py` (`/api/show`, `/api/ps` before and after, Ollama's METRICS read as reported), `components/OllamaLocalOnly` | **Reused** for every teacher call, with two new named `Limits`. The teacher's size and memory are read the way the edge reference reads them. |
| Durable journals | `agents/durable.py`, `agents/actor_journal.py` (a journal written after each model call, replayed on resume) | **The pattern followed** for a generation job that survives Stop and a restart. |
| Held-back evaluation, confusion matrix, classifier, data leakage | `ngram/evaluation.py`; glossary entries Classifier, Confusion matrix, Data leakage, Baseline, Held-back problems, MinHash, Answer-only labels, Cross-entropy, Softmax, Temperature, Top-k, Structured output | Linked; the confusion matrix is drawn for teacher and student. |
| Intervals | Nothing: no Wilson interval, bootstrap or McNemar test anywhere in `server/modellab` or `web/src` (searched 28 December 2026) | **Needed from the evaluation lesson** (`lab-asr.1`), with a fallback (below). |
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

This lesson builds, as code `lab-6t3` then calls:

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
not build those phases or change the `lab-6t3` design; the ledger row for this lesson
names the three modules as what `lab-6t3` reuses.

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

The page says plainly that the authored set was written by the lab's builder (an AI
agent, not a person typing at a search box), that its value is being **a different
source from the teacher**, and that it has its own habits (decision 3).

**Tags on the authored test**, so robustness is measured, not assumed: `plain`,
`no keyword` (the query does not contain the label's name or any word of its line in the
guide, checked by code), `slip` (one typing slip, made by hand), `long` (a full question
of 8 or more words). Each label has every tag at least five times in the test split.

## Teacher, student and references (all on this machine, no download)

| Role | Model | Facts read on this Mac, 28 December 2026 |
| --- | --- | --- |
| **Teacher** | `qwen3:1.7b` in Ollama 0.40.16 | `/api/show`: `general.parameter_count` 2,031,739,904; `parameter_size` "2.0B"; `quantization_level` Q4_K_M; 28 blocks; width 2,048; capabilities completion, tools, thinking. `ollama list`: 1.4 GB. |
| **Student** | The lab's GPT, Tiny preset (Small offered), trained from nothing by the lesson | 107,008 parameters (Tiny, 44 tokens), 428,032 bytes as 32-bit numbers (worked out) |
| **Untrained student** | The same model at update 0 | Shown as the starting point on the training curve |
| **Keyword rule** | Code: count the guide's words for each label in the query; most wins; none or a tie gives `other` | The cheapest thing that could do the job; the teacher must beat it |
| **Smaller general model, prompted** (optional) | `qwen3:0.6b`, same prompt as the teacher, not trained | A model that kept its general skill but is smaller; contrasts with the specialist |

**The teacher must be shown better before anything else (phase 1 gate).** Phase 1
measures the teacher and the keyword rule on the authored **dev** split and records it.
If the teacher's accuracy's lower interval bound is not above the keyword rule's
accuracy, the build stops and the label set or guide is revised **on dev only**, before
generation is built. The screen repeats the check on the person's machine as section 2 and,
if it fails there, says "The teacher is not better than a keyword rule on this task here;
a student would learn its mistakes" and still lets the person go on. A 1.7-billion
model is small: that is why the task is seven labels and not open writing.

## Soft targets: possible here, and only at the level of the labels

**Ollama 0.40.16 returns log-probabilities.** A chat request with `"logprobs": true,
"top_logprobs": 20` returned, for each generated token, its log-probability and the 20
likeliest tokens with theirs (probe 3 below). So the lab **can** read the teacher's
distribution locally, within three limits the page states:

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
only, with thinking off (`think: false`) and temperature 0. At the first answer position,
each of the 20 tokens is decoded from its `bytes`, stripped of leading spaces and
punctuation and lower-cased; it counts towards a label when it is a non-empty start of
exactly one label's name ("sh" would count for a label `shelter`, as probe 3 showed for
that word; `hazard` and the others are checked the same way). Tokens that start no label,
or more than one, go to **unmatched mass**. The seven sums are renormalised; the record
keeps the raw sums and the unmatched mass. An example whose unmatched mass is above 0.5 is
dropped as unreadable (counted). Phase 1 checks, on the dev split, that each label's own
first token is unique to it; a label set that fails is changed before generation.

**How the student reads its own distribution.** Its next-character scores at the position
after `>`, restricted to the seven label initials and passed through a softmax. Its answer
is the label with the highest score ("held to the labels"). A free greedy answer is also
recorded, to show how often the student would write something that is not a label.

**The two training arms (call, decision 5).** The same model, data, updates, batch and
seeds:

- **Hard labels**: cross-entropy at the answer position against the teacher's chosen
  label (one-hot).
- **Soft targets**: cross-entropy at the same position against the teacher's renormalised
  seven-label distribution, at temperature 1 (the distribution as read; a softening
  temperature is left out, decision 6).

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

The page's central figure is this flow drawn as boxes and arrows (SVG, its table twin
beneath), each box carrying **the count from the person's own set** and each arrow the
count removed with the reason, as the dataset cleaning funnel does. Before a set exists
the boxes show the plan's figures labelled "planned" and no removal counts.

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

| Step | What the code does | What is removed, and the reason shown |
| --- | --- | --- |
| **Plan** | Labels × styles × repeats calls, each asking for 10 queries; default 7 × 6 × 8 = 336 calls, 3,360 lines asked for **(call, decision 7)** | Nothing; the plan, the time estimate and the disk are shown before Start |
| **Generate** | One teacher call per planned call: the generation prompt (below), temperature 0.9, top-p 0.95, `seed` = the set's seed + call number, `num_predict` 400, thinking off. Raw reply bytes kept in the journal | Calls that failed or hit their limit, counted; their lines are absent |
| **Parse and check** (code) | Split the reply into lines; strip a leading number, bullet or quotes (counted as "tidied", not removed); lower-case; `NFKD` with marks dropped | Empty; a preamble or comment ("here are", "sure", a line ending in `:`); outside the alphabet; shorter than 3 or longer than 60 characters; more than 12 words; the prompt echoed (contains "search box" or "query"). Each reason counted with three examples |
| **Exact duplicates** | After removing punctuation and collapsing spaces | Repeats of a kept line. A repeat asked for under a **different** label is counted apart as a **conflict** |
| **Near duplicates** | `cleaning.minhash` and `cleaning.similarity` over character three-grams of the line with a space at each end; threshold 0.7 by default **(call: measured in phase 2 on dev pairs and fixed then)** | Lines too like a kept one; the closest pair for each of three examples shown with its similarity |
| **Teacher labels again** | The labelling prompt on every surviving line, temperature 0, top 20 log-probabilities; the hard label is the teacher's top label from this pass, the soft target its distribution | Lines whose relabel disagrees with the label they were written for (switchable, on by default, decision 8); lines whose unmatched mass is above 0.5 |
| **Protect the test set** | Exact and near-duplicate check (same threshold) of every line against every authored dev and test query, and every outside-task string | Lines too close to a protected query, with the pair shown. **Its count is the evidence that the test is not leaked** |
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
   it nearly as well.*
2. **Is the teacher any good? (measured first).** **Check the teacher** sends the authored
   dev split (70 queries) to `qwen3:1.7b` and runs the keyword rule. Shows accuracy with
   interval for both, per label, the confusion matrix, and the teacher's time per query
   (reported by Ollama). The untrained student's accuracy is shown too (it is about one in
   seven by construction; the measured figure from update 0 is shown when a student exists).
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
   keyword rule, `qwen3:0.6b` if run; accuracy with 95 per cent intervals (median over
   seeds, every seed in the table); **student minus teacher with a paired interval**; per
   tag; per label; agreement with the teacher. Then the **same student on the
   teacher-written test** beside it, with the gap and a sentence written by code from the
   numbers ("On the teacher's own writing the student scored 93 of 100; on queries the
   teacher never wrote, 151 of 210"). Idea: *a test set written by the teacher grades the
   student on the teacher's habits.*
7. **What it copied.** Confusion matrices of teacher and student against the hand labels,
   side by side. For the authored-test queries the teacher got wrong: how many the student
   got wrong **with the teacher's same wrong label**, wrong with another label, and right;
   beside the share expected if the student's wrong answers were spread as its wrong
   answers are elsewhere (worked out from its own error counts, labelled so). Every such
   query listed. Idea: *a student learns its teacher's mistakes as faithfully as its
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
| Accuracy (teacher, student, rule, `qwen3:0.6b`) | Right answers ÷ items on the named split; a teacher answer counts as its top label from the labelling pass; an unreadable teacher answer counts as wrong and is counted apart | Measured, with "k of n". With fewer than 20 items, no interval; "too few to say" |
| 95 per cent interval for an accuracy | Wilson score interval on k of n (from the evaluation lesson's component, or the fallback) | Measured interval. n < 20: not shown |
| Student minus teacher | Same items, paired: the difference of accuracies, with a paired bootstrap interval (2,000 resamples of items, seed 0) **(call: the evaluation lesson may choose McNemar or another; this design takes what it provides)** | Measured; "the interval includes zero" sentence when it does |
| Seeds | Each seed's student scored separately; the headline is the median seed, every seed in the table; the interval is per seed (items, not seeds) | Measured. One seed: "one seed; another may differ" |
| Teacher-written test accuracy | Student against the teacher's own labels on the held-back tenth of the set | Measured, labelled "graded against the teacher's labels" |
| Agreement with the teacher | Share of items where the student's label equals the teacher's | Measured |
| Copied mistakes | On authored-test items the teacher got wrong: student same wrong label / other wrong / right, as counts. Expected same-wrong share by chance: for each such item, the student's share of wrong answers going to the teacher's label among its wrong answers on the other test items with the same gold label, summed (worked out) | Measured counts; expected share "worked out from the student's other errors". Fewer than 5 teacher errors: listed, no shares |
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
| Student time per query | Batch of 1, CPU, one thread (`torch.set_num_threads(1)` in the evaluation worker thread; the server's own setting restored after), each authored test query once after 5 warm-up queries; median and range | Measured, "this Mac's CPU, one thread", load average before and after |
| Teacher time per query | From the labelling pass on the authored test: `prompt_eval_duration` + `eval_duration` per call, median and range (reported by Ollama); and the lab's own wall clock per call; `load_duration` shown apart; the processor Ollama reports (`/api/ps` `size_vram` > 0 means its GPU) | Reported by Ollama and measured by the lab, each labelled |
| Conditions | Load average before and after each job; whether a lab training run, the knowledge-base lab or an edge bench was active (the overlap flags edge uses); other models listed in `/api/ps` before and after a teacher job; Ollama version; the teacher's digest from `/api/tags` | Recorded beside every result |

**Not on the page, and why:** a cost in money (no figure the lab measured); speed on a
phone or a Raspberry Pi (not measured); "the student is X times faster" as one number
(two different processors, CPU and GPU; the page shows both times with their processors
and no ratio, decision 12).

## Intervals: what this lesson needs from the evaluation lesson (`lab-asr.1`)

The evaluation design (`2026-12-28-evaluation-lesson-design.md`) is being written at the
same time and was not available to read. This lesson needs, as one importable server
module and its web twin:

1. `wilson(k, n, confidence=0.95) -> (low, high)`.
2. A paired comparison of two systems on the same items: `paired_difference(a_right,
   b_right, *, seed, resamples) -> (difference, low, high)`, or whatever paired method that
   lesson chooses, documented in its glossary entry.
3. Glossary entries for **confidence interval** and the paired method, which this page
   links rather than defines.

**Fallback** if `lab-asr.1` has not merged when phase 1 starts: `distil/scores.py`
implements exactly these two functions (about 40 lines, Wilson's formula and a seeded
bootstrap), tested against values worked by hand, with the glossary entries added here.
When the evaluation module lands, `distil/scores.py` becomes a re-export and a test checks
both give the same numbers on the recorded set, so no figure on the page moves silently.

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
and 3 measure both and set the limits from the measurements.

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
| `train.py` | The student trainer (`thinking/steps.py`'s pattern): per-example batches padded at the end, logits gathered at each example's answer position, hard or soft cross-entropy restricted to the seven label initials, AdamW from `training/loop.py`, `lr_at`; runs inside `knowledge.inspect(work)` so it holds the lab's model slot as the worked-steps run does |
| `evaluate.py` | All sets, all arms, copied mistakes, speed, conditions |
| `scores.py` | The interval functions or the re-export (above) |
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
change the other's timings); a training job takes the model slot and so waits for, or
refuses while, a run or heavy job holds it, as the worked-steps run does. A teacher job is
not refused while a lab run trains; it is recorded.

**What holds what, and for how long.** A teacher job holds no lab slot and keeps the
teacher loaded in Ollama only as Ollama itself decides (the lab never unloads a model,
as edge decided). A training job holds the model slot for its whole length (estimated
minutes, measured in phase 3). Evaluation of a student holds it for the student's part
(seconds) and not during teacher calls.

**Privacy.** A set holds no personal data unless the person writes it into the edited
prompt; the edited prompt is kept in `plan.json` and shown on the page only. Outpost's 23
questions are read from the checkout at evaluation time and **not stored**; only the
labels and agreement are kept, with the questions' file SHA-256. The `outpost`
checkout path is found as `outpost_chat` finds it, or `MODELLAB_OUTPOST_CHECKOUT`.

### Web: `web/src/features/distil/`

`DistilScreen.tsx` (sections 1 to 11), `PipelineFlow.tsx` (the SVG flow with counts, table
twin, each arrow a button opening its removals), `Coverage.tsx`, `TeacherCheck.tsx`,
`StudentTraining.tsx` (`LineChart`), `KeptTable.tsx`, `CopiedMistakes.tsx` (two
`Heatmap` confusion matrices with numbers in every cell, not colour alone),
`LostPanel.tsx`, `TradePanel.tsx`, `SoftOrHard.tsx`, `distilApi.ts`, `distilMath.ts`
(medians, the code-written sentences, recomputed from raw rows so a test can check them),
`distil.css` (tokens only), `distilFixture.json` made by the server code on a scripted fake
teacher with a drift test, `distilEvidence.json` (phase 5). Reused: `TableScroll`,
`StateViews`, `GlossaryTerm`, `ControlHelp` (every control in the settings inventory),
`ConfirmDeletion`, `CodeExcerpt`, `Histogram`, `Heatmap`, `LineChart`, `BarList`,
`OllamaLocalOnly`. Shared: `nav.ts` (one item in Build with models), the router,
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
  training curve read.
- **Teaching text.** British spelling, sentence case, plain words; only what was measured
  or what the code does; new terms in `docs/glossary.md`.

## Glossary entries this needs

Distillation (knowledge distillation); Teacher model; Student model; Synthetic data;
Hard labels (hard targets); Soft targets (teacher probabilities); Log-probability
(`logprobs`, top log-probabilities); Unmatched mass; Label guide; Test-set protection
(decontamination); Class balance; Data coverage; Copied mistakes; Out-of-scope input;
Top-p (nucleus sampling) if the inference lesson (`lab-asr.3`) has not added it;
Confidence interval and the paired method, from `lab-asr.1` or here (fallback).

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
- **Copied-mistake expectation.** The "by chance" figure is a model of the student's
  errors; press on whether it is worked out from data it was not fitted to.
- **A busy machine and Ollama's other users.** Other agents load other models, so the
  teacher reloads; `load_duration` is shown apart and the conditions are recorded.
- **The teacher's licence for training** (above): unread.
- **Small numbers.** 30 per label on the test; per-tag cells of five or more items have wide
  intervals; the page shows counts.

## Testing and acceptance

- **Server, pure**: the funnel on authored fixture replies (every reason, counts, examples,
  conflicts, protect step finds an exact and a near copy of a test query); `read_labels`
  on recorded log-probability replies (including a token that starts two labels, and
  unmatched mass); the keyword rule; scores against hand-worked values; the hard and soft
  losses against a hand computation on a 2-example batch; padding does not change the
  answer-position logits (a causal-mask test); held-to-labels readout.
- **Server, jobs**: generation against the scripted fake with Stop after call 3, Resume,
  and a restart in between (journal entries once each); a changed digest refuses Resume;
  limits; one job at a time; a 50-update training on a fixture set holding the model slot,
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

1. **Task, sets and the teacher check** (server core, real model). `task.py`, the authored
   sets and their reviewer pass, `rule.py`, `teacher.py` (labelling only), `read_labels`,
   `scores.py` or the evaluation lesson's import; the teacher and rule on dev, the
   first-token check and the licence read, recorded in the ledger. **Gate:** teacher's
   lower bound above the rule, or the guide is revised on dev. Needs Ollama and
   `qwen3:1.7b` on the owner's Mac; tests run on fakes.
2. **Generation and the funnel** (server). `journal.py`, `generate.py`, `funnel.py`, the
   `Limits`, `store.py` for sets, the near-duplicate threshold measured on dev pairs; one
   real default set made and timed; the bounds re-set from the timing.
3. **Student, evaluation and routes** (server). `train.py`, `evaluate.py`, students in
   `store.py`, every route, deletion kinds, reset, Save as a dataset; one real training
   timed and the training bound set; `distilFixture.json` from the code.
4. **The screen** (web). `/distil`, sections 1 to 11, every state, the flow diagram, Map
   cards, nav, settings inventory, glossary entries, `e2e/distil.spec.ts`.
5. **Recorded runs, guide and sources**. On a quiet machine if the owner can give one: a
   default set, both arms × 3 seeds, full evaluation, `distilEvidence.json`;
   `docs/concepts/distillation.md`; outside claims read and quoted with dates, or left off;
   `docs/CURRENT-STATE.md`; the ledger row naming what `lab-6t3` reuses; the second agent's
   learner-journey review.

Order: 1, 2, 3, then 4 (it can start on phase 3's fixture), then 5.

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
   soften.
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
    question.

## What could not be established

- Every outside claim above.
- The teacher's accuracy on this task, the funnel's counts, the students' scores and every
  time: no set was made.
- Whether `top_logprobs` above 20 is accepted, and whether Ollama's `seed` reproduces text.
- Whether Qwen3-0.6B and `qwen3:1.7b` share a tokeniser, and the size of Qwen's vocabulary.
- The licence terms on Qwen3's outputs.
- What the evaluation lesson will provide (written at the same time).
