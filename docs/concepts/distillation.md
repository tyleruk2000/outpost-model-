# Distillation: a large model writes the data, a small one learns from it

A team wants a search box to offer the right shelf as a person types: a query such as
"boil water notice how long" should go to *water*, "candles or torches" to *power*. A
large language model can sort queries like that, but it is too big and too slow to call
on every key press, and nobody has a pile of labelled queries to train a small model on.
So the team asks the large model to write queries and label them, cleans what it wrote,
trains a small model on the result, and checks the small model on queries the large
model never saw. The large model is the **teacher**, the small one the **student**, and
the whole process is **distillation**.

In the one run this lesson recorded, on 28 December 2026, the small student fell far short
of its teacher. On 210 test queries the teacher never wrote, the teacher was right on 175,
a word counter trained on the teacher's 1,067 labelled lines on 126, a keyword rule with no
training on 93, and the lab's small GPT trained on the same lines on 61, 66 and 74 (three
seeds): below the rule. The rest of this guide says how that was measured and what it rests
on.

This guide goes with **Build with models → Teach a small model** (`/distil`). Everything
it says about the lab is what the code in `server/modellab/distil/` does. The results are
one recorded run on the owner's Mac on 28 December 2026, copied from the file the page
shows them from, `web/src/features/distil/distilRecorded.json`, which the lab's own code
reduces from the committed record in `server/tests/fixtures/distil/`; a test
(`server/tests/test_distil_guide.py`) checks every figure below against those files.

## The idea

```mermaid
flowchart LR
  accTitle: The distillation pipeline in this lesson
  accDescr: The teacher writes queries for each label in several styles. Code checks each line, removes repeats and near repeats, and removes any line close to a held-back query. The teacher labels each kept line again, the labels are balanced and a tenth is held back. A word counter and the lab's small GPT are trained on the rest, and every model is scored once on authored test queries the teacher never wrote.
  T[Teacher writes queries] --> C[Code checks the lines]
  C --> D[Repeats and near repeats removed]
  D --> P[Lines close to a held-back query removed]
  P --> L[Teacher labels each line again]
  L --> B[Balance, then hold back a tenth]
  B --> S[Students trained: word counter and small GPT]
  S --> E[Scored once on authored test queries]
```

The task is one narrow job with seven answers: given a search query typed into a
household emergency library, give its topic, one of **water, food, power, medical,
hazard, contact, other**. Because the answer is one of seven words, code can check every
answer exactly, and no model has to grade another.

The teacher is `qwen3:1.7b` in the Ollama on this computer. Each labelling call asks for
a JSON object whose one field is the label, and asks Ollama for the 20 likeliest tokens at
each position of the reply. Where the label starts, each of the 20 tokens counts for the
one label it is the start of (the tokens "h", "Medical" and " water" each count for one);
whatever starts no label is **unmatched**. The seven sums, divided by their total, are the
line's **soft target**; the label written in the reply is its **hard label**.

The students are a **word counter** (naive Bayes over the words of each training line) and
the lab's own small GPT, trained from nothing to give the label's first letter after
`>`: for `boil water notice how long>` the answer is `w`. Both learn from exactly the same
lines and labels.

Three sources of queries are kept apart:

| Set | Written by | Used for |
| --- | --- | --- |
| Synthetic lines | The teacher | Training, and a tenth held back as the teacher-written test |
| 280 authored queries, 40 a label | The coding agent that built the lesson, each label checked by a second agent, before the teacher wrote anything | 70 for development (choosing settings), 210 for the test (read once) |
| 70 outside-task strings | The same agent | 30 nonsense strings, 20 general requests, 20 searches the library does not cover |

The authored queries are a language model's writing too: they are a different source
from the teacher, not people's real searches.

## What was measured on 28 December 2026

One read of the 210 authored test queries, on the owner's Mac, with `qwen3:1.7b` (Ollama
0.40.16, digest `8f68893c…30e7`) and the students trained before it:

| On the 210 authored test queries | Right | 95% interval (Wilson) | Teacher-written held-back lines right, of 117 |
| --- | --- | --- | --- |
| Teacher `qwen3:1.7b` | 175 | 0.777 to 0.878 | (its own labels) |
| Word counter, hard labels | 126 | 0.533 to 0.664 | 106 |
| Word counter, soft targets | 127 | 0.537 to 0.668 | 106 |
| Keyword rule (no training) | 93 | 0.377 to 0.510 | 77 |
| GPT student, hard labels, seed 0 | 61 | 0.233 to 0.355 | 75 |
| GPT student, hard labels, seed 1 (the median seed) | 66 | 0.255 to 0.380 | 76 |
| GPT student, hard labels, seed 2 | 74 | 0.291 to 0.419 | 79 |
| GPT student, soft targets, seed 0 | 69 | 0.269 to 0.395 | 74 |
| GPT student, untrained | 32 | 0.110 to 0.207 | 12 |

Each comparison was paired on the same 210 queries (Bonett and Price's interval with
McNemar's exact test, from `server/modellab/evaluation/stats.py`). The teacher was right
more often than the keyword rule (difference +0.390), and so was the word counter (+0.157).
The keyword rule was right more often than the GPT student on each of the three seeds
(the GPT student minus the rule: −0.152, −0.129 and −0.090), and the word counter more often than the GPT student on each.
Soft targets against hard labels, seed 0 against seed 0, could not be told apart
(+0.038, interval −0.016 to 0.091).

So on these queries the teacher's data took a word counter from the rule's 93 to 126, and
the GPT student trained on the same 1,067 lines reached 61, 66 and 74: below the rule. On
the teacher's own held-back lines the same GPT student was right on 75 to 79 of 117. One
measured difference between the two test sets: 28% of the words in the test queries never
occur in the training lines, against 4.6% of the words in the held-back lines (words
split as the keyword rule splits them, counted per occurrence).

### What this rests on

- One teacher, one set of 1,067 training lines, 210 test queries read once.
- Three seeds of one GPT setting (Small, 1,000 updates, dropout 0.2), chosen on the 70
  development queries from four candidates by a rule written down before any of them was
  trained. The candidates differed by a few development queries, so the choice could as
  well have gone another way.
- Soft against hard rests on one seed, and "cannot tell" is the only fair reading.
- The machine was busy: the load average was 71.61 when scoring started and 64.35 when it
  ended, on 12 cores.

These are this lesson's numbers. They do not say that a small student keeps a teacher's
skill, nor that a word counter does better than a neural student in general.

## The one read of the test queries

A test set says how a model does on queries nothing was chosen on, only while nothing has
been chosen on it. So the settings (the labelling prompt, the cleaning thresholds, the
student's setting) were chosen on the 70 development queries, frozen in a commit with the
SHA-256 of the configuration, and only then were the 210 test queries opened. The
recorded run's `test_reads.json` holds exactly one opening. The teacher saw the test
queries only in that read; none was ever sent to it to write or label training lines.

The page keeps to the same rule for a person's own student. Scoring opens the test split
through that student's own record of reads: once, and a second read needs a reason,
written down beside it. The lab also keeps a count of every read across all students, kept
when a student is deleted, and the page shows it ("The test split has been read once in
this lab, by 1 student"). A result chosen after seeing earlier results on the same queries
says less than the first, and the count is how the page says so.

The page shows the person's own result as overall counts only: how many queries each model
got right, kept, lost and copied, and where each label went. It does not list which test
query a model got right, so nothing on the page can be used to tune on the test queries.

## Cleaning: what survived each step

The recorded set, cleaned again by the lab's code with no model call:

| Step | Lines in | Lines out | Removed |
| --- | --- | --- | --- |
| Plan | | 336 calls | 3,360 lines asked for |
| Generate | 336 calls | 3,236 | none failed |
| Parse and check | 3,236 | 2,862 | empty 149, too long 97, prompt echoed 77, outside the alphabet 35, too many words 10, preamble 6 |
| Exact duplicates | 2,862 | 2,246 | repeat 600, conflict 16 |
| Near duplicates | 2,246 | 1,927 | near repeat 303, conflict 16 |
| Protect the held-back queries | 1,927 | 1,918 | close to a test query 5, to a development query 4 |
| The teacher labels again | 1,918 | 1,605 | disagrees with the label it was written for 291, unreadable 22 |
| Balance | 1,605 | 1,184 | over the cap: hazard 150, medical 121, water 55, power 52, contact 43 |
| Split | 1,184 | 1,067 train, 117 held back | |

The teacher's 336 calls took 12.2 minutes and its 1,923 labelling calls 10.0 minutes. (The
set was made with the protect step at 0.7; cleaned again at its threshold now, 0.6, 1,918
lines reach the labelling step, so the five more lines it removes were sent to the teacher
in the recorded run. They are generated lines, not test queries.) Of the 3,236 lines it
wrote, 1,067 were trained on.

**What the protect step can and cannot catch.** It compares letters and words: a line is
removed when it shares at least 0.6 of its three-letter pieces, or 0.8 of its words (common
words left out), with a development query, a test query or an outside-task string. Measured
on copies planted in the 70 development queries, at 0.6 it caught every copy with one
letter dropped, doubled or swapped, and every copy with a word added at either end
(`server/tests/test_distil_funnel.py` recomputes both). It does not compare meanings, so a
line that says the same thing in other words can get through. Its removals are the
evidence the test queries did not leak into training; the ten closest lines it kept are
on the page beside them, so a person can judge the threshold.

## What the student kept, lost and copied

Counted against the teacher on the same 210 queries. The teacher was right on 175 and wrong
on 35.

| | Kept: right where the teacher was right | Copied: the teacher's same wrong label | If its wrong answers were spread evenly (worked out) |
| --- | --- | --- | --- |
| GPT student, seed 1 (the median) | 59 of 175 | 8 of 35 | 4.7 |
| Word counter, hard labels | 111 of 175 | 9 of 35 | 3.3 |
| Keyword rule | 88 of 175 | 15 of 35 | 5.0 |

The keyword rule learnt nothing from the teacher and still "copies" it more than either
student: the rule and the teacher both say *other* when they do not know. So a copied
count above the even spread is not proof that a student learnt the teacher's mistakes.
The page shows these counts with their intervals, and a confusion matrix for the teacher
and the median student (rows the label a query was written with, columns the label given,
a number in every cell).

## What it lost outside the task

| Labelled *other* | Nonsense strings, of 30 | Searches the library does not cover, of 20 |
| --- | --- | --- |
| Teacher | 29 | 20 |
| GPT student, seed 1 | 9 | 4 |

The GPT students gave a confident library label to most strings they could not read: a
student trained only on the seven labels can only give a label, by design. The teacher
passed 12 of the 20 general requests by the code's check; the students cannot answer them
at all.

## What it costs

The GPT student has 815,360 parameters, 3,261,440 bytes as 32-bit numbers, and took a
median of 67.7 ms a query one at a time on the Mac's processor, in one Python process with
4 threads, at a load average of 69 before and 64 after. The word counter keeps 1,389
numbers and took a median of 0.11 ms. The teacher has 2,031,739,904 parameters (Q4_K_M, as
Ollama reports) and Ollama reported a median of 215 ms a query on its GPU runner; the lab's
clock read 284 ms. They ran on different processors, so no ratio is given.

## Soft targets

The teacher was nearly always certain: of its 70 replies on the development queries, 4
had a top probability below 0.9. When the teacher puts nearly all its probability on one label, its
probabilities and its answer are nearly the same data, and here the one seed of soft
targets could not be told apart from hard labels. The page's **Read it** section shows the
teacher's 20 tokens for three of the recorded set's lines: for "what are the signs that
water is no longer safe to drink" they put 0.42 on hazard, 0.36 on medical and 0.22 on water
once divided over the labels.

## See it

Open **Build with models → Teach a small model**. **What was measured** leads with the
recorded run and opens its detail: the per-label table, what each model kept, lost and
copied, the confusion matrices and what was lost outside the task. **Check the teacher**
sends the 70 development queries to the teacher in your Ollama; **Write the data**
works the plan out before Start sends anything; **Clean it** draws the steps above for
your own set; **Teach the student** trains on your set; **Score it once** reads the test
queries once and shows your counts beside the recorded ones; **Read it** shows the 20
tokens, one exact call, the code and read-only `curl` commands. See the
[glossary](../glossary.md) for the terms, and [Evaluation](../real-world/evaluation.md)
for the paired comparison and the intervals.

## Read it

- [`server/modellab/distil/topics.py`](../../server/modellab/distil/topics.py), excerpt `distil_funnel`: the cleaning steps in their order, up to the step that protects the held-back queries.
- [`server/modellab/distil/teacher.py`](../../server/modellab/distil/teacher.py), excerpt `distil_read_labels`: the teacher's 20 tokens read as a distribution over the seven labels, and the unmatched mass.
- [`server/modellab/distil/train.py`](../../server/modellab/distil/train.py), excerpt `distil_soft_loss`: hard and soft targets on the label initials, and the one cross-entropy both use.

## Common misunderstandings

- **"A student trained on a teacher's labels keeps most of the teacher's skill."** Here the
  GPT student was right on 61 to 74 of 210 against the teacher's 175, below a keyword rule.
- **"A high score on the teacher's own held-back lines shows the student learnt the task."**
  The GPT student was right on 75 to 79 of 117 of those, and the held-back lines share the
  training lines' words far more than the authored queries do.
- **"A word counter beats a neural network."** On this set, with these 1,067 lines, the
  word counter scored higher than this GPT setting. That is one set and one setting.
- **"Soft targets always help."** With a teacher this certain they were nearly the same as
  hard labels, and on one seed the two could not be told apart.
- **"The protect step proves nothing leaked."** It proves no line shared enough letters or
  words with a held-back query. A line with the same meaning in other words can pass it.
- **"A copied mistake means the student learnt it from the teacher."** The keyword rule,
  which learnt nothing, matched the teacher's wrong label on 15 of its 35 mistakes.
