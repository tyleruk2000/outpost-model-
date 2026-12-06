# Learn or look up: training on notes against retrieving them

A question every team that puts a model to work on its own documents has to answer:
should the model be **trained on** the documents, or should it **look them up** each
time it is asked? This guide explains both, then what the lab's comparison measures and
what it cannot show.

## The idea

A language model answers by continuing text. Whatever it "knows" has to reach that
continuation by one of two routes.

- **Through the weights.** Training changes the model's weights (the numbers it computes
  with) so that the notes' text becomes more likely. Afterwards the question alone goes
  in, and the answer can only come from what training left in those numbers. Training
  that starts from an existing model is [fine-tuning](../glossary.md#fine-tuning); when
  it uses the same next-token objective as the model's first training, on plain text, it
  is [continued pretraining](../glossary.md#continued-pretraining-continued-next-token-training).
- **Through the input.** A search finds the note that best matches the question and
  places its text in the model's input, before the question. The weights do not change.
  This is [retrieval-augmented generation](../glossary.md#retrieval-augmented-generation-rag)
  (RAG). The model can use the note only if it has learned to read a passage and copy
  from it.

```mermaid
flowchart LR
  N[Notes] --> T[Training] --> W[Changed weights] --> A1[Answer]
  Q[Question] --> S[Search the notes] --> P[Passage in the input] --> U[Unchanged model] --> A2[Answer]
```

Text description: on the first line, notes go into training, which produces changed
weights, which produce an answer. On the second, a question goes to a search of the
notes, the best passage is placed in the input of an unchanged model, which answers.

When a note changes, the two routes behave differently. Retrieval reads whatever the
notes say now: the next search finds the new text. A trained model still holds what it
was trained on until it is trained again.

## What the lab compares

**Knowledge-base lab → Learn or look up** (`/knowledge/learn-or-look-up`) uses five
short notes written for the lesson ("Falcon station notes"), kept as two snapshots.
Snapshot 2 is snapshot 1 with one fact changed: "Falcon has 3 servers" becomes 5. Seven
fixed questions cover the kinds the design names:

| Kind | Question | Right answer |
|---|---|---|
| Stated once | Which floor is the Falcon room on? | 4 |
| Asked in other words | On what floor is the Falcon room? | 4 |
| Stated three times | Which day does the Falcon team meet? | Friday |
| Asked in other words | When does the Falcon team meet? | Friday |
| Changed between snapshots | How many servers does Falcon have? | 3, then 5 |
| Not in the notes | How many desks does Falcon have? | unknown |
| Not in the notes | Which city is Falcon in? | unknown |

One press of **Run the comparison** trains three small GPTs (the lab's own model, in
`model/gpt.py`) on the computer's processor and asks every question of four arms:

| Arm | Weights | Where the notes are |
|---|---|---|
| A. Trained from scratch on the notes | random, then trained on snapshot 1 only | in the weights |
| B. Base model alone | the base, unchanged | nowhere |
| C. Base trained on the notes | a copy of the base, trained on snapshot 1 | in the weights |
| D. Base with retrieval | the base, unchanged | in the input |

The **base** is trained first on practice text the lab writes: notes about twenty other
teams, and questions in the knowledge-base lab's own layout. Some practice questions
come with a note in the input (about made-up teams with made-up numbers, so the only way
to answer is to read the passage), some without (about the twenty teams, answered from
their notes elsewhere in the practice text), and some cannot be answered from either and
are answered "unknown". The base never reads anything about Falcon. A and C both take
150 updates of the same size on the same notes, but they do not get identical updates:
A starts from random weights with a learning rate of 0.003 and C from the base's weights
with 0.001, and each draws its own random windows of the notes.

Then the note changes. C is asked again as it is. D searches snapshot 2. A fresh copy of
the base is trained on snapshot 2, to measure what keeping a trained model up to date
costs.

Every answer is checked by a stated rule: the generated text up to the first line break,
citation markers removed, then the [thinking lesson's checker](thinking-models.md):
numbers compared by value, a day among the five weekdays, or the word "unknown". When the
rule cannot pick one answer it says "could not check" with the reason, never a silent
"wrong". The questions never appear in any training text; the run checks this before it
trains ([data leakage](../glossary.md#data-leakage)).

## What is measured, and where it comes from

All from the saved record of the person's own run (`knowledge_bases/learn_lookup/<id>.json`):

- **Every answer**, with its exact input text, the output, the part that was read, the
  verdict and how it was reached (`runs.py _answers`, `lesson.py check`).
- **For D, the search**: every note's BM25 score and rank, the words that matched, and
  which note went into the input (`arms.py search`, using `knowledge/lexical.py`).
- **Lineage of the weights**: the SHA-256 of each model's weights; C's record names the
  base's digest as its start, and the record checks that the base's digest is the same
  after D answered (`base_unchanged`).
- **Cost**: training updates, tokens read, wall time and process CPU time for each
  trained model; the size of each set of weights as 32-bit numbers; for each answer, the
  input and output tokens and the time taken; the time to search the new snapshot.
- **Conditions**: the operating system, processor architecture, PyTorch version and
  thread count. Times were taken while anything else on the computer was running.

Not measured: peak memory, and whether a fact is "stored" in particular weights. No
model files are saved; the record keeps their digests and sizes.

## One run on this Mac

One comparison with the default settings, 6 December 2026, on the owner's Apple M2 Max
(macOS, arm64), PyTorch 2.15.0 on the CPU with one thread, in a private copy of the lab
while other heavy work was running on the same computer (load average about 10). Times
from another run will differ. The answers came out the same in a second run with one
thread, but not with other thread counts: see [Another thread count, other
answers](#another-thread-count-other-answers).

| Arm | Right, snapshot 1 (of 7) | What it did |
|---|---|---|
| A. From scratch | 0 | Repeated fragments of the notes (" te te te …"); five could not be checked, two wrong. It never saw the question layout. |
| B. Base alone | 1 | Wrote a number, a day or a fragment for the Falcon questions (7, 5, Tuesday, "ueday"); right only on desks ("unknown"). |
| C. Base trained on the notes | 5 | Right on all five questions the notes answer, including both reworded ones and the fact stated once. Wrong on both questions the notes do not answer: it wrote "3" instead of "unknown". |
| D. Base with retrieval | 3 | The search put the right note first for all five answerable questions. The model copied the day (Friday, twice) but not the numbers: with "Falcon has 3 servers." in its input it wrote 7, and with "floor 4" it wrote 5. |

After the note changed (snapshot 2 says 5 servers):

- C, trained on snapshot 1, still wrote 3.
- D's search found the new note ("Falcon has 5 servers.") at once, scoring all five notes
  again in 0.2 ms, but the model wrote 7, as before: the right passage does not help a
  model that has not learned to read numbers from it.
- A fresh copy of the base trained on snapshot 2 wrote 5. That took 150 updates in
  2.4 s and a new 3.4 MB copy of the weights.

Costs: the base took 1,500 updates in 502 s (its loss fell from 4.14 to 0.16); A and C
took 150 updates each in 3.6 s and 2.6 s. Every model has 834,176 weights (3.4 MB as
32-bit numbers). D's inputs were 140 to 151 tokens against 85 to 97 for the question
alone, because the note goes into every input. Each answer took between 2 and 15 ms.

### Another thread count, other answers

A reviewer repeated the comparison with the same default settings on the same Mac on
6 December 2026. With one thread, every answer was the same as above. With more threads
the answers changed (right answers out of 7, snapshot 1):

| Threads | A | B | C | D |
|---|---|---|---|---|
| 1 (the run above, and again) | 0 | 1 | 5 | 3 |
| 6 (half this Mac's 12 processor threads: the lab's default when `MODELLAB_THREADS` is unset) | 0 | 0 | 2 | 0 |
| 8 | 0 | 2 | 3 | 1 |

Only the thread count differed. The base's loss was the same in all three runs at
update 1 and at update 10 and had begun to differ by update 20: with more threads PyTorch splits its sums
differently, so their rounding differs slightly, and over 1,500 updates of a model this
small that was enough to change which answers came out right. In the 6-thread run C
wrote 4 for the servers question. In both runs with more threads, D got every question
the notes answer wrong: the right note was in its input each time, and it wrote another
number or day.
So no ordering of the arms here is a stable result: compare more than one run before
reading anything into one.

What the one-thread run shows: in these tiny models, continued pretraining put the
notes' facts where the question could reach them, and also made the model answer a
number to questions the notes do not answer. Retrieval found the right note every time,
but this base had learned to copy a day from a passage and not a number. One check worth knowing: for
"Which city is Falcon in?" D wrote "ueday unknown", which the word rule marks right
because it contains "unknown". These are a few runs' results on seven questions; they say
nothing about large models, where Ovadia and others report the opposite ordering.

## See it

**Knowledge-base lab → Learn or look up**:

1. Read the notes (the changed one is marked) and the seven questions with why each is
   there.
2. **Run the comparison** and watch its eight steps. **Stop the comparison** discards
   everything.
3. Read the right answers per arm at the top of Results, then the table of every answer.
   Choose any cell: the exact input (with the passage for D) and the model's output are
   shown, with the search's ranking and the reason for the verdict.
4. Read "After the note changed": what C, D and the retrained copy said against
   snapshot 2, and what keeping each up to date cost.

## Read it

- [`server/modellab/learn_lookup/runs.py`](../../server/modellab/learn_lookup/runs.py), excerpt `learn_lookup_arms`: training the base, A, C and the retrained copy, and asking every question of each arm.
- [`server/modellab/learn_lookup/arms.py`](../../server/modellab/learn_lookup/arms.py): the training loop, the BM25 search over whole notes, the exact input and greedy answering.
- [`server/modellab/learn_lookup/lesson.py`](../../server/modellab/learn_lookup/lesson.py) and `lesson.json`: the notes, the questions, the practice text and the checks.

## How it is done in real work, and how the lab differs

Lewis and others (2020) introduced retrieval-augmented generation. Their abstract describes
knowledge stored in a model's parameters and an explicit memory the model reads (an
index of Wikipedia passages found by a search model), and lists "updating their world
knowledge" as an open problem for models that keep knowledge only in their parameters
([arXiv 2005.11401](https://arxiv.org/abs/2005.11401), abstract read 6 December 2026).

Ovadia and others (2023) compared the two for adding knowledge to larger models. Their
abstract reports that RAG "consistently outperforms" unsupervised fine-tuning, for
knowledge seen in training and for new knowledge, that models "struggle to learn new
factual information through unsupervised fine-tuning", and that "exposing them to
numerous variations of the same fact during training could alleviate this problem"
([arXiv 2312.05934](https://arxiv.org/abs/2312.05934), abstract read 6 December 2026).
Arm C is that kind of training. The "stated three times" question is a small version of
seeing a fact more than once.

Where the lab differs: one model of under a million weights trained in minutes, five
notes and seven questions, against models with hundreds of millions to billions of
weights and benchmarks of thousands of questions. The search is word matching (BM25)
over whole notes. The base learned to read passages only from the lab's practice text.
A result here shows what these models did on these questions; it is not evidence about
large models either way.

**The fair version on a real model.** The design uses one pretrained model, the float
Qwen3-0.6B bundle, for B, C and D. Those arms are not built yet: answering with Qwen in
float inside the knowledge-base lab and continued pretraining of Qwen on notes both need
changes to the chat-tuning lesson's worker, whose files are pinned by reviewed evidence.
The page says whether the bundle is present in the lab and lists the steps.

## Common misunderstandings

- **"Low loss on the notes means the model can answer questions about them."** No. Loss
  measures how well it predicts the notes' own text. Answering a question asked in
  another layout is a different task; the table shows whether it happened.
- **"Retrieval cannot be wrong."** It can: the search can pick the wrong note (a high
  BM25 score means shared words, not an answer), and the model can ignore or misread the
  passage. Check the search before blaming the model.
- **"A citation marker proves the answer came from the passage."** It shows the model
  wrote "[1]"; it does not show the answer was read from passage 1.
