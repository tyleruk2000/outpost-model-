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

The **base** is trained first on practice text the lab writes: 20,000 pieces, each in the
knowledge-base lab's own question layout. About three fifths put one note in the input
and ask about it. Those notes are about made-up names ("Kavomi") or names no other piece
mentions ("Harbour", "Stork"), with values drawn afresh each time, in six kinds of fact
(servers, floor, meeting day, racks, laptops, staff) and two or three wordings of each
note and question; some notes state two facts, so the base has to find the one asked
about. The only way to answer these is to read the passage. About a sixth ask about
twenty fixed teams with no passage, answered from their notes elsewhere in the text, and
about an eighth ask something no note says, answered "unknown". The wordings of the two
"asked in other words" questions never appear, and the base never reads anything about
Falcon. Each training window starts at the start of a piece, so a window that holds an
answer also holds its passage and question. The [learning rate](../glossary.md#learning-rate-learning_rate)
[warms up](../glossary.md#warm-up-steps-warmup_steps-warm-up) over the first 100 updates,
then falls along a cosine to a tenth, as in the lab's own training (`training/schedule.py`).

After its training the base takes a **reading check**: 60 new questions in the shape of
the Falcon ones (servers, floor, meeting day), about ten names no practice piece
mentions, each with the answer in its passage. The record keeps every answer and the
count. A model that ignored the passage and wrote one fixed value would get about 9 of
the 60 right on average (one in 8 server counts, one in 9 floors, one in 5 days), so the
count says whether this base reads passages at all, which arm D depends on.

A and C both take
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

## Runs on this Mac

Comparisons with the default settings, 6 December 2026, on the owner's Apple M2 Max
(macOS, arm64), PyTorch 2.15.0 on the CPU, each in its own process with a temporary data
folder, while other agents' work was running on the same computer (load average about
10 to 30). Seed 0 is what **Run the comparison** uses; the others are what **Repeat with
another seed** gives. Right answers out of 7, against snapshot 1:

| Threads | Seed | Reading check (of 60) | A | B | C | D | D after the note changed |
|---|---|---|---|---|---|---|---|
| 6 | 0 | 60 | 0 | 3 | 3 | 6 | wrote 5 (right) |
| 6 | 1 | 60 | 0 | 0 | 3 | 5 | wrote 5 (right) |
| 6 | 2 | 60 | 0 | 1 | 3 | 5 | wrote 5 (right) |
| 6 | 3 | 60 | 0 | 2 | 4 | 6 | wrote 5 (right) |
| 6 | 4 | 60 | 0 | 1 | 0 | 5 | wrote 5 (right) |
| 6 | 5 | 60 | 0 | 2 | 2 | 6 | wrote 5 (right) |
| 4 | 0 | 60 | 0 | 2 | 4 | 5 | wrote 5 (right) |
| 4 | 1 | 60 | 0 | 3 | 2 | 6 | wrote 5 (right) |
| 1 | 0 | 60 | 0 | 2 | 0 | 6 | wrote 5 (right) |
| 1 | 1 | 60 | 2 | 2 | 0 | 6 | wrote 5 (right) |

Six threads is half this Mac's 12 processor threads, the lab's default when
`MODELLAB_THREADS` is unset. Another thread count rounds the sums differently, so the
same seed gives slightly different weights; the table shows how much that moved the
answers.

What the runs show:

- **D read its passage.** In all ten runs the base answered all 60 reading-check
  passages right, and D answered all five questions the notes answer: the floor and the
  meeting day in both wordings, and the servers. Before the change it wrote 3 servers;
  after the note changed it wrote 5, from the same unchanged weights, because the search
  put the new note in its input.
- **D also copied when it should not have.** For "How many desks does Falcon have?" the
  search's best note was the servers note (it shares "How", "many", "does", "Falcon"
  and "have"), and D wrote that note's number in nine runs of ten. For "Which city is
  Falcon in?" it wrote "unknown" in five runs and a number in five. A passage in the
  input is not the same as an answer.
- **C varied most.** Training a copy of the base on the notes for 150 updates often
  left it writing fragments of the notes ("The Falcon team meets o…") instead of an
  answer, so the rule could not check many of its answers. It got 0 to 4 right, and the
  servers question right in one run of ten. After the change it still wrote what it had
  learned (or a fragment), never 5.
- **Retraining did not keep up either.** The fresh copy of the base trained on snapshot
  2 wrote 5 for the servers question in none of the ten runs; like C, it mostly wrote
  fragments of the notes. Why, and what gentler training gave, is below
  ("Why C writes pieces of the notes").
- **A almost never answered.** Trained on the notes alone, it mostly repeats pieces of
  them (" ts ts ts", "Thethethe"); it has never seen a question. In one run it wrote "4."
  for both floor questions.
- **B guessed.** The base alone got 0 to 3 right: a day, a number or "unknown", without
  the notes.

Costs, from the six-thread run with seed 5, taken while two one-thread comparisons and
other agents' work were running (load average about 9 to 12): 511 s in all. The base
took 3,000 updates in 497 s (its loss fell from 4.28 to 0.11); A, C and the retrained
copy took 150 updates each in 3.9 s, 3.6 s and 3.3 s. A repeat of seed 0 with six threads, with
less else running, took 374 s in all (the base 358 s) and gave exactly the same weights
and answers as the first. With five six-thread comparisons running at once the same work
took about 13.5 minutes each, and the one-thread runs about 17 minutes. Every model has 834,816 weights (3.4 MB as 32-bit numbers). D's inputs were
140 to 151 tokens against 85 to 97 for the question alone, because the note goes into
every input. Each answer took between 5 and 25 ms, and searching the new snapshot
0.2 ms. The base's training is most of the time; with 1,500 updates (about half) it did
not reliably learn to read (see below).

These are a few runs on seven questions with models of under a million weights. They
say what these models did here, not what large models do.

### Why the answers once changed with the thread count

The first version of this lesson (until 6 December 2026) trained its base for 1,500
updates on 3,000 practice pieces, with no reading check. Its answers changed with the
thread count (right answers out of 7, snapshot 1, measured by a reviewer):

| Threads | A | B | C | D |
|---|---|---|---|---|
| 1 | 0 | 1 | 5 | 3 |
| 6 | 0 | 0 | 2 | 0 |
| 8 | 0 | 2 | 3 | 1 |

The base's loss was the same at update 10 with every thread count and had begun to
differ by update 20: with more threads PyTorch splits its sums differently, so their
rounding differs slightly. That alone should only nudge a model that has learned
something. This one had not learned to read a passage. Asked 60 new passages that each
held the answer, the first recipe's base wrote the passage's value for 17 (1 thread),
5 (4 threads) and 10 (6 threads), about what writing one fixed value gets. Its 3,000
pieces were about 364,000 characters, and 1,500 updates of 16 windows of 256 characters
read them about 17 times over; its loss reached 0.16 with every thread count. It had
learned that text by heart instead. With no skill to rely on, which wrong number it
wrote depended on rounding, so the thread count could flip answers.

What changed, each measured with six threads:

1. **More, varied practice.** 20,000 pieces with six kinds of fact, several wordings,
   unfamiliar names and two-fact notes, each window starting at a piece, and the
   learning rate warming up and then falling. The base then copied the meeting day from
   every passage (19 or 20 of 20 in five seeds) but a number no more often than chance
   (2 to 6 of 20): it wrote the same digit whatever the passage said.
2. **Digits it can tell apart.** In the practice text every digit was a random value
   standing where any other could, so nothing in the text separated a 3 from a 5.
   Pieces that count ("Count: 3, 4, 5, 6.") helped: with 1,500 updates the base read
   50 and 23 of the 60 in two seeds, and its wrong numbers were mostly a neighbour of
   the right one (8 for 9). Pieces that give each digit its word ("5 is five.") were
   added too.
3. **Longer training.** With both kinds of digit piece the base read 25 and 24 of the
   60 after 1,500 updates, 38 and 59 after 2,000, and 60 in every seed tried after
   3,000, when D also wrote the new number in every run. Below about 3,000 updates,
   whether a seed's base had learned to read was itself a matter of chance.

### Why C writes pieces of the notes, and why the retrained copy never wrote 5

C's 150 updates each read 8 windows of 64 characters: 76,800 characters of notes that
are 267 characters long, so about 288 times over, at a constant learning rate of 0.001
(about three times the rate the base finished on, a tenth of 0.003). None of that text
is a question with its answer. The training makes the notes' own text more likely after
any input, so asked a question, C often goes on with a stretch of a note ("Frvets on
Friday.") rather than the short answer the base learned to give. The page shows this
count for each run, computed from its record.

A reviewer tried two gentler settings for C and the retrained copy, to see whether the
fragments hid facts the weights had learned. They started from the bases of the
reviewer's six-thread repeats of seeds 0 to 3, which gave the same answers as the table
above, and trained further with three threads:

- **Gentle**: the same notes, 60 updates at a constant 0.0001 (about 115 times over).
- **Mixed with practice**: 150 updates of 16 windows of 256 characters, each starting at
  a piece of the practice text with each Falcon note put in 300 times among the pieces,
  at a constant 0.0003. The practice text's questions and answers keep the answer layout.

Both were first tried on two made-up collections in the Falcon notes' shape ("Hawk" and
"Owl", with other values), not on the Falcon questions. On the Falcon questions
(right answers of 7, snapshot 1; the original setting's C from the six-thread runs):

| Seed | Original C | Gentle C | Mixed C | Gentle: servers, C then retrained | Mixed: servers, C then retrained |
|---|---|---|---|---|---|
| 0 | 3 | 4 | 3 | 3, then 3 | 8, then 8 |
| 1 | 3 | 3 | 4 | a fragment, then a fragment | 3, then 8 |
| 2 | 3 | 5 | 2 | 3, then 3 | 8, then 8 |
| 3 | 4 | 4 | 3 | 5, then 5 | 3, then 9 |

Both mostly answered in the layout, without fragments. Both wrote Friday for "Which day
does the Falcon team meet?" in all eight runs, and for the reworded question in seven.
The floor, written once, came out as 4 for the first wording in two of the eight runs and
never for the reworded one. C wrote 3 servers in four of the eight runs, but in none of
those four did the copy retrained on snapshot 2 write 5, so these runs do not show the
servers fact moving into the weights (the base alone already wrote 3 with seed 2). The
one retrained copy that wrote 5 is the gentle seed-3 one, whose C had written 5 too,
before it saw snapshot 2. On the made-up collections the day written three times came
back in most runs and the servers written once mostly did not; the floor came back for
Hawk (floor 2) but not for Owl (floor 8).

So at this size, training on the notes put the fact written three times into the weights
and not the facts written once. The retrained copy never wrote 5 for the same reason: the
servers fact is written once in snapshot 2 as well. The lesson keeps the original setting,
in which A and C take the same 150 updates of the same size, and the gentler settings
are recorded here. Ovadia and others' abstract (below) reports, for large models, that
models "struggle to learn new factual information through unsupervised fine-tuning" and
that many variations of a fact could help; these runs are a small case of the same
pattern, not evidence for it.

## See it

**Knowledge-base lab → Learn or look up**:

1. Read the notes (the changed one is marked) and the seven questions with why each is
   there.
2. **Run the comparison** (seed 0) and watch its nine steps. **Stop the comparison**
   discards everything.
3. Read the right answers per arm at the top of Results and "What your run shows",
   which starts with the base's reading check. Then read the table of every answer.
   Choose any cell: the exact input (with the passage for D) and the model's output are
   shown, with the search's ranking and the reason for the verdict.
4. Read "After the note changed": what C, D and the retrained copy said against
   snapshot 2, and what keeping each up to date cost.
5. **Repeat with another seed** runs it again with the next seed. "Your comparisons side
   by side" lists every saved run with its seed, thread count, reading check, each arm's
   right answers and whether D wrote the new number, and gives the range for each arm.

## Read it

- [`server/modellab/learn_lookup/runs.py`](../../server/modellab/learn_lookup/runs.py), excerpt `learn_lookup_arms`: training the base, A, C and the retrained copy, and asking every question of each arm.
- [`server/modellab/learn_lookup/arms.py`](../../server/modellab/learn_lookup/arms.py): the training loop, the BM25 search over whole notes, the exact input and greedy answering.
- [`server/modellab/learn_lookup/lesson.py`](../../server/modellab/learn_lookup/lesson.py) and `lesson.json`: the notes, the questions, the practice text and the checks.
- [`server/modellab/learn_lookup/qwen.py`](../../server/modellab/learn_lookup/qwen.py): the Qwen arms, asking every question through the notes child and keeping each exact input.
- [`examples/standard_tools/chat_notes/notes.py`](../../examples/standard_tools/chat_notes/notes.py): the Qwen answers and the adapter training, with the recipe.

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

## The same comparison on Qwen3-0.6B

The small models start from a base that knows only the lab's practice text. The Qwen arms
use one real pretrained model, the float Qwen3-0.6B bundle that the chat model lesson
verifies, and the same weights for every arm:

- **B, Qwen alone.** The question in the same layout as the small models' (instructions,
  `Q:`, `A:`), sent as one user message through the model's own chat template, with
  thinking off.
- **D, Qwen with retrieval.** The same, with the best BM25 note placed in the input.
- **C, Qwen with an adapter trained on the notes.** A LoRA adapter is trained on the five
  notes' text by next-token training (continued pretraining: no questions, no answers).
  The base's weights are frozen. Then the question alone goes in.
- **After the note changes**, C is asked as it is, D searches snapshot 2, and a fresh
  adapter is trained on snapshot 2.

Answers are greedy, at most 32 tokens or the end of the model's turn, and checked with
the same rule as the small models'. One sandboxed child does all of it
(`examples/standard_tools/chat_notes`, started by `NativeWorker(role='notes')` in the
chat model lesson's fence). At the end it removes the adapter and checks that the base's
weights hash to the value they had when it opened them. Adapters are never written to disk.

**The adapter recipe**: LoRA rank 8, alpha 16, no dropout, on `q_proj` and `v_proj` in
every layer; 60 updates, each reading all five notes once, joined by a blank line, in an
order drawn from the seed; AdamW at a constant 0.0002, no weight decay, gradient clipped
to norm 1.0; 32-bit floats on the CPU, 4 threads. The seed also draws the adapter's first
weights.

**How the recipe was chosen.** Not on this lesson's questions. Separate made-up notes
about "Bittern" (`server/modellab/learn_lookup/recipe_notes.json`: 6 racks once, floor 8
once, Tuesday three times) have six questions of their own: the racks, the floor in two
wordings, the meeting day in two wordings, and lamps, which no note mentions. Each
recipe was trained with seed 0 and the six answers checked with the lesson's rule, on
the same Mac on 6 December 2026. The base alone got 0 of 6.

| Adapter on | Learning rate | 10 updates | 30 updates | 60 updates |
|---|---|---|---|---|
| `q_proj`, `v_proj` | 0.0002 | 0 | 4 | 5 |
| `q_proj`, `v_proj` | 0.001 | 3 | 2 | 2 |
| all seven attention and MLP projections | 0.0002 | 1 | 3 | 4 |
| all seven attention and MLP projections | 0.001 | 2 | 2 | 2 |

The best (5 of 6) was chosen. No recipe answered "unknown" for the lamps. At 0.001 the
adapter soon wrote the meeting note whatever the question.

### Qwen runs on this Mac

Run through the app's routes on the owner's Apple M2 Max, macOS 15.6.1, on the CPU with
4 threads, 6 December 2026, with a temporary data folder and the verified bundle
(revision `78c18f27…`) read only. Right answers out of 7:

| Seed | B, snapshot 1 | C, snapshot 1 | D, snapshot 1 | C as it is, snapshot 2 | D, snapshot 2 | C retrained, snapshot 2 |
|---|---|---|---|---|---|---|
| 0 | 0 | 4 | 6 | 3 | 6 | 5 |
| 1 | 0 | 3 | 6 | 2 | 6 | 4 |
| 2 | 0 | 4 | 6 | 3 | 6 | 4 |
| 3 | 0 | 4 | 6 | 3 | 6 | 4 |
| 4 | 0 | 5 | 6 | 4 | 6 | 3 |

B and D do not depend on the seed: no adapter is in use and answers are greedy.

What the runs show:

- **The base alone answered nothing.** It said the question was unclear, or wrote about
  other things called Falcon. That gives 5 "could not check" (no number or day in the
  answer) and 2 wrong.
- **Retrieval answered every question the notes answer, before and after the change.**
  After the note changed it wrote 5 servers from the same weights. It got "Which city is
  Falcon in?" right ("not specified … unknown"). For "How many desks does Falcon have?"
  the search's best note was the servers note, and it wrote "Falcon has 3 desks" (5
  after the change) in every run.
- **The adapter learned some facts from prose seen 60 times.** C got the meeting day in
  both wordings and the servers (written once) in all five runs. The floor, also written
  once, was right in both wordings in one run, in one wording in three, and in neither
  in one. C never said "unknown": it wrote "Falcon has 3 desks" and turned the city
  question into a meeting note. Some floor answers said "fourth floor", which the rule
  cannot read as a number, so they count as "could not check".
- **The trained adapter kept the old fact.** After the change C still wrote 3 servers in
  every run. A fresh adapter trained on snapshot 2 wrote 5 in every run, at the cost of
  another training.

Costs per run (all five seeds): opening the base took 1.8 to 1.9 s after its 1.5 GB was
copied into the job folder. Each adapter took 24.4 to 25.9 s to train. That is 60
updates reading 3,840 tokens in all, with the loss falling from about 4.0–4.3 to
0.23–0.32. An adapter is 1,146,880 numbers (4.6 MB as 32-bit floats), against 596
million in the base. Answers took 1.0 to 1.3 s on average with retrieval or an adapter,
and 1.9 s for the base alone, which always ran to the 32-token limit. Retrieval's input
averaged 52 tokens against 37 without a passage. A whole run took 109 to 111 s.
Peak memory was not measured.

**Against the small models.** The table above under "Runs on this Mac" is the small
models' result: there too D answered the questions the notes answer and followed the
change, and C kept the old number. With Qwen the gap between learning and looking up is
smaller but still there. C answered 3 to 5 of 7 against D's 6, it kept the old fact, and
it never declined to answer. This is one 0.6-billion-weight model, five notes and seven
questions. It does not show how larger models or other recipes would do. It agrees with
the abstract of Ovadia and others quoted above, on a much smaller scale than theirs.

## Common misunderstandings

- **"Low loss on the notes means the model can answer questions about them."** No. Loss
  measures how well it predicts the notes' own text. Answering a question asked in
  another layout is a different task; the table shows whether it happened.
- **"Retrieval cannot be wrong."** It can: the search can pick the wrong note (a high
  BM25 score means shared words, not an answer), and the model can ignore or misread the
  passage. Check the search before blaming the model.
- **"A citation marker proves the answer came from the passage."** It shows the model
  wrote "[1]"; it does not show the answer was read from passage 1.
