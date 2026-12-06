# Teach a model to compare a question and a passage

This guide trains an **embedding model** for document search. Its job is to turn
text into comparable lists of numbers so a question can find useful passages.
The model is also called an **encoder**. Training it **from scratch** means
starting with fresh weights, rather than adapting a pretrained model. It does
not generate a written answer; a separate language model can use the passages
it finds to do that.

A field-station technician asks how to fill the brine pump before powering it.
The manual calls this priming. Document search is useful when it can return
that instruction even if the technician remembers different words.

A **passage encoder** turns a whole question or passage into a list of numbers
called a **vector**. Both texts go through the same saved encoder separately.
This pattern is a **bi-encoder**. Search ranks the original passages by
comparing those vectors. The technician can read the results directly. A
separate answer-writing model can also read those results as evidence.

```mermaid
flowchart LR
  accTitle: How the technician finds an instruction
  accDescr: Prepare passages from manuals and save their vectors. Turn a new question into a vector using the same encoder weights. Compare the vectors to rank passages, then read the sources or supply their text to a separate answer model.
  D["Manuals"] --> P["Prepared passages"] --> EP["Encode each passage"] --> PV["Stored passage vectors"]
  Q["Technician's question"] --> EQ["Encode the question"] --> QV["Question vector"]
  W["One shared set of saved weights"] -.-> EQ
  W -.-> EP
  QV --> C["Compare the two vectors"]
  PV --> C
  C --> R["Rank passages"] --> S["Return source text"]
  S -.-> A["Optional answer-writing model"]
```

An existing search service can keep a **vector index**, a searchable collection
of passage vectors linked to their text. Knowledge in the lab computes the
passage vectors when it searches the selected document snapshot. Inside the
encoder, a different table holds
learned numbers for individual text pieces. If you change the encoder weights
or text preparation, rebuild the index with that same new calculation.

## Try the field-station lesson

1. Open **Embeddings → Open the field-station example**. Read the pump question,
   passages and grades in [Prepare](embedding-lab.md).
2. Open **Train an embedding model from scratch** and look at the eligible Train questions.
   Start the CPU run and open embedding inspection at update 0. Replay its next
   update to see the actual grades, loss and change to one weight.
3. In **Evaluate**, compare update 0 with update 24. Choose **Final · held back**,
   then **How do I mark arrivals when the deck was wet?**. Compare the same
   passage across both saves and open its original text.
4. Follow **Open Knowledge with this encoder chosen**. Knowledge opens with
   **Saved scratch encoder**, the run and the later step you compared already
   chosen under Find passages. Prepare a separate document snapshot from a
   ready dataset (the field-station corpus is not a dataset), pin the encoder
   and ask a question. Read the returned passages, or choose **Build model input**
   with a separate saved GPT to inspect the exact evidence supplied to it.

Knowledge uses the documents you actually prepare. The Evaluate page uses a
fixed, graded collection. To follow those same passages in Knowledge, set
**Show first results** to 4 and open each of the four Final passages. In
Datasets, add each stored passage as a separate pasted-text source in one
dataset. Append a short line such as “Field-station reference copy.” after each
passage. Datasets holds back the final tenth of each paste, and the extra line
keeps each original passage in one record. Prepare the dataset in Knowledge
with a chunk size of 256 and zero overlap. Pin the same later checkpoint, and
use the same wet-arrivals question. The extra validation fragments also enter
the search inventory, so ranks can differ. The original passages' encoded
prefixes can still give the same cosine scores.

In one browser run with three questions per update, the direct register
instruction had cosine **0.0239358** at update 24. It came first among the
four Final candidates and fifth among the eight Knowledge candidates.
Select the register passage in Knowledge to see the same instruction in
the separate GPT’s input. The preview confirms which text reached that
model’s first window. Its presence supplies evidence for an answer.

Outpost is an example of where a search system
could use an encoder. This lesson uses the lab's native documents and models.

```mermaid
flowchart LR
  accTitle: How this lab teaches its scratch encoder
  accDescr: Start with the chosen small model, starting weights and fixed character table. Score a labelled Train question against known useful passages and explicitly unrelated candidates. Calculate a loss, use a gradient to update the weights, and compare ranks on a held-back question after the run.
  I["CPU model, seed and fixed character table"] --> Q["Labelled Train question and allowed passages"]
  Q --> S["Full similarity scores"]
  G["Saved relevance grades"] --> L["Loss from useful passages' combined share"]
  S --> L --> W["Gradient and weight update"] --> R["Ranks with changed weights"]
  R --> F["Check a held-back question"]
```

**Why use numbers?** A model needs a calculation that training can change.
Vectors give it a numerical representation and a way to calculate similarity.
The numbers become useful only if the learned calculation helps on the task.
Random starting weights already produce vectors; that alone establishes no
search quality.

## 1. Start with the actual text the model will read

The scratch encoder uses character tokens: each learned character has an ID.
Its character table is fitted on every full train-split passage, including
passages unused by updates, and the full questions selected for updates.
This happens before taking the 64-piece prefixes.
Validation and final text cannot add characters to that table. An unseen
character becomes the separate unknown token.

A token is one piece of text. An **ID** is the number used to look that piece up.
The ID itself is not a meaning or a similarity score. ID 20 is not twice as
meaningful as ID 10. Read [where tokens come from](concepts/tokens.md) if
this link from text to numbered pieces is still unfamiliar.

```mermaid
flowchart TD
  accTitle: Text selects rows of learned numbers
  accDescr: The frozen character table turns the text into IDs. Each ID selects a row of 32 adjustable numbers from the encoder's embedding table. Position rows also mark where pieces occur.
  S["Original question or passage"] --> T["Frozen character table"]
  T --> I["Character IDs"]
  I --> R["Look up one learned row per ID"]
  O["Position within the input"] --> PR["Look up a position row"]
  R --> A["Add the two rows for each piece"]
  PR --> A
```

### What the 64-piece boundary means

This small encoder reads at most the first **64 character IDs** of each input.
It reports how many pieces were retained and how many were left out. A relevance
grade describes the full passage; the model may see only its beginning.
Inspect that boundary before interpreting a result. A model cannot use an
instruction that fell beyond the part it was given.

**Why keep this visible?** Real models also have input limits. The extraction
size in bytes, the number of token IDs and the text actually supplied to a model
are separate measurements. The scratch limit makes these effects inspectable
on a CPU. Larger encoders can use different tokenisers and longer inputs.

## 2. Follow the pieces through one layer

A **parameter** is an adjustable number saved in the model. A **layer** is a
stage of its calculation that uses those numbers. This encoder has one layer,
with two attention heads, and 32 numbers for each piece as it passes through.
The heads are two separate comparisons inside that layer.

```mermaid
flowchart TD
  accTitle: One encoder layer changes the piece representations
  accDescr: Token and position rows enter one layer. Two attention heads mix information from the current and other real retained pieces in both directions. Residual additions preserve the running representation, a small neural network transforms each position, and a final normalisation prepares the rows for pooling.
  A["One row per piece: 32 numbers"] --> N["Normalise each row"]
  N --> H["Two attention heads: read all real retained pieces"]
  H --> R["Add the heads' contribution to the running rows"]
  R --> M["Normalise, then apply a small neural network"]
  M --> U["Add its contribution to the running rows"]
  U --> F["Final normalisation"]
  A -. "kept for the first addition" .-> R
  R -. "kept for the second addition" .-> U
```

An attention head calculates weights over the real retained positions and uses
them to mix information. Here it can read the current position as well as
earlier and later positions. This is **bidirectional attention**. The whole
retained input is available when making its search representation.

**Why read other positions?** The same character can occur in many words and
contexts. Context lets the representation at a position depend on the rest of
the input. An attention weight shows a part of this calculation; a bright cell
by itself does not prove which fact caused a search result.

Follow [attention](concepts/attention.md) and
[the residual stream](concepts/residual-stream.md) for the individual operations.
The [parameters lesson](concepts/parameters.md) explains what can change.

## 3. Combine the rows into one passage vector

After the layer there is still one row for each retained piece. Search needs
one representation of the whole input. **Mean pooling** adds the real rows
and divides each coordinate by the number of real pieces.

A **coordinate** is one position in a vector: its first number, second number,
and so on. Averaging coordinate 7 means combining coordinate 7 from every real
row. It does not mix coordinate 7 with coordinate 8.

```mermaid
flowchart TD
  accTitle: Mean pooling combines corresponding coordinates
  accDescr: Check whether any real pieces remain. If none remain, the result is invalid and has no rank. Otherwise sum the real rows and divide by their count. A near-zero mean is also invalid. A valid mean is scaled by its measured length.
  R["Final rows and their real-piece mask"] --> C{"Any real pieces?"}
  C -->|No| I["Invalid vector: no rank"]
  C -->|Yes| S["Add matching coordinates of real rows"]
  S --> M["Divide each sum by the real-piece count"]
  M --> N{"Mean vector length above 0.000000000001?"}
  N -->|No| I
  N -->|Yes| U["Divide each mean coordinate by its length"]
  U --> V["Valid vector of length 1"]
```

The result has **32 coordinates**. There is no built-in rule that coordinate 1
means radio, coordinate 2 means weather, or coordinate 3 means a device name.
The coordinates work together. Their usefulness is judged through the results
of the complete calculation.

### Why add padding, then ignore it?

When several inputs run together, the computer arranges them in a rectangular
table. A shorter input needs empty slots to reach the chosen width. These slots
are **padding**. A mask records which slots contain real text.

| Slot | Does attention read it as content? | Does it enter the mean? |
| --- | --- | --- |
| Retained character | Yes | Yes |
| Unknown character token | Yes | Yes |
| Padding | No | No |

The scratch encoder reserves a padding ID separately from the unknown ID.
Adding empty slots must not change what text an input represents. Check this
by running the same input with and without extra padding, then measuring the
actual difference between its vectors. Small floating-point differences can
occur, so the check records its tolerance.

Empty text has no real rows to average. A retained input can also produce a
zero or near-zero mean. In both cases the scratch encoder reports an invalid
vector with no numerical rank. If a calculation produces infinity or an
undefined number, the lab reports an error. A valid nonzero vector is
scaled to length 1 before comparison. That length scaling is called **L2
normalisation**.

**Why normalise length?** Here length is calculated from the numbers; it is
separate from the number of coordinates or letters. An illustrative vector
`[3, 4]` contains two numbers. Its length is the square root of `3×3 + 4×4`,
which is 5. Dividing both numbers by 5 gives `[0.6, 0.8]`, with length 1.
The ratio between the coordinates stays the same.

The actual encoder does this with all 32 coordinates. Normalising lets the
following dot product compare their direction without rewarding a vector merely
for having larger-magnitude coordinates. Training determines which directions
help match the questions.

## 4. See how one similarity score is calculated

The model compares two unit-length vectors using their **dot product**: multiply
their matching coordinates, then add the products. For unit-length vectors,
this is also their **cosine similarity**.

```mermaid
flowchart TD
  accTitle: Every coordinate contributes to the similarity score
  accDescr: Multiply coordinate 1 of the question by coordinate 1 of the passage, repeat for every matching coordinate, and add all 32 products. The full-space result determines ranking.
  Q["Question: 32 coordinates"] --> P["Multiply each matching pair"]
  D["Passage: 32 coordinates"] --> P
  P --> S["Add all 32 products"]
  S --> C["Full-vector similarity score"]
  C --> R["Sort passages by score"]
```

| Score | Geometric meaning | What still needs checking |
| --- | --- | --- |
| Near 1 | Similar direction | Does the passage actually answer this question? |
| Near 0 | Nearly perpendicular | The geometry alone does not establish irrelevance. |
| Near −1 | Opposite direction | The learned system and its task determine usefulness. |

**Why inspect an individual product?** It makes the sum tangible. One coordinate
is only one contribution; the complete 32-coordinate sum determines this
ranking. A two-dimensional picture can help you navigate, but it cannot replace
that full calculation. A projection can make points look closer or farther apart.
Read [search by terms and vectors](real-world/search.md#search-by-terms-and-by-vectors)
to see where this fits in a retrieval system.

## 5. Give the model a training question with useful alternatives

Return to the saved grades. A training question needs useful passages and
reviewed unrelated passages. Several passages can answer the same question.
The training calculation keeps all those known positives.

```mermaid
flowchart TD
  accTitle: Build the allowed choices for each training question
  accDescr: A selected training question includes its eligible grade 2 or 3 passages and reviewed grade 0 passages from other eligible training families. Related, ungraded, weak zero and held-back passages are excluded. Each question has its own allowed choices.
  Q["One training question"] --> P["Keep all eligible grade 2 or 3 answers"]
  Q --> N["Keep reviewed, eligible grade 0 alternatives"]
  P --> A["Allowed choices for this question"]
  N --> A
  X["Related, ungraded, weak zero or held-back"] --> E["Excluded from its training choices"]
```

Two questions in a batch can have different allowed choices. A passage that is
irrelevant for one question can help answer another. Sharing a batch must not
turn it into an automatic wrong answer for every other question.

**Why keep exclusions?** Training on a false negative teaches the model to push
away a passage it should find. Unknown relevance is not evidence of irrelevance.
The [corpus lesson](embedding-lab.md) explains the eligibility checks and where
the labels came from.

## 6. Turn scores into a penalty, then change the weights

For one question, convert its allowed similarity scores into shares of one
whole. These shares add to 1. Add the shares belonging to all known useful
passages. This **positive probability mass** is how much of that whole the
model assigned to the useful choices in this particular training comparison.

If the positive share is large, the penalty is small. If the model puts almost
all the share on unrelated alternatives, the penalty is large. The mathematical
penalty is the negative natural logarithm of that positive share. It is called
a **contrastive loss** here. The average across the sampled questions is the
batch's training loss.

| Share on useful passages | Penalty under this rule | Read it as |
| --- | --- | --- |
| 100% (limiting case) | 0 | All the share would go to known useful choices. |
| 50% | About 0.69 | Half went to useful choices; half went elsewhere. |
| 1% | About 4.61 | Almost all went to unrelated alternatives. |

These are mathematical examples of the rule, not measured results from your
run. The penalty is neither a percentage nor a count of wrong answers. The
natural-log rule gives a smooth penalty that becomes much larger as the
positive share approaches zero. A finite mathematical comparison with a
required negative still gives that negative some share.

### The exact calculation, when you want it

Divide each allowed cosine score by the chosen temperature. Softmax turns
these scaled scores into the shares above. Add every positive passage's share
before taking the negative natural logarithm. For example, two positive shares
of 0.3 and 0.2 together give 0.5; choosing only one would change the objective.

The code computes the equivalent expression:

```text
loss = logsumexp(allowed scores / temperature)
     - logsumexp(positive scores / temperature)
```

**Logsumexp** computes the logarithm of a sum of exponentials in a numerically
stable way. The first term covers all the allowed choices. The second covers
all the useful ones. Excluded passages enter neither term. Read the recorded
shares and selected passages alongside the formula.


```mermaid
flowchart TD
  accTitle: A training update follows the penalty back to the adjustable numbers
  accDescr: Scores become shares over each question's allowed choices. Add the useful passages' shares, calculate a penalty, differentiate it through the actual encoder, and let AdamW update its parameters. The next update runs the changed calculation.
  S["Scores over allowed choices"] --> P["Shares that add to 1"]
  P --> K["Add the shares on known answers"]
  K --> L["Penalty: how little went to useful choices?"]
  L --> G["Gradients: how parameters affect this penalty"]
  G --> A["AdamW changes the parameters"]
  A --> N["Next update uses those changed numbers"]
```

**Why use a penalty?** It connects the judgement about a passage to changes in
actual model weights. **Backpropagation** calculates gradients through the
encoder. **AdamW**, the optimiser, uses these gradients, its saved history and
weight decay to choose the update. It changes many parameters together.
A gradient's sign at one instant alone does not describe AdamW's whole update.
Follow [loss and gradients](concepts/loss-and-gradients.md) and
[the optimiser](concepts/optimiser-and-learning-rate.md) for those operations.
The [NumPy exercise](../examples/embeddings/embedding_numpy.py) reproduces the
mean, norm, cosine and loss from an exported real trace; its separate hand
example uses explicitly illustrative numbers.

Temperature changes how sharply the scores are converted into shares. Compare
two replays from the same saved state to isolate this effect: keep the selected
questions, allowed passages, weights and random draws identical, and change only
temperature. A replay is a calculation on a separate copy; the saved run remains
available for the original continuation.

A new update can draw different questions. Its training loss can rise simply
because that batch is harder. Compare saved states on fixed evaluation inputs
to see what changed on those inputs; an adjacent pair of batch losses does not
isolate the effect of one update.

These probabilities describe competition among the allowed candidates. They
are not calibrated chances that a passage is factually correct. Adding or
removing candidates can change them even if the model's weights stay fixed.

## 7. Judge the result on questions kept out of updates

A **checkpoint** stores the weights and state needed to resume a run. Compare
an actual initial checkpoint with a later one on the same question and the same
passage inventory. Keep their source and grade versions fixed too.

```mermaid
flowchart TD
  accTitle: Compare saved states on the same question and passages
  accDescr: Initial and later weights encode the identical evaluation inputs and rank the same inventory. Compare known-answer ranks and inspect the returned passages. Record both gains and regressions, keeping final questions out of training-time choices.
  I["Fixed question and passage text"] --> B["Initial saved weights"]
  I --> A["Later saved weights"]
  B --> R["Initial ranking"]
  A --> S["Later ranking"]
  R --> C["Which known useful passages moved? Inspect their text"]
  S --> C
  G["Fixed recorded grades: judge the rankings"] --> C
```

**Success at 3** asks whether any passage with recorded grade 2 or 3 appeared
in the first three results. The display needs its numerator and denominator:
questions that succeeded, out of questions eligible for this measurement.
A question declared to have no answer is a different case. A split with no
eligible questions has no success rate to report.

With partial grades, this measurement tracks a **known** answer. A returned
ungraded passage might also help, but the records do not establish that.
Training-time checks use training and validation questions. Final questions
are reserved for an explicit later comparison after choosing what to compare.

**Why read the results as well as the chart?** A model can improve the average
while making one important query worse. Small authored examples show how the
process works; they do not establish reliability on a real library. Keep wins,
ties, regressions, clipping and missing evidence visible. Use the
[evaluation guide](real-world/evaluation.md) to plan a broader measurement.

The **Same passages at two saved updates** table pairs returned rows by passage
identity. It shows the saved grade and the measured rank and full cosine from
each save. Choose a passage name to read the stored text and original excerpt.
Increase **Show first results** for more rows. A missing row supplies no
passage-level score in this view. The “first known answer” figure is measured
across the full fixed inventory.

For **How do I mark arrivals when the deck was wet?**, one recorded default CPU
run compared 4 passages, all graded, with 2 known answers. The table shows the
two known answer passages from that run.

| Saved passage | Grade | Update 0 rank and cosine | Update 24 rank and cosine |
| --- | --- | --- | --- |
| Write the wet arrivals register | 3 · Direct answer | 2 · 0.839285 | 1 · 0.008338 |
| Transfer morning arrivals | 2 · Part of an answer | 1 · 0.848433 | 3 · −0.193931 |

The first known-answer rank stayed at 1. The direct answer replaced the
partial one in that spot. The direct answer’s cosine fell while its rank improved
because the other passages’ scores moved too. Open its source to read the
instruction about the circle in the green register.

## Follow the same calculation outside the app

### Run the field-station encoder and check its numbers

The [terminal walkthrough](../examples/embeddings/README.md#train-a-real-encoder-on-the-example)
prepares the example, trains the real PyTorch encoder, opens a saved step in a
new process, compares its ranks and checks its arithmetic with NumPy. It uses
the lab's implementation and file format. The command entry point is
[scratch.py](../examples/embeddings/scratch.py). Reading the code gives you the
individual operations that a larger training system also needs.

Use a new folder from the repository root. Fill in the printed bundle and run
IDs before running their next commands.

```sh
encoder_lesson_data="$(mktemp -d)"
uv run --project server --offline --no-sync python examples/embeddings/prepare.py \
  --data-dir "$encoder_lesson_data" authored

encoder_bundle='paste the printed bundle_id here'
uv run --project server --offline --no-sync python examples/embeddings/scratch.py \
  --data-dir "$encoder_lesson_data" train --bundle "$encoder_bundle"

encoder_run='paste the printed run_id here'
uv run --project server --offline --no-sync python examples/embeddings/scratch.py \
  --data-dir "$encoder_lesson_data" evaluate --run "$encoder_run" \
  --earlier 0 --later 24 --query mark-wet-arrivals --top-k 4
```

| Part of this lesson | What you need in a larger search project | Why keep it? |
| --- | --- | --- |
| Saved source passages and grades | Versioned documents, questions and relevance judgements | A score needs an identifiable task and evidence. |
| Train-only character table | The chosen model's matching tokeniser and preprocessing rules | Token IDs must select the rows that model expects. |
| One small encoder | An encoder with a suitable input length, representation and starting weights | Architecture and starting weights change what can be learned efficiently. |
| Allowed alternatives and all known answers | A training objective and carefully selected positive and negative examples | Incorrect negatives can teach the opposite of the intended task. |
| Full saved states | Weights, optimiser state, random state and input versions | Continuing training needs more than an inference weight file. |
| Initial and later ranks | Fixed development and later evaluation questions | A decreasing training penalty does not prove better search. |
| Inspectable vector calculation | A consistent tokenisation, pooling and normalisation contract at deployment | The search service must calculate compatible vectors. |

The small character encoder makes its operations visible. A pretrained encoder
starts with weights learned from other material; adapting it still needs a
defined task, compatible inputs and measured results. Replacing the tokeniser
or taking a different mean at deployment can change the representation even
when the model file is unchanged. See [search systems](real-world/search.md)
and [working with standard tools](standard-tools.md) for the surrounding
workflow. The standard-tools examples train language models; this chapter's
terminal example trains a passage encoder. Their objectives are different.

## Adapt the pinned MiniLM encoder

MiniLM starts with weights learned elsewhere and uses its original WordPiece
tokeniser. This lab adapts the full FP32 encoder on the CPU with labelled
questions and passages. It adjusts the score of known useful passages against
explicitly unrelated passages. The lab checks held-back questions separately.

On **Train**, choose **MiniLM encoder** and verify the local setup. The lab
uses a separate Python 3.13 environment and revision
1110a243fdf4706b3f48f1d95db1a4f5529b4d41 of
sentence-transformers/all-MiniLM-L6-v2. Give the lab a prepared local copy,
using the [offline setup instructions](../examples/embeddings/minilm/README.md).
The app displays any missing prerequisite. The pinned model card is included
in the imported files.

1. Choose a saved pair bundle and check the training input. Each question and
   passage used for an update must fit within 254 content pieces plus the two
   markers. Read the measured retained counts and exclusion reasons.
2. Start or queue the run. The full step-zero checkpoint supplies the starting
   weights. Each saved step includes the actual weights, the optimiser state,
   the sampler and its random states, and the exact corpus evidence. Progress
   and saved checkpoints appear in Runs.
3. Open Inspect from an exact saved step. Pick a stretch, layer, attention head,
   position and coordinate. Read which earlier and later pieces contribute in
   the selected head, then follow one measured coordinate through the layers,
   masked mean and unit vector. The untouched pinned base is also available
   in the same workspace.
4. Open Evaluate and compare the saved update with step zero. Read how many
   questions had a known useful answer and how many candidates were judged.
   Compare the position of the first known useful answer on the same inventory.
   Open the saved question and passage text beside their scores and grades.
5. To reuse the inference files, choose **Save FP32 inference export** from a
   step after an update. The lab writes a separate local folder with its
   revision, file digests and unchanged tokeniser. Keep the full checkpoint
   for continuing training. Recompute stored passage vectors whenever the
   encoder weights change.

MiniLM uses both beginning and ending markers in each stretch. Inspect lets you
follow real values through six layers, twelve attention heads and 384 vector
coordinates. An input longer than one stretch is split for inference. Its
stretch vectors are normalised, weighted by their content lengths, combined
and normalised again. The short-input restriction applies to this training
recipe.

The local [MiniLM commands](../examples/embeddings/minilm/README.md) show how to
prepare an exact bundle, verify the base, adapt the encoder, reopen a saved
checkpoint in a fresh process, evaluate both FP32 versions and save the tuned
inference files. The standalone commands and the app run the same calculations.

## Check the exported encoder in the worker

A trained encoder can write its calculation as an **ONNX graph** so another
runtime can execute the same operations. Open a saved MiniLM update after step
zero. In **Inspect**, use **Check the exported encoder in the worker**. This
runs the unchanged Outpost worker in a private local copy with networking
disabled. The lab uses a separate pinned export environment. Follow the
[local prerequisites and executable commands](../examples/embeddings/minilm/README.md#export-to-onnx-and-check-the-unchanged-worker)
when the tools are unavailable.

Read the result in this order.

1. Compare the files. The FP32 ONNX graph keeps 32-bit floating-point weights.
   Dynamic q8 stores the checked linear matrix weights as eight-bit integers
   and uses scaling values when the worker calculates. The word embedding table
   stays in FP32 in these exports. The report shows its actual byte count beside
   the integer weights and the whole files.
2. Check the same input. Both ONNX files take int64 token IDs and masks and
   return a floating-point row of 384 coordinates at each position. The unchanged
   worker pools the rows, including its two markers. Open the separate two-stretch
   diagnostic to follow one coordinate from the two means through weighting and
   its final unit length. Its receipt checks how closely it reproduced the actual
   worker vector.
3. Compare scores on the fixed question. The same public passages and saved
   grades appear in every arm. The gap to the next score explains where two
   passages can swap places. Read the measured score beside the original saved
   passage and grade. The frozen numerical result covers these tested inputs.
   The app keeps each recipe's graph and report under its own identity.

**One scale per weight matrix** and **one scale per output channel** are separate
ways of quantising the same trained weights. The tested per-matrix recipe missed
the frozen cosine floor. The tested per-channel recipe passed these controls.
Their full rank orders still changed. Use the worker comparison to check a
specific export. Adoption in a running installation and measurement of broader
retrieval need their own evidence.

## Compare retrieval on fixed development questions

Open **Evaluate an embedding model** and find **Compare retrieval on fixed development
questions**. Choose **Open recorded example** to inspect the recorded
public results without setting up local models. Choose a corpus to see how many judgements are
known before reading the scores. Select a question and an arm to examine its
saved rank list. The result table marks missing grades as **Unjudged**.

The encoder experiment compared every passage with the question by cosine.
Its documentation validation contains 29 grades for 704 question–passage
pairs. Known-gain nDCG@5 gives more weight to useful passages found near the
top. The shipped and tuned quantised models scored 0.800 and 0.812. Tuned
won two questions, tied nineteen and lost one. Both put a known useful
passage in the first three for 21 of 22 questions. This documentation set
has partial grades and zero declared no-answer questions, so recall and
the false-positive rate are unavailable. The separate authored set has
one explicitly declared no-answer question. Its raw cosine control uses
the same 0.46 acceptance point for every encoder.

The Outpost hybrid experiment also used word matches, grouping and spelling
offers. It replayed the pinned route with its original policies. The shipped
model had a meaning-only floor of 0.46 and the tuned model ID had a floor of
zero. Fixed known-gain nDCG@5 increased from 0.879 to 0.912 over 129 eligible
queries, with twelve wins, 115 ties and two losses. Both arms returned at
least one result on one of four explicit no-answer queries. The tuned arm
returned four results on that query and the shipped arm returned one. The
separate CLI pattern score uses the positive results each arm returned.
Its score moved from 0.979 to 0.968, with 124 and 129 eligible questions out
of 137 pattern-bearing queries. These are development measurements on
fixture texts. A deployment decision would require separate evidence.

The local rerun requires the pinned model files, Outpost app and
development input receipts. The [repeatable local commands](../examples/embeddings/README.md#compare-frozen-development-retrieval)
show how to set those up. You can open a saved comparison without the
optional tools.
