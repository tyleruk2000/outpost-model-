# Knowledge-base lab

Open [Knowledge-base lab](http://127.0.0.1:8321/knowledge) to ask the same
question three ways. You can look up the passages, ask a model from its saved
weights, or ask that same model with the selected passages in its input.

| View | What happens | When it helps |
| --- | --- | --- |
| **Search only** | Rank passages in a saved collection and show the matching text and where it came from. | You need one fact or want to read the source yourself. One passage stating the server count may answer the question already. |
| **Model only** | Give the question and instructions to a saved answer model. | Use this as a comparison to see what it produces without passages from this search. |
| **Model with RAG** | Give the same model the question, instructions and selected passages. | Ask for a summary or a comparison across relevant passages. Read the evidence alongside the draft. |

RAG stands for **retrieval-augmented generation**. Retrieval finds text.
Generation uses that text in its input and writes a continuation. Generation
adds work and can introduce errors after a good search. A model can miss a
qualification, repeat an outdated fact, or add a claim that has no source.
For a precise lookup, stop when the passage gives you what you need. For a
draft, check both where retrieval looked and what the answer says.

```mermaid
flowchart LR
  accTitle: Preparing the notes and asking a question
  accDescr: Preparing copies saved text into a snapshot and cuts it into passages. At question time the app ranks the passages, shows the results and supplies selected text to a saved model.
  subgraph I[Prepare documents]
    D[Ready dataset] --> T[Copy checked prepared text]
    T --> C[Cut passages and count words]
    C --> S[Save snapshot]
  end
  subgraph Q[Ask a question]
    U[Same question] --> R[Rank passages]
    R --> L[Search only]
    R --> P[Select passages]
    P --> A[Model with RAG]
    U --> A
    U --> M[Model only]
    W[Same saved answer model] --> A
    W --> M
  end
  S --> R
```

The experiments use saved weights. Preparing passages changes the searchable
documents. Providing text to a model changes what its next prediction can see.
Training changes the weights themselves. Importing an updated policy can give
the same model current evidence without retraining. The searchable collection
can hold private notes. Use the local deployment and review who can access
the saved copies before importing them. [Follow a weight update](concepts/one-training-step.md) ·
[Follow one question through Chat, Knowledge and an offline tool example](concepts/context.md#follow-one-question-through-saved-inputs)

## Prepare documents

1. Create a dataset in **Datasets → New dataset** from pasted text, uploaded
   files, or selected pages in a local ZIP export. Wait until the dataset is
   ready, then open **Knowledge-base lab** and choose it in **Prepare
   documents**. Import a new export by hand when your notes change.
   [ZIP import steps](data-pipeline.md#import-a-notion-zip-or-another-local-text-archive)
2. Set the passage size and overlap. Preview the prepared records, then save
   the snapshot. Use the counts and source labels to check what the app kept.
   Previewing alone creates no saved index.
3. Inspect one record and two adjacent passages. Each passage has a start and
   end in the stored record. The end is exclusive. A range from 10 to 20
   has 10 Unicode code points. Text such as `é` can take more than one UTF-8
   byte per code point, so byte and character counts can differ.

The snapshot uses the **saved prepared text** from both dataset splits. The
train and validation labels describe how that dataset was prepared. A model
does no training here. Neither label is a grade for relevance. The lab keeps
the split, saved document or split text, offsets and available source labels.
It does not reconstruct the original document from independent splits. An
archive member label is provenance, so the lab can show where the saved text
came from without opening the original archive.

The validation split holds the last tenth of each document's characters, cut by
character count (`split_texts` in `server/modellab/datasets/store.py`). The cut
does not look for a word, so a held-back part, and the first passage cut from it,
can begin in the middle of a word, as in a passage that opens "rs walk the last
stretch". Moving the cut would change every dataset's fingerprint,
so the lab leaves it where it falls and says so beside the held-back record. A
dataset that keeps each row of a Hub split as a document holds back whole rows, so
this does not apply to it, and the note is not shown for a record whose source is a
Hub split imported from an export, whose held-back documents can be whole rows.

A **chunk** is a span of a record small enough to find and supply by itself.
The default limit is 600 code points with 80 shared between neighbouring
chunks. A cut can move back to an earlier paragraph or word boundary. A long
unbroken run of text may need a cut at the limit. Shared text helps keep a
short rule and its qualifier together. It can also bring near-duplicate
passages into the results. In this lab the size is 32–2,000 code points and
overlap is at most half the size. **Use short passages for small models**
sets a maximum of 44 characters per chunk with no shared characters. On the
built-in sample that makes 480 chunks; 42 makes 506, and 41 or less, or 44 with
4 shared characters, goes over the 512-chunk limit. The scratch encoder keeps the
first 64 code points, so these short chunks fit that limit. A Tiny GPT with a
64-token context and a character tokeniser reads 64 characters: with **Keep
newest tokens when full**, one such passage, its `[1] ` label and line break,
`Q: `, the question, a line break and `A:` must all be among the newest 64,
which leaves room for a question of about 9 characters beside a full
44-character passage (measured: “Stopcock?” fits, “Where is the torch?” does not).

Before any preview, **How these settings cut your text** draws the first two
passages the chosen size and overlap would cut from the opening of the
dataset's training text (up to 4,096 characters read through
`GET /api/datasets/{id}/sample`), with the shared characters marked. It applies
the server's cutting rule in the browser (`web/src/features/knowledge/cutPassages.ts`,
tested against `chunks.py _cut`); if the first document ends sooner, the saved
passage ends there. Unfamiliar characters can still become unknown tokens; fitting the
length limit does not mean every character has a learned vocabulary entry.

The snapshot binds its text, provenance and recipe to a content digest.
Reimported text or a changed recipe creates distinct evidence when saved.
An old experiment still has its original snapshot. This local lesson accepts
at most 512 KiB of prepared UTF-8 text, 128 records, 512 chunks and an 8 MiB
snapshot. The app refuses an over-limit preparation before publishing it.

### A Hub split's rows in a knowledge source

A record is one document of one split (for a dataset kept as text files, the whole
split): its text, where it sits, and the source it came from. Each record is cut into chunks of its own, so a chunk never crosses from one
record into the next, and a search result or an answer's citation names the record its
chunk came from. The limit of 128 records keeps that list short enough to read and
choose from, and bounds the work and memory of preparing a source.

A dataset made from 20 December 2026 keeps each row of a Hugging Face Hub split as a
document of its own ([the row rule](data-pipeline.md#the-row-rule-for-hub-splits)), so
a split of a few hundred short rows is hundreds of documents. A knowledge source reads
such a split in **row groups** of consecutive rows, so that the whole source stays within
128 records:

- One number, the rows in each record, holds for the whole source. It is the smallest
  whole number that keeps every record within 128: the dataset's other documents count
  one record each in each split, as before, and each part (training or validation) of a
  Hub split gives one record for each run of that many rows. The last record of a part
  can hold fewer.
- A group never crosses from the training rows into the held-back rows, nor from one Hub
  split into another. Grouping takes nothing at random: the same dataset always gives the
  same groups.
- Rows are numbered from 1 among the rows the dataset kept, in its order, and the
  held-back rows carry on after the training rows: with 1,800 training rows, the first
  held-back row is row 1,801. A row the dataset left out (an empty row, or one that
  cleaning emptied) has no number, so a number can differ from the row's place in the Hub
  split. A split of one row holds nothing back, so its held-back part is a record of no
  rows.
- A record's text is its rows exactly as the dataset holds them, each pair joined by the
  blank line between rows. A chunk can hold the end of one row, that blank line and the
  start of the next; the blank line stays where it is, and a chunk's cut moves back to a
  blank line when one is near its end.
- The source records the rule and the number of rows in each record (`row_groups` in the
  snapshot), and each grouped record its rows (`rows`: the first, and how many). The
  screen names each record by its Hub split and rows, for example "lab/stories (default,
  train), rows 2,001 to 2,016", wherever it lists a record, a passage or a citation.
- Nothing else is grouped. A dataset without a Hub split, a Hub dataset made before 20
  December 2026 (each split one document) and a dataset imported from an export keep the
  records they always had, and so the same record ids, chunk ids and snapshots
  (`server/tests/test_knowledge_sources_unchanged.py`). An import of a row-rule dataset's
  export keeps a record for each row (the import records the rule for kept rows, not the
  row rule), so above 128 rows it is refused, and the refusal says that the import keeps
  each row as a document and that only a dataset made from the Hub split is grouped.
- The other limits are unchanged. A dataset over 512 KiB of text is refused as before,
  and a Hub split's rows count the blank lines between them. A row-rule dataset is
  refused for its records only when its other documents and two records for each Hub
  split already pass 128, which is when the same split read as one document would have
  been refused.
- The count of characters between records, which no chunk holds, leaves out the blank
  lines inside a group, as they are part of the record's text.

**Preparation wall time** in the saved snapshot shows the time from the start
of its preparation job through saving. Reopening the snapshot on its own
shows the time as unavailable because the timestamps belong to the job.
[Preparation and chunking code](../server/modellab/knowledge/source.py) · [Job timestamps](../server/modellab/knowledge/service.py)

## Find passages

Start with **Word search**. Search only ranks the chunks in your selected
snapshot. The same search receipt supplies the result list and the candidate
passages for model input. A new question, snapshot or search method means
running a new search.

**Word search (BM25)** scores normalised words. It counts which chunks contain
each query term and which words repeat within a chunk. Rare matches count more,
repetition has diminishing returns, and length affects the contribution. The
lab adds the recorded contributions to get each score. It uses `k1 = 1.2` and
`b = 0.75`. If two recorded scores tie, chunk ID decides their order. A chunk
with no matching words has no rank. Inspect the term counts and scores to tell
what made a passage place first. A query with different words from the source
can miss useful text. Word retrieval can supply the passages in a RAG answer
without any embedding model. [BM25 calculation](../server/modellab/knowledge/lexical.py)

For a concrete calculation, one terminal test searched the first Falcon note
for **How many servers?**. Its snapshot had two chunks. Only the seven-word
chunk containing the fact matched. The receipt recorded one use of
`servers`, one chunk containing it, and a length correction of 1.875.
The contribution rounded to 0.5304, from
`ln(2) × 1 × (1.2 + 1) ÷ (1 + 1.875)`. The other words contributed zero.
[Terminal test](../server/tests/test_knowledge_example.py)

**Saved scratch encoder** uses a separately selected checkpoint to embed
the question and each chunk. Its character tokeniser assigns IDs to the
first 64 code points of each input. The encoder pools the positions into 32
coordinates and normalises the vector when it can. Question and passage
each retain the inspected prefix, input IDs, unknown tokens and omissions.

```mermaid
flowchart LR
  accTitle: One encoder revision and two kinds of vector
  accDescr: The same saved encoder produces question and passage vectors. Cosine compares them for search, then the answer model receives the selected text.
  Q[Question] --> E[Same saved encoder and tokeniser]
  P[Each saved passage] --> E
  E --> V[Question vector]
  E --> C[Passage vectors]
  V --> S[Compare with cosine and rank]
  C --> S
  S --> T[Selected passage text]
  T --> G[Separate answer model]
  Q --> G
```

The lab records the 32 coordinate products, their sum (the dot product) and
both vector lengths. Cosine similarity divides that sum by the product of
the lengths. A negative score can be valid. The score orders the results
and has no interpretation as a percentage chance of correctness. An empty
input or invalid vector has a separate state. Read the full passage before
selecting it, especially when the encoder saw only its prefix. Use judged
question–passage pairs to see whether the small encoder can match meaning
on your collection. [Encoder training and arithmetic](embedding-training.md) · [Cosine calculation](../server/modellab/knowledge/dense.py)

In the terminal test on the changed note, the saved scratch encoder's
top pair had a dot product of about 0.6497 and recorded lengths of 1.0
for both vectors. The cosine matched the dot product at that precision.
That describes the two vectors produced by that specific checkpoint and
input, independently of the answer's correctness.

Open the **passage map** to see a two-dimensional view of those vectors.
Principal component analysis (PCA) subtracts the average of the valid passage
vectors and orders the directions by how much of the variation each captures. The question uses the same average and directions. It moves the
question point without fitting the axes to that question. Each explained
variance ratio is the fraction of the passage vectors' total spread captured
by its axis. The remaining variation is outside the picture. The actual
ranking uses all 32 scratch or 384 MiniLM coordinates and cosine similarity. Select a point and
check its passage, vector and actual score before drawing conclusions from
its neighbours. A tightly packed group on the plot does not establish a
topic or a good match. Use the optional 3D view to rotate or zoom around three
saved axes, then read the same values in the coordinate table. An axis is
unavailable when the passage matrix has too little independent variation.
[Map calculation](../server/modellab/knowledge/projection.py)

The lab computes the passage vectors for the chosen encoder on **Search**
and compares the question with every usable vector, up to the 512-chunk limit.
The resulting receipt saves those vectors and the encoder revision. A larger
deployment can prepare the passage vectors ahead of time. Changing the
encoder requires recomputing the vectors with compatible weights and a
compatible tokeniser. Changing the answer model can reuse the same search.
The generator receives text. The search encoder's vectors are for choosing
that text. [Pretrained encoder lesson](pretrained-encoders.md) · [Hybrid search and reranking](real-world/search.md)

Start with the top three passages or choose a smaller set. A high score is
a reason to inspect a passage. Whether the passage supports a claim is a
separate reading of the text. An empty search leaves a model-only
experiment available.

## Compare retrieval methods

**Local base MiniLM** uses the pinned original pretrained model, in a separate
Python environment. Its WordPiece tokeniser can use several tokens for one word.
Each stretch has at most 256 positions, including two markers. Inspect a
stretch for the actual token IDs and mask. The search averages the final hidden
rows wherever the mask is 1 and divides by the length of that mean vector.
For several stretches, it weights each stretch's unit vector by its content
token count, adds them, then normalises again. It saves the 384 coordinates,
per-stretch means and norms, and exact asset and tokeniser identities.
An input with no content tokens stays unranked.

The scratch encoder and MiniLM use different weights, tokenisers, input
policies and vector widths. Their maps have separate axes. Compare the rank
or relevance of the exact same passage ID, and then inspect the score within
each method. In MiniLM Technical view, multiply the two saved values for any
coordinate. Adding the 384 products gives the dot product. Divide by the
recorded lengths for cosine. Equal scores use the passage ID order.

1. Save one snapshot. Keep the question and number of top passages fixed.
2. Run **Find passages** with Word search, then a pinned scratch checkpoint,
   then Local base MiniLM. Keep the answer model and generation controls
   independent. A useful result lives in a saved search receipt.
3. Open **Saved evidence and model comparisons**, select one search receipt
   per method and choose **Compare three saved searches**. Read the exact
   passage spans. Grade each one as supporting, related, unrelated or unknown
   before revealing ranks. The table joins on the same stable passage ID, so
   you can see where each same piece of text placed across methods.
4. Choose a question that you set aside before choosing or tuning the search
   methods. Mark it held back only when this applies. Reveal the results and
   compare the known supporting passages found in the top-k. Unknown grades
   remain visible in both the inventory and the selected top-k. Repeat with
   further held-back questions before drawing a conclusion. The grades stay
   in the open tab's comparison while selected.

Try these authored notes: [Falcon inventory](../examples/knowledge_base_notes/retrieval-falcon.txt),
[blue rack](../examples/knowledge_base_notes/retrieval-rack.txt),
[spare cable](../examples/knowledge_base_notes/retrieval-cable.txt) and
[traverse log](../examples/knowledge_base_notes/retrieval-owl.txt).
Use the exact note sentences when applying the grades below. If a snapshot
cut splits a sentence, grade only the evidence present in the actual chunk.
These notes and questions are hand-authored for the lesson. The grade is a
reading of the text, so it does not depend on a model's output.

| Question | Supports the answer | Related | Unrelated | Unknown in this exercise |
| --- | --- | --- | --- | --- |
| What colour is the equipment cabinet? | Blue rack | Falcon inventory | Traverse log | Spare cable |
| How many machines are in the Falcon fleet? | Falcon inventory | Blue rack | Traverse log | Spare cable |

Use the first question while learning the controls. Set aside the second
until you have fixed the snapshot, search methods, encoder revision and top-k.
Do not use either question as training input for this exercise. The second
question is a small held-back check on this collection. It says nothing about
which method will rank best on other collections.

Document preparation saves a snapshot first. The top-level job status shows
elapsed time while a settled job remains available. Open **Question-time
measurements** for saved search phase times, or **Answer and check** for
input preview and generation metrics. A missing measurement is labelled unavailable. Inspect the ranked
source, then **Build model input** to see the same selected passage and exact
text that the answer model can read. A marker in the answer resolves to a
passage. Check whether the passage actually supports the claim. Good
retrieval can give a model relevant evidence, while the generated answer
can still misread it.

### Set up local MiniLM

Use the local **Check local MiniLM setup** action to see the expected source,
licence, bytes and destination. It checks that paths exist. Searches verify the
file contents against the pinned revision. Nothing is fetched by opening
Knowledge-base lab. The optional environment runs on Apple Silicon macOS or
supported Linux and uses Python 3.13.

From the repository root, create the separate environment and import the
eleven [pinned files and model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/1110a243fdf4706b3f48f1d95db1a4f5529b4d41)
listed in the reader's [asset manifest](../examples/embeddings/minilm/assets.py).
They total 91,578,415 bytes, including the Apache-2.0 model card. Download
them deliberately to a separate plain local folder, preserving the one
`1_Pooling` subdirectory. On macOS, use a plain path such as `/private/tmp`
in place of a symlinked path such as `/tmp`.

```sh
# Use absolute paths. Point MODELLAB_DATA at the lab data location used for this run.
LAB_DATA="${MODELLAB_DATA:-$PWD/data}"
MODEL_SOURCE="/absolute/path/to/the/pinned/files"
mkdir -p "$LAB_DATA/minilm-assets"
(
  cd examples/embeddings/minilm
  uv sync --locked --offline
  .venv/bin/python minilm.py import "$MODEL_SOURCE" "$LAB_DATA/minilm-assets"
  .venv/bin/python minilm.py verify "$LAB_DATA/minilm-assets/all-minilm-l6-v2-1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
)
```

If packages are missing from the cache, deliberately run `uv sync --locked`
in that example folder to install them. The default model search uses that
environment and the imported directory. An operator can set
`MODELLAB_MINILM_PYTHON` to an absolute isolated Python path and
`MODELLAB_MINILM_ASSETS` to an absolute folder containing the exact pinned files
before starting the lab. The core server environment does not need the model
libraries.

The worker checks up to 512 passages, 2,048 stretches including the question,
256 IDs per stretch, 32 rows per batch, 180 seconds and 32 MiB of saved search
evidence. If a search exceeds the cumulative input or evidence allowance, use
a smaller snapshot or shorter passages. Stop ends the worker and an incomplete
search does not publish a saved result.

From the repository root with an already running local lab, save a public
exercise into a private dataset copy and run a matched comparison from the
terminal. Use the scratch encoder run and step shown in Runs. The commands
write three readable JSON receipts to the current directory.

```sh
python3 examples/knowledge_base.py prepare \
  --notes examples/knowledge_base_notes/retrieval-falcon.txt \
  --notes examples/knowledge_base_notes/retrieval-rack.txt \
  --notes examples/knowledge_base_notes/retrieval-cable.txt \
  --notes examples/knowledge_base_notes/retrieval-owl.txt \
  --chunk-size 64 --overlap 0 --confirm-private > retrieval-snapshot.json
SNAPSHOT="$(python3 -c 'import json; print(json.load(open("retrieval-snapshot.json"))["id"])')"
QUESTION="How many machines are in the Falcon fleet?"
python3 examples/knowledge_base.py search --snapshot "$SNAPSHOT" --question "$QUESTION" --top-k 2 --confirm-private > retrieval-bm25.json
python3 examples/knowledge_base.py search --snapshot "$SNAPSHOT" --question "$QUESTION" --top-k 2 --confirm-private \
  --encoder-run "$ENCODER_RUN" --encoder-step "$ENCODER_STEP" > retrieval-scratch.json
python3 examples/knowledge_base.py search --snapshot "$SNAPSHOT" --question "$QUESTION" --top-k 2 --confirm-private \
  --base-minilm > retrieval-minilm.json
```

## Build model input

Select a saved native GPT step or an explicitly connected installed Ollama
model. Keep the same selected model and generation settings for both arms.
Preview the exact input. The lab records the question and instructions in
both arms and labels the selected text it adds in the RAG arm. Selecting the
first note in the example adds a numbered reference before the question:

```text
Use references if present. Say when unknown. Cite [n].
[1] Falcon has 3 servers.
…
Q: How many servers does Falcon have?
A:
```

The ellipsis marks the rest of the selected chunk. The app shows the complete
string, including newlines and passage text. The model-only arm has no
numbered reference. Review imported notes as data. Note text can contain
misleading instructions, and the model can follow them. Neither arm gives
the model tools to run. [Prompt assembly](../server/modellab/knowledge/prompts.py)

Choose a named segment to see its source, purpose and actual text. The coloured
strip measures characters, not importance. **Where this model input comes from**
connects the same segments to their numerical counts. For a saved lab GPT,
**Tokens touching it** counts token byte spans that overlap that segment;
**In first window** counts how many of those are retained for the first
prediction. A token can cross a segment boundary and appear in two rows, so
these rows must not be added. The overall input count counts each token once.
Ollama's internal token spans are unavailable, rather than estimated from words.

This experiment adds no earlier conversation, tool descriptions or tool results.
Other applications can include those in their input, using the same limited
context space. Supplied text is temporary input; saving the experiment preserves
evidence but does not change the model's learned weights. Local generation uses
compute and electricity. The lab records the available timings in Answers; it
does not measure electricity consumption or assign a monetary charge.

| What to inspect | Native GPT | Installed Ollama |
| --- | --- | --- |
| Exact prepared input | Full text, saved tokeniser tokens and IDs, included whole passages, omitted passages, and the computed first window. | The chat messages, roles, options and model tag prepared for the daemon. |
| What fits | In `require_fit`, input tokens plus the requested output allowance must fit the saved context. The app tries whole passages in the selected order. If none fits, shorten the selection or use a larger context. | Configured context is a request setting. A model can advertise a different maximum. Returned input count, when present, is the daemon's report. The lab leaves actual fit unverified. |
| What can be read back | Original output IDs, emitted text and recorded token decision evidence. | Returned text and any separate thinking, stop reason and counters supplied by the runtime. Internal token IDs, weights, probabilities and attention are unavailable here. |

Preparation saves an input before generation begins. A failed or cancelled
attempt can therefore contain a complete preview without proof that the model
received it. Check the arm's recorded state and evidence: a saved preview is a
plan, not a receipt of execution. The input reader labels unconfirmed attempts
accordingly while preserving their text and calculated fit.

With native GPT, the optional `take_suffix` policy retains the end of the
prompt when the input is too long. Every next token can advance that window.
Read the omitted prefix and passage window status. In strict mode the
included passage stays in the window throughout the requested generation.
The assembled-source view strikes through bytes outside the first window;
a dotted underline marks a character cut across a byte boundary. The first-input
view shows the retained IDs decoded by the saved tokeniser, with the distinction
between prepared input and confirmed generation stated alongside it.
Compare it with the source: characters outside a Character vocabulary become
unknown tokens, and a byte-pair window cut through a UTF-8 character can begin
with a replacement symbol. The source remains saved, but the model does not
receive its missing characters. Older receipts without this decoded view keep
their original IDs and report the missing view rather than inventing it.
Native defaults to the smaller of 256 new tokens and one quarter of the saved
context (rounded down, at least one), adjustable up to 500 subject to fit.
A 64-token model may be too small for this lesson. Try 256 context and a
short passage first. [The context window](concepts/context.md)

Ollama applies its own chat template and tokeniser after receiving the
messages. The lab asks for 256 new tokens by default, adjustable from 1 to
2,048. A missing truncation flag leaves truncation unknown. On the tested
Qwen3 0.6B digest and Ollama 0.40.16, the lab requests no truncation and no
context shift. The isolated runtime cut an overlong prompt under its default
settings and supplied no truncation flag. The tested guard produced an
explicit overflow error. The lab still cannot see which internal tokens
were read. [Ollama chat API](https://docs.ollama.com/api/chat) · [Local runtime evidence](superpowers/handoff/2026-12-01-knowledge-base/task-4-provider-report.md)

An empty **Sampling top-k** uses all candidates for the lab GPT. For Ollama,
an empty field leaves the option out of the submitted request and the runtime
uses its default for the model. A number entered in the field sets the limit.
[Top-k](glossary.md#top-k) · [Native model settings](../server/modellab/knowledge/native.py) · [Ollama request options](../server/modellab/knowledge/ollama.py)

## Answer and check

Run the comparison after reviewing the prompt. The lab generates the two
arms in sequence, each from its own input. Compare the saved answers against
the same search-only result. Open a recognised `[n]` marker to read the
passage it names. Check that each claim follows from the quoted words,
including units, conditions, dates and disagreement. A marker can refer to
a real passage even when the statement is wrong. In rolling context the
passage can fall out of view. In Ollama the lab cannot verify its consumption.
Tiny GPTs can produce fragments or nonsense even when the source, prompt and
recorded tokens are all correct.

Choose **Read exact input for Model only** or **Read exact input for Model with
RAG** beside that answer. This opens its saved input without generating again.
Compare the extra passage text in the RAG arm with the answer it actually
produced. Identical replies can occur: the additional text does not guarantee a
different or better answer.

For a simple lookup, reading the search result may already solve the task.
RAG is useful when an answer-writing step helps combine or explain the retrieved
material. That step adds computation and another opportunity for error. Check
the saved passages and the answer together before deciding whether it helped.

In the saved answer comparison, read **Passages from search to model input**
as a chain of identities. It appears when the original search can be verified
and the saved attempt includes a RAG input:

| Stage | What to check | Why it matters |
| --- | --- | --- |
| Search rank | The passage ID and rank in this saved search | First in search is not automatically first in the model's references. |
| Your selection | Whether you chose to include that passage | Finding a passage does not mean the model received it. |
| RAG reference | Its assigned number, such as `[1]`, in this input | The answer's reference marker points to this number, not the search rank. |
| First model window | The recorded token overlap for a saved lab GPT | A selected passage can be partly or completely outside the first prediction's context. |

The first window is the input available for the first generated token. It does
not describe every later generation step. For a provider without recorded token
spans, the app cannot report which tokens it retained. Missing or mismatched
saved evidence stays unavailable; the diagram does not guess a connection.

Use the saved output and stop reason to interpret an answer that ends
mid-sentence. A native arm records elapsed CPU generation time and lab process
CPU time during it. Other threads can contribute to process CPU time. An
Ollama arm records the lab's elapsed provider call time in milliseconds,
separately from daemon-reported timings in nanoseconds and reported counts.
**Input preview wall time** measures how long the comparison spent reading
the saved search and documents, checking the model and assembling the input
again before generation. The comparison saves that elapsed time separately
from the generation measurements. An absent measurement shows as unavailable.
Compare measured search and generation times when deciding if a model draft
is worth the extra work for your question.
[Wall time](glossary.md#wall-time) · [Comparison measurements](../server/modellab/knowledge/workflow.py)

**Stop** requests the active work to end. It closes the Ollama connection
when one is open. The separate daemon controls its own process. A cancelled
or failed comparison can retain its input and original partial answer with
their terminal status. Saved comparisons reopen without generating again.
Use their actual snapshot, search, model revision and supplied passages to
trace why the results differ.

## Try the Falcon notes

These are short, invented fixtures you can upload or paste from the checkout.
The fact is near the start of both notes so it remains intact in the prepared
record even when the dataset holds back its last tenth.
[First note](../examples/knowledge_base_notes/falcon-3.txt) · [Changed note](../examples/knowledge_base_notes/falcon-5.txt)

| Case | What to ask and check |
| --- | --- |
| **One clear answer** | Import only `falcon-3.txt`. Ask **How many servers does Falcon have?** Search should surface the statement about 3 servers. Read it, then compare both model answers and check their markers. |
| **Updated notes** | Import `falcon-5.txt` as a new dataset. Save a new snapshot and repeat the same question, search recipe, answer model and generation settings. Inspect its statement about 5 servers. Reopen the old comparison to see its original 3-server evidence. Source version and therefore the supplied text differ between the two runs. |
| **Missing evidence** | With either snapshot ask **Quasar?**. The word query has no overlap with the authored notes. Try the deliberate model-only arm and see what it produces without evidence. Then ask **When was Falcon installed?**. Word search can return a passage that mentions Falcon without answering the question. |
| **Conflicting evidence** | Import both files in a third dataset. Use two selected passages and the same server-count question. Both numbers now have sources. Check whether the answer reports the conflict and names both. The notes give you no authoritative date to use as a tie-breaker. |

When repeating with another answer model, keep the same saved search and
selected passages. Compare the previews as well as the answers. A different
model can change the tokenisation and wrapper even when the question and
source text stay fixed. When comparing retrieval methods, keep the answer
model and question fixed and read which passages changed first.

## Run the lesson from Terminal

Use Python 3 and a running local lab. The example uses Python's standard
library and the same API as the app. Its default address is
`http://127.0.0.1:8321`. The `--base-url` flag goes before the subcommand,
accepts `127.0.0.1` with a port, and follows no redirects or environment
proxies. The client sends requests to the lab, which can connect to Ollama.

For a separate practice catalogue, open Terminal at the repository root and
start the lab after the [common installation](../README.md#install-and-first-run).
Use a free port, such as 18321, and a new directory:

```sh
practice_data="$(mktemp -d)"
printf 'Practice data folder: %s\n' "$practice_data"
MODELLAB_DATA="$practice_data" PORT=18321 scripts/start.sh
```

Open <http://127.0.0.1:18321> for this practice server. For native generation,
use a saved GPT in that catalogue. To make one, create a separate dataset
using the built-in sample, fit a Character tokeniser, then select **Tiny** on
**Train**. Set **Context length** to 256 and **Width** to 16 to keep the
comparison within the lab's work allowance. Run it on CPU and wait for a
saved step. Copy the run ID from its Runs page address and note the step number.
The training sample may lack some characters used in the question or prompt.
Preview shows the actual unknown-token count. You can prepare the notes and
run word search while the answer model is being prepared.

In a second Terminal at the repository root, define a local shortcut and
prepare the first note:

```sh
kb() { python3 examples/knowledge_base.py --base-url http://127.0.0.1:18321 "$@"; }
kb prepare --notes examples/knowledge_base_notes/falcon-3.txt --confirm-private
```

`prepare` makes a private dataset from the chosen UTF-8 file and saves a
snapshot with the previewed digest. Repeat `--notes` to use several files or
use `--dataset` with the ID of an existing ready dataset. It prints the snapshot
JSON, including the dataset ID, source records, chunks and totals. Copy the
top-level snapshot ID. `--chunk-size` and `--overlap` default to 600 and 80.

```sh
printf 'Snapshot ID: '; read -r snapshot
question='How many servers does Falcon have?'
kb search --snapshot "$snapshot" --question "$question" --top-k 2 --confirm-private
```

Read the search ID, `query_terms` and ranked `candidates`. The client adds
`passages` with the selected text for search-only reading. `--top-k` on this
command is the number of passages to select. Copy the search ID, then
preview the prompt. Copy the top-level preview digest after reviewing both
arms. A preview makes no answer request.

```sh
printf 'Search ID: '; read -r search
printf 'Native GPT run ID: '; read -r native_run
printf 'Saved step: '; read -r saved_step
kb preview --search "$search" --native-run "$native_run" --step "$saved_step" \
  --max-new-tokens 24 --confirm-private
```

In `arms`, compare `text`, `ids`, `context` and `included_chunk_ids`.
The ordinary selection uses the search's top passages. Repeat `--passage`
with specific ranked chunk IDs to control their order. Keep the same command
options when you approve the previewed digest for generation:

```sh
printf 'Reviewed preview digest: '; read -r prompt_digest
kb compare --search "$search" --native-run "$native_run" --step "$saved_step" \
  --max-new-tokens 24 --expected-prompt-digest "$prompt_digest" --confirm-private
```

Check `state`, the two `arms`, `output`, `done_reason`, `markers` and
`metrics`. An unfinished comparison with a saved result also prints its
receipt and exits with status 1. **Ctrl+C** while polling a known work ID
asks the lab to stop that work. Preview again if the checkpoint or input
changed. `--model-only` on both commands gives one arm for a missing-evidence
exercise. `--temperature`, `--sampling-top-k` and `--seed` set generation
choices. `--window-policy take_suffix` selects the native rolling window.

```sh
printf 'Comparison ID: '; read -r comparison
kb show --comparison "$comparison" --confirm-private
```

Use the same ID in saved comparisons in the browser. The example prints local
JSON on standard output. Passing `--confirm-private` acknowledges using or
displaying private copies. The note import and `show` commands require it.
Questions, document text and answers can appear in terminal scrollback and
in any file you redirect to. Use these invented notes for practice. To
repeat with the changed note, run `prepare` with `falcon-5.txt` and repeat
from the new snapshot ID. For the conflict, pass both filenames with separate
`--notes` flags and check both passages before generating.
[Complete Python client](../examples/knowledge_base.py)

### Repeat the search with a saved encoder

First make a scratch passage encoder with at least one saved step in the
practice lab. Use the authored corpus and steps in the
[encoder training lesson](embedding-training.md). Keep the earlier
snapshot fixed to compare rankings. This command pins the encoder, runs
vector search and prints the real query and passage evidence:

```sh
printf 'Scratch encoder run ID: '; read -r encoder_run
printf 'Scratch encoder saved step: '; read -r encoder_step
kb search --snapshot "$snapshot" --question "$question" --top-k 2 \
  --encoder-run "$encoder_run" --encoder-step "$encoder_step" --confirm-private
```

Read `encoded_query` and a ranked candidate's `dense` fields. Check the first
64 code points alongside the full text. Divide that candidate's
`dot_product` by `query_norm × chunk_norm` and compare it with its `score`.
Read `projection` for the saved map coordinates and both explained variance
ratios. A single Falcon note makes two split-scoped chunks, so it cannot give
two independent axes. To inspect a map, prepare a collection with several
different short notes. Open its saved search in the browser and select a
plotted passage to read the original score and text.
Try the 48/8 recipe on the same dataset if longer chunks leave useful
text outside the prefix. Reuse the new search ID in the answer commands
to see how a different retrieval changes the model's input.

### Use an already installed local Ollama model

Run Ollama on the lab machine with cloud features disabled. For an operator-owned
foreground instance with an installed local model and a free default port, run:

```sh
OLLAMA_NO_CLOUD=1 OLLAMA_HOST=127.0.0.1:11434 ollama serve
```

If your instance is already running, apply the setting to its launcher and
restart it there when appropriate. Check its startup log for the
cloud-disabled setting. Then start the lab with these operator settings
alongside the practice catalogue and port:

```sh
MODELLAB_DATA="$practice_data" PORT=18321 MODELLAB_OLLAMA_URL=http://127.0.0.1:11434 \
  MODELLAB_OLLAMA_LOCAL_ONLY=1 scripts/start.sh
```

In the browser choose **Local Ollama** as the answer provider under **Build model
input** and select **Connect to local Ollama**, or run `kb connect`, to see installed
local completion models. Use the returned exact `model` and `digest` as
`--ollama-tag` and `--ollama-digest` in place of `--native-run` and
`--step` in both preview and compare. Set `--num-ctx` if you want a context
other than the lab's default of 4,096. The lab checks the digest before
and after the answer and rejects changed tags. This records the tag the
daemon reported. It cannot prove which weight file was executed. The
lab's operator setting confirms the intended local-only setup. The browser
cannot set it or choose another destination. Connect, preview and generation
are explicit actions. The feature works with models already present locally.
[Ollama local-only setup](https://docs.ollama.com/faq#how-do-i-disable-ollamas-cloud-features) · [Model list API](https://docs.ollama.com/api/tags)

## From local lesson to a shared service

```mermaid
flowchart LR
  accTitle: Components of the local Knowledge-base lab
  accDescr: The browser sends requests to the lab application. The application reads local saved notes and evidence and runs a native model or calls the operator-configured loopback Ollama process.
  B[Browser or terminal] --> L[Model lab application]
  L <--> S[Saved documents, snapshot and experiment files]
  L --> N[Native GPT or scratch encoder on CPU]
  L --> O[Optional local Ollama on loopback]
```

For this lesson, keep the service on loopback. The native model and encoder
run in the lab. Ollama is an optional process on the same host, reached by
the lab. Search scores and evidence live in ordinary local files under the
lab data folder. A private acknowledgement protects specific actions such
as exporting a saved comparison. The running app uses a shared local
catalogue. The optional network mode grants lab access with a shared
token, so its users can reach that catalogue. It has no per-user document
permissions. [Local and network access](running-on-another-machine.md)

For real business documents, identify users and filter which documents
they can access **before** retrieval. Enforce those permissions again when
opening citations, cached searches and saved answers. Keep service
credentials on the server and protect sensitive prompts from shared logs.
Plan backups and restoration, source ownership and update rules, and a
process for revoking access to historical copies. Monitor delays and failures.
Use reviewed cases for retrieval quality, unsupported claims, permissions
and conflicts before putting model drafts into a business workflow.
[Serving and operations](real-world/serving.md) · [Evaluation and experiments](real-world/evaluation.md)

The lab's small, immutable files are sufficient for this workflow. A vector
database is unnecessary for comparing up to 512 chunks one by one. If the
application later needs a transactional catalogue, SQLite can hold metadata
and relationships on one machine. Stored originals, revisions and permissions
still need explicit rules.

The lab stores snapshots, search receipts and comparisons under
`knowledge_bases/` in its data folder. These are independent copies. Deleting
an original dataset or model leaves any copies inside an experiment. Confirm
private exports separately, review dependencies before deleting an item, and
use **Settings → Delete lab data** to preview an idle reset.
[Storage layout and API](architecture.md#knowledge-base-lab) · [Reset guide](data-reset.md)

## Practice a search and answer trade-off

Open **Try RAG patterns** to follow a question through subject resolution,
word and vector ranks, fusion, a five-passage reorder, the exact answer
request and the actual reply. The recorded practice contains examples
of unsupported model answers, conflicting notes and an answer that
lost its evidence when the shortlist changed order.
[Practical retrieval and answers](real-world/rag.md#follow-a-real-comparison-in-the-lab)
