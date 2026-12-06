# Build a library you can test search against

An **embedding model** turns text into a list of numbers, called a vector.
Search compares a question's vector with passage vectors to rank possible
matches. The word **encoder** names the model doing that conversion. A
**scratch encoder** is an embedding model trained from randomly initialised
weights. It learns to help find passages; it does not write chat replies.

| What you want to try | Existing route | What you supply |
| --- | --- | --- |
| Learn with prepared material | Embeddings: field-station example | Nothing to import; the example includes passages, questions and grades. |
| Use your documents | Embeddings: prepare or import your own corpus | A folder of Markdown/plain-text files on the lab machine, or the supported JSONL corpus format. |
| Train your own embedding model | Train: embedding model from scratch | A prepared corpus with eligible question–passage training relationships. |
| Adapt a pretrained embedding model | Train: MiniLM | The required local model assets and a prepared training corpus. Setup explains availability. |

Your own text is supported. Preparing documents and supplying useful training
relationships are separate steps: simply collecting notes does not tell a
search model which passage should answer a particular question. The sections
below explain the current preparation rules, labels and held-back checks.

Start with something you can read: a few passages and questions about them.
Before judging a search model, decide which passages actually help answer each
question. The **Prepare** stage keeps that text, its source locations and those
judgements together.

A **corpus** is the collection being searched. A **passage** is one searchable
extract from a source document. A **query** is the question or search text. A
**relevance grade** records how useful a particular passage is for a particular
query.

```mermaid
flowchart LR
  accTitle: What search needs before a model can be judged
  accDescr: Source documents supply passages. Questions and relevance judgements identify which passages help. A saved corpus binds these inputs together so different search methods can use the same test.
  D["Documents: original text"] --> P["Passages: searchable extracts"]
  Q["Queries: questions to try"] --> G["Grades: which passages help?"]
  P --> G
  P --> S["Saved corpus and judgements"]
  G --> S
```

## How this connects to the model you already trained

| Part | Input | Result | Why it exists |
| --- | --- | --- | --- |
| Tokeniser | Text | Pieces and their IDs | Gives a model consistent numbered inputs. |
| Token embedding table inside GPT | One token ID | A row of adjustable numbers | Supplies the starting representation for that piece. |
| Passage encoder | A whole passage's token IDs | A vector representing the passage | Gives search a numerical representation to compare with a compatible query vector. |
| Search evaluation | Ranked passage IDs and relevance grades | Measurements of which useful passages were found | Checks whether the matching method helped on these questions. |

A **vector** is a list of numbers. A token's lookup row and a whole passage's
vector represent different inputs. The [token embedding guide](concepts/embeddings.md)
shows the rows inside your GPT. This workspace starts by preparing the
passages and questions that an encoder can later learn from and search.

### Why prepare search data separately from a text dataset?

The two experiments give a model different jobs. The next piece is already
present in ordinary training text. A search question needs a separate record
of which passages help answer it.

| Lab experiment | What supplies the example? | What supplies the target? |
| --- | --- | --- |
| Train GPT to predict the next piece | A stretch of tokenised text | The actual next piece in that text. |
| Train an encoder for search | A query and candidate passages | The recorded useful passages, with usable unrelated alternatives. |

The same original documents can support both jobs. Preparing a library for
search adds those query-to-passage relationships; a plain text dataset does
not supply them automatically.

### From your notes to an embedding training example

You can search imported notes without training a new embedding model. The
[knowledge-base lab](knowledge-base-lab.md) offers word search and supported
installed embedding models. Training your own search model is a separate experiment.

| Your material | What it tells the lab | What is still missing for training? |
| --- | --- | --- |
| A radio manual | The text and where each passage came from | Which questions each passage answers. |
| “How do I tune this antenna?” | A question you want search to handle | A reviewed useful passage and an eligible unrelated alternative. |
| A grade of 3 for the tuning instructions | This passage directly helps with this question | A reviewed grade 0 passage from another eligible training family. |
| A grade of 0 for an unrelated recipe | You checked that this passage does not answer this question | The recipe must pass the training rules; an ungraded passage is not automatically unrelated. |

These are illustrative labels, not grades the app assigns to your notes. Read
the actual passages before grading them. Keep related manuals, rewrites and
questions in the same family so that a near-copy cannot quietly become a
supposedly unseen check.

```mermaid
flowchart LR
  accTitle: Preparing notes is different from teaching search
  accDescr: Import documents to save searchable passages. Separately add reviewed questions and passage grades tied to the exact saved corpus. Eligible training pairs can then update an embedding model. Other families are held back to check it.
  D["Your documents"] --> P["Saved passages and source IDs"]
  D --> DS["Datasets: prepare text"]
  DS --> K["Knowledge: save a search snapshot"]
  K --> S["Search without new training"]
  P --> G["Review questions and passage grades"]
  G --> T["Eligible training pairs: update weights"]
  G --> C["Held-back families: check search quality"]
```

These are two preparation routes. The knowledge-base lab reads a snapshot
prepared from a text dataset; it does not directly read the Embeddings corpus.
You can use the same original notes in both experiments.

Grade your own corpus in the browser: open the saved corpus and choose
**Grade in the browser** (see [grade in the browser](#grade-in-the-browser)
below). You can also import the labels as JSONL with the saved corpus's
label-import action and the [terminal preparation instructions](../examples/embeddings/README.md#use-your-own-text).
Both routes record the exact corpus and base bundle rather than attaching
grades to whichever text happens to be open. A flat folder gives the current
reader one training family; this training recipe needs passages from at least
two training families to supply unrelated negatives.

## First, find an exact code

Open the field-station example. It contains original teaching text with invented
device codes. Its judgements were authored with the example; they are not
independent evidence about real users' questions.

Try `BRINE-410`. Read both matching passages, then try the nearby code
`BRINE-401`. The exact lookup matches the complete code, so a one-digit
change can select a different item.

```mermaid
flowchart TD
  accTitle: A precise code lookup
  accDescr: BRINE-410 matches passages containing that complete code. The nearby BRINE-401 code belongs to a different passage. A paraphrase is a different input and does not become an exact code match.
  Q["Type BRINE-410"] --> M["Match the complete exact code"]
  M --> A["BRINE-410 priming instructions"]
  M --> B["BRINE-410 checklist"]
  C["Type BRINE-401"] --> D["BRINE-401 rinsing instructions"]
```

Now try **How do I fill and prime the brine pump before powering it?** An exact
code lookup can return no matches for those words even though the corpus has an
answer. This gives you a concrete question for semantic search later: can an
encoder connect different wording with the right passages?

**Why keep exact lookup?** If a person knows a precise identifier, preserving it
can matter more than approximate similarity. A helpful search system needs
measured behaviour on both precise names and paraphrases. See the
[search patterns guide](real-world/search.md).

## Follow a passage back to the source

Choose a passage to see the original excerpt and the ranges copied into its
stored text. These locations count **UTF-8 bytes**, not visible letters. One
letter can occupy several bytes. The highlighting uses the recorded ranges so
an accented character remains attached to its correct source location.

```mermaid
flowchart LR
  accTitle: From an original source to the exact stored passage
  accDescr: The original source retains its bytes and identity. Extraction selects exact byte ranges, which form the passage text. The passage keeps those ranges so the displayed source highlight can be checked.
  S["Original document bytes"] --> R["Selected byte ranges"]
  R --> T["Stored passage text"]
  R --> H["Source highlight you can inspect"]
  T --> I["Passage ID: source identity + ranges + text digest"]
  R --> I
```

| Inspect | What to check | Why it matters |
| --- | --- | --- |
| Original excerpt | Does it contain the answer and any exceptions? | A cut can separate a rule from its qualification. |
| Stored passage | Which words survived extraction? | This is the text the next stage will use. |
| Source and ranges | Can you find exactly where it came from? | A search result should lead back to evidence. |
| Extraction settings | Where are the length boundaries? | Changing them changes what can appear together. |

The first preparation format uses bounded passage sizes in bytes and no overlap.
Markdown files use headings to identify sections; plain `.txt` files keep
literal text, including lines beginning with `#` or `>`. Both keep source ranges.
A token limit is a different measurement: the selected encoder's tokeniser determines how many
model inputs the passage becomes. Later training must check that limit too.

## Grades tell you what a search result would be worth

Select a saved question. Its grades belong to that exact question and corpus.
A passage can mention the right equipment without answering the question.

| Grade | Meaning | Example for the priming question |
| --- | --- | --- |
| 3 | Direct answer | Gives the BRINE-410 priming steps. |
| 2 | Part of an answer | Supplies some of the required information. |
| 1 | Related | Talks about nearby equipment or the topic, but does not answer this question. |
| 0 | Irrelevant | Has been judged not to help answer this question. |
| Ungraded | No recorded judgement | Its usefulness has not been established. |

Both priming passages can be correct answers. The training data must preserve
both positives. Calling one of them a wrong answer merely because another was
selected first would give the model a contradictory lesson.

```mermaid
flowchart TD
  accTitle: Relevance depends on the question
  accDescr: A priming question can have multiple positive passages, related passages and explicitly irrelevant passages. Ungraded passages have no known relevance and should not silently become negatives.
  Q["Question: how do I prime it?"] --> A["Direct instructions: positive"]
  Q --> B["Matching checklist: another positive"]
  Q --> C["Nearby equipment: related"]
  Q --> D["Reviewed unrelated passage: negative"]
  Q --> E["No judgement: unknown"]
```

**Why record who supplied a grade?** A teaching example, a heading-derived weak
label and an independent person's judgement provide different kinds of evidence.
Imported provenance is the file's declaration. The lab does not establish that
an imported label really came from an independent human.

### Grade in the browser

The grading view shows one question at a time with every passage it can be
graded against, in full, the question's own family first. Choose 0 to 3 for a
passage with the buttons or the number keys; Up and Down move between passages,
U undoes and `[` and `]` change question. A Validation or Final question is
graded only against passages of its own split and never changes the model's
weights.

Each grade goes into a **grading draft** that the lab keeps on this computer
(`embedding_corpora/drafts/`), so closing the page loses nothing that was
saved. Each saved draft has a revision number. If the same corpus is open in two
tabs, a tab whose draft is older than the one on the server is refused rather
than allowed to write over the newer work, and it asks you to reload. Beside the passages, the lab's server reports what the trainer would get
from the draft, counted with the trainer's own rule in
`server/modellab/embeddings/corpus.py` (`_eligible`): a training
question needs a passage graded 2 or 3 from its own family and a passage
graded 0 from another Train family. A grade 0 does not count when its family
holds a passage graded 2 or 3, when the families are flagged as near matches,
or when its text nearly copies an answer.

**Save as a new version** checks the whole set with the corpus's validator and
writes a new private version. The version you started from is not changed, so
a run trained on it still points at the grades it learned from. Saved
question wording cannot be changed here; add a new question instead. The code
is in `server/modellab/embeddings/grading.py`.

The file of grades a search evaluation uses is often called
[qrels](glossary.md#qrels-relevance-judgements), a name from TREC. TREC treats
an unjudged document as irrelevant; this lab keeps it unknown.

### No answer is different from no labels

The example asks what colour lamp warns about a jam in `CHART-116`. Its passages
about chart slips do not supply that answer. An exact code match can still find
them. Finding the equipment is not enough to establish an answer to the question.

- **Known answer:** at least one recorded passage supplies part or all of it.
- **Declared no answer:** a judgement explicitly says this selected inventory
  lacks an answer. The declaration and its source remain visible even with no
  per-passage rows.
- **Undetermined:** the records do not establish either conclusion.

An **inventory** is the set of passages considered for that question.
**Coverage** says how much of that inventory was graded. Complete coverage grades
every eligible passage. Partial coverage grades some. Missing grades must stay
unknown when measuring search; treating them as zero invents evidence.

## Keep related examples together before splitting

A **family** groups related documents and questions: for example, a device's
manual, checklist and rewrites. Put the whole family on one side of the split
before producing passages or fitting a tokeniser.

```mermaid
flowchart LR
  accTitle: Split families before making training examples
  accDescr: Group related sources and questions into families first. Assign families to training, validation or final. Only then derive passages and examples within each group.
  F["Related sources and questions"] --> G["Group into families"]
  G --> T["Train: examples for updates"]
  G --> V["Validation: check development choices"]
  G --> E["Final: a separate later check"]
  T --> P["Derive passages and examples within each split"]
  V --> P
  E --> P
```

**Why?** A rewritten answer in validation can make a model look successful after
it practised on almost the same answer in training. Exact duplicate and lexical
near-match checks catch some overlap, but they cannot prove that every paraphrase
has been found. Inspect the assigned families yourself.

A training question needs at least one passage from its own training family
with grade 2 or 3. It also needs a usable negative: a passage with explicit
grade 0 from a different eligible training family, passing the overlap checks.
A zero inferred only from a heading is too weak to use as a negative. Related,
ambiguous, ungraded and held-back passages do not enter that negative pool.

A final split of authored teaching examples is still authored teaching evidence.
Calling it “final” does not make it an independent test of real-world performance.

## Change a boundary, then check the consequences

Preview a different passage size before saving a new corpus version. Compare
the retained and changed passage counts. A judgement refers to specific text at
specific boundaries: if the passage changed, its old grade may no longer apply.
An edit elsewhere can leave a passage's retained text and ranges unchanged.
That passage can keep its ID even when the collection gets a new version.

```mermaid
flowchart LR
  accTitle: A changed passage needs a new judgement
  accDescr: A changed source creates a new corpus version. An individual passage ID changes if its source identity, retained text or recorded ranges change; unaffected passages can retain their IDs. Labels belong to their recorded corpus and must be checked for the new version.
  A["Old passage and its grade"] --> B["Edit source or boundary"]
  B --> C{"Did its source identity, retained text or ranges change?"}
  C -->|Yes| D["Changed passage ID"]
  C -->|No| E["Passage ID can stay the same"]
  D --> F["New corpus version: check its labels"]
  E --> F
  A --> G["Old snapshot stays inspectable"]
```

**Why preview and then save?** Preview makes the proposed extraction reviewable.
Save checks that the source still matches that preview. If it changed in between,
preview again. The old snapshot remains available; new labels must name the
new corpus identity.

Local source text is copied into the saved bundle. Export includes that text and
its questions and judgements. Exporting a private bundle requires your
confirmation. Keep your original source folders outside lab-owned data
collections if you want them to survive a lab reset. Label-only imports create private bundles even
when they add questions to a public teaching corpus.

## Bring the method to a real project

1. Name the task and the actual questions people need answered.
2. Choose documents you can use, retain their versions and inspect extraction.
3. Group related sources before dividing development and later evaluation data.
4. Record useful passages, legitimate alternatives and no-answer questions.
5. Freeze a corpus and labelled questions, then compare retrieval methods on
   those same inputs. Count failures and ungraded results explicitly.
6. Check an answer system separately: it can misuse a correctly retrieved
   passage, or confidently answer when no supporting evidence was found.

The optional pinned Outpost documentation import uses a reviewed local snapshot.
It preserves the revision, notice, selected sections and exclusions. Heading/body
pairs supply a **weak signal**: a heading is treated as a query about its section.
That is convenient training material, but it differs from a person's real
question. Its labels and measured counts must remain identifiable.

Read [evaluation](real-world/evaluation.md) for comparing methods and
[RAG](real-world/rag.md) for following retrieved evidence into a chat answer.

## Repeat preparation outside the browser

The [local preparation commands](../examples/embeddings/README.md) use the same
compiler, checks and saved format as the app. Start in a fresh working folder,
prepare the authored example, look up `BRINE-410`, then export and re-import it.
The unchanged bundle should retain the same identity. Previewing different
boundaries should produce a different corpus when the passages change.

For your own material, use the documented folder layout to assign families and
splits before extraction. Supply explicit question and judgement records instead
of treating every other passage as a wrong answer. Keep the saved source,
extraction settings and label version with any later training result.

The CLI is written in [prepare.py](../examples/embeddings/prepare.py). It calls
the lab's corpus implementation directly; it does not start a chat model or
pretend that a search model has already been trained.
