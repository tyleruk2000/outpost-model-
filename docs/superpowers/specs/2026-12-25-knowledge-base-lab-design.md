# Knowledge-base lab on Outpost's guides: design

Draft for the owner. Not approved. Nothing in it is built.

Epic `lab-djc` ("Project 5: Knowledge-base lab"). Written 25 December 2026 by a design
agent without the owner present. Where the brainstorming skill would have asked the
owner a question, the question is written in "Decisions for the owner" with the options
and a recommendation, and the design carries on with the recommendation. Calls made that
way are marked **(call)**. The acceptance standard is the owner's teaching standard of 1
December 2026, quoted in the epic's notes and in `lab-sf8`.

This design does not replace the approved
[first-release design of 1 December](2026-12-01-knowledge-base-lab-design.md), which was
built. It is the second release: the same lab, put to work on a real body of documents
(Outpost's guides) instead of the short authored notes it uses today, and the parts of the
epic's description the first release left out.

## Intent

Who does this outside the lab: a company with a few hundred pages of its own
documentation (a product manual, an internal handbook, a support knowledge base) that
wants a model to answer staff or customer questions from those pages, and to say where
each answer came from. The people who build it have to decide how to cut the pages up,
how to search them, whether to put passages in the model's input or train the model on
the pages, how to tell whether it works, and what each answer costs in time.

The real problem the lab can show: Outpost's own guides are such a body of
documentation. They are written for people running Outpost, they change from release to
release, some sections answer a question directly and some only mention its words, and
some questions they do not answer at all. A person who follows one question from the
guide's text to a cited answer, measures it on a set of questions, then updates the
guides and asks again, has done what a company's knowledge-base team does, at a size
that fits on one computer.

## What exists today (read in the code and docs, 25 December 2026)

Much more than the epic's description assumes. All eight child tickets of `lab-djc` are
closed; `bd` reports the epic "eligible for close", and its last comment (19 December)
says the screens were reviewed in a browser and second-reviewed, with no live Ollama
answer shown in that run, and that it stays open for the owner's usability review.

| Area | What the lab does now | Where |
| --- | --- | --- |
| Preparing documents | A snapshot of a ready dataset's saved text: records per document per split, chunks of 32 to 2,000 code points with overlap of at most half, cut back to a paragraph or word boundary; a browser preview of the first two cuts; a content digest binding text, provenance and recipe; Hub splits read in row groups | `server/modellab/knowledge/source.py`, `chunks.py`, `types.py`; `web/src/features/knowledge/Preparation.tsx`, `cutPassages.ts` |
| Limits | 512 KiB of prepared text, 128 records, 512 chunks, 8 MiB snapshot, 32 MiB search receipt, top-k at most 10 | `server/modellab/knowledge/limits.py` |
| Search | Word search (BM25, `k1 = 1.2`, `b = 0.75`, every term contribution recorded); a saved scratch encoder (64 code points, 32 coordinates); the pinned base MiniLM (`all-MiniLM-L6-v2` at `1110a243…`, 384 coordinates, in a separate environment, files imported by hand); a PCA passage map; vectors computed on every search and saved in the receipt | `lexical.py`, `dense.py`, `retrieval.py`, `minilm_process.py`, `projection.py` |
| Comparing search methods | Three saved searches side by side, joined on passage ID, graded by the person as supporting, related, unrelated or unknown. The grades live in the open tab only | `web/src/features/knowledge/SearchComparison.tsx` |
| Building the input | The exact input for a saved lab GPT (tokens, IDs, first window, passages kept and left out, context policy) or the messages sent to an installed Ollama model; segment strip and counts | `prompts.py`, `native.py`, `ollama.py`, `PromptEvidence.tsx`, `Context.tsx` |
| Answering | Model only and model with RAG on the same model and settings; `[n]` markers resolved to passages; the chain from search rank to RAG reference to first window; native CPU time; Ollama's `prompt_eval_count`, `eval_count`, `total_duration`, `load_duration`, `prompt_eval_duration`, `eval_duration`; input preview wall time | `workflow.py`, `Answers.tsx` |
| Hybrid search and reranking | Only on one fixed authored fixture (the Juniper relay, eight passages, seven cases): BM25 and MiniLM branches, reciprocal rank fusion, a deterministic word-pair rerank of five, hit rate, recall at 5 and known-gain nDCG at 5, with a recorded Qwen run | `practice_lesson.py`, `practice_answers.py`, `/knowledge/practice` |
| Changed facts | The changed-note experiment (Falcon 3 servers, then 5) with old and new snapshots searched on purpose | `/knowledge/changed-note`, `docs/changed-note-experiment.md` |
| Prompting against training | **Learn or look up**: five authored notes, seven questions, four arms (scratch GPT, base, base trained further, base with the best BM25 note), on the lab's small GPTs and on Qwen3-0.6B with a LoRA adapter; costs recorded per arm | `server/modellab/learn_lookup/`, `docs/concepts/learn-or-look-up.md` |
| MiniLM training and export | Adapting MiniLM on weak heading pairs from ten pinned Outpost guides (57,592 bytes at Outpost commit `2ff2e7f1…`, staged from a trusted local checkout by git object, MIT licence kept); evaluation on fixed development questions; an ONNX export checked in Outpost's unchanged worker; a recorded Outpost hybrid result (known-gain nDCG at 5 from 0.879 to 0.912 over 129 queries) | `server/modellab/embeddings/outpost_docs.py`, `outpost-selection.json`, `export_routes.py`, `development_routes.py`, `docs/embedding-training.md` |
| Outpost's own RAG | The recorder captures Outpost's real requests (its numbered passages and citations) through a disposable Outpost; Outpost chat case sets replay one captured request on other installed models and judge replies with a copy of Outpost's own judge, reading its 46 answer questions from the checkout | `server/modellab/recorder/`, `server/modellab/outpost_chat/` |
| Datasets from Outpost's guides | Datasets → New dataset → Folder suggests `../outpost/docs` (`datasets/routes.py`, `DEFAULT_SOURCE`); README records a Small GPT trained on about 1.1 MB of them | `README.md` "Training on Outpost's guides" |
| Thinking and agents | Thinking on and off, worked steps, the agents lab and workflows sit under or beside the Knowledge-base lab; not part of this design | `/knowledge/thinking`, `/agents` |

### What is missing towards the epic

1. **Outpost's guides are not a knowledge base anywhere in the lab.** Every Knowledge
   screen runs on authored notes of a few hundred characters. The guides do not fit:
   Outpost's checkout at `e72ea925` (25 December 2026) holds 68 top-level guides in
   `docs/` (leaving out `docs/audit/` and `docs/development/`), 1,212,259 bytes, against
   a 512 KiB source limit. A folder dataset holds back the last tenth of each document as
   validation, and a snapshot makes one record per document per split, so 68 guides would
   be 136 records against a limit of 128 (reasoned from `source.py` and the guide's
   description of records; not run). At the default 600/80 recipe the chunk limit of 512
   covers roughly 266 KB of text; the user guides would need about 2,300 chunks (an
   estimate: bytes divided by the 520-character stride, before boundary moves).
2. **The chunker knows nothing of headings.** It cuts at paragraph or word boundaries
   inside a record. A guide's headings, which are what a person would cite ("Storage ›
   Two kinds of place"), are not kept as provenance, and a validation split can cut a
   section in two records. The embedding lab's Outpost reader does read sections
   (`embeddings/corpus.py`, `sections`, `extract_section`), but only for its pair
   bundles.
3. **No saved search index.** Passage vectors are computed again on every search and
   copied into each receipt. That is fine for 512 short chunks; for about 2,300 chunks
   of MiniLM vectors it repeats a slow step on every question and would likely pass the
   32 MiB receipt limit (estimate: 2,300 × 384 numbers written as JSON, before
   per-stretch evidence; not measured).
4. **Hybrid search and reranking only on the fixed fixture.** The main search offers one
   method at a time.
5. **An adapted MiniLM cannot be used in Knowledge search.** `MiniLMSelection` accepts
   only `base_minilm`; a saved adapted step can be evaluated and exported in the
   embedding lab but not searched with here.
6. **No saved evaluation.** Grades last as long as the tab. There is no question set for
   a real corpus, no saved run of a set over several search methods, and no answer check
   on a real corpus. The metrics exist (practice fixture, embedding development report)
   but not for a corpus the person prepared.
7. **No generated training data.** The embedding lab trains on weak heading pairs
   written by a rule. Nothing has a model write questions for passages, nor shows why
   such questions need review before they are trusted.
8. **Prompting against retrieval against fine-tuning is measured only on five authored
   notes.** There is no arm that puts a whole guide in the input (long-context
   prompting), and no fine-tuning arm on real documents.
9. **Cost and latency are recorded but never set side by side.** Each comparison keeps
   its own timings; there is no one table of index build time, search time, input
   tokens, output tokens and generation time per arm across a question set.
10. **Updating the documents** is taught with the authored Falcon note. Outpost's real
    guides changed between the pinned commit `2ff2e7f1` (29 November 2026) and
    `e72ea925` (25 December 2026): `docs/storage.md` alone has 72 lines added and 12
    removed, including new rules about which folders can be a storage location.

### What in the epic's description is now out of date

- "Needs its own design": the first-release design exists and was built.
- The Notion work: automatic synchronisation was cancelled (`lab-djc.6`, owner, 1
  December); numbered snapshots of a manual export exist.
- "Prompting vs retrieval vs fine-tuning measured" exists in Learn or look up on
  authored notes; what is missing is the same on real documents.
- "Retrieved passages shown entering the context" is done (Build model input, the
  context inspector, Passages from search to model input).
- "Outpost's guides as the knowledge base" is the part not done at all.

## Goals

1. Outpost's user guides, at a pinned revision, become a knowledge source the person
   prepares in the lab, with one record per guide section and its heading path as the
   citation.
2. The search index is a saved object of its own: built once per snapshot and encoder,
   with its build time and size measured, and read by every search.
3. Word, meaning and hybrid search (with an optional rerank) run on that index, and a
   saved adapted MiniLM step can be the meaning encoder.
4. A reviewed question set about the guides, with held-back questions, no-answer
   questions and questions whose answer changed between two revisions, is run over
   search methods and answer arms, and the run is saved with every number.
5. One table measures model only, whole guide in the input, and RAG (and, later,
   fine-tuned) on the same questions and the same model, with right, wrong and declined
   counts beside tokens and seconds.
6. A model writes candidate questions for passages; the person reviews them; the
   reviewed ones train or test an encoder, and the lab measures whether that helped on
   questions the generator never saw.
7. A second revision of the guides is imported by hand, and the person sees which
   answers went stale and which were refreshed.

## Non-goals

- No Notion or other automatic synchronisation (cancelled by the owner on 1 December).
- No change to Outpost's code, its checkout or a running Outpost. The checkout is read
  by git object only, as the embedding lab already does.
- No vector database, no approximate nearest-neighbour index: comparing a question with
  a few thousand vectors one by one is quick enough and easier to follow.
- No hosted model API and no download the person did not start.
- No per-user permissions in the lab itself (network mode still has one shared token).
  Access filtering is taught on a chosen subset, not enforced against users.
- No learned cross-encoder reranker in this release: it would need a new download
  (decision 9).

## Anti-goals (failure even if it works)

- Presenting a cited answer as a true answer. A marker can point to a real passage and
  the claim can still be wrong; every screen that shows a citation shows the passage
  beside it and the check that was made.
- Retrieval quality numbers on questions the search method was tuned on, or on
  questions written from the same passages that trained the encoder.
- Any figure that looks measured but is not: estimates, illustrations and unavailable
  values are labelled as such.
- A second copy of the existing stages. The guides source feeds the same Prepare, Find,
  Build input and Answer stages and the same saved evidence.

## Approaches considered

1. **Raise the general limits and import `../outpost/docs` as an ordinary folder
   dataset.** Least code. But the split into training and validation tenths cuts
   sections in two, headings are lost as provenance, the guides' revision is whatever the
   working tree holds, and every other dataset gets larger limits it does not need.
2. **A pinned guides source of its own (chosen, (call)).** Read the chosen guides from
   the Outpost checkout by git object at a named commit, as `embeddings/outpost_docs.py`
   already does, verify each blob, make one record per section with its heading path,
   and give this source kind its own larger limits. The revision is named in every
   snapshot, so two revisions are two editions that can be compared.
3. **Route the guides through Outpost itself** (import them into a disposable Outpost
   library and capture its chat through the recorder). Shows Outpost's real pipeline,
   which the recorder already does for small libraries, but the lab could not choose the
   chunking, the encoder or the answer model, and it needs Docker. Kept as a cross-link:
   "the same question in Outpost" (phase 9).

## The person's path

One guided page, **Knowledge-base lab → Outpost's guides** (`/knowledge/guides`) **(call)**,
in six steps, each a closed tile with its key number that opens in place, as the run
page does. Each step reuses an existing view and links into the ordinary stages with the
same snapshot, index, search and model selected, so nothing restarts as a separate
demonstration.

```text
Outpost's guides as a knowledge base        Edition: Outpost 2ff2e7f1 (29 Nov 2026)
Answer model: qwen3:0.6b 6f76d434…          Index: base MiniLM, passages counted

[1 The guides] → [2 The index] → [3 One question] → [4 A question set]
             → [5 Prompt, look up or train] → [6 A new edition]
```

Every step opens with who does this in real work and why, before any term. Each says:
what goes in, the operation and why, what comes out, what reads it next, what is saved,
what changes and what stays fixed (the answer model's weights stay fixed in every step
but the fine-tuning arm). Beginner view by default; Technical adds the arithmetic and
tables; Developer adds the request JSON, the source file links and Terminal commands
for `examples/knowledge_base.py`.

### Step 1: the guides

Before use: the person's own Outpost checkout beside the lab (the same place
`DEFAULT_SOURCE` points to). The page shows the expected commit, the allowlist of
guides with their sizes, and the command to stage them, or a **Stage these guides**
button that runs the same staging in a job (decision 3). Nothing is read until the
person presses it.

Output: a staged edition (each guide's bytes, git blob ID, SHA-256, and the MIT licence
text), then a snapshot: one record per section, labelled `storage.md › Two kinds of
place`, chunked by the chosen recipe. The tile shows guides, sections, chunks, bytes,
and sections longer than one chunk. A table lists every guide with its section and chunk
counts; choosing a guide opens its sections, and choosing a section opens its chunks
with their exact start and end in the section's text (the existing chunk picture).

What is measured: counts, bytes and the preparation wall time, from the job. What stays
fixed: the guides' bytes, verified against the commit.

### Step 2: the index

Who: every search system builds its index before anyone asks. Operation: encode every
passage once with the chosen encoder (base MiniLM, a saved adapted MiniLM step, or the
scratch encoder) and keep the vectors; build the word statistics once. Output: a saved
index naming the snapshot, the encoder's identity and the tokeniser's, the vector width,
how many passages were encoded and how many were left unranked (no content tokens),
the build's wall time and the index's bytes on disk.

The tile sets beside it what changes at question time: only the question is encoded,
then compared with every saved vector. A changed encoder means a new index; a changed
answer model does not. This is the "prepare the passage vectors ahead of time" the
current guide mentions (`docs/knowledge-base-lab.md`) made real.

### Step 3: one question, end to end (the worked example)

This is the concrete example the whole page follows. The texts below were read from the
Outpost checkout on 25 December 2026; the ranks and replies are **not measured yet** and
are shown here only as what the build must measure and display.

**Source.** `docs/storage.md`, section "Two kinds of place", at commit `2ff2e7f1`:

> **The data directory** holds what Outpost owns: the database (notes, library records,
> settings, the search index), attachments, text extracted from documents, your own
> catalogue manifests and `secret.key`. It is `OUTPOST_DATA_DIR`; in Docker, `/data`.
> **Keep it on a disk that is part of the machine and always attached**: a database on a
> network share can be corrupted.

The same guide has a section "Keeping the map on the device and the library on a NAS"
about moving maps off a NAS, which shares the word "NAS" with the question and does not
answer it.

**Question.** "Can I keep Outpost's data directory on my NAS?"

| Stage | Input | Operation and why | Output | Next consumer |
| --- | --- | --- | --- | --- |
| Word search | The question's normalised words; the index's word statistics | BM25, because exact words such as `OUTPOST_DATA_DIR` or "NAS" matter | Ranked passages with each term's contribution | Fusion, and the comparison table |
| Meaning search | The question encoded by MiniLM; the saved passage vectors | Cosine, because "NAS" and "network share" share no word | Ranked passages with dot products and lengths | Fusion |
| Fusion | Both rank lists | Reciprocal rank fusion with the recorded `k`, because the two scores have different units | One list with each branch's contribution | Selection |
| Selection | The fused list, top-k (3 by default) | The person keeps or drops passages, because a high rank is a reason to read, not proof | The passages that go in, in order | Input assembly |
| Input | Instructions, numbered passages, question | The existing assembly (`prompts.py`) | The exact messages for Ollama, or tokens and first window for a lab GPT | The answer model |
| Answer | The input | Generation at the recorded settings | The reply, stop reason, Ollama's counts and durations | The check |
| Check | The reply and the question's rule | Patterns a right answer must and must not match, as Outpost's own judge does | Right, wrong, declined, or not checked, with the matching text | The question-set table (step 4) |

What the build must show from real values: which section each method ranked first; for
the word list, whether the NAS section outranked "Two kinds of place" (a reasonable
prediction from the shared word, to be measured, not claimed); the fused rank of the
supporting passage; whether it entered the first window; the reply; the verdict. If the
model ignores the passage, or the search misses it, that is the result shown.

### Step 4: a question set

Who: a knowledge-base team keeps a list of real questions with known answers and runs
it after every change. Operation: run every question of a saved set over chosen search
methods and answer arms, with the same index, top-k and model settings.

The set (decision 5): about 40 questions about the pinned guides, each naming the guide
and section that answers it, patterns a right answer matches (`says`, `must_not_say`,
as in Outpost's `apps/server/test/eval/questions.ts`), and a kind: stated once, asked in
other words, needs two sections, not in the guides, changed between editions. A fixed
part is marked held back and is not shown until the person has fixed their recipe; the
screen refuses to report held-back numbers for a run whose settings were chosen after
viewing them **(call)**.

Output, saved as one evaluation record:

| Per question | Per method, over the set |
| --- | --- |
| Rank of each supporting passage per method; whether it entered the input; the reply; the verdict; the input and output tokens; the times | Hit at k, recall at k (only where every passage has been graded), mean reciprocal rank, known-gain nDCG at 5, no-answer questions given a passage, right, wrong and declined counts |

Each total links to the questions behind it. A metric whose grades are incomplete is
shown as unavailable, as the embedding development report does, not computed on the
graded part as if complete.

### Step 5: prompt, look up or train

Same question set, same answer model, same settings; the arms differ only in what the
model sees or what weights it has:

| Arm | What goes in | What it costs, measured |
| --- | --- | --- |
| Model only | Instructions and question | Input and output tokens, generation time |
| Whole guide | The whole guide that answers it (named by the question set), then the question | The same; tokens grow with the guide (`storage.md` is 17,195 bytes at `2ff2e7f1`); a guide that does not fit the configured context is refused, not cut |
| RAG | Top-k passages from the saved index | The same, plus question encoding and search time |
| Fine-tuned (phase 8, decision 7) | The question only, to a model trained on the guide's text | Training updates, tokens read, wall and CPU time, plus answer costs |

"Whole guide" is the honest form of "just prompt it": it tells the model which guide to
use, which a real deployment cannot know, so the arm is labelled as an upper bound for
prompting with the right document, not as a method a company could run unchanged.

The table shows, per arm, right, wrong and declined counts with the cost columns beside
them, and for each question the four replies side by side. Index build time is shown
once, apart from per-question costs, with a line on how often it is paid (once per
edition and encoder). No money figure is shown (decision 8).

### Step 6: a new edition

Who: documentation changes; the knowledge base has to follow. Operation: stage the
second revision (decision 1), prepare a snapshot, build its index, and run the same
question set again. The page shows the sections that changed between editions (added,
removed, changed, with the text difference), and for each question of kind "changed
between editions": what the old index found and answered, what the new one finds and
answers, and the old run kept unchanged.

A real case read from the checkout: at `2ff2e7f1`, `storage.md` says only "A folder that
overlaps another location cannot be added." At `e72ea925` it adds that Outpost's data
folder, or a folder that holds it, cannot be added either. A question such as "Can I add
Outpost's data folder as a storage location?" has no supporting passage in the first
edition (a reading of the text, to be confirmed by the question set's review) and a
direct one in the second.

### Generated training data (phase 7)

Who: teams with documents but few real questions often have a model write questions
for their passages, to test search or to train an encoder. Operation, on its own screen
reached from step 4: the person chooses an installed Ollama model and a set of training
guides; for each chosen section the lab asks the model, with a fixed recorded prompt,
for one question the section answers. Output: candidate questions with the exact
request and reply, each marked **generated, not reviewed**. The person accepts, edits or
rejects each; nothing generated enters a set unreviewed.

Uses: (a) as training pairs (question, section) for the existing MiniLM adaptation,
through the embedding lab's local corpus path (`embeddings/local.py`); (b) as extra
evaluation questions, always counted apart from authored ones. The measurement: the
base and the adapted encoder on the authored held-back questions, whose guides the
generator was never given. Generated questions come only from guides assigned to
training; the held-back questions' guides are excluded by the lab, not by convention.

## What is measured and what is illustration

| Shown | Kind | Source |
| --- | --- | --- |
| Guide bytes, blob IDs, section and chunk counts | Measured | The staging job and snapshot |
| Index build time, bytes on disk, vectors encoded, unranked | Measured | The index job |
| Every rank, score, term contribution, cosine | Measured | The search receipt |
| Fusion contributions and rerank scores | Computed from recorded ranks | `practice_lesson.reciprocal_fusion` and `rerank_shortlist`, reused |
| Retrieval metrics | Computed from saved ranks and reviewed grades | The evaluation record; unavailable where grades are incomplete |
| Replies, verdicts, Ollama counts and durations | Measured | The comparison or evaluation record |
| Tokens per segment for Ollama | Unavailable | Ollama does not return them; not estimated from words |
| Token counts for a lab GPT | Measured | Its saved tokeniser |
| The step-3 table's predictions | Illustration until measured | This design; replaced by measured values in the build |
| Chunk estimate for the whole guides (about 2,300) | Estimate | Bytes divided by stride; the snapshot gives the real number |
| Money | Not shown | Decision 8 |
| Peak memory | Unavailable | Not measured by the lab for these processes |
| Diagrams of the pipeline | Conceptual illustration | Labelled as such |

## Data, routes and modules

All new files live under `knowledge_bases/` in the data folder, are counted on Storage,
deleted one at a time through the shared preview (`server/modellab/deletion.py`), and
cleared by Delete lab data.

```text
knowledge_bases/
  editions/<id>/      a staged guides edition: manifest (commit, paths, blob IDs, SHA-256), the
                      verified bytes, LICENSE
  snapshots/<id>/     as now; a guides snapshot names its edition and records section paths
  indexes/<id>/       vectors (binary, little-endian float32) and index.json: snapshot, encoder
                      and tokeniser identity, width, counts, build wall time, bytes
  searches/<id>/      as now; a search on an index saves the question vector, the ranks, scores
                      and the evidence for the top 50 only, and names the index instead of
                      copying its vectors
  question_sets/<id>.json   questions, kinds, sections, patterns, held-back flags, review notes
  evaluations/<id>/   one run of a set: settings, per-question results, totals
  generated/<id>.json  candidate questions with request, reply and review state
```

Modules (new unless said):

- `knowledge/guides.py`: allowlist, staging and verification. Reuses the git-object
  reading and blob checks of `embeddings/outpost_docs.py`, moved into a shared
  `server/modellab/outpost_pin.py` that both import (that file is not source-locked; the
  embedding lab's selection checksum is unaffected because the policy file is not
  changed).
- `knowledge/sections.py`: Markdown sections to records with heading paths; code fences
  kept whole; front matter and images left out with a count.
- `knowledge/index.py`: build and read an index; `retrieval.py` gains an index-backed
  path beside the current per-search path, which stays for ordinary snapshots.
- `knowledge/hybrid.py`: fusion and rerank for any search, importing the practice
  lesson's functions unchanged so its recorded fixture keeps its digests.
- `knowledge/minilm_types.py`: `MiniLMSelection` gains `saved_minilm` (run and step,
  with the export's identity). Whether `minilm_worker.py` can load an adapted step as
  it stands was not checked.
- `knowledge/evaluation.py`, `knowledge/generated.py`.
- `knowledge/limits.py`: a second set of limits for the guides source kind only
  (decision 2); ordinary datasets keep theirs.
- Routes under `/api/knowledge/`: `editions` (setup, stage, show), `indexes` (build,
  show, stop), `question-sets`, `evaluations` (run, show, stop), `generated` (request,
  review). Long work runs as the existing knowledge jobs (`service.py`), with progress
  and Stop.
- Web: `web/src/features/knowledge/guides/` for the page; existing `Preparation`,
  `Retrieval`, `SearchComparison`, `PromptEvidence`, `Answers` and `Projection`
  components take an index or edition where they now take a snapshot. The passage map
  draws at most the top 200 of a search over a large index and says how many it left out.
- `examples/knowledge_base.py`: `stage`, `index`, `evaluate` subcommands for the
  Developer view (the examples suite has its own gate; it does not run on GitHub).

## Rules that bind it

- **Connecting out.** Nothing here contacts the network. Staging reads the local
  checkout by git object with network protocols, lazy fetch and hooks off (as
  `outpost_docs.py` does). Ollama is reached only on loopback, only after the person's
  Connect, and only when `MODELLAB_OLLAMA_LOCAL_ONLY=1` is set. A missing commit is
  reported with the command to fetch it; the lab never fetches.
- **No downloads or keys without the person.** MiniLM files stay imported by hand. No
  reranker or generator model is downloaded.
- **States.** Every tile has loading, empty (no checkout, commit missing, nothing
  staged, no index, MiniLM absent, Ollama not connected, no question set), error and
  stopped states, each saying what to do. A partial index or evaluation is never
  published.
- **Keyboard, 390 px, tokens.** Tables scroll in their own box; tiles open by keyboard;
  colour and type tokens only; rank paths have a table alternative; no animation needed
  to read a value; both themes.
- **Words.** British spelling, sentence case, plain words, "token" for a tokeniser's
  unit. New terms (edition, section path, saved index, whole-guide arm, generated
  question, held-back question if not already present) need glossary entries;
  `docs/glossary.md` already has chunk, recall at k, MRR, RRF, reranking, known-gain
  nDCG at 5, latency and time to first token.
- **Source locks.** No phase but phase 8 touches a locked file. The Qwen notes child
  (`examples/standard_tools/chat_notes/`, lock `runtime/chat_notes`) is fixed to the
  lesson's notes; a fine-tuning arm on a guide needs either a change to it or a new child
  with its own lock, and the owner's approval either way (decision 7).
- **Privacy.** The guides are public and MIT-licensed, but the same source kind must not
  become a path to private folders: it reads only the allowlisted paths at the named
  commit.

## Risks and what could make it wrong

- **The question set is written by an agent.** Questions written by someone who has
  read the passages favour word search. Mitigation: questions in other words are a
  required kind; a second agent reviews every question against the guide text; the
  owner skims; the held-back part is written before any search is run.
- **Leakage from generated data.** Separated by guide, enforced by the lab; reported if
  a generated question's section is in a held-back guide.
- **Index and receipt sizes and MiniLM time at about 2,300 passages are not measured.**
  Phase 2 measures them first and sets the limits from the measurement.
- **Qwen3-0.6B is small.** Many replies will be wrong or ignore the passage. That is a
  result to show, not a reason to pick easier questions.
- **Ollama may cut a long input.** The lab requests no truncation, and on the tested
  digest the guard raised an explicit overflow error (recorded in
  `docs/knowledge-base-lab.md`). The whole-guide arm must refuse before sending when
  its own estimate is over the configured context, and record the daemon's count.
- **Outpost's guides keep changing.** Pinned editions keep the question set valid; a
  third edition needs its own review of "changed" questions.
- **Heading-aware records could change existing snapshots.** They apply to the guides
  source kind only; `test_knowledge_sources_unchanged.py` keeps ordinary datasets'
  record and chunk IDs fixed.
- **Section records can be long.** A section longer than the chunk size still cuts
  within the section; a chunk never crosses sections. Very short sections (a heading
  and one line) may rank on their heading words alone; counts are shown.

## Testing and acceptance

- **Server.** A small git repository built in a test's temporary folder stands in for
  the Outpost checkout (staging, blob checks, a missing commit, a link, an unlisted
  path). Sections: headings, code fences, front matter. Index: build, stop, a changed
  encoder refused, bytes on disk. Search on an index gives the same ranks and scores as
  the current per-search path on the same snapshot. Fusion matches a hand computation;
  metrics match the practice fixture's recorded values on its own data. Evaluation:
  incomplete grades give unavailable, held-back refusal. Generated candidates cannot
  enter a set unreviewed. Tests that need the real checkout, MiniLM or Ollama skip with
  the reason (`server/tests/prerequisites.py`).
- **Web.** Each tile's loading, empty, error and stopped states; keyboard order;
  selection kept across links into the ordinary stages.
- **End to end.** One spec on a fixture edition at 1,280 and 390 px, both themes, with
  `MODELLAB_E2E_PORT` set.
- **Acceptance on the owner's Mac.** The real pinned guides staged from the checkout,
  a base MiniLM index, the question set run with word, meaning and hybrid search and
  with `qwen3:0.6b` at the approved digest for model only, whole guide and RAG; the
  second edition; numbers recorded in the guide with their conditions. A second agent
  reviews every claim in the teaching text against the saved records, and the learner
  journey is audited against `lab-sf8`, with the owner's usability questions listed.

## Phases

Rough sizes: S about one agent session, M two or three, L four or more. Each phase is
built, reviewed by a second agent and merged before the next.

| Phase | What | Size | Needs |
| --- | --- | --- | --- |
| 0 | The allowlist of guides and the question set, written and reviewed as fixture files with the guide text they cite | S | Decisions 1, 4, 5 |
| 1 | Pinned editions: staging from the checkout, section records, guides snapshots, their limits, Storage and deletion; step 1 of the page | M | Decisions 2, 3 |
| 2 | Saved index: build, measure, read; searches name the index; MiniLM time and sizes measured on the real guides before limits are fixed; step 2 | M | MiniLM files |
| 3 | Hybrid and rerank on any search; a saved adapted MiniLM step as encoder; step 3 end to end | M | Phase 2 |
| 4 | Question sets and evaluation records; metrics; answer checks; step 4 | L | Phase 0, Ollama for answers |
| 5 | Model only, whole guide and RAG arms with the cost table; step 5 without the fine-tuning arm | M | Phase 4 |
| 6 | Second edition, section differences, stale and refreshed answers; step 6 | M | Decision 1 |
| 7 | Generated questions, review, MiniLM adaptation on reviewed pairs, measured on held-back questions | L | Decision 6 |
| 8 | Fine-tuning arm on one guide | L | Decision 7 (a locked file or a new lock) |
| 9 | Access filtering on a chosen subset of guides before retrieval; "the same question in Outpost" through the recorder; guides, glossary, README and screenshots; the usability review | M | Docker for the recorder part |

Phases 1 to 6 make a complete release without phases 7 and 8.

## Decisions for the owner

1. **Which revisions of the guides.** (a) The embedding lab's pin `2ff2e7f1` (29
   November) as edition 1 and `e72ea925` (25 December) as edition 2; (b) `e72ea925`
   only; (c) whatever the checkout holds when staged. **Recommendation: (a).** Both are
   real commits in the owner's checkout, the first already has a reviewed licence
   record, and the difference between them is a real update to teach (`storage.md`
   changed). (c) would make the question set unreviewable.
2. **Limits for the guides source.** (a) Its own limits, about 2 MiB of text, 1,024
   records and 4,096 chunks, set finally from phase 2's measurement; (b) raise the
   limits for every dataset; (c) keep 512 chunks and use a themed subset of guides.
   **Recommendation: (a).** A company's knowledge base is many documents, and the cost of
   size (index time, search time, receipt size) is part of what is taught; ordinary
   datasets keep the limits their tests were written for.
3. **How the guides are staged.** (a) A **Stage these guides** button that runs the
   verified staging in a job, reading only the named commit; (b) a Terminal command
   only, as the embedding lab's `stage-outpost`. **Recommendation: (a)**, with the
   command shown in the Developer view. Pressing the button is the person's action, and
   nothing connects out.
4. **Which guides.** (a) All top-level user guides (68 at `e72ea925`; `docs/audit/`,
   `docs/development/` and images left out); (b) a theme, such as storage, updating,
   downloads and security; (c) the embedding lab's ten. **Recommendation: (a)**, with
   (b) used in phase 9 as the subset a person may search (access filtering).
5. **Who writes the question set.** (a) A design agent writes about 40 questions from
   the guide text, a second agent checks each against the text, the owner skims; (b)
   the owner writes them; (c) use Outpost's own 46 answer questions. **Recommendation:
   (a).** (c) asks about Outpost's small evaluation library (`library.ts`), not its
   guides.
6. **Generated questions: which model, and what for.** (a) An installed Ollama model the
   person chooses, `qwen3:0.6b` at the approved digest by default, for MiniLM training
   pairs and extra evaluation questions counted apart; (b) also as chat examples for the
   Qwen fine-tuning flow. **Recommendation: (a)** in this release; (b) needs the Qwen
   preparation practice lab and is left for later.
7. **The fine-tuning arm.** (a) A new child with its own lock, adapted from the notes
   child, training a LoRA adapter on one guide's text; (b) change the locked notes child
   to accept a guide; (c) no fine-tuning arm, linking to Learn or look up's measured
   results on the authored notes, marked as another corpus. **Recommendation: (c) for
   the first release, then (a)** if the owner wants the arm: (a) leaves the notes
   lesson's measured history bound to its unchanged code; (b) would need a fresh
   acceptance of that lesson.
8. **Money.** (a) Show no money, only tokens, seconds and bytes; (b) let the person type
   a price per million tokens and show the arithmetic, marked as an estimate; (c) show
   published hosted prices. **Recommendation: (a)**, as the lab does today
   (`docs/knowledge-base-lab.md`: it "does not assign a monetary charge"). (c) would
   need sources that change and a claim the lab cannot check.
9. **A learned reranker.** (a) Leave out, keep the word-pair rerank, explained as an
   exercise; (b) add a small cross-encoder, which means a new pinned download the
   person starts. **Recommendation: (a)** for this release.
10. **Where the page lives.** (a) A guided page `/knowledge/guides` that links into the
    existing stages; (b) a source choice inside the main `/knowledge` screen only.
    **Recommendation: (a)**, with the guides edition also selectable in the main
    screen, so the deeper stages are the same ones.
11. **The epic.** (a) Close `lab-djc` after the owner's usability review of what is
    built, and make this design a new epic; (b) keep `lab-djc` open for it.
    **Recommendation: (a)**: its eight children are closed and its own scope is met;
    this is new work.

## What this design could not establish

- Whether a folder dataset of the guides is refused by Prepare in practice: reasoned
  from the limits and the record rule, not run.
- The real chunk count, MiniLM encoding time, index size and receipt size for the whole
  guides: not measured (estimates above).
- Whether `minilm_worker.py` can encode with an adapted step without change.
- Qwen3-0.6B's usable context through the owner's Ollama for the whole-guide arm.
- How the predicted ranks in step 3 come out: to be measured, not assumed.
- No live Ollama answer was run for this design.
