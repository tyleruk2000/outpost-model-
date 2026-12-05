# Notes: learning them against retrieving them

Short design for `lab-djc.4`. Not approved. Nothing here is built.

## What the person will see and do

1. **Knowledge-base lab → Learn or look up.** The person picks one notes snapshot and a
   fixed question set. The authored Falcon notes come first ("Falcon has 3 servers",
   later 5); the person's own notes only after that works.
2. **Four arms, run one at a time.** Each has its own **Run** button and status:
   - **A. Scratch:** a lab GPT trained from random weights on the notes.
   - **B. Base alone:** the unchanged pretrained model, no notes.
   - **C. Base trained on notes:** the same base after continued next-token training
     on the notes' prose.
   - **D. Base with retrieval:** the unchanged base given retrieved passages.
3. **Two diagrams side by side.** Notes → training → changed weights, against question →
   search → passages → unchanged model → answer. Selecting a box opens its real
   records: dataset version, token IDs, checkpoint identity, passages, the exact
   input, the saved reply.
4. **Results table.** Rows are question kinds: exact recall, reworded question,
   combining two notes, unanswerable, changed fact (3 → 5). Columns are arms. Each
   cell shows the saved answer, right / wrong / declined by exact checks, and a link
   to its evidence. A second table: what changed (weights or input), training time,
   answer time, peak memory, disk used.

## What they will learn

Parametric against non-parametric knowledge; continued pretraining against
supervised fine-tuning; retrieval-augmented generation; memorisation against
generalisation; data leakage between training and evaluation; stale knowledge;
the cost of each approach.

## What is real and measured

Every answer is a saved generation, including failures. Training loss, update count,
tokens seen, wall time, peak process memory (sampled, labelled as such), checkpoint
and adapter sizes, and retrieval ranks are measured on this Mac. The question set is
fixed authored teaching data, kept out of every training set; a test checks for
leakage. Not measurable: whether a fact is "stored" in particular weights. A scratch
model will likely answer nonsense; that is shown. Scratch against pretrained is an
educational comparison, not a controlled one.

## How it is done in real work, and where the lab's small version differs

Companies mostly put documents into retrieval and fine-tune for behaviour and format.
Sources to verify before building: "Retrieval-Augmented Generation for
Knowledge-Intensive NLP Tasks" (Lewis et al., 2020); "Fine-Tuning or Retrieval?
Comparing Knowledge Injection in LLMs" (Ovadia et al., 2023); "Don't Stop
Pretraining" (Gururangan et al., 2020); the Hugging Face causal language modelling
guide named in the ticket. The lab uses one small base, a few notes and tens of
questions; real studies use larger models and benchmarks.

## What exists already

- Retrieval and answers: `server/modellab/knowledge/` (BM25, scratch encoder, MiniLM;
  answer models `native` GPT or installed `ollama`, in `generation_types.py`).
- Changed-note lesson: `examples/changed_note/`, `web/src/features/knowledge/changedNote/`.
- Arm A: ordinary Train on a dataset made from the notes.
- Continued prose training of a native GPT: `server/modellab/fine_tuning/native.py`
  (objective `continued_prose_next_token`).
- Qwen3-0.6B adapter training (answer-only): `server/modellab/tuning/`.
- ZIP import of notes: `server/modellab/datasets/archive_uploads.py`.
- Missing: a pretrained answer model the knowledge lab can run in float (Qwen and
  GPT-2 runs are refused by `inspect/checkpoint.py`, which accepts only `gpt`); a
  continued-pretraining recipe for Qwen; the four-arm record; a recall / reworded /
  unanswerable question set; versioned notes (`lab-djc.3`).

## What will be built

1. Authored notes and question set with kinds; leakage test.
2. Server: Qwen float answer model for the knowledge lab, run in the existing
   chat-tuning child process; test same input gives same reply as the tuning worker.
3. Server: adapter-based continued pretraining on note prose (shifted next-token
   targets, note and span IDs); tests on a tiny fixture.
4. Server: four-arm experiment record, each arm with its lineage; tests for missing
   arms shown as unavailable.
5. Web: diagrams, results tables; states, keyboard, 390 px tests.
6. One real run on the authored notes, saved as evidence; then, if agreed, the
   owner's notes.

## Out of scope

Full-weight training of Qwen; supervised question-answer tuning (a separate labelled
arm later); any download beyond the approved Qwen bundle.

## Risks and decisions for the owner

- **Which base for B, C and D?** Recommend the float Qwen3-0.6B from the approved bundle,
  not the Ollama `qwen3:0.6b`: that is a different, quantised file, so it would not be
  the same model as arm C.
- **Call C "adapter-based continued pretraining"** if it trains an adapter. Recommend yes.
- **Your own notes** are private. Recommend authored notes first, then your choice of
  notes with the private flag on.
- **Depends on `lab-djc.3`** for versioned notes. Recommend building on the authored
  snapshot first.

## Needs the Mac's model files?

Yes: the original Qwen3-0.6B bundle (1.52 GB, already approved by the owner) and the
optional Python environment in `examples/standard_tools/`.
