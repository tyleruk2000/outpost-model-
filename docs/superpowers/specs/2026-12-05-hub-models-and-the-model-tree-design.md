# Hub models and the model tree

Short design for `lab-5rj.4`, `lab-5rj.3` and `lab-036.1`. Not approved. Nothing here
is built. Every fact about `facebook/sam3` below is **to verify before building**:
no file for it exists on this machine and nothing was downloaded.

## What the person will see and do

A new **Models** page with three parts.

1. **Read a model card.** The person types a Hub model name (`facebook/sam3`) and
   presses **Read card**. The lab asks the Hub for the card and file list only and
   shows: task, licence and its text link, whether access is gated, file sizes,
   total download, library named by the card, and the card's Python example.
2. **Explain the Python.** Each line of the card's example opens a note: what is
   imported, which files `from_pretrained` reads, what the processor turns the
   image and phrase into (tensor shapes), what the model returns, and what
   post-processing makes masks. Notes come from the library's source, cited by file.
3. **Run it and draw the result.** After the person accepts the shown licence and
   size and presses **Download**, the files arrive through Downloads and tasks.
   The person picks an image and types a phrase; the lab draws each mask over the
   image with its score, plus a table of mask areas and timings.
4. **Which tool runs which model.** A matrix: file format → runtime → input →
   output. GGUF language models → Ollama; safetensors language and vision models →
   transformers on PyTorch; the lab's MiniLM ONNX → ONNX Runtime; the lab's own
   GPT → the lab's PyTorch code. SAM 3 has no Ollama route (to verify).
5. **The model tree, by hand.** From one saved base, four branches drawn as a tree:
   full fine-tune, LoRA adapter, adapter merged into the base, and quantised copy.
   Each node shows its file size, which files must be loaded to run it, changed
   numbers, and the same prompt's prediction beside the base's.

## What they will learn

Model cards, licences and gated access; `from_pretrained`, processors and
post-processing; promptable segmentation; runtimes and file formats (safetensors,
GGUF, ONNX); fine-tuning versus LoRA (W + BA), merging, quantisation error.

## What is real and measured

Card text, file list and sizes as the Hub returns them at that moment; masks, scores
and timings from the run on this Mac; file sizes, parameter counts, logit
differences between merged and unmerged, and quantisation drift from the lab's own
files. Not measurable here: SAM 3's published accuracy (quoted from the card, labelled
as the card's claim). If SAM 3 will not run on Apple silicon or is too slow, that is
shown with the error and measured time.

## How it is done in real work, and where the lab's small version differs

Engineers read the card, pin a revision, load with the named library and check the
licence. Sources to verify before building: SAM 3's model card and the transformers
Sam3 documentation page; "LoRA: Low-Rank Adaptation of Large Language Models" (Hu et
al., 2021); PEFT's `merge_and_unload` in `peft/tuners/lora/model.py`; Ollama's import
documentation; llama.cpp's quantisation tools. The lab's tree uses tiny models;
production trees use billions of parameters and GPU clusters.

## What exists already

- Hub client for datasets only: `server/modellab/datasets/hub.py` (licence, gating,
  card paragraphs; it refuses gated datasets and sends no token).
- Pinned model downloads with licence: `server/modellab/tuning/chat_assets.py`
  (Qwen3-0.6B), `server/modellab/fine_tuning/gpt2_assets.py`.
- Optional interpreters: `examples/standard_tools/` (transformers 4.57.6, PEFT 0.18.1),
  `examples/embeddings/minilm/`; the server environment has no transformers.
- LoRA: `examples/standard_tools/adapt.py`, `chat_tuning/recipe.py`.
- Missing: model card reader, image runtime, drawing, merge, LLM quantisation, GGUF
  export (`lab-036.7` is design only), runtime matrix.

## What will be built

1. Server: read-only model-card route (card, files, licence, gating); tests with
   recorded Hub replies.
2. Web: card reader and line notes; states, keyboard, 390 px tests.
3. Model tree on the Tiny GPT: full, LoRA, merge, int8; tests that merged equals
   unmerged within a stated tolerance.
4. Same tree on GPT-2 in `examples/standard_tools/` (Phase 5B of
   `docs/superpowers/plans/2026-11-30-connected-later-labs.md`).
5. Optional `examples/hub_models/` environment with a pinned transformers version;
   SAM 3 runner in a child process, offline after download.
6. Web: mask drawing with numeric table alternative.

## Out of scope

Video segmentation; publishing to the Hub; GGUF export (stays with `lab-036.7`).

## Risks and decisions for the owner

- **Gated access.** If SAM 3 is gated, the person accepts Meta's terms on the Hub
  with their own account and makes a read token. Recommend: the lab accepts a token
  typed for one download, keeps it in memory only, never writes it to disk. If access
  is not granted, the card reader still works where the card is public, the run step
  says "access not granted" and offers the model tree instead.
- **Download size** (to verify; the ticket says 0.9B parameters, so several GB).
  Recommend show size and free space first.
- **New Python environment** with a newer transformers. Recommend a separate one.
- **Order.** Recommend the model tree first: no download, uses existing files.

## Needs the Mac's model files?

Model tree: no; uses the lab's own models and the GPT-2 files if already prepared.
SAM 3: yes, a download the person approves.
