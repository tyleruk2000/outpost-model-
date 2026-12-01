# MiniLM A3: durable continuation, measured evaluation and tuned export

Implement A3 of `docs/superpowers/plans/2026-11-30-minilm-adaptation.md` after
A1/A2 are reviewed and checkpointed. That section supplies the exact archive,
identity, evaluation, export and CLI contracts. Read the plan's scope/review
focus as well as A3. Do not start queue/RunStore/HTTP/UI increments B or C.

A1 and A2 both pass independent review after one correction. Reports/reviews
are in this handoff folder (`minilm-input-*`, `minilm-adapt-*`). Root will give
their checkpoint commit in dispatch. Preserve these approved inputs rather
than reimplementing tokenisation, loss or optimiser logic. The A2 constructor
exposes AdaptState, original checked small assets, stable named groups and
private streams. A poisoned state must never be saved or continued.

## Ownership

Own new optional `saved.py`, `evaluate.py`, `tests/test_adaptation_saved.py`,
`tests/test_adaptation_acceptance.py` under `examples/embeddings/minilm/`.
Extend that project's `minilm.py`, `reader.py` only for verified byte loading
and checkpoint/tuned inference, and `README.md` for the complete commands.
A small archive-validation support module is allowed if it avoids one huge
file; report its interface before writing it. No dependency changes expected.

A width-parametrised pure Torch ranking helper in
`server/modellab/training/embedding_math.py` and its focused tests is allowed
if it actually avoids copying existing validated arithmetic. Preserve scratch
wrapper behaviour if touched; otherwise leave scratch untouched. Ask the root
before modifying any A1/A2 production file beyond these allowed helpers.
No new core persistence/runtime/API type until increment B. Root owns learner
guides, glossary, catalogue, README and Beads. No commits or subagents.

## Required deliverable

Use the plan's one-file safetensors checkpoint, bounded typed metadata and
embedded exact source-selection/tokeniser evidence. Never use pickle or
unverified model-code loading. Verify schema/size/header/tensor identity before
large allocation. A digest supplied by the caller is independent evidence;
self-consistent embedded hashes alone do not establish external authority.
An explicit load must distinguish those verification levels accurately.

Resume in a fresh process without the original base, original PairBundle or
HF cache. Preserve exact numerical schedule, permutation/cursor/epoch, sampler
and dropout RNG, named FP32 moments and original tokeniser. Validate the actual
runtime for exact continuation. Keep inference loading separate from training
state restoration. Evaluation, saving and export cannot advance training RNG.
The complete mutation/receipt failure path from A2 stays fail-closed.

Evaluate identical saved question/inventory IDs at starting and trained
steps. Keep final split out of model selection. Use real 384-value vectors,
actual stretch/omission/unknown-piece evidence, full-width dot products, stable
ID tie breaks, recorded grades or unknown and explicit zero-denominator states.
No invented improvement or scratch-width assumption. Return the explicit
comparison evidence and save the compact exact-step observation before saving.

Export tuned inference weights separately with original small files and a
verified lineage record. Do not copy queries, source text, labels, optimiser,
RNG or checkpoint-embedded inputs into that directory. Keep original model-card
licence/notice. Preserve private confirmation. Reopen without the checkpoint
or base and prove its vectors match. Publication must be exclusive; preserve
existing outputs and ambiguous replacements. Conservative leftover private
staging is preferable to uncertain recursive deletion.

CLI verbs and complete README commands are in A3. Explain exact cwd, optional
interpreter, trusted source PYTHONPATH, where files are written, what each
command does and how to inspect/stop/resume/clean up. Validate explicit run IDs,
planned stopping boundaries, expected archive digests and fresh output paths.
Stdout carries bounded receipts, not source text or large tensors. Trace file
publication is explicit and separate from checkpoint metrics.

## Acceptance

Use focused RED/GREEN tests from A3. Add failure cases at load/publication,
not mirror-only tests. Verify wrong identity/digest/step, missing or malformed
moments/RNG/tokeniser, symlink/hardlink, nonfinite tensors, partial outputs,
poisoned state and no overwrite. Keep A1 and A2 focused regressions green.

Predeclare an actual pinned-model run using the reviewed authored and pinned
Outpost-document projections, existing Python 3.13 optional environment and
assets. No Outpost access or new download. In separate fresh processes,
compare uninterrupted training with a planned stop and continuation across
an epoch boundary, with nonzero dropout. Compare next sampled IDs, actual
scores/loss, both streams, every weight and moment; exclude elapsed time from
bitwise equality. Remove access to the original base/source/cache for the
resume arm and to base/checkpoint for tuned inference. Retain receipts and
verification hashes rather than large duplicate model files in Git.

Measure actual checkpoint size, transient disk, time and peak RSS. The proposed
320 MiB limit is not established until a real mature checkpoint fits it.
Carry actual evaluation counts/regressions, snapshot sizes and known JS reader
differences accurately. A1 permits 512 passages and A2 demonstrated that shape
and bounded trace synthetically, but a full real-model 512-passage update has
not been measured. Include one separately labelled maximum-shape update with
actual pinned weights (generated permitted token rows are acceptable for this
resource control) and record its peak/time before increment B admission.
Do not call synthetic labels an actual retrieval improvement experiment.

Use the existing outbound-denied macOS profile and empty HF cache. Verify
module graph excludes FastAPI/Pydantic. Owner data and services stay untouched.
Report exact commands/results, owned diff/hashes, complete artifact identities
and limitations at `/private/tmp/modellab-minilm-saved-report.md`. Root provides
independent review, whole repository gates and the checkpoint commit.
