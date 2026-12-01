# MiniLM A2: real full-encoder updates

Implement only A2 of `docs/superpowers/plans/2026-11-30-minilm-adaptation.md`.
Its exact interfaces, bounds, optimiser constants, sampler/dropout rules and
checkpointed chunk arithmetic are binding. Read that section and the scope and
review-focus sections; A3 describes what the state must later preserve but is
not authorised in this increment. The parent programme and optional adaptation
are already approved. No further design question is needed for routine choices.

## Reviewed inputs and ownership

A1 is independently approved after correction 1; see `minilm-input-report.md`
and `minilm-input-review.md` in this folder. The six A1 files are frozen for
the combined gate. Do not edit them. Base reader is committed at `5a21207`.
Current HEAD is `8f50c13`; other uncommitted dataset/web/docs changes belong to
other workers. Do not restore, stage, commit or touch them.

Own new `server/modellab/training/embedding_math.py` and
`server/tests/test_embedding_math.py`; modify only the contrastive arithmetic
wrapper/import in `server/modellab/training/embedding.py`. Preserve all existing
public names, validation, LabError codes and messages. Own optional
`examples/embeddings/minilm/adapt.py` and `tests/test_adapt.py`. A minimal checked
asset-loader helper in `reader.py` is allowed, preserving its public loader and
one verified byte read. No checkpoint files, queue, routes, web, dependencies,
learner docs or unrelated refactoring. Root owns bookkeeping and full gates.
Do not dispatch subagents or commit.

Create a real state and one-update function with the plan's strict settings,
all surviving positives and permitted negatives, four-row recomputed forwards,
FP32 operations, private sampler/dropout streams and actual recorded gradients.
Empty prepared training queries must fail before any optimiser is constructed.
Run ID is 12 lowercase hex characters. Validate actual model architecture and
count dropout modules; do not invent a count. Measure gradient-bearing elements
and pooler invariance. Expose sufficient state for A3 to serialize exact named
weights/moments and sampler/dropout RNG without implementing persistence now.
The optional import graph must not pull in FastAPI or Pydantic.

## Verification

Use the repository test-first workflow. Follow the plan's named tests plus
scratch error/replay regressions. Avoid rerunning whole suites for each small
change. Generated tiny models can test private numerical mechanics; the public
constructor must load the checked pinned model. Clearly label generated versus
actual-model evidence. Test caller mode/RNG restoration on success and failure,
epoch tail/rollover, forbidden-score gradients, multiple positives, optimiser
failure poisoning, and bitwise FP32 equivalence under ambient CPU BF16 autocast.

Actual pinned assets are recorded at `/private/tmp/modellab-minilm-reader-assets/source`.
The optional environment is `/private/tmp/modellab-minilm-reader-env`; inspect
its exact installed versions. A1 report lists verified projection paths and
hashes for authored and 768-byte-budget pinned-document fixtures. Use fresh
private temporary outputs and an empty cache; run actual acceptance under the
existing macOS outbound-denied profile with loopback only if needed. No source
or live Outpost access, no owner data, no remote fetch or service changes.
Set explicit trusted `PYTHONPATH` to the candidate's server folder, and ensure
core tests import the candidate instead of the old editable-install snapshot.
Use `UV_NO_SYNC=1` and the already installed offline environment.

Predeclare the actual update controls, then measure objective, gradient-bearing
counts, changed weights, pooler unchanged, dropout/autocast reproducibility and
peak RSS. Do not claim improved retrieval from a gradient update. Report exact
commands, RED/GREEN evidence, owned hashes, scoped diff and remaining limitations
at `/private/tmp/modellab-minilm-adapt-report.md`. Retain paths to disposable
acceptance receipts for independent inspection. No invented timings or results.
