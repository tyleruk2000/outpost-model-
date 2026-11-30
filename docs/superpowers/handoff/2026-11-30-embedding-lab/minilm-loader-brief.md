# Phase 4C first increment — verified optional MiniLM reader

The scratch backend is independently reviewed. Build this isolated optional
reader alongside its UI; no server or web integration yet. Follow the connected
plan and `minilm-readiness.md`. Own only `examples/embeddings/minilm/`, its
locked environment, tests and a temporary implementation report. The controller
owns learner docs, Beads, commits and later integration.

Use a separate Python 3.13 project with pinned versions compatible with the
existing standard-tools environment. Reuse verified installed assets/packages
first. Acquire the exact approved-plan MiniLM files only if absent, under a
separate lab-owned temporary assets folder. The precise file allowlist, byte
counts, upstream identities and licences are in
`/private/tmp/modellab-later-assets-2026-11-30.md`. Retain this immutable asset
manifest in the optional project. Model lab may access the internet for this
explicit preparation; runtime loading and tests must remain offline. Do not
write to owner data, Outpost, its model store or the live application.

Implement an explicit local import/verification entry point and a reusable
FP32 CPU encoder reader. Verify every allowlisted file before model loading,
including actual tensor shape/configuration and unchanged tokeniser identity.
Use safetensors, local-only loading, no remote code, no pickle fallback and no
implicit download. Refuse changed, partial, linked or unexpected assets with
clear recovery. Keep exclusive complete publication and original notices.

Expose actual tokenisation and bounded eager-attention/hidden-state traces,
plus the precise short and multi-stretch pooling described in readiness.
Preserve markers, content counts, per-stretch masks, actual omitted UTF-16
prefix count, mean, norm and final vector. Return architecture/layer/head/width
metadata rather than scratch constants. No invented attention or shared label
for numerically different policies. Empty input follows the real special-token
path. A plain reference encoding can remain a separate explicitly named policy.

Verify token IDs against the exact pinned shipped JavaScript tokeniser, using
the two verified reference JSONs and its locked local package. Read the unchanged
pinned worker code to establish UTF-16 truncation and surrogate behaviour. Do
not execute or change live Outpost. The ONNX graph/runtime and worker-vector
parity belong to Phase 4D; do not claim those from tokeniser parity.

Start with failing focused tests for invalid assets/config/tokeniser, empty
inputs, padding, selected real trace shapes and length boundaries. Generated
tiny weights may test plumbing but do not fulfil actual-model acceptance.
In a network-denied fresh process load the real pinned FP32 weights, inspect
short, long, whitespace and Unicode inputs, record actual parameter count,
file sizes, CPU time and memory where measured, and prove finite compatible
vectors and token-ID parity. Keep output text private to disposable fixtures.
No training, parent subprocess protocol, RunStore, web, export or installer UI
in this increment. Report an exact reusable numerical API for the next reviewed
training increment. Do not commit; freeze paths/hashes, test commands/results,
actual asset receipts and remaining limitations for independent review.
