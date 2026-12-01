# Real memory teaching and disk-backed GPT inputs

Owner explicitly requested this in current teaching batch: training and runtime
memory plus disk, why each needed, real disk option if supported. Read contextual
help spec/plan Task7 and /private/tmp/modellab-memory-feasibility.md first.
Use existing authorised main workspace. No commits/subagents/live data/service
changes. Root owns glossary, README, guide catalogue, unrelated work.

Own: server kind memory estimate helper/new tests; kinds/routes.py,
kinds/gpt_kind.py, training/worker.py and datasets/encoded.py minimum changes
for a per-reader option; existing relevant tests. Web API types ONLY additive
KindEstimate memory types; Train Estimate.tsx, new MemoryEstimate.tsx/.css/tests,
training form integration for this setting and focused Train tests. Coordinate
before editing shared api/types.ts if root assigns another task. Do not touch
Explore or saved parameter inspector; those are another task.

Deliver two connected user-facing changes:
1. Add optional estimate.memory to GPT and scratch encoder estimates. Exact
unique FP32 weight payload, gradient and two AdamW moment array subtotal;
never label subtotal total RAM/fit guarantee. Explain activations, workspace,
framework/loader/concurrency and scratch rollback copies excluded. GPT batch
input+target int64 payload separately; inference CPU weights plus nominal
causal KV cache payload 8*layers*width per position, max-context one sequence,
not peak actual RAM. No KV for noncausal/scratch. Null unsupported/unresolved.
Use same architecture/count truth as existing estimators, avoid duplicate model
allocations if possible; exact tied weights once. Old web responses tolerate
missing memory. Training device is distinct from current CPU Chat/Explore.
Visual stacked bars and training/runtime/disk flow; unfamiliar terms explained
in expandable detail. Existing disk totals stay distinct. Show missing/previous
estimates honestly. Scratch rollback means core subtotal is notably incomplete.
2. GPT setting token_read_mode auto|mapped, default missing=>auto. Label
Training data loading / Automatic / Read token windows from disk. Existing
TokenSource.open map_above=0 can force mapping; apply per reader both splits,
new/cached and local/external paths without changing token cache identity or
removable-path validation. Auto threshold16MiB/split, equal eager; read-only
OS-pagecache mapping still uses RAM, doesn't offload weights/optimiser and
doesn't eliminate tokenisation. Preserve run/resume/config validation, strict
lesson defaults and existing flows. No new input acquisition/no automatic job.

Test numerical estimates against actual tiny meta/CPU tensors, ties, causal
cache actual shapes, missing/old response, kind distinction. Test actual mapping
and identical batches/continuation for auto/mapped; failure/cancellation/location
paths preserve established security. Meaningful tests first. Focused suites and
TypeScript. Private small browser fixture1440/390both themes if feasible.
Report /private/tmp/modellab-memory-teaching-report.md with exact files/diffhashes,
commands/results, actual browser checks and limitations. Independent review
required. Raise only truly blocking ambiguities, otherwise make bounded calls.
