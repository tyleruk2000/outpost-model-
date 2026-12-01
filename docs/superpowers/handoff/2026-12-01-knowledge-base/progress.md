# Knowledge-base lab ledger

Design: `docs/superpowers/specs/2026-12-01-knowledge-base-lab-design.md`.
Plan: `docs/superpowers/plans/2026-12-01-knowledge-base-lab.md`.
Baseline: main at `0be7056`. Epic `lab-djc.7`, tasks `lab-djc.7.1`–`.6`.

## Authority and current state

Owner asked to work on the connected business knowledge-base assistant after
confirming manual imports, their own models/other supported models and a deep
visual teaching experience. Automatic Notion synchronisation is cancelled
(`lab-djc.6`); no live/sibling Outpost changes. Existing data must be preserved.
The new project's concrete design has now been written and independently checked.
Approval requested through the asynchronous question on 1 December. **Do not
implement until that design approval arrives.** This is the explicit AGENTS.md
new-lab design gate, not a new permission request for routine coding. Once it
arrives, execute the six tasks, review and release without further routine stops.

No application code changed, no runtime started, no model downloaded and no
owner dataset mutated during this preparation. Current deployment remains the
combined-dataset reader release. All new files here describe proposed work.

## Code audits

Two read-only agents inspected corpus/data reuse and model providers. Reuse
checked saved dataset records in the existing bounded child reader. Keep origins
split-scoped because portable imports can reuse document indices. Bind shard
digests as well as logical text; archive paths are labels, never read targets.
Existing PairBundle training/family rules and Markdown exclusions are unsuitable
as the arbitrary-business-document snapshot format. Reuse safe-store patterns.

Scratch search encoder is real and inspectable: 32-dimensional vectors, at most
64 input characters, batches of at most 32. Preserve unknown/omitted input and
exact checkpoint identity. No reusable BM25 implementation exists in the lab.

Native GPT generation should reuse checked checkpoint observation and the native
sampler. Chat's line-oriented wrapper/newline stop is unsuitable. The prompt
microscope has tighter 128-token/eight-step inspection bounds; gate links and
retain original evidence. A 256-context authored test fixture must feed a real
passage to generation; 64-token user models may legitimately fail strict fit.

Installed Ollama 0.40.16 and local Qwen3 0.6b files were observed; existing
read-only model-asset verification passed. No host default-port listener was
observed. Recorder's Ollama is Docker-private and coupled to Outpost: do not
start it for this lab. Native `/api/chat` exposes submitted messages/reported
counts, not an exact internal tokenised template. Tag digest checks are observed
identity, not cryptographic proof of weights executed by a separate daemon.

## Independent builder check

Reviewer raised five important design ambiguities; resolved in the design and
plan before presenting approval:

1. Operator-configured loopback endpoint only, no arbitrary LAN-selected port;
   operator startup attestation for local/cloud-disabled operation.
2. Strict native input-plus-output capacity, genuine nonempty-evidence fixture,
   explicit model-only mode for empty evidence and honest tiny-model limits.
3. Stop/completion race under one lock; cancelled terminal attempt is not a
   completed comparison. Hold the lease through finalisation/reset exclusion.
4. Snapshot has lexical corpus; dense vectors/ranks are frozen in SearchReceipt
   keyed by encoder revision. Compare never silently reruns retrieval. Historical
   copied evidence reopens without the original dataset or checkpoint.
5. Ollama observed tag identity, submitted versus consumed context, separate
   thinking/output, and version-tested fit claims.

Rereview found the decisions resolved; final plan incorporates explicit
model-only mode, microscope limits, unverified Ollama fit fallback and startup
attestation. No further owner design question was identified. Independent review
does not substitute for the owner's required agreement of the concrete design.

## Next action

Read the approval reply. If approved, mark the design agreed and begin Task 1
(`lab-djc.7.1`) with failing source/job lifecycle tests, then implement and review.
Keep unrelated automatic interaction audit and old untracked Outpost design out
of commits. Full adaptation comparisons, hybrid/reranking, generic model servers
and advanced resource attribution remain separate Beads.
