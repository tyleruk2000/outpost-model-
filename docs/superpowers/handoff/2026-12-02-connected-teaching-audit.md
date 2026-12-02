# Connected teaching: implementation audit

2 December 2026, released baseline c262c47. The owner authorised four areas in
order: Follow one example; Tiny model laboratory; deeper RAG/vector search;
explain a real chat reply. This audit prepares the concrete batch design. It
does not claim the new experience is implemented or novice-tested.

## Reuse and material gaps

| Area | Existing implementation | Required connection or change |
| --- | --- | --- |
| Learning path | `features/learn/LearningPath.tsx`, linked concept lessons | One active example and eighteen connected stages |
| Source and targets | `model_targets.py`, `model_target_text.py`, `TargetReadout.tsx` | Preserve verified split/window/position into forward and captured update; missing original provenance stays unavailable |
| Selection | `MicroscopeScreen.tsx`, `useSavedObservations.ts`, exact revisions | Shared bounded lesson lifetime; avoid discarding prompt/capture on ordinary stage navigation |
| Forward arithmetic | `Walkthrough.tsx`, existing trace operations, prompt reader | Use revision-pinned evidence; separate reconstructed evaluation from train-mode capture |
| Captured update | `model_debugger_capture.py`, `model_debugger_frames.py`, `CapturedReplay.tsx` | Current record contains one probe, not arbitrary later queries; add explicit chosen-window variant and missing bounded Q/K/V and MLP evidence |
| Initialisation | `training/loop.py` saves step 0 before updates | Explicit worker-owned initialisation-only boundary; no race with browser Pause |
| One-step sessions | `training/one_step.py`, `OneStepStages.tsx` | Current mutable session is in memory and never saved; cannot call its result a persisted continuation |
| Durable tiny progression | RunStore, worker, full checkpoints and continuation | One committed update and its capture, request identity, stop boundary, complete optimiser/RNG state and bounded storage |
| RAG retrieval | `knowledge/retrieval.py`, `retrieval_types.py`, `projection.py` | Current scratch assumptions are 32 coordinates/64 characters; additive provider policy for real MiniLM 384D evidence |
| Pretrained reader | `examples/embeddings/minilm/reader.py`, reviewed isolated runtime | Inference-only bounded child integration, configured verified local assets, old receipt compatibility |
| RAG visuals | `features/knowledge/Projection.tsx`, rank/vector/context linkage | Optional 3D; shared chunk/rank comparison, not comparison of coordinates from incompatible encoder spaces |
| Recorded chat | `chatHandoff.ts`, `RecordedChatConsent.tsx`, microscope receipt | Explore's separate IDs-only handoff is weaker; unify consent/revision checks and keep full original reply visible |
| Reply lifetime | Tab-memory receipt, expiry and revocation | Deliberate bounded export/import with imported-evidence label; no silent private history persistence |
| Inference resources | Native Chat token times, RAG process CPU timing, hardware probes | Real request-stage wall/CPU/RSS observations, concurrent-process scope, missing final samples after cancellation |

The default tiny preset today has two layers, two heads and width 64; the new
one-layer/head width-8 recipe is distinct. Native settings permit width 8 and
context 16. Saved `config.steps` controls the numerical learning-rate schedule;
the new tiny experiment selects its immutable horizon before initialisation.

The debugger currently accepts only supported full CPU checkpoints with another
scheduled update. Its claim TTL is 120 seconds and its immutable record fixes
one probe. A manual example must not be called the recorded next batch. New
tiny captures must retain the evidence from the actual persisted update rather
than quietly running a second update on a clone and claiming it was the first.

## Route inventory for the batch

This is a source inventory, not evidence that every state was manually tested.
Keep the broader lab-sf8.1 audit open until its all-route learner review is done.

| Route family | Role and batch treatment |
| --- | --- |
| Datasets list/detail and data viewer | Source selection and preparation provenance; link into the guided example |
| Tokenisers list/detail/compare | Frozen vocabulary, IDs and fitting history; retain original tools |
| Train/settings, lesson and experiments | Add explicit tiny-lab entry; ordinary training stays available |
| Runs list/detail/compare, one-step, timeline and experiment detail | Actual saved state and continuation; distinguish temporary sessions |
| Learning path | Main entry to the shared lesson and next action |
| Explore, microscope and Chat | Shared bounded original-example/reply context with exact revision checks |
| Knowledge-base lab | Extend released stages and original evidence; no separate replacement lab |
| Embeddings corpus/inspect/evaluate | Existing scratch model training/evaluation; base MiniLM RAG does not imply adaptation shipped |
| N-gram lab | Keep its counting-model lesson; link the neural journey as a comparison |
| Recorder | Unchanged; isolated Outpost contract remains |
| Downloads/tasks and task detail | Explicit model preparation and work status; no automatic installation |
| Storage and Settings | Preserve data/access settings; clarify lesson storage and deliberate clearing |
| Guides/source, Map and Resources | Update navigation, manual reproduction and terminology as each part ships |
| Root redirect, missing route and route-error boundary | Preserve existing useful recovery paths |

Each touched route must cover loading, absent source/model, private refusal,
unsupported model, stale revision, unavailable capture, expired tab context,
cancelled work and successful return navigation as applicable. New ordinary
navigation performs no training or generation. This inventory is the starting
point for implementation tests, not a checked-off user-comprehension claim.

## Parallel read-only audit

A focused second agent inspected pretrained RAG and Chat. Its findings informed
the design: reuse the reviewed base reader independently of unfinished
adaptation; preserve existing canonical receipt bytes; do not compare 32D and
384D PCA positions as one space; unify the secure chat receipt instead of
extending an unpinned live cache; distinguish token-compute sums from wall time.
Existing local MiniLM asset directories were found, but contents/runtime must
still be verified before any integration test uses them.
