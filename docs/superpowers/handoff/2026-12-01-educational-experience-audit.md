# Educational experience: code audit and deferred delivery order

Owner's 1 December brief is planning/Beads only. The separate small ZIP import is
explicitly authorised; none of the teaching integrations below is being built.
Read alongside the existing lab-sf8 epic and connected learning programme.

## Reuse and gaps

| Existing evidence | Reuse | Remaining gap |
| --- | --- | --- |
| `LearningPath.tsx` | Existing lessons and links | A connected journey rather than a lesson index |
| Microscope `ProcessDiagram.tsx`, `paths.ts` | Nine stages ending at update, descriptions and evidence | All 18 lifecycle stages with source/selection continuity |
| `MicroscopeScreen.tsx` | Run/step/compare/panel selection | Prompt and tensor draft clear on leaving their panel; shared bounded lesson state needed |
| `TargetReadout.tsx` | Real IDs, shifted targets, visibility mask and provenance | Carry the same selected example/position into later stages |
| `Walkthrough.tsx` | Trace keyed by run, step, input IDs, position and head | Distinguish reconstructed inference from captured training (including dropout) |
| `CapturedReplay.tsx`, `DebuggerPanel.tsx` | Nine immutable captured stages; explicit capture action | Capture currently belongs to mounted panel and expires; preserve bounded receipt through lesson navigation |
| `model_debugger_capture.py` | Real AdamW moments, clipping, bias correction, decay, adaptive update and float32 result | Connect selected weight arithmetic with the same visual coordinate throughout |
| `OneStepStages.tsx`, `UpdateArithmetic.tsx` | Detailed selected-weight calculation and isolated step-again session | Reuse presentation only when evidence identity matches; not interchangeable with immutable capture |
| `TensorReadout.tsx` | Real bounded values, statistics and differences | Explain each selected number's role and link it to the surrounding operation |
| `SavedPlayback.tsx` | Actual saved steps and gaps | Same numerical example before/after, with explicit reconstructed/historical distinction |
| GPT Tiny and short experiment | Two-layer/two-head Tiny; real 24-update lesson | Dedicated one-layer/head preset with explicit initialisation without training |

The ordinary GPT run requires at least one step; a starting save is optional.
The captured debugger discards temporary updated weights. Runs has a separate
mutable isolated step session and explicit full-checkpoint continuation. Designing
an initialise -> capture -> continue lesson must respect those different lifetimes.
A replay must never perform another optimiser step. Do not invent absent optimiser
state, old vocabulary construction evidence or historical activations.

## Deferred order and acceptance

1. Complete lab-sf8.1 route/state evidence inventory; this targeted code audit is
   input to that work, not completion of every deployed-page learner review.
2. Design shared lesson identity and evidence lifetime: source revision, tokeniser,
   model/checkpoint revision, exact input IDs, selected position/head/weight and
   captured iteration. Define the distinction between original source, training
   batch and inference prompt, plus invalidation and return-navigation behaviour.
3. Deliver the bounded tiny-model lifecycle and connected 18-stage shell using
   existing modules. Keep raw data -> preparation -> vocabulary -> tokenisation ->
   inputs/targets -> architecture/initialisation -> embeddings -> positions ->
   Transformer -> attention/feed-forward -> logits -> probabilities -> loss ->
   gradients -> optimiser -> updated weights -> post-training prediction -> inference.
4. Extend lab-sf8.2/.4/.5/.6/.8 for stage explanations, real calculations, generation,
   actual architecture and actual checkpoint comparisons. Use Beginner (default),
   Technical and Developer levels in place, preserving selection.
5. Run an authored tiny fixture from actual step 0 through one captured update,
   continuation, saved comparison and inference. Check numbers against source
   calculations and test with a novice; screenshots or automated tests alone do
   not establish that a person understands the lesson.

Every stage needs why, origin, actual input, operation, actual output, next consumer,
plain meaning, permanence and before/during/inference behaviour. Every major
operation needs an explained interactive diagram and matching table. Coordinates,
axes, tensor names/shapes, units, legends and sampling must be visible. Link token,
cell, head, neuron and weight selection to its numerical evidence.

Use actual embedding rows; matrix products and sums; Q/K/V, scaling, mask, softmax
and weighted sums; target probability and cross-entropy; actual optimiser moments,
learning rate and before/after weight. AdamW evidence must show AdamW, including
rounding distinctions. Preserve same axes or aligned projections where justified;
movement does not establish a learned concept. No fabricated intermediate saves.

Source excerpts and CLI steps are the Developer level, not the beginner's primary
explanation. Reuse existing tokens/layout, keyboard navigation, accessible raw
alternatives, desktop and narrow layouts. Missing/incompatible evidence explains
why and offers a deliberate next action; it must not silently substitute data.

## Screenshot-led later application patterns

The owner also requested RAG embeddings/evaluation/reranking, planner-workers-judge
and browser goal-navigation examples. Extend existing retrieval-pattern tickets;
add focused Agents-lab children for actual multi-agent and browser workflows.
Explain application orchestration separately from neural-network computation.
Show failures, resources and verifiable outcomes, not predetermined success ticks.

LangChain and LangGraph core repository licences were checked on 1 December 2026:
both MIT. A local example must not require hosted tracing, paid orchestration or
paid model APIs. Recheck pinned package/model licences when implementing. Framework
examples belong in an optional isolated standard-tools environment, preserving the
hand-written core. Outpost remains unchanged, offline and Ollama-only.
