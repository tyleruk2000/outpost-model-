# Phase 4B implementation breakdown

[Model and calculations](scratch-model-brief.md) ·
[Worker, checkpoints and APIs](scratch-integration-brief.md) ·
[Train, Inspect and Evaluate](scratch-ui-brief.md)

These briefs use the approved scratch and integration design. Implementation
waits for the Phase 4A reviews and gates.

## Verified current seams and decisions

| Boundary | Existing seam and Phase 4B ruling |
| --- | --- |
| Corpus and fitting | Phase 4A exposes a frozen `PairBundle`, raw source/canonical passage and judgement records, `load_pair_bundle`, `eligible_candidates` returning ordered positive/negative IDs, and `inventory_passage_ids`. No schema expansion is needed for 4B. Preserve the approved rule that weak-heading provenance supplies positives only. Negative supervision must be explicit authored/reviewed grade 0, including within pinned heading bundles. Pass frozen text and identities into a bounded typed resolver. Tokeniser fitting uses only train-family material. Freeze exact retained training IDs, all per-query candidates and masks recoverable from their IDs, canonical labels/split digests and both RNG streams. Validation and final use the saved tokeniser; final is excluded from training-time evaluation. |
| Model | The registry's `ModelAdapter.forward` already allows an adapter without logits. Keep elementary PyTorch operations. The shared term “embedding table” still means token rows; a small optional interface returns pooled text vectors and trace. Encoder-only char wrapper reserves PAD after the existing char vocabulary, with UNK still 0. Strict own-kind checkpoint/tokeniser schema and 8,192-ID cap bound reconstruction. Character-prefix clipping is an explicit teaching limitation. |
| Queue and continuation | `TrainingWorker` admits, dequeues and continues from separate current call sites. Use one kind-aware resolver in all three and pass the prepared state through `TrainContext`. Preserve GPT evidence and existing single-slot queue, storage operations and disk guard. Verify embedding manifests and restore state before rewinding, rechecking on the actual selected file. An offline CLI uses the same worker and store in an explicitly selected working root, never a hidden second app queue. Shared app/CLI processes for the same root are outside the current in-process worker contract; the CLI examples use isolated roots. |
| Exact evaluation | Store the versioned loss/ranking evidence relevant to this kind with its exact saved weights before reporting. For scratch, show true contrastive batch loss in progress and bounded train/validation rank evidence with each save. Add a small kind-specific evaluation refresh event after commit. Exact step/revision verification governs the UI. The denominator is eligible known-answer queries; zero is explicit with a null rate. Display partial grades as partial. No nearest record or GPT `run.eval`, sample or token perplexity. |
| RunView and links | `RunView.tsx` currently draws GPT LossChart, Samples, Layers and a GPT-shaped checkpoint panel. Give the embedding branch proper objective copy and saved-step evidence. `CheckpointList.tsx` has direct Explore/Chat/One step links. Use supported Inspect/Evaluate links. Direct `Timeline.tsx` and GPT One step already have capability checks or type checks; make the unavailable embedding path point to the corresponding exact-step view. Keep archive, status, hardware, queue and deletion shared. |
| Loss Compare, Chat and Explore | `CompareRuns.tsx` fetches GPT `/losses` and plots validation loss, tokens seen, nearest samples. The RunList checkbox flow and direct Compare route should refuse a mixed or encoder GPT comparison, showing the real embedding comparison destination. The generic chart must never treat contrastive loss as NLL/perplexity. Chat's current `chooseRun` is unfiltered, and Explore defaults to a next-token screen. Use kind capabilities and route an explicit embedding ID to an explanation or its exact inspector. The existing server guards `require_generating`, `require_ability` and GPT library checks remain authoritative. |
| Acceptance | Run actual authored and approved pinned documentation scratch workloads on CPU. A fresh process reloads and resumes with the same next batch, dropout draws, loss and weights under the same environment. Check named and restored archive steps. The browser uses the existing Train/Runs/Embeddings flow with keyboard and 390 px. A NumPy exercise verifies the same actual trace; scores may stay flat or regress. |

The current Phase 4A implementation is still in progress and awaits review. Its final public
paths and names should win where they differ from provisional wording. The
one contract point to confirm with its owner is that `eligible_candidates`
never exposes merely weak provenance as negative supervision. Both trusted
authored and pinned descriptions retain their development-evidence labels.
Nothing in 4B requires reading sealed material, executing Outpost, downloading
a model, or building the later MiniLM and hybrid scoring stages.

Read-only planning only. No product code, model runs, network or runtime changes.
