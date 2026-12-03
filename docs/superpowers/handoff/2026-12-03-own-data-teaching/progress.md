# Own-data teaching ledger

Plan: [own data, RAG and training](../../plans/2026-12-03-own-data-teaching.md).
Base `b15066a`; prior teaching release is complete and live. Owner requested
the deeper review, then explicitly included training labs and RAG. Prior main,
parallel-agent, push and deployment authorisation persists. Preserve owner data.

## Pre-flight and rulings

- Embedding task owns `EmbeddingTrainForm`; training task owns Follow, short
  training and only a small Tiny readout if needed. RAG task owns Knowledge.
  Shared terminology/docs and joined tests belong to root.
- Local notes alone are not labelled embedding-training pairs. The current
  flat-folder path also supplies only one training family. Explain and link
  the existing import; do not silently invent labels or change training rules.
- RAG evidence must pin saved ranks/references/first-window fit. An old search
  or a missing receipt cannot be relabelled as the current question's evidence.
- This batch improves existing labs. The accepted Qwen pilot and pending
  product implementation remain separate, not a prerequisite for these fixes.

## Active tasks

1. `lab-sf8.13.10.2.1`, `/root/embedding_own_data_review`: own-data preparation,
   labels/readiness, corpus-first training and exact evaluation-to-inspection.
   Source audit found hidden label hand-off, one-family negative limitation,
   field-station-first copy and missing exact-pair inspection navigation.
   Bounded approach approved by root under the existing user-approved designs.
2. `lab-sf8.13.10.2.2`, `/root/rag_teaching_review`: units/limits, source results,
   selected passages into exact per-arm model input. Real disposable native
   baseline passed. Scope uses saved evidence only; no new backend features.
3. `lab-sf8.13.10.2.3`, `/root/training_teaching_review`: clear example/session
   provenance, actual loss reduction and saved prediction comparison. Five
   real baseline browser journeys passed. Original saved runs remain unchanged.

All implementers worked in private archives and returned frozen patches. Root
integrated them with strict applicability checks. Independent review approved
the embedding journey and training changes, including a correction aligning
human position numbers with the loss table. RAG review found a real distinction
between prepared inputs and confirmed generation, then an older Changed Note
attempt being eligible to confirm a new preview. Both corrections have passed
independent re-review, including exact preview identity. All three bounded
patches are approved. Root completed the joined gates, pushed the release and
verified the deployed screens and exact preservation of all 405 owner files.
See [release evidence](release.md) and [deployment](deployment.md).

## Documentation and follow-up

- Root added the own-notes → reviewed question/passage grades → training route,
  including a two-training-family folder example. Preparation alone does not
  supply targets for this embedding recipe. Pretrained or word retrieval can
  already search notes without new training.
- `lab-lf3.6` records the separate browser grading editor: exact corpus and
  immutable bundle versions, human-reviewed grades, family/overlap rules,
  private/final safeguards and real own-document training acceptance. Current
  scope keeps the existing JSONL import and does not claim the editor exists.
- Follow documentation now distinguishes recreating the next batch, selecting
  a passage, temporary training-copy calculations and fixed-weight prediction.
- RAG documentation separates search rank, manual selection, numbered reference
  and first-window fit. The scratch encoder has a fixed 64-code-point context;
  the 48-character/8-overlap preset fits it, while unknown characters can still
  occur. This is not a generic guarantee for other embedding models.
