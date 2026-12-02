# Learning-first model workspace

This batch implements the first Tiny and Follow workflow, the Tiny operation course and reading modes for the general microscope. The [approved design](../specs/2026-12-02-learning-first-design.md) sets the wider acceptance criteria. The [implementation plan](../plans/2026-12-02-learning-first-workspace.md) covers this workspace. Pending independent review, whole-repository gates and browser results belong in the [release ledger](2026-12-02-learning-first-release-progress.md).

## Entry points and evidence

- `web/src/features/learning/{TrainingExample,ReadingModes,ReadingPlayback}.tsx` and `workspace.css` supply the shared training-window question, mode controls and reading-only playback. Both capture readers key the question by the selected occurrence. A different position gets a fresh guess and reveal. The same occurrence across modes keeps its local guess. The verified full decode is highlighted only when a one-piece-to-one-span match is available. Otherwise the pieces stay separately labelled.
- `web/src/features/follow/{FollowScreen,ArchitectureEvidence}.tsx` and `session.ts` open a verified window by default, retain a local pin and hold the original deadline through reading changes. The scheduled batch remains selectable. Exact stage evidence, prompt evaluation, chosen-window capture and generation keep their own explicit controls.
- `web/src/features/tiny/{TinyCourse,TinyEvidence,TinyTeaching,TinyRelationships,TinyVisualsTensor,TinyLaboratory,FunctionPlot,DescentIllustration}.tsx`, `TinyOperations.ts` and `tiny.css` provide twenty lessons on the real recording, the configured map, pins, native parameter and activation arithmetic, an approximate GELU curve, the expected-token loss curve and an independently labelled two-weight illustration. A checkpoint-only save opens the explicitly requested weight inspector. Capture reads verify the returned run, step and revisions. The parent evidence deadline expires the child and its pin.
- `web/src/features/microscope/{SavedModelLesson,MicroscopeScreen}.tsx` reuse the current verified model and compatible prompt observation. Switching presentation leaves loaded expert readers mounted and pauses active saved-step playback. A named microscope save links to Follow with run and step, plus the verified expected revision in navigation state. Opening an example still requires a deliberate action. Recorded Chat keeps its existing direct reader.
- The learner guide is `docs/inspect-training-update.md`. The normal-entry browser exercises are `e2e/follow-example.spec.ts` and `e2e/tiny-laboratory.spec.ts`.

## Coverage against the numbered brief

“Existing” identifies prior readers the batch reuses. Outstanding items are open acceptance work, including where a new learner must evaluate an existing interaction.

| § | Delivered or reused | Remaining evidence or work |
| --- | --- | --- |
| 1 Principles | Selected real passage, next-piece question, revealed answer, bounded source explanations. | Observe a first-time learner. |
| 2 Modes | Tiny, Follow and the ordinary microscope present existing evidence in three modes. Tiny has 20 direct lessons. | General Follow still uses its earlier 18 broad stages. Cross-route pins and universal operation-level deep links are incomplete. |
| 3 Overview | Existing saved dimensions, parameter counts and bytes. Configured architecture shown in Explore. | Configuration what-if preview and comparative scale lesson. |
| 4 Follow data | Local replay, pause, speed, previous/next, reset and selected occurrence. Existing separate prompt inspector. | One unified prompt and training-window course. |
| 5 Tokenisation | Verified IDs, repeated positions, whitespace, partial-byte fallback and fitting-reader links. | Cross-reader frozen-vocabulary frequency integration for every entry. |
| 6 Embeddings | Tiny selected token row and exact cell. Existing general projection, neighbours and saved-state comparisons. | Two arbitrary complete token rows side by side in the course. |
| 7 Position | Native per-feature embedding sum. Follow reports disabled positions. | Explicit repeated-occurrence comparison readout. |
| 8 Architecture | Tiny map links to actual arrays. General map uses saved switches and shapes. | Full active-operation highlighting and direct coordinate propagation across all general map components. |
| 9 Attention | Selected query/key graph, matrix and table, strongest full-row share including ties. | General multi-head side-by-side attention comparisons across lesson modes. |
| 10 Q/K/V | Selected Tiny feature, pre-update projection operands and native output. Existing Follow selected-head arithmetic. | An ordinary checkpoint alone has no input-specific capture. Full general projected-feature reconstruction needs more operands. |
| 11 Causal attention | Native Tiny query/key product, scale, mask and saved share. Existing Follow distinguishes training dropout. | General mask-disabled and head selections still depend on their own explicit reader. |
| 12 Weighted values | Tiny shows every source product and recorded mixture; Follow has the selected head’s post-dropout mixing weights. | A one-click selected feature handoff between every general reader. |
| 13 Feed forward | Actual feature graph, expansion/projection operands and native observed point on an approximate GELU curve. | Comprehension check on feature sharing across positions. |
| 14 Norm/residual | Population variance, epsilon, learned affine terms and matching residual additions, all from the fixed Tiny recipe. Generic map names switched-off paths. | Before/after normalisation distribution plots; fully captured arithmetic for arbitrary general builds. |
| 15 Output | Native shared output row and captured logits/chances. Existing expert generation and sampling readers. | Unified entry to a particular recorded Chat decision from arbitrary lesson sources. |
| 16 Examples | Next-piece reveal, reported source offset, piece occurrence, shifted target and existing batch reader. | Exercise alternate dataset preparation and batch-boundary cases with a new learner. |
| 17 Replay | Existing original Tiny capture and separate isolated Follow recording retain distinct provenance and explicit actions. | General historical saves without a capture can only offer an explicit new calculation. |
| 18 Loss | Selected chance plotted against the negative natural logarithm, native per-position and window mean loss, zero/unavailable handling. | Full comparative loss-curve view for arbitrary general runs. |
| 19 Backpropagation | Batch gradient, clipped value, chain rule explanation and hypothetical two-weight descent illustration. | No native per-edge backward derivative instrumentation in this batch. |
| 20 Optimiser | Selected cell, gradients, changed value, AdamW moments and existing correction/decay arithmetic. | Rate illustration uses plain gradient descent. It does not measure alternative AdamW updates. |
| 21 Evolution | Existing ordinary saved-state playback/metric comparisons; Tiny repeats on the same input. | Unified evolution across all requested statistics and saves. |
| 22 Heatmaps | Selected Tiny activations identify exact coordinates, source, shape, population extrema/mean and colour interpretation. | Per-family application-wide audit and whole-matrix comparison controls remain separately tracked. |
| 23 Terminology | Existing linked guides, glossary, local stage detail and selected-cell explanations. | Searchable three-level glossary inside every workspace. |
| 24 Layout | Existing map and inspector plus local modes, playback, narrow-screen piece controls and expanded Tiny figures. | Full-screen layout for every visual and independent keyboard/theme/mobile checks. |
| 25 Instrumentation | Reused original native capture. Browser reconstructs only verified operands. No new hooks or server instrumentation. | Operation-level backward capture needs a bounded design and parity checks. |
| 26 Verification | Focused mode/request/identity, shifted-target and arithmetic checks; updated two browser journeys. | Independent review, integrated browser results, and observed first-time learner exercise. |

The [whole-app visual inventory](2026-12-02-whole-app-visual-teaching-audit.md) and top-level release tracking cover adjacent routes. A completed mode picker does not close individual visual or human acceptance items.

## Verification

The focused command is `pnpm exec vitest run src/features/learning src/features/follow src/features/tiny src/features/microscope` under `web`. All 28 test files passed. TypeScript passed with `pnpm typecheck`. Edits passed `git diff --check`.

A separate in-memory PyTorch GPT used seed 13, vocabulary size 4, one block, one head, width 8 and context 4. The ordinary Tiny capture ran a single disposable update for input [0, 1, 2, 1] and target [1, 2, 1, 3]. The production browser reconstruction functions were run on every coordinate of 3 normalisation outputs, 3 additions and 5 projected arrays. All 496 cells were within 0.00001 of their native float32 recorded output. The largest absolute difference was 0.00000014380529012036902. The check created no catalogue run and used no live data.

The interpretability limits above remain open. No external learner has taken the exercise in this session.

## Independent review fixes

Independent review found that the general norm/residual lesson could replace the map's exact selected sub-operation, and that navigation between two linked saves could leave Follow's old picker or pending request alive. Tiny now carries the original array name through Learn, pinning and Inspect. Follow scopes the chooser and pending reads to the validated linked run, step and expected revision. Four regressions cover the final normalisation, MLP normalisation, second residual, and navigation away from a delayed read to a different pinned source. The focused workspace suite now passes **200 tests across 28 files** and TypeScript passes. The release ledger tracks the integration browser runs and review decision.

A final review found the feed-forward diagram's neuron selection stayed local while the common pin and inspector followed a different cell. The diagram now passes the selected native array and column into the workspace, including keyboard selection. A regression checks the pinned neuron, exact value, inspected column and selected diagram node. All 201 focused tests and typecheck passed. The independent reviewer reran four affected suites (30/30 passed) and confirmed all three source/coordinate findings fixed.
