# Task 5 report

The N-gram lab is available at `/ngram` and `/ngram/:modelId`. Train and Learning path link to the lesson. Opening either address reads saved headers and input choices. Fitting, inspection, continuation, scoring, export and deletion each require a learner action.

## Behaviour

- Fitting shows the training-only counting pass, short history, blank-line separators, smoothing, placement and measured resource limits. It uses the existing readiness queries. Unavailable datasets, tokenisers and storage locations keep a reason or a link to their source. A completed fit refreshes the saved collection. If the learner has since selected another model, their selection wins.
- Saved records show counting time, training tokens, unique contexts and pairs, file size, source, tokeniser and fingerprints. The lesson describes what the header reports and which actions validate all rows. An unreadable record is selectable and can be deleted with confirmation. Export downloads the validated bytes and displays server errors and retry in the lesson.
- Explicit lookup shows a prompt token strip with the retained suffix highlighted, observed and added counts, row arithmetic, the selected fitted probability and ranked bars with counts and numeric percentages. Any vocabulary ID is eligible, including a zero-count token outside the plotted candidates. For long prompts the strip shows the final 64 submitted tokens. The table lookup still uses the complete required history.
- Continuation presents seed, temperature, top-k, token budget and Stop. The learner can inspect any draw in the latest completed batch. Successive requests use the last four exact IDs, preserve the entire completed transcript’s IDs and apply the service’s Unicode-character text edit. Individual token labels never reconstruct decoded text. Editing the prompt starts a new sequence. Stop discards the unfinished batch; the previous complete text remains available. The UI states this when stopped. Private consent is scoped to the selected model; switching models or leaving the lesson removes its local text and consent.
- Held-back scoring supports the baseline alone and a selected causal GPT step. It displays all returned policies with history rules, mean loss in nats, perplexity, target range/count/digest, verified fingerprints and per-target examples. The lesson distinguishes this deterministic prefix from the random batches in Runs. A Train link carries this baseline’s dataset, tokeniser and placement. The UI screens recorded metadata for eligible choices; the server verifies the actual step and inputs on the explicit action.
- A delayed fit or evaluation status read does not disable cancellation. Retrying a failed status read checks the same job. A stopped, superseded or unmounted request cannot replace the current result. The three Explain panels use the existing foldable source display, contextual diagrams and actual Python regions.

## Changed paths

- `web/src/features/ngram/NgramLab.tsx`
- `web/src/features/ngram/FitModel.tsx`
- `web/src/features/ngram/InspectCounts.tsx`
- `web/src/features/ngram/HeldBackScores.tsx`
- `web/src/features/ngram/JobProgress.tsx`
- `web/src/features/ngram/api.ts`
- `web/src/features/ngram/ngram.css`
- `web/src/features/ngram/NgramLab.test.tsx`
- `web/src/app/routes.tsx`
- `web/src/features/train/TrainScreen.tsx`
- `web/src/features/learn/LearningPath.tsx`
- `web/src/api/client.ts` (GET-blob download through existing transport/error handling)
- `web/src/api/types.ts`
- `web/src/content/explain.ts`
- `web/src/content/explain/training.ts`
- `web/src/content/explain/contexts.ts`
- `web/src/content/explainGuides.ts`
- `server/modellab/ngram/core.py` (four excerpt marker comments)
- `server/modellab/ngram/evaluation.py` (two scoring excerpt marker comments; the separate Task 6 exported-model helper shares this file)
- `server/modellab/source/excerpts.py`
- `docs/superpowers/handoff/2026-11-30-ngram/task-5-report.md`

## Checks on 30 November 2026

The initial focused web test failed on the missing NgramLab component. The final `cd web && pnpm test NgramLab` passed all 13 interaction tests and `pnpm typecheck` passed. Coverage includes Unicode IDs 97, 195 and 169 across two continuations, non-BMP character-index edits, private consent, Stop, stale inspection/fit responses, cancellation during slow polling, retry of status without duplicating a job, damaged models, export error/exact bytes, deletion focus, and all three scores on one digest.

The broader focused web run included NgramLab, LearningPath, ExplainPanel and the Guides catalogue and passed 26 tests. A transient learning-path heading regression in the parallel documentation changes was corrected by the Task 6 author. From `server`, `PYTHONPATH=. .venv/bin/python -m pytest -q tests/test_source.py` passed 23 tests. The markers are `ngram_fit`, `ngram_probability` and `ngram_score`. No runtime algorithm changed in this task.

Independent review, the complete repository gates and the real browser journey are owned by the controller and Task 6. No owner data was needed for these focused checks.

## Fix round 1 of 5, 30 November 2026

All four important and three minor findings in `task-5-review.md` were addressed. The original files are under `/private/tmp/modellab-ngram-task5-pre-fix1`. Extra shared originals were copied there before editing. The new browser regression had no original.

1. The lesson, shell’s active run and hardware meter subscribe to `GET /api/runs?read_only=true` on the matched N-gram route. This existing route option reads metadata without disk measurement or saved-weight recovery. A pending placed run stays visible with a reason and a link to Runs. The server’s ordinary run list and detail still settle interrupted operations. Evaluation requires a settled record as before. Read-only run data has a separate cache key under the runs prefix, receives step/loss patches and refreshes on checkpoint, storage and run lifecycle events. The browser and server tests check the actual journal and external file bytes for pending publication, deletion and staging cleanup.
2. Keep model clears a failed deletion and its retry. The delete handler also requires current confirmation. Another deletion requires fresh confirmation.
3. A 404 with `ngram_job_not_found` releases the local busy state on polling or cancellation. The service’s explanation is displayed and a new action can start. A failed transport or transient status still retries the existing job. A late poll cannot adopt an old result after a cancelled request returns the terminal 404.
4. Count results wrap long token text, arithmetic captions and chart labels locally. At phone width each chart label has a full line above its bar and percentage. An actual 264-entry BPE trained on repeated letters produced the valid 256-byte piece with ID 263. Real Chromium inspected the saved model at 390 × 844. Each plotted label contained its ID and observed count, fitted its visible box on both axes and left the page exactly 390 pixels wide, including with keyboard focus on the long token.
5. The score text now relates four equiprobable choices to ln(4), approximately 1.386 nats per target, and perplexity 4. Only the paired result discusses the comparison of short and native context.
6. A selected tokeniser opens its own detail page. A dataset with no ready tokeniser offers the creation form.
7. The export retry control stays mounted through a retry and retains keyboard focus on a second refusal. A successful keyboard retry returns focus to Export model when the removed retry control held focus.

Changed in this round:

- `server/modellab/training/routes.py`, `server/modellab/training/runs.py`, `server/tests/test_ngram_evaluation.py`
- `web/src/api/queries.ts`, `web/src/api/events.ts`, `web/src/api/events.test.tsx`, `web/src/api/types.ts`
- `web/src/app/Layout.tsx`, `web/src/app/HardwareMeter.tsx`
- `web/src/features/ngram/NgramLab.tsx`, `web/src/features/ngram/NgramLab.test.tsx`, `web/src/features/ngram/FitModel.tsx`, `web/src/features/ngram/HeldBackScores.tsx`, `web/src/features/ngram/JobProgress.tsx`, `web/src/features/ngram/ngram.css`
- `e2e/ngram-readonly.spec.ts` (new, separate from the approved Task 6 journey)
- This report. No change to the Task 6 product or documentation files, source registry, or placement-recovery implementation.

Before the fixes, the server tests reproduced all three mutations on the read-only URL, and eight focused web checks failed. After the fixes:

- In `web`, `pnpm test NgramLab Layout.test HardwareMeter events.test` passed **62 tests** in 2.00 s, including 19 lesson interactions, and `pnpm typecheck` passed.
- In `server`, `PYTHONPATH=. MODELLAB_THREADS=1 .venv/bin/python -m pytest -q tests/test_ngram_evaluation.py tests/test_location_recovery.py tests/test_runs_api.py` passed **96 tests** in 16.27 s.
- In the isolated source copy `/private/tmp/modellab-ngram-fix-browser-leiflun7`, `PYTHONPATH=/private/tmp/modellab-ngram-fix-browser-leiflun7/server UV_NO_SYNC=1 pnpm --dir e2e exec playwright test ngram-readonly.spec.ts ngram.spec.ts --trace off` built the web app and passed **both real Chromium journeys** in 11.9 s. They used a temporary server, catalogue, dataset and checkpoint location. The recovery journey also exercised the ordinary Runs route after every read-only check. The first draft of the new fixture omitted required GPT settings; the final fixture supplied them and cleaned up its own records. The server shut down normally.
- `git diff --check` passed. The work is frozen for the scoped independent re-review and the controller’s full gates.
