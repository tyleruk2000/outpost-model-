# Knowledge-base sampling and elapsed times

Ticket `lab-djc.8` follows up the existing release with three presentation fixes.

1. Test the form and saved comparison summary for unset and explicit top-k with both providers. Use the same provider-specific default label in both places. The lab GPT uses all candidates when the limit is unset. Ollama receives no `top_k` option, so the running model's default applies.
2. Test that document preparation shows the elapsed time between the matching completed job's start and finish. Keep that job available for the active snapshot in the workspace after search starts. Opening a saved snapshot without a matching job shows the elapsed time as unavailable. Read the timestamps from `JobStatus` and leave the snapshot format intact.
3. Test actual and missing saved answer input timings. Display `measurements.input_preview_wall_ms` from the comparison with a description of its scope, including reading saved evidence, checking the model and assembling the input. Use milliseconds for short times and seconds from one second onwards. Keep the local source links and align the guide with the screen.
4. Run the focused tests and web gates, then exercise preparation, sampling controls and saved evidence with a keyboard at 1,440 px and 390 px in both themes. Use disposable data for the browser run.

## Changes

- `web/src/features/knowledge/Context.tsx`, `Answers.tsx` and `Teaching.tsx` share the default top-k label. The request continues to use a null field for an unset limit. Explicit values appear as numbers in the saved settings.
- `web/src/features/knowledge/Preparation.tsx`, `KnowledgeScreen.tsx` and `Work.tsx` display the elapsed time from the completed preparation job for the matching snapshot. The workspace keeps that measurement when another job starts. A saved snapshot opened without its job shows **Unavailable**.
- `web/src/features/knowledge/Answers.tsx` and `types.ts` read the optional comparison measurement and use the same elapsed-time units as preparation. The Developer view includes the original comparison measurements.
- `docs/knowledge-base-lab.md` and `docs/glossary.md` describe the setting and timing scopes. `web/src/features/guides/guideAssets.ts` adds the three exact local source files linked from the guide.
- `web/src/features/knowledge/KnowledgeScreen.test.tsx` covers both providers' unset and explicit limits, exact request bodies and saved settings, preparation timing after a later job, older evidence, zero and elapsed time units. `e2e/knowledge-base.spec.ts` compares the rendered timings against their recorded values and exercises sampling with the keyboard.

## Verification

- In `web`, the initial knowledge-screen regression run reproduced the old behaviour. `pnpm test src/features/guides/catalogue.test.ts src/features/knowledge/KnowledgeScreen.test.tsx src/features/knowledge/PromptEvidence.test.tsx` passed 32 tests after implementation.
- In `web`, `pnpm test && pnpm typecheck` passed 1,611 tests in 140 files and the type check.
- In `server`, `.venv/bin/python -m pytest tests/test_docs.py tests/test_knowledge_ollama.py tests/test_knowledge_workflow.py` passed 100 tests. It used the project's installed Python environment because the default package cache was read-only.
- The Browser plugin was unavailable. Playwright used built assets and a fresh local server with disposable data. The journey used real native search and generation. Ollama checks used the form with the connection unopened in Chromium and simulated provider responses in the web tests.
- In `e2e`, `pnpm exec playwright test knowledge-base.spec.ts --trace retain-on-failure --output /private/tmp/modellab-djc8-browser-review` passed the built-app journey and its source-link checks. It captured 24 screenshots across 1,440 px and 390 px in both themes, detected no horizontal overflow, framework overlays, console errors or external requests, and shut down its local server. This command also ran the production build.
- `git diff --check` passed.
