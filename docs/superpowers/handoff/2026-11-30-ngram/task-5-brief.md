# Task requirements

### Task 5. Make the live lesson usable in the app

- [ ] Add `web/src/features/ngram/NgramLab.test.tsx`. Run `pnpm test -- NgramLab` red. Test the normal actions with realistic HTTP responses: no work on mount, fit progress and cancel, saved selection/reload/export/delete, zero-count candidate, seed and exact-ID continuation, Stop, stale replies on model switch, scoped private consent, solo and paired measurements on one digest. Cover loading, empty inputs and models, individual damaged/unavailable choices, errors and retry.
- [ ] Build `web/src/features/ngram/{NgramLab,FitModel,InspectCounts,HeldBackScores}.tsx`, `api.ts` for typed job/results, and `ngram.css`. Use `app/routes.tsx` for `/ngram` and `/ngram/:modelId`. Link from `features/train/TrainScreen.tsx` and `features/learn/LearningPath.tsx`. Use existing dataset/tokeniser/placement queries, saved GPT runs/steps and readiness filters. Link to the existing `/train?dataset_id=…&tokeniser_id=…&token_location_id=…` form; opening it leaves starting the run to the learner. Provide specific source/provenance remedies, the actual resource ceilings and fit summary.
- [ ] Bind accessible visual steps to the saved model: fit versus lookup, prompt tokens with retained suffix, count and added mass with a common denominator, and probability bars with readable numeric values. Offer a way to select **any** vocabulary ID, including unobserved/off-chart tokens. Show spaces/newlines visibly. Use `TokenStrip`, `BarList`, `usePrivateModelConsent`, `streamPost` with abort, and `StateViews` where they fit. Retain generated IDs exactly across inspection and continued work. Expose the adjustable generation token budget, its measured maximum and Stop. Sampling controls affect sampling only. In paired scores show three explicit policy labels, shared target count/range/digest, fingerprints, reference run/step and per-target examples. Explain nats, perplexity, limitations and randomly sampled GPT run charts beside the values.
- [ ] Use local design tokens, semantic controls, live status and numeric/text alternatives; ensure focus survives completion/deletion/errors. Keep cancel usable while polling, ignore late jobs when selection changes, clear private results on model change/reset. Add an `ExplainPanel` topic using actual fit, add-k and scoring regions from `ngram/core.py` and `ngram/evaluation.py`. Put the region markers, matching `source/excerpts.py` titles, and `web/src/api/types.ts` names in this same task so both applications stay buildable. Run `pnpm test -- NgramLab` and `pnpm typecheck` to green.


## Global constraints

- Use branch `claude/friendly-edison-ja2seg`, local tools, temporary test data and the installed environments. Preserve the owner's running lab. The controller runs repository gates, makes small explicit-path commits after green checks and records independent reviews.
- The shipped surface is the N-gram lab. Existing GPT algorithms, training charts, Explore, scripted Chat, model-kind discovery and Outpost keep their current contracts. No new packages or remote calls.
- All measured results come from the chosen artefact and inputs. Label worked arithmetic, use British spelling and sentence case, register new teaching terms, match both themes and support keyboard use at 390 px.
- Navigation and selection may read metadata. Training, continuation, evaluation, export and deletion require an explicit action. Validation IDs never enter a fitted count table.


## Exact decoded continuation

Render the service's decoded text contract, never concatenate per-token display
labels to reconstruct an answer. Byte tokens can split a Unicode character.
Preserve the original prompt and exact sampled IDs for subsequent inspection
and continuation; do not re-encode the displayed continuation. Include the
service's split-byte Unicode regression in a UI flow.

## Integration with the reviewed teaching interface

The code-context and colour work is now committed in `a98a652`. Use its existing
`ExplainPanel`, source disclosure and theme tokens. Each new explanation that
links an excerpt must also have an accurate entry in
`web/src/content/explain/contexts.ts`: the learner's action, where the operation
runs, its input, operation, output and what uses that output next. Keep the
plain-language explanation and visual arithmetic visible while the source can
be folded. Do not add a second source renderer.

Model selection and navigation may load metadata only. Inspection, fitting,
continuation and evaluation need their own explicit actions. Preserve a saved
model's unavailable/error entry so the learner can understand and remedy it;
do not silently remove damaged choices. Do not reconstruct output from the
labels used to make spaces and individual byte tokens visible.

The current palette gives routes outside the six main sections a utility
accent. Add the planned Train and Learning path links without changing the
existing six-step navigation contract. A route link opens the lesson; it does
not start a fit or a GPT run.
