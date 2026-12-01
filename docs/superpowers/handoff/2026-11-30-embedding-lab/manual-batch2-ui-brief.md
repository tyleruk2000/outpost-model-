# Manual learning Batch 2B: connect the terminal lesson to the screens

Implement after the Batch 2A CLI review is clean. The controller owns
`docs/run-a-training-lesson.md`, the guide catalogue/source allowlist, README,
glossary and other learner documents. The shared saved-Python disclosure from
Batch 1 remains available for numerical inspection. This increment explains
the complete practice workflow through the existing application.

## Owned interface and files

Create `web/src/components/RunTrainingByHand.tsx` and its focused test. Use
existing `LearningFlow`, `SourceListing`, design tokens and disclosure styles;
add a small scoped stylesheet only if necessary. Integrate into:

- `features/datasets/DatasetList.tsx`, `DatasetDetail.tsx`, `Pipeline.tsx`,
  `DatasetExport.tsx`.
- `features/tokenisers/TokeniserList.tsx`, `TokeniserDetail.tsx` and
  `features/learn/TokeniserLesson.tsx`.
- `features/train/TrainScreen.tsx`, `TrainingLesson.tsx`, `Experiments.tsx`.
- `features/runs/RunView.tsx`, `CompareRuns.tsx`, `ExperimentPage.tsx`.

Use their existing tests for wiring; do not rewrite entire pages. The Spark
agent currently owns backend dataset code only. Confirm with the controller
before touching any additional file. No API, source/example or documentation
changes, no new job or data operation, no dependencies, commits or subagents.

## Learner experience

The component accepts a small typed stage (`data`, `tokens`, `training`,
`comparison`, `export`). Its collapsed heading is **Practise this workflow in
Terminal**. It is initially closed and opening it performs no HTTP request,
training, installation or filesystem action. Use a native disclosure or the
existing accessible button pattern with normal keyboard focus.

Immediately inside, explain that this creates a separate sample-data practice
run on the lab computer; it does not automatically copy or reproduce the
currently selected dataset, tokeniser or model. The current stage's short
what/why/output text connects to what the learner is viewing. For tokens,
distinguish the temporary editable byte-pair lesson and the saved Character
tokeniser used for training. For comparison, distinguish different saved
steps of one run from two separately trained runs. For export, explain that
the evidence JSON is a record of results, not a dataset ZIP or model export.

Show a compact illustrated flow with the existing component: **Terminal 1:
server → Terminal 2: lesson client → Browser: inspect saved results**, with
an explicit purpose for each. The server does extraction and training; the
script calls its ordinary API. Use the guide's actual shell blocks for
first-time setup, Terminal 1 start and Terminal 2 invocation. Keep setup in
a nested disclosure so the first view stays short. Label each block by its
application and working directory, and include its own copy button with a
manual-copy fallback. The source strings must match the guide exactly,
including quotes, newlines and explicit loopback/network settings. Read the
current guide rather than inventing equivalent commands. Explain where to
paste the practice-folder path; it is not shared between Terminal windows.

Tell the learner that the script prints real IDs and saves `lesson.json`,
then point to the guide's evidence-to-screen table and failure/repetition
instructions. A source link opens the checked-in `examples/lab_lifecycle.py`
through the existing allowed Guide source view. The complete guide route is
`/guides/run-a-training-lesson`. For training and comparison also link to
`/guides/manual-training-requests`: it gives the exact JSON, estimate and
ordinary/paired-run requests, and explicitly starts extra runs only when
the person executes those commands. The controller verifies those commands.
Do not display invented IDs, numerical
improvements, model results or default execution in this disclosure.

Keep the existing primary action before this disclosure. Add only one copy
at a time to a page: avoid DatasetDetail plus Pipeline/export child duplicates,
TrainScreen plus TrainingLesson duplicates, or nested run panels. Add it at
the most relevant owner and account for active tabs. Preserve loading/empty/
error states. For run-specific pages show this GPT lesson only for GPT runs;
the scratch encoder's own manual route remains separate. On Train where a
kind is selected, scope it to GPT. For a generic empty foundation page it may
offer the complete practice lesson without a current selection.

## Verification

Pin first-open behaviour, stage-specific meaning, no network/mutation, exact
clipboard bytes and denied-copy fallback. Check source/guide links and no
duplicate disclosure through the relevant route fixtures. Test via keyboard
at 1,440 px and 390 px in both themes, with code scrolling inside its labelled
pane and no page overflow. Capture a representative desktop screenshot.
Use disposable data only for browser journeys; the controller has the real
CLI evidence and runs the combined gates. Report focused RED/GREEN commands,
owned hashes/diff, actual rendered states and any excluded route/reason at
`/private/tmp/modellab-manual-batch2-ui-report.md`.

This does not by itself finish every Batch 2 instruction: ordinary training,
estimate and paired-experiment terminal recipes are still recorded work in
the parent plan. Do not claim a whole-batch completion from this disclosure.
