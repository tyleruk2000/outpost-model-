# Task 28 checkpoint lesson

## Numeric endpoint, awaiting independent review

The new route `POST /api/runs/{run_id}/neurons/calculation` in
`server/modellab/inspect/routes.py` calls `server/modellab/inspect/neuron_lesson.py`.
It resolves the selected saved step with the existing run store, checks the placed
file even for a cached adapter, loads the GPT on CPU and checks its neurons ability.
The request owns its forward capture. It recomputes the selected block's attention
and actual residual and normalisation settings to obtain the MLP input. The response
includes the complete row, products, separate product sum, bias, actual linear
output, GELU output, run and step, retained tokens, model dimensions and flags.
The linear output can differ in the last digits from separately summing the products.

Commands run from `server/`, using the existing environment:

- `.venv/bin/python -m pytest -n 0 -xq tests/test_neuron_lesson.py` failed before
  implementation with the expected HTTP 404 for the new route.
- `.venv/bin/python -m pytest -n 0 -q tests/test_neuron_lesson.py` passed all
  17 cases in 4.62 s after implementation.

The oracle observes the linear layer's input/output and the following projection's
input in an ordinary full forward pass on a private model copy. It checks every
element within absolute tolerance 0.000001, at a snapshot and a checkpoint, across
all four combinations of residual connections and layer normalisation. Saved file
hashes, a shared adapter serving concurrent prompts, retained suffix bounds,
invalid requests, unavailable MLP/other kinds, nonfinite weights and a disconnected
placed checkpoint with a warm adapter are covered.

The runnable snippet, web lesson, documentation, browser verification and full gates
are pending. No commit or changes to the server environment.

## Numeric review fix, round 1

Independent review accepted the arithmetic and found that opening a cold adapter
under PyTorch inference mode created inference-only parameters in the shared cache.
The lesson now uses `torch.no_grad()` so the public lab API can differentiate the
same loaded model afterwards. A regression test opens the lesson first, loads the
same model through `Lab.load`, runs an ordinary forward and backward pass, checks
the embedding gradient and checks that every parameter is a normal tensor.

From `server/`, the new test alone
(`.venv/bin/python -m pytest -n 0 -q tests/test_neuron_lesson.py::test_cold_lesson_cache_preserves_backpropagation`)
first reproduced “Inference tensors cannot be saved for backward”. After the fix,
`.venv/bin/python -m pytest -n 0 -q tests/test_neuron_lesson.py` passed all 18
cases in 4.49 s. Awaiting scoped rereview.

## Learning path, tokenisation and runnable calculation

The controller approved numeric fix round 1 before this work. The calculation
endpoint and its tests are unchanged since that approval.

- `web/src/features/learn/CheckpointLesson.tsx` reads a selected saved step,
  prompt, retained token position, layer and neuron. The form defaults to the
  final token, first layer and first neuron. Editing a field clears the result.
  It explains empty runs, unavailable kinds, attention-only runs, missing saved
  steps, detached storage and query failures. The signed chart shows up to eight
  products by absolute size. The expandable table includes every input, weight
  and product at returned precision. Bias, actual linear/GELU output, normalisation,
  residual settings and the full layer's width appear beside the calculation.
- `server/modellab/snippets/{templates,routes}.py` adds `neuron_calculation`.
  `server/tests/test_snippets.py` executes the resulting standalone programs in
  another process, then compares all seven arrays/scalars with the endpoint within
  0.000001 absolute tolerance, using a full GPT and one without residual connections.
  The UI requests the exact retained IDs, position, layer, neuron and saved step.
  The existing `mlp` excerpt shows the real source on opening.
- `web/src/features/learn/{LearningPath.tsx,learning.css}` and
  `docs/learning-path.md` replace the illustrative values and ReLU toy, render the
  source Markdown with the shared Guides component, and connect all eight learning
  outcomes to an activity, observation, learner question, screen and guide. The
  network lesson includes the TensorFlow Playground resource.
- `web/src/features/tokenisers/NewTokeniserForm.tsx` defaults new work to Byte-pair
  and keeps Character available. `docs/concepts/tokens.md` records the actual
  character and BPE encodings of a space-prefixed prompt on the built-in sample.
  Direct training and the normal API independently produced BPE IDs
  `[260,321,334,513,44,266,97,102,195,169,33]`. Byte IDs 195 and 169 separately show
  replacement marks and decode together as é. Existing tokeniser files and mappings
  are untouched. Type declarations are in `web/src/api/types.ts`.

### Focused verification

- The new snippet cases first returned `snippet_not_found`. From `server/`,
  `.venv/bin/python -m pytest -n 0 -q tests/test_snippets.py tests/test_neuron_lesson.py`
  subsequently passed all 169 cases in 11.98 s.
- The new form/default and empty-lesson expectations first failed. The
  checkpoint component suite was red for the missing component. From the root,
  `pnpm --dir web exec vitest run src/features/learn src/features/tokenisers/Tokenisers.test.tsx`
  passed all 24 cases after implementation. These include a slow old prompt
  finishing after its replacement, empty/unavailable/error states, editing
  prompts, steps, layer/neuron/position, truncation and the complete table.
- `pnpm --dir web exec tsc --noEmit -p tsconfig.json` passed.
  `pnpm --dir web exec vite build --outDir /private/tmp/modellab-lesson.sp6yyP/dist`
  produced an isolated production bundle. The focused tokens guide source and
  excerpt check in `tests/test_docs.py` passed.
- With Browser plugin unavailable, used local Playwright Chromium against FastAPI
  on 127.0.0.1:43671, using temporary data. Verified the empty-run route, then
  trained a real 4-step GPT with two saved checkpoints, width 64, context 16 and
  the built-in sample BPE. On the built page, Tab/Enter calculated, opened the
  complete 64-row table, the MLP excerpt and the standalone snippet. Changing the
  prompt changed input 0 from 0.29410824179649353 to −1.1149513721466064 while
  its weight remained 0.03420097008347511. The page title and measured content
  rendered, console and page-error logs were empty, and no external request was
  attempted. Body and document widths matched the 390 × 844 viewport in light
  and dark themes, and 1,280 × 900 in light. Visually inspected all three captures.
  Disposable evidence and browser script are in `/private/tmp/modellab-lesson.sp6yyP/`
  (`lesson-390-light.png`, `lesson-390-dark.png`, `lesson-1280-light.png`, `check.cjs`).
  Stopped the temporary server.

### Integration

Ready for independent snippet/UI and curriculum review. Full integration gates,
the twice-run end-to-end suite and whole-catalogue checks belong to the controller.
The Learning path links to Part C's standard-tools and chat/generation guides.
Requested glossary coverage for bias, weighted sum, activation function, bandwidth
and UTF-8 from the controller.

## UI and curriculum review fixes, round 1

Independent review approved the snippet, measured mappings and the curriculum
apart from five findings. This round changes no server files or numerical results.

- **.28.26** The run picker now initialises once when the list arrives. New runs
  or checkpoints preserve the selected run, including its prompt and result.
  A deleted selection clears the experiment and asks the learner to choose a run.
- **.28.27** A removed saved step moves the selector to the latest retained
  step and clears the applied calculation together, keeping the typed prompt.
  A late reply from the removed step cannot restore its output.
- **.28.28** The measured byte-pair pieces and the prompt are enclosed in quotes
  in Markdown. Spaces inside those quotes are visible and the caption explains
  exactly which characters belong to the token.
- **.28.29** The introductory diagram now separates the weighted sum of products
  from adding the bias, before the GELU curve.
- **.28.30** A queued or running run with no saved weights links to its run
  page. A paused run links there to resume. An ended run links to Train to make
  another model.

Before the changes, eight focused UI cases failed and Chromium reported a painted
space width of zero for the measured tokens with IDs 260 and 321. After the fixes,
`pnpm --dir web exec vitest run src/features/learn src/features/tokenisers/Tokenisers.test.tsx`
passed all 34 cases, including completed and pending request removal, changed
run order, removal of the selected run, the opening diagram and the individual
run states. The TypeScript check and the isolated production build passed.

At 390 × 844 the actual Guides cells now painted both spaces at 7.234375 pixels.
A real second trained run produced run events while the learner compared the
first run. The original selection, prompt and measured result stayed in place.
Deleting temporary snapshots and refreshing the run list with a real run event
cleared the step-3 result and enabled calculation with the visible step 4, both
after a completed result and while a real HTTP response was delayed. A terminal
empty-state browser fixture linked to Train by keyboard. No page errors or
external requests. The browser evidence is reproducible with
`/private/tmp/modellab-lesson.sp6yyP/review-check.cjs` on the temporary lab.

A separate client deleting snapshots through the API currently emits no run
event. The deleting web client invalidates its own run list. An idle client
learns about the deletion on its next list refresh. This existing cross-client
behaviour was reported to the controller. The temporary server was stopped.
Awaiting scoped rereview of these five changes.

## UI review fixes, round 2

- **.28.31** A failed background run-list refresh now shows the error and a
  retry beside the last received list. The selected experiment stays mounted.
  The regression selects a non-default run, types a prompt, calculates, triggers
  a failed refresh, then retries successfully. During the failure and after
  retry, it checks the existing result and prompt; the non-default run is still
  selected. A separate test covers an initial error with no cached list.
- **.28.32** All no-weight branches now describe the current availability of
  saved weights. None infer that a run never saved any. Terminal runs retain
  the new-training action and active or paused runs retain their run-page link.

Before the fixes, the new refresh test failed and four terminal-state assertions
failed on the previous wording. Afterwards,
`pnpm --dir web exec vitest run src/features/learn/CheckpointLesson.test.tsx src/features/tokenisers/Tokenisers.test.tsx`
passed all 33 cases in 1.70 s. The TypeScript check passed. The adjacent
LearningPath suite could not collect because Vite denied the raw import of
`docs/glossary.md` in the shared Guides module. The controller and Guides owner
were notified. No server changes in this round. Awaiting scoped rereview.
