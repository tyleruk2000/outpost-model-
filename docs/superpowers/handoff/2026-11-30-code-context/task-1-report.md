# Task 1 — code in its application context

Implemented on the working branch. Independent review, browser checks against the running application and shared gates are coordinated by the root. The worker made no commits and changed no dependencies.

## What a reader sees

The 42 explanatory topics with excerpts now have a diagram beside the prose when the panel itself is at least 48 rem wide. Narrow panels stack the same labelled input, operation and output in reading order. Each diagram says what starts the work, where it runs and which part uses the result. A separately labelled illustrative example connects the operation to the source. The dataset example cuts a ten-character document into nine training characters and one validation character. The application map and the stack guide link are available beside the diagram. The guide explains the browser application in `web/src/`, Python in `server/modellab/` and saved data in `data/`.

Explanatory source is folded initially. Its summary includes the operation, line count, path and a plain description of where the Python lives. Standalone excerpts can also fold. They open initially because the reader has chosen the walkthrough, stage or code lesson. Selecting another marked line or excerpt opens the relevant code and centres the line in its own pane. An unsuccessful request keeps its visible error and retry control.

The local renderer recognises Python, shell, JSON, JSON with comments, JavaScript/TypeScript and common configuration syntax. Other text stays plain. It recognises strings across lines before interpreting comment markers. Colours are applied with React text and spans. The source is never interpreted as markup. The gutter sits outside the source code element. Reproduction and guide copy actions still write the original program or fence string. Long guide fences (12 lines or more) fold initially. Short commands stay visible. Following a link to a whole file opens it with its line-range or heading selection intact. That file has a disclosure too.

## Traced call paths

The server catalogue has 28 names. The 42 panel references use 27 of them. The typed context table covers all 28, including the optimiser that One step uses separately. The following paths are relative to `server/modellab/`. The examples on screen are illustrative and do not claim measurements from a particular run.

| Excerpt | Caller, operation and consumer |
| --- | --- |
| dataset_reader | `datasets/routes.py:new_dataset` starts a build. `datasets/build_process.py:read_files` calls `datasets/extract.py:extract` with the file bytes, format, encoding and column. The returned text goes to the configured cleaner. |
| dataset_split | `read_files` passes one ordinary cleaned document in a list to `datasets/store.py:split_texts`. The caller gives the two strings to the training and validation writers. Imported rows or stored boundaries can be retained when cleaning is off. The large-file streaming path has its own splitting implementation. |
| dataset_record | `datasets/records.py:SplitWriter` buffers passage rows and uses `_schema` for the Parquet writer/table. `datasets/export.py` and `datasets/export_read.py` also use the schema. |
| download_plan | `downloads/routes.py:plan` asks `downloads/records.py:plan` for a queue forecast. It calls `downloads/plan.py:forecast_queue` with remaining bytes, slots and estimated throughput. Unknown sizes or speed can leave forecasts empty. |
| storage_speed | The storage-location benchmark in `locations.py` calls `measure` on the selected folder. It times sequential reads and 128 short reads after creating the temporary file, removes it and reports speed and average random-read time. |
| archive_run | The archive/restore routes in `storage_routes.py` start a transfer. `storage.py:_transfer` stages and verifies the copy, installs it and records the active location before cleaning up. |
| char_tokeniser | `tokenisers/store.py:_train_on_dataset` obtains characters from the training split. Both the short route and the background path instantiate `CharTokeniser` with sorted characters. The encode route loads this vocabulary and calls `encode`. |
| bpe_train | `_train_on_dataset` obtains a bounded prefix of training text. `_start_watched_bpe` starts `tokenisers/bpe_process.py`, whose training function calls `BPETokeniser.train`. The watcher handles merge progress and the saved vocabulary. |
| bpe_encode | `tokenisers/routes.py` loads the chosen tokeniser for an encode request. `BPETokeniser.encode` splits the text into chunks and applies its previously learned merges to their bytes. Returned ids identify displayed pieces. |
| embeddings | `inspect/service.py:inspect` calls the loaded adapter. `kinds/gpt_kind.py:forward` runs the GPT with capture. `model/gpt.py:GPT.forward` calls `embed_tokens` and passes the resulting stream to its blocks. Position lookup is conditional. |
| attention | Each GPT block calls its attention module. It computes scores, uses the configured mask, combines value vectors, then returns a contribution, pattern and keys/values to the block. Captured patterns feed Explore and the attention timeline. |
| mlp | `Block.forward` calls an enabled MLP after attention. `MLP.forward` expands, applies GELU and projects to the original width. Neuron inspection reads intermediate activations. |
| block | `GPT.forward` loops over blocks and passes the resulting vector to the next block or final projection. Switches control residuals, normalisation and whether the MLP runs. Exploration can also run with targeted edits through the adapter. |
| unembed | `GPT.forward` calls `GPT.unembed` on its final stream. The sampler uses the last position. The logit lens in `inspect/service.py` also calls adapter unembedding on captured intermediate streams. Attribution uses separate component projections to explain the actual final score. |
| loss | When targets are supplied, `GPT.forward` calls `next_token_loss` for average cross-entropy. The training loop backpropagates the resulting scalar. `inspect/surprise.py` scores positions separately, a distinction explained on Surprise. |
| get_batch | `training/loop.py:train_gpt` obtains shifted input and target windows from encoded tensors or a token source. Both go to the model on the training device. Epoch sampling may supply starts. |
| optimiser | `training/loop.py:prepare_gpt_state` constructs the optimiser with `make_optimiser`. `update_weights` later sets the step’s learning rate and calls its `step` method. |
| training_step | `train_gpt` calls `training_step`, which calls `compute_gradients` and `update_weights`, reports loss and gradient norm, and uses the changed weights on the next batch. |
| lr_schedule | `train_gpt` calls `training/schedule.py:lr_at` with the step and run configuration. The worker uses the computed learning rate in the update and publishes it with the step. |
| evaluate | `train_gpt` calls `evaluate` at an evaluation interval and the final step. It measures both splits, generates a sample and returns the evaluation record. Saving a checkpoint is a separate conditional in the caller. |
| hardware_sample | The monitor’s `hardware.py:take_sample` calls its machine sampler, adds run/step context and publishes a hardware record for the run. The reading can include unavailable values. |
| timeline_align | `inspect/timeline.py:vocab_map` obtains a 2D map per saved step and calls `align` for non-reference frames. The browser receives coordinates for the selected tokens. |
| top_k | `model/sampling.py:generate` calls `adjust` on the last position’s scores. An active k limit masks scores outside the top k before temperature and probability calculation. |
| temperature | The second part of `adjust` returns a greedy distribution near zero or temperature-scaled softmax probabilities. `generate` passes them to `sample`. |
| sample | `generate` draws from cumulative probabilities and can then substitute a forced choice. The odds inspection displays a distribution. It does not need to draw a token merely to display it. |
| kv_cache | `generate` calls `_next_logits` with the sequence and optional cache. The helper computes the suffix or full window and returns scores plus computed/reused counts. The caller reports these with each step. |
| generate_loop | `chat/routes.py:reply_steps` calls `_steps` and the loaded adapter’s generator. For the GPT, `kinds/gpt_kind.py:generate` enters `model/sampling.py:generate`. Each step can be consumed as it appears. `openai/routes.py` shares reply preparation/generation when an external program uses the lab chat API. |
| chat_context | `chat/routes.py:prepare_chat` calls `chat_prompt_ids` to build script text, ids and segment boundaries. The Chat handler uses the boundaries for its context record and the ids for `reply_steps`. |

## Verification

Before implementation, the tests exposed missing context/disclosures, numbers mixed into source text and a selected-line geometry mismatch. The new Guide tests initially failed on absent highlighting/disclosures. The standalone fold test failed before the disclosure was extended there. The real-file One step test initially produced an unmarked forward-stage excerpt. The old matcher expected an assignment, while the current implementation returns the cross-entropy call directly. The corrected matcher identifies the call independently of the surrounding return statement.

The final focused command covered nine test files and passed 92 tests in 4.15 s on the working tree. The 58 source and walkthrough trace API tests passed in 3.88 s. The TypeScript check and `git diff --check` passed. Tests cover all topic contexts, source retrieval errors/retries, initial and toggled disclosure states, selection after source/line changes, exact displayed and copied text, CRLFs, multiline and escaped Python strings, hostile markup, guide deep links and standalone files. The existing Walkthrough test now distinguishes a displayed gutter number from an identically spelled Python literal in its large generated fixture.

```sh
pnpm --dir web exec vitest run src/components/{CodeExcerpt,ExplainPanel,ExplainPanel.retry,ReproduceThis}.test.tsx src/features/guides/{Guides,GuideMarkdown}.test.tsx src/features/{explore/Walkthrough,runs/OneStep,map/MapScreen}.test.tsx
pnpm --dir web typecheck
(cd server && PYTHONPATH="$PWD" .venv/bin/python -m pytest -q tests/test_source.py tests/test_trace.py)
git diff --check
```

For the Task 1 theme values, computed WCAG contrast for the five syntax colours ranges upwards from 6.58 on light code, 5.99 on light selected-line backgrounds, 8.88 on dark code and 6.70 on dark selected lines. The diagram label/background pairs are at least 6.35 in light and 8.90 in dark. Recheck the rendered pages when combining with Task 2.

The worker did not run a full build or a parallel browser gate. Native summary controls should be checked with Enter and Space in the root’s real-browser pass. Also check 390 px overflow, wide panel columns, highlighted row and gutter alignment, and guide source-range focus in both themes. The Browser plugin was unavailable in the worker’s tool list. Existing page smoke tests use Playwright.

## Changed paths for the isolated UI build

```text
docs/the-stack.md
server/modellab/source/excerpts.py
server/modellab/source/routes.py
server/tests/test_source.py
web/src/api/types.ts
web/src/app/tokens.css
web/src/components/CodeExcerpt.css
web/src/components/CodeExcerpt.test.tsx
web/src/components/CodeExcerpt.tsx
web/src/components/ExplainPanel.css
web/src/components/ExplainPanel.test.tsx
web/src/components/ExplainPanel.tsx
web/src/components/ReproduceBody.tsx
web/src/components/ReproduceThis.test.tsx
web/src/components/SourceCode.tsx
web/src/content/explain.ts
web/src/content/explain/contexts.ts
web/src/features/explore/Walkthrough.test.tsx
web/src/features/guides/GuideMarkdown.test.tsx
web/src/features/guides/GuideMarkdown.tsx
web/src/features/guides/Guides.test.tsx
web/src/features/guides/Guides.tsx
web/src/features/guides/guides.css
web/src/features/runs/OneStep.test.tsx
web/src/features/runs/OneStepStages.tsx
docs/superpowers/handoff/2026-11-30-code-context/task-1-report.md
```

The two new runtime files are `SourceCode.tsx` and `explain/contexts.ts`. The source renderer uses conservative lexical colouring. For example, text inside an f-string remains string-coloured. Plain text, Markdown source and other unrecognised languages retain their original contents. The feature introduces no network requests to third parties.

## Source-line correction

A direct source audit found that the scanner removed internal boundaries between overlapping BPE regions but originally served only the first line number. The first line after a hidden marker was therefore off by one in the gutter. In the checkout, `BPETokeniser.encode` was at line 187 while the original viewer computed 186. With root approval, the scanner now retains the actual row numbers for discontiguous regions and the API includes an optional `line_numbers` array only for those regions. Contiguous excerpts preserve their original response shape. The source viewer and One step matcher both honour the map and fall back to the start line plus index for older responses. The change to the shared `web/src/api/types.ts` file consists solely of the comment and optional `Excerpt.line_numbers` declaration.

The API regressions compare *every* displayed line in both BPE excerpts against the actual source file at its returned number. A component regression uses a gapped region to check selection and the gutter. These checks failed on the prior implementation. They pass on the working-tree source. An initial test rerun using the bare virtualenv pytest script still saw the previous API: the environment’s editable package points to `/private/tmp/modellab-reviewed-candidate-i15aadbx/server`. The successful server command above explicitly puts this checkout ahead of that snapshot. Other gates sharing the environment must specify the intended checkout too.

## Review fix 1 — keyboard focus while advancing the walkthrough

The two new Walkthrough regressions reproduced the independent review finding on the pre-fix code. In one, a reader folded the embeddings source and pressed Right from its summary. In the other, the reader advanced from the final embeddings step into a deliberately delayed block excerpt. Both failed their focus assertion, which reported the document body as the active element.

`web/src/components/CodeExcerpt.tsx` now retains the same native disclosure and summary throughout selected-line navigation. It reopens the source on selection changes without replacing the summary element. During a request for a different excerpt its label changes, the old code leaves the screen, and the loading indicator or retryable error is visible independently of the fold state. The source row is mounted and centred when the response arrives. Native toggling and the walkthrough’s existing arrow handling remain in place.

`web/src/features/explore/Walkthrough.test.tsx` checks two consecutive Rights from the folded summary, stable focus, reopening and file line 405 on the third embeddings step. A second test checks the same summary during a cache miss, the newly displayed selected line, and navigation back with Left. These are the only two runtime/test paths changed in this fix. The report itself is the third changed path.

```sh
pnpm --dir web exec vitest run src/features/explore/Walkthrough.test.tsx -t 'source summary'
# Before fix: 2 failed, both because focus moved to BODY.
pnpm --dir web exec vitest run src/components/{CodeExcerpt,ExplainPanel,ExplainPanel.retry,ReproduceThis}.test.tsx src/features/guides/{Guides,GuideMarkdown}.test.tsx src/features/{explore/Walkthrough,runs/OneStep,map/MapScreen}.test.tsx
# After fix: 94 passed in nine files, 3.95 s.
pnpm --dir web typecheck
git diff --check
```

TypeScript and the whitespace check passed. The pre-fix snapshot is at `/private/tmp/modellab-code-context-pre-fix1`. The red/green logs are `/tmp/context-keyboard-red.log` and `/tmp/context-keyboard-focused.log`. The root owns real-browser verification of this changed interaction and the original reviewer’s recheck. No commit or shared full gate was started here.

## Integration fix 2 — scope the dataset list and verify the loss program’s complete source

The isolated full gate at `/private/tmp/modellab-handoff-gates-0b8f85u7` exposed two assumptions in existing integration tests. A diagram adds a second ordered list to the dataset form, and a highlighted Python call spans multiple text nodes. Both user-facing checks now address the intended element.

**Candidate changes.** Copy the two-hunk change to `web/src/features/runs/Runs.test.tsx`. The loss-chart snippet fixture ends with a newline. For both pointer selections (steps 20 and 10), the test waits for the loss panel’s named “The program” region and compares its code element’s exact text content, including that newline. The same test retains its keyboard selection, unevaluated step, request-body and pointer movement assertions.

Apply only these two existing shared-workspace dataset changes to the isolated Task 1 candidate. The worker did not edit these files during this fix. Both targeted lines are also present in the supplied `/private/tmp/modellab-code-context-pre-fix2/` copies, which already include separate MCP work. Avoid copying whole dataset files.

- `web/src/features/datasets/NewDatasetForm.tsx`: on the single `<ol className="source-list">` for added sources, add `aria-label="Sources in reading order"`. This matches the section heading directly above it.
- `web/src/features/datasets/Sources.test.tsx`: in “requires express consent to the reported cap for a URL of unknown size”, change only `screen.getByRole("list")` to `screen.getByRole("list", { name: "Sources in reading order" })`. The expected cap is still `up to 2,000,012,345 bytes`. The disabled-before-consent check and exact submitted data remain intact.

```sh
pnpm --dir web exec vitest run src/features/datasets/Sources.test.tsx -t 'requires express consent to the reported cap'
# 1 passed, 21 unrelated cases skipped by the filter, 857 ms
pnpm --dir web exec vitest run src/features/runs/Runs.test.tsx src/components/{CodeExcerpt,ExplainPanel,ExplainPanel.retry,ReproduceThis}.test.tsx
# 51 passed in five files, 2.64 s
pnpm --dir web typecheck
git diff --check
```

The typecheck and whitespace check passed. An additional six-file run excluding only two new, concurrent MCP cases passed all 71 applicable tests in 2.73 s. Including those two cases at 13:53:05 produced 71 passes and two MCP failures in endpoint normalisation and search-text handling. Their owner was notified. Logs are in `/private/tmp/context-integration-fix2*.log`. The root owns the full isolated candidate gate. No commit or full gate was started here.

## Browser fix 3 — reopening a folded source during fast keyboard navigation

The real Chromium failure reproduced in a private copy of the frozen application with the original two-step GPT run data. At 1440 light and 390 light, the focused summary correctly said “Read the block code” after the switch to the first normalisation step. The native `details.open` property was false and the marked row was absent, still absent 700 ms later. The dark runs happened to keep it open in this reproduction. The timing of the native toggle event accounted for the differing outcomes.

Previously the native disclosure closed synchronously on activation while React learnt of the change through the browser’s queued `toggle` event. A rapid arrow key could therefore request an already-true React value and leave the actual disclosure closed. A focused regression dispatches the step change between the native fold and its queued notification. It failed on the old implementation with `expected false to be true` for the element’s `open` property.

`web/src/components/CodeExcerpt.tsx` now sets the native element’s open property directly on selection changes. The retained summary continues to own keyboard focus. The source body mounts for the open selection after the native element opens, so the marked row is measured in a visible pane. React does not control native open state from a later toggle notification. The only new test is the rapid-fold regression in `web/src/features/explore/Walkthrough.test.tsx`.

```sh
pnpm --dir web exec vitest run src/features/explore/Walkthrough.test.tsx -t 'pending toggle event'
# Before the correction: one failure at the native open assertion.
pnpm --dir web exec vitest run src/components/{CodeExcerpt,ExplainPanel,ExplainPanel.retry,ReproduceThis}.test.tsx src/features/explore/Walkthrough.test.tsx src/features/runs/OneStep.test.tsx
# After the correction: 72 tests passed in six files, 3.92 s.
pnpm --dir web typecheck
git diff --check
```

TypeScript and the whitespace check passed. The frozen candidate remained untouched. A private copy of its frontend was rebuilt with only the corrected component and checked against its own loopback Python server and temporary lab data. Chromium passed all eight combinations of 1440/390 px, light/dark and two block-excerpt states (cached, or held until the selected step and released 350 ms later). The cold cases assert visible loading and absence of stale code while the response is held. Every case verifies summary focus, native opening, the actual GPT line inside the pane’s bounds, Space/Enter folding, and ArrowLeft returning to the marked embeddings addition. The marked row measured 18 px high in each case.

Browser observations, viewport measurements and the four screenshots are in `/private/tmp/modellab-code-focus-probe-bhSgje/` under `before.json`, `after.json` and `marked-{1440,390}-{light,dark}.png`. Red and focused green logs are `/private/tmp/context-native-toggle-red.log` and `/private/tmp/context-native-toggle-focused.log`. The probe processes exited after verification. The root owns independent review and integration of the frozen fix.
