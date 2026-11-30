# Final fix wave

Base commit `9a0c04d`, branch `claude/friendly-edison-ja2seg`. The eleven groups in `final-review-findings.md` are addressed together. The controller owns the independent rereview, full gates, client rerun, commits and ticket disposition.

## Findings

1. **.28.82 — Run references.** Deletion checks the reference fields declared by each registered kind and validates the IDs on the published config. A present training provenance record must identify the same dataset and tokeniser. Missing required IDs, malformed records, mismatches and an unavailable kind return the structured 409 `run_references_unknown`. This uses only the published settings and the kind's declaration, so unavailable weights do not hide a reference. A registered custom kind with no lab reference fields can omit them. Older GPT configs with valid IDs and no provenance remain readable. Two synthetic dependency fixtures now supply both GPT IDs so they continue to exercise their original checks.
2. **.28.75 — Completion bodies.** Both completion paths run FastAPI's usual body validation on a byte-counted request stream. A declared excessive size is rejected before reading. Otherwise the crossing chunk is refused before it is appended to the JSON buffer. Earlier host/access and API-switch checks keep their precedence. Both paths return an OpenAI-shaped 413 with `request_too_large`. The 1 MiB limit bounds JSON input to parsing and tokenisation per completion. The lab tokenises the supplied history before truncating to a model window, so limiting the inference window alone cannot bound that preparation. The guide distinguishes this resource limit from the model's token limit and records the specific Python 3.60.0 client methods previously checked.
3. **.28.74 — Queued input preparation.** Both training and validation split waits check the original run ID and queue timestamp and whether this worker is closing. A stop followed by requeue of the same ID invalidates the old claim. Each split checks before opening, then the shared encoder's existing per-waiter cancellation takes over. If validation fails or is cancelled, preparation closes the training source it already opened. Regressions cover stop, shutdown and stop/requeue with a distinct interested waiter that goes on to receive its tokens.
4. **.28.83 — Cache measurement.** GPT's checkpoint description exposes its actual causal mask and position-embedding switches. The race records both laps' per-step `cache_used`, computed and reused positions, times and emitted IDs. It reports observed work, gives a timing ratio only when the first lap reused positions and the second was uncached, and explains two uncached runs or zero reuse. Unmasked GPT shows a disabled cache switch and can time two uncached laps. Sliding-window explanations use the actual position switch, and distinguish a measured drop from a request that never had a cache. Removing an old token can change deeper layers' inputs even without explicit positions.
5. **.28.84 — Neuron worker startup.** The build is published under the existing lock after the thread starts. A launch failure returns a recoverable 503, leaves no reservation to join, and permits an immediate retry. The test injects the failure specifically into the neuron thread, checks shutdown, and builds the same actual checkpoint successfully.
6. **.28.85 — Finite activation rows.** The streaming top examples still use half precision for ordinary rows. Every position of a retained incoming row is range-checked. Once a row needs the wider range, the pool switches to 32 bits, preserving the large value and any previous half-rounded values. The detail API reports `half` or `mixed` and the screen explains that earlier rows in a widened index may already have been rounded. Peaks remain separately stored at 32 bits and firing counts come from the unrounded activations. Storage dimensions, sampling limits and work limits are unchanged. Widened passage rows take four bytes per value, compared with the normal two. Version 3 invalidates v2 indexes, including any with overflow. The usual build action reconstructs them from the person's checkpoint and training data. A regression uses actual saved weights producing 70,000 at every position, writes a v2 index with overflowing half rows, and verifies every value in the rebuilt JSON response.
7. **.28.72 — Signed neuron projections.** Each table includes up to ten tokens of its own sign and explains an empty sign. Zero is omitted. The response retains signed values before display rounding. The caption, runnable snippet, help and guides describe projecting a unit of the MLP output column onto token scores. With the final norm enabled the projection centres the column, applies its learned scale and holds the positive divisor at one. Without the final norm it uses the raw column. This omits later computations. An earlier block of a GPT built without residual connections has no direct additive path to the final stream, and its detail and snippet say so. The tests independently construct signed projections with each norm setting and execute the generated Python against the inspection API.
8. **.28.73 and .28.86 — Lifetimes.** Encoder publisher removal compares the closing app's bus under the registration lock. A second app with the same data path keeps its registration. Neuron build errors carry the owning bus and the weights' path, device, inode and file times. A lost checkpoint still emits its failure event but does not retain an error for future weights. Reads check the current identity. Run invalidation forgets obsolete errors and shutdown releases the closing app's own errors, including when there is no build to join.
9. **.28.87 — Conditional teaching.** Embedding, Walkthrough and Layers help and the GPT source excerpts now qualify weight tying, visibility, normalisation, residual additions and order information. The norm uses the square root of variance plus epsilon before learned scale and shift. Surprise explains target visibility without predicting the checkpoint's measured loss. The neuron index counts positive activations as firing. Zero and negative values are included in “never fired”, and negative activations can still contribute to the MLP output.
10. **.28.88 — Joined bias names.** A sentence joining unchanged biases keeps the first capital and lowercases later part names. Individual labels retain their standalone capitals. A two-block mean-ablation regression checks both forms.
11. **.28.89 — Dangling downloads root.** An actual dangling directory link at the records root is exercised at startup. Downloads reports 503, the system endpoint answers 200 and the link target remains absent after shutdown. The new test passed before production changes, as expected for this coverage finding.

## Changed paths

- Guides: `docs/adding-a-model-kind.md`, `docs/chat-and-generation.md`, `docs/concepts/kv-cache.md`, `docs/concepts/neurons.md`, `docs/glossary.md`.
- Lifecycle, input and references: `server/modellab/app.py`, `server/modellab/datasets/encoded.py`, `server/modellab/openai/routes.py`, `server/modellab/training/runs.py`, `server/modellab/training/worker.py`.
- Inspection, teaching code and snippets: `server/modellab/inspect/neurons.py`, `server/modellab/inspect/routes.py`, `server/modellab/kinds/base.py`, `server/modellab/kinds/gpt_kind.py`, `server/modellab/model/gpt.py`, `server/modellab/model/sampling.py`, `server/modellab/snippets/templates.py`.
- Server tests: `server/tests/test_access.py`, `server/tests/test_dataset_builds.py`, `server/tests/test_downloads.py`, `server/tests/test_encoded.py`, `server/tests/test_experiments.py`, `server/tests/test_kinds.py`, `server/tests/test_neurons.py`, `server/tests/test_openai_api.py`, `server/tests/test_queue.py`, `server/tests/test_snippets.py`, `server/tests/test_storage.py`.
- Web API and help: `web/src/api/types.ts`, `web/src/content/explain/explore.ts`.
- Explore: `web/src/features/explore/InferenceView.tsx`, `web/src/features/explore/Neurons.tsx`, `web/src/features/explore/Panel.tsx`, `web/src/features/explore/StepThrough.tsx`, `web/src/features/explore/SwitchOff.tsx`, `web/src/features/explore/Attribution.test.tsx`, `web/src/features/explore/Neurons.test.tsx`, `web/src/features/explore/StepThrough.test.tsx`.
- This report: `docs/superpowers/handoff/2026-11-29-deeper-look/final-fix-wave-report.md`.

## Focused checks

Server commands ran from `server/` using the existing Python 3.15.2 environment. Each invocation used its own private pytest base directory. The selectors below name the exact red and green runs. Browser interaction checks used the project's local Vitest component harness.

```sh
.venv/bin/python -m pytest -q --basetemp=/private/tmp/wave-red1 tests/test_dataset_builds.py tests/test_access.py tests/test_downloads.py tests/test_encoded.py tests/test_neurons.py -k 'required_and_recorded or completion_body_bound or dangling_downloads_records or shutdown_releases_only or thread_start_failure_leaves or large_finite_activations or projection_keeps_only or step_saved_again'
.venv/bin/python -m pytest -q --basetemp=/private/tmp/wave-red2 tests/test_encoded.py -k abandoned_queued
pnpm --dir web exec vitest run src/features/explore/StepThrough.test.tsx src/features/explore/Attribution.test.tsx -t 'reports measured work|capitalises only'
```

The first run reproduced sixteen failures and the expected passing filesystem regression. The second reproduced all three abandoned-wait failures. Both UI checks reproduced the reviewed failures. Repeating these server groups with the production fixes and the custom-kind checks passed all 22 in 4.50 s. The early wider server run passed 490 in 35.47 s. The additional real-stream, large-index, switch-note, failure-ownership, downloads and guide selections passed 26 in 4.39 s.

```sh
.venv/bin/python -m pytest -q --basetemp=/private/tmp/wave-final tests/test_neurons.py tests/test_encoded.py tests/test_openai_api.py tests/test_access.py tests/test_queue.py tests/test_dataset_builds.py tests/test_kinds.py tests/test_abilities.py tests/test_snippets.py tests/test_storage.py tests/test_switches.py tests/test_surprise.py tests/test_docs.py
pnpm --dir web exec vitest run src/features/explore/StepThrough.test.tsx src/features/explore/Attribution.test.tsx src/features/explore/Neurons.test.tsx src/features/explore/Explore.test.tsx
```

The broader server selection passed 514 in 35.68 s. The final rendered interaction selection passed 97 in 2.97 s, including the request flags for all three interactions on the unmasked checkpoint. The dangling-root test also passed separately in the targeted server selection. The final controller gates cover the entire server, web and browser suites. Existing hardware qualification and the owner's separate licence decision remain as recorded in the ledger.


The experiments test's two-argument input-preparation spy also needed to forward
the new optional cancellation predicate. The focused pre-fix run reproduced the
spy signature failure. After forwarding it, these checks passed.

```sh
.venv/bin/python -m pytest -q --basetemp=/private/tmp/wave-experiment-red tests/test_experiments.py -k both_runs_on_one_tokeniser
.venv/bin/python -m pytest -q --basetemp=/private/tmp/wave-last tests/test_experiments.py tests/test_neurons.py tests/test_docs.py
.venv/bin/python -m pytest -q --basetemp=/private/tmp/wave-custom tests/test_dataset_builds.py -k 'malformed_reference or required_and_recorded'
```

The pre-fix run reported one failure in 32.81 s. The second command passed all
84 cases in 19.55 s, and the final custom-kind and reference selection passed
all eight in 1.73 s. `git diff --check` passed. All fix-wave tests have exited.

## Pre-rereview web gate correction

The controller’s full server gate passed 1,921 cases with four skips in 131.02 s.
The web gate then returned 967 passing cases and two failed route assertions in
`src/app/App.test.tsx`, Learning path and Guides. Both rendered a route error
saying Vite denied `docs/glossary.md?raw`. These assertions read the actual
page headings. The denial occurred while loading the page module.

The installed Vite 8.4.0 source in `vite/dist/node/chunks/node.js`,
`isServerAccessDeniedForTransform`, checks both the cleaned file path and the
full query-bearing ID for a raw or URL transform. Vitest 5.1.2's
`resolveCachedImports` restores `moduleNode.file` for an out-of-root import.
That value has no query. When the importer came from the persistent transform
cache but the child needed a fresh transformation, the ID could therefore lack
the permission normally registered by import analysis. This explains why a
fully cold or fully warm run could pass.

The only additional changed source path is `web/vite.config.ts`. Its test
section now sets `fsModuleCache: false`. Each test invocation reruns Vite’s
ordinary import analysis. This handles the reader's genuine raw and URL imports
as individual assets change. Production build settings, dev-server filesystem
permissions, reader sources and route assertions are unchanged. This adds the
cost of transforming test modules again between invocations. The full corrected
web test command took 9.86 s.

Before editing, the config and route test were copied to
`/private/tmp/modellab-wave-reader-before/`. The unchanged route test has SHA-256
prefix `9cc264bfed04`; the original config has prefix `d52538358432`.
The ordinary isolated run passed 16/16. The following local reproduction made
the previously intermittent failure deterministic without editing the guide.

1. From the repo root run
   `VITEST_FS_MODULE_CACHE_PATH=/private/tmp/modellab-wave-reader-before/original-cache pnpm --dir web exec vitest run src/app/App.test.tsx`.
   The empty private cache was populated and all 16 passed in 1.98 s.
2. Look up the URL ending in `/docs/glossary.md?raw` in the private
   `_manifest-*.json` under `modules.client`. Move only its named transform
   file into the parent temporary folder, keeping all importer transforms.
   Rerun the same command against that cache. The unchanged two route tests
   reproduced `Denied ID .../docs/glossary.md?raw`, with 14 passed and two
   failed in 2.74 s. A later import in the run repopulated the child transform.
3. After the config correction, repeat that same single-file eviction and the
   same command. All 16 passed in 1.85 s, and the evicted transform was still
   absent afterward, confirming the test process no longer used that disk
   cache. `pnpm --dir web test` passed all 969 cases in 81 files in 9.86 s.
   The original failing gate and both reproducible runs are retained in the
   controller’s gate log and the private folder’s `isolated-red.log` and
   `same-miss-green.log`.

All verification processes from this correction have exited. The controller
retains the remaining web gates and the independent rereview.

## Scoped rereview correction .28.91

Reset holds the storage transfer lock while its task board checks the active
neuron job. Both recording a failed build and checking its saved error used
to hold the neuron lock while resolving checkpoint identity. That resolution
enters `RunStore._info` and takes the storage transfer lock.

In `server/modellab/inspect/neurons.py`, the worker now checks the checkpoint
outside the neuron lock, then records the failure only if it still owns the
job and the job has not been stopped. Status snapshots the observed error,
reads identity outside the lock, then checks the current record. It returns
an error for matching weights and publisher. It prunes a stale record only
if it is the same object it originally observed. The other neuron lock
sections use in-memory state, the local index path, the final local rename
or worker startup. None of those paths takes the transfer lock.

`server/tests/test_neurons.py` now exercises both orderings with events and
bounded waits. A real reset request holds storage while the failed worker
enters the storage lock through its real checkpoint lookup. Reset answers
HTTP 409 `reset_busy`. The worker then publishes its error, finishes and
makes the same error visible through the status endpoint. A separate read
pauses after seeing changed weights. While it waits, a retry on a later
replacement checkpoint records its own failure. The older request returns
without clearing the retry's error. This report is the third changed path.

The final two regression tests were also run against a private copy of
`server/modellab` from `git archive 973a2d9`. The commands below use `server`
for the absolute path of the working tree's server directory and `probe` for
`/private/tmp/modellab-91-reset-EDaOZJ`.

```sh
cd "$probe/original/server"
"$server/.venv/bin/python" -m pytest -q -n 0 --basetemp="$probe/red-storage-lock" "$server/tests/test_neurons.py" -k "reset_refuses_a_worker or status_check_preserves_a_newer_failure" --tb=short
cd "$server"
.venv/bin/python -m pytest -q -n 0 --basetemp="$probe/final-related" tests/test_neurons.py tests/test_reset_data.py tests/test_tasks.py
```

On 973a2d9 both tests failed in 9.70 seconds. The worker's bounded wait
expired, leaving its error absent from status, and the held status read
blocked the retry until its five-second timeout. Both fixtures shut down.
On the corrected tree all 82 neuron, reset and task-board tests passed in
19.98 seconds, including both regressions. The focused test processes have
exited. Full gates and the independent recheck are assigned to the controller.
