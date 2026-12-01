# Measured training progress — lab-g3c.12

## Implementation and scope

- The lazy Model microscope **Training measurements** view uses the verified current selection and optional comparison save. Reused Runs charts show their exact chosen x coordinates and keep measured points at their original steps. The keyboard readout labels nearby points at their actual steps. The ordinary initial save has no loss or update metric. Its exact count of processed input positions is zero. The snapshot at step 2 can show a later evaluation at step 3. A Runs link returns to the latest available saved step for the same run.
- The saved-step overview distinguishes training batch loss, sampled training evaluation and held-back evaluation. It derives finite GPT perplexity with the original loss scope, shows the recorded learning rate, gradient norm and clipping threshold, and counts explicit retained input positions. The phase and hardware views retain asynchronous sampling and interval scopes. Raw numeric rows omit generated text. An old record missing token counts stays unavailable. New GPT rows record `input_tokens`, `step_duration_s` and the `grad_clip` used by the step. Epoch labels come from actual epoch rows. The live remaining-update-work estimate takes 2–5 contiguous positive durations, expires after 15 seconds without another update, and excludes evaluation, saving and pauses. The saved-step observations and derived comparisons are available for native GPT in this view.
- Train has the default-off **Measure weight updates** switch for resolved CPU GPT. Estimate and admission enforce 64 MiB of extra array payload. Runtime checks the optimiser's unique dense contiguous FP32 arrays before allocation. The FP32 before buffer and one partitioned FP64 scratch supply a full-model L2 distance across before and after one native AdamW operation. Tied parameters count once. The same scratch holds two bounded FP64 chunks and the scalar result. Saved optional fields are `weight_update_norm` and `weight_update_measure_s`. A non-finite result gets `weight_update_unavailable: "non_finite"`. Logging phase timing includes this work in the optimiser interval if enabled. The memory estimate accounts for actual array payload and labels allocator overhead separately. MPS and CUDA weight-movement recording are currently unsupported.
- `GET /api/system` now reports no-store activity snapshots using the existing training slot/queue and dedicated worker/task registries. `activity.inspections` carries occupied counts for debugger, projections, token frequencies and prompt. Active computation, cancellation settlement and claim verification stay counted until the owning worker or claim releases. A ready idle receipt contributes zero. The additions expose only states and counts. The existing active-run ID stays available for callers. The aggregate covers training, queue, task board work, pending downloads, N-gram work, Recorder activity and the named inspections. Each register has its own lock, so this is a status sample.

## Measured evidence

The browser used a fresh disposable CPU server with authored orchard log text, Character tokeniser, seed 71 and three actual updates. The retained saves were full checkpoints 0 and 3 and snapshot 2. At snapshot 2, the update logged batch loss 3.5114493370056152 nats per token, gradient norm 2.4406428493965575 with clipping limit 1, learning rate 0.0009750000000000004 and weight movement 0.08327692403205808. Each batch processed 32 positions, for 64 through the snapshot. The only evaluation was at step 3 and had held-back loss 3.4402326107025147, so perplexity was 31.19421343235161. No browser request left the disposable lab, and no relevant console errors appeared.

Receipt and four visually inspected screenshots are in
`/private/tmp/modellab-metrics-browser/model-training-measurement-dcd44-a-snapshot-and-a-final-save-chromium/`.
The screenshots show the actual step 2 and 3 comparison and keyboard-focused loss chart at 1440/390 px in dark/light themes. The authored browser test checked no horizontal page overflow at 390 px, selected-step changes, raw numbers, a recorded timing interval and navigation from Runs.

The separate CPU profile is `/private/tmp/modellab-metrics-native-proof.json`. On Darwin arm64 with PyTorch 2.15.0 and one thread, the model had 104,192 unique parameters and used 416,768 bytes for the before buffer plus 65,536 bytes for scratch. After one warm-up pair, seven control/instrumented pairs each ran 12 updates, alternating pair order. Steps 2–11 supplied each run median. The median pair medians were 3.196 ms ordinary, 3.879 ms measured, and 0.553 ms for the optional copy/reduction. The median paired change in update time was 0.536 ms. Median buffer setup was 0.223 ms outside the update intervals. Final measured and control parameters matched bit for bit. The independent float64 PyTorch norm from adjacent saved steps 11 and 12 was 0.03967392343805435, against 0.03967392343805457 from the native writer. These are observations of this CPU fixture. There is no accelerator profile.

## Terminal source for the teaching guide

A settled local run keeps update/evaluation rows in `DATA/runs/RUN/metrics.jsonl`. Hardware samples and optional phase interval rows are in the same run folder's `hardware.jsonl`. Give this Python fragment the path to the metrics file and the actual saved step that has an evaluation.

```bash
python3 - "$RUN_FOLDER/metrics.jsonl" 3 <<'PY'
import json
import math
import sys
from pathlib import Path

step = int(sys.argv[2])
with Path(sys.argv[1]).open() as stream:
    for line in stream:
        row = json.loads(line)
        if row.get("type") == "run.eval" and row.get("step") == step:
            loss = row["val_loss"]
            print(f"Saved step {step} held-back loss: {loss} nats per token")
            try:
                value = math.exp(loss)
            except OverflowError:
                value = math.inf
            print(f"Perplexity: {value}" if math.isfinite(value) else "Perplexity unavailable")
            break
    else:
        print(f"No evaluation was recorded at step {step}")
PY
```

Use ordinary GPT for that conversion. In the authored comparison above, changing the step argument from 3 to 2 shows the explicit missing evaluation at the snapshot. Viewer links go to the source and existing manual training procedure. Final Guide, glossary and README integration belong to root.

## Verification and freeze

- Focused server command including app, metrics writer, loop, named arrays, original starting-checkpoint paths, and debugger/projections/frequency job lifetimes had **96 passed**. A wider prompt-inclusive command had 66 passed and three explicitly in-progress prompt-reader regression tests red. Their owner was notified and is carrying the corrections in the separate prompt patch.
- Focused web command covering the new panel, exact association, freshness hooks, chart marker, Runs, Hardware, timing and memory estimates had **94 passed**. Web type check passed. The built app's dedicated Chromium journey passed with a disposable server. Browser tools were absent, so the repository's Playwright setup provided the normal entry point. The server and browser tests explicitly loaded the current source through `PYTHONPATH`.
- Scoped changes in the shared workspace, preserved in three separate patches. Independent review, release integration and full gates remain with root. The implementation/app/shell freeze applies in reverse-check against this current working source. Prompt, projections and token frequency changes are separate prerequisites.

| Patch or receipt | SHA-256 |
| --- | --- |
| `/private/tmp/modellab-microscope-metrics-implementation.patch` | `d461d811f7f76a258a1b16509e32e2de37e9ce002404622efb57208ef6a2fcfc` |
| `/private/tmp/modellab-microscope-metrics-app.patch` | `b3b14c2de424bed73e40a7f07960a64a036fe52c4903adc5895a253fdbab7250` |
| `/private/tmp/modellab-microscope-metrics-shell.patch` | `6c3f4737e4bf84336fc172467946f1065c839b2ceada9bde534957acf0ed0d59` |
| `/private/tmp/modellab-metrics-native-proof.json` | `5aedb59d2eb698f7af90476b8dc2377d12914014c919226fee2afc1c55709a97` |
| Browser `metrics-receipt.json` under the directory above | `89cef8953ed47f2cc3a9ccf731c8f308ff8294d9ba6ee589369b6240ee8a8d6c` |

## Frozen review source and exact verification

The frozen review source is `/private/tmp/modellab-metrics-review-source-8sd3az9i`. It starts from the prior prompt, token-frequency and projection browser freeze at `/private/tmp/modellab-prompt-browser-source.chSXDD`, with the implementation, app status and shell patches listed above applied in that order. The 40-file owned-source manifest is `/private/tmp/modellab-microscope-metrics-owned-sha256.txt` (SHA-256 `b3685cb4b8193ee4371c41136a02545b739b2d50d9ac79a8f7c5a7f1d5d9c585`). Its files matched the working source before the separate guide link was added. Verify it from the frozen root with `shasum -a 256 -c /private/tmp/modellab-microscope-metrics-owned-sha256.txt`.

The earlier browser freeze did not carry two adjacent job lifecycle test files. The frozen copy now includes those test sources for the combined server command. Their hashes are `b4e51a02f502e72b17dd00394d03e90c24ff8629195529126a8cb9b0b6f1f36c` for `server/tests/test_model_projections_jobs.py` and `0bdf0fdd06a02d9effed64418520d0ce268d1a20b841d42179d473bb7712d943` for `server/tests/test_model_token_frequency_jobs.py`. The owned manifest still matches.

From the frozen `server` directory:

```bash
set -o pipefail
PYTHONPATH=$PWD .venv/bin/python -m pytest -q -n 0 tests/test_app.py tests/test_weight_update_measurements.py tests/test_loop.py tests/test_memory_estimates.py tests/test_initial_checkpoint.py tests/test_model_debugger_jobs.py tests/test_model_projections_jobs.py tests/test_model_token_frequency_jobs.py --tb=short 2>&1 | tee /private/tmp/modellab-metrics-verified-server.log
```

From the frozen `web` directory:

```bash
set -o pipefail
pnpm exec vitest run src/features/microscope/metrics src/components/LineChart.test.tsx src/features/runs/RunCharts.test.ts src/features/runs/Runs.test.tsx src/features/runs/Hardware.test.tsx src/features/runs/WhereTimeGoes.test.tsx src/features/train/MemoryEstimate.test.tsx 2>&1 | tee /private/tmp/modellab-metrics-verified-web.log
pnpm typecheck 2>&1 | tee /private/tmp/modellab-metrics-verified-typecheck.log
```

From the frozen root, with local loopback permission for the disposable server:

```bash
set -o pipefail
PYTHONPATH=$PWD/server MODELLAB_METRICS_EVIDENCE=1 pnpm --dir e2e exec playwright test model-training-measurements.spec.ts --trace off --output /private/tmp/modellab-metrics-review-browser 2>&1 | tee /private/tmp/modellab-metrics-verified-browser.log
```

The frozen Chromium run produced a fresh receipt and four screenshots under `/private/tmp/modellab-metrics-review-browser/`. The preceding receipt and its values remain the source for the reported authored run, so the fresh timing values do not replace them.

The previous CPU profile can be repeated from the server directory with `PYTHONPATH=$PWD:$PWD/tests MODELLAB_THREADS=1 .venv/bin/python /private/tmp/modellab-metrics-native-profile.py`. The script writes the receipt path listed above.

## Separate guide link delta

The contextual guide link follows root’s catalogue registration. The two-file patch is `/private/tmp/modellab-microscope-metrics-guide-link.patch` (SHA-256 `f342d1b71dbb5aaecc5bbb30455f27a5e82601e5dd9a5f510bd43b915decacb4`). It applies forward to the frozen metrics source and in reverse to the current working source. From the working `web` directory, the link test passed with:

```bash
set -o pipefail
pnpm exec vitest run src/features/microscope/metrics/TrainingMeasurementsPanel.test.tsx 2>&1 | tee /private/tmp/modellab-metrics-guide-green.log
```

The same focused test failed for the absent link before implementation. Its red log is `/private/tmp/modellab-metrics-guide-red.log`.

## Correction round 1/5

The fix-only delta applies to the original frozen metrics review source plus the separately reviewed guide link. The final correction freeze is `/private/tmp/modellab-metrics-round1-source-f71ivtj8`. It preserves the pre-timeline panel at `/private/tmp/modellab-metrics-round1-pre-timeline/web/src/features/microscope/metrics/TrainingMeasurementsPanel.tsx` (SHA-256 `24fa9b62ab6e877c7479b1bafa29b79dc075cb5a81d4a88577626aff8eb5f373`). The timeline author added its readiness lines afterwards in the shared workspace.

- **Passive status.** Recorder activity uses its lock to sample running work, retained cleanup errors, journals and bounded read-only pairing records. Unverified marker state reports busy. The system route leaves recovery, ownership and capture manifests alone. The regression reproduced HTTP 409 for a foreign idle store and repeat recovery calls for an idle local store, then demonstrated stable file bytes, modification times, owner and cleanup state for repeated samples. A pending journal also remains untouched. The task count samples the same job registers as the Tasks list without loading descriptive metadata. `test_app.py`, `test_tasks.py`, `test_recorder_service.py`, `test_recorder_runtime.py` and integration job tests cover the change.
- **Exact return.** The Runs address carries primary and comparison steps back to the microscope, including step zero. Runs validates them against currently available saves. A direct visit uses the latest save. An explicit unavailable primary gets an unavailable note. An unavailable comparison leaves the valid primary link and shows a note. Runs tests and the Chromium journey cover the actual snapshot 2/comparison 3 round trip.
- **Independent speed.** The resource disclosure renders speed from update rows before the hardware request. Keyboard tests exercise empty and failed hardware responses. Chromium uses actual GPT update records and separately exercises an empty hardware response. The speed note identifies the measured batch-to-adjustment interval.
- **Measured zero.** Log rendering filters values it cannot plot. Keyboard and pointer cursors and text readouts use the recorded values. The reading explains when a value cannot be plotted. The zero readout and drawn dot counts are covered by the same focused chart test on both scales. Chromium also toggles both scales against the authored real loss rows.
- **Layer gradient scope.** The charts name the chosen parameter and attach gradients to the preceding update after any clipping. The histogram and table label that scope. An initial evaluation explains the absent preceding gradient.
- **Legacy limit.** A legacy update shows its configured limit explicitly and leaves actual per-update clipping unavailable. Native rows use their recorded limit. The shared historical chart marks a uniform measured limit, or an explicitly configured legacy-only reference. The updated panel test checks a legacy norm of 2 against configuration 1 without claiming clipping occurred.
- **Hardware details.** CUDA’s unreported utilisation has neutral wording or the writer’s reason when present. Successful utilisation names the whole device. GPU capacity text follows the existence of an actual capacity reference. The chart grid keeps narrow, expanded resources within the page after the speed chart was moved.

The 18-file fix patch is `/private/tmp/modellab-microscope-metrics-round1.patch` (SHA-256 `2aa99d1cf24b5043042aa7d2ad98a05fdfa9f60c10e321ddfdfbe9151393d853`). The exact changed-source manifest is `/private/tmp/modellab-microscope-metrics-round1-sha256.txt` (SHA-256 `aaa52306b381185e71ff0e708ea79f74c24a53528a6663fb8160fa5f73acb8e7`). Both were verified against the final correction source.

From the corrected frozen `server` directory:

```bash
set -o pipefail
PYTHONPATH=$PWD .venv/bin/python -m pytest -q -n 0 tests/test_app.py tests/test_tasks.py tests/test_recorder_service.py tests/test_recorder_runtime.py tests/test_model_debugger_jobs.py tests/test_weight_update_measurements.py -k 'not real_docker_topology_control_and_restart_cleanup and not loopback_outpost_protocol_through_fixed_shim' --tb=short 2>&1 | tee /private/tmp/modellab-metrics-round1-server.log
```

Result `142 passed, 2 deselected in 15.60s`. The shim uses a separate local-only permission for binding and passed:

```bash
set -o pipefail
PYTHONPATH=$PWD .venv/bin/python -m pytest -q -n 0 tests/test_recorder_service.py::test_loopback_outpost_protocol_through_fixed_shim --tb=short 2>&1 | tee /private/tmp/modellab-metrics-round1-recorder-loopback.log
```

Result `1 passed in 1.39s`. The real Docker topology test was excluded from this correction scope.

From the corrected frozen `web` directory:

```bash
set -o pipefail
env -u FORCE_COLOR -u NO_COLOR pnpm exec vitest run src/features/microscope/metrics src/components/LineChart.test.tsx src/features/runs/{RunCharts.test.ts,Runs.test.tsx,Hardware.test.tsx,LayerStats.test.tsx,WhereTimeGoes.test.tsx} src/features/train/MemoryEstimate.test.tsx 2>&1 | tee /private/tmp/modellab-metrics-round1-web.log
env -u FORCE_COLOR -u NO_COLOR pnpm typecheck 2>&1 | tee /private/tmp/modellab-metrics-round1-typecheck.log
```

Result `102 passed` across 10 files. Type check exited zero.

From the corrected frozen root with local-only browser permission:

```bash
set -o pipefail
env -u FORCE_COLOR -u NO_COLOR PYTHONPATH=$PWD/server MODELLAB_METRICS_EVIDENCE=1 pnpm --dir e2e exec playwright test model-training-measurements.spec.ts --trace off --output /private/tmp/modellab-metrics-round1-final-browser 2>&1 | tee /private/tmp/modellab-metrics-round1-browser.log
```

Result `1 passed (9.2s)`. The colour environment emitted no warning in the final log. Four screenshots and the real training receipt are under `/private/tmp/modellab-metrics-round1-final-browser/model-training-measurement-dcd44-a-snapshot-and-a-final-save-chromium/`. The earlier narrow-resource overflow report is retained at `/private/tmp/modellab-metrics-round1-browser-overflow.log`. The passing run checked this at 390 px with the resource disclosure open. Earlier regression logs are `/private/tmp/modellab-metrics-fix-recorder-red.log`, `/private/tmp/modellab-metrics-fix-chart-red.log`, `/private/tmp/modellab-metrics-fix-ui-red.log` and `/private/tmp/modellab-metrics-fix-nav-layer-red.log`.
