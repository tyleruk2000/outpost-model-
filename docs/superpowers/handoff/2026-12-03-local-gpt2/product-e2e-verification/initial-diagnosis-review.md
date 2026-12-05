# Full E2E failures: read-only diagnosis

Inspected current log, existing failure artifacts and code only. No server requests, browser sessions, tests, process jobs, model jobs or source edits while the full suite is active.

## Confirmed stale loss-chart expectation (test39)

`e2e/lab.spec.ts` helper expectLossChartFromStep1To40 presses Home then expects Step1 Update batch loss. Actual artifact explicitly shows “Step0: Selected step. No measurement at this step.” LineChart.tsx maps Home to the first selected step; the ordinary native run now intentionally retains a valid starting checkpoint0. The chart correctly distinguishes that checkpoint from a measured update loss. This is a supported test correction: rename helper for0–40, assert Step0/no measurement after Home, ArrowRight and assert Step1/update loss, End and assert Step40/update loss. Keep reload/live measurement assertions intact; do not fabricate a loss at step0 or remove the actual starting checkpoint.

## Reset test44: confirmed busy refusal, exact owner not retained

The artifact records HTTP409 and UI error reset_busy with hint “Stop training, knowledge-base work, dataset jobs and downloads. Wait for the work to finish, then preview deletion again.” This matches reset_data.busy() inside the handler, rather than ResetMiddleware's distinct “Wait for other requests and tasks…” response. Thus an idle/revoke barrier refused; the artifact does not identify which predicate in _assert_idle or revoke_all was occupied.

The test creates an asynchronous sample dataset, then waits only until no runs have running/queued/paused status. It never waits for that newly created dataset to become Ready or dataset/task completion. Reset preview enumerates data and issues a token; it does not establish idle state. A genuine build/watcher/task can therefore correctly refuse reset even after a valid preview. Because the test submits deletion only once, later idleness cannot make its datasets-count polling succeed. This is a demonstrated readiness gap in the test, but the exact historical busy owner remains unproven from available artifacts.

After the suite settles, improve this test to await the created dataset's real terminal Ready state and no actual outstanding tasks before preview, then capture the deletion response body immediately. Do not weaken/reset-force the backend guard. If cleanup can legitimately outlive public terminal status, explicitly handle only bounded documented reset_busy retries using fresh preview/confirmation and retain each response; do not blanket-retry all409/errors. Any intentionally expected409 must be distinguished by the test from unexpected console/network errors rather than globally suppressing them. A scoped rerun is still required to establish the actual cause and fix.

## Embedding reset test22: insufficient response evidence

The test opens a separate resetter page, submits reset there, then expects the original corpus page to navigate to Settings. Existing error-context only captures the original page and its unchanged corpus URL; it does not contain the resetter's alert or reset response. A reset_busy409 or preview_changed409 could explain the absent reset event, but neither is established by this artifact. The exact reset response must be captured/asserted before the cross-tab navigation expectation, along with resetter error/screenshot on failure. The test already waits for completed published corpora but does not explicitly establish all reset-sensitive work is settled.

Do not change cross-tab reset semantics based solely on this URL timeout. After suite settlement, first retain reset response status/body and all public task/run states at the attempted boundary. Existing successful deletion should continue to produce the cross-tab navigation and missing-corpus checks; original-source preservation assertion remains required.

No evidence currently supports a GPT-2 backend regression or changing source3907d24. The freeze remains untouched. This diagnosis is not a passing-gate claim.

## Reviewed root test corrections

Accepted static delta in lab.spec.ts/embedding-corpus.spec.ts: Home now asserts exact step0/no measurement, ArrowRight retains step1 loss assertion, End retains step40; both initial and reload paths use the renamed helper. New dataset Ready and empty tasks are awaited before reset preview. Both reset requests install an exact POST response listener before the UI action and report its body if unsuccessful, before URL/count assertions. No backend guard changes, arbitrary sleeps, broad retries, error suppression or deletion waiver.

Nonblocking stale helper comment still says step1–40 instead of0–40; root notified. No reviewer tests/jobs during the root-targeted rerun. These changes correct the confirmed chart assumption and improve reset readiness/diagnostics; reset cause/resolution must still be judged from actual rerun evidence. A repeated409 body identifies the error class but cannot reveal the exact occupied subsystem without more evidence.

The first targeted rerun (root-reported) passed the chart and exposed a diagnostic-only reset issue: successful reset navigation/reload invalidated response.text before the unconditional diagnostic read. Reviewed narrow correction in both tests: read response body only when response.ok() is false; still assert success and retain original URL/count/post-reset checks. This avoids turning a successful reset into an artifact-read failure, without accepting any409. The helper comment now correctly says starting step0. Second targeted execution remains pending; do not yet label the reset readiness issue fixed.
