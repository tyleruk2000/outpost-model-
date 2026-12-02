# MiniLM and managed host integration

The private candidate uses current main `0173a3bbd183656da116e473f93e799f25c5ef96` with the exact 52-file host protection patch `b7aab241c6e94dc65b243300072295d2832f5f5a11326c22b346a8854dc13927`. The approved MiniLM code and browser candidate was `7b88ac9eed66be757062b34c07c8b4bd7e2c46101e3b69927d587ca9bec728c3`. Its delivery `ff81d5a1265fcfae462e3abfab67c5322cc2f241aefe7c33927a0e1c8e87c801` adds the handoff document.

The delivery patch is `minilm-host-integrated.patch`, SHA-256 `4378ec3f9fc8a2a6a19939cb1a9b68b02f62c87833c59540c12fc8b56ef0a33b`. The adjacent manifest gives all 53 predecessor and result hashes. Strict forward application checks passed against both the shared source and the private baseline. Strict reverse application check passed against the candidate. Applying then reversing the patch in a fresh private directory recovered every predecessor's exact bytes or absence. Shared source was read only. The integrated full gate, release and issue status belong to the parent.

## Integration decisions

- Preserve host election before eager recovery, guarded service startup and teardown, separate external reader admission, training worker queue ownership, and reset exclusivity. Open the local MiniLM session gate before starting queued training. Stop inspection sessions before teardown, let training request its native save, then stop remaining sessions.
- Find MiniLM committed steps using the same open run folder as the inspected physical inventory. Other receipt reads within the independent external read scope use the lease's run folder too. Existing named placement and archive version checks still apply.
- Publish local MiniLM saves through an actual staged file descriptor. Verify the member before exclusive rename and again after directory sync. The named writer uses its managed placement journal. Preserve the independent full MiniLM receipt and pending journal, and keep native GPT publication ownership on its explicit path.
- Retain one host reservation while an optional process or its private staging folder remains active. Resource release follows the real process wait and the staging cleanup. The actual app shutdown test forces the child down first and proves another owner still cannot acquire the root until the session disposes of the staging folder.
- Forty-two files match the reviewed MiniLM delivery by hash. Registry, Lab, reset and API types match strict three-way merges that preserve the current host and dataset-build changes. Seven files combine lifecycle, RunStore, writer or test seams.

## Verification

- The pre-fix integration reproduced three failures. A busy replacement catalogue suppressed a legitimately committed step during a managed lookup. An actual idle MiniLM child allowed another owner after the initiating scope returned. A replacement catalogue redirected the exclusive local writer away from its original open run directory.
- `focused-final.log` records 136 passed and three pinned-only skips in 18.23 seconds. This covers MiniLM admission, loop, saved state, process, API, host, external reader, app and reset tests. The portable disposable managed fixtures cover same-name receipt substitution in both external and host inspection, actual child lifetime, full app shutdown before disposal, and descriptor-bound exclusive publication.
- `pinned-enrolled-http.log` records one real pinned CPU HTTP test passed in 28.50 seconds with `managed_minilm_http.py` enrolling the disposable test app before construction. The real run trained and stopped, reopened a selected FP32 revision, refused a stale revision and GPT-only requests, evaluated the saved corpus, exported the exact lineage, then continued the latest full step to completion. The held-back result was 21/22 for both steps, with one higher first-known-answer rank and 21 ties. The files and application code under test are the final backend. The portable fixture and additional teardown test were added after this real run.
- The approved MiniLM R3 itself passed the real Chromium flow. Its previously verified real storage cases covered named and archived exact resume. This integration did not repeat those full storage and browser runs.

No owner catalogue or external Outpost application was opened for these checks. No retention policy, pruning or enrolment of existing data was introduced by the patch.
