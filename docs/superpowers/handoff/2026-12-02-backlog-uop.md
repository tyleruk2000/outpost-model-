# Dataset build report

2 December 2026 · `lab-uop`

The dataset detail view explains what creating a dataset used and what it saved. It connects source collection, extraction and cleaning, the training and validation split, and prepared record files. The report keeps CPU time, elapsed time and sampled worker memory separate. Each chart has a numerical table and the exact saved JSON. [Data preparation guide](../../data-pipeline.md#build-report)

## Backend evidence

The versioned record belongs to the latest attempt. Its CPU total combines the actual orchestration thread's self clock and measured self CPU from owned workers. Native workers send terminal self CPU through their own queue. The collector tracks worker PIDs and creation times together and keeps process identities out of the saved report. Memory uses fresh resident-byte readings from observed workers at each sample, excluding the shared server's RSS. Separate download workers and request preflight sit outside measured CPU. Ready measurements finish before the final metadata publication and cleanup. [Collector](../../../server/modellab/datasets/build_report.py) · [Dataset build](../../../server/modellab/datasets/builds.py)

The ready manifest publishes the prepared records and report. Cancellation takes the last in-memory reading under the existing build lock. A retry owns a new attempt. A late child cannot overwrite the retry or create a removed dataset. Restarted attempts retain observations from their saved stages and leave an unobserved end time unknown. Stopped attempts can have a recorded stop time. Legacy and malformed reports remain unavailable. [Build lifecycle and report tests](../../../server/tests/test_dataset_build_report.py)

Independent review found three measurement boundaries. The current collector leaves an interval rate unavailable if either endpoint is incomplete, while cumulative CPU can recover from a terminal receipt. It keeps an earlier worker RSS out of the current worker sum. It captures an OS process identity at launch, or from that child's private terminal receipt, and performs no new PID read while detaching a reaped child. All three regressions failed before the correction and pass with it. Periodic samples have a 250 ms minimum interval. Lifecycle observations can be closer.

The reviewed backend patch was `408e4bb1778e5e7f9ede9acae6ee7254f4cc6df8ca2a3ae4a0de84241343adea`. Its final 15 focused report tests passed. The isolated affected sweep passed 71 tests and temporary loopback download publication passed 12. Spark passed 80 tests, with four cases requiring an optional local runtime skipped. The integration owner separately ran the 78 scoped report, build and documentation tests after applying the patch.

## Frontend review

The report route reads the ready dataset. Recovery controls precede the report for failed and cancelled builds. Their next link opens the preparation guide. Legacy records explain that past measurements cannot be recovered, and graceful interruption keeps its known stop time. The initial Spark read describes extraction and cleaning, and the Spark stage describes splitting and record conversion. A singleton is reported as text. The plotted observations have no connecting line through unobserved values. The raw table labels its process count as the number of workers with memory readings.

Initial focused chart and report checks passed 22 tests. The first real Chromium check matched the summary, stage, sample and JSON values against the saved API report. It also operated the CPU chart with the keyboard. The same run exposed horizontal overflow at 390 px with both report disclosures open. See the final rendered check below.

## Final browser and documentation checks

The narrow failure came from the report's implicit grid column, which grew to 452 px inside a 366 px report at a 390 px viewport. Constraining the column allowed the tables to retain their own horizontal scrolling. The final authored Chromium test reopened the ready report, matched each displayed row and the full JSON to the saved API receipt, and used the keyboard on the CPU chart, table, disclosures, report tab and Pipeline link. The expanded disclosures fit at 1,440 and 390 px in both themes with reduced motion. Report navigation sent no writes or requests away from the disposable lab. The browser fixture alone created and measured the dataset. The local server shut down afterwards. [Browser check](../../../e2e/dataset-build-report.spec.ts)

The screenshot's authored notes produced two readable files and one skipped short note, with five input passages and three output passages after cleaning. The saved report measured 841.054 ms elapsed, 12.574 ms on the orchestration thread and 810.207 ms of child CPU. Its one observed worker contributed to a peak sampled resident-memory reading of 259,473,408 bytes. Two prepared record files totalled 3,643 bytes. Nine CPU intervals and five measured memory samples appeared in the saved table. These are readings from that disposable attempt. No whole-machine or model-training measurement is implied. [Authored report screenshot](../../screenshots/dataset-build-report.png)

The final focused report and chart suite passed 22 tests. The documentation checks passed 21 tests. The final isolated Chromium run passed in 7.4 seconds, including its startup and shutdown, with screenshots and its exact receipt at `/private/tmp/modellab-uop-build-report-verified`. The guide explains the local authenticated read route and historical unavailable state. The owner’s own comprehension feedback remains to be collected. The root also inspected the authored screenshot and added the measurement boundary to `docs/architecture.md`. The first full web run found the two newly linked collector/publication source files absent from the in-app source catalogue; adding those explicit catalogue entries fixed the regression. The full rerun passed 1,632 tests, typecheck and build.


## Release gate

The full server rerun passed **3,499 tests, 17 skipped in 471.96 seconds**.
The first run had 3,496 passes and three failures from two older Hub rollback
wrappers which did not forward `expected_folder`. Updated only their forwarding;
kept all failure, retry and integrity assertions. The three targeted tests then
passed before the full rerun. Final web gate: **1,632 passed across 142 files**,
typecheck/build passed. The final guide catalogue regression and rebuilt bundle
also passed after the architecture note. Full logs are at
`/private/tmp/modellab-backlog-third-server-final.log` and
`/private/tmp/modellab-backlog-third-web-final.log`.
