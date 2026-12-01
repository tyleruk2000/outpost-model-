# Spark Task 3 browser integration

Implemented and exercised from the lab’s normal Datasets and Downloads screens. Everything below used the installed dependencies, a private disposable browser lab and the approved Task 2 backend. The Spark UI patch is ready for independent review.

## Behaviour

- New dataset defaults to Python and stays usable during a pending, failed or unavailable Spark check. The labelled radios explain what gets split, which sources Spark can use, where Spark runs and how to set it up. The check reads the local capability endpoint. It neither starts a dataset job nor needs an outside request.
- Spark selection survives incompatible source changes. The source or the selected engine can be changed afterwards. Both the submit handler and mutation guard Spark before the Hub revalidation loop. The mutation also reads the latest capability query state. Admission failures retain the form’s name, sources and order, cleaning, privacy and processor. Retrying a saved failed build uses the ordinary same-ID action.
- Dataset detail and Downloads show the Spark progress label during its untallied split stage. The Downloads task response can retain the reader’s former totals, so the Spark row leaves that counter, rate and time estimate out of the display. The preceding and following ordinary build stages still show their own measurements.
- Pipeline shows the saved processor, then explains extract, clean, split and save. It uses only the saved v1 Spark receipt for the engine version, document and character counts, elapsed time and hashes. It describes the boundary between the Spark split and the ordinary record writer. The hashes are expanded by request. Old Python datasets default to the Python label. A Spark dataset with missing or unknown receipt evidence says it is unavailable.
- The manual training lesson still appears on a successful Pipeline response, including an empty stage list, and the existing records, conversion, shards, resources and loader displays are covered by their prior tests.

## Frozen files and patch

The scoped diff is `/private/tmp/modellab-spark-ui-final.diff` with SHA-256 `cabee08c3877933b3f6be76c22a5895a054358383cfdb0ef7fa57ef44c5dadb2`. The exact path hashes are in `/private/tmp/modellab-spark-ui-final-sha256.json` and all 14 UI paths were byte-compared with `/private/tmp/modellab-spark-ui-candidate-jxbstqwq`. The diff base is `8f50c1331876cfe1b1ed473f1b148da1e831ca6a` with the reviewed Manual Batch 2 wiring as the Pipeline preimage. This makes the Spark patch independent of staging the prior manual change. The preimage digest is recorded in the manifest. The seven approved backend hashes match in both the workspace and candidate.

- `web/src/api/types.ts`
- `web/src/features/datasets/NewDatasetForm.tsx`
- `web/src/features/datasets/DatasetProcessor.tsx`
- `web/src/features/datasets/Pipeline.tsx`
- `web/src/features/datasets/PipelineProcessor.tsx`
- `web/src/features/datasets/processor.css`
- `web/src/features/datasets/DatasetBuild.tsx`
- `web/src/features/downloads/TaskList.tsx`
- `web/src/features/datasets/DatasetProcessor.test.tsx`
- `web/src/features/datasets/DatasetLifecycle.test.tsx`
- `web/src/features/datasets/HubSource.test.tsx`
- `web/src/features/datasets/Pipeline.test.tsx`
- `web/src/features/downloads/DownloadsOverview.test.tsx`
- `e2e/dataset-spark.spec.ts`

`git apply --check --reverse /private/tmp/modellab-spark-ui-final.diff` and `git diff --check -- web/src/api/types.ts web/src/features/datasets web/src/features/downloads` passed from the workspace.

## Focused tests and build

Commands from the workspace except where marked candidate.

- `pnpm --dir web exec vitest run src/features/datasets/{DatasetProcessor,DatasetLifecycle,HubSource,Pipeline}.test.tsx` went red with nine intended missing-behaviour failures and 37 passes. The confirmed log is `/private/tmp/modellab-spark-ui-red.log`.
- `pnpm --dir web exec vitest run src/features/downloads/DownloadsOverview.test.tsx` went red with one intended Spark task-row failure and 11 passes. Log `/private/tmp/modellab-spark-ui-downloads-red.log`.
- `pnpm --dir web exec vitest run src/features/datasets/{DatasetProcessor,DatasetLifecycle,HubSource,Pipeline}.test.tsx src/features/downloads/DownloadsOverview.test.tsx` passed 58 tests in five files. Log `/private/tmp/modellab-spark-ui-green.log`.
- `pnpm --dir web typecheck` passed in the workspace and candidate. Logs `/private/tmp/modellab-spark-ui-typecheck.log` and `/private/tmp/modellab-spark-ui-candidate-typecheck.log`.
- The browser’s normal Playwright config ran `pnpm --dir ../web build` before its private candidate server, and both launches completed. The workspace’s live build output was untouched.
- The first full candidate web run passed 1,183 tests and reported four dead links from the candidate copy, which had omitted `LICENSE` and `compose.yaml`. Both files were copied from the repository before rerunning. The candidate rerun with `pnpm --dir web test` passed all 1,184 tests in 95 files in 13.63 s. Logs `/private/tmp/modellab-spark-ui-candidate-web-tests.log` and `/private/tmp/modellab-spark-ui-candidate-web-tests-final.log`.

## Actual browser verification

Browser plugin was absent. The repository’s installed Playwright Chromium ran on macOS 15.6.1 arm64 with an explicit local connection profile, the existing core environment, the isolated Spark environment and Temurin Java 21.0.4+7. The candidate’s source path was supplied via `PYTHONPATH`. Playwright made a private data root and selected a free loopback port for each run. The server’s default data and the live service were never used.

The test opened New dataset, verified an empty catalogue and no dataset build task or mutating request, chose the sample, marked it private and selected Spark using the radio group’s arrow keys. An incompatible exported-folder source left Spark selected and Make dataset disabled. Switching to Python restored eligibility, and removing the incompatible source and choosing Spark allowed the actual build. The creation response was building with a null receipt. Dataset detail showed **Splitting documents with Spark** and a cancel action. Downloads and tasks showed the real dataset task’s Spark label with no fabricated progress bar. Returning to the same dataset reached Ready. Pipeline showed the receipt and reloaded it directly from the saved dataset. The two hashes matched the API and expanded with the keyboard.

At 1,440 px and 390 px in each theme, the form and Pipeline diagram were visible and the document had no horizontal overflow. Browser failure and outbound-request lists were empty. The only mutating browser request in the configured journey was the explicit dataset create. The no-Java run disabled Spark, kept Python enabled and opened the setup and Terminal guide by keyboard with the encoded-file limit paragraph visible. The macOS guide’s `/usr/libexec/java_home -v 21` selected the same Temurin installation used for the browser build. The reviewed Task 1 terminal exercise independently ran the exact guide commands with its three authored documents and confirmed 23 training and two validation code points.

Successful repeat from the candidate root, for the API receipt and screenshots:

```sh
/usr/bin/sandbox-exec -f /private/tmp/modellab-spark-loopback.sb /usr/bin/env \
  PYTHONPATH=/private/tmp/modellab-spark-ui-candidate-jxbstqwq/server \
  MODELLAB_SPARK_JAVA_HOME=/Library/Java/JavaVirtualMachines/temurin-21.jdk/Contents/Home \
  MODELLAB_E2E_SPARK=1 MODELLAB_SPARK_UI_SCREENSHOTS=1 \
  PLAYWRIGHT_JSON_OUTPUT_FILE=/private/tmp/modellab-spark-ui-browser-results.json \
  pnpm --dir e2e exec playwright test dataset-spark.spec.ts --trace off \
  --reporter=list,json --output /private/tmp/modellab-spark-ui-evidence-browser
```

One real test passed in 10.4 s (14.1 s including build and startup). The complementary no-Java test skipped as expected. The log is `/private/tmp/modellab-spark-ui-evidence-browser.log`. An earlier successful configured repeat took 12.0 s (23.8 s including build/startup). The first configured attempt had reached the real Spark progress label and then failed because the test looked for a Tasks ancestor from inside its own list item. Correcting the locator allowed the two successful passes above. That fix touched only the test.

Missing-runtime repeat with the updated guide, from the workspace using the candidate directory in the package command:

```sh
/usr/bin/sandbox-exec -f /private/tmp/modellab-spark-loopback.sb /usr/bin/env \
  -u MODELLAB_SPARK_JAVA_HOME \
  PYTHONPATH=/private/tmp/modellab-spark-ui-candidate-jxbstqwq/server \
  MODELLAB_E2E_SPARK_UNCONFIGURED=1 MODELLAB_SPARK_UI_SCREENSHOTS=1 \
  pnpm --dir /private/tmp/modellab-spark-ui-candidate-jxbstqwq/e2e exec playwright test \
  dataset-spark.spec.ts --trace off --output /private/tmp/modellab-spark-ui-unconfigured-final-browser
```

One test passed in 783 ms (4.6 s including build and startup), while the configured journey skipped as expected. The log is `/private/tmp/modellab-spark-ui-unconfigured-final-browser.log`.

## Saved sample and screenshots

The final configured API attachment was unpacked into `/private/tmp/modellab-spark-ui-saved-receipt.json` (SHA-256 `f6c897d26c404e653f58e3b938c1553bea7dfada82bed129ca2a81ce14fc90ce`). It records Apache Spark 4.1.4, one retained document, 17,802 training characters, 1,977 validation characters and a Spark stage of 5.693463166011497 s. The source digest is `7d70d5a4a76974d96a814bd5efb816c4d21d1f22b61833ab47c99923f6dfefb3` and the split digest is `daa4d14dbca30c60e630f2fceee6ceb92654a2a54d6a2f124c8bac7d68d46333`.

The eight screenshots are in `/private/tmp/modellab-spark-ui-evidence-browser/dataset-spark-opens-the-re-9b164-d-reloads-its-saved-receipt-chromium/`. They are named `spark-choice-` and `spark-result-`, followed by `1440-light.png`, `1440-dark.png`, `390-light.png` or `390-dark.png`. The missing-runtime capture is `/private/tmp/modellab-spark-ui-unconfigured-final-browser/dataset-spark-keeps-Python-d6c3e-ark-runtime-is-unconfigured-chromium/spark-unconfigured.png`.

The unconfigured and configured tests are opt-in. Chromium on macOS was the actual browser, so other browser engines and Linux still need platform-specific runtime verification. The controller owns the final combined gates, independent review and release.

## Correction 1 after independent review

The revised teaching panel uses the saved split evidence. A converted dataset explains that it wrote the existing training and validation text as records. An import marked with `stored_split_rows` explains that those rows were kept and any new source documents were split separately. Older datasets without a recorded split rule describe the available saved text. The normal Python and Spark paths still use the four-stage diagram. The manual lesson and separate record, shard and loader evidence were unchanged by the correction.

A Spark receipt must have the v1 engine fields, a nonblank version, nonnegative safe integer counts, finite nonnegative elapsed seconds and two complete lowercase SHA-256 digests before the UI formats it. A damaged value makes the receipt unavailable. The recheck button remains the same focused control while checking, after failure and after success. Its busy state suppresses repeated activation while Python remains available.

The correction is `/private/tmp/modellab-spark-ui-correction1.diff` (SHA-256 `02f3385af76c51c4404f15e735b10e1616681ca66ee5d19b7b4c983c767f0195`). The full corrected Spark UI patch, with the same manual-only Pipeline preimage, is `/private/tmp/modellab-spark-ui-correction1-final.diff` (SHA-256 `9f3fc085ef4e987fd1df6e449103226092e3a0b6395c7ca0b4ba346f8c078041`). The final manifest is `/private/tmp/modellab-spark-ui-correction1-final-sha256.json`. The six changed paths are the Playwright spec, dataset processor and Pipeline processor tests, and `DatasetProcessor.tsx`, `NewDatasetForm.tsx` and `PipelineProcessor.tsx`. All 14 UI files match the corrected candidate. The seven approved backend file hashes still match both trees. Both scoped diffs passed `git apply --check --reverse` and tracked UI changes passed `git diff --check -- web/src/api/types.ts web/src/features/datasets web/src/features/downloads`.

- The initial correction tests with `pnpm --dir web exec vitest run src/features/datasets/{DatasetProcessor,Pipeline}.test.tsx` reproduced 11 expected failures and 13 passes. Log `/private/tmp/modellab-spark-ui-correction1-red.log`.
- In the corrected candidate `/private/tmp/modellab-spark-ui-correction1-71y8i2mj`, `pnpm --dir web exec vitest run src/features/datasets/{DatasetProcessor,DatasetLifecycle,HubSource,Pipeline}.test.tsx src/features/downloads/DownloadsOverview.test.tsx` passed 67 tests in five files in 1.69 s. Log `/private/tmp/modellab-spark-ui-correction1-green-final.log`.
- `pnpm --dir web typecheck` passed from that candidate. Log `/private/tmp/modellab-spark-ui-correction1-typecheck-final.log`.

The browser exercised the real unconfigured response first. Controlled subsequent responses tested pending, failed and successful rechecks with Enter and Space. Focus stayed on the recheck button, the running check accepted one request, and Python remained available. The setup guide still opened from the form. The other journey supplied a private temporary data root and wrote a legacy format-1 fixture without a split rule. The browser converted it using the normal control, the API exported its real records into a separate fresh folder, and a new dataset imported that folder alongside pasted text. The test verified `stored_split_rows: true` and the exact new saved split strings `0123456789abcd\n\nabcdefghi` and `UVWXYZ\n\nj` before checking the mixed-import explanation. Chromium reported no app errors or outside-origin requests.

The passing run from the corrected candidate root used:

```sh
/usr/bin/sandbox-exec -f /private/tmp/modellab-spark-loopback.sb /usr/bin/env \
  -u MODELLAB_SPARK_JAVA_HOME \
  PYTHONPATH=/private/tmp/modellab-spark-ui-correction1-71y8i2mj/server \
  MODELLAB_E2E_SPARK_UNCONFIGURED=1 MODELLAB_SPARK_UI_SCREENSHOTS=1 \
  pnpm --dir e2e exec playwright test dataset-spark.spec.ts --trace off \
  --output /private/tmp/modellab-spark-ui-correction1-browser-verified
```

The recheck and import tests passed in 874 ms and 4.6 s (9.2 s including build and startup). The configured Spark test was skipped in this command. The first fixture attempts exposed the empty catalogue's missing datasets directory and macOS's aliased temporary path. The fixture now creates its datasets directory inside the verified disposable root and uses a canonical sibling path for the export. These browser test corrections touched no production code. Final browser log `/private/tmp/modellab-spark-ui-correction1-browser-verified.log`. The output contains captures of the initial unconfigured control, the focused pending control and the actual mixed-import explanation.
