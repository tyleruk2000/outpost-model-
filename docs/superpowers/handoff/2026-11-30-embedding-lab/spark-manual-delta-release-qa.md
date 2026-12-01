# Combined Spark, manual lessons and Delta release QA

## Candidate and review scope

The release archive is `/private/tmp/modellab-spark-manual-delta-release-c7yj36qx`. It is based on `3ba8df6cb6191ec6a907755aea8e4e417fdebe81`, with reviewed manual UI, corrected Spark UI, and the Delta lesson and guide. The initial 63-path overlay matched SHA-256 `1aa836627aa6c38f7047d5de16581a4e03dc903a9cf6511220d5ce8f7d288fe2`. The final overlay adds the README's optional tools section, the Spark chooser screenshot and the Delta guide's explanation of joined JSONL text fields. All 64 final paths matched the workspace and candidate. The intermediate README and image overlay matched `8ef93dddf04297f4c8e2374771dcf10a9a4e6ad7036cc6ab12617bbd0ae0b519`. Final manifest SHA-256 is `60b7c6bdaf523837f2055e0a0d5c5bb5ec26354c0d00f4fc3c4368a574e628e5`. Final manifest (`/private/tmp/modellab-spark-manual-delta-release-c7yj36qx/release-overlay.json`)

The eight substantive Delta example files still match the independent corrected manifest. The standalone README differs in one paragraph. It states that a completed run publishes the named exercise and that an ambiguous final move reports failure and preserves files for inspection. The beginner guide now names **Add source** and **Make dataset** in the third diagram's description and has the same publication wording. The platform chapter links the lesson at the point where it explains versioned snapshots. These address the requested documentation changes. Delta review (`/private/tmp/modellab-delta-lesson-review.md`) · Standalone instructions (`/private/tmp/modellab-spark-manual-delta-release-c7yj36qx/examples/data_tools/delta/README.md:125`) · Beginner guide (`/private/tmp/modellab-spark-manual-delta-release-c7yj36qx/docs/delta-lake.md:125`) · Platform chapter (`/private/tmp/modellab-spark-manual-delta-release-c7yj36qx/docs/real-world/data-platforms.md:118`)

## Full web and default browser checks

All commands ran from the candidate root with existing dependencies. `pnpm --dir web test` passed 1,193 tests in 95 files in 14.82 s. `pnpm --dir web typecheck` and `pnpm --dir web build` exited zero. The full suites ran against the initial overlay. After the README and image update, `pnpm --dir web build` exited zero and produced the Spark choice image asset. The final production build and targeted Chromium check also cover the additional Delta row-import paragraph. Web suite (`/private/tmp/modellab-spark-manual-delta-web-tests.log`) · Typecheck (`/private/tmp/modellab-spark-manual-delta-web-typecheck.log`) · Initial build (`/private/tmp/modellab-spark-manual-delta-web-build.log`) · Final build (`/private/tmp/modellab-spark-manual-delta-web-build-final.log`)

The normal Playwright server starts its Python executable by a relative path. `ln -s /Users/tylerallen/Documents/projects/outpost-model-/server/.venv server/.venv` supplied that installed interpreter in the private archive. The candidate's explicit `PYTHONPATH` selected the frozen source. The default Chromium suite passed 35 with three opt-in skips in 2.0 minutes. The skipped cases were the two Spark configuration modes and the encoder journey that requires a staged Outpost corpus. The default suite exercised the corrected legacy conversion and mixed import without the optional Spark runtime. Default Chromium transcript (`/private/tmp/modellab-spark-manual-delta-default-e2e.log`)

```sh
/usr/bin/sandbox-exec -f /private/tmp/modellab-spark-loopback.sb /usr/bin/env \
  -u MODELLAB_E2E_SPARK -u MODELLAB_E2E_SPARK_UNCONFIGURED \
  -u MODELLAB_E2E_PORT -u MODELLAB_SPARK_JAVA_HOME \
  PYTHONPATH="$PWD/server" UV_NO_SYNC=1 UV_CACHE_DIR=/private/tmp/modellab-task28-start-cache \
  pnpm --dir e2e exec playwright test --trace off \
  --output /private/tmp/modellab-spark-manual-delta-default-e2e
```

The first default launch could not apply an additional macOS connection profile from the restricted process. A native bind probe also failed there. The permitted launch used the same profile, allowing loopback only. The server bound a private port and used the test runner's disposable data folder. No server test gate was rerun.

## Final browser checks for Delta and the README

The browser ran on macOS using the installed Playwright Chromium and a fresh private server at `127.0.0.1:54001`. The build included the final README and Delta import paragraph. The harness verified the server's data root before opening the app and blocked requests outside its origin. Only the two file uploads and two dataset creates wrote through the browser. No browser errors or outside-origin requests were recorded. Harness (`/private/tmp/modellab-spark-manual-delta-browser.cjs`) · Final browser log (`/private/tmp/modellab-spark-manual-delta-browser.log`) · Structured evidence (`/private/tmp/modellab-spark-manual-delta-browser-o2myPb/evidence.json`) · Private server log (`/private/tmp/modellab-spark-manual-delta-browser-o2myPb/server.log`)

```sh
/usr/bin/sandbox-exec -f /private/tmp/modellab-spark-loopback.sb /usr/bin/env \
  -u MODELLAB_SPARK_JAVA_HOME PYTHONPATH="$PWD/server" UV_NO_SYNC=1 \
  UV_CACHE_DIR=/private/tmp/modellab-task28-start-cache \
  node /private/tmp/modellab-spark-manual-delta-browser.cjs
```

The genuine exports came from `/private/tmp/modellab-delta-reviewed.mSDb26/lesson with spaces/Delta Lake exercise`. Each matched its receipt hash before upload. For each version I used **New dataset → Upload files**, chose the original file, waited for **Uploaded**, left the optional text field blank, chose **Add source**, named the dataset, chose **Make dataset** and opened **View data**. I compared the exact text of both splits. The JSONL importer joined the three non-empty `text` fields with blank lines into one 124-character source document, held back its last 12 characters and excluded `id` fields. The API reported the `text` column and one uploaded source file. The two saved fingerprints differ, and reopening version 0 after saving version 1 showed its original text verbatim. Genuine receipt (`/private/tmp/modellab-delta-reviewed.mSDb26/lesson with spaces/Delta Lake exercise/receipt.json`) · Version 0 saved training text (`/private/tmp/modellab-spark-manual-delta-browser-o2myPb/delta-saved-training-0.png`) · Version 1 saved training text (`/private/tmp/modellab-spark-manual-delta-browser-o2myPb/delta-saved-training-1.png`) · Validation view (`/private/tmp/modellab-spark-manual-delta-browser-o2myPb/delta-saved-validation-1.png`)

| Snapshot | Filter instruction | Training characters | Validation characters | Export SHA-256 |
| --- | --- | ---: | ---: | --- |
| 0 | Replace the filter after 30 days. | 112 | 12 | `c9d4883d314294bb7762ecd37e5ab26553a9a2688a882eda4bb92374820d434b` |
| 1 | Replace the filter after 60 days. | 112 | 12 | `1931bf3abc89b3937f01df8da81ada444d3fd64d94343847aad4efed2a237b72` |

All three Delta diagrams and the final row-import explanation rendered in light and dark themes at 1,440 and 390 px. Document and body widths matched their viewports. At phone width, wide diagrams use the guide's own labelled scroll box. I opened the standalone README and Python source using Enter, verified the platform chapter link, and checked that the new README image loaded at 563×290 along with both lesson links. Delta desktop light (`/private/tmp/modellab-spark-manual-delta-browser-o2myPb/delta-guide-1440-light.png`) · Delta phone dark (`/private/tmp/modellab-spark-manual-delta-browser-o2myPb/delta-guide-390-dark.png`) · README Spark image (`/private/tmp/modellab-spark-manual-delta-browser-o2myPb/readme-spark-processor-choice.png`)

The first exploratory browser script used an exact select label and timed out before uploading. The next pass reached **View data** but the script expected a split per table row. Checking the existing file reader established the correct comparison against the combined document. I changed only the temporary browser script. The product's import was correct, and the controller added documentation to make its behaviour explicit. The final run verified the new paragraph with its actual import. First harness transcript (`/private/tmp/modellab-spark-manual-delta-browser-first.log`) · Split assumption transcript (`/private/tmp/modellab-spark-manual-delta-browser-split-assumption.log`)

The final harness SHA-256 is `3900b17e484f3339496c2c6cabfb22d3b4db2c04b03e7ad9dbb7fd7c16c7b014`. The structured final browser evidence SHA-256 is `dfc716e63d3e36f0bed654ba2163455f30f680e56c6b7fb4fb426871f804a8fe`. I made no repository source edits or commits. All application writes used disposable data. No owner data, live service or Outpost instance was used.
