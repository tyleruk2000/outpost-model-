# Task 2 Spark dataset bridge

The backend candidate is based on `57546842cff58d4d6b420142bf6628c3c0f6cabf`. No commit was made. The full seven-path patch reverse-checks against the working tree. Its SHA-256 is `b96045ca457cf1d257b35f50afc049a9a59fdbca1f58822e837e38f827b71cf0`.

- Patch `/private/tmp/modellab-spark-dataset-bridge.diff`
- Hash manifest `/private/tmp/modellab-spark-dataset-bridge-sha256.json`

| Path | SHA-256 |
| --- | --- |
| `server/modellab/datasets/build_process.py` | `b16b2fd7dca64d71d85bd16453e3613b2fdf1cd80cbfea91b98c065d9d825b4e` |
| `server/modellab/datasets/builds.py` | `c59f8a26104a321922bb5f2b5f46e7bd93283330b33111780804575041bc7085` |
| `server/modellab/datasets/routes.py` | `5647f95df531926e9b37d5fde97682cd27279ff61f83ae4ac1737354f24379a7` |
| `server/modellab/datasets/store.py` | `5467d415a9e4b655ec247fad6e3c221ce38ec8d48f764fb624cc7e474a6ea28e` |
| `server/modellab/datasets/spark.py` | `a321a4cda5c82dcf46925eb0f35b8945dc563ee63e94ef8ff0cfa4012a98e971` |
| `server/modellab/datasets/spark_guardian.py` | `28be6dd1c47d2c2bbceaaa1dfd72e7ca1c2c77ef0ef1fecb2fa8668775089dc4` |
| `server/tests/test_dataset_spark.py` | `027a9f450a63f1a04976f5d0e21d8a4819f82c5307f6996c76f9b9e64df9809b` |

## HTTP and saved evidence

- `GET /api/datasets/processors` defaults to Python. Spark availability reports only the static installation status, the supported sources `sample`, `text` and `upload`, and cleaned limits of 1,000 documents, 4 MiB UTF-8 per document and 16 MiB UTF-8 total. The optional interpreter, venv marker, PySpark 4.1.4 metadata, local core/SQL/launcher JARs and executable Java with a bounded Java 21 release read provide the static evidence. The probe performs no spawn, writes or PySpark import. A host-controlled absolute Java home can resolve through a directory alias. The optional interpreter is invoked at its venv entry path.
- `POST /api/datasets` accepts `processor: "python" | "spark"`. Implicit and explicit Python retain their ordinary source and readiness behaviour. Valid Spark requests immediately return `building`. A valid unsupported source selection returns `spark_unsupported_source` before ordinary source checks or planning. A missing local runtime returns `spark_unavailable` (503). An unknown enum returns `invalid_request` (422).
- Create, detail, list, retry and cancel carry `processor` and `processor_receipt`. Old manifests default to Python. Spark failure, cancellation and building have null receipts. Successful Spark holds the checked v1 receipt. A failed attempt keeps its processor alongside its sources and cleaning in `request.json`. Retry checks the saved choice and availability, keeps the previous failure if admission fails, and never uses Python as a fallback. The existing task list reports Spark waiting/processing through the build's progress events.

## Exchange and process ownership

Preparation uses the ordinary reader, source extraction, cleaner and stats in one isolated core reader, writing v1 rows with only ordinal and cleaned text under mode-0700 Spark attempt staging. The parent holds the prepared SHA-256 and per-document digest/character counts in trusted memory. The optional worker command is the fixed Task 1 executable and public v1 command with `-I`, absolute arguments, private working directory and a restricted environment. The optional output crosses the filesystem only. The bridge validates bounded regular files through descriptors, checks identities and exact JSON field types and boundaries, and verifies both whole-file digests, each original document digest, character counts and deterministic cut. The ordinary bounded writer gets only the verified parts and trusted provenance. It creates records only after complete verification. The existing publication moves sources and data, writes the ready manifest last and retires the request.

A process-wide slot serialises Spark attempts through cleanup. A mode-0600 empty advisory lease under the datasets root survives a killed server through the guardian's copy of the open descriptor. The optional worker inherits neither that descriptor nor the owner's control pipe. The detached guardian observes EOF and enforces the 120-second deadline. Only that guardian signals the owned worker group, using its unreaped leader as the anchor, and checks group disappearance after reaping. It can adopt and reap orphaned workers on Linux. On Darwin an unreaped zombie-only group can return EPERM. A disposable local probe reproduced this. The guardian retains the fence until the OS reports that the group has disappeared. An unexplained guardian exit leaves private staging and a marker, preventing another Spark attempt in that root until ownership can be resolved. Startup skips Spark cleanup while a surviving guardian owns the lease.

The app applies the ordinary disk reserve during preparation, the Spark worker and record writing. It budgets the second JSONL from prepared bytes plus 17 bytes of compact output-row overhead per document. The 384 MiB periodic apparent-size ceiling covers all files in the private Spark job, including input, staged output and scratch. The final output files have independent v1 limits. Neither size monitoring nor result verification follows output symlinks. The 384 MiB ceiling is a periodic check and does not set a filesystem quota.

## Verification

- Core Python 3.15.2, optional Python 3.13.5, PySpark 4.1.4, Eclipse Temurin Java 21.0.4+7, macOS 15.6.1 arm64. Real Spark runs used a macOS profile that denies network except loopback. Core dependencies were used from the existing core environment via explicit source `PYTHONPATH`, with no sync/install. All data and logs used private disposable paths under `/private/tmp`.
- The first focused fixture pass recorded 66 passing tests. It covered static admission, legacy/default Python data, preserved Spark requests and failed retry admission, retained ordinals, empty-after-cleaning, bounds, unsafe result, duplicate/extra fields, invalid Unicode, counts, hashes, changed file identity, no writer before verification and sanitised diagnostics. Fixture lifecycle cases covered cancellation while waiting, prompt cancellation of a SIGTERM-ignoring leader and child, detached shutdown tracking, late/stale attempt suppression across retry, disk-low and timeout during work, a leader that exits while an orphan lingers, unexpected guardian status, and SIGKILL of a disposable control-pipe owner. After SIGKILL the restarted supervisor could neither acquire the lease nor remove staging while the group was alive, and removed it after group exit. Additional final focused cases cover refusal of streamed preparation, unrepresentable extraction and monitored output/scratch limits.
- Real API parity passed for the public sample and a private mixed dataset using repeated titles, UTF-8 BOM, CRLF, a combining mark, astral text, a one-character document, invalid bytes, exact and near-duplicate cleaning across files, and an uploaded CSV using a nondefault text column. Files, skipped documents, source summaries, preview, statistics, cleaning, record rows and offsets, split text, Parquet hashes and fingerprint matched Python. Both ready Spark datasets fitted real character tokenisers. The real HTTP cancel case observed a live JVM in the CLI's process group, and both IDs disappeared before staging cleanup. Prior run log `/private/tmp/modellab-spark-bridge-real.log` (4 passed).
- The 1,000-document maximum used exactly 16 MiB decoded UTF-8 (four authored uploads up to 4 MiB each and 996 individual small sources), with six-byte JSON escaping for the control character. The measured API run accepted all 1,000 documents and sampled 201,569,146 bytes of apparent Spark staging and 991,297,536 bytes of summed Spark-process-tree RSS. The receipt measured 6.319 s, and POST through ready took 11.809 s. RSS was sampled and sums individual processes, so shared memory may be counted more than once. The earlier independent public CLI run on the same maximum input shape sampled a high of 201,628,984 apparent bytes including source, output and Spark scratch. The ceiling is based on these measured sizes.
- The final frozen-tree dataset regression command passed 231 tests with four opt-in cases skipped in 89.86 s. The same tree's real Spark command passed all four opt-in cases in 34.63 s. Logs are `/private/tmp/modellab-spark-bridge-final-default.log` and `/private/tmp/modellab-spark-bridge-final-real.log`. The surrounding dataset regression suite's local HTTP fixtures require loopback. The initial default process profile refused those binds. The final focused command uses the explicit loopback-only profile with the optional environment unset.

## Implementation decisions and remaining verification

The only ownership expansion is the narrowly scoped `spark_guardian.py`, which uses the standard library and can execute directly without importing the lab or Spark. The pinned Task 1 project and all shared web, dependency, document and task-board files are outside this patch. macOS lifecycle verification included the live JVM. The Linux subreaper path still needs execution on a Linux host. Full application gates, the independent review and any commit belong to the controller. No service, network configuration, owner data or Outpost was changed.

## Correction 1 after independent review

This section supersedes the ownership and guardian details above. The same seven backend paths remain in scope. The correction changes only `server/modellab/datasets/builds.py`, `server/modellab/datasets/spark.py`, `server/modellab/datasets/spark_guardian.py` and `server/tests/test_dataset_spark.py`.

- Correction against the exact original review snapshot `/private/tmp/modellab-spark-dataset-bridge-correction1.diff`, SHA-256 `2bdcb0fa32afc6aee38001c6794ce03e9d6b5064b2ae2cb16e5c10cc65ead40e`.
- Corrected full patch against `57546842cff58d4d6b420142bf6628c3c0f6cabf` `/private/tmp/modellab-spark-dataset-bridge-round1-final.diff`, SHA-256 `01693b4afae2924589f07638bd637d5a2f9e2c7496253fe4f2fc79e3b7e2420b`.
- Every corrected file SHA-256 and the original review patch hash are in `/private/tmp/modellab-spark-dataset-bridge-round1-final-sha256.json`. The archived original review patch and file hashes remain available with the `-original-review` suffix.

### P1 staging ownership

The exclusive lease keeps the datasets directory open. An attempt uses that same directory, records its identity after exclusive creation, and retains the attempt and job descriptors through teardown. A build that could not acquire or create a directory has no cleanup authority. The writer handoff, output flush and publication check the held attempt against its visible name. Publication moves the data and source directories relative to the already-held attempt and rechecks its identity before committing the manifest.

Recovery examines genuine directories and requires their bounded ownership record to match the actual directory's device and inode. An unclaimed directory, a copied claim, a non-directory or an identity mismatch is preserved. Retirement claims a random name, checks what actually moved and empties only the pinned directory. A raced replacement returns to its original name when available. Any ambiguous replacement that cannot be restored remains at the private retirement name for inspection. An interrupted retirement can leave a neutral retirement name behind without making it a later sweep target.

The guardian receives the pinned root and attempt descriptors and validates the visible root, stage and working directory before spawning. Its zero-byte fence now belongs to the leased datasets directory and stays authoritative if the attempt is relocated. It retires the original fence by descriptor and identity after positive worker-group settlement. A substituted fence or a substituted attempt's contents remain in place. Unresolved guardian exit still blocks new Spark work for that root. The worker inherits none of the guardian control or ownership handles.

### P2 high-numbered control pipe

The guardian now uses `poll` at startup and during the entire run. A real inherited pipe descriptor at or above 2,048 passed through an API Spark attempt using the worker fixture and reached ready. The default static presence probe requires the descriptor and polling facilities on the supported hosts.

### Correction checks and results

All commands ran from the repository root. The base core prefix was `env PYTHONPATH="$PWD/server" UV_NO_SYNC=1 UV_CACHE_DIR=/private/tmp/modellab-task28-start-cache MODELLAB_THREADS=1`. The actual launcher command used `uv run --project server pytest -c server/pyproject.toml -n 0`.

- Red on the original review snapshot with the core prefix and `server/tests/test_dataset_spark.py -k 'attempt_collision or changed_attempt or unowned_directories or replacement_attempt or high_inherited' -q --basetemp=/private/tmp/modellab-spark-bridge-round1-red` gave five expected failures in 9.64 s. Log `/private/tmp/modellab-spark-bridge-round1-red.log`.
- The first green run with the core prefix and `server/tests/test_dataset_spark.py -k 'attempt_collision or changed_attempt or unowned_directories or replacement_attempt or high_inherited or server_death or unproven_guardian' -q --basetemp=/private/tmp/modellab-spark-bridge-round1-green` gave seven passes in 17.88 s. Log `/private/tmp/modellab-spark-bridge-round1-green.log`.
- Frozen correction with the core prefix and `server/tests/test_dataset_spark.py -q --basetemp=/private/tmp/modellab-spark-bridge-round1-default` gave 76 passes and four opt-in skips in 54.76 s. Its cases also cover replacement during the checked rename and preservation of a replaced root fence. Log `/private/tmp/modellab-spark-bridge-round1-default.log`.
- Frozen real API run under `/usr/bin/sandbox-exec -f /private/tmp/modellab-spark-loopback.sb`, with the core prefix plus `MODELLAB_TEST_REAL_SPARK=1 MODELLAB_SPARK_JAVA_HOME=/Library/Java/JavaVirtualMachines/temurin-21.jdk/Contents/Home` and `server/tests/test_dataset_spark.py -k real_spark -q -s --basetemp=/private/tmp/modellab-spark-bridge-round1-real`, passed all four cases in 34.71 s. Both comparisons, the 1,000-document build and live JVM cancellation passed again. The maximum sampled 201,569,146 staging bytes and 989,855,744 summed Spark-process-tree RSS bytes. The receipt was 6.166 s and POST to ready took 11.702 s. Log `/private/tmp/modellab-spark-bridge-round1-real.log`.
- The ordinary publication and rollback regression command used the core prefix with the same loopback-only profile and `server/tests/test_dataset_download_placement.py -q --basetemp=/private/tmp/modellab-spark-bridge-round1-publication`. All 12 cases passed in 1.63 s. Log `/private/tmp/modellab-spark-bridge-round1-publication.log`.
- `git apply --check --reverse` passed for the correction and corrected full diff. `git diff --check -- server/modellab/datasets` passed.

The original full application gate and Linux runtime verification remain with the controller. No commit was made.

## Correction 2 after the scoped rereview

This section supersedes the round 1 description of how a Spark attempt is first created and how its consumed preparation handoff is removed. The same seven backend paths remain in scope. Only `server/modellab/datasets/builds.py`, `server/modellab/datasets/spark.py` and `server/tests/test_dataset_spark.py` changed in this correction.

- Correction against the exact round 1 snapshot `/private/tmp/modellab-spark-dataset-bridge-correction2.diff`, SHA-256 `5744f3eea8c576527579a6f6c307e0334b404d87ca52355618a4832b3a366cbb`.
- Full patch against `57546842cff58d4d6b420142bf6628c3c0f6cabf` `/private/tmp/modellab-spark-dataset-bridge-round2-final.diff`, SHA-256 `4b33aa67f3950b930f206cfc4b2ab918442bbcf372f0ed0dcc91ab50d2ee0fbe`.
- The prior full patch SHA-256 and the corrected SHA-256 values of all seven files are in `/private/tmp/modellab-spark-dataset-bridge-round2-final-sha256.json`.

### Remaining ownership gaps

The lease owner creates, opens and claims an attempt inside a fresh, randomly named mode-0700 parent. It writes and flushes the ownership record while the original directory is held. It then installs the claimed directory at its final staging name with an exclusive rename. The held attempt and job descriptors provide identity for checks at the new name. Cleanup authority begins after the ownership record completes. A failed claim can leave a private construction directory for inspection. The parent cleanup only attempts an empty-directory removal. The existing guarded retirement handles claimed directories and preserves substitutions.

The consumed preparation handoff is now unlinked relative to the already-held attempt directory. A fresh identity check follows before the writer starts. The racing-path fixture substituted a new attempt and a foreign handoff exactly at unlink. The foreign file survived byte-for-byte and the build failed with a null receipt. Ordinary publication received no changes in this correction.

### High-descriptor test portability

The high-descriptor case checks the process's open-file limit before allocating descriptor 2,048. It runs at sufficient limits and skips at a lower valid soft limit. The production poller is unchanged in this correction.

### Exact correction checks and results

Commands ran from the repository root. The core prefix was `env PYTHONPATH="$PWD/server" UV_NO_SYNC=1 UV_CACHE_DIR=/private/tmp/modellab-task28-start-cache MODELLAB_THREADS=1`, followed by `uv run --project server pytest -c server/pyproject.toml -n 0` and the arguments below.

- Round 1 red with `server/tests/test_dataset_spark.py -k 'first_public_identity or failed_owner_claim or writer_handoff' -q --basetemp=/private/tmp/modellab-spark-bridge-round2-red` reproduced four expected failures in 4.13 s. Both first-name substitution cases failed, as did the claim failure preservation and the replacement handoff preservation cases. Log `/private/tmp/modellab-spark-bridge-round2-red.log`.
- Round 2 focused with `server/tests/test_dataset_spark.py -k 'first_public_identity or failed_owner_claim or writer_handoff or attempt_collision or high_inherited' -q --basetemp=/private/tmp/modellab-spark-bridge-round2-green` passed all six in 3.38 s. Log `/private/tmp/modellab-spark-bridge-round2-green.log`.
- Round 2 default with `server/tests/test_dataset_spark.py -q --basetemp=/private/tmp/modellab-spark-bridge-round2-default` passed 80, with four real-runtime cases skipped, in 56.52 s. Default cases include fixture cancellation, hard owner death, retry, restart cleanup and replaced fences. Log `/private/tmp/modellab-spark-bridge-round2-default.log`.
- Low-limit capability check ran `ulimit -n 1024` in a disposable shell, followed by `env PYTHONPATH="$PWD/server" MODELLAB_THREADS=1 server/.venv/bin/python -m pytest -c server/pyproject.toml -n 0 server/tests/test_dataset_spark.py -k high_inherited -q -rs --basetemp=/private/tmp/modellab-spark-bridge-round2-low-fd-direct`. It skipped the selected case with its low-limit reason in 0.21 s. A diagnostic invocation measured a 1,024 soft limit directly and 1,048,576 when using `uv run` after setting the same shell limit. Log `/private/tmp/modellab-spark-bridge-round2-low-fd-direct.log`.
- Real lifecycle verification used `/usr/bin/sandbox-exec -f /private/tmp/modellab-spark-loopback.sb` and the core prefix plus `MODELLAB_TEST_REAL_SPARK=1 MODELLAB_SPARK_JAVA_HOME=/Library/Java/JavaVirtualMachines/temurin-21.jdk/Contents/Home`, with `server/tests/test_dataset_spark.py -k 'real_spark_api and (sample or cancel)' -q -s --basetemp=/private/tmp/modellab-spark-bridge-round2-real`. Both cases passed in 13.54 s. The normal sample matched Python records and fitted a character tokeniser. The cancellation observed a live JVM, then confirmed the CLI and JVM had both gone before staging cleanup. Log `/private/tmp/modellab-spark-bridge-round2-real.log`.
- Both scoped patches passed `git apply --check --reverse`. Tracked dataset changes passed `git diff --check -- server/modellab/datasets`.

No scoped files changed after freezing. The earlier maximum-size and mixed input parity evidence remains in this report. Linux remains untested.
