# Optional Spark transform, Task 1

The five new files under `examples/data_tools/spark/` implement the isolated
terminal processor, its lock, a manual lesson and its tests. This is the
Task 1 review candidate. Server and browser integration are separate tasks.

- Patch: `/private/tmp/modellab-spark-transform.diff`
- Path SHA-256 manifest: `/private/tmp/modellab-spark-transform-sha256.json`
- Final test output: `/private/tmp/modellab-spark-loopback-suite.log`
- Final measurements and real receipts: `/private/tmp/modellab-spark-runtime-receipts.txt`
- Measurement command fixture and network profile:
  `/private/tmp/modellab-spark-measure.sh` and `/private/tmp/modellab-spark-loopback.sb`

## Runtime and setup evidence

Verified on macOS 15.6.1 arm64, CPython 3.13.5, PySpark 4.1.4, Py4J
0.10.9.9, Eclipse Adoptium Temurin 21.0.4+7-LTS and uv 0.13.10.
The requested pinned version resolved. Explicit network-enabled setup ran
`uv lock --python /opt/homebrew/bin/python3.13 --no-python-downloads` then
`uv sync --locked --python /opt/homebrew/bin/python3.13 --no-python-downloads`
from the optional project. It built the 455,589,214-byte PySpark source
distribution with locked SHA-256
`bcbd5e18690cf79d438e97210ad06fb8d451a251bb77becc2b0418868d2acd73`.
The environment occupies 481 MiB and is ignored by Git. The cache lived at
`/private/tmp/modellab-spark-uv-cache`. Offline `uv lock --check --offline`
and `uv sync --locked --offline` then passed with the same interpreter and
cache. The global Java selection, Homebrew installations and server
environment were untouched.

Versioned sources: [Spark requirements](https://spark.apache.org/docs/4.1.4/),
[PySpark SQL functions](https://spark.apache.org/docs/4.1.4/api/python/reference/pyspark.sql/functions.html),
[PyPI version and distribution](https://pypi.org/project/pyspark/4.1.4/).

## Worker contract for the supervised build

- Invoke `/absolute/project/.venv/bin/python -I /absolute/project/process.py --input INPUT --output NEW_DIRECTORY`.
  Here `project` means `examples/data_tools/spark`. Set
  `MODELLAB_SPARK_JAVA_HOME` to the trusted, installed Java 21 home. The tested
  path is `/Library/Java/JavaVirtualMachines/temurin-21.jdk/Contents/Home`.
  No shell quoting or shell process is needed when supplying an argument list.
- Supply a private per-job parent controlled by the supervisor. The final
  output name must be absent. The CLI creates a private `.modellab-spark-*`
  sibling scratch directory in the output parent for the complete Spark
  runtime. After forced termination, the supervisor can reclaim both the
  incomplete output and the scratch within its own staging parent.
- The CLI leaves the JVM and launcher in the caller's original process group.
  The supervising server owns the one process group for cancellation,
  timeout, shutdown and cleanup. The CLI holds the packaged launcher's child
  process before attaching to its authenticated loopback gateway. It reaps
  the JVM before it removes scratch, including when attaching fails. The
  gateway port and secret used by PySpark are freshly generated in this
  private JVM. Inherited gateway, Connect, submit, Java, Spark, Hadoop, proxy
  and Python import settings do not select the runtime.
- Input and output are the plan's v1 JSONL. Exact bounds are 1,000 documents,
  4 MiB decoded UTF-8 per document, 16 MiB decoded UTF-8 total, 25 MiB per
  physical serialized line and 100 MiB per file. The input descriptor is
  opened once with no-follow and nonblocking flags. Its identity, link count,
  size and modification/change times are checked around the read, including
  the input's pathname after the read. Spark receives explicitly typed
  ordinal/text rows rather than the input pathname.
- The real DataFrame calculation uses `length`, `floor(length * 0.1)`, two
  `substring` columns and `orderBy`. It uses no Python UDF. Python validates
  each returned ordinal, text and split against the original before writing.
  The exact v1 receipt keys are `schema_version`, `engine`, `engine_version`,
  `documents`, `train_chars`, `validation_chars`, `source_sha256`,
  `output_sha256`, `elapsed_seconds`.
- Only a zero exit plus verified split file and receipt should be accepted.
  `receipt.json` is installed after the complete `splits.jsonl`. The output
  directory is 0700 and output files are 0600. On interrupted work, the
  standalone worker exits 130. Input, runtime and publication failures exit 1
  with bounded errors. The normal standard streams are empty. Spark/JVM
  logs are suppressed to keep corpus text out of diagnostics.

## Verification

- All 14 optional tests passed in 25.560 seconds with actual Java and Spark in
  the inherited macOS loopback-only profile. Test coverage includes exact
  JSONL and receipt bytes, CRLF input and embedded CRLF, a final line without
  LF, astral characters, both sides of combining-character boundaries,
  zero/short texts, duplicate text, order, hashes, bounds, hostile inherited
  settings, competing and replaced destinations, linked/replaced inputs,
  invalid Spark rows, interrupt cleanup, and a failed gateway connection
  with a real JVM. The runtime matrix is a single tested machine.
- The failed gateway regression was reproduced through a genuine JVM and a
  fault at Py4J's connection step. The launcher used to lose its child handle
  in that case. The final version retains the subprocess and waits for it
  before deleting scratch. The test was red then green.
- The network profile allows only loopback inbound, bind and outbound
  matches. A socket probe completed a loopback bind/connect and received
  a permission error on a connect to the documentation address
  `192.0.2.1:443`. Under that profile, the full suite, README sequence and
  maximum-budget transform passed with no setup downloads.
- The final README run used three documents, 23 training and 2 validation
  code points, 6.39 s wall, 4.839 s in its receipt and 450,838,528 bytes
  maximum resident set size from macOS `/usr/bin/time -l`.
- The final bound run used 1,000 documents, with four 4 MiB documents making
  exactly 16 MiB decoded. Serialized input and output were 100,689,186 and
  100,706,186 bytes. The receipt counted 15,099,496 training and 1,677,720
  validation code points. It took 7.37 s wall and 5.593 s in the receipt.
  `/usr/bin/time -l` reported 667,484,160 bytes maximum resident set size.
  The memory observations are the tool's readings, not combined live
  resident memory across the process group or a speed comparison.
- The existing server's Python dataset record suite passed 17 tests in
  1.96 seconds through `uv run --offline --no-sync pytest -n 0 tests/test_records.py`
  using its existing Python 3.15.2 environment.
- Python compilation and `git apply --check --reverse` on the exact
  frozen patch passed. Linux, the complete application gates and real
  server/UI Spark jobs are outside this increment's verification.
  The candidate was not committed and needs independent review.

No owner data, running lab, Outpost, server or web code was modified.

## Correction 1 after independent review

The initial public claim and separate receipt installation described above
are superseded by the amended Task 1 plan. The CLI invocation, input and
receipt schema, runtime pins and process-group boundary are unchanged.

- Correction-only patch: `/private/tmp/modellab-spark-transform-correction1.diff`
- Full corrected patch: `/private/tmp/modellab-spark-transform-final.diff`
- Corrected five-path digest manifest: `/private/tmp/modellab-spark-transform-final-sha256.json`
- Original failure evidence: `/private/tmp/modellab-spark-review-red.log`
  and `/private/tmp/modellab-spark-review-cleanup-red.log`
- Corrected test and terminal receipts: `/private/tmp/modellab-spark-review-final.log`,
  `/private/tmp/modellab-spark-review-lesson.log` and
  `/private/tmp/modellab-spark-review-runtime-receipts.txt`

The worker opens the existing output parent and confirms the requested name
is absent. It builds a fresh mode-0700 private sibling workspace under that
parent and writes the two mode-0600 files into a result child. It records
the verified files' identities, sizes and modification/change times before
closing them. It checks both closed files and clean directory contents
immediately before the exclusive commit. macOS uses `renameatx_np(RENAME_EXCL)`
and Linux uses `renameat2(RENAME_NOREPLACE)` through directory descriptors,
following the core safe-filesystem pattern without importing core packages.
There is no overwriting fallback. A parent moved during the final syscall
cannot cause success at a replacement path. The CLI leaves any displaced
complete result and any competing directory alone.

Spark scratch is a child inside the opened workspace. Cleanup is relative
to the held descriptor and runs after JVM reaping. The worker removes only
its unchanged result files on failure. It leaves the mode-0700 outer
staging directory, which is empty after a normal run. POSIX has no
conditional directory removal by inode at that exposed name. The README
includes a nonrecursive cleanup command for the empty wrapper under its
own disposable lesson folder. A managed job can remove the enclosing
per-job parent it owns after the worker and JVM exit. A changed child or
unreaped process leaves uncertain staging for explicit cleanup.

The main Python thread owns the packaged JVM launcher, waits for its
response and handles SIGINT/SIGTERM. A separate driver thread attaches
through Py4J, runs Spark and attempts graceful Spark shutdown. The main
thread can close the gateway pipe and escalate to TERM and KILL while
Py4J is stuck. Each process wait and the final driver join have deadlines.
A Python socket-server traceback during JVM shutdown goes to the discard
stream rather than the terminal. Safe terminal errors retain their
original channel.

### Correction 1 evidence

- The initial implementation reproduced all three findings with real Spark.
  Its requested path became visible while incomplete. It exited zero after
  the verified split was changed before receipt publication. It exceeded
  eight seconds after SIGTERM while the JVM was frozen in shutdown. The
  initial workspace cleanup also completed publication after the workspace
  name had been replaced inside the recursive cleanup boundary.
- The final suite passed all 18 tests in 47.364 seconds using the macOS
  loopback-only profile. These include a real JVM suspended during gateway
  attachment then interrupted with SIGINT, and during shutdown then
  interrupted with SIGTERM. The tests observe child termination before
  accepting staging cleanup. They also verify that a staged split replaced
  by a different file is preserved and rejected, that an empty competing
  final directory keeps its inode, that workspace replacement during
  cleanup preserves the competitor, and that moving the output parent at
  the exclusive rename produces an error while preserving both directories.
- The exact README example and cleanup commands passed under the same
  profile after the final code change. The original authored splits and
  hashes matched, and cleanup removed the disposable lesson folder.
- Additional measured correction runs retained the original sample and
  maximum-budget counts and digests. The sample took 5.92 s wall
  (4.371 s receipt) and reported 452,952,064 bytes maximum RSS. The limit
  run took 6.99 s wall (5.129 s receipt) and reported 731,381,760 bytes
  maximum RSS. They used the same OS-level probe and measurement method
  documented above. The final 18-test run exercised the full limit again.
- The locked environment check, Python compilation and reverse checks of
  both corrected patches passed. The machine remains macOS arm64.
  Linux and the later server and browser integration remain unverified
  by this increment. No repository commit was made.

## Correction 2 after lifecycle rereview

The Spark launch configuration now sets `spark.python.use.daemon=false`
before the gateway starts. In the pinned version the daemon calls
`os.setpgid(0, 0)` before it forks Python workers. Direct workers inherit
the launcher-owned group. The JVM and its workers now stay in the one
group available to the later build supervisor. The CLI and file contract
from Correction 1 are unchanged.

Only `process.py` and `tests/test_process.py` changed. The production
change is the fixed setting and its comment. The regression runs a real
Spark transform near the input size bound, waits to see the JVM and at
least two Python processes, checks their group, and tests ordinary exit
and SIGTERM to the launch group while its workers are active.

The first attempt at the test observed one Python process too early. It
caught the daemon between spawn and its group change. With the stable
observation predicate, the test failed against Correction 1 before the
config change. The normal run had CLI and JVM in group 77557, with the
daemon and both workers in group 77590. The cancellation branch observed
groups 77605 and 77627. That branch asked the CLI itself to terminate
when it detected the different group so the red test could clean up its
known escaped process tree. The exact focused test passed against
Correction 2 in 12.499 seconds.

An additional run under the same macOS loopback-only profile recorded the
live PIDs and group IDs. On normal completion, the CLI (77781), JVM
(77782) and both Python workers (77797, 77798) were in group 77781. The
CLI exited 0 and published the receipt. During cancellation, the CLI
(77812), JVM (77813) and both Python workers (77832, 77833) were in
group 77812. The probe sent SIGTERM to group 77812 during the real
transform. The CLI exited 130 and published no receipt. In both cases,
every observed PID and its group were gone before the probe accepted
the cleaned workspace. The private empty wrapper remained for its owner,
as documented in Correction 1.

- The red and green outputs are in `/private/tmp/modellab-spark-process-group-red.log`
  and `/private/tmp/modellab-spark-process-group-green.log`.
- The independent active-process receipts are in
  `/private/tmp/modellab-spark-process-group-receipts.jsonl`.
- The correction-only diff is `/private/tmp/modellab-spark-transform-correction2.diff`.
  The complete candidate is `/private/tmp/modellab-spark-transform-correction2-full.diff`.
  Both reverse-check. The earlier Correction 1 diff and hashes stay intact.

| Path under `examples/data_tools/spark/` | Correction 2 SHA-256 |
| --- | --- |
| `README.md` | `101d1fdf4d914a3a657b5c73af52f84296896193bdb9855550a3a50983f13eef` |
| `process.py` | `e537ec2a3802ecefe40b11d9703bf63188b7c11437f6abb01d98c56bf6105416` |
| `pyproject.toml` | `da9a3ade326485c463cf13f5b312df1db1cafd434c80be38bc3d2a37a4a63a02` |
| `tests/test_process.py` | `6ba127881ea1e7f231b2219833ce36f968156606b5079da49322ed15e0303d52` |
| `uv.lock` | `62091cbd587142bc2d4bc99e1acc67c8ccf60b18de83408a30ed4230bc7101a7` |

The machine-readable digest manifest is
`/private/tmp/modellab-spark-transform-correction2-sha256.json`.

All 19 tests passed in 67.013 seconds under the loopback-only network profile.
The full suite exercised the 1,000-document and 16 MiB decoded ceilings
with direct workers. The complete log is
`/private/tmp/modellab-spark-correction2-suite.log`. Python compilation and
both corrected patch reverse checks passed. Linux and the later server and
browser integration remain outside this increment's verification.
