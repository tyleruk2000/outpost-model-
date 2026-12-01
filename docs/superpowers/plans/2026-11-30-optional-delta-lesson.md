# Optional Delta Lake lesson implementation plan

> Execute with the repository's test-first implementation and independent
> review workflow. Root owns learner-document integration and release gates.

**Goal:** Write two real local Delta table versions, compare their exact rows,
and export a selected version as a fixed text snapshot for the dataset flow.

**Architecture:** An optional locked Python project runs Spark with already
verified local Delta JARs. A small checked-in fixture supplies the lesson.
An explicit setup action downloads dependencies; lesson execution remains
local. The core lab does not import Delta or change its dataset format.

**Tech stack:** Candidate Python 3.13, PySpark 4.1.4, Delta Lake 4.4.1,
Java 21, standard library setup/receipt code. Verify this combination before
recording it as supported.

**Spec:** `docs/superpowers/specs/2026-11-30-optional-data-tools-design.md`,
Delta Lake section; `lab-4gh.5`.

## Global constraints

- The existing Python workflow stays the default. No paid account, cloud compute
  or Outpost change is required.
- Explicit setup fetches pinned compatible JARs; running the exercise uses only
  verified local files.
- Reusing a specific version for training makes a new immutable dataset; an
  existing run never follows a moving latest table.
- Do not overwrite an earlier exercise directory.
- Every runnable lesson names its application, working directory, exact file,
  setup, commands, input, output, interpretation and cleanup.
- Use authored disposable files. No owner data or remote Outpost access.

## Review focus

- A missing/tampered JAR fails before Spark starts; lesson runtime cannot resolve
  Maven packages or inherit a remote Spark master.
- The exported version-zero rows stay unchanged after the version-one update.
- A pre-existing output, linked output or ambiguous replacement is preserved.
- Cancellation or timeout leaves no live JVM and no success receipt.
- History and measured row differences come from Delta reads; no simulated log
  or invented elapsed time. Retention limitations accompany time travel.

## Task 1. Real two-version exercise and terminal instructions

**Owned files:** new `examples/data_tools/delta/pyproject.toml`, `uv.lock`,
`jars.lock.json`, `setup_jars.py`, `lesson.py`, `fixtures/documents.jsonl`,
`README.md`, and focused `tests/`. Do not edit the reviewed Spark worker,
core server, web or other optional environments. The controller can approve
an additional narrowly scoped support file if it prevents a large module.

**Inputs and outputs:**

- `setup_jars.py --output NEW_DIRECTORY` is the sole network action. Use fixed
  HTTPS Maven Central addresses, exact artifact versions, names, sizes and
  SHA-256 pins in `jars.lock.json`. No user-supplied URL, executable hook or
  runtime Maven resolution. Acquire the real dependency graph during the
  implementation spike, distinguish provided/test dependencies, and check
  compatibility with installed Spark JARs. Record provenance in the report.
  Publish a complete new directory only after all downloads verify; preserve
  any existing directory. An interrupted explicit setup can be retried in
  a fresh directory. Pins come from actual official bytes, not guessed values.
- `lesson.py --jars DIRECTORY --output NEW_DIRECTORY` consumes the checked-in
  fixture only. Validate installation/version and exact local JAR hashes
  before starting Spark. Use Java 21 selected by `MODELLAB_SPARK_JAVA_HOME`,
  a scrubbed local environment, fixed `local[2]`, loopback, UI disabled,
  explicit Spark Delta extension/catalogue and `spark.jars` local paths.
  Never call `configure_spark_with_delta_pip` at lesson runtime: that helper
  requests Maven resolution. Give each attempt a private warehouse/spill
  directory and supervise its process group through timeout/cancellation.
- The authored fixture has three stable `id,text` rows: filter maintenance
  says `Replace the filter after 30 days.`, battery care says
  `Disconnect the battery before cleaning.`, and a station log says
  `Record the station identifier with each reading.`. Name IDs `filter`,
  `battery`, `station`. Write the initial table with `format("delta")` and
  error-on-existing semantics. Read actual history to establish version 0.
- Use a real conditional Delta update to change only the filter row to
  `Replace the filter after 60 days.`. Query history again and read both
  versions using `versionAsOf`. Assert versions 0 and 1 and exact row/order
  expectations after sorting by ID. Capture actual operations and timestamps
  separately from deterministic content; do not compare variable timestamp
  values to fixtures.
- Output contains `table/`, `version-0.jsonl`, `version-1.jsonl` and a bounded
  `receipt.json`. Snapshot JSONL contains sorted UTF-8 canonical `{id,text}`
  rows with final LF. Record exact SHA-256, row count, selected table version,
  actual engine versions, table-history operations, changed IDs and elapsed
  seconds. A receipt describes a completed exercise only. Frozen snapshots
  do not depend on subsequent table state. Keep the original version-zero
  output bytes unchanged after version one exists.
- Explain how to upload either JSONL snapshot through **Datasets → New dataset
  → Upload files**, select `text` as the text column if needed, and make a
  newly named dataset. This is a copied snapshot; the dataset is not linked
  to Delta. Do not add a core Delta reader or imply automatic lineage fields
  that the importer does not store. Keep the receipt beside the source
  snapshot for its version/hash evidence.

**Steps and verification:**

- [ ] Write focused failing tests for exact snapshot rows, version identity,
  failed pin checks, existing output preservation and no success receipt on
  failure. Test cleanup against replaced names only where cleanup exists;
  retaining uncertain scratch is acceptable and documented.
- [ ] Create the locked environment and resolve official local JARs explicitly.
  Run one fresh real local table write/update/read. If candidate versions
  do not work together, return evidence for the controller's smallest compatible
  pin change rather than claiming success or silently downgrading.
- [ ] Implement the small command and bounded receipt with a real readback.
  The output directory must be new; preserve uncertainty rather than recursive
  cleanup of a pathname that has lost its identity. No generic table-browser,
  SQL executor, remote URI or user-script facility is needed.
- [ ] Write complete README commands with exact cwd, optional setup, Java
  selection, fixture, run, inspect, upload and cleanup. Guard temporary-folder
  creation; quote paths including spaces. Distinguish downloaded setup from
  offline execution. Include a short version-zero → correction → version-one
  diagram, the reason each stage exists, and retention/vacuum caveats.
- [ ] Run the published commands on an authored fresh directory with outbound
  networking denied and fresh empty Ivy cache. Verify both row snapshots,
  actual log/history and immutable old export. Independently read the exported
  snapshots through the lab's existing JSONL reader in a disposable fixture.
  Measure elapsed time/peak use without promising a speedup.
- [ ] Test interruption with the JVM active and show all owned process IDs
  disappear. Verify a second invocation cannot overwrite the first output.
  Run focused tests and freeze exact owned hashes, diff and real receipts for
  independent review before exposing the guide link. Core/optional gates stay
  separate; root runs the final repository gates.

## Sources and scope notes

[Delta 4.4.1 release](https://github.com/delta-io/delta/releases/tag/v4.4.1)
provides Spark-specific artifacts. The official
[4.1 Scala 2.13 Maven manifest](https://repo.maven.apache.org/maven2/io/delta/delta-spark_4.1_2.13/4.4.1/delta-spark_4.1_2.13-4.4.1.pom)
was fetched on 30 November 2026. Its runtime dependency list includes storage
and kernel modules as well as Scala; do not assume the traditional two-JAR
recipe covers this release. The
[upstream setup helper](https://github.com/delta-io/delta/blob/v4.4.1/python/delta/pip_utils.py)
sets `spark.jars.packages`; it belongs to explicit dependency preparation,
not the offline lesson start. The
[official quick start](https://docs.delta.io/quick-start/) describes conditional
updates and `versionAsOf`, but examples on that page may use an older release.
