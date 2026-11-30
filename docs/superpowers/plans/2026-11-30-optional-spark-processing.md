# Optional Spark processing implementation plan

> **For agentic workers:** Use subagent-driven-development for each independent
> increment and verification-before-completion for its normal entry point.

**Goal:** Offer real optional Spark splitting in dataset creation, with a
complete local terminal lesson and an explanation of what Spark contributes.

**Architecture:** A separately locked Python/Java runtime transforms a bounded
ordered table. The existing dataset pipeline owns extraction, cleaning,
records, privacy and publication. A fixed local subprocess bridge owns runtime
configuration, lifecycle and verified outputs.

**Tech stack:** Existing FastAPI/React/TypeScript; optional Python 3.13,
PySpark 4.1.4 and Java 21, subject to actual compatibility checks.

**Spec:** [Optional data tools](../specs/2026-11-30-optional-data-tools-design.md).
Preflight: [local and official evidence](../handoff/2026-11-30-embedding-lab/optional-data-tools-preflight.md).

## Global constraints

- No mandatory core dependency, automatic network access, paid account or Outpost changes.
- Keep the current Python path as the default; never silently fall back after Spark selection.
- Preserve Unicode text, document order, split boundaries, record hashes, privacy and content identity.
- Initial transform bounds: 1,000 documents, 4 MiB UTF-8 per document and 16 MiB total cleaned UTF-8.
- Use disposable authored inputs for all tests; never owner data.
- Runtime uses fixed local settings and verified local dependencies; setup is explicit.
- Teaching says what ran and was measured, with British spelling and complete manual commands.

## Review focus

Unicode code-point splits, empty documents and original order must match Python.
Missing optional tools must leave ordinary dataset creation operational.
Cancellation must reap the JVM before staging cleanup or retry publication.
Malformed/partial transform output must not become ready data.
Environment variables must not redirect execution or tracking to remote systems.

## Task 1: Isolated real transform and terminal lesson

Own `examples/data_tools/spark/{pyproject.toml,uv.lock,process.py,README.md,tests/}`.
No server or UI changes in this increment. Consume ordered JSONL records with
exact fields `ordinal` (consecutive integer from zero) and `text` (UTF-8 string).
Expose `process.py --input INPUT_JSONL --output NEW_DIRECTORY`, producing ordered
`splits.jsonl` records (`ordinal`, `train`, `validation`) and a `receipt.json` with
schema version, engine/version, counts, source/output SHA-256 and elapsed seconds.
Document code-point semantics. Metadata contains no source text. Refuse an
existing output, linked/changed input, nonconsecutive IDs, extra fields, invalid
UTF-8 and limits before starting Spark. Bound serialized input/output as well
as decoded text. Publish only complete output; clean only owned staging.

**Frozen v1 interchange and ownership decisions**

- Each physical line is one object with the exact unique keys above. Reject
  blank lines, duplicate keys, Boolean/floating ordinals, a file BOM, NUL and
  unpaired surrogates. Accept a last line without LF and preserve a BOM inside
  document text. Reject an empty corpus; allow an empty individual document.
- Bound each serialized input/output line to 25 MiB and each whole file to
  100 MiB, including delimiters, in addition to decoded-text limits. Read with
  a line bound before JSON parsing. Canonical output is compact UTF-8 with LF
  after every row. Never expose the original user path to Spark; supply trusted
  explicitly typed rows or an owned input copy.
- The receipt is at most 4 KiB, with exact keys `schema_version` (1), `engine`
  (`spark`), `engine_version` (actual nonempty string), `documents`, `train_chars`,
  `validation_chars` (nonnegative integer counts), `source_sha256`,
  `output_sha256` (lowercase 64-hex), `elapsed_seconds` (finite nonnegative).
  Hash the exact complete file bytes including line endings. Character counts
  exclude separators later inserted by the ordinary record writer. Elapsed
  time covers Spark session start through validated output writing.
- Open input once using nonblocking/no-follow flags, require a regular file
  with one link, and compare identity/metadata around the bounded read. Hash
  the bytes actually read. Do not reread a replacement via the path.
- After validation, prepare the directory and both completed files privately,
  establishing ownership before exposing them at the requested name. Publish
  the complete directory with an atomic no-replace operation; refuse even an
  existing empty destination. Check the verified split when committing its
  receipt. Cleanup must remain tied to owned descriptors/private parents;
  preserve an incomplete directory rather than removing a competing path.
  A killed process may leave owned staging for explicit removal.
- Sanitize the standalone CLI before the first Spark import. Use an explicit
  Java home and environment allowlist, dropping all inherited Spark/PySpark,
  Java options, Hadoop/classpath/proxy and Connect settings, especially
  `PYSPARK_GATEWAY_PORT`, its secret and `PYSPARK_SUBMIT_ARGS`. No inherited
  gateway or remote service may replace the new local JVM. The later server
  bridge must reuse this contract and have exactly one process-group owner.

These decisions resolve the [builder check](../handoff/2026-11-30-embedding-lab/optional-spark-plan-check.md).
Review ruling after Task 1: the earlier public `mkdir` then identity lookup
could adopt a replacement and separate receipt installation could certify a
changed split. The required exclusive complete result is unchanged; private
preparation and no-replace whole-directory publication supersede that mechanism.
Bounded JVM termination must remain reachable even when a Py4J stop call stalls.

- [x] Add failing validation and parity tests, including empty/short text,
  CRLF, combining marks, astral characters, duplicate text and shuffled IDs.
- [x] Resolve a separate lock and explicitly select Java 21. Record exact
  working runtime versions. Do not modify global installations.
- [x] Implement actual Spark DataFrame length/substrings and explicit ordinal
  sort, with fixed local configuration and no UDF replacing the transform.
  Verify reconstructed text and expected boundaries before publication.
- [x] Run real CLI parity using disposable files, including paths with spaces,
  bounded inputs and invalid outputs. Confirm Spark/JVM exit and offline
  runtime with loopback available. Record measured time and memory if available.
- [x] Document exact setup, working directory, sample creation, commands,
  output reading, role of Python/Java, recovery and owned-file cleanup.
- [x] Freeze a report and diff for independent review, then commit explicit paths.

## Task 2: Supervised dataset integration

Own `server/modellab/datasets/{spark.py,builds.py,build_process.py,store.py,routes.py}`
and focused tests `server/tests/test_dataset_spark.py`. Follow the existing
`read_files` and `SplitWriter` interfaces. Before dispatch write a narrow brief
with exact preparation/result envelopes from reviewed Task 1.

- [ ] Pin tests for default Python creation, unsupported source refusal,
  missing runtime, saved processor on retry and old-manifest defaults.
- [ ] Add processor enum, read-only availability and fixed host-owned runtime
  configuration. All Spark requests use the existing background task path.
- [ ] Stage bounded cleaned text after the ordinary ordered cleaner. Launch
  the separate worker under a process-group supervisor, validate the complete
  result and feed the existing writer in original document order.
- [ ] Test cancellation before/during Spark, timeouts, stale retry results,
  malformed files and shutdown; confirm descendant exit before cleanup.
- [ ] Run actual Python/Spark dataset parity on sample/paste/upload and
  cleaning combinations. Match row content, split hashes, fingerprints,
  provenance and privacy; confirm ready data works with a real tokeniser.
- [ ] Independent review and required server gates before dependent UI work.

## Task 3: Dataset choice, pipeline evidence and visual guide

Own the existing New dataset form, request types, Pipeline view and their
tests; controller owns `docs/data-pipeline.md`, glossary, catalogue and README.
Determine exact file list from current feature source before dispatch.

- [ ] Test unavailable, unsupported, pending, cancelled, failed and ready
  states without an installer or a silent processor switch.
- [ ] Add the optional processor choice beside cleaning, concise purpose
  and setup link, and saved engine evidence on Pipeline after reload.
- [ ] Add the visual extraction → cleaning → processor → records sequence,
  measured counts/duration and the tested terminal counterpart.
- [ ] Run the real API/UI Spark journey on disposable data at desktop and
  390 px in both themes with keyboard checks. Check no network/job on opening.
- [ ] Review, complete repository gates, update screenshots and release.

Delta Lake, MLflow and hosted-platform explanations have their own tickets
and follow the shared design. They do not make Task 1 equivalent to completion
of the Spark UI option or of the wider industry track.
