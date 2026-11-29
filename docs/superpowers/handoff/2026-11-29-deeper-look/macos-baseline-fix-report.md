# macOS server baseline, lab-hny.43

The unchanged baseline and the run with the beginner changes both had 33 failures.
The environment was macOS arm64 (Darwin 24.6), Homebrew Python 3.15.2, PyTorch
2.15.0 and PyArrow 26.0.1. See `macos-baseline-failures.md` for the full list.

## Deletion and restart recovery

On the local APFS volume, `fstat` on the directory descriptor returned
`st_nlink == 2` after successful `rmdir`. Linux reports zero. This produced a
false failure just after removal and left the receipt on disk. Several subsequent
neuron-index tests then hit the previous test's still-waiting builder.

`server/modellab/downloads/safefs.py` now registers a Darwin vnode deletion watch
on the previously verified, open directory before removing its name. Receipt
retirement still requires positive evidence that the open directory was removed.
A small local probe observed no event on rename and a deletion event on rmdir.
Linux retains the open descriptor's zero-link check. The before-removal identity
checks, durable empty marker, independent directory descriptors and collection
lock in `server/modellab/staged_delete.py` remain in place.

`server/tests/test_storage.py` exercises rename without removal of both the item
and its wrapper. In both cases the operation fails, the receipt survives, and
restoring the directory lets recovery finish. The two tests failed before the fix.

## ZIM article subprocesses

On Darwin, a process reading its inherited archive through `/dev/fd/N` advances
the parent's open file offset. A local probe read the test bytes on the first
invocation and got EOF on the second. A listing can also still be active while
the article is read. Each article helper in `server/modellab/datasets/outpost.py`
now receives a fresh file description, opened relative to the pinned parent,
checked as a regular single-link file and matched by device and inode to the
still-open listing archive. All changes are within Model lab.

`server/tests/test_outpost_source.py` now exercises shared-offset semantics on
either platform and checks rejection of a different inode with identical content.
The title, count and prefix selection cases all failed before the fix.

## Hardware sampler

The hardware tests' gate helper requested the default device. Automatic selection
chose MPS on this machine, while the sampler assertions expected CPU.
`server/tests/test_hardware.py` now requests CPU explicitly for its gated runs.
Production device selection and all the existing device assertions are unchanged.

## Focused test evidence

With `server/.venv/bin/python -m pytest -n 0 -q` and private temporary directories,
the two new rename cases and three ZIM selection cases failed before the fixes
(5 failed in 0.83 seconds). After the changes these cases and the two originally
failing hardware checks passed (7 passed in 1.00 seconds). The independent
archive identity check passed separately in 0.02 seconds.

The 32 previously failing cases outside the memory benchmark all passed together
in 12.19 seconds on Python 3.13.5. The scoped second-agent review of the storage,
ZIM and hardware changes found no issues. The remaining memory case was reproduced
on both interpreters before changing the data pipeline.

## Large dataset memory

The original benchmark's 16,000,000-byte input and 32,000,000-byte peak-growth
ceiling apply throughout. With the frozen dependencies in an independent Python
3.13.5 environment (`/private/tmp/outpost-hny43-py313`), growth for the streamed
build was 25,296,896 bytes, increasing to 50,987,008 through encoding. The
whole-file control used 81,149,952 bytes. With ordinary macOS process permissions
the same unmodified test reached 50,266,112 during encoding. The original Python
3.15.2 suite had reached 43,859,968. These runs produced matching fingerprints.

Read-only stage probes observed growing RSS during word counting, Parquet writing
and shard writes. When the writer duplicated the whole shard for hashing and
writing, eliminating that single copy helped but still exceeded the ceiling.
The following changes bound allocations at their source.

- `datasets/sources.py` counts each word as the regular expression finds it.
  Previously a list held all its occurrences before adding them to the counter.
- `datasets/records.py` hashes files through a reusable buffer. It records each
  successfully written table's row count in its file's tally, so finishing a
  file does not require loading and parsing all its Parquet metadata. The writer
  uses dictionaries for repeated labels and identifiers and records statistics for
  those columns, positions and lengths. It omits the dictionary and min/max statistics
  for passage text. The split reader requests buffered reads of 64 KiB and still
  processes one row group at a time.
- `tokenisers/encode_process.py` writes packed ids in chunks to an unpublished
  shard and updates the hash from those bytes. Complete shards still have the
  original little-endian representation, boundaries, hashes, progress records
  and atomic replacement semantics. Previously a growing array and a second
  whole-shard bytes object were both resident. Resuming now also hashes the
  previous shards incrementally. Both encoding entry points close a partial
  file on stop or failure (`datasets/encoded.py` for character tokenisers).
- `tests/test_records.py` checks the published row counts against the actual
  metadata of each file in a multi-file split. `tests/test_shards.py` exercises
  stopping after partial bytes have reached disk, retaining the last committed
  position and rewriting the next shard with the correct bytes and SHA-256 for
  both supported widths.

These paths are relative to `server/modellab` for application files and to
`server` for tests. The memory benchmark and its input, assertions and ceiling
are unchanged.

The final unchanged memory test passed in five consecutive, serial calls to
`python -m pytest -q -n 0 tests/test_large_datasets.py::test_a_large_build_stays_under_a_memory_ceiling_far_below_reading_it_whole`
with fresh private temporary directories. Python 3.15.2 took 6.81, 6.84 and
6.84 seconds. The alternating runs on Python 3.13.5 took 6.57 and 6.74 seconds.
The independent memory review covered both production encoder callers, shard
rollover, resumed progress, bytes and hashes, Parquet readers, and the new test
coverage. It found no issue. No existing Model lab consumer uses the omitted
optional Parquet text statistics.

The final focused run used Python 3.13.5, `pytest -q -n 0` and a private
temporary directory. The seven modules `test_shards`, `test_records`,
`test_large_datasets`, `test_datasets`, `test_storage`, `test_outpost_source`
and `test_hardware` completed with **187 passed, 4 skipped in 25.45 seconds**.
This included the memory check again. The parent owns the full repository gates
and any commit with the other coordinated changes.

Parent full gate: `cd server && uv run pytest --basetemp <private temporary folder>`
passed **1,655 tests, with four existing skips, in 119.96 seconds** on Python
3.15.2. It ran alone, after all focused checks and browser servers had stopped.
The 240-second budget was respected. No test threshold or assertion was relaxed.
