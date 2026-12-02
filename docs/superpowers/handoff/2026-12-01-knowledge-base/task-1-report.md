# Task 1. Snapshot and job foundation

The snapshot reader opens only the saved dataset and its prepared splits. The
bounded dataset child checks descriptors, shard byte counts and SHA-256, row
counts and positions, reconstructed split hashes, and the dataset fingerprint.
Split document indices remain independent. Legacy text and known flattened
conversions carry explicit flattened-split labels. Archive-member provenance
is display text. Between-document joins count towards the verified split size
and hash and are tallied separately from chunked document text. Empty records
are counted. Each chunk has exact Unicode code-point coordinates, boundary
choice, UTF-8 size and text digest. The snapshot includes the actual lexical
corpus statistics.

Preview has no persistent result. Preparation rereads the selected source
under the dataset deletion lease and publishes only the expected digest.
Canonical evidence and short catalogue metadata share one descriptor-relative
atomic publication. Search and comparison evidence types register at the same
store boundary. Catalogue pages omit copied text and check the summary schema.
Cascade preview and execution verify dependent canonical evidence. Deletion
moves an item out of the visible namespace before cleanup. Startup clears
interrupted private staging directories.

The service admits one job or read-only preview at a time. Job status includes
progress and terminal result identity. Stop and commit use the same gate. Reset
checks the lease and surviving named worker thread. Shutdown requests
cancellation and joins the worker. Dataset child output lives in a temporary
folder for the shared bounded reader. A knowledge worker alone can publish a
snapshot. Settings reset and storage count the collection, and the task board
shows active background jobs.

## Verification

- The original 21 tests failed before the routes existed. The 8 MiB case
  separately failed for the missing route before implementation.
- An incomplete archive label and a changed document character count initially
  passed despite valid text, and a damaged summary leaked a fabricated snippet.
  All three reproduced before provenance and summary validation were added.
- A real ZIP import preserved its member label and prepared text. An asymmetric
  legacy export/reimport initially failed because the preserved component counts
  included internal joins. The checked source tally now includes those joins.
- A forged but structurally valid summary initially hid a deletion dependant.
  A forced purge failure initially left a partially removed visible record.
  Both reproduced before the fixes.
- Focused final run: `server/.venv/bin/python -m pytest -n 0 server/tests/test_knowledge_sources.py server/tests/test_knowledge_jobs.py` passed all 31 tests in 33.01 seconds. `git diff --check` passed.
- The existing virtual environment ran the tests directly because a restricted
  cache lock prevented the `uv` wrapper from starting them. Full repository
  gates remain with the integration owner.

## Handoff

The independent retrieval reviewer identified both deletion regressions above.
This task leaves the registered search and comparison workers to integration.
A persisted in-flight comparison marker and its interrupted-attempt recovery
belong to the comparison workflow. No branch, commit or deployed service was
changed.
