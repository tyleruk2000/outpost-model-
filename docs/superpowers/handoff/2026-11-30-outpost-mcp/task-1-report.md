# Task 1 · Selected Outpost passages by address

Branch `claude/friendly-edison-ja2seg` · `lab-6nd` · 30 November 2026

In **Datasets → New dataset → Outpost library**, **Connect by address** is the first choice. **Read a local folder** still uses the existing local importer. The address mode explains MCP and shows a three-step diagram. A person explicitly connects, searches, then reads a numbered passage. The preview renders the whole returned text, including its heading and shortening notice. **Add passage** queues its local copy in reading order. **Make dataset** and **Retry** can use that copy with Outpost offline. The private mark defaults on for a household source and the person can clear it.

## Interfaces and limits

| POST endpoint under `/api/datasets/outpost-mcp` | JSON fields | Successful result |
| --- | --- | --- |
| `/connect` | `address` | Canonical `endpoint`, boolean `available` for both required tools |
| `/search` | `address`, `query`, optional integer `page` default 1 | `results` with positive `passage_id`, `kind`, opaque `label`, `excerpt`, and nullable `next_page` |
| `/read` | `address`, positive `passage_id` | `receipt_id`, complete `text`, canonical `endpoint`, `passage_id`, returned `heading`, UTC `captured_at`, UTF-8 `bytes`, raw `sha256` |

Only fixed `tools/list` and calls to `search_library` or `read_passage` can leave the lab. The client implements the verified stateless 2026-07-28 wire format. It checks JSON-RPC version, ID, result type and Outpost server name. Matching search rows require Outpost's heading, a supported row format and matching count/footer. Empty search and a vanished passage have distinct outcomes. An unsupported or truncated search response asks the person to narrow the search. Long passage replies may legitimately contain shortening notices. A reply identifies no original document revision, filename or licence.

HTTP(S) connections accept local IP literals and pinned localhost. Bare IPs use HTTP. Private IPv4, loopback and IPv6 unique-local addresses are allowed. The client refuses other hosts, link-local, redirects, proxies, credentials, unrelated paths, query strings, fragments and compressed bodies. HTTPS localhost connects to 127.0.0.1 while preserving localhost for Host and certificate verification. The public URL fetcher is unchanged.

Request JSON is limited to 4 KiB before parsing. Outbound I/O has a 30-second total deadline, 10-second idle timeout, two simultaneous calls, 60 requests per minute and a burst of ten per lab. Discovery is limited to 128 KiB, tool responses to 32 KiB and validated tool text to Outpost's 3,000 UTF-16 units. Client disconnect cancels the network request and releases its allowance. UI cancellation/address edits invalidate late responses. There is no polling, automatic retry or browser persistence of library content. The server checks for client disconnect only during an active user-requested operation.

## Snapshot and provenance

A read publishes a private staging directory atomically to `uploads/<id>`. The files are a generated `passage-<number>.txt`, `.upload.json` and a reserved `.outpost-mcp.json`. The receipt's 12-hex ID derives from server-issued metadata with a random nonce and the exact text digest. A normal multipart upload cannot supply the reserved sidecar. Reads check metadata, ID binding, UTC capture time, file size, exact byte digest and heading, using the existing pinned-directory and single-link file checks. The upload byte/count quota is serialised across preview publishers and checks the normal disk reserve. Storage can remove receipts. Startup clears stale receipts after 24 hours of non-use and reset includes them. Expiry or deletion before a build asks the person to read the passage again.

The dataset request accepts only `{"type":"outpost_mcp","receipt_id":"<12 hex>"}` for this source. Active dataset requests and builds reserve that ID against Storage deletion. Each source produces one document and one entry in the dataset source summary. Its own kept raw file and SHA-256 survive cleaning. The export marker preserves source provenance and prepared split records with their own hashes. Importing that export identifies its import location and propagates the private mark. Imported metadata is historical source information supplied by the export.

## Changed paths

- `server/modellab/datasets/outpost_mcp.py`, `outpost_mcp_routes.py`, `outpost_mcp_receipts.py` (new).
- `server/modellab/datasets/routes.py`, `sources.py`, `builds.py` (router, source model, local source planning/reservation/copy).
- `server/tests/test_outpost_mcp_datasets.py` (new). `server/pyproject.toml`, `server/uv.lock` and `THIRD-PARTY.md` (already-locked HTTPX 0.29.0 is a runtime dependency, including its unmodified certifi 2026.11.20 CA bundle under MPL-2.0).
- `web/src/features/datasets/OutpostMcpSource.tsx` (new), `Sources.tsx`, `NewDatasetForm.tsx`, `DatasetOrigins.tsx`, `sources.css`, `Sources.test.tsx` and only dataset-related declarations in `web/src/api/types.ts`. A concurrent code-context task owns the separate `Excerpt` declaration.
- `docs/data-pipeline.md` explains controls, bounds, exact copy, expiry and privacy. The glossary already defines MCP and SHA-256.
- This handoff report. The investigation, adopted design and plan preceded implementation.

## Verification

The first normal-route fixture returned the expected 404 before implementation. The initial browser test failed on the missing Outpost address field. A separate server test exposed the missing private default for API callers and positive address cases caught the missing bare IPv6 handling. The corresponding changes passed their focused checks.

The server suite uses a synthetic loopback HTTP server for an actual connect/search/read and switches it off before creating the mixed-source dataset. Other tests inject HTTP responses or a clock for hostile/malformed replies, 307, 429, idle and trickling streams, size limits and cancellation. Coverage includes incomplete writes, concurrent quota, modified receipt fields and raw bytes, ordinary-upload forgery, reservation/deletion, startup expiry, reset, retry, private export, real reimport and prepared split rows. Web tests exercise keyboard form submission, stale requests after editing the address, missing tools, empty search, inert full previews, queued receipt IDs, the private checkbox and the existing local folder path.

Role limits: synthetic data only. No live Outpost passage reads, repository changes in Outpost, commits, ticket changes or full product gates. Root owns independent review, visual checks on desktop and 390 px in both themes, full gates and any deployment. Loopback socket tests require the test runner to have local listening permission. No package was downloaded or version changed. No new storage category, database or reset handler was introduced.

### Commands and results

- In `server/`, `PYTHONPATH=. .venv/bin/pytest -n0 -q tests/test_outpost_mcp_datasets.py tests/test_sources.py tests/test_dataset_builds.py tests/test_dataset_exports.py tests/test_dataset_privacy.py tests/test_reset_data.py` passed 254 tests in 33.61 s, including all 50 MCP tests.
- `pnpm --dir web exec vitest run src/features/datasets/Sources.test.tsx src/features/datasets/Datasets.test.tsx src/features/datasets/DatasetExport.test.tsx src/features/datasets/DatasetLifecycle.test.tsx` passed 49 tests in 2.63 s.
- `git diff --check` passed. In `server/`, `UV_CACHE_DIR=/private/tmp/modellab-uv-mcp uv lock --offline --check` confirmed the lock with 42 packages in 2 ms. HTTPX moved between existing lock dependency groups.
- `pnpm --dir web typecheck` passed before the final copy tweak. The first rerun after that change found one unrelated concurrent edit at `web/src/features/explore/Walkthrough.test.tsx:217` using `Promise.withResolvers` beyond the project target. The responsible task and root were notified. No MCP file was reported. Implementation frozen for independent review.

The UI task replaced the unsupported Promise helper in its own test. On the final
frozen tree, `pnpm --dir web typecheck` passed (exit 0, 0.56 s). Task 1 is
ready for independent review.

## Fix round 1 · independent review

The original reviewer identified two important errors and one smaller address-display discrepancy in `task-1-review.md`. The new regressions first reproduced all three against the pre-fix implementation.

- **Search rows.** Outpost uses the same unescaped `): ` separator in its row template and may also return it inside a title, heading or excerpt. For a row containing multiple separators, `/search` now returns the entire line unchanged in an additional `display_text` field, with empty `label` and `excerpt` strings. The front end renders that line as a single inert text node. The validated numeric ID and kind still identify the result. The subsequent Read sends only the ID. Unambiguous rows retain their existing shape. The existing heading, row count, footer, allowed kind and unique-ID checks still reject malformed search pages. Tests cover punctuation in both the title and the excerpt.
- **Publication rollback.** The original staging directory stays open across rename and parent-directory sync. If publication fails, cleanup removes this writer's files by their recorded identities through that open directory. It checks the visible directory's identity before claiming the empty directory under a fresh private name, then verifies the claim before removal. If the name changed during the claim, the replacement is restored. This also clears sensitive bytes from the original pinned directory if another process moved it. Tests inject a post-rename parent-sync failure at the Read route, replace the directory during sync or during rollback, preserve replacement contents, verify HTTP 507, and then create another receipt with the quota limited to one.
- **Destination before Connect.** The form validates literal local addresses, allowed paths and port spelling before applying platform URL normalisation. It displays the canonical endpoint, including compressed IPv6 and omission of default ports, and submits that exact address. Unsupported input disables Connect and displays local-address guidance. Editing remains entirely local.
- **Changed runtime paths in this round:** `server/modellab/datasets/outpost_mcp.py`, `server/modellab/datasets/outpost_mcp_receipts.py`, `web/src/features/datasets/OutpostMcpSource.tsx`. Regression changes are in `server/tests/test_outpost_mcp_datasets.py` and the MCP cases in `web/src/features/datasets/Sources.test.tsx`. This round did not change the older URL consent test.
- **Focused evidence.** In `server/`, `PYTHONPATH=. .venv/bin/pytest -n0 -q tests/test_outpost_mcp_datasets.py tests/test_dataset_privacy.py tests/test_reset_data.py` passed 97 tests in 7.66 s. `pnpm --dir web exec vitest run src/features/datasets/Sources.test.tsx src/features/datasets/Datasets.test.tsx src/features/datasets/DatasetExport.test.tsx src/features/datasets/DatasetLifecycle.test.tsx` passed 51 tests in 2.81 s. `pnpm --dir web typecheck` and `git diff --check` both passed. Synthetic fixtures only. Fix round 1 frozen for the original reviewer's independent re-review.

## Fix round 2 · rollback of an individual file

The re-review found that a child name could change between an identity check and removal. Two synthetic Read-route regressions reproduced the problem in the round-1 implementation. They replace an individual passage file during the failed parent-directory sync or while cleanup tries to claim that file. A third regression reproduced the empty staging directory left by a failed initial directory open. The pre-fix snapshot is `/private/tmp/modellab-outpost-mcp-pre-fix2`.

The writer now keeps the three original file descriptors open until the parent-directory sync succeeds. It writes directly to each descriptor. On failure it truncates and syncs those same files, including a file moved to a different name. It then claims each matching directory entry into a fresh private directory, checks the identity of the entry it actually moved, and deletes its own entry or restores a replacement using exclusive rename. Closing the handles cannot flush private text back into the emptied files. Acquisition failure also reclaims the original empty staging directory if its identity still matches. An occupied or replaced directory survives.

The new route tests verify HTTP 507, unchanged replacement contents, zero bytes in the moved original, absence of receipt metadata in the failed directory and a successful second Read under a one-receipt quota. Staging-open tests cover both the original empty directory and a replacement with unrelated contents. Existing tests for replacement of the whole receipt directory and for ordinary interrupted publication still pass.

Only `server/modellab/datasets/outpost_mcp_receipts.py`, `server/tests/test_outpost_mcp_datasets.py` and this report changed in round 2. Tests used synthetic data.

- In `server/`, `PYTHONPATH=. .venv/bin/pytest -n0 -q tests/test_outpost_mcp_datasets.py -k 'scrubs_moved_child or failed_staging_open or failed_publication or interrupted_preview'` passed 8 tests in 0.28 s.
- In `server/`, `PYTHONPATH=. .venv/bin/pytest -n0 -q tests/test_outpost_mcp_datasets.py tests/test_dataset_privacy.py tests/test_reset_data.py` passed 101 tests in 7.85 s, including the loopback fixture.
- `git diff --check` passed. Round 2 is frozen for independent re-review.
