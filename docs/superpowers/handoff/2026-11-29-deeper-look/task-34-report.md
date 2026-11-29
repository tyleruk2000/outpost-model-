# Task 34 report: downloads and tasks (server half)

Status: **DONE_WITH_CONCERNS** (concerns at the end: the suite is at 179 s of its 180 s
budget, and one test fails on teaching text from the web agents).

## Commits (branch `claude/friendly-edison-ja2seg`)

| SHA | Subject |
| --- | --- |
| 127920a | Fetcher: a streaming mode for downloads, with time rules of its own |
| db7f2ec | Downloads: a resumable download manager, ported from Outpost's, with its routes |
| 06abd21 | Datasets: large sources through downloads, every build stage streamed, a per-dataset cap |
| 1a6346e | Docs test: read the teaching text from its parts, now that explain.ts loads them |
| e6da6e7 | Tasks: the lab's background work in one read-only list |
| b218bc1 | Docs: downloads and tasks, large datasets, and when the lab goes online |
| fe24e3a | Downloads: a file put in place just before the lab stopped is checked, not refused |

Not pushed (I left that to the controller). No web files were touched.

## What was built

### 1. The fetcher's streaming mode (`server/modellab/datasets/fetch.py`)
- `open_stream(url, headers, rules, should_stop)` is a context manager that yields a `Stream` (`status`, `headers` with lower-case names, `final_url`, `chunks()`, `held()`, `body_start()`). It goes through the same redirect loop as `fetch`, now factored out as `_connect`, so **every attempt and every resumed range** is checked the same way: the name looked up, every address checked as public, the connection pinned to the checked address, each redirect (at most 5) checked again, never from https down to http, identity encoding.
- `TimeRules(first_byte_seconds, min_bytes_per_second, speed_window_seconds, longest_seconds)` parameterises the watchdog. `fetch_rules()` reads the module constants at call time, so existing tests that patch them still work. `Stream.held()` pauses the slowest-speed rule while a speed limit holds the reader back, and restarts its window afterwards.
- Failures carry `retryable` (True for no connection, lookup failures and timeouts, a stall, a dropped connection, TLS errors other than certificates). `TooLarge` carries the size the server stated. `ServerAnswered` is unchanged apart from carrying `retryable`. `fetched_from_file` describes a downloaded file to `fetched_kind` and `fetched_encoding`.
- The fetcher's existing rule is **http and https** (never https→http), not "https only" as the dispatch described it; I kept that rule for downloads. The tests serve plain http from 127.0.0.1.

### 2. The download manager (`server/modellab/downloads/{service,fetcher,plan,routes}.py`)
This is a port of Outpost's `service.ts`, `http-fetcher.ts` and `plan.ts`. The lineage is in each module's docstring and in `THIRD-PARTY.md`.
- **State on disk:** `<data>/downloads/<id>.json` (written atomically), `<id>.samples.jsonl` (about one reading a second; past 4,000 lines it keeps every other one), `settings.json`, and the files under `downloads/files/<id>/<name>.part`, renamed to `<name>` only once whole and checked. All the records are read once, at start-up; nothing walks the folder per request.
- **Fetcher:** `Range` with `If-Range` (a strong ETag, else Last-Modified). A 206 is used only if it starts where the part ends and its validators match when the same host answers. A 200 to a range request restarts from byte 0 and says whether the server would not resume or the file changed. A 416 means the file is whole, or the part is thrown away. 404/410 is `not_found` (needs attention). 408/425/429/5xx are tried again. A server stating a size other than the one expected gives `size_changed` (nothing kept). More bytes than stated means delete and retry. A short body means continue from there. The speed limit is taken in 16 KB slices inside `Stream.held()`. The free disk is checked every 8 MB, and ENOSPC/EDQUOT gives `disk_low`.
- **Service:** a scheduler thread runs the queue in start order, at most `concurrency` at once (1 to 8, default 2). Each transfer has its own thread. Failed attempts are retried with backoff of 2 s doubling to 5 min; `attempts` counts consecutive failures and resets when an attempt brought bytes in; after 8 the download needs attention (`gave_up`). Verification hashes in 4 MiB blocks (size, then SHA-256 when published). A failed check deletes the file and fetches once more from the start, then gives `needs_attention` (`size_mismatch` or `checksum_mismatch`) with nothing kept. Disk: `check_room` refuses a start or retry that would leave less than `reserve_bytes` (1 GB) free, with the numbers (`disk_low`, 507). The same check runs before each attempt and every 8 MB while writing.
- **Restarts:** `running` and `verifying` become `queued` at load ("Resuming after the lab restarted."); `paused` stays paused. A `.part` whose size disagrees with the record is trusted by its size, with a history line. A file already at its final name with no `.part` is checked in place and completed (a crash between the rename and the save).
- **Pause, resume, cancel and retry** work as in Outpost, including pausing a transfer that is still winding down. Cancel removes only the lab's own `.part`.

### 3. Sources and the Hub through downloads, streaming builds, caps
- **Confirmation:** `UrlSource`, `PublicSource` and `HubSource` gain `confirmed_bytes`. Over 50 MB without it, the dataset fails with `download_not_confirmed` (409), naming the size. A public text is refused at request time; url and Hub sources are refused in the build. TinyStories' 1,924,281,556-byte training text is a new public text, with the Hub's published SHA-256 (checked online: `/api/datasets/roneneldan/TinyStories/tree/main` gives `lfs.oid` `c5cf5e22…`).
- **Checksums from the Hub:** I checked what the Hub really publishes with one GET each. The viewer's `/parquet` gives `url`, `filename` and `size`, but **no checksum**. The Hub's file tree `/api/datasets/<id>/tree/<rev>/<config>/<split>` gives each file's `lfs.oid`, which is its SHA-256 (e.g. `default/train/0000.parquet` → `77cf780c…`). The resolve URL 302s to the CDN (`us.aws.cdn.hf.co` or `us.gcp.cdn.hf.co`) with `accept-ranges: bytes`. `hub._checksums` makes that one tree request, at the conversion's commit, only when a file needs a download.
- **Builds:** `builds._downloader` finds the download for this dataset and key, or starts one; it resumes a paused one and retries one that needs attention (the person retrying the dataset is their action). It claims the download, waits while publishing `dataset.progress` (`stage: "download"`), and reads the file in place. Once the dataset is ready (under `_builds_lock`), a downloaded web or public file is moved into `datasets/<id>/sources/N-name` and a Hub Parquet file is removed; `service.placed()` records which. Cancelling a dataset pauses its downloads, retrying carries them on, and deleting the dataset cancels them (`forget_dataset`). An interrupted dataset (the lab stopped) is marked interrupted as before; its download carries on, and Retry uses the finished file without fetching it again (tested).
- **Streaming (no stage holds a large dataset whole):** a plain-text file over 64 MiB goes through three piece-wise passes in `build_process._read_large`: a check that it decodes as text throughout (`extract.decode_stream`, the same errors as `decode_text`); a clean of a run of passages at a time (`records.stream_passages` and `Cleaner.clean_passages`) into a temporary file, counted with `TextStats.add_stream`; then a split into records with `SplitWriter.add_stream`. Splits are re-read with `store.iter_source` / `records.iter_split_text` (a row group at a time; pyarrow's own read-ahead held several times more), hashed for `_same_text`, encoded piece-wise (`encoded._slices` gives exactly the old character slices; `encode_process.bpe_stream` carries a held chunk), and a character tokeniser is trained piece-wise. A byte-pair tokeniser learns from at most the first 50 million characters (`BPE_TRAIN_CHARS`), which leaves every dataset that existed before unchanged. Statistics keep at most 1,000,000 distinct words; past that they prune to the commonest half and add `words_approximate: true`. A page or PDF over 50 MB is skipped with a reason (for a download, `source_too_large`). A large build's time and CPU limits grow by 1 s per MB past the first 100 MB.
- **Cap:** `MODELLAB_MAX_DATASET_BYTES` (default 20 GB) is read by `sources.max_dataset_bytes()`; it lives there so the child does not import torch. It is enforced on a download's size, on a confirmed size (413 `dataset_too_large`), on Hub `max_bytes`, on any download of unknown size (counted as it arrives) and in `read_files` (counted file by file as it reads).

### 4. Tasks (`server/modellab/tasks.py`)
`TaskBoard` listens to every event through a new synchronous `EventBus.listen` (its exceptions are logged, never raised to the publisher). It lists work from the registers each kind already keeps: `builds._builds`, `store._converting`, `tokenisers.store._children`, `encoded._jobs`, `neurons._current`, the worker's active run and `RunStore.queue()`. The queue is cached and read again only after a `run.status` event. It adds no kinds of work and walks no folder per request; reading a name takes one small file per task. It takes its own lock only briefly, so it cannot deadlock against a register's lock held by a publishing thread.

### 5. Docs
- New `docs/downloads-and-tasks.md`: the network rule (the owner's ruling, stated), when a download is used, confirmation, the plan and controls, a download's page, the states table, how it keeps going, what the messages mean, the tasks list, and "at scale".
- `docs/data-pipeline.md`: a new "Large datasets" section with the measured memory.
- `docs/architecture.md`: the data folder, processes, API outline and network bullet brought up to date.
- `README.md`: the "makes no request to the internet" line corrected.
- `THIRD-PARTY.md`: "Ported from Outpost".

## The API, for the web page

Every error is `{"error": {"code", "message", "hint"}}` with its status. All times are ISO 8601 UTC strings except the speed samples' `t`, which is in Unix seconds.

### Download (the DTO used everywhere)
```
{ id, title, url, host,
  state: "queued"|"running"|"verifying"|"paused"|"needs_attention"|"completed"|"cancelled",
  received_bytes, total_bytes|null, bytes_per_second|null (running only, 5 s average), eta_seconds|null,
  message|null   ("Checking the file (40%)", "Waiting to try again in 12 s (attempt 3 of 8): …", "Waiting for a free slot", "Starting"),
  error: {code, message, hint|null}|null,
  attempts, attempts_allowed, next_attempt_at|null,
  purpose: {kind: "dataset", dataset_id, key, source}|null,
  content_type|null, file_path ("downloads/files/<id>/<name>"), placed_at|null ("datasets/<id>/sources/1-x.txt"), placed: "moved"|"removed"|null,
  created_at, started_at|null, finished_at|null, updated_at }
```
`error.code` values: `retrying` (while queued for its next attempt), `gave_up`, `not_found`, `refused`, `upstream`, `size_changed`, `size_mismatch`, `checksum_mismatch`, `too_large`, `disk_low`, `file_exists`, `download_failed`.

### Routes
| Route | Returns |
| --- | --- |
| `GET /api/downloads` | `{in_progress: [Download] (queue order), needs_attention: [Download] (newest first), history: [Download] (first 20, most recently finished first), history_total}` |
| `GET /api/downloads/history?offset=0&limit=20` (limit 1–200) | `{downloads, total, offset}` |
| `GET /api/downloads/plan` | `{concurrency, rate_limit_bytes_per_second|null, bytes_per_second|null (measured), assumed_bytes_per_second|null, basis: "measured"|"limit"|null, remaining_bytes, unknown_sizes, finishes_in_seconds|null, counts: {active, waiting, paused, attention}, queue: [{id, title, state, phase: "active"|"waiting"|"paused"|"attention", received_bytes, total_bytes, remaining_bytes|null, bytes_per_second, starts_in_seconds|null, finishes_in_seconds|null}], disk: {free_bytes|null, reserve_bytes, pending_bytes, free_after_bytes|null, enough}}` |
| `GET /api/downloads/settings` | `{concurrency, rate_limit_bytes_per_second|null}` |
| `PUT /api/downloads/settings` | body `{concurrency?: 1..8, rate_limit_bytes_per_second?: int ≥ 1 | null}` (null means no limit; unknown fields give 422) → the settings |
| `POST /api/downloads/pause-all` | `{paused: n}` |
| `POST /api/downloads/resume-all` | `{resumed: n}` |
| `POST /api/downloads/check` | body `{url}` → `{url, final_url, bytes|null, content_type|null, resumable, etag|null, needs_download, fetch_limit_bytes (50 MB), cap_bytes, over_cap, free_bytes|null, reserve_bytes, fits|null}`. This is one outbound request (`Range: bytes=0-0`), so only on the person's action. Errors are `fetch_failed` (400), naming the status or the refusal |
| `GET /api/downloads/{id}` | `{download: Download, source: {url, host, served_by, final_url, content_type, etag, last_modified, resumed_at}, integrity: {expected_bytes, size_ok|null, sha256_expected|null, sha256_actual|null, verified: bool|null}, destination: {file_path, part_path, placed_at, placed, data_dir, free_bytes, reserve_bytes}, timing: {created_at, started_at, finished_at, average_bytes_per_second, peak_bytes_per_second}, speed_history: [{t, bytes_per_second}] (≤ 600 points), events: [{at, state, detail?}] (≤ 100), attempts: {made, allowed, next_attempt_at}, rate_limit_bytes_per_second}`; 404 `download_not_found` |
| `POST /api/downloads/{id}/pause`, `/resume`, `/cancel`, `/retry` | `{download}`; 409 `download_conflict` when the state does not allow it (retry only from `needs_attention`; cancel only from unfinished states). Retry can also give 507 `disk_low` |
| `DELETE /api/downloads/{id}` | `{ok: true}`; only `completed` or `cancelled`, and not while a building dataset uses it (409). It also deletes the file if it is still in the downloads folder |
| `GET /api/tasks` | `{tasks: [Task]}`, running first, then waiting, then queued |
| `GET /api/datasets/public-texts` | each entry also has `sha256|null` and `needs_download` |
| `GET /api/hub/datasets/{id}` | each split also has `needs_download` and `download_bytes` (the total of its files over 50 MB, the minimum `confirmed_bytes`); `fetchable` is false only when the first file exceeds the cap |
| `POST /api/datasets` | `url`, `public` and `hub` sources take `confirmed_bytes`; `hub.max_bytes` may now be up to the cap; new errors `download_not_confirmed` (409), `dataset_too_large` (413) |

Task:
```
{ id ("dataset_build:<id>"), kind: "dataset_build"|"dataset_conversion"|"tokeniser_training"|"encoding"|"neuron_index"|"training",
  title, state: "running"|"waiting"|"queued", subject: {dataset_id?|tokeniser_id?|run_id?|split?|step?},
  stage|null ("download"|"read"|"decode"|"rows"|"convert"|"merges"|"encode"|"preparing"|"scanning"|"train"), label|null,
  done|null, total|null, unit|null ("bytes"|"files"|"rows"|"documents"|"merges"|"characters"|"windows"|"steps"),
  rate_per_second|null, eta_seconds|null (from the last minute), started_at|null, updated_at|null,
  waiting_for?: {kind: "download", download_id, state} (dataset_build only), queue_position? (queued training) }
```

### Events (on `/api/events`)
- `{"type": "download.updated", "download_id", "download": Download}`: on every change of state, and at most every 0.5 s while running or verifying.
- `{"type": "download.removed", "download_id"}`
- `{"type": "downloads.settings", "settings": {concurrency, rate_limit_bytes_per_second}}`
- There is no new event for tasks. The page should refetch `/api/tasks` on the events that already exist: `dataset.*`, `encoding.progress`, `tokeniser.*`, `neurons.*`, `run.status`, `run.step`.

### States and transitions
```
queued ─(slot free, retry time reached)→ running ─(whole)→ verifying ─(checks pass)→ completed
running/verifying ─(drop, stall, 408/425/429/5xx)→ queued (next_attempt_at = now + 2 s·2^(n-1), ≤ 5 min)
running/verifying ─(failed check, first time)→ running (from byte 0)
queued/running/verifying ─(pause)→ paused ─(resume)→ queued
queued/running/verifying ─(8 failures in a row, refused, gone, wrong size or checksum twice, disk low)→ needs_attention ─(retry)→ queued
any unfinished ─(cancel; removes .part)→ cancelled
completed/cancelled ─(DELETE)→ gone
at start-up: running/verifying → queued; paused, queued and needs_attention unchanged
```

### For the page
- To confirm a large web file: `POST /api/downloads/check`, show `bytes`, `fits` and `over_cap`, then create the dataset with `confirmed_bytes: bytes`.
- For Hub sources, use the split's `download_bytes`. The person confirms all of the split's large files, even though only as many as `max_bytes` needs are fetched (the real check confirmed 991 MB and fetched 248 MB); the page should say "up to".

## Tests and evidence

Files: `tests/test_downloads.py` (43 tests: the streaming fetcher, the manager, the routes, datasets through downloads), `tests/test_large_datasets.py` (7), `tests/test_tasks.py` (6), and additions to `tests/test_hub.py` (2 new, 3 updated to the new behaviour), `tests/test_sources.py` (public-texts shape), `tests/test_neurons.py` (a stand-in's signature) and `tests/dataset_children.py` (the memory child). All of them are offline: a fixture server on 127.0.0.1 that can drop a connection mid-body, refuse Range, change the ETag between attempts (deterministically, after its own drop), ignore If-Range, throttle, stall, and state a wrong or no length. Every new module also replaces the fetcher's name lookup with one that fails, so nothing can resolve a public name. (While writing `test_tasks.py`, one early version did reach example.org because I patched after posting; I fixed that and added the guard.)

The brief's step 1, all covered:
- resume after a cut (the file whole, ranges seen);
- a server without Range restarts and says so;
- a changed ETag restarts and says so, both with If-Range honoured and when the server ignores it;
- a wrong checksum or size fails, keeping nothing (no `.part`, no file);
- pause, resume and cancel; pause all and resume all;
- a speed limit, measured loosely;
- the at-once limit (never more than one at concurrency 1, in start order);
- state survives an app restart, and a paused download stays paused;
- a part file truncated behind the record's back is trusted by size;
- free-disk refusal with numbers, and running low mid-transfer;
- backoff then attention, then retry;
- a large url dataset built from a download, its mapped split giving the same 10 batches as in memory for the same seed and a 3-step run finishing;
- the tasks list shows a running run, a queued run and a building dataset.

Also tested:
- streamed against whole builds give identical records, stats, funnel, preview and fingerprint, with and without cleaning;
- fuzzers check `stream_passages`, `TextStats.add_stream`, `bpe_stream` and `_slices` against their whole-text forms (200k, 50k and 20k cases run once by hand; 3,000 or 2,000 cases each in the suite);
- the memory ceiling, measured in a child;
- the cap; a page too large to read;
- GIL release while hashing;
- Hub files downloaded with the tree's checksums and removed after reading, and a wrong Hub checksum needing attention;
- cancel then retry carrying on the same download, delete cancelling it, an interrupted dataset retried from its finished download, and the crash-between-rename-and-save case.

RED: commit 1's tests fail at collection on the old `fetch.py` (`AttributeError: module 'modellab.datasets.fetch' has no attribute 'TimeRules'`). The Hub tests describing "until downloads arrive" were changed to the new behaviour. I did not keep RED output for every later test.

**Full suite (last run, `uv run pytest -q --basetemp=…`): 1109 passed, 1 failed, 15 deselected in 178.89 s.** The failure is `test_docs::test_the_glossary_has_every_term_the_teaching_text_uses` (concern 2). Baseline at the start was 1052 passed in 150.8 s. The slowest new tests:

| Seconds | Test |
| --- | --- |
| 6.6 | `test_a_large_build_stays_under_a_memory_ceiling_far_below_reading_it_whole` |
| 2.0 | `test_the_speed_history_and_plan` |
| 1.2 | the hashing GIL test |
| 1.1 | `test_a_dataset_trains_from_the_mapped_shards_of_a_downloaded_split` |
| 1.1 | `test_the_lists_and_the_controls_over_http` |
| 1.05 | `test_pause_all_and_resume_all` |

`test_downloads.py` takes about 12.5 s in all, and was stable over 4 consecutive runs.

### Measurements
- **Memory**, in a child process, with each stage's peak measured from `VmHWM` reset through `/proc/self/clear_refs`. This matters because `ru_maxrss` survives `exec` and reported pytest's own peak. At a reduced scale (16 MB of text, pieces scaled to 256 KiB): built +13 MiB and encoded +19 MiB against a 32 MB ceiling, while a whole read took +54 MiB. At 12 MB and 36 MB the streamed growth stayed at 15 MiB, while a whole read went from 70 to 130 MiB. At the lab's own settings (by hand, 1.01 GB text): built in 160 s with peak +104 MB; a character encode into 32M-id shards brought it to +235 MB in all.
- **GIL:** a torch loop on another thread ran at 97–101% of its speed while a 1 GiB file was hashed repeatedly at about 1.4 GB/s, with 4 MiB or 64 KiB blocks. The suite test asserts at least 60%, with torch at the lab's thread count.

### Manual check against the real internet (2026-11-29)
1. **A public text of a few MB, paused and resumed:** TinyStories `TinyStories-valid.txt` (19,447,282 B), through the manager with a 2 MB/s limit, which measured 1.93 MB/s. I paused it at 5,038,232 bytes, and the part stayed the same size for 2 s. After resuming, the server was asked for the rest from that byte (`resumed_at` 5,038,232, served by `us.gcp.cdn.hf.co`), and the file matched the Hub's SHA-256 (`94e43181…`, verified True). History: queued, running, paused, queued, running, verifying, completed.
2. **A Hub Parquet file over 50 MB, cut off and resumed:** `roneneldan/TinyStories` `default/train/0000.parquet` (248,731,111 B) at conversion commit `37346026…`, with the SHA-256 from the tree (`77cf780c…`). I cut it off at 77,334,363 bytes by stopping the manager, as when the lab stops, and a new manager resumed from exactly there ("Resuming after the lab restarted."). It was whole in 2.0 s and verified True.
3. **The full app path:** `POST /api/datasets` with a Hub source for TinyStories train. Unconfirmed, it failed with `download_not_confirmed` ("4 Parquet files over 50 MB, 991 MB in all"). Confirmed, it downloaded file 1 of 4, took the first 55,898 rows (49,999,531 bytes, "Stopped at the limit of 50,000,000 bytes of text."), and was ready in 13 s. The download ended `completed`/`removed`, `downloads/files` was empty, and `/api/tasks` showed the stages (download in bytes, then rows).

## Self-review
- I fixed what I found: a race between pausing and a worker starting; queue order tied at one-second `created_at` (it now uses `order`, in nanoseconds); a wrong message for a server with no length sending too much; the crash-between-rename-and-save case; the board's lock ordering; and several test races, each fixed by reading state under the manager's lock.
- `service.py` is 1,100 lines, about the size of Outpost's `service.ts` (1,255). It is one responsibility, but long, and could be split (records/state versus transfers) if a reviewer prefers.
- `exact_duplicates` and `near_duplicates` keep per-passage state, so on a very large dataset their memory grows with it (about 100 B a passage). This is documented, not bounded.

## Concerns
1. **Suite time: 178.9 s against a 180 s budget.** It held on the last run, but with no margin, and timings vary with what else is running on the machine (one run gave 172 s). If it must have headroom, the memory-ceiling test (6.6 s) is the one to mark `slow`.
2. **`test_docs::test_the_glossary_has_every_term_the_teaching_text_uses` fails, and not from this task's code.** The web agents' commit `32b7eda` moved the teaching text into `web/src/content/explain/*.ts`, and the server's docs test, still reading `explain.ts`, broke (two failures). I fixed the test to read the parts (1a6346e), which shows the real gap: seven terms in the newer Explore text have no glossary entry (`attention bias`, `decoupled`, `direct`, `direct contribution`, `the run's own next batch`, `the weight with the largest gradient`, `total effect`). That is for whoever owns that text and the glossary.
3. **http stays allowed for downloads**, as the existing fetcher allows it (never https→http). The dispatch called the fetcher "https only", which it is not; I did not tighten it.
4. **Confirmation for Hub splits:** the person confirms the total of all of a split's large files (991 MB for TinyStories train), even when the text budget means fewer are fetched. That is conservative and simple; the page should word it as "up to".
5. **An existing test race (not mine):** `test_a_failed_dataset_can_be_retried_from_what_was_asked` failed once in about ten runs. `info.json` says ready a moment before `request.json` is removed, and the test reads between the two. I left it alone.
6. **The web half** still needs: the page, an explain topic `downloads`, navigation and types. The tinystories-train public text is offered now, and picking it without confirmation gives `download_not_confirmed` until the page lets the person confirm.

---

# Fix round 1

Status: **DONE**. Suite: **1131 passed, 15 deselected in 167.13 s** (budget now 240 s), with `test_docs` passing again since the glossary entries landed.

## Commits

| SHA | Subject |
| --- | --- |
| b455671 | Downloads: records and their views apart from the queue and transfers (a move) |
| 9dc4027 | Downloads: paths made from the id, and the person's pause or cancel always stands |
| 78cc6b8 | Datasets: Hub sources confirmed by any route, the cap and the disk held across a build |
| c668f66 | Docs: downloads and large datasets, as the code now does them |

## What changed, finding by finding

**Step 0, the split (b455671, a pure move).**
- `downloads/records.py` (`DownloadRecords`) holds the records on disk, settings, samples and every view: `to_dto`, `lists`, `history`, `detail`, `plan`.
- `downloads/service.py` (`DownloadService(DownloadRecords)`) holds start and controls, the build hooks, the scheduler, workers and transitions.
- An AST comparison of every function before and after shows only `__init__` (split in two) and `detail`/`plan` changed: they read the limit from the setting the limiter is made from, rather than from the limiter.

**Important 1, trusted paths (9dc4027).**
- Every path is now built as `downloads/files/<id>/<file_name>` (`folder_of`, `file_path`, `part_path`).
- At load, `_problem` refuses a record unless:
  - its id is 12 hex characters and matches its file's name;
  - its state is a known one;
  - `file_name == safe_file_name(file_name)`;
  - `file_path` is exactly `downloads/files/<id>/<name>`;
  - and the folder, links followed, is `downloads/files/<id>`.
- A refused record is renamed `<id>.json.quarantined`, the reason is logged, and it is never acted on.
- Every deletion goes through `_remove`, and the final rename through `_rename_into_place`. Both re-check that the path is in the download's own folder. The fetcher's deletions go through `Transfer.discard`, which is the same helper.
- Records written by my earlier version (with `file_path` and no `file_name`) derive the name from a well-formed path, and are then checked the same way.
- Tests (crafted records), with the outside file unchanged in every case:
  - `../outside/victim.txt` in a completed record (remove);
  - a traversal name in a queued record (cancel);
  - an absolute path in a paused record (`forget_dataset`);
  - an absolute path in a queued record (the "already in place" check, which never starts);
  - a download folder that is a symlink elsewhere;
  - `_remove` called directly with outside and `..` paths.

**Important 2, the person's pause or cancel stands (9dc4027).**
- Every worker-side state change goes through `_advance(record, worker, expect, state)`. Under the lock, it proceeds only while the stop flag is clear and the state is the one expected; otherwise it raises `FetchStopped`. This covers:
  - running → verifying, after a fetch and in the in-place check;
  - verifying → running, for the refetch;
  - the final rename, which also requires `verifying`;
  - the start of a run, which requires `queued`.
- `_finish` never moves a record out of `paused` or `cancelled`. A cancelled download keeps none of its files: the part, and a file already at its final name. `cancel()` with no worker removes both too.
- The fetcher looks at the stop flag before each request, so no request is made after a pause or cancel.
- `_load` only ever re-queues `running` or `verifying`, so a paused or cancelled record is never queued at start-up.
- Tests hold the worker at the exact point with events:
  - a pause as the in-place check begins: it stays `paused`, and resume completes it without a request;
  - a cancel during the in-place hash: `cancelled`, and the file is removed;
  - a cancel during the final hash of a bad-checksum file: `cancelled`, exactly 1 request, nothing left, and **after a restart still `cancelled` with no further request**;
  - a pause during the same hash: stays `paused`, 1 request.

**Important 3, Hub sources (78cc6b8).**
- `hub.gather` requires `confirmed_bytes ≥` the listed total whenever the listed files come to more than 50 MB, or `max_bytes` is more than 50 MB. Otherwise it raises `download_not_confirmed`: "may fetch up to N MB …, it fetches only as many as the text asked for needs".
- It then asks the build's `room(listed)` before fetching anything.
- `take(size)` counts each file against the cap before it is fetched.
- The split detail now has `needs_confirmation` and `download_bytes_at_most` (renamed from `download_bytes`; it is the total of all the split's files).
- Tests:
  - many small files totalling over the limit are refused unconfirmed with nothing fetched, and build once confirmed;
  - `max_bytes` over 50 MB is refused unconfirmed;
  - a split with a large file is refused unconfirmed with nothing fetched;
  - a confirmed split that would not fit on the disk is refused at the request (507), before any request is made.

**Important 4, cap and disk across the build (78cc6b8).**
- **Running total.** `check_sources` sums the confirmed sizes against the cap (413). `_gather` keeps a `_Budget` that every source takes from before it is fetched or downloaded: folder files, uploads, pasted text, in-memory fetches, downloads and Hub files. A download of no stated size gets `limit_bytes` equal to what is left, enforced as the bytes arrive; the fetcher's `too_large` applies.
- **Before a build.** `_planned` estimates downloads, plus the text copied in (uploads, pasted text, a Hub split's `max_bytes` of text, fetched-in-one-go files at their 50 MB most), plus records at `RECORDS_PER_TEXT_BYTE` = 0.75 of all the text, plus the largest file's cleaned copy if there are cleaning steps. I measured the records at 0.51 of the text on TinyStories-valid (19 MB → 9.96 MB) and 0.69 on random words. `_check_room` refuses (507) unless `free - pending downloads - needed ≥ reserve`, with the breakdown in the message. This runs at request time (`create` and `retry_dataset`, background builds) and again once the sources are in, with the real file sizes.
- **During the build.** `_read_in_child` looks at the free disk every 0.5 s while the reading or decoding child writes. Below the reserve it ends the child with `disk_low`; the staging folder, and so every partial file, is removed by `_run`'s `finally`.
- **No cleaned copy without steps.** `_read_large` writes no temporary copy when there are no cleaning steps: it counts as it reads and splits from the file itself.
- **Reserve ruling.** `DownloadService.reserve()` is `max(1 GB, hardware.WARN_CHECKPOINTS (3) × checkpoint_bytes())`, where `TrainingWorker.checkpoint_bytes_ahead()` is the active run's checkpoint size (its estimate, or its latest checkpoint), or else the first queued run's latest checkpoint or its kind's `disk_estimate`, or None. The app wires it in, and downloads, `check_room` and builds all use it.
- Tests (faked free space):
  - two confirmed sources over the cap together: 413 with no request;
  - a build that would not fit: 507 naming downloaded, records and cleaned copy, with no request;
  - the disk running low while the child reads: the dataset fails `disk_low` and no staging folder is left;
  - an unknown-size file confirmed as "unknown" is built, and with the cap below its size stops `too_large` as it arrives;
  - the reserve's arithmetic, including a failing estimate;
  - `checkpoint_bytes_ahead` with a running and a queued run.

**Minors.**
- **Hub wording:** `download_bytes_at_most`, and "up to" in messages and docs.
- **Unknown length:** `UrlSource.confirmed_bytes` accepts `"unknown"`. Unconfirmed, the hint names it.
- **Attempts:** an attempt counts as progress only if the kept `.part` is larger than its best so far. There is also a hard cap of `TOTAL_ATTEMPTS` = 50 attempts in all, reset by Retry. Tested against a server that ignores Range and drops every time: it gives up within 5 requests.
- **Durability:** the `.part` is fsynced before the final rename, and the record is written durably (fsync) when completed. The docs say what this protects, and that a file found in place is checked before use.
- **Speed limit:** minimum 16 kB/s (`MIN_RATE_LIMIT`, 422 below it). A change of the limit ends any wait at once (the limiter's `generation`). Tested: raising it from 16 kB/s finishes the rest in under 2 s.
- **`check_room`** counts the other unfinished downloads' remaining bytes (`pending_bytes`).
- **Duplicate steps:** I measured about 110 B a passage for exact and 640 B for near. Past `REMEMBERED_BYTES` (1 GB of the child's 2 GB) the build stops with `cleaning_too_large`, naming the step, the limit and the number of passages. The docs give the capacity: about 9 M passages (4–5 GB of prose) for exact, 1.5 M (about 0.8 GB) for near. Tested with the limit scaled down.
- **History** keeps the 200 most recent finished downloads; older ones go when nothing of theirs is left on disk. `_schedule` sorts only the queued records.
- **Character tokeniser:** a training split over 50 M characters (`CHAR_IN_REQUEST_CHARS`) trains on a thread. It returns `training`, then publishes `tokeniser.ready`/`failed`, is stopped at shutdown, and is listed in the tasks view ("Training a character tokeniser…", unit null). Tested.
- **Size check:** `POST /api/downloads/check` waits at most 10 s for the first byte (`CHECK_SECONDS`) and says so.
- **Tests:** no live thread named `downloads` or `download-<id>` after `close()`; the app test asserts the scheduler thread is dead; the GIL threshold is loosened to 30%; the flaky `test_a_failed_dataset_can_be_retried_from_what_was_asked` now waits in the test for `request.json` to go.
- **http ruling** is in the docs, with the reason and what is lost. A file without a published checksum is protected by size only, and the docs say what that misses.
- **Task 35:** a comment at `_place_downloads` explains that moving a download into its dataset assumes one file system (`os.replace`) and what a storage location must do instead (copy, check against the SHA-256, remove). `test_a_downloaded_file_is_moved_into_its_dataset_not_copied` holds the assumption by inode.
- **Docs:** `docs/downloads-and-tasks.md` is corrected throughout to what the code does (Size, Disk, controls, history, states, the record-path rule, attempts, checksums, http, fsync, messages, tasks). `docs/data-pipeline.md` covers the cleaning capacity, splitting with no copy, and the background character tokeniser.

## API changes since the first report
- `PUT /api/downloads/settings`: `rate_limit_bytes_per_second` must be ≥ 16000 (or null).
- `POST /api/downloads/check`: a first-byte limit of 10 s; past it, `fetch_failed` "nothing of the file arrived within 10 seconds".
- `GET /api/hub/datasets/{id}`, each split: `download_bytes` is replaced by **`download_bytes_at_most`**, and **`needs_confirmation`** is new. The page should ask for confirmation, "up to `download_bytes_at_most`", when `needs_confirmation` is true or the source's `max_bytes` is over 50 MB.
- `POST /api/datasets`:
  - a `url` source's `confirmed_bytes` may be `"unknown"`;
  - a background build may now fail at the request with **`disk_low` (507)**, its message naming downloaded, text and records, cleaned copy and pending downloads against free and reserve;
  - a confirmed total over the cap gives `dataset_too_large` (413);
  - the same `disk_low` check applies to `POST /api/datasets/{id}/retry`.
- **New dataset failures:**
  - `disk_low` during the build: "The disk ran low while the dataset was being made …; what it had written was removed";
  - `dataset_too_large` mid-build, naming the source that would pass the cap;
  - `cleaning_too_large`.
- **Download records:**
  - `error.code` `gave_up` now mentions the attempts made in all;
  - a cancelled download's `file_path` no longer exists;
  - the reserve in `detail.destination.reserve_bytes` and `plan.disk.reserve_bytes` is still the 1 GB floor, while the effective reserve can be higher with a run training (the "not room" messages give the effective one).
- **Tokenisers:** `POST /api/tokenisers` with `type: "char"` may now return `status: "training"` for a large split; watch for `tokeniser.ready` or `tokeniser.failed`, as with byte-pair.
- **Tasks:** a `tokeniser_training` task may be a character tokeniser (title says so; `unit` null).
- **State rule for the page:** pause and cancel always win. A download never moves out of `paused` or `cancelled` by itself.

## Tests run while working, and the final run
- Downloads, tasks, Hub, builds, datasets, sources and large-dataset files: run after each change. The last focused run gave 279 passed, and after the minors, `test_large_datasets`, `test_tokenisers_*` and `test_tasks` gave 55 passed.
- Full suite at the end: `cd server && uv run pytest -q --basetemp=<private>` gave **1131 passed, 15 deselected in 167.13 s**.
- The slowest tests are the existing training tests, then the memory-ceiling test at 6.4 s.

## Remaining notes
- The plan's `disk.reserve_bytes` and `detail.destination.reserve_bytes` report the 1 GB floor rather than the checkpoint-based reserve. Computing the effective one there would put a walk of the run queue into every plan request. I left it, and the messages give the real figure.
- The build's text estimate for a Hub source is its `max_bytes` (50 MB by default, up to the cap), so a large `max_bytes` asks for room it may not use. This is conservative by design.

---

# Fix round 2

Status: **DONE**. Suite: **1143 passed, 15 deselected in 173.80 s** (budget 240 s).

## Commits

| SHA | Subject |
| --- | --- |
| 4ec479d | Downloads: never follow a link to a download's files; limits, Hub ceilings and retries counted right |
| 6e42fe0 | Docs: the Hub's confirmed ceiling, links refused, set-aside records, and what fsync guarantees |

## Important 1: the part and final file are checked, and never followed

- **The check.** `DownloadRecords._unsafe(record, path)` requires the path to be in the download's own folder. The folder is resolved; the file itself is not, so a link is judged as a link. The file must also be absent or a plain file (`lstat`, never a link).
- **At load.** A record whose partial or final file fails that check is set aside with its reason, e.g. "has a partial file that is a link".
- **Sizes.** Every size of a download's file uses `own_size`, which is `lstat`-based and refuses unsafe files.
- **Opens.** Every open goes through `open_own`. It checks first, then opens the download's folder with `O_DIRECTORY|O_NOFOLLOW`, then opens the file relative to it (`dir_fd`) with `O_NOFOLLOW|O_CLOEXEC`, then checks the open handle with `fstat` (`S_ISREG`). Windows has no `O_NOFOLLOW`; there the `lstat` check is what there is.
- **Where it is used:**
  - the fetcher's append and fresh write (`Transfer.open_part`);
  - the fetcher's sizes (`Transfer.part_size`);
  - `_hash`;
  - `_durable` (fsync);
  - the in-place check (a final file that is a link is never hashed or taken as in place);
  - `_rename_into_place` (both names checked first).
- **When a file is unsafe at run time.** The worker ends `needs_attention` with code `unsafe_file`. The check before the worker's `try` used to kill the worker thread; it is now handled there too. `retry()` answers 409 `unsafe_file`.
- **Tests:**
  - a well-formed `running` record whose `f.bin.part` links to an outside file is set aside at start-up, with no request and the outside file unchanged (8 bytes);
  - a part made a link while paused is refused on resume (`unsafe_file`), with no request;
  - a final file that is a link, of the right size and checksum, is never hashed (the hash is counted at zero) and needs attention, then is set aside at the next start.

## Important 2: a download's own limit holds

- In the fetcher, a stated total (from Content-Length or Content-Range) over `transfer.max_bytes` is refused before any of the body is taken: `too_large`, "None of it was taken."
- The in-body limit is now `min(stated, max_bytes)`, and passing `max_bytes` gives `too_large`.
- In the service, `limit_bytes` of 0 now means 0 (it used to fall back to the cap).
- Tests: `limit_bytes=100_000` against a 300 kB file served with a length gives `too_large` with no part kept; `limit_bytes=0` gives `too_large`.

## Important 3: the Hub rule

The rule I chose: **`confirmed_bytes` is the most a Hub source may fetch.**
- Files are fetched in order, a file at a time.
- Just before each one starts, its size is charged to the confirmed bytes, to the dataset's cap (`_Budget.take`) and to the free disk (`room(size)`, with the reserve and the other downloads under way).
- Taking stops at the text limit (`max_bytes`), or before a file that would pass the confirmed bytes or the cap. The source's note says which: "Stopped before file 2 of 3: it would pass the N bytes confirmed for this source."
- It fails only if not even the first file can be taken. Confirmation is needed (as before) whenever the listed files come to more than 50 MB or `max_bytes` is more than 50 MB, and must be at least the first file's size.
- At request time, `check_sources` no longer counts a Hub ceiling against the cap, and `_planned` counts no Hub Parquet bytes, since they are charged and checked file by file.
- The wording is "may fetch up to X MB (N Parquet files), taken a file at a time until the text limit is reached". The hint gives the first file's size as the least and the total as "would allow every file".

Tests:
- a split far larger than the cap (cap set just above the first file), with `max_bytes=500` and a confirmation ten times the listing, is ready, having fetched only `0000.parquet`;
- a confirmation smaller than the first two files stops before file 2 with the note.

## Important 4: a retry counts only what is left

- `_planned(..., dataset_id)` looks up the dataset's own download for each large web or public source (`service.find`). It counts `size - received_bytes` for one unfinished, and nothing for one completed.
- `_check_room(..., except_dataset=)` and `pending_bytes(except_dataset=)` leave the dataset's own downloads out of "the downloads under way". The checks at request time, at retry and once the sources are in all pass it.
- Test: an interrupted dataset whose 200 kB download finished is retried with 250 kB free and no reserve. It is accepted and becomes ready; before this fix it was refused, as 350 kB was counted.

## Minors

- **Field types.** `_problem` checks the kinds of every field the lab does sums or comparisons with (`_FIELD_TYPES`), plus non-negative sizes and a SHA-256 of the right form. Fields added since the first records (`attempts_made`, `best_bytes`, `limit_bytes`, `attempts`) get their defaults first. Tested: `total_bytes: "lots"` is set aside and `pending_bytes()` gives 0, not a TypeError.
- **The reserve is re-evaluated** every `RESERVE_SECONDS` (5 s) in the 8 MB disk check. The docs say a run queued later is counted within about five seconds ("does not push", not "can never").
- **`attempts_made`** counts failed attempts only. It is incremented in `_finish`'s retry branch, so pauses, resumes and restarts no longer count.
- **fsync.** The folder is fsynced after the final rename and after a durable record write (`_fsync_folder`). The docs now say what is guaranteed (file systems and disks that honour fsync) and what is not (disks that acknowledge unwritten data, network shares, Windows, where folders cannot be fsynced), and that the in-place size and checksum check catches what remains.
- **Grammar:** "The sources together come to …" for several; "… is …" for one (`_check_cap(..., plural=True)`). Tested.
- **`POST /api/downloads/check`** judges `fits` as `free - pending - size >= reserve()`. It now returns the effective `reserve_bytes` and a new `pending_bytes`.
- **`_read_settings`** raises a stored speed limit below 16 kB/s to `MIN_RATE_LIMIT`, which now lives in `records.py`.
- **Cancelled downloads whose files remain** have their `.part` and file removed at load (through `_remove`). Tested.
- **Set-aside records** are kept as `<id>.quarantined` with the reason in `<id>.quarantined.reason`. They are listed by `set_aside()`, and in `GET /api/downloads` as `set_aside: [{id, reason}]`. `DELETE /api/downloads/set-aside/<id>` removes one: the record file, its reason, and, for an id of the lab's own form, `files/<id>/`. A link there is removed as a link; a real folder is removed with `rmtree`, which does not follow links inside it. Only names actually listed can be removed (404 otherwise). Tested: a set-aside record whose part links outside is removed with its folder, the outside file is untouched, and `../../outside` gives a 404.

## API changes since fix round 1

- **`GET /api/downloads`** gains `set_aside: [{id, reason}]`.
- **New route:** `DELETE /api/downloads/set-aside/{id}` → `{ok: true}`, or 404.
- **`POST /api/downloads/check`:** `reserve_bytes` is now the effective reserve; `pending_bytes` is new; `fits` counts both.
- **Download `error.code`** gains `unsafe_file`. `too_large` can also mean "the server says the file is more than this download may take; none of it was taken".
- **Hub sources:** `confirmed_bytes` is a ceiling; it need only be at least the first file's size. The detail's `download_bytes_at_most` is still the total, and the page should say "up to X, taken a file at a time until the text limit is reached". A Hub `confirmed_bytes` over the cap is no longer refused. A source may now end ready with a note "Stopped before file k of n: it would pass the … bytes confirmed" or "…: … would bring the dataset to …".
- **`POST /api/datasets/{id}/retry`** no longer counts the dataset's finished downloads against the disk.

## Tests

- Run while working: `test_downloads.py` (67, then 70), and `test_hub.py`, `test_dataset_builds.py`, `test_datasets.py` and `test_sources.py` together (283 passed).
- The hashing GIL test failed once in a focused run while the machine was loaded (512 against 20,422 steps a second alone); it passed in every run after, including two full runs of the file.
- Full suite at the end: `cd server && uv run pytest -q --basetemp=<private>` gave **1143 passed, 15 deselected in 173.80 s**. The slowest are the existing training tests and the memory-ceiling test (6.6 s).

---

# Fix round 3

Status: **DONE**. Suite: **1162 passed, 15 deselected in 178.11 s** (budget 240 s).

## Commits

| SHA | Subject |
| --- | --- |
| b73fa81 | Downloads: one no-follow module for every file operation, a full record schema, a queue that survives |
| 35bb943 | Docs: why the downloads folder is handled so carefully, and what holds on Windows |

## Closing the class: `downloads/safefs.py`

`Folder` is the only way the download manager touches its folder.
- **Folders.** `Folder.at(<data>/downloads)` opens the downloads folder by its path, refusing a link at its last part. `folder(name)` opens a subfolder with `O_DIRECTORY|O_NOFOLLOW` relative to its parent's descriptor. Every operation names one entry by a plain name (no separators, not `.` or `..`).
- **Opening files.** `open(name, mode)` opens with `O_NOFOLLOW` (and `O_CLOEXEC`) by `dir_fd`, then checks the open file with `fstat`: a plain file with `st_nlink == 1`. Mode `"wb"` first unlinks any entry of that name (a link is removed as a link), then creates with `O_EXCL`. `ELOOP` or `EMLINK` from the open becomes `UnsafeFile`.
- **Reading and writing.** `read`, `append` and `write` all go through `open`. `write` writes a fresh `.{name}.tmp` (made with `O_EXCL` after unlinking a stale one), renames it into place by descriptor, and, when asked to be durable, fsyncs the file and the folder.
- **Renaming.** `rename(src, dst)` checks the source, renames by `src_dir_fd`/`dst_dir_fd`, then `lstat`s the result. Anything but a plain single-link file is removed and refused.
- **Moving out and removing.** `move_out(name, target)` moves a finished file into a dataset, renaming by `src_dir_fd`. `remove_folder(name)` removes a link as a link, and a real folder with `shutil.rmtree(name, dir_fd=)` (which avoids following links on Linux and macOS). There are also `remove_folder_if_empty`, `unlink`, `lstat`, `size` (refuses a link or a hard link), `names` and `fsync`.
- **Windows** has no `O_NOFOLLOW` or `dir_fd`. The module falls back to `lstat`, then open, then a check of the open file. Its docstring and the docs say exactly what remains: a link swapped in between those two steps, or a junction on `files/<id>`, is followed there. The supported platforms are macOS and Linux.

What now goes through it:
- in `records.py`: records (`_save`), settings, samples (append, count, thin and read), reason files (write and read), quarantine (renaming a plain record file; a record file that is a link or hard link is removed as itself), the load walk (`names`, `read`, stray `.tmp` removed), the part and final file (`own_size`, `open_own`, `_remove`, `_rename_into_place`, `_durable`), and history trimming;
- in `service.py`: `start`, `remove` and `remove_set_aside`;
- in `fetcher.py`: its path-based fallbacks are gone, and it uses only the manager's `open_part`, `part_size` and `discard`;
- in `datasets/builds.py`: the finished file is moved into its dataset (`service.move_into`) or removed (`service.drop_file`) through the manager.

**The guard test.** `test_nothing_in_the_download_manager_touches_its_folder_but_through_safefs` walks the AST of every module in `server/modellab/downloads/` except `safefs.py`. It flags:
- any `open()` call;
- any `os.*` or `shutil.*` call other than `fsync`, `fstat`, `close` and `getenv`;
- any call of `open`, `write_text`, `read_text`, `read_bytes`, `write_bytes`, `unlink`, `rmtree`, `rmdir`, `mkdir`, `glob`, `iterdir`, `lstat`, `symlink_to`, `fdopen`, `truncate`, `rename`, `exists`, `is_file` or `is_dir` on anything but a `Folder` (`own`, `root`, `files`, `folder`, `Folder`).

The allow-list of call sites outside the module is empty. Run over the previous commit's version of the package, the same scan finds 37 such calls, so it bites.

**What is still outside it.** The dataset build's reading child opens a finished download by its path, as it reads every source. `service.wait()` checks the file once more (a plain single-link file) just before handing over that path, and the move into the dataset goes through the manager. A link swapped in between that check and the child's read is not covered. Under the threat model (a damaged or prepared folder, not something racing the lab while it runs) I left it so, and note it here.

## Important 1
- **The reason file.** `_quarantine` writes `<id>.quarantined.reason` with `Folder.write`. A pre-placed link of that name is replaced by the rename, never written through.
- **Listing.** `set_aside` reads reasons with `Folder.read`. A reason file that is a link or hard link is not read; the reason given is "its reason file is a link or not a plain file, so it was not read".
- **Temporary names.** `_write_json` is gone. Every whole-file write uses a fresh `O_EXCL` temporary, so a pre-placed `.{name}.tmp` link is unlinked, not followed.
- Tests:
  - a pre-placed `.reason` link to a secret is left intact and not in the listing, and a reason replaced by a link afterwards is not read;
  - `.{id}.json.tmp` and `.settings.json.tmp` left as links to an outside file: saving a record and the settings leaves it intact, and the settings are saved.

## Important 2
- **The schema.** `_FIELD_TYPES` now lists every field the lab reads: `id`, `state`, `file_name`, `file_path`, `url`, `title`, `created_at`, `updated_at`, `started_at`, `finished_at`, `order`, `received_bytes`, `total_bytes`, `expected_bytes`, `limit_bytes`, `checked_bytes`, `attempts`, `attempts_made`, `best_bytes`, `refetched`, `resumed_at`, `served_bytes`, the checksums and validators, `served_by`, `final_url`, `content_type`, `next_attempt_at`, `events`, `purpose`, `error` (which must also have string `code` and `message`), `placed` and `placed_at`. Each has its allowed kinds; a bool is never taken for an int. Fields added since the first records get defaults from `_FIELD_DEFAULTS`; unknown fields are ignored. Any mismatch sets the record aside.
- **The scheduler.** `_schedule` wraps each pass in `try`. `_admit` falls back to the unsorted order if sorting fails, and gives each record its own `try`. A record that cannot be started is set to `needs_attention` with `record_damaged`, and the queue carries on.
- Tests:
  - `"order": "zzz"` beside a good record: the good one completes, the scheduler thread is alive, and the bad one is set aside naming `order`;
  - `_run_worker` raising for one record: the other completes, the bad one ends `record_damaged`, and the scheduler is alive.

## Minors
- **Hard links:** a part or final file with `st_nlink != 1` is refused on open and in the load check. Tested: a part hard-linked to an outside file gives `unsafe_file` ("has another name elsewhere (a hard link)") with no request and the file untouched, and is set aside at the next start.
- **`remove_set_aside`** gives 409 when a live record has that id, and removes `files/<id>/` before the record files, so a failed folder removal leaves the entry listed. Records named the round-1 way (`<id>.json.quarantined`) are listed by their id and removed. Tested.
- **`_rename_into_place`** renames by the folder's descriptor, then looks at the result, removing and refusing anything that is not a plain single-link file. Tested: a part that is a link is refused, and no final file appears.
- **`_download_needed`** now says, when `confirmed_bytes` is below the first file, "was confirmed for at most N bytes, less than its first Parquet file, which is M bytes". Tested.
- **Per-file Hub disk check:** `_room_for_file` finds the file's own download (if begun), counts only what it has left, and excludes only that download from the pending bytes, so the dataset's other unfinished downloads are still counted.
- **Budget refunds:** `_Budget.give` returns the charge for a file that is not fetched after all (`hub_file_too_large`, or a failed room check).
- **A smaller confirmation is honoured** as the most to fetch even when the listing and `max_bytes` are both within 50 MB. Tested: confirming only the first file's size stops before file 2, with the note.
- **ELOOP** surfaces as `unsafe_file`.
- **Windows:** the module docstring and `docs/downloads-and-tasks.md` say exactly what protection remains.
- **Threat model:** a paragraph in `docs/downloads-and-tasks.md` ("Why the downloads folder is handled so carefully").

## API changes since fix round 2
- **Download `error.code`** gains `record_damaged`; `unsafe_file` now also covers hard links.
- **`DELETE /api/downloads/set-aside/{id}`** can answer 409 `download_conflict` when a live download has that id.
- **Hub sources:** a `confirmed_bytes` below the first file gives `download_not_confirmed` naming both numbers. A `confirmed_bytes` given for a small split is honoured as its ceiling.

## Tests
- Run while working: `test_downloads.py` (70, then 79) and `test_hub.py` plus `test_dataset_builds.py` (168 passed with the downloads file), including all the crafted-record tests.
- Full suite at the end: `cd server && uv run pytest -q --basetemp=<private>` gave **1162 passed, 15 deselected in 178.11 s**.

---

# Follow-up after re-review 3: availability

Status: **DONE**. Suite: **1172 passed, 15 deselected in 181.64 s** (budget 240 s).

## Commit
| SHA | Subject |
| --- | --- |
| 2accb9e | Downloads: a prepared or damaged folder never stops the lab starting or listing downloads |

## Exactly what changed

**1. FIFOs (`safefs.Folder.open`)**
- Every file open adds `O_NONBLOCK`.
- After the `fstat` check (a plain file with one link), the flag is cleared with `fcntl.F_SETFL`.
- `ENXIO` (a FIFO with no writer) and `EISDIR` become `UnsafeFile`.
- So a FIFO at `<id>.json`, `settings.json` or `<id>.quarantined.reason` is refused at once:
  - the record is set aside;
  - the settings fall back to their defaults;
  - the reason reads "…not read".
- Test `test_a_fifo_where_a_record_settings_or_reason_should_be_never_hangs_the_lab` (skipped where `mkfifo` is missing): start-up, `lists()` and `remove_set_aside` each finish within 5 s.

**2a. A link at the downloads folder or at `files`**
- `Folder.at` resolves its path before opening.
- `DownloadRecords.__init__` resolves the downloads folder and `files` once: `self.root` and the new `self.files_root`.
- `_own`, `folder_of`, `_remove_folder_if_empty` and `remove_set_aside` open `Folder.at(self.files_root)`. Everything inside is still opened without following links.
- Documented in `docs/downloads-and-tasks.md` and in the `safefs` docstring.
- Test: with both `downloads/` and `downloads/files` as links elsewhere, a download completes into the linked location.

**2b. A folder under a temporary name**
- At load, a `.*.tmp` entry that is a folder is left alone and logged; any other entry of that form is unlinked.
- Test: a folder named `.x.json.tmp` is left in place and start-up goes on.

**2c. A download manager that cannot start**
- `open_service` turns any exception from `DownloadService(...)` into `downloads_unavailable` (503):
  - message: "Downloads are not available: the lab could not read its downloads folder (<reason>)";
  - hint: "Everything else works. Check the folder `downloads` … the lab's log has the details, then start the lab again";
  - the failure is remembered per data folder, and `service_for` raises it again without retrying.
- A new `available(data_dir)` returns the service, or None when downloads are unavailable.
- `create_app` catches the error, sets `app.state.downloads = None` and keeps the error. The lifespan starts the scheduler only if there is a service, and every downloads route raises the stored error.
- Builds and the store go on without the manager:
  - `_check_room` falls back to the free disk via `hardware._disk_free` with the 1 GB reserve and nothing pending;
  - `_planned` makes no lookups;
  - `_read_in_child` does not watch the disk;
  - `pause_downloads` does nothing;
  - `store._forget_downloads` skips;
  - only sources that need a download fail, and they fail with `downloads_unavailable`.
- Test: with `DownloadRecords._load` raising, the app starts:
  - `GET /api/downloads` answers 503 `downloads_unavailable`, with the reason and hint;
  - `/api/system` and `/api/tasks` answer 200;
  - a dataset is made and deleted.

**3. Right type, wrong form**
- `_problem` now also requires:
  - `urlsplit(url)` to succeed, with an `http`/`https` scheme and a host;
  - `created_at`, `updated_at`, `started_at`, `finished_at` and `next_attempt_at` (when not null) to parse with `datetime.fromisoformat`.
- A record failing either is set aside.
- The views survive a bad record:
  - `to_dto` now wraps `_dto`: on any exception it logs and returns a damaged view from what can be read, with `damaged: true` and an error with code `record_damaged`;
  - every normal view now carries `damaged: false`;
  - `detail()` of a damaged record returns that view with the other sections null or empty;
  - `plan`, the lists, the history, the events and the controls all go through `to_dto`.
- Tests:
  - `url: "http://[x"` and `next_attempt_at: "garbage"` are both set aside, naming the reason;
  - with `_dto` raising for one of two downloads, `GET /api/downloads` answers 200 with one ordinary and one damaged entry, its detail shows `damaged`, and the plan answers 200.

**4. `wait()`**
- An `UnsafeFile` from the final check becomes the `unsafe_file` `LabError` (409), so the dataset fails with the real reason.
- Test: a finished file replaced by a link gives `unsafe_file`, mentioning the link.

**5. A harder guard test** (`test_nothing_in_the_download_manager_touches_its_folder_but_through_safefs`; its docstring says why). Outside `safefs.py`, it now rejects:
- any import from `os`, `shutil`, `pathlib`, `tempfile`, `io`, `builtins`, `glob`, `fcntl` or `importlib`, apart from the allow-list `os.fsync` (on a descriptor) and `pathlib.Path` (a type, for joining names);
- any use of an attribute of those modules beyond the allow-list;
- `open()`, `__import__()`, `eval()`, `exec()`, and `getattr` on those modules;
- any file method (`open`, `unlink`, `rename`, `read_text`, `stat`, `exists`, `touch`, …) called on anything but a name bound by `with … as x` from the manager's folder helpers (`_root`, `_own`, `Folder.at`, `.folder`).

Run against the previous round's copy of the package, it fails. Against the current package it passes.

**6. A timing test that load cannot fail**
- It is now `test_checking_a_large_file_lets_go_of_pythons_lock_as_it_goes`.
- With `sys.setswitchinterval(0.2)`, it measures the longest gap between a torch loop's steps twice: beside a control thread that keeps Python's lock (a plain Python loop, with its own 1 s deadline), and beside `_hash` running over a 256 MB sparse part. It asserts the control's gap is over 0.15 s (so the measurement can tell) and the checksum's is under half the control's.
- Under full load (four processes busy on all four cores), three runs gave a checksum gap of 32–53 ms against a control gap of 232–437 ms.
- It takes 1.6 s.

**7. Docs**
- The "Why the downloads folder is handled so carefully" paragraph now names both goals: never reading, writing or deleting outside the folder, and never stopping the lab starting or listing downloads.
- It also says what does each: FIFOs refused, records of the wrong kind or form set aside, a damaged record listed as such, a temporary-named folder left alone, `downloads_unavailable` while everything else works, and links accepted at the folder itself and at `files`.

## API changes since fix round 3
- **Every download view** gains `damaged` (bool). A damaged view has error code `record_damaged`, and `host`, `purpose` and the times are null.
- **`GET /api/downloads/{id}`** for a damaged record has `source`, `integrity`, `destination`, `timing` and `attempts` null, and empty `speed_history` and `events`.
- **Every downloads route** can answer 503 `downloads_unavailable` when the manager could not start; the rest of the lab answers as usual.
- **Building a dataset** that needs a download fails with `downloads_unavailable` in that case.

## Tests
- Run while working: `test_downloads.py` (85 tests), including every crafted-record, availability and guard test.
- The new timing test was run three times alone and three times under full CPU load.
- Full suite at the end: `cd server && uv run pytest -q --basetemp=<private>` gave **1172 passed, 15 deselected in 181.64 s**.
