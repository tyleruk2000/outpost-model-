# Task 11 report: More data sources

**Status:** DONE_WITH_CONCERNS (all done and tested; the concerns are file size and a few judgement calls, listed at the end)

**Commit:** 735c643 Datasets from uploads, pasted text, HTML, PDF, web addresses and public texts (BASE 9c35f68)

## What I implemented

- **`server/modellab/datasets/sources.py` (new).** It holds:
  - The `Source` models (a pydantic discriminated union on `type`: folder, upload, text, sample, url, public). They use `extra="forbid"`, so an unknown field gets a 422 instead of being ignored. Extensions are checked and normalised (`py` → `.py`).
  - Text extraction:
    - HTML goes through a `html.parser` subclass. Head, script, style, noscript, template, svg, math, iframe and object are dropped; block elements become line breaks; whitespace is collapsed outside `<pre>`.
    - PDF goes through `pypdf`. A PDF with no text gives "No text layer; this looks like a scan."; an encrypted or damaged one gets its own reason.
    - Plain text must be UTF-8 (or the charset the server names). A NUL byte counts as binary.
  - Uploads, streamed with `python_multipart`'s incremental parser.
  - The fetcher.
  - `PUBLIC_TEXTS`.
  - `text_stats`.
  - `resolve_inside` and `safe_file_name`. The lab had no safe-path helper; `resolveInside` belongs to the main Outpost app and is TypeScript, so I wrote one here.
- **`store.py`.**
  - `DatasetInfo` gains `sources`, `stats`, `status` and `error`. They have defaults, so datasets made before this task still load (tested).
  - `create_dataset(data_dir, name, source_dir=None, sources=None, bus=None)`:
    - With no `sources` it reads `source_dir`, or the sample if that is None.
    - With both, `source_dir` is read first.
    - Every source is checked before any work: the folder rule both ways, that the upload exists, that the public id is known, and the URL's form and any address written as numbers.
  - Pasted, uploaded and downloaded originals are copied to `datasets/<id>/sources/N-name`.
  - Each file entry carries `source` (an index into `sources`); skipped entries do too.
  - `read_dataset` returns a dataset whatever its status and is used by the list and GET routes. `get_dataset` now raises `dataset_not_ready` (409) unless the status is ready, and so does `load_split`. That means tokenisers, runs, the encoded cache, neurons and One step can never read a building or failed dataset, and **none of the files I was told to avoid needed editing**.
- **Long fetches are jobs**, matching the byte-pair tokeniser pattern:
  - A dataset with a `url` or `public` source is written as `status: "building"` and returned at once.
  - A daemon thread fetches it and publishes `dataset.progress` (`dataset_id, source, label, done, total`; at most 10 a second), then `dataset.ready` or `dataset.failed`. On failure the reason is stored in `error`.
  - At start-up a dataset still building is marked failed ("interrupted") and its partial files removed; leftover `.staging-*` folders are cleared.
  - At shutdown `store.stop_building` stops downloads at their next chunk.
  - Sources that don't fetch (folder, upload, text, sample) are still built inside the request, as before.
- **`routes.py`.** Adds `POST /api/uploads` (async; reads `request.stream()`) and `GET /api/datasets/public-texts`, registered before `{dataset_id}`. `NewDataset` gains `sources` (at least one when given).
- **`app.py`.** Clears stale uploads and marks interrupted builds at start-up; stops builds at shutdown. This file is not in the brief's list, but it was needed.
- **Uploads.**
  - Stored at `<data>/uploads/<id>/<safe name>`, with `.upload.json` beside the file. A safe name never starts with a dot, so an upload called `info.json` or `.upload.json` cannot overwrite the description (tested).
  - Written under `.staging-<id>` and renamed into place when complete. A cut-off body becomes `upload_malformed` and nothing is kept.
  - The 50 MB limit (decimal, `MAX_BYTES = 50_000_000`) is checked against the declared Content-Length before anything is read, and enforced again as bytes arrive.
  - "Unused after 24 hours" is measured from `last_used_at`, which is set when the file is uploaded and again each time a dataset uses it. Only folders this module made are ever deleted (`not-ours` is left alone; tested).
- **Fetching. What I decided and why:**
  - **Private addresses are refused.** The lab is a local tool on a home network, so a pasted address must not reach the lab's own API, the router, other machines or a cloud metadata service. An address is refused unless Python's `ipaddress` counts it as global and it is not multicast; IPv4-mapped IPv6 addresses are unwrapped first.
  - **Every address must pass, and the connection is pinned.** All the addresses a name resolves to must pass, not just one. The connection then goes to an address that was checked (`_PinnedConnection`: it connects to that address but sends the real Host header and SNI, and checks the certificate against the name). A second DNS lookup therefore cannot swap in another address.
  - Every redirect is checked the same way (scheme and address), and at most 5 are followed.
  - Proxy environment variables are deliberately ignored, so the checked address is the one connected to.
  - **Test-only override.** `ALLOWED_PRIVATE_ENDPOINTS` is a module-level set of `(address, port)` pairs. Only code sets it: no request, setting or environment variable reads into it, and a request field such as `allow_private` gets a 422 (tested).
  - No user name or password in the address. `Accept-Encoding: identity` is sent, and a compressed response is refused.
  - The size cap is counted as bytes arrive, with `read1`, whatever Content-Length says; a Content-Length over the cap is refused before reading. One 30 s deadline covers the whole fetch, redirects included: each read's socket timeout is the time left, and the deadline and stop flag are checked between chunks, so a server dripping a byte at a time still times out.
  - The type comes from Content-Type: html/xhtml, pdf, text/*. Otherwise the URL's extension or a `%PDF-` signature decides, and failing that it is read as text.
  - The encoding is the one the server names; for HTML that names none, its `<meta charset>`.
  - Binary or undecodable content is a `fetch_failed` that names the type and the reason.
  - Provenance recorded with the source: `url`, `final_url`, `fetched_at`, `content_type`, `bytes`; public texts also record `licence` and `origin`.
  - The User-Agent is the generic "Model lab (a local teaching tool)".
- **Public texts.** I checked each address and licence on 2026-11-29 with curl, then fetched each again through the lab's own fetcher. Every size matched exactly, and each extracts to text:

  | Text | Source and licence | Size |
  | --- | --- | --- |
  | Tiny Shakespeare | karpathy/char-rnn; Shakespeare is public domain, the repository is MIT (licence read in its Readme) | 1,115,394 B |
  | Pride and Prejudice | Standard Ebooks single-page XHTML; public domain in the USA, edition CC0 1.0 (read on the page) | 861,844 B |
  | Frankenstein | Standard Ebooks; same terms | 542,583 B |
  | TinyStories validation part | Hugging Face; `license: cdla-sharing-1.0` from the dataset card; redirects to the HF CDN | 19,447,282 B |
  | makemore names | MIT (LICENSE file read); names from the SSA | 228,145 B |

  **Could not be checked:** every Project Gutenberg address (`www.gutenberg.org` answered 503 "Temporarily Down for Maintenance"; the mirrors I tried gave 404s or TLS/proxy errors). No Gutenberg entries are listed.
- **Stats.** A word is `\w+(?:['’]\w+)*`, counted without regard to case. A line is anything a newline ends, plus a last line without one. Counts cover the texts read, not the joins between them. Top 20 characters and words, plus the number of distinct characters. Counted in slices of about 1M characters cut at whitespace, so the word lists stay bounded (a test checks slicing gives the same result).
- **Docs.**
  - `docs/architecture.md`: the journey step, the data layout (`sources/`, `uploads/`), the API table, the three new events, and the "outbound requests only when asked" bullet with the fetch defences.
  - `THIRD-PARTY.md`: pypdf 7.2.0 (BSD-3-Clause) and python-multipart 0.0.34 (Apache-2.0), plus a table of the public texts and their licences.
  - `pyproject.toml`: both dependencies, commented, unpinned like the others.

## Tests

- `tests/test_sources.py` (new, 63 tests): extraction; safe names; `resolve_inside`; stats; uploads (safe name, one file, cut-off body, metadata collision, clearing at start-up, use keeps it); 13 private or loopback addresses refused (the lab's API, the router, 169.254.169.254, `[::ffff:127.0.0.1]` and others); non-http schemes; the override can't come from a request. Against a local fixture server (`ThreadingHTTPServer` on 127.0.0.1, allowed through the override):
  - refused without the override;
  - text, HTML, PDF, untyped PDF and latin-1;
  - binary is a clear error;
  - 5 redirects fine, 6 refused;
  - a redirect to a second, non-allowed local server is refused, as is one to `file://`;
  - the cap is counted with no Content-Length, and a huge Content-Length is refused before reading;
  - the timeout works with a drip-feed server;
  - 404, gzip and connection refused each name the address and the reason;
  - a self-signed HTTPS certificate is refused (uses `openssl`; skipped if it is absent).

  Background datasets: built with progress events and the copy kept; the route answers at once with `building`; a tokeniser on it gets 409; a failed download fails the dataset with the reason; public-text provenance; the list makes no requests; stop at shutdown; a build left running is marked interrupted at start-up.
- `tests/test_datasets.py` (12 tests added, every item in the brief):
  - folder + upload + pasted text record three sources with the right counts, and the copies are kept;
  - HTML markup, script text and styles are absent from train;
  - a text PDF is read and an image-only PDF is skipped with the reason;
  - a binary `.txt` is skipped, from a folder and as an upload;
  - `.py` and `.csv` are read only when named, and a bad extension gets 422;
  - the folder rule holds both ways for `sources`, and the source folder is unchanged;
  - the old body still works, with or without `source_dir`, and `[]` gets 422;
  - an old info.json without the new fields loads;
  - stats are right on a known text;
  - an unknown upload is refused;
  - **a 51 MB upload** is sent straight to the ASGI app in 64 KiB chunks with no Content-Length. It gets 413; it stops reading once past 50 MB (bytes read < bytes offered); tracemalloc's peak is under 5 MB; no files are left. With Content-Length declared it gets 413 with 0 body bytes read;
  - a 2 MB upload is kept with a peak under 2 MB.
- **TDD evidence.** I wrote the tests after a first pass of the implementation, then proved RED by restoring BASE's `store.py`, `routes.py` and `app.py` and removing `sources.py`:
  - `uv run pytest -q tests/test_datasets.py tests/test_sources.py` → `test_sources.py`: `ImportError: cannot import name 'sources' from 'modellab.datasets'`.
  - `test_datasets.py`: `12 failed, 17 passed`, including `not_found ... POST /api/uploads` and `No readable .md or .txt files were found` for the HTML folder. These failures were expected: none of the behaviour existed.
  - GREEN, same command after restoring the work: `88 passed`. At the end, `91 passed` plus the TLS test.
- **Full suite:** `cd server && uv run pytest` → **771 passed in 123.94 s**, wall time 2 m 6 s (budget 180 s). No warnings summary. Focused rerun after the final small edit: 127 passed.
- **Not run:** web or e2e (no web files changed).

## Files changed

- `server/modellab/datasets/sources.py` (new)
- `server/modellab/datasets/store.py`
- `server/modellab/datasets/routes.py`
- `server/modellab/app.py`
- `server/pyproject.toml`
- `server/uv.lock`
- `server/tests/test_sources.py` (new)
- `server/tests/test_datasets.py`
- `docs/architecture.md`
- `THIRD-PARTY.md`

Not touched: `encoded.py`, `encode_process.py`, `neurons.py`, `worker.py`, `one_step.py`.

## Concerns

1. **`sources.py` is about 950 lines.** That is beyond what the plan's single file implies: models, extraction, uploads, the fetcher, public texts and stats. It is sectioned clearly, but the security-sensitive fetcher (about 300 lines) would review better in its own `datasets/fetch.py`. I did not split it without guidance.
2. **API shape is a judgement call.** `POST /api/datasets` with a url or public source returns `status: "building"` instead of the finished dataset (the brief says "fetched once at creation"; your note asked for jobs). `get_dataset` now refuses non-ready datasets with 409 `dataset_not_ready`. Failed datasets stay listed with their `error`; there is no delete, as with failed tokenisers. Task 21 (web) needs to know all of this; `web/src/api/types.ts` is not updated.
3. **Sync build time.** A dataset from a 49 MB upload is built inside the request in 3.3 s, mostly stats and regex, and it holds the GIL meanwhile. That is at the edge of "about 3 s". Larger folders take longer, as they did before this task.
4. **Fetch limits.**
   - DNS lookup (`getaddrinfo`) is not covered by the 30 s deadline; it runs on the background thread.
   - Pinning means proxies are not used, so a machine that can only reach the web through a proxy cannot fetch. That is the price of the address check.
   - TinyStories (19 MB) needs about 5 Mbit/s to finish inside 30 s on a slow home connection.
5. **pypdf 7.2.0 is new.** It was released 2026-11-26, three days before this build; `uv add` picked it. You may prefer to pin an older release.
6. **Gutenberg texts are unchecked.** Gutenberg was down, so the "public-domain novel" slot is filled by Standard Ebooks' XHTML editions. Their front and back matter (contents, colophon, the CC0 dedication) is kept in the text, and the `about` field says so.

---

# Fix round 1

**Status:** DONE_WITH_CONCERNS

**Commits:**

| Commit | What it does |
| --- | --- |
| `0d70384` | Split `sources.py` into `extract.py`, `uploads.py` and `fetch.py`; behaviour unchanged |
| `1c7736a` | Fetch watchdog and new time rules; IPv6 ranges; https→http redirects refused |
| `354995e` | Stored names, UTF-16 and UTF-32 text, pasted-text byte limit, dependency lower bounds |
| `ebd847b` | Large builds read in a child process; cancel, retry and delete; request body limit; docs |

`app.py` was not touched; the Task 12 agent was working in it. The two names `app.py` calls still work: `sources.clear_stale_uploads` now forwards to `uploads`, and `store.stop_building` and `store.fail_interrupted_builds` forward to `builds`.

## Step 0: the split (`0d70384`)

- **The move.** The code moved without change:
  - `extract.py` (199 lines): HTML, PDF and text extraction, `find_files`.
  - `uploads.py` (245): the upload writer and store.
  - `fetch.py` (521 after round 1's changes): the address check and the fetcher.
  - `sources.py` (286): the request models, `PUBLIC_TEXTS`, the statistics, and the forwarder for `app.py`.
- **Test edits.** The tests changed only their imports and which module they monkeypatch, since a module global can only be patched where it is defined.
- **Result.** 92 tests in `test_sources` and `test_datasets` passed before and after.

## Important 1: the fetch deadline (`1c7736a`)

- **The watchdog.** `_Watchdog` runs on its own thread for each fetch and checks every 50 ms. When a rule is broken, or `should_stop()` becomes true, it shuts the connection down with `shutdown(SHUT_RDWR)`. That ends any blocked read, including one inside `getresponse()` or a chunk-size line. Every place a read can end then asks the watchdog why, so a connection it shut is reported as the rule that was broken, never as a truncated success: the read loop checks again after what looks like the end of the file.
- **The name lookup** now runs on a short-lived thread, joined in 50 ms slices until the first-byte limit or a stop. An overrun gives "looking up the name X took longer than 30 seconds".
- **The time rules** (in the module docstring, and every timeout gives the same hint):
  - the first byte of the file within 30 s, counting the lookup, connecting, redirects and headers;
  - then at least 50 kB/s averaged over any 20 s window;
  - and at most 10 minutes in all.
- **Tests and timings** (limits lowered by monkeypatch; the margin allowed is 0.4 s):

  | Test | Limit | Measured |
  | --- | --- | --- |
  | Header drip (first-byte rule) | 0.5 s | 0.50 s |
  | Chunked drip, then the next chunk size a byte at a time (speed rule) | 0.5 s window | 0.55 s |
  | Slow body (speed rule) | 0.5 s window | 0.55 s |
  | A download fast enough still ends at the 10-minute ceiling | 0.6 s | 0.60 s |
  | A stop during a header drip | stop at 0.3 s | ended at 0.30 s |
  | A slow name lookup | 0.3 s | 0.30 s |

  Command: `uv run pytest -q tests/test_sources.py tests/test_datasets.py --durations=8`.

## Important 2: reading in a child process (`ebd847b`)

- **Which builds leave the request.** `builds.needs_background` is true for any download, any PDF (a folder file or an upload named `.pdf`), or a total over `IN_REQUEST_BYTES = 5_000_000`. Only the remaining builds are done in the request.
- **Two halves.**
  - `_gather` runs on the server thread. It finds folder files, copies uploads (streamed with `copyfile`, never into memory), writes pasted text, and downloads. Everything is copied into the build's `sources/` folder.
  - `build_process.read_files` does the CPU-heavy half, one file at a time: extraction, `store.split_texts` applied to each file (the excerpt stays the one rule), a running `TextStats`, and the preview. It writes `train.txt`, `val.txt` and `result.json`. Results go to files, not through the pipe.
  - A small build calls `read_files` in the request. A background build runs it in a spawned child (`build_process.start`).
- **The child.**
  - It reports `("progress", done, total, path)` after each file, then one of `ready`, `lab_error` (for example `fetch_failed` for a download with no text) or `error`.
  - The parent checks the exit code. A child that dies without saying why gives `dataset_failed`, naming the exit code.
  - The child is killed after `BUILD_SECONDS = 120`, with `dataset_failed` "Reading the sources took longer than 120 seconds, so it was stopped." It is terminated within about 0.1 s when cancelled.
  - The child calls `resource.setrlimit(RLIMIT_AS, about 2 GB)`. On ImportError, ValueError or OSError it quietly goes without: macOS usually refuses this limit, and Windows has no `resource` module. The child imports only the dataset code; I checked there is no torch import.
  - Progress events gained a `stage` field: `download` (bytes) and `read` (files).
- **Tests.**
  - A PDF never builds in the request, whether in a folder or uploaded.
  - 5,000,005 bytes builds in the background and finishes; 4,999,995 is built in the request.
  - The child build gives the right splits and per-file progress, and leaves nothing behind.
  - An overrun (`dataset_children.sleeping_read`, limit 0.5 s) fails with exactly the stated reason. Only `info.json` and `request.json` remain, no staging folder is left, and no child process remains.
  - A child error is surfaced with its message.
  - The memory cap is set, and a refusal is tolerated.
  - Cancelling ends the child in under 1 s.
- **Torch-loop timing.** 3000 iterations of `a @ b + a` on 32×32 tensors, measured while 12.5 MB of HTML was being read:
  - nothing else running: 7.6 ms;
  - during a build read in the child: 7.2 ms;
  - during the same build read on a thread of the server: 2,764.6 ms (about 360 times slower).

  The test asserts `during < 5 * alone + 0.05`. It uses one long loop because I measured that the best of three 300-iteration loops showed no slowdown even with the thread reader, so that measure could not tell the two apart.
- **Spawning in the tests.** Most tests read in the build thread instead of a child: an autouse fixture in `conftest.py` sets `builds.READ_IN_CHILD = False`, and the tests that test the child ask for `child_reads`. A spawn costs about 0.3 s here.
- **Task 34.** The child already works file by file and writes as it goes, so streaming statistics or lifting the size cap needs no change of shape.

## Important 3: cancel, delete, retry (`ebd847b`)

- **The lock.** A build writes into `datasets/.staging-<id>-<random>/`. A finished build is moved in under `builds._builds_lock` (an RLock), after checking its stop flag. `cancel_dataset` and `stop_building` mark the dataset failed at once under the same lock: `dataset_cancelled` or `dataset_interrupted`. A straggling thread then throws its work away. At shutdown the 2 s join no longer leaves a dataset "building".
- **`POST /api/datasets/{id}/cancel`** works only while the dataset is building; otherwise it gives 409 `dataset_not_building`.
- **`DELETE /api/datasets/{id}`**:
  - while building: 409 `dataset_building` ("Cancel it first");
  - while a tokeniser or run refers to it: 409 `dataset_in_use`, naming them (`tokeniser <id>`, `run <id>`);
  - otherwise it passes the id-pattern check, renames the folder to `.deleting-<id>-<random>`, then removes it. The `encoded/` cache goes with it, a symlinked folder is unlinked rather than followed, and source folders are never touched (tested by snapshot).
  - At start-up, half-deleted and half-made folders named after an id are cleared; anything else is left alone.
- **`POST /api/datasets/{id}/retry`**:
  - It works for a failed, cancelled or interrupted dataset, from `request.json`. That file is written for every background build and removed once the dataset is ready.
  - It re-checks the sources, so an upload cleared since gives `upload_not_found` with the "cleared after 24 hours" hint.
  - A dataset without a kept request gives 409 `dataset_not_retryable`; a ready one gives 409 `dataset_not_failed`.
  - An interrupted dataset keeps its request, so it can be retried after a restart.
- **Tests** (`tests/test_dataset_builds.py`): each of the cases above, including that a cancelled build's thread finishing later does not bring the dataset back after it has been deleted.

## Minors

- **IPv6.** An address must be in `2000::/3` and global. IPv4-mapped, IPv4-compatible `::/96`, NAT64 `64:ff9b::/96` and `64:ff9b:1::/48`, and 6to4 `2002::/16` are judged by the IPv4 address they carry; for `64:ff9b:1::/48` I take the last 32 bits. Tests refuse `::7f00:1`, `::`, `64:ff9b::c0a8:101`, `64:ff9b:1::c0a8:101`, `2002:c0a8:101::1`, `fec0::1`, `ff02::1` and `100::1`, and accept `2606:4700:4700::1111`, `64:ff9b::808:808`, `2002:808:808::1` and `::ffff:8.8.8.8`.
- **https → http** redirects are refused (test with a stand-in connection).
- **`safe_file_name`.** A long name now loses the end of its stem and keeps its extension. Windows device names (CON, PRN, AUX, NUL, COM0–9, LPT0–9, with any extension) get a `_` in front rather than being refused, so the upload still succeeds.
- **`decode_text`.** The encoding comes from a UTF-32, UTF-8 or UTF-16 byte-order mark (checked longest first), else from the declared encoding. Raw NUL bytes are refused only for single-byte or UTF-8 encodings, and NUL is checked again after decoding. An unknown encoding gives a clear reason. Tests cover UTF-16 and UTF-32 text and an HTML page.
- **Lower bounds.** `pypdf>=6`, `python-multipart>=0.0.18`; the lock still resolves to 7.2.0 and 0.0.34.
- **Pasted text** is limited by its UTF-8 bytes (a validator; tested). `POST /api/datasets` now reads its own body: a Content-Length over `BODY_LIMIT` (50 MB + 1 MB) is refused up front, and the body is counted as it arrives, so a chunked body is caught too. Either way it is 413 `request_too_large`. A validation error becomes the same 422 `invalid_request` as before. The build runs in the threadpool.
- **Docs line.** The repository has no changelog, so the line is in `docs/architecture.md`'s datasets step: "*Changed with this:* an older request that names only `source_dir` now also reads the `.html`, `.htm` and `.pdf` files in that folder". I also brought the glossary and walkthrough lines up to date, and `architecture.md` covers the new routes, `request.json`, the progress stages and the fetch time rules.

## Test runs

- Focused, while working: `uv run pytest -q tests/test_datasets.py tests/test_sources.py tests/test_dataset_builds.py tests/test_encoded.py tests/test_tokenisers_char.py tests/test_tokenisers_bpe.py tests/test_runs_api.py` → 213 passed in 38.7 s.
- **Full suite:** `cd server && uv run pytest` → **859 passed in 124.62 s** (wall time 2 m 7 s; budget 180 s). That count includes Task 12's new tests.
- That full run was before one last edit, a per-build staging name so a retry cannot share a staging folder with a cancelled build that is still ending. After it, `tests/test_dataset_builds.py tests/test_sources.py` → 109 passed.

## Concerns

1. **Files avoided.** `encoded.py`'s docstring still says "the lab cannot delete either yet"; it is now wrong for datasets. The cache does go with a deleted dataset's folder, but deleting a dataset while an encode of it is under way (possible only if no run refers to it) would leave that encode writing into a folder being removed; it fails cleanly. I did not touch `encoded.py`.
2. **`builds.py` is 584 lines** and `fetch.py` 521. Both are focused, but the reviewer may want `fetch.py`'s watchdog in its own file.
3. **Retry is always in the background**, even for a dataset that would be small. Cancel is immediate in status, but a straggling thread can still be finishing its download or copies for up to its own limits. Its work is discarded.
4. **Delete is not cancel.** A building dataset gives 409 and must be cancelled first, as the brief said.
5. **The memory cap on macOS** could not be checked here. The code tolerates a refusal; whether macOS honours `RLIMIT_AS` at all is untested.

---

# Follow-up (after re-review)

**Status:** DONE. **Commit:** `5bd0598` Datasets follow-up: one locked end for a build, a watched TLS handshake, small hardening.

Only `server/modellab/datasets/` and the dataset tests changed. I did not commit `server/pyproject.toml` (the other agent's uncommitted change) or that agent's untracked files.

1. **A cancelled build cannot overwrite its retry.**
   - In `_run`, leaving the register and writing the failure are now one step under `_builds_lock`. The failure is written only if this build is still the registered one and was not stopped.
   - The ready path also requires being the registered build, and removes itself in the same locked block.
   - Making the staging folder (`staging.mkdir`) is now inside the `try`.
   - Tests:
     - Cancel → retry while build A is still held by an event: A is taken out of the register first, the cancel then finds no build, retry starts B, and A fails late. The dataset ends with B's result. Against the old `builds.py` this ends "failed".
     - A staging folder that cannot be made fails the dataset (`dataset_failed`). The old code left it building.
2. **Non-text codecs.** `decode_text` refuses `base64`, `hex`, `rot13` and `zlib` named as a charset, using the codec's `_is_text_encoding`, and also catches LookupError at decode. It gives the same "not an encoding the lab knows" reason. Tested for each, plus an unknown name.
3. **TLS handshake.**
   - `connect` wraps with `do_handshake_on_connect=False`, hands the SSL socket to the watchdog, then calls `do_handshake()`.
   - Test: a server that accepts and never handshakes, with a stop at 0.3 s. It ends in about 0.3 s (bound: under 15 s). With the old `fetch.py` it took the full 30 s.
4. **Local-use NAT64.** `64:ff9b:1::/48` is refused whole (docstring updated). The test now refuses `64:ff9b:1::808:808`, an address that carries a public IPv4.
5. **JSON required.** `POST /api/datasets` with a body that is not `application/json` or `+json` gets 415 `unsupported_media_type`.
   - An empty body still gets the old 422 "body" answer. An existing tokeniser test caught this on the first full run, and I fixed it there.
   - Tested: `text/plain`, a form type and none are refused; JSON with a charset and `application/vnd.lab+json` are accepted.
6. **CPU limit.** `build_process._limit_resources` also sets `RLIMIT_CPU` to `CPU_LIMIT_SECONDS = 130`. Each limit is tried on its own and skipped quietly where it is refused. The test checks both are set, that the CPU limit exceeds `BUILD_SECONDS`, and that a refused address-space limit still leaves the CPU one in place.
7. **Delete and timing tests.**
   - A symlink inside a dataset folder pointing outside: deleting the dataset leaves the target and its file untouched.
   - A dataset folder that is itself a link: the link is removed and the real folder stays.
   - The fetch timing tests now assert the fetch ends under half the time the drip server would hold it (1.5 s; the lookup stand-in's 3 s / 2). Their lower bounds still check that each rule fired at its limit.
8. **`encoded.py`'s docstring** now says deleting a dataset removes its whole folder, the cache with it.

**Tests.**
- Focused, after the last change: dataset, sources, builds, encoded, plus the tokeniser test that caught the 415 issue → 168 passed in 17.5 s.
- **Full suite:** `cd server && uv run pytest` → **865 passed, 2 deselected in 140.04 s** (wall time 2 m 23 s; budget 180 s). This ran after the 415 fix.
- An earlier full run, before that fix, had one failure (`test_tokenisers_char.py::test_invalid_request_has_the_lab_error_shape`: an empty POST got 415 instead of 422) in 130.9 s.
- The two deselected tests and the rise from 124 s come from the other agent's work in the checkout, not from these changes.
