# Task 33 report: Datasets from the Hugging Face Hub

**Status:** DONE_WITH_CONCERNS (all done and tested; the concerns are listed at the end)

**Commit:** `1b9cc3c` Datasets from the Hugging Face Hub: search, detail with preview, and a hub source (BASE 5bd0598; HEAD before it was 54489b9, the beads close)

## What I implemented

### `server/modellab/datasets/hub.py` (new, 664 lines)

All of it goes through the existing fetcher, `fetch.fetch`. That means https, public addresses only, the connection pinned to the checked address, every redirect checked again, the size counted as bytes arrive, and the watchdog and stop rules. No new networking was added.

- **Hosts.** `HUB_URL = https://huggingface.co` and `VIEWER_URL = https://datasets-server.huggingface.co` are module constants. Only tests repoint them; no request, setting or environment variable does.
  - The Hub sends downloads on to storage hosts (live: `us.aws.cdn.hf.co`). Those get no special allowance: each redirect is checked like any other address.
- **Addresses.** Every value is encoded before it goes in an address:
  - the id, part by part, with `quote(safe="")`, keeping the one slash;
  - query values with `urlencode`.
- **Which Parquet files are fetched.** A file named by the viewer's `/parquet` listing is fetched only if its URL starts with `HUB_URL/datasets/<id>/`. The test fixture lists a foreign URL, and it is ignored.
- **`search(query, limit)`** gives `id, description` (the card's first paragraph), `downloads, likes, licence, rows` (the Hub's size category, e.g. `1M<n<10M`), `modalities, gated, gated_reason, url`.
  - Private datasets are dropped.
  - Datasets whose modality tags exist but exclude text are dropped. Ones with no modality tags are kept, because many text datasets have none.
- **`dataset_detail(id, config?, split?)`** gives:
  - `licence` (card `license`, `other (license_name)`, else the `license:` tags), with `licence_note` "The dataset's card states no licence." when there is none;
  - `card` (first 3 paragraphs of the API's `description`, minus the Hub's "See the full description" tail);
  - `revision` (sha), `gated`/`gated_reason`, `loading_script`, `usable`/`reason` and `partial`;
  - `configs`: each with its splits (`rows, bytes, parquet_files, parquet_bytes, fetchable, reason`) and its `columns` (`name, type` in words, `text`, `rule`);
  - `preview`: 20 rows of the chosen (or first) config and split, text columns only, each cell flattened by its rule and cut at 1000 characters.
  - For a gated dataset only the Hub API is asked (no viewer calls). A dataset with no conversion gets the reason; a loading script is named when one is found.
- **What counts as text** (`describe_column`, `flatten`):
  - `Value` `string` or `large_string`;
  - a list of strings (`Sequence`, `List`, `LargeList` or `[…]`), read one per line;
  - a chat, a list of `{role, content}`, read a turn a line as `role: content`. It may arrive as a list of records or as a record of lists.
  - Everything else is "not text (int64 / an image / audio / a class label / a record of several fields …)" and cannot be chosen.
  - A row's chosen columns are joined by `\n` into one passage. Empty passages are skipped and counted. NUL characters are dropped.
- **`fetch_file(url, dest, size, …)`** is the single step that fetches a file's bytes, and the one Task 34 swaps.
  - It refuses a file listed above the fetcher's 50 MB cap (`hub_file_too_large`) before fetching any of it.
  - It checks the bytes that arrive against the listed size.
- **`read_parquet`** is the child-process reader, with the same shape as `build_process.read_files`. `pyarrow` is imported inside it.
  - It reads in batches of 256 rows and appends passages joined by `join`.
  - It stops before a row that would pass the budget, so only whole rows are taken.
  - It returns `rows, empty, written, full, rows_in_file`.
- **`gather(source, …)`** runs in the build thread:
  1. Hub info; refuse if gated or private (`hub_gated`, 409).
  2. Viewer `/info?config=` (features and the split's row count): `hub_config_not_found` / `hub_split_not_found`.
  3. Viewer `/parquet?config=`: `hub_no_parquet`, naming the loading script when there is one.
  4. Column checks: `hub_column_not_found` / `hub_column_not_text`.
  5. Then for each file in order: fetch it, decode it in the child, delete it. It stops once the text is full.
  - Nothing is taken: `hub_no_text`.
  - **Provenance** stored in the source summary: `hub_id, revision, config, split, columns, join, rows, rows_total, empty_rows, complete, taken` ("first N rows of M" / "all N rows"), `max_bytes, bytes, licence, fetched_at, url, parquet_files [{url, bytes}]`.
  - The text taken is kept as `sources/N-<id>-<config>-<split>.txt`. The Parquet files are not kept.

### Other files

- **`sources.py`**: `HubSource` (`type: "hub"`, `id, config, split, column | columns, max_bytes` (1..50 MB, default 50 MB), `join` (default `"\n\n"`, at most 100 chars)).
  - It keeps `extra="forbid"`.
  - The id is checked against `[\w.-]{1,96}(/[\w.-]{1,96})?` (ASCII), and no part may be only dots. Config and split names are checked against `[\w.-]{1,200}`.
  - Exactly one of `column` or `columns`; no column named twice.
  - `check_hub_id` and `check_hub_name` are shared with the routes.
- **`builds.py`**:
  - A hub source always goes to the background.
  - `_gather` calls `hub.gather`.
  - `_decoder` runs `hub.read_parquet` in a child process of its own for each file, or in the thread when `READ_IN_CHILD` is off (tests).
  - `_read_in_child` now takes `should_stop` and an optional `read` (behaviour unchanged for existing callers).
  - `_progress_for` factors out the throttled progress publisher; `_download` uses it.
  - New progress stages: `decode` (rows of one file) and `rows` (rows taken so far of the split's).
- **`fetch.py`**: `ServerAnswered(LabError)` carries the status of a non-200 answer (`answered`). The message and code are unchanged, so existing callers are unaffected. The Hub code uses it to tell a 401, 404 or 501 from a failure.
- **`routes.py`**:
  - `GET /api/hub/datasets?search=&limit=20` (`search` at most 200 characters, `limit` 1..100).
  - `GET /api/hub/datasets/{dataset_id:path}?config=&split=`. The id is checked before any request.
  - Both are plain `def` routes, so they run in the threadpool.
- **`store.py`**: comment on the provenance fields.
- **`pyproject.toml`**: `pyarrow>=18`, with a comment. **`uv.lock`**: pyarrow 26.0.1.
- **`THIRD-PARTY.md`**:
  - PyArrow 26.0.1, Apache-2.0;
  - a paragraph saying Hub datasets keep their own licence, shown before fetching and stored with the dataset.
- **`docs/architecture.md`**: the journey step, the data layout, the API table row, the progress stages and the outbound-requests bullet (which hosts, only when asked).
- **`docs/glossary.md`**: Configuration, Dataset card, Gated dataset, Loading script, Split. `test_docs` requires every term the teaching text emphasises.
- **`web/src/content/explain.ts`**: the `hub_datasets` topic, which covers:
  - what the Hub is;
  - what a card, a configuration and a split are;
  - loading scripts, and why no code is run;
  - gated datasets;
  - why licences matter for training data;
  - why companies care where their training text came from.

  Only the text and its type were added; no screen uses it until Task 21.

### Decisions

- **Library.** I used the HTTP API through the lab's fetcher plus `pyarrow`, not `datasets` or `huggingface_hub`. Those bring their own networking, a cache in the home folder and telemetry.
  - **Import cost:** `pyarrow` is imported only in `read_parquet`. A test checks in a fresh interpreter that `modellab.datasets.routes` and `builds` do not import it.
  - **Install size:** `site-packages/pyarrow` is **166 MB**; the Linux x86_64 cp313 wheel is 55 MB. pyarrow 26.0.1 was released 2026-11-03.
- **A Parquet file over 50 MB is refused.** I did not do ranged reads.
  - **Why:** ranged reads would mean parsing Parquet footers in the parent or a two-way protocol with the child. Task 34 brings resumable whole-file downloads, which `fetch_file` is shaped to be replaced by.
  - **What it costs:** the TinyStories **train** shards (about 249 MB each) are refused now. Its validation split (10 MB) works.
  - **What the person sees:** the detail route marks such a split `fetchable: false` with the reason before anything is fetched. A build fails with `hub_file_too_large`, saying "…more than the 50 MB the lab fetches in one go. Choose a smaller split…", and hinting "Large datasets need a download, which the lab cannot do yet."
  - Tested (`lab/huge`: no file request is made).
- **Errors arrive at build time.** A wrong column, script, gated or too-large source passes `POST /api/datasets` (no network in the request) and then fails the build with the reason. `check_sources` stays offline. The detail route lets the web tab warn before anyone submits.
- **One child per Parquet file.** This keeps "fetch only the files needed": each file is decoded before the next is fetched. It costs about 0.5–1 s of child start-up per file.

## Manual checks against the real Hub (2026-11-29)

These were the only internet requests. The network allowed both hosts.

### curl checks (shapes)

- `https://huggingface.co/api/datasets?search=tinystories&limit=2&full=true`, then without `full`: a list with `id, gated` (false or "auto"), `downloads, likes, sha, description, tags` (`license:cdla-sharing-1.0`, `size_categories:1M<n<10M`, `modality:text`). Without `full`, `cardData` is absent but the tags still carry the licence.
- `https://huggingface.co/api/datasets/roneneldan/TinyStories`: `sha` f54c09fd…, `gated: false`, `private: false`, `cardData.license` cdla-sharing-1.0, `siblings`. An unknown id gives **401** "Invalid username or password."
- `https://datasets-server.huggingface.co/splits?dataset=roneneldan/TinyStories`: default/train and default/validation.
- `/info?dataset=roneneldan/TinyStories`: `dataset_info.default.features = {text: Value string}`; splits train 2,119,719 and validation 21,990 rows.
- `/info?dataset=HuggingFaceH4/ultrachat_200k&config=default`: chat is `messages: [{content: Value string, role: Value string}]`.
- `/first-rows?dataset=…&config=default&split=validation`: `rows[{row_idx, row, truncated_cells}]`.
- `/parquet?dataset=roneneldan/TinyStories`: train is 4 files of about 248 MB; validation is 1 file of 9,989,127 B; `partial: false`.
- Private, gated or nonexistent datasets give 401 `ExternalUnauthenticatedError`.
- I found no live script-only dataset without a conversion: `hf-internal-testing/dataset_with_script` and `bigscience/P3` both have conversions. The refusal is therefore tested on the fixture only (viewer 501 plus a `<name>.py` sibling).
- A Parquet URL `…/resolve/refs%2Fconvert%2Fparquet/…` answers **307** to `/api/resolve-cache/…` on huggingface.co (for lhoestq/demo1), or **302** to `https://us.aws.cdn.hf.co/xet-bridge-us/…` (for the TinyStories validation file, headers only with `-r 0-0`).

### Through the lab's own code (temp data folder)

| Step | Took | What came back |
| --- | --- | --- |
| `hub.search("tinystories", 3)` | 0.21 s | `roneneldan/TinyStories` (cdla-sharing-1.0, 1M<n<10M, not gated); `MLBenyamin/tinystories-500k-artifacts-v1` (no licence, **gated**); `roneneldan/TinyStoriesInstruct` |
| `hub.dataset_detail("roneneldan/TinyStories")` | 0.87 s | Licence cdla-sharing-1.0; revision f54c09fd…; usable. Train: 2,119,719 rows, 4 files, 990,786,315 B, **not fetchable**. Validation: 21,990 rows, 1 file, 9,989,127 B, fetchable. Column `text` is a string. Preview: 20 train rows ("One day, a little girl named Lily…"). |
| Build of the validation split, `column: text`, `max_bytes: 1_000_000`, reading in the child | 1.7 s | **ready**, `taken: "first 1,275 rows of 21,990"`, 999,522 B of text, revision f54c09fd…, licence cdla-sharing-1.0. Fetched one file (9,989,127 B, matching the listing); progress stages download, decode, rows, read. Train 898,640 and validation 99,848 characters; starts "Spot. Spot saw the shiny car…"; kept `1-roneneldan-TinyStories-default-validation.txt`. |
| Build of the train split | 0.6 s | **failed** `hub_file_too_large`: "Its first Parquet file is 249 MB, more than the 50 MB…" |

My first try at the validation build failed with "process stopped unexpectedly". That was an artefact of running the check script from stdin: spawn re-imports `__main__`. Rerun from a file, it worked as shown above.

## Tests

`server/tests/test_hub.py`: 35 tests, 3.6 s. A `ThreadingHTTPServer` on 127.0.0.1 stands in for the Hub API, the viewer and a storage host:

- Downloads go through a 307 redirect to `/storage/…`.
- A second server stands in for a private address that a redirect is sent to.
- The fixture is allowed through `ALLOWED_PRIVATE_ENDPOINTS`, which is set only by code.
- The Parquet files are made with pyarrow, with row groups of 40 rows.

What the tests cover:

- **Search:** its shape, encoding and limits.
- **Detail:** configs, columns, licence and card; preview of the chosen split; chat and list previews; no licence stated; a bad split gives 404.
- **Bad ids** (`a/b/c`, an encoded space, an encoded `..`, 97 characters, empty) and a bad config name get 422 **before any request**.
- **Not found and gated:** an unknown dataset gives 404. A gated detail makes only one Hub API request.
- **Refused splits:** a script-only dataset is refused with the reason; a too-large first file is marked not fetchable.
- **Build stops at `max_bytes`:** whole rows only, "first N rows of 300", and **only `0000.parquet` fetched**.
- **Provenance and licence** are stored, and the text (not the Parquet file) is kept.
- **All files in order:** "all 300 rows", the three files fetched in order, and the foreign URL in the listing ignored.
- **Joining:** two columns with a custom join; chat and list columns flattened.
- **Parametrised failures:** an image column, a number column, a missing column, script only, gated (only one Hub API request), too large, a redirect to a private address, and an unknown split. Each fails with its code and reason, and none leaves a staging folder.
- **Cancel mid-download:** the build is failed as cancelled, it is unregistered, the staging folder is cleared and the dataset can be deleted.
- **Progress events:** download, decode, rows and read.
- **Decoding in a real child** (`child_reads`).
- **Request validation:** unknown fields, `column` with `columns`, neither, a `max_bytes` over the limit, and a bad id all get 422 with no request made.
- **Nothing at start:** **no request at app start**, nor when datasets or `/api/system` are listed.
- **pyarrow** is not imported by the server modules (in a subprocess).
- **Unit tests** of the text rules and of flattening.

### TDD evidence

I wrote the implementation first, then the tests, as Task 11 did. I proved RED by putting back BASE's `sources.py`, `builds.py`, `routes.py` and `fetch.py` and removing `hub.py`:

- `uv run pytest tests/test_hub.py -q` → `ImportError: cannot import name 'hub' from 'modellab.datasets'`; 1 error during collection.
- This was expected, because none of the feature existed.

GREEN, after restoring: `35 passed in 3.58s`.

### Other test runs

- **Focused:** `uv run pytest tests/test_hub.py tests/test_dataset_builds.py tests/test_sources.py tests/test_datasets.py -q` → 179 passed in 15.9 s. `tests/test_docs.py` → 20 passed, after adding the glossary entries; it failed first on the five new emphasised terms.
- **Web:** `pnpm typecheck` passed. `vitest run src/components/ExplainPanel.test.tsx` → 3 passed.
- **Full suite:** `cd server && uv run pytest` → **900 passed, 16 deselected in 134.92 s** (wall 138 s; budget 180 s).
  - The run includes the calibration agent's uncommitted test files.
  - The 16 deselected tests are their `slow` tests, deselected by their uncommitted `addopts`.
- **Not run:** e2e, and the web build. Only one TypeScript content entry changed.

## Files changed

- `server/modellab/datasets/hub.py` (new)
- `server/tests/test_hub.py` (new)
- `server/modellab/datasets/{builds,fetch,routes,sources,store}.py`
- `server/pyproject.toml` (my hunk only)
- `server/uv.lock`
- `THIRD-PARTY.md`
- `docs/architecture.md`
- `docs/glossary.md`
- `web/src/content/explain.ts`

## Concerns

1. **`server/pyproject.toml` was dirty.** The calibration agent's uncommitted pytest `addopts`/`markers` hunk was there. I did not commit over it: I staged only my `pyarrow>=18` hunk, using `git apply --cached` with a patch made against HEAD. Their hunk is still uncommitted in the working tree; please check that this is acceptable.
   - `uv.lock` was clean before my `uv add`; its diff is pyarrow alone.
   - `README.md`, `gpt_kind.py`, `experiments.py` and `test_experiments.py` changed during my session. They are not mine and were not touched.
2. **`hub.py` is 664 lines.** That is larger than one file ideally holds. It has three parts: the Hub and viewer API with search and detail; the text rules; and building (`fetch_file`, `read_parquet`, `gather`). A natural split would be `hub_build.py` for the last part. I did not split it without guidance.
3. **TinyStories train (and most large datasets) cannot be used until Task 34.** Their first shard is over 50 MB. I chose a clear refusal over ranged reads; the reasons are above.
4. **Request-time checks.** A wrong column, a gated dataset or a script-only dataset is reported as a failed build, not as a 4xx from `POST /api/datasets`. Task 21 should check with the detail route before submitting.
5. **The search filter.** It drops results tagged only with non-text modalities, so a page can hold fewer than `limit` results.
6. **Not verified on the live Hub:** a dataset with a loading script and no conversion. The refusal is tested on the fixture only.
7. **Provenance.** It records the dataset's main revision (`sha`) and the Parquet URLs, which use `refs/convert/parquet`, a moving branch. It does not record the conversion's own commit.

---

# Fix round 1

**Status:** DONE

| Commit | What it does |
| --- | --- |
| `3e68b78` | Step 0, a pure move: `datasets/hub_rows.py` holds `describe_column`, `flatten`, `passage` and `read_parquet`. It imports neither the fetcher nor `sources`; only `modellab.errors` and the stdlib, with `pyarrow` imported inside `read_parquet`. `hub.py` keeps the API, search, detail, `fetch_file` and `gather`. `builds` and the tests point at the new module. 35/35 passed after the move. |
| `a1ca8ab` | The review fixes. |

## Important 1: reading the viewer's answers

**The fetcher.** `fetch.ServerAnswered` now carries `body`, the first 4 KB of a non-200 answer read under the watchdog, and `retry_after`. `fetch()` takes an optional `max_bytes` (at most `MAX_BYTES`).

**The rule.** Every request to the Hub goes through `hub._get`, capped at `API_MAX_BYTES = 5_000_000`. It returns `_Answer(status, value, said, retry_after)`; `said` is the answer's `error` text when it is at most 300 plain characters. Then:

- **Busy:** 429, or any 5xx other than 501, is `hub_busy` (503).
  - The message names the status and what the Hub said.
  - The hint reads "The Hub is busy or limiting requests; wait a minute and try again." When `Retry-After` is a number it adds "The Hub asks for N seconds' wait."
  - This applies to the Hub API (`dataset_info`, `search`, the conversion revision) and to the viewer.
- **No conversion:** only the viewer's 501, or its 404 for the dataset as a whole, is `hub_no_parquet`. The message includes the viewer's own words, and "loading script" appears only when a `<name>.py` sibling is present.
- **Not found:** a 404 for a named split or configuration is `hub_split_not_found` or `hub_config_not_found`.
- **Anything else** is `hub_unexpected` (502), with the status and the viewer's words.

**Names first.** Configuration and split are checked by name against `/splits?dataset=<id>` before `/info` or `/first-rows` is asked. The live viewer answers 503 for an unknown configuration. The hint lists the choices (up to 10).

- The detail checks them before `/info`, `/parquet` and `/first-rows`.
- `gather` checks them before `/info?config=`.

**Detail.** `dataset_detail` turns `hub_no_parquet` into `usable: false` with the reason. Every other error is raised.

**Preview.** A failed `/first-rows` becomes the preview's `reason` and does not fail the detail. That reason is busy-specific when the viewer is busy, and includes what the Hub said.

**Fixture.** It now answers as the live viewer does:

- `/splits`;
- 503 "busier than usual" with `Retry-After: 10` for an unknown configuration or split, on every endpoint;
- 429 with `Retry-After: 30` (`lab/busy`);
- 501 "runs arbitrary Python code" (`lab/script`);
- 404 for a dataset with no conversion (`lab/unconverted`);
- the renamed-dataset 404 for an old id (`lab/old-name`), with the Hub API's 307 to the current name;
- `/api/datasets/<id>/revision/refs%2Fconvert%2Fparquet`.

## Minors

- **Wrong JSON types** are `hub_unexpected`, never a 500. `_dict`/`_list` checks run at every level of `/api/datasets/<id>`, the search list, `/splits`, `/info` (`dataset_info`, each config, `features`, `splits`) and `/parquet` (`parquet_files`). Values read from records go through `isinstance` checks (`_number`, tags, siblings, description, sha). A non-JSON 200 is also `hub_unexpected`. Tested with five lying datasets on both the detail and a build, plus a lying search.
- **API cap:** `API_MAX_BYTES = 5 MB` on every API and viewer call. Tested by lowering it.
- **A later file over 50 MB.** If text has been taken, `gather` stops cleanly at that file. `note` says "Stopped before file 2 of 3: This Parquet file is 60 MB, more than the 50 MB…", and `taken` says "first 100 rows of 300"; the text is kept. With nothing taken it is still refused.
  - The detail's `fetchable` now depends on the first file only.
  - `largest_file_bytes` is reported, and `reason` says "Only the first part can be taken until downloads arrive: a later Parquet file is 60 MB…".
  - `FILE_LIMIT` (= `fe.MAX_BYTES`) sits beside `fetch_file`, so Task 34 swaps both.
- **"all N rows"** only when `rows == rows_total` and the total is known; `complete` follows the same rule.
- **`note`** records why the taking stopped: the byte limit, a file too large, or a partial conversion. It is None when everything was taken.
- **Renamed ids.** `_canonical_id` takes `info["id"]` from the Hub API, checked against the id grammar. The viewer calls, the URL-prefix check, `hub_id` and `url` use it, and `renamed_from` is in the detail and the provenance.
- **Parquet URL check (`_own_file`).** A URL must start with `<HUB>/datasets/<id>/resolve/` and, once unquoted, have no `.` or `..` segment. The fixture lists four foreign or tricky URLs (another host, `/other/`, `../..`, `%2E%2E`); all are ignored. Against the pre-fix code, the `/other/` URL was fetched (404).
- **Hostile Parquet.** `hub_rows._check_parts` runs before `iter_batches`. It refuses a file with `hub_part_too_large` when a row group's `total_byte_size`, or any chosen column chunk's `total_uncompressed_size`, exceeds `LARGEST_PART = 512 MiB`. A nested column's chunks are matched by the first part of `path_in_schema`. Tested by lowering the limit.
- **Provenance** adds `parquet_revision`: the commit of `refs/convert/parquet`, one extra request during the build. Live, for TinyStories: `37346026e81060382814d5a773f3c34799e118e7`. A busy answer there is `hub_busy`; any other failure leaves it None.
- **Search response** is now `{"results": [...], "filtered": n}`; `filtered` counts what the Hub returned that was left out. The route's type and the architecture doc are updated; Task 21 must read `results`.
- **New tests:**
  - cancel mid-decode in a real child (`builds.HUB_READ` hook plus `dataset_children.sleeping_decode`): the child is gone within 1.5 s and nothing is left;
  - the `max_bytes` cut in the second file (150 rows, files 0000 and 0001 fetched, 0002 not);
  - `filtered` in the search;
  - a renamed build;
  - a later file too large;
  - an unknown configuration in a build;
  - busy and unconverted builds.

## Live checks (2026-11-29)

| Request | Answer |
| --- | --- |
| `GET datasets-server…/info?dataset=roneneldan/TinyStories&config=nope` | 503 `{"error":"The server is busier than usual…"}`, `retry-after: 10`, `x-error-code: ResponseNotReady` |
| `…/parquet?dataset=…&config=nope` | the same 503 |
| `…/splits?dataset=…&config=nope` | the same 503 |
| `…/first-rows?dataset=…&config=default&split=nope` | the same 503 |
| `…/splits?dataset=ted_talks_iwslt` | 404 `{"error":"The dataset has been renamed. Please use the current dataset name."}`, `x-error-code: RenamedDatasetError` |
| `huggingface.co/api/datasets/ted_talks_iwslt` | 307 to `/api/datasets/IWSLT/ted_talks_iwslt` |
| `huggingface.co/api/datasets/roneneldan/TinyStories/revision/refs%2Fconvert%2Fparquet` | 200, `sha` 37346026… (the dataset's main sha is f54c09fd…) |
| `…/splits?dataset=lab-nothing/nothing` | 401 `ExternalUnauthenticatedError` |

I did not provoke a live 429; the fixture covers it, with `Retry-After`.

Through the lab's own code:

- `dataset_detail("roneneldan/TinyStories", "nope")` → `hub_config_not_found` 404, "Choose one of: default."
- `(…, "default", "nope")` → `hub_split_not_found` 404, "Choose one of: train, validation."
- `dataset_detail("ted_talks_iwslt")` → `id` IWSLT/ted_talks_iwslt, `renamed_from` ted_talks_iwslt, `usable: false`, with the reason "…is made by a loading script… (the Hub's viewer said: The dataset viewer doesn't support this dataset because it runs arbitrary Python code…)". This answers the first report's concern 6: it is a real script-only dataset, checked live.
- `search("tinystories", 10)` → 10 results, `filtered` 0.
- A build of 1 MB of TinyStories validation in the child → ready, "first 1,275 rows of 21,990", note "Stopped at the limit of 1,000,000 bytes of text.", revision f54c09fd…, `parquet_revision` 37346026….

## Test evidence

- **RED:** with `hub.py`, `hub_rows.py`, `fetch.py`, `builds.py` and `routes.py` put back to `3e68b78`, running `uv run pytest tests/test_hub.py -q --basetemp=<scratch>` gave **23 failed, 32 passed**. The failures were the busy, config, rename, liar, cap, URL-check, mixed-file and cut tests and the new provenance fields.
- **GREEN:** the same command gives **55 passed** (about 4.1–4.6 s; repeated 4 times, stable).
- **Focused:** `uv run pytest tests/test_hub.py tests/test_dataset_builds.py tests/test_sources.py tests/test_datasets.py tests/test_docs.py -q` → 219 passed in 16.4 s. pyflakes is clean on `datasets/*.py` and `test_hub.py`.
- **A flake that was not mine:** one run without `--basetemp` gave "1 failed, 3 passed, 51 errors" both before and after restoring. Rerun, both were clean (red and green as above). The cause was most likely the other agents' concurrent pytest runs pruning the shared `/tmp/pytest-of-root` base folders; private `--basetemp` folders avoid it.

## Files

- `server/modellab/datasets/hub.py`
- `server/modellab/datasets/hub_rows.py` (new in Step 0)
- `server/modellab/datasets/fetch.py`
- `server/modellab/datasets/builds.py` (`HUB_READ` hook)
- `server/modellab/datasets/routes.py` (search type)
- `server/tests/test_hub.py`
- `server/tests/dataset_children.py` (`sleeping_decode`, beside the existing test readers)
- `docs/architecture.md`

`pyproject.toml`, `app.py`, `training/`, `hardware.py` and `web/` were not touched.
- **Full suite:** `cd server && uv run pytest -q --basetemp=<scratch>` → **960 passed, 16 deselected in 142.83 s** (wall 145 s). Other agents' work was running, so treat the time as rough. The 16 deselected tests are the calibration agent's `slow` tests.

---

# Fix round 2

**Status:** DONE. **Commit:** `1027dc3` Hub datasets: fetch Parquet files at the conversion's commit; small hardening. It changes `hub.py`, `hub_rows.py` and `test_hub.py` only.

## Important: provenance no longer fails the build

`gather` now resolves the conversion commit first, before the Parquet listing.

- `_conversion_revision` returns the 40-hex `sha` of `refs/convert/parquet`, or raises a `LabError`: busy, a non-200 answer, the wrong shape, not JSON, over 5 MB, or `fetch_failed`.
- **When the commit is known,** each listed URL `…/resolve/refs%2Fconvert%2Fparquet/<config>/<split>/<file>` is rewritten by `_at_revision` to `…/resolve/<sha>/…`. So the recorded `parquet_revision` is exactly what was read, even if the branch moves during the build. A URL not under the branch is left as listed. The rewrite keeps the `/resolve/` prefix, so `_own_file` still holds.
- **When it is not,** the error is caught (`LabError` only; `FetchStopped` still propagates). The files are fetched by the branch's name, `parquet_revision` is null, and the note says "The commit of the Hub's Parquet conversion could not be found (…), so it is not recorded."
- `note` now joins every reason: the limit, the file-size stop or the partial conversion first, then the commit note.

**Tests:**
- The normal case fetches only `/resolve/<CONVERSION>/default/validation/0000.parquet`.
- Fixtures answering `/revision/` with 503 (`lab/norev-busy`) and with a non-JSON 200 (`lab/norev-json`) both end **ready**, with `parquet_revision` null, the note, and branch-name URLs.

## Minors

- **`Retry-After` (`hub._wait`).**
  - A number is read only up to 6 digits; anything longer, or more than a day, becomes "The Hub asks to be tried again later."
  - An HTTP date is read with `email.utils.parsedate_to_datetime` and counted down from now (at least 0).
  - Anything unreadable gives no words.
  - Tested: None, "30", "86401", 7,000 nines (this used to raise `ValueError` from Python's int-digits limit), "soon", a past date, and a date 120 s ahead.
- **A chat cell that is a record.** `hub_rows.flatten` now reads a record only if every value is a list and all have the same length; anything else is "" (not text), and the zip is `strict=True`.
  - Tested with fixture `lab/odd-chat` (cells `{"role": i, "content": 2i}`): the detail preview shows "" with no error, and the build fails cleanly with `hub_no_text`.
  - Unit cases: `{"role": 1, "content": 2}` and unequal lists.
- **The default configuration is decided once.** `_check_choice` now returns the configuration to use: the one asked for, else the first in `/splits`. The detail passes that to `_choose`, which no longer picks its own default.
  - Tested with fixture `lab/two-configs`, where `/splits` lists b/test first and `/info` lists a/train first. `?split=test` and no parameters both preview b/test; before, `?split=test` gave a 404.
- **`_check_parts`.**
  - The docstring now says it reads the file's own metadata and does not bound a file whose metadata lies. That is left to the child's limits: memory, CPU and wall clock on Linux; on macOS only CPU time and wall clock.
  - Chunks are matched to the chosen top-level columns by counting each field's leaf columns from the Arrow schema (`chosen_chunks`: struct, map and list handled), not by dotted path. If the count does not equal the file's `num_columns`, every chunk is checked.
  - The unit test shows `{"a.b"} → {2}` and `{"a"} → {0, 1}` for a schema with a struct `a{b,c}` beside a column named `a.b`. It also shows why paths cannot tell them apart: pyarrow names both the `a.b` column's chunk and `a`'s field `b` as `path_in_schema == "a.b"`.

## Test evidence

- **RED:** with `hub.py` and `hub_rows.py` put back to `a1ca8ab`, `uv run pytest tests/test_hub.py -q --basetemp=<scratch>` gave **14 failed, 54 passed**. The failures were exactly the new tests plus the updated provenance test. The two `/revision/` builds failed with `hub_busy` and `hub_unexpected`, as the review described.
- **GREEN:** **68 passed** in 6.7 s.
- **Hub, dataset, sources and builds tests:** `uv run pytest tests/test_hub.py tests/test_dataset_builds.py tests/test_sources.py tests/test_datasets.py -q --basetemp=<scratch>` → **212 passed** in 18.9 s.
- pyflakes is clean on `datasets/*.py` and `test_hub.py`.
- I did not run the full suite, as you asked.
