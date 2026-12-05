# Server gate on a fresh Linux clone: report

Branch `claude/friendly-edison-ja2seg`, starting from 3aa284c. Not pushed.

## Result

Final gate, run as asked (`cd server && uv run pytest -q --basetemp=/tmp/claude-0/-home-user/da7fbe6b-044d-50ee-889f-61fea79df3e8/scratchpad/pytest-server-agent`), while the other agent's Playwright suite was running:

```
4893 passed, 22 skipped, 1 warning in 936.20s (0:15:36)
```

Exit code 0. The earlier run with `--durations=60` gave `4893 passed, 22 skipped, 1 warning in 1036.26s (0:17:16)`.
The 22 skips are the original 18 plus the 4 new ones listed below. The warning is the existing
`os.fork()` DeprecationWarning in `test_retention_lab_reads.py`.

## My commits (only my own files; the web commits in between are the other agent's)

| Commit | What |
| --- | --- |
| ed92f1a | Skip the Mac-only chat-tuning custody tests when their prerequisites are absent; give the GPT-2 supervisor tests a stand-in for their fixed interpreter path |
| bee6e28 | Recorder stream test: write its chunk in one `write()` |
| 1c32c56 | Dataset build tests: wait for the build's final event |
| 7edc5a0 | Native fine-tuning test: replace `config.json` in one step, not in place |
| eee4aab | Docs link test: handle archived hand-over evidence separately |
| 5786bb6 | `.github/workflows/gates.yml` |

## Each failure

I ran each failing test on its own first, using `-n 0`. Three of them passed alone
(recorder, dataset build, native fine-tuning). The rest failed every time.

### 1. `test_gpt2_constructor_custody.py`: 4 tests (deterministic)

- **Cause:** `examples/standard_tools/gpt2_product/supervision.py:28` sets
  `OPTIONAL_PYTHON=Path('/Users/tylerallen/Documents/projects/outpost-model-/examples/standard_tools/.venv/bin/python')`.
  That is an absolute path into the owner's own checkout. `ProductWorker.__init__`
  (line 169) refuses with "fixed optional interpreter unavailable" when it is missing.
- **Fix: a stand-in, not a skip** (`tests/test_gpt2_constructor_custody.py:254-258`,
  in `configure_harmless_supervisor`). These tests never run that interpreter:
  `configure_harmless_supervisor` replaces `subprocess.Popen` with `pytest.fail`, or with a
  harmless `sleep` child that uses `sys.executable`. The helper already provides stand-ins for
  every other fact about the Mac: platform, macOS version, hardware string, memory, disk and
  sources. So the path now points at `sys.executable` in the same way. With that change all
  34 tests in the module run and pass on Linux, and they cover the same behaviour as before.
  A skip would have hidden them on every machine except the owner's.
  **This departs from the brief's suggestion to skip these tests.** If the owner wants
  them to use only the real interpreter, they can turn this line into a skip.
- The production guard is unchanged. This only changes the test's own harmless configuration.
- Separate finding, not fixed (outside my folders): the product code fixes the interpreter
  to one person's home directory. On any other checkout the real supervisor can never
  launch. The owner should probably make this path relative to `ROOT`.

### 2. `test_chat_tuning_custody.py` evaluation and device tests, and `test_chat_comparison_queue.py::test_service_retains_actual_failed_constructor_until_reap[evaluation|device]` (deterministic)

- **Cause:** `EvaluationWorker.__init__` (`modellab/tuning/chat_evaluation.py:65-66`) and
  `DeviceProbe.__init__` (`modellab/tuning/chat_device_probe.py:176-182`) need the optional
  standard-tools runtime at `examples/standard_tools/.venv/bin/python`. On this clone it was
  never installed. `DeviceProbe` also needs the actual measured Mac
  (`platform` = Darwin, arm64, macOS 15.6.1), and the test fixture does not stand that in.
  The queue tests failed at "0 == 1 children" because the constructor refused before it
  spawned anything.
- **Fix:** a new shared helper, `server/tests/prerequisites.py`, with two markers in the
  suite's existing `pytest.mark.skipif(..., reason=...)` style:
  - `needs_optional_runtime`: skip unless `examples/standard_tools/.venv/bin/python` exists.
    The reason tells the reader how to install it.
  - `needs_measured_mac`: skip unless the machine is (Darwin, arm64, macOS 15.6.1).
- **Newly skipped tests here (4):**
  - `test_chat_tuning_custody.py::test_evaluation_constructor_failure_retains_child_and_never_starts_tuned`: needs the optional runtime
  - `test_chat_tuning_custody.py::test_device_constructor_failure_retains_child`: needs the measured Mac and the optional runtime
  - `test_chat_comparison_queue.py::test_service_retains_actual_failed_constructor_until_reap[evaluation]`: needs the optional runtime
  - `test_chat_comparison_queue.py::test_service_retains_actual_failed_constructor_until_reap[device]`: needs the measured Mac and the optional runtime
- **Verified that they still run when the prerequisite exists:** I made a disposable clone
  and linked `examples/standard_tools/.venv/bin/python` into it. The two evaluation tests
  then ran and passed on Linux (`21 passed, 2 skipped`), and only the two device tests stayed
  skipped. On the owner's Mac all four should run. I could not check that here.

### 3. `test_recorder_model_assets.py::test_process_cancel_while_silent_and_stream_without_buffering` (flaky, environment-dependent)

- **Cause:** this was not a Linux/macOS difference. The session environment sets
  `PYTHONUNBUFFERED=1`, and with it `print('chunk', flush=True)` makes two `write()`
  calls, `"chunk"` then `"\n"`. I confirmed this with `strace`. Under load the parent reads
  between them. The server is correct: `_run` (`modellab/recorder/runtime.py:80-87`) passes
  on each read unbuffered, as it is meant to. Its only consumer, `PullStream.feed`
  (`modellab/recorder/model_assets.py:248`), puts lines back together itself.
- **Fix:** the test's child now uses `os.write(1, b'chunk\n')`, a single write
  (`tests/test_recorder_model_assets.py:162-164`). The assertion is unchanged.

### 4. `test_dataset_builds.py::test_a_build_reads_in_a_child_process` (flaky race)

- **Cause:** `_run` in `modellab/datasets/builds.py` writes the dataset's "ready" status to
  disk during `_publish_build` and publishes `dataset.ready` afterwards (around line 1276).
  `wait_built` returns as soon as the disk says ready, so the test read `bus.events[-1]`
  in the gap between the two. Two tests in `test_sources.py` had the same race and the same
  kind of assertion: `test_a_dataset_from_an_address_builds_in_the_background` (ready) and
  `test_a_failed_download_fails_the_dataset_with_the_reason` (failed).
- **Fix:** there is now one `Recorder` (`tests/test_sources.py:638-660`; the duplicate in
  `test_dataset_builds.py` is replaced by an import, and `test_hub.py` and
  `test_more_dataset_sources.py` still import it from there). It sets a `threading.Event`
  when a `dataset.ready` or `dataset.failed` event is published. `wait_finished()` waits on
  that event, then returns the last event. The three tests use it
  (`test_dataset_builds.py:67`, `test_sources.py:686,719`). Their assertions are unchanged.
- **Proof of the race:** in a disposable clone I added a 0.5 s delay before
  `dataset.ready` is published. The original tests then failed every time
  (`2 failed`), and the fixed tests passed (`2 passed`).

### 5. `test_native_fine_tuning.py::test_queued_claim_rejects_removed_lineage_before_launch` (flaky race; not a server defect)

- **Cause:** the test removes `native_fine_tuning` from the run's `config.json` from the
  worker thread, using `path.write_text(...)`. That truncates the file and then writes it.
  Meanwhile the main thread polls `GET /api/runs/{id}`. A read that lands between the
  truncate and the write fails to parse. `RunStore.get` turns that into its deliberate
  `run_unreadable` error with status 500 (`modellab/training/runs.py:430-431, 488-495`).
  The lab's own writes use temporary-file-plus-rename (`_write_json`, line 145), so it never
  produces a half-written file itself.
- **Proof:** in a scratch copy of the test I held the in-place write open for 1 s. It failed
  with the same `assert 500 == 200`.
- **Fix:** the test now writes a sibling file and renames it over `config.json`
  (`tests/test_native_fine_tuning.py:520-527`). The test's subject is still the same: the
  lineage is removed after the claim, and the run must fail with `input_evidence_mismatch`.
- **Not changed:** the server reports a run file that is unreadable at the moment of reading
  as a 500 that says "delete the folder". A person who edits `config.json` by hand while the
  app is polling could see that briefly. That is a design point the owner might revisit,
  for example by retrying a parse failure once. I did not treat it as a defect.

### 6. `test_docs.py`: the link and screenshot tests (deterministic)

- **What they reported:** every problem was inside the archived hand-over evidence under
  `docs/superpowers/handoff/`, which holds 747 of the 900 Markdown files checked. The user-facing
  docs had no broken links and no missing or oversized screenshots.
  - Absolute paths to the recording machine:
    `retention-admission-design-review.md` → `/Library/Developer/CommandLineTools/SDKs/MacOSX15.5.sdk/usr/share/man/man2/flock.2`,
    and `2026-12-02-first-use-all-pages-review.md` → six `/private/tmp/modellab-first-use-evidence/*.png`.
    These passed on the Mac only because those files existed there.
  - `2026-12-03-local-gpt2/product-fault-acceptance/README.md` links to `recovery-helper/`
    and `successor/`. **Those evidence folders were never committed.** They are not in git
    history and not ignored, so they are probably untracked on the owner's Mac.
- **Fix** (`tests/test_docs.py:50-63, 199-205, 222-227`). The scope is now explicit:
  - Reader docs (README, CONTRIBUTING, THIRD-PARTY, and all of `docs/` outside the archive)
    get every check they had before. They also get a new one: any absolute filesystem link
    now fails as "an absolute path works on one machine only". Before this, such a link
    passed on whichever machine had the file.
  - The archive is still link-checked, including anchors, with two stated exceptions.
    (a) Absolute paths are not checked there, because they name files on the machine that
    recorded the evidence. (b) The two links listed by name in
    `ARCHIVE_EVIDENCE_NOT_IN_THE_REPOSITORY` are not checked. Any other broken link in the
    archive still fails. I checked this by adding a broken relative link in the archive and
    an absolute link in a reader doc in a disposable clone: both were reported.
  - The screenshot test leaves absolute `.png` paths to the link test. In-repository
    pictures, including those in the archive, must still exist and be under 600 kB, and every
    file in `docs/screenshots/` must still be shown somewhere. Three are shown only in the
    archive, so the "somewhere" still includes it.
- No evidence file was deleted or edited.
- **Owner action:** commit `recovery-helper/` and `successor/` if they still exist on the Mac,
  then remove those two entries from the list.

## Tests changed, and why

- `tests/prerequisites.py` (new): the shared skip markers
- `tests/test_chat_tuning_custody.py`: skip markers on 2 tests
- `tests/test_chat_comparison_queue.py`: skip markers on the 2 parameters
- `tests/test_gpt2_constructor_custody.py`: interpreter stand-in in `configure_harmless_supervisor`
- `tests/test_recorder_model_assets.py`: the child makes one write
- `tests/test_sources.py`: `Recorder.wait_finished`; 2 tests wait for the final event
- `tests/test_dataset_builds.py`: uses the shared `Recorder`; 1 test waits for the final event
- `tests/test_native_fine_tuning.py`: the tampering edit replaces the file in one step
- `tests/test_docs.py`: archive scope as above; absolute links now fail in reader docs

No assertion was loosened, no retry or sleep was added, and no test was deleted.

## Proof that the flaky fixes hold

I ran all five race-fixed tests together 20 times in a row (`-n 0`): **20 out of 20 runs gave
`5 passed`**, each in 6.5-7.8 s. I then ran them 3 more times with `PYTHONUNBUFFERED=1` while
8 CPU-burning processes ran on this 4-CPU machine (load average 9.5): **3 out of 3 gave
`5 passed`**, each in 25-30 s. Both full-suite runs also overlapped the other agent's
Playwright runs and were green.

## Timing

- Before: 1,107 s. After: 1,036 s, and then 936 s for the final gate. All runs were on a
  shared 4-CPU machine with other load, so the difference is noise, not a speed-up.
- The suite is **already configured for xdist**: `addopts = "-n 2 --dist=loadfile -m 'not slow'"`.
  `conftest.py` sets one torch thread per worker, and a file lock gives `serial`-marked
  timing tests the machine to themselves. Two workers were chosen on purpose: the comment
  says to "leave a CPU for the other worker and its children", and many tests start child
  processes. The final run used 26m43s of user CPU in 15m40s of wall time, which is about
  1.7 cores busy.
- There are no single hogs. The slowest 60 test phases together account for about 560 s of
  roughly 1,900 worker-seconds. The rest is a long tail of about 4,900 tests averaging about
  0.3 s each. The biggest items:
  - `test_loop.py::test_tiny_model_overfits_small_text` (29 s)
  - `test_model_debugger_integration.py`, about 100 s in its slowest tests (25 s for the
    named-token placement test)
  - the `test_snippets.py` module fixture (24 s of setup)
  - `test_model_token_frequency_integration.py` (about 55 s)
  - `test_dataset_spark.py` (about 50 s)
  - the `test_split_sample`, `test_dataset_exact_search` and `test_dataset_pages` modules
    (20-35 s each)
- **I took no speed change in this pass.** The only broad lever is the worker count
  (`-n 4`/`auto`). The suite's own comments deliberately rule that out because of
  child-process-heavy and timing-measuring tests, and changing it is not low-risk. Anyone can
  already run `uv run pytest -n 4` locally. Nothing was moved to `slow`.
- **For a later pass:**
  1. Measure `-n 3` and `-n 4` on the Mac and on CI with `--durations=0`, and watch the
     `serial` tests.
  2. Share one trained Tiny model per session across the debugger, token-frequency and
     prompt modules. Several pay 6-8 s of setup each.
  3. Look at `test_loop`'s 29 s overfit test as a `slow` candidate, but only if a faster
     test still covers it.
  4. `AGENTS.md` ("about 1,170 tests, about 180 s") and `CONTRIBUTING.md` ("budget 240 s")
     are out of date. These files are outside my folders, so I did not edit them.

## GitHub Actions: `.github/workflows/gates.yml` (unverified until its first run)

- **Triggers and settings:** runs on `push` and `pull_request`, with `permissions: contents: read`.
  Concurrency is grouped per PR or ref with `cancel-in-progress`. Checkout uses
  `persist-credentials: false`. It uses no secrets and has no publish or deploy step.
- **Pinned actions:** each is pinned to a full commit SHA, which I resolved with
  `git ls-remote`:
  - `actions/checkout` v7.0.1 (3d3c42e5…)
  - `actions/setup-node` v7.2.0 (8fccf151…)
  - `astral-sh/setup-uv` v10.4.2 (36300bab…)
  - `pnpm/action-setup` v6.1.1 (73e46992…)

  I checked their `action.yml` inputs (all run on node24).
- **Versions:** Python 3.13 and uv 0.11.32 (the version that works here). Node 24 and
  pnpm 9.15.9 match the Dockerfile. Both lockfiles pass
  `pnpm@9.15.9 install --frozen-lockfile --lockfile-only`.
- **Jobs:**
  - `server` (60 min): `uv sync --frozen`, then `uv run pytest`.
  - `web` (30 min): `pnpm install --frozen-lockfile`, `pnpm test`, `pnpm typecheck`, `pnpm build`.
  - `e2e` (90 min): sets up the server environment (because `e2e/serve.mjs` runs
    `../server/.venv/bin/python -m modellab`), installs web and e2e packages, then runs
    `playwright install --with-deps chromium` and
    `pnpm --dir e2e exec playwright test --trace off`. The Playwright config builds the web
    app itself (`pnpm --dir ../web build`) and uses a private temporary data folder.
- **Unverified:**
  - I could not run Actions here. The YAML parses, but no run has happened.
  - The timeouts are estimates.
  - Some e2e specs depend on environment variables and should skip without them. That has
    only been checked by the other agent locally.
  - CI does not install the optional standard-tools runtime, so the two evaluation custody
    tests will skip there.

## Commands and their real final output

- Isolation runs of the 13 failures, before the fixes: recorder, dataset and native passed
  alone; the chat-queue tests failed (`2 failed, 3 passed in 16.92s`).
- Native test under load, before the fix: 8 out of 8 passed (the race did not show).
  Torn-write experiment: `1 failed` with `assert 500 == 200`.
- Changed modules plus importers:
  `399 passed, 4 skipped in 73.04s`.
- 20× repeat log: `/tmp/claude-0/-home-user/da7fbe6b-044d-50ee-889f-61fea79df3e8/scratchpad/repeat20.log`.
  Loaded runs: `/tmp/claude-0/-home-user/da7fbe6b-044d-50ee-889f-61fea79df3e8/scratchpad/repeat-loaded.log`.
- Durations run: `/tmp/claude-0/-home-user/da7fbe6b-044d-50ee-889f-61fea79df3e8/scratchpad/durations-run.log`
  → `4893 passed, 22 skipped, 1 warning in 1036.26s (0:17:16)`.
- Final gate: `/tmp/claude-0/-home-user/da7fbe6b-044d-50ee-889f-61fea79df3e8/scratchpad/final-gate.log`
  → `4893 passed, 22 skipped, 1 warning in 936.20s (0:15:36)`, exit 0.
- Every process I started (pytest runs, CPU burners, the disposable clone's runs) has
  stopped. `ps` shows no pytest or `burn.py` processes. The disposable clone is deleted.
  Nothing under `data/` was touched.

## Open points, and what only the owner's Mac can check

1. Whether all four new skips run and pass on the Mac: they should, because the Mac has the
   runtime and is the measured machine.
2. Whether the GPT-2 interpreter stand-in suits the owner's intent (see section 1 above).
3. The uncommitted `successor/` and `recovery-helper/` evidence folders.
4. The hard-coded `/Users/tylerallen/...` interpreter path in
   `examples/standard_tools/gpt2_product/supervision.py:28`.
5. The first run of the GitHub workflow.
