# Recorded reply playback implementation

`lab-sf8.5` adds **Play back this reply** to the Chat explanation and existing
retained or imported reply. In recorded Explore it shows seven phases for each
choice with token and phase stepping, play, pause, stop, speed and manual mode.
The original formatted prompt and displayed reply stay beside the player. The
single-choice Explore view and its continuation flow remain available.

The retained-window table contains the original IDs before the choice and shows
up to 128 rows at a time after the disclosure opens. When the live generation
record identifies native GPT, the lookup identifies the embedding row by its
actual last input ID. The layer chart uses the original computed/reused counts.
Unknown and imported model implementations show stored facts without claiming
the native embedding or layer operations. The score tables keep the
stream's rounded candidate values, and newer inspected native Chat events add
two full-vocabulary sums outside that list. The draw reuses the original draw
point and interval. Append displays the piece separately from the server-decoded
prefix. The next-step phase uses the following event's actual retained window.

The playback cursor moves within the immutable transcript. It uses the original
key, access generation, consent and expiry. Browser Back from the microscope
returns to the selected token at its input phase. Recorded navigation and manual
selection pause playback. Only an explicit calculation posts a revision-pinned
read of the selected IDs. Its request is aborted on a token change and its
response is checked against the still-authorised receipt before use. A current
private-data refusal from either verification endpoint revokes the receipt.

Each live reply and each copied tab receipt retain at most 131,072 cumulative
prefix text units. When a snapshot is absent, the player's append phase says
so and continues to show the original displayed reply above. Older version 1
files still open. New fields are optional in the strict bounded codec. Imported
contents still carry their unverified label and cannot authorise a model read.
Original cache counters are available as recorded. Exact old cached tensors
were never recorded. An explicit fresh reconstruction uses the uncached CPU
trace and says so.

## Verification

- Tests first failed for the absent playback entry and cursor, rejected new
  codec fields and missing sampler evidence. The regressions then passed.
- `pnpm exec vitest run src/features/chat src/features/explore` passed 314 tests
  across 20 files. They cover no playback POST, auto advance, manual pause,
  stopping, exact IDs after Back, abort/late response, import consent, older
  fields, UTF-8 snapshots, deferred ID rows, private-model refusals, native
  provenance and the retention bound.
- `pnpm typecheck` passed after the parallel work's intermediate type errors
  were resolved. `git diff --check` passed.
- `.venv/bin/python -m pytest tests/test_sampling.py tests/test_chat_walkthrough.py tests/test_chat_microscope_handoff.py tests/test_model_prompt_generation.py tests/test_docs.py -n 0 -q`
  passed 59 tests. The existing virtual environment avoided an unwritable uv
  cache. Server tests exercised native distributions, finite omitted mass and
  unchanged seeded choices.
- An independent source review identified missing native provenance and privacy
  refusal handling. Both gained failing tests before correction. The
  coordinator's performance review also led to the deferred paged ID table.
  Browser rendering, full suites, commit and release are tracked by the batch
  coordinator. This implementation did not restart or update the live snapshot.
