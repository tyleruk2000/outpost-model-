# The Hub lesson's model process and its first measurement

`source-hashes.json` names, with their SHA-256, the code that runs CLIPSeg in the Hub
lesson ("Use a model from the Hub", `/hub-model`) and decides its limits:

- `examples/hub_models/child.py` and `clipseg_segment.py`: the child the lab starts, and
  the `segment` function it shares with the Reproduce script;
- `examples/hub_models/pyproject.toml` and `uv.lock`: the optional environment it runs in;
- `examples/hub_models/reproduce.json`: the Reproduce commands, which the record says
  printed the lab's table;
- `server/modellab/hub_lesson/process.py`: the supervisor (the sandbox profile with its
  two closing rules for the data folder, the file-size limit, the watch, the teardown,
  and `LIMITS`), and `server/modellab/tuning/chat_process.py`, from which it takes the
  sandbox's base rules, the child's environment (including its thread count) and the
  reaping (this file is also in the chat device probe's and chat evaluator's locks);
- `server/modellab/hub_lesson/manifest.json`: the pinned model revision, its files and
  their digests.

The identity is the SHA-256 of that list in canonical JSON, as `scripts/relock.py`
computes it. `measurement.json` beside it is the first real measurement, on the owner's
Mac on 21 December 2026: each run's stage times, total seconds and sampled peak memory,
the classes the child loaded, the shapes and number types, the sandbox's refusals, Stop on
the real child, the Reproduce commands' result, and the rule and margin behind each limit
in `process.Limits`. It records this lock's identity as `source_lock`;
`server/tests/test_hub_lesson_measurement.py` fails if they differ, and checks the limits
against the measured runs. Teaching text may state only what `measurement.json` holds,
as measured on that Mac on that date.

Changing a member is the owner's decision: run `python scripts/relock.py hub_models`, then
measure again on the Mac and record the new identity. A second agent reviewed the
measurement and this lock on 21 December 2026 and measured again with the same results;
the record's `independent_review` says what was checked, and why the review added the
two members above (no member's bytes changed, so its runs used the code the identity
names).

On 25 December 2026 locked batch 3 changed `chat_process.py` (its supervisor now keeps
the first 64 KiB of a chat child's error output and counts the rest; the Hub supervisor
does not use that part), so the identity moved from `4f9a6dfd…` to the one in
`source_lock`. The record's `remeasured` holds the 13 runs made then on the same Mac with
the new bytes, after a fresh download of the pinned files; they gave the example's maps
byte for byte and leave the limits as they were. A second agent reviewed that
measurement on 25 December 2026 and ran the runs again (`remeasured.review`).

On 25 December 2026 locked batch 4 changed one hint in `process.py` (an unconfirmed end
of the model process now says to restart the lab to free the slot, and that the lab then
checks whether the process has ended, instead of telling the person to restart the
computer), so the identity moved from `fb488140…` to the one in `source_lock`. The
record's `remeasured_batch_4` holds the 24 runs made then on the same Mac with the new
bytes, from APFS clones of the files batch 3 downloaded, each checked against its pin
(nothing was downloaded). They gave the example's maps byte for byte and leave the limits
as they were. Two Stops were sent while the child ran the model and both ended it; the
Reproduce commands, run with every network operation denied, printed the lab's table and
gave its scores value for value; and the sandbox's refusals were read from macOS's log
for each child. A second agent reviewed that measurement on 25 December 2026 and ran the
runs, the stops and the Reproduce commands again (`remeasured_batch_4.review`).
