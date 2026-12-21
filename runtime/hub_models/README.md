# The Hub lesson's model process and its first measurement

`source-hashes.json` names, with their SHA-256, the code that runs CLIPSeg in the Hub
lesson ("Use a model from the Hub", `/hub-model`) and decides its limits:

- `examples/hub_models/child.py` and `clipseg_segment.py`: the child the lab starts, and
  the `segment` function it shares with the Reproduce script;
- `examples/hub_models/pyproject.toml` and `uv.lock`: the optional environment it runs in;
- `server/modellab/hub_lesson/process.py`: the supervisor (the sandbox profile with its
  two closing rules for the data folder, the file-size limit, the watch, the teardown,
  and `LIMITS`);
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
measure again on the Mac and record the new identity. The record's `independent_review`
is empty: the measurement and this lock have not yet been reviewed by a second agent.
