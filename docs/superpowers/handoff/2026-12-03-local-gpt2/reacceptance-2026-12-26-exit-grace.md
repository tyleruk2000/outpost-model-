# The 5 s exit grace measured again, 26 December 2026

This is a measurement of adfa50c7 on the owner's Mac (Apple M2 Max) for the one change
the owner approved on 26 December 2026. The test used the worktree
`agent-aa4fa77439c62aee5` with its own installation, the existing Python 3.13 example
environment, a rebuilt web page and guarded children. The GPT-2 inputs were authored
random models, so these results say nothing about their quality. The isolated lab used
loopback port 18530. The owner's lab gets no new approval or activation from this run.
Nothing was downloaded. No second agent has reviewed this report.

## What changed

- `examples/standard_tools/gpt2_product/supervision.py:154` (b3460a5d). `REAP_SECONDS`
  went from 2 to 5. The supervisor uses it three times when a child ends: the wait for
  the child's exit, the wait until no process in its group is alive, and the final
  collection. On 26 December the child's exit after close took up to 3.5 s on this Mac
  at a one-minute load of about 48, so the 2 s wait could report a clean exit as
  unconfirmed. `server/tests/test_gpt2_product_sandbox.py` gained a test that a child
  ending 3.5 s after it starts is confirmed within the default wait; it failed first.
  `docs/architecture.md` names the GPT-2 product's five seconds.
- Relock in adfa50c7.

## Identities

| Lock | Before | After |
|---|---|---|
| `gpt2_product` | c1575a7db6735a10539c0a3927f53e6e1209c58bb4fa041703a11fffd1c75dfb | 95ea89d35591cc7cbeec77aa37ebfa5597446c9c42db0ecefabc0c5fcc103a91 |

`chat_export` (6c6ef72e…), `chat_notes` (cb082687…), `chat_tuning` (b5306db3…),
`chat_tuning_device` (f513df10…), `chat_tuning_evaluator` (2639a68d…), `gpt2_tuning`
(2ea3d4fd…) and `hub_models` (685b81c2…) did not move. `python scripts/relock.py
--check` reported all eight locks unchanged after the relock, in the preflight and in the
audit after the last stage.

## Not measured

- **The upgrade stage.** The 7 December older copy it reads
  (`.evidence/gpt2-acceptance-2026-12-07/…/asset_241d19c7…` in the main checkout) no
  longer exists, so the stage was left out of the sequence and the audit.
- **Hub rows (`hub-guarded`), the chat export re-confirmation (`qwen.sh`) and the Hub
  lesson.** No member of `chat_export` or `hub_models` moved, and none of them runs the
  GPT-2 product supervisor.
- **MPS chat comparison and chat device check.** No chat lock moved.

## GPT-2

Batch 4's attempt 3 scripts were copied and run with these changes: the worktree path,
the evidence folder and the commit prefix; no older-copy check in the preflight; no
upgrade stage; at most 4 gate waits instead of 16; a wrapper that takes the shared
model-run lock. The authored bundles in `/private/tmp` had been emptied; they were
cloned back from batch 4's archived workspaces, and the preflight's fixture check found
them equal to the recorded provenance and inventories. Every stage gate read a
one-minute and a five-minute load below 8 at its start. The first gate wait (from 18:27
UTC) refused for load; the second started the trial at 19:01:10 UTC.

| Check | Observation |
|---|---|
| Trial (124M) | 19:01:10 to 19:02:50 UTC; passed. |
| Main stage | 19:02:50 to 19:22:28 UTC; passed. |
| Faults | deadline, resource, corrupt, publication, finish and forced passed. The deadline stage counted down to 1.78 s remaining. |
| Replay | The 40-update control replayed; passed. |
| Supervision | 115 launches. One was the deliberate forced exit (−9) and 114 exited 0. Every launch and supervisor record names source revision 95ea89d3…. The denial gate passed. |
| Resource samples | Peak child RSS in receipts 2,498,068,480 bytes. The least available memory sampled with a child alive was 13,001,326,592 bytes, over 9,303 samples with a child. Samples cannot show every instant. |
| Browser | The committed Chromium spec passed once with no retries in 36.4 seconds, on the third attempt (below). |

The audit (`audit.sh`, without the upgrade workspace) passed all 13 checks (batch 4's 15 less the upgrade workspace's two).

## Incidents

- Browser attempt 1 failed before Playwright ran a test: I had not copied batch 4's
  `browser/playwright.config.mjs` into the new evidence folder. Attempt 2 reused that
  browser workspace and the runner refused it (`resources.jsonl` already existed). For
  attempt 3 the config was copied with the paths changed and `browser.sh` made a new
  workspace. The logs of attempts 1 and 2 are kept in `logs/browser-run-attempt-1/` and
  `logs/browser-run-attempt-2/`.
- I did not connect to ports 8321 or 8399, and neither the owner's `data/` nor
  `~/.modellab-owner-lab/` was written.

## Evidence

The evidence is in the git-ignored `.evidence/gpt2-acceptance-2026-12-26-exit-grace/`
folder of worktree `agent-aa4fa77439c62aee5`. `MEASUREMENTS.sha256` lists 18,302 files
and has SHA-256 a18515cf90de399eadb081d9628353c54df869dd433b3dd82914bf10a24a5939.
`scripts-batch-4-original/` holds the scripts as copied, so `diff -r` against `scripts/`
shows every change.

## Limits

The GPT-2 inputs were authored random models. The run did not measure a slow exit
itself: it shows that every child's exit was confirmed under the 5 s wait at a load
below 8, not at a load of 48. No physical exhaustion, power cut or upgrade of an older
copy was measured. This run has had no independent review, so it cannot yet be used for
an execution receipt.
