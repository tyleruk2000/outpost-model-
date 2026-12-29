# Independent review of the acceptances after lab-cug, 29 December 2026

**Verdict: confirmed, with corrections to the report and the record, and two faults
fixed outside the locks.** `gpt2_product` `a618ab06…` is not accepted, and neither is
lab-c51's change it holds. `chat_tuning_device` `8ff74955…` and `chat_tuning_evaluator`
`94b9c12c…` are accepted on MPS only. `gpt2_tuning` `45725624…` has passing real-child
tests, not an acceptance. `hub_models` `e0f1c846…` was measured. This review grants no
approval or activation for the owner's lab.

I am a second agent and ran none of the acceptances. I worked in the acceptance agent's
worktree (`agent-ace850ef20025b7e1`, branch `worktree-agent-ace850ef20025b7e1`, commits
0fce408e and e6bd9e24 on b4b56ca2) and read the evidence in the main checkout's
untracked `.evidence/gpt2-acceptance-2026-12-29-close-reply/`, which I did not write to.
The Mac was short of memory, so I ran no model, no acceptance and nothing heavy: only
the targeted tests named below, and scripts that read the evidence.

## Evidence

- The reviewed report is `reacceptance-2026-12-29-close-reply.md` as committed in
  e6bd9e24, SHA-256 `5d2e874fb9c4e14d1dad386d046ebf71f5d2d5e4fd1901a804136600c760c06c`.
  The corrections below are marked in it.
- `MEASUREMENTS.sha256` (SHA-256 `7adfd3de612bc8547ec3549da3e6c6118a2f00447c219493dfa606c2f7bfe12c`):
  `shasum -a 256 -c` gave 2,631 entries equal, none differing or missing. One file in the
  folder is not listed: `manifest.py`, the script that wrote the list.
- `python3 scripts/relock.py --check` at the head of my commits: all nine locks unchanged,
  with the five identities the report names.

## 1. GPT-2 product: the failure was the memory guard and nothing else

- **The gate was right to start.** `logs/conditions-main.txt` at 22:52:42 read
  10,915,479,552 bytes available (10.17 GiB) against a floor of 8,589,934,592 (8 GiB), and
  load 3.85 under its limit of 8. The sequence and trial gates read 10.62 and 10.60 GiB.
- **Every launch named a618ab06.** The main workspace's receipts hold 22 launch records
  and 22 terminal records. All 22 launch records name `source_revision` `a618ab06…`.
  21 children exited 0; one, Continue's, ended −9. All 22 terminal records say
  `child_exited`, native lock released and watchdog joined.
- **The refusal.** `server-3.log` has one traceback: `supervision.MemoryRefused('insufficient
  parent available memory before model open')` raised by the product's supervisor
  (`command`, line 637) before it wrote the `restore` command, from
  `Gpt2Training.__init__` → `_segment(validate_only=True)`, called by
  `worker._prepare_continuation` for `POST /api/runs/5a456adbdaac/continue`. The reply
  (`http-002201.json`) was 500 `{"detail":"The checked run action could not finish."}`
  after 9.83 s. The child's `supervisor.json` says return code −9, signal delivered,
  `stop_reason` `MemoryRefused`, `child_exit_confirmed` true, source `a618ab06…`.
- **Nothing of lab-cug or lab-c51 is implicated.** No file in the evidence contains
  "incomplete"; the 21 other children have `stop_reason` null. The refusal comes from the
  memory check, which lab-cug did not change, before any reply was read.
- **No orphan.** No process with pid 56609 (the child) or 56525 (that server) exists now,
  nothing listens on 18530, and `logs/lock-state` says the model-run lock is free. The
  server's exit record says return code 0.
- **The memory samples.** I recomputed `resources.jsonl`: 1,184 samples; lowest
  7.30 GiB; 8 below 8 GiB. Five of those (7.30 to 7.94 GiB, at about 306 s) were taken
  between children, and the last three (7.86 GiB) with Continue's child alive. Between
  children, available memory ranged from 10.59 to 7.30 GiB, so the swing came from the
  rest of the Mac.
- **Corrected in the report:** "On 25 and 26 December the least available memory sampled
  with a child alive was 13.0 to 13.4 GiB" took the earlier records' byte counts
  (13,359,808,512 and 13,001,326,592) as GiB. They are 12.4 and 12.1 GiB. The swap figure
  "9.36 of 10 GiB" was 9,361 of 10,240 MiB (9.1 GiB) at 23:00; the report now gives the
  MiB. "22 launches before the failure" now says 22 launches. `FAILED.txt` repeats the
  first two figures; it is evidence and I left it as written.
- **Conclusion.** No acceptance for `a618ab06…`, and none for lab-c51's change. Nothing
  from this try can count towards a later one: the rules forbid a retry, no fault,
  replay, browser or audit stage ran, and a later try must be the whole sequence in a new
  folder. The report says so.

## 2. The bare 500, fixed (a2674544)

The path: `carry_on` (`server/modellab/training/routes.py`) is routed with
`RunActionRoute` (`server/modellab/fine_tuning/gpt2_run_routes.py`), which turned only a
`LabError` into the lab's refusal. The supervisor's `MemoryRefused` is a `RuntimeError`
carrying a bounded `gpt2_reason` (`needed_bytes`, `available_bytes`), and
`Gpt2Training` adds `gpt2_progress` (the step kept) on the way out. `failure_info` in
`gpt2_training.py` already turns that pair into the lab's words when an attempt fails
later in the background; the synchronous Continue path never called it.

I checked every `runtime/*/source-hashes.json`: neither `gpt2_run_routes.py` nor
`training/routes.py` is a member of any lock (`gpt2_training.py` is, and is only
imported). The fix: an error with a `gpt2_reason` that `failure_info` recognises is
answered 409, as the Hub's `hub_memory_low` refusal is, with
`{"error": {"code", "message", "hint"}}`. For this case:
`gpt2_memory_not_started`, "Not started: this needs 8 GiB of free memory and 7.8 GiB is
free now.", "Saved states up to step 1 are kept. Close other apps, then Continue." Any
other error stays the general 500 with nothing private in it. Two route tests (the first
failed before the fix with the 500) and a web test that the Fine-tune screen shows such
a reply as an error with its words, hint and code, and keeps Continue available. The
guide (`docs/fine-tune-your-model.md`) already promised these words; it now says they
also appear when Continue itself is refused.

## 3. Chat on MPS

- **The harness change.** `chat-mps/harness.diff` against
  `.evidence/chat-mps-comparison-2026-12-25/harness/`: the two paths moved, the reference
  is the kept 25 December run instead of the deleted 21 December one, and four checks are
  added (the kept folder's manifest before any child; the kept saves against the
  numerical history; each new save's digest against the history; the held-back cases
  against 25 December's). No check is removed or loosened: the losses check and
  `compare_run` (every tensor and every manifest without timings) are as before. The
  update comparison passes the reference to itself, as the 25 December harness already
  did ("update replies are not public").
- **Recomputed with my own script** (it parses the safetensors files and hashes them as
  the history does, without the harness): all six saves (0, 1, 4, 6, 8, 12) equal the kept
  25 December saves tensor for tensor, and the digests of both sets equal
  `runtime/chat_tuning/numerical-history.json`'s MPS digests. The twelve losses equal the
  25 December run's (update 1 0.88297, update 6 0.04713, update 12 0.66368). The six
  held-back cases are the same, and in each the base and tuned status, reply, loss and
  scores equal 25 December's. The device check answered 200 with `probe_revision`
  `8ff74955…`, observed device `mps` and every check verified. All six children exited 0
  with their exit confirmed; their records name `chat_tuning` `b5306db3…`. Their error
  output is MPS's graph-cache sandbox refusals, as on 25 December.
- **What the acceptance shows.** On this Mac at a load of about 3, with the changed
  `chat_process.py` and the two locks' current bytes, the device check admits MPS, and a
  Stop, a Continue and the held-back comparison give the same bits and the same replies
  as before the change. The device lock's identity is in the device check's reply. The
  evaluator's identity is not written into the comparison's record: what shows it is
  `relock.py --check` before and after (`chat-mps/before.txt`, `after.txt`) in a worktree
  clean at b4b56ca2. I accept that as showing which bytes ran, and the docs now say how it
  is shown.
- **What it does not show:** CPU (not run); the restart at every step of the 21 December
  measurement (one Stop, after update 6); the race lab-cug fixed (only its unit tests
  make it happen); another Mac or a heavy load. The report and `docs/CURRENT-STATE.md`
  now say so. `CURRENT-STATE.md` had said every loss equalled the numerical history; the
  history holds the saves' digests, and the losses were compared with 25 December's.

## 4. GPT-2 tuning

`step1-gpt2-tuning/pytest.log`: 32 passed, none skipped, exit 0, with
`MODELLAB_AUTHORED_GPT2` set. `test_guarded_probe_and_confirmed_close` and
`test_malformed_child_frame_and_output_replacement_are_reaped` both start a real
`NativeWorker` from `gpt2_tuning/supervision.py` (the file lab-cug changed) on the
authored base, so the changed read loop ran with a real child: a confirmed close (return
code 0, exit confirmed) and two abort paths (exit confirmed, a stop reason). Whether a
pass took the after-exit branch is timing; the race itself is not shown.
"Passed" was right for the tests but read as a result for the lock. `gpt2_tuning` has
no acceptance of its own: the GPT-2 product sequence records its identity and uses its
recipe, inputs and checkpoint code (not its supervisor), and that sequence failed. The
report, `CURRENT-STATE.md` and the ledger now say "tests, not an acceptance".

## 5. Hub

- **Recomputed from the block's runs and `hub/record-*.json`:** 14 runs, 11 finished, 3
  stopped. Finished runs took 6.09 to 15.57 s (slowest `runs/m1-example-3`, the first
  after the lab started); peaks 949,354,496 to 1,827,454,976 bytes
  (`stops/s3-big-png-4`). All six finished runs of the example with three phrases gave
  `eca47a0f…`. The limits' rules give the same limits with these runs: three times
  15.6 s is under 60 s, and twice the new peak rounds up to the same 3,758,096,384 bytes,
  although this peak is 26,738,688 bytes above the first measurement's highest. Refusals
  422 `hub_picture_too_large` and `hub_picture_unreadable`; Reproduce exit 0, table and
  371,712 scores equal, largest difference 0.0; sandbox refusals of the three kinds seen
  in batch 4 only.
- **Corrected (7ab573e3): which stage the Stops fell in.** The Stops after the weights
  were mapped went 0.569 s (m8) and 0.716 s (s2) after lsof first saw the file mapped,
  both on the 4,096 x 4,096 PNG with four phrases. `hub_record.py` inferred the call's span
  from the example picture's runs (prepare 0.012 to 0.014 s, call 0.485 to 0.593 s) and so wrote that
  s2's Stop fell after the call's end. By the finished runs of the same picture and
  phrases (`runs/m7-big-png-4`, `stops/s3-big-png-4`: load_model 0.067 to 0.073 s, prepare
  0.352 to 0.383 s, call 0.637 to 0.666 s) the call ran from about 0.42 to 1.12 s after the
  mapping, so both Stops fell inside it, and s2 is a test of stopping a model call after
  all. It stays an inference: the child names its stages only
  when it replies. The block's sentence now says this and that it was corrected, and a
  new test in `test_hub_lesson_measurement.py` works the reading out from the block's own
  runs. Batch 4's block had used the right runs.
- **The scripts and the test.** `hub/scripts-changes.diff` changes only `hub_record.py`:
  two sessions, the new block, figures computed. The commit removed the lab-cug allowance
  (`MEASURED_LOCK`, `UNMEASURED_LOCK`) and pins `remeasured_batch_4.source_lock_measured`
  to `685b81c2…`, which is what batch 4 measured (its block and 38fc11b6's relock say so):
  right. Only additions and `source_lock` changed in `measurement.json`.
- **The page.** The Hub page (`web/src/features/hubLesson/measured.ts`) reads the
  21 December block and its review's runs, says "Measured on the owner's Mac on
  21 December 2026", and names no source identity. That is still true.

## 6. Docs

The ledger row is now marked as the acceptance agent's own, with this review in the next
row, and `gpt2_product` and lab-c51 stay not accepted there, in the report and in
`CURRENT-STATE.md` (which now names the failed try). README and
`docs/fine-tune-your-model.md` still say no acceptance has passed for `a618ab06…`, which is
true. The report's Hub paragraph called the 1.0 s Stop one "after the weights were
mapped"; it was 1.0 s after the start. `architecture.md`'s change is true.

## Tests

`test_gpt2_run_routes.py`, `test_continue_confirmation.py`, `test_gpt2_failure_reasons.py`,
`test_gpt2_training.py`, `test_private_imports.py`, `test_docs.py`, `test_guides.py` and
every `tests/test_*hub*.py` together: 578 passed, 1 skipped on the Mac's Python 3.15.2,
and the same under Python 3.13 (`scripts/server-tests-py313.sh`). Web:
`Gpt2FineTuningResult.test.tsx` 28 passed, `features/hubLesson` 198 passed.
`relock.py --check`: all nine unchanged.

## For the owner

A later GPT-2 try needs a new evidence folder and the whole sequence. The product
refuses to open or restore below 8 GiB available and the scripts' gate uses the same
floor, so start only with at least 12 GiB available that has stayed there for some
minutes and swap not nearly full: on 25 and 26 December the main stage's child peaked at
about 2.5 GB and the least available with a child alive was 12.4 and 12.1 GiB. Raising
the scripts' gate floor towards that is the owner's choice.
