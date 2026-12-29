# The close-reply change measured again, 29 December 2026

This is a record of the fresh acceptances the owner asked for on 29 December 2026 ("Yes,
both": the source-locked edits for lab-c51 and lab-cug, with a fresh acceptance
afterwards), for the five locks lab-cug moved. They ran at b4b56ca2 on the owner's Mac
(Apple M2 Max, macOS 15.6.1, 12 CPUs, 32 GiB) in the worktree `agent-ace850ef20025b7e1`
with its own environments (server Python 3.15.2, examples and Hub lesson Python 3.13.5,
made offline from the locks) and a rebuilt web page. The GPT-2 inputs were authored
random models. Nothing was downloaded. The owner's lab gets no new approval or
activation from this. A second agent read it against the evidence on 29 December 2026
(`reacceptance-2026-12-29-close-reply-independent-review.md`); the corrections it made are
marked here.

**Result: one acceptance passed, one measurement was made, one set of tests passed and
one acceptance failed.** The chat device check and held-back comparison on MPS passed,
the Hub lesson was measured, and GPT-2 tuning's opt-in real-child tests passed (tests,
not an acceptance: `gpt2_tuning` has none of its own). The GPT-2 product sequence failed
in its main stage:
the product's own memory guard refused to open the model before a Continue, while the
Mac had less than the 8 GiB the policy needs. So `gpt2_product` has no acceptance, and
lab-c51's acceptance has not passed either.

## The change and the identities

lab-cug (38fc11b6, merged in d0bfcd82): once a supervised child has exited, its
supervisor reads what is left in the pipe without waiting before it calls a reply
incomplete. A close reply written after an empty read wait had been reported as
"native incomplete reply at exit". The change is in three supervisors:
`examples/standard_tools/gpt2_product/supervision.py`,
`examples/standard_tools/gpt2_tuning/supervision.py` and
`server/modellab/tuning/chat_process.py`. `gpt2_product` also holds lab-c51's 15-second
job join (580f4317).

| Lock | Before | Under test | Result |
|---|---|---|---|
| `gpt2_tuning` | 2ea3d4fd… | 45725624b8ae97f5d63c4dfe49616582f043b8aae55196ce293d2283ba498376 | real-child tests passed (not an acceptance) |
| `gpt2_product` | 1a91366a… | a618ab06fde66a3cdd1752641f419a23ff8bddc9073ef22376f4e809176f0c93 | **failed (main stage)** |
| `chat_tuning_device` | f513df10… | 8ff7495521d00f0ee77e92e0deb89d8e9532ed4a5e5e122515e1ecadec20bddb | passed on MPS |
| `chat_tuning_evaluator` | 2639a68d… | 94b9c12ca95b0d58ae7160473430e521a912ef281f9db2b470c90baef0324ec5 | passed on MPS |
| `hub_models` | 685b81c2… | e0f1c8465d64a9c8ff433ed2cf8025abdca7cb3c3f147cfade1195c9a0eb7a6d | measured |

`chat_export` (6c6ef72e…), `chat_notes` (cb082687…), `chat_tuning` (b5306db3…, so the
numerical history still applies) and `mistral_lora` (8f265915…) did not move.
`python scripts/relock.py --check` reported all nine locks unchanged before and after
each step. The worktree was clean at b4b56ca2 for every step.

## The machine

Before anything, at 22:47 UTC: load 3.01 / 3.46 / 4.06, 45 GiB free on `/`, no `go
test` process (the other project had 74 entries in `/private/tmp` and nothing running).
Nothing else of mine ran beside any step. Each step held the shared model-run lock
(`model-runs.lock`) for its whole length; the GPT-2 scripts take it at each gate, as on
26 December. Ports 8321 and 8399 were only read with `lsof` (8321 had the owner's lab,
8399 nothing). The owner's lab, `data/` and `~/.modellab-owner-lab` were not written.
The gates read 10.2 to 10.6 GiB available, and 9,361 of 10,240 MiB of swap was in use at
23:00 (9,837 MiB at the Hub step's start): memory was tighter than on 25 and 26 December.
(Corrected by the review: this said "9.36 of 10 GiB".)

## 1. GPT-2 tuning (`gpt2_tuning` 45725624): tests passed

From 22:49:32 to 22:49:50 UTC at a one-minute load of 3.0:

    cd examples/standard_tools && env MODELLAB_AUTHORED_GPT2=/private/tmp/gpt2-fullsize-authored-v3 \
      uv run --locked --offline pytest -q -rA tests/test_gpt2_tuning_supervised.py

32 passed, none skipped, in 17.3 s, `test_guarded_probe_and_confirmed_close` and
`test_malformed_child_frame_and_output_replacement_are_reaped` among them. The authored
folders in `/private/tmp` were present and the fixture check found both equal to their
recorded provenance and inventories first. This shows the changed GPT-2 tuning
supervisor starting, closing and reaping a real guarded child; it does not train a
model to the end. It is not an acceptance: `gpt2_tuning` has none of its own, and the
GPT-2 product sequence, which records its identity and uses its recipe, inputs and
checkpoint code (but has its own supervisor), failed (step 2).

## 2. GPT-2 product (`gpt2_product` a618ab06): failed

The 28 December scripts were copied and run. What changed in them, against
`scripts-2026-12-28-original/`: in `env.sh`, the worktree path, the evidence folder and
`COMMIT_PREFIX=b4b56ca2`; in `browser/playwright.config.mjs`, the same two paths. Nothing
else. The preflight passed: interpreters present, `e2e/node_modules` present, all locks
unchanged, the fixtures equal to their record, and `expected-source-revision.txt` says
`a618ab06…`. The web build exited 0.

| Stage | When (UTC) | Gate reading | Result |
|---|---|---|---|
| Sequence gate | 22:50:29 | load 3.25 / 3.33 / 3.88, 10.62 GiB available | met |
| Trial (`derisk`) | 22:50:32 to 22:52:41 | load 3.25 / 3.33 / 3.88, 10.60 GiB available | passed |
| Main | 22:52:42 to 22:58:06 | load 3.85 / 3.61 / 3.92, 10.17 GiB available | **failed, exit 1** |

In the main stage, the runner's `POST /api/runs/5a456adbdaac/continue` (Continue after
a Stop) was answered 500, "The checked run action could not finish", after 9.8 s. The
server's log gives the cause: `supervision.MemoryRefused("insufficient parent available
memory before model open")`, raised when Continue's restore checked memory before
opening the model (`Gpt2Training.__init__` → `_segment(validate_only=True)` →
`worker.command('restore')`). The workspace's resource samples show available memory at
10.1 to 10.2 GiB, then 9.59 GiB, then 7.86 GiB in the last three samples. The lowest of
the 1,184 samples was 7.30 GiB, with no child alive (five samples between launches, at
about 306 s, fell to 7.30 to 7.94 GiB); 8 samples were below 8 GiB. On 25 and 26 December
the least available memory sampled with a child alive was 13,359,808,512 and
13,001,326,592 bytes (12.4 and 12.1 GiB; the review corrected "13.0 to 13.4 GiB").

The main workspace had 22 launches, all naming `a618ab06…`. 21
exited 0 with their exit confirmed. The 22nd, Continue's child, ended −9 with stop
reason `MemoryRefused`, exit confirmed. No fault stage, replay, browser stage or audit
ran, so there is no launch count for a whole sequence and no audit result. The rules of
this acceptance forbid a retry of a failed stage, so none was made.

**A finding:** a memory refusal at a GPT-2 Continue reached the person as a bare 500.
`MemoryRefused` is not a `LabError`, so `RunActionRoute`
(`server/modellab/fine_tuning/gpt2_run_routes.py`) gave its generic message, with no
hint that memory was short. The guard itself did what it should. Fixed by the review
(a2674544; neither file it touched is source-locked): such a refusal is now a 409 with
the words the run shows when an attempt fails later, for example "Not started: this
needs 8 GiB of free memory and 7.8 GiB is free now." and "Saved states up to step 1 are
kept. Close other apps, then Continue."

## 3. Chat tuning on MPS (`chat_tuning_device` 8ff74955, `chat_tuning_evaluator` 94b9c12c): passed

The 25 December harness (`.evidence/chat-mps-comparison-2026-12-25/harness/`) ran
through the real app in process: prepare, device check, training on MPS, Stop after
update 6, Continue to 12, then the held-back comparison. It could not run unchanged,
because its reference, the 21 December Stop-and-save measurement, was deleted on 26
December. The changes (`chat-mps/harness.diff`, made by `chat-mps/edit_harness.py`):

- `SCRATCH` and `EVIDENCE` point at this run's folders.
- `reference_state` reads the kept 25 December run instead: its saves at 0, 1, 4, 6, 8
  and 12 and the losses of updates 1 to 12 in its `run.json`. That run was bit-equal to
  the 21 December reference. Before it is used, each of those six saves is checked
  against the committed `runtime/chat_tuning/numerical-history.json` MPS digests, and
  the run stops if one differs.
- Before any child, every file of the kept folder is checked against its
  `MEASUREMENTS.sha256`: 27 entries, all equal, none unlisted.
- After the run, each new save's digest is checked against the numerical history, and
  each held-back case's status, reply, loss and scores, for both arms, are compared with
  the 25 December ones.

From 23:00:28 to 23:03:06 UTC (154.2 s; 114.9 s on 25 December), at a one-minute load
of 2.95 before and 3.26 after:

- The device check answered 200 at the first try, with `probe_revision` `8ff74955…`,
  observed device `mps` and every check verified.
- The run stopped at update 6 with saves 0, 1, 4 and 6, then went on to 12 and
  finished, with saves 0, 1, 4, 6, 8 and 12.
- Every tensor of all six saves equals the kept 25 December saves bit for bit, and their
  manifests are equal apart from timings. The losses of updates 1 to 12 are equal to
  theirs. All six digests equal the numerical history's, the 8 and 12 among them
  (`74285a3e…`, `f2810ac4…`).
- The comparison was available. Every held-back case of both arms completed, the same
  six cases as on 25 December, and every reply, loss, status and score equals the 25
  December one.
- Six children ran (probe, three workers, base and tuned). Each exited 0 with its exit
  confirmed. All of them name `chat_tuning` `b5306db3…`.

What this shows: with the changed `chat_process.py` and the two locks' current bytes,
the device check admits MPS, and a Stop, a Continue and the held-back comparison give
the same bits and the same replies as before the change, on this Mac at a low load.
What it does not show: CPU (not run), the restart at every step of the 21 December
measurement (not repeated: one Stop, after update 6), the race itself (a close reply
written between an empty read and the exit check; only the unit tests make it happen),
another Mac or another load. The evaluator's identity is not written into the comparison's record; it
is shown by `relock.py --check` before and after the run. A chat device admission or
comparison saved before this code no longer reads: the owner's lab must run the device
check again.

## 4. Hub lesson (`hub_models` e0f1c846): measured

Batch 4's scripts ran unchanged (`hub/scripts-2026-12-25-batch-4-original/`) except
`hub_record.py`, which writes a new block, `remeasured_lab_cug`, works out every figure
in it from this measurement's records instead of writing them in, and reads two sessions
instead of three (`hub/scripts-changes.diff`). From 23:04:18 to 23:06:36 UTC, at
one-minute loads of 3.1 to 4.3:

- `prepare_data.py` made APFS clones of batch 3's files. All nine matched their pins:
  604,641,231 bytes of model files and 173,131 bytes of picture. The lab read both
  folders ready.
- A lab on loopback port 18531 made 14 runs in two sessions (runs, stops). All 6
  finished runs of the example picture with its three phrases gave the web fixture's maps
  (`eca47a0f…`).
- Finished runs took 6.1 to 15.6 s; the slowest was the first run after the lab
  started. Sampled peaks were 949,354,496 to 1,827,454,976 bytes. Both are inside the
  record's limits, and they leave those limits as they are.
- A Stop 1.0 s after the start, and Stops 0.569 s and 0.716 s after the weights were
  mapped, ended their children (−15, exit confirmed), and the next runs finished. By the
  stage times of the finished runs of the same picture and phrases (m7, s3), both later
  Stops fell inside the model call; that is inferred, not observed, as the child names
  its stages only when it replies. (Corrected by the review: this said the 0.716 s one
  fell after it, from the example picture's shorter call; 7ab573e3 corrected the
  record's sentence.)
- The refusals gave 422 `hub_picture_too_large` and 422 `hub_picture_unreadable`.
- The children were refused only the three kinds seen before.
- The Reproduce commands, run under `sandbox-exec` with the network denied, exited 0.
  `uv sync` reported "Checked 30 packages". The table and all 371,712 scores equal the
  lab's.

`runtime/hub_models/measurement.json` now names `source_lock` `e0f1c846…`, with the
block's `source_lock_before` `685b81c2…` and `source_lock_measured` `e0f1c846…`. Neither
that file nor its test is a member of any lock. In
`server/tests/test_hub_lesson_measurement.py`, the lab-cug allowance (`MEASURED_LOCK`,
`UNMEASURED_LOCK`) is gone, batch 4's block is checked against the identity it measured
(`685b81c2…`), and a new test checks the new block (commit 0fce408e). The Hub tests
passed on the Mac's Python 3.15.2 (275 passed, 1 skipped) and under 3.13 with
`scripts/server-tests-py313.sh` (275 passed, 1 skipped). The skip is the same on both.

## Not covered

- **The race itself.** No run here wrote a close reply between an empty read and the
  exit check. That case is shown only by the unit tests that came with lab-cug.
- **GPT-2 product as a whole:** every stage after the main stage's failure; the
  older-copy upgrade stage (the 7 December copy is gone, as on 26 December); the
  optional `hub-guarded` stage; `qwen.sh` (not needed). Because the sequence did not
  finish, lab-c51's 15-second job join has not been accepted either.
- **CPU** for the chat lesson, and the restart at every step on MPS.
- **Load.** Every step ran at a one-minute load of 3 to 4.3, so nothing here says how
  the changed code behaves at the loads of 30 to 120 seen on other days.

## Per lock

- `gpt2_tuning` 45725624…: its opt-in real-child tests passed on 29 December 2026
  (step 1). The GPT-2 product run, which also trains through it, did not pass.
- `gpt2_product` a618ab06…: **not accepted.** The main stage failed on a memory refusal.
- `chat_tuning_device` 8ff74955…: accepted on MPS on 29 December 2026 (step 3).
- `chat_tuning_evaluator` 94b9c12c…: accepted on MPS on 29 December 2026 (step 3). Its
  identity is shown by `relock.py --check` before and after the run, in a worktree clean
  at b4b56ca2; the comparison's own record does not name it.
- `hub_models` e0f1c846…: measured again on 29 December 2026 (step 4), and the record
  names it.

## Evidence

All the evidence is in the untracked `.evidence/gpt2-acceptance-2026-12-29-close-reply/`
of the main checkout:

- `machine-before.txt` (the readings of 22:47, written down afterwards)
- `step1-gpt2-tuning/`
- `scripts/` and `scripts-2026-12-28-original/`, `browser/`, `logs/`, `FAILED.txt`, and
  `main-workspace-evidence/` (the failed main workspace's `evidence/` folder, copied)
- `chat-mps/`
- `hub/`

`MEASUREMENTS.sha256` lists every file but the script that wrote it (`manifest.py`),
with two spaces, for `shasum -a 256 -c`; the review checked all 2,631 entries equal. The
derisk and main workspaces are still in the user temporary folder (`workspaces.txt`).

## For a later GPT-2 try

Use a new evidence folder and the whole sequence: nothing of this try counts towards it.
The product refuses to open or restore a model below 8 GiB available (and stops a
running attempt below 4 GiB), and the scripts' gate uses the same 8 GiB, so a gate that
passes near 8 GiB can be followed at once by a refusal like this one. On 25 and 26
December the main stage's child peaked at about 2.5 GB (2,510,782,464 and 2,498,068,480
bytes sampled; the lab's server about 0.4 GiB beside it), and the least available memory
sampled with a child alive was 12.4 and 12.1 GiB. On 29 December the samples taken
between children ranged from 10.59 to 7.30 GiB: a swing of 3.3 GiB that the stage's
children did not cause. So start with at least 12 GiB available that has stayed there for
some minutes, and swap not nearly full. The scripts need only `env.sh` and the browser
config changed, as here.
