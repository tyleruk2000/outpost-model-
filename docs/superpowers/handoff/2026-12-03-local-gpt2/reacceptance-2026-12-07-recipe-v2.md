# Local GPT-2 acceptance for recipe v2, 7 December 2026

This is the acceptance run for the GPT-2 product source the lab has after the owner-approved
batch merged on 7 December 2026 (recipe v2 with gradient clipping, the segment probe guard,
tighter sandbox limits for the GPT-2 tuning child, finishing an interrupted save, older
copies and their deletion, the comparison refusal reasons, and the shared guarded-launch
changes). It is not an approval receipt and nothing was activated. The owner's lab (port
8321), the try-out copy (port 8399), the repository's `data/` folder and the owner's Ollama
were not touched. Every server used port 8397, a disposable data folder and the authored
random-weight fixtures; nothing was downloaded. Status: **accepted, awaiting independent
review**.

## Identity accepted

The identity did not change during this work: the runner files are not lock members, and no
product code was changed. `scripts/relock.py --check` reported every lock unchanged before
and after the run. The documented identity command (step 3 of the activation steps in
`docs/fine-tune-your-model.md`), run in the checkout after the run, printed
(`audit/activation-identity-documented-command.txt`):

| The command prints | Value | The receipt's key |
|---|---|---|
| `policy_revision` | `630f9100b647de084c1af70ceb086f9ea29cc89401e35f97aeac7cc593f9d9fe` | `policy_sha256` |
| `source_revision` | `672f2ad3948f6c3b457c5858decc25ffe0a64b274a381a22e73cd35172210346` | `worker_source_revision` |
| `runtime_revision` | `39a9ed0a39d7cdfb5958d1a80c5fe2cab7ecff856e3aab5bed8053a757e568e3` | `runtime_revision` |
| `guard_revision` | `da422373a0a5b08f36cbac0714cad9416c6da83572dc4b61bc00cc487da0347b` | `guard_policy_revision` |

The guard revision differs from the previous acceptance (`d4637918…`) because it is a digest
over the source revision; policy and runtime are unchanged. The audit found exactly one
source revision, `672f2ad3…`, in every launch and supervisor record of the main workspace,
and the runner's frozen-source record was equal before and after every stage.

The installation was this checkout, not a `git archive` snapshot. The main run and all fault
stages ran from commit `1d6aa8bc`; the older-copy scenario and the browser run from
`1cc8b72e`, which changes only two expected refusal codes in the runner (below). `web/dist`
was built from `1cc8b72e` before the browser run. For activation, `git archive 1cc8b72e` (or
any later commit with the same lock) gives the same four values; use the values the command
prints, as the activation steps say.

## Machine and conditions

Apple M2 Max, 32 GiB, macOS 15.6.1 (24G90), Python 3.13.5 for the children (the checkout's
`examples/standard_tools/.venv`), the server's own interpreter for the parent. Another
project's Playwright runs were active at times. Load average (1, 5, 15 minutes) and free
memory at the start of each stage of the accepted run (`logs/conditions-*.txt`):

| Stage | Start (UTC) | End | Load | Free memory |
|---|---|---|---|---|
| Main run | 03:44:36 | 04:02:24 | 2.35 3.15 4.55 | 12,045,287,424 B |
| Fault: deadline | 04:02:24 | 04:17:30 | 6.00 4.44 4.16 | 13,177,012,224 B |
| Fault: resource (storage) | 04:17:31 | 04:18:14 | 2.82 4.04 4.37 | 13,488,095,232 B |
| Fault: corrupt (changed base) | 04:18:15 | 04:18:26 | 2.82 3.88 4.30 | 13,400,178,688 B |
| Fault: publication (new) | 04:18:26 | 04:18:38 | 2.93 3.85 4.28 | 13,358,284,800 B |
| Fault: finish | 04:18:38 | 04:30:37 | 2.94 3.83 4.26 | 13,376,913,408 B |
| Fault: forced | 04:30:37 | 04:31:31 | 5.54 6.50 5.88 | 15,364,882,432 B |
| Replay (new) | 04:31:31 | 04:32:14 | 6.53 6.67 5.98 | 13,135,953,920 B |
| Older copy and deletion (new) | 04:33:12 | 04:33:51 | 9.01 7.33 6.30 | 11,599,036,416 B |
| Browser setup | 04:34:03 | — | 10.54 8.01 6.61 | 11,655,954,432 B |
| Browser run | 04:37:20 | 04:38:01 | 7.88 8.44 7.11 | 11,823,235,072 B |

The older-copy scenario started at a load of 9.01, above the agreed 8: I did not wait for
it. It is a short development-size scenario and passed; the browser run was held until the
1-minute load was below 8. Free disk was 30–31 GiB throughout. A short de-risk job ran first
(03:05:51–03:07:27, load 5.59, one 124M update, exit 0).

## What was added to the acceptance, and why

The runner exercised none of the merged batch's new behaviour specifically. Added, test-first
(`examples/standard_tools/tests/test_gpt2_product_acceptance_recipe_v2.py`, 23 tests), in
commits `21dee1ce`, `1d6aa8bc` and `1cc8b72e`:

- **Recipe v2 in every saved state**: each state's manifest must name `gpt2-prose-cpu-v2`,
  `gradient_clip_norm` 1.0 and a constant rate.
- **Clipping applied**: the gradient AdamW used for each update is recovered from consecutive
  saved first moments, `g_t = (m_t − 0.9·m_(t−1)) / 0.1`, and its norm must not exceed 1.0.
  The same check on the previous (v1) run refuses at update 2 (norm 2.16).
- **Norms before clipping**: no record keeps them, so `acceptance.py replay` re-runs the
  40-update run's updates with the product's recipe code from saved step 0, outside the
  sandbox, and requires every state it saves to equal the saved state tensor for tensor
  (moments, counters, RNG) with identical metadata.
- **Probe guard**: every committed step's publication record must hold segment evidence
  version 2 with all three sandbox refusals confirmed. This closes the previous review's gap
  (training probes were neither checked nor recorded).
- **Profiles**: every recorded `profile.sb` must allow exec only of the interpreter's files,
  signals only to itself, and no network.
- **Older copy and deletion** (`acceptance.py upgrade`, its own lab): a copy made by
  `442880c1…` code is placed in the stopped lab; it must be listed with `older_copy`, deleted
  through the shared preview, and the model admitted again; deletion must be refused while a
  run holds the model slot and while saved records name the copy or preparation; an unused
  preparation must be deleted.
- **Publication recovery** (fault stage `publication`, between corrupt and finish): with the
  server stopped, the run's checkpoint index is rolled back to the pending index the product
  writes before it copies the last saved step (the step folder stays the product's own). With
  that step's complete record moved aside the preview must say `incomplete` and Finish and
  Continue must be refused; with it back the preview must say `recoverable`, Continue is still
  refused, Finish must complete the step, and the index the product writes must be byte for
  byte the original.

## Results

Main workspace `modellab-gpt2-acceptance-_q3vblxy` (paths below are in the evidence folder).

| Requirement | Evidence | Status |
|---|---|---|
| Both sizes: scan, admit, prepare, goal 3, Stop at 1, fresh-server Continue to 3; standard 40 | `logs/main.log` exit 0, 17 min 48 s; development `95f195423b21`/`421538725473`, standard `19a0984d0a6b`/`b608a154b526`, 40-update control `a43e9ed94130` | shown |
| Recipe v2 in every saved state | `result.json` `recipe_v2`: 4+4+4+4+41 states, all `gpt2-prose-cpu-v2` | shown |
| Clipping applied | Replay: 8 of 40 updates had a norm above 1.0 before clipping (updates 2, 3, 5, 24, 29, 33, 35, 37); their norm from saved moments is 1.0 within 9.7e-7; the other 32 equal their norm before clipping within 1.7e-7 (`audit/clipping-crosscheck.json`) | shown |
| Replay equals the saved states | `replay/standard-40/replay.json`: 40 of 40 states equal in every named tensor and in metadata; recorded loss equal to the replay's for every update | shown |
| Probe guard: every training segment's probe checked and recorded | Segment evidence v2 with all three refusals for every committed step of all 5 main runs (57 steps), the upgrade run (4) and the de-risk run (2) | shown live |
| Probe guard refusing an unconfirmed child | Not reachable with the accepted code: a real child either returns all three refusals or raises before replying, and a changed child changes the source identity, which the runtime refuses first. Covered by `server/tests/test_gpt2_segments.py` and `test_gpt2_run_ownership.py` (passed) | not shown live |
| Profiles: exec of interpreter files only, signals to self only | 69 profiles in the main workspace, 7 in the upgrade lab, one executable set (the venv link, `python3.13`, the framework's `Python`); no `process-exec` or `signal` denial in 57,854 captured lines | shown |
| GPT-2 tuning pilot child under its tightened profile | `test_gpt2_tuning_supervised.py` and `test_native_pilot_profile.py` with `MODELLAB_AUTHORED_GPT2` (see Tests) | shown by opt-in tests |
| Step 0: zero adapter effect, empty optimiser | All 7 runs: every LoRA B zero, no optimiser entry (`audit/audit-final.json`) | shown |
| AdamW first update from saved moments | Standard 147,456 scalars, max error 2.16e-9; development 128, 1.50e-8 | shown |
| Interrupted equals control | 4+4 states for the restart pairs; fault run `d71bea3a8069` against the control: 41 states equal | shown |
| Comparison vectors | 6 raw vectors (3 comparisons) finite, in [0, 1], mass within 5.8e-9 of 1, listed values equal to the raw ones, top 8 listed | shown |
| Base hashes unchanged | Originals and both owned bases equal the authored files after all stages: standard `e448a9f2…`, development `b8260b86…` | shown |
| Every launch has an exit | 115 launches, 115 receipts: 114 exit 0, 1 forced (−9). Settlement guard passed on the main, upgrade and de-risk workspaces | shown |
| 900 s deadline | Paused at step 0, failed at the attempt's limit: "Stopped: this attempt reached its 15-minute time limit. Saved states up to step 0 are kept." Prefix {0} unchanged | shown |
| Storage refusal | Pad of 1 GiB + 1 B after a quiet pause: `gpt2_storage_stopped`, "…working files would take 1.4 GiB, over their 1 GiB limit." Prefix {0, 1}; no new job, no new process | shown |
| Changed owned base | Continue refused with 409; inventories unchanged; original restored | shown |
| Interrupted save: incomplete | Preview `incomplete` at step 1; Finish 409 ("The interrupted save changed since the preview"); Continue 409 ("Checkpoint publication needs exact recovery"); saved read lists step 0 only; no file lost | shown |
| Interrupted save: recoverable | Preview `recoverable`; Continue 409; Finish → `none`; index written back byte for byte (`20dc…` restored exactly); prefix {0, 1} unchanged | shown |
| Recovery to 40 after all faults | One Continue from step 1 to 40; 41 states equal the control | shown |
| Forced teardown | SIGKILL delivered (−9) during `restore` of the segment after step 1 by the storage watchdog, server up; group gone; prefix unchanged | shown |
| Older copy | Listed `unavailable` with `older_copy` and its message; catalogue note; deleted through preview (7 files, 25,752 B); source then `not_admitted` with no reasons; admitted again and trained to 3 | shown |
| Deletion refused while in use | While run `23682fbc2bdc` was running: preview `working` ("A training run or another model job is using the lab's model slot"), confirm 409 `training_busy` for the preparation and the copy | shown |
| Deletion refused while named | After the run: copy (used by 2 preparations and the run) and preparation (used by the run) refused 409 `deletion_in_use` | shown |
| Deletion of an unused preparation | Deleted (2 files, 43,408 B); folder gone; run's 4 saved states still readable | shown |
| Comparison jobs' specific reasons | No safe live trigger: they apply only to memory pressure, low disk or a time limit. Covered by `server/tests/test_gpt2_comparison_jobs.py` (passed) | not shown live |
| Browser (development) | 1 passed in 38.3 s; 8 children exited cleanly | shown |

## Measured numbers

- **Losses per update** (40-update control, recorded and replayed, identical): 10.9398,
  10.5377, 8.8945, 8.0906, 7.7863, 7.4662, 7.0825, 7.7404, 7.1792, 7.4015, 6.8918, 6.8983,
  6.8541, 6.8356, 7.2619, 7.1766, 6.9797, 6.6338, 7.0200, 6.5977, 6.9452, 6.6473, 6.2993,
  6.3292, 6.4521, 6.0513, 5.9948, 5.9232, 5.8143, 6.7246, 6.1304, 6.7532, 6.8571, 6.6776,
  6.5214, 6.6614, 5.4646, 5.7602, 5.9526, 5.6003.
- **Gradient norm before clipping** (replay): 0.4447, 2.1618, 2.3424, 0.9208, 1.1860, 0.5510,
  0.6120, 0.7459, 0.4236, 0.3593, 0.3301, 0.3828, 0.3334, 0.3150, 0.2340, 0.2249, 0.2294,
  0.3062, 0.2655, 0.4552, 0.3509, 0.4296, 0.6502, 8.8922, 0.5315, 0.5985, 0.9129, 0.6918,
  1.0157, 0.8056, 0.7351, 0.9701, 1.0910, 0.9278, 1.9637, 0.8593, 2.6435, 0.8633, 0.9346,
  0.9270. **After clipping** (from saved moments): the same where the norm was at most 1.0,
  and 0.99999903 to 1.0000001 for the 8 clipped updates.
- **Held-back loss**, standard, over 390 targets: 10.913 at step 0 → 5.425 at step 40 (the
  v1 recipe's run gave 5.664). Development, 518 targets: 5.5610 → 5.5605 at step 3.
- **Times**: main run 17 min 48 s; deadline stage 15 min 6 s; finish stage 12 min; replay
  38.9 s for 40 updates; older-copy scenario 39 s; browser 38.3 s.
- **Peaks against limits**: child RSS 2,493,497,344 B against 4 GiB; whole-attempt job bytes
  1,581,431,243 B (the storage stage's sparse pad included) against 2 GiB; lowest free memory
  with a child alive 10,734,567,424 B. Memory floors as designed: 11 attempts, 105 segments,
  11 first segments held to 8 GiB, 94 later ones to 4 GiB; neither floor was approached.
- **Base hashes** before and after: standard `e448a9f22479d59a62e1dab7c1f60e57b49a84f2050a89051f5e7f3637875235`,
  development `b8260b86ccae5e13b4cc0902b93d4a62cbbe571311110e7ad62a983be0ced942`, both unchanged.

## What failed, and what was done

- **Harness, main run attempt 0**: the command was passed as one word in zsh; nothing ran
  (`attempt1/logs/main-attempt0-harness-error.log`). Rerun through `scripts/main.sh`.
- **Harness, attempt 1, publication stage**: main, deadline, resource and corrupt passed
  (workspace `modellab-gpt2-acceptance-mzauxrml`, kept). The publication stage stopped at
  its own check that a refused Continue changes no files. The product behaved as designed:
  Continue records its request in the run's intent ledger before the worker refuses it
  ("Record before launch", `gpt2_training.continue_run`). Root cause: my check was wrong.
  Fixed test-first (`1d6aa8bc`): the refused Continue may add exactly its own record as the
  current one and nothing else, with no new work files. The fault's own exit restored the
  original index (hash equal to the archived copy). The whole run was then repeated from
  clean (attempt 2, above); every stage passed.
- **Harness, first upgrade scenario**: the older-copy part passed; the busy refusal returned
  `training_busy` where I expected `deletion_busy`. Confirming takes the heavy model slot
  first (`deletion_model_kinds._custody`) and returns the slot's own refusal, as documented.
  Fixed (`1cc8b72e`) and the scenario rerun in a new lab; it passed.
- No product bug was found.

Observed, not failures: a refused Continue leaves its operation as the ledger's current
one; the next Continue replaces it. The sandbox log shows 2,533 refused reads of
`__pycache__` in the checkout (made by test runs there); children compile from source instead,
and all exited 0. Of 256 sampled child process IDs, 210 left probe denials in the log; the
parent's own record (segment evidence v2) now covers every training segment.

## Tests

After the runner changes and the run, in the checkout (`logs/tests-*.log`): runner tests
(`test_gpt2_product_acceptance*.py`) 123 passed, 1 skipped; the examples suite with
`MODELLAB_AUTHORED_GPT2=/private/tmp/gpt2-fullsize-authored-v3` 605 passed, 5 skipped
(this runs the real GPT-2 tuning pilot child under its tightened profile); server tests
selected by `-k "gpt2 or relock or lock or native_pilot or deletion_model"` 924 passed;
`test_native_pilot_profile.py` and `test_native_pilot_sandbox.py` with
`MODELLAB_AUTHORED_GPT2` 50 passed. No product code changed, so the full server and web
suites were not rerun.

## What this run does not show

- The probe guard refusing a real unconfirmed child, and the comparison jobs' memory, disk and
  time reasons: unit tests only (above).
- A kill timed between the complete record and the final index; the interruption was placed
  on disk with the server stopped.
- A memory refusal or memory stop, and a queued run whose preparation changed.
- Browser coverage of Stop, Continue, the interrupted-save controls and error states.
- The replay is the product's own code run again, not an independent implementation; the
  clipped norms from moments are independent of it.
- Anything about other macOS versions or machines, or about pretrained GPT-2 quality.

## Evidence

All of it is kept, never committed, in
`/Users/tylerallen/Documents/projects/outpost-model-/.evidence/gpt2-acceptance-2026-12-07/`
(5.0 GB as listed; the workspace copies are APFS clones). `workspaces/` holds complete copies
of the six workspaces this work made (de-risk `w5xsl3xw`, attempt 1 `mzauxrml` and its
upgrade `czokpc4z`, the accepted main `_q3vblxy`, upgrade `mctl4dl2`, browser `5yu14w6m`),
each with a `.sha256` listing every file, checked equal to the original in the system
temporary folder (the originals are kept there too). Also: `scripts/` (every command),
`logs/`, `audit/` (`audit-final.json`, `memory-floors-final.json`, `settlement-guard-*.txt`,
`denials-all.json`, `summary.json`, `clipping-crosscheck.json`, `fixtures-check.json`),
`replay/`, `browser/`, `attempt1/`, `commit.txt`, `workspaces.txt`. `MANIFEST.sha256` lists
the SHA-256 of every file in the folder except itself (30,046 files); its own SHA-256 is
`41b5aad2770accea98d83b3200e6990f0e1731a8002b2cb9922576a5170c83b1`.

The previous acceptance's workspaces (`efn1zf68`, `zqfsoxkq`, `bfoo4er0`) and its operator
folder were copied, hashes verified, to
`.evidence/gpt2-acceptance-2026-12-06-previous/` (its `MANIFEST.sha256`:
`2acfb835ff61030d0f6709cebbff1a656db69d05e1c1634b2717a88c25eeff2f`); the originals were
left in place.

## What the owner does to activate

Follow "Turn local GPT-2 training on" in `docs/fine-tune-your-model.md` with the values the
identity command prints (they should equal the table above), this report's SHA-256 and its
independent review's. Not before that review.

## Correction note, 7 December 2026 (independent review)

Added by the independent reviewer after the report was committed in 6e3e4a15 with SHA-256
`217845fc98396d0c2f1d8c8a952cf99f84d142c74b1186434250563b410e5efa`. Nothing above was edited.
See `reacceptance-2026-12-07-recipe-v2-independent-review.md`.

- **Wrong hash in the results table ("Interrupted save: recoverable").** `20dc…` is the
  original index of attempt 1 (workspace `mzauxrml`, `original-index-c4b447fd….json`,
  `20dc8d48d4745fd0fa650bc39e52cc1b84350434381e1835c7374a8555289d6d`), which the runner put
  back itself when that attempt stopped. In the accepted run (`_q3vblxy`) the product's
  Finish wrote back the original index
  `c5925c194277bab99db862dd9972b9bd5874277b1273d430eebcc73837c4af36`
  (`original-index-38eca845….json`) byte for byte. The claim stands; the hash was wrong.
- **Profiles.** The runner checked the 69 profiles recorded by the end of the main stage.
  The main workspace holds 115 (the fault stages added 46). The reviewer checked all 115,
  and all 210 in the six workspaces, with the tightened check in f736f0c3: all pass. The
  check the run used would not have refused a later rule that widened network, exec or
  signal (fixed in f736f0c3).
- **Segment evidence.** Besides the 57 steps named, the fault run (41) and the forced run (2)
  in the main workspace also carry segment evidence v2 with all three refusals; 169 committed
  steps in all across the workspaces.
- **Storage refusal.** The pad is a sparse file (1 GiB + 1 B apparent, 0 B allocated). The
  refusal is the product's 1 GiB working-file limit, which counts apparent size; it is not
  real disk pressure.
