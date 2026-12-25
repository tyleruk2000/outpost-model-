# Locked batch 4 measured again, 25 December 2026

This is a measurement of b40ad4d8 on the owner's Mac (Apple M2 Max, macOS 15.6.1,
12 CPUs, 32 GiB) for the two locked wordings the owner approved on 25 December 2026. The
test used the worktree `agent-aa39af9d33e728157` with its own installation, its own
Python 3.13 example environments, rebuilt web pages and guarded children. The GPT-2
inputs were authored random models, so these results say nothing about their quality.
The isolated labs used loopback ports 18530 (GPT-2) and 18531 (Hub lesson). The owner's
lab gets no new approval or activation from this run. Nothing was downloaded. A second
agent reviewed this report on 25 December 2026
(`reacceptance-2026-12-25-batch-4-independent-review.md`) and corrected one statement.

## What changed

- `server/modellab/fine_tuning/gpt2_comparison.py:130` (575a890c). The comparison joins
  both saved states' top tokens into one list keyed by token ID and refuses when the two
  give different text for the same ID. The message said "Original token pieces differ";
  it now says "The two saved states give different text for the same token ID". The
  message never reaches a browser (`comparison_reason` and `refusal_reason` give fixed
  text), and no test, web text or glossary entry quoted it. A new test makes the two
  saved states disagree on token 0's text and checks the refusal; it failed with the old
  message first.
- `server/modellab/hub_lesson/process.py:156` (00ee1b41). When the lab cannot confirm a
  Hub child ended, it keeps the model slot and the native lock for the rest of its life:
  Run and Clear refuse, so only a restart of the lab frees the slot. At start the lab
  checks the lock: if nothing holds it, the job folder goes; if the child still holds
  it, the page says "An earlier run may still be ending", whose own hint names restarting
  the computer. The old hint was "Restart the lab; if this stays, restart the computer".
  It now says "Restart the lab to free the slot. When it starts, the lab checks whether
  the model process has ended." (Corrected by the review: I had written that the old
  message cannot stay after a restart. It can, when the child's exit was confirmed but
  the slot's release was not; see the review.)
  The server and web tests that quoted the old hint were changed with it.
- Relock in b40ad4d8. The Hub record is 52bcb461.

## Identities

| Lock | Before | After |
|---|---|---|
| `gpt2_product` | ed341edfadbf5670b58dc5fded3eb45071fee5ef261001b251a0143928ff3705 | c1575a7db6735a10539c0a3927f53e6e1209c58bb4fa041703a11fffd1c75dfb |
| `hub_models` | fb4881404fb60e2ce0a258c222b8b7f32c77b344083964136c1018fc81c9823c | 685b81c245682012298afb57c3cc914809e865c87e75d60e8aa6919113c97a41 |

`chat_export` (6c6ef72e…), `chat_notes` (cb082687…), `chat_tuning` (b5306db3…),
`chat_tuning_device` (f513df10…), `chat_tuning_evaluator` (2639a68d…) and `gpt2_tuning`
(2ea3d4fd…) did not move. `python scripts/relock.py --check` reported all eight locks
unchanged after the relock, before each measurement and after the last.

## Not measured, because nothing it depends on moved

The MPS held-back chat comparison and the chat device check were not run again: no
member of `chat_tuning`, `chat_tuning_device` or `chat_tuning_evaluator` changed. The
`chat_export` re-confirmation was run, because it is part of the GPT-2 acceptance run
batch 3 used and `gpt2_product` moved; `chat_export` itself did not move.

## GPT-2

The scripts of batch 3 were copied and run unchanged except for the worktree path, the
evidence folder, the port (18530), the commit prefix and, in the third attempt, the load
gate. Three attempts were made; only the third passed every stage.

- **Attempt 1** (`gpt2-acceptance-2026-12-25-batch-4`). From 17:55 UTC the gate read a
  one-minute load of up to 124.5 from other work on the Mac and refused twice after 30
  minutes each. On the third try it started the 124M trial at 19:06:02 UTC at a load of 7.75. The trial's admit job
  failed with `model_slot_busy`, and the runner then stopped on the native lock. The cause
  was mine: my Hub stops session (below) ran from 19:06:08 to 19:06:36 and took the same
  per-user native lock (`modellab-chat-native-<uid>.lock` in the temporary folder). No
  other stage started.
- **Attempt 2** (`…-attempt-2`). Every stage gate read a one-minute load below 8. The
  trial passed. In the main stage the 40-update control (3ae7d75db80c) reached its
  15-minute time limit at update 37 (`gpt2_deadline`, 900.07 s, all 38 states kept), so
  the runner refused the run. The gate had read a one-minute load of 7.11 and a
  five-minute load of 10.68 at the start. On batch 3's run the same control took 762.2 s.
- **Attempt 3** (`…-attempt-3`). I changed the gate to require the five-minute load below
  8 as well as the one-minute load. Every stage passed. The highest one-minute load the
  gate read at a start was 7.80. The trial took 97.0 seconds. The main stage ran from
  20:05:20 to 20:24:31 UTC. The two input folders matched the recorded inventories before
  and after.

| Check | Observation (attempt 3) |
|---|---|
| Stop and Continue | On both model sizes the four states through update 3 agreed with the uninterrupted run in all named tensors and in metadata apart from run identity. |
| Control 51d1e98e1bf6 | All 40 updates replayed. Gradients were clipped at updates 2, 3, 5, 24, 29, 33, 35 and 37. Norms recovered from the moments differed from the expected post-clip norms by at most 2.36 × 10⁻⁷. |
| First AdamW update | The largest absolute error across the seven runs was 1.4953 × 10⁻⁸. |
| Held-back loss | Standard: 10.913001 at update 0, 8.032474 at 3 and 5.424791 at 40, over 390 targets. Development: 5.561012 at 0 and 5.560510 at 3, over 518 targets. |
| Continuation bb35715f2587 | All 41 states agreed with the control apart from run identity. Run 381a281ccfbc stopped at its 1 GiB working-file limit and kept two states equal to the control's. |
| Faults | The six stages (deadline, resource, corrupt, publication, finish, forced) passed the committed runner's checks. The deadline stage counted down to 0.56 s remaining. |
| Supervision | The main workspace had 115 launches, all with supervisor receipts. One was the deliberate forced exit (−9) and 114 exited 0. Every launch and supervisor record names source revision c1575a7d…. The denial gate passed. |
| Resource samples | The peak child RSS in receipts was 2,510,782,464 bytes. The least available memory sampled with a child alive was 13,359,808,512 bytes, over 9,183 samples with a child. Samples cannot show every instant. |
| Earlier copy | The upgrade stage passed. The 7 December copy's listing was the same before and after. |
| Browser | The committed Chromium spec passed once with no retries in 37.9 seconds. |

The audit (`audit.sh`) passed all 15 checks. The run did not produce real memory
exhaustion or a power cut.

## Hub rows and prior jobs

`hub-run.py` ran once (stage `hub-guarded`, attempt 3) against the repository's local
Hub HTTP fixture. The lab built two datasets from Parquet: one of 18 training and 2
held-back rows, and one of 28 and 12. GPT-2 refused the single split, which counts as one
complete document. Chromium showed the reason at 390 and 1280 px, with zero horizontal
overflow, no console errors and Prepare disabled. A staged Hub job folder with a launch
marker and no receipt made the guard refuse with 409 `chat_ownership_unresolved`; the API
job failed with `work_refused`, and no new GPT-2 launch was recorded. After a confirmed
exit receipt was added, preparation gave 2,078 training and 450 held-back targets, and
run fbce3229c504 reached step 3. The folder states were staged.

## Chat export

`qwen.sh` ran once, after attempt 3. The lab verified a disposable copy of the nine Qwen
files, read from `~/.modellab-owner-lab/models/qwen3-0.6b-c1899de289a04d12100db370d81485cdf75e47ca`
without changing them. The reference reader was rebuilt from a local clone of llama.cpp
at 1579b02545274244eb159d204218d8dfab37baf0. The real own-examples test passed in
188.82 seconds.

The adapter trained for 12 updates. All three held-back rows had a lower reference
negative log likelihood with the adapter: 0.800 to 0.227, 0.627 to 0.268 and 1.519 to
0.367. Neither arm matched a reference literally. Merge parity held over 338 positions,
with a largest difference of 0.000290871 and no change to the top token. Each F16 GGUF
file was 1,198,182,240 bytes and passed 16 of 16 checks. The reference reader agreed on
prompt IDs, template and top tokens over 338 positions per file. The largest absolute
logit differences were 0.038929 (base) and 0.036804 (merged). The files' SHA-256 are
73dca7f5… (base) and 30df8488… (merged), the same as on 22 and 25 December. The test did
not import into Ollama.

## Hub lesson (hub_models)

Nothing was downloaded. `prepare_data.py` APFS-cloned (`cp -c -p`) the eight CLIPSeg files
and the example picture batch 3 downloaded, checked each clone's size and SHA-256 against
`manifest.json`, and wrote each folder's receipt with the lab's own `_receipt_payload`, so
the receipt names the clones' inodes. All nine matched: 604,641,231 bytes of model files
and 173,131 bytes of picture. The lab's own `files_state` read both ready, and
`verify_model_folder` and `verify_picture` passed. A lab from this worktree on port 18531,
with a disposable data folder in the evidence and no Hugging Face token in its
environment, made 24 runs in three sessions (runs-1 at 19:03, stops at 19:06, runs-2 at
19:07 UTC). `measurement.json` `remeasured_batch_4` records them.

- All 11 finished runs of the example picture with its three phrases gave `maps.f32`
  with SHA-256 eca47a0f…, the web fixture's bytes.
- Finished runs took 5.7 to 17.2 seconds. The slowest was the first run of runs-1, the
  first after its lab started, at a one-minute load of 10.82. Sampled peaks were
  877,969,408 to 1,821,147,136 bytes, the second from a 4,096 × 4,096 PNG with four
  phrases. Counted with the earlier runs, the record's rules give the same limits (60 s
  and 3.5 GiB).
- The EXIF orientation 6 JPEG was reported at 640 × 480.
- A Stop at 1.0 s ended its child (−15, exit confirmed).
- **Stop during the model call.** Batch 3's script waited for the page to show `call`,
  which it never shows: the page shows `running_model` for the child's whole life. This
  script watched the child with `lsof` (read only) and sent Stop a set time after the
  child first had `model.safetensors` mapped. In runs-2/m8 the Stop went 0.573 s after
  that, and in stops/s2 0.721 s after. Both runs ended with state `stopped`, return code
  −15 and the exit confirmed, and the next run finished. That these Stops fell in the
  call stage is inferred, not observed. In the finished runs of the same picture and
  phrases, load_model took 0.093 and 0.097 s, prepare 0.362 and 0.400 s and call 0.814
  and 0.755 s, so the call ran from about 0.45 to 1.2 s after the file was mapped. The
  child names its stages only when it replies.
- The first runs session watched the child with psutil, which has no `memory_maps` on
  macOS. It never saw the weights, so its m8 finished without a Stop. Its other runs are
  kept as measured. `scripts/measure-session-1-difference.txt` gives the code it ran.
- A 4,097 × 8 PNG gave 422 `hub_picture_too_large` and an 8 × 8 GIF gave 422
  `hub_picture_unreadable`, before any process started, in both runs sessions.
- The child's versions and classes equal the record's. No `child.py` process was left
  after any run.
- **Sandbox refusals.** macOS's log stream of Sandbox deny lines ran through each session,
  and the lines were kept for the process IDs of that session's children (24 started).
  The children were refused `file-write-data /dev/dtracehelper` 46 times,
  `file-read-data /private/tmp` 23 times and `network-bind local:*:0` 23 times. Nothing
  else was refused. Every run that was not stopped finished.
- **Reproduce commands.** The three commands in `reproduce.json`, with the checked clones
  as `{model}` and `{image}`, ran from the repository root in one shell under
  `sandbox-exec` with every network operation denied. They exited 0. `uv sync` reported 30
  packages checked and fetched nothing. The printed table is text-equal to the one
  `statistics()` and `table()` make from the lab's run runs-2/m2. `segment()` outside the
  lab, with `OMP_NUM_THREADS=4` as the lab sets it, gave the lab's 371,712 scores value
  for value.

## Incidents

- My Hub stops session ran from 19:06:08 to 19:06:36 UTC, while GPT-2 attempt 1's trial
  started at 19:06:02. Both take the same per-user native lock. The trial's admit failed
  with `model_slot_busy`, and the attempt stopped there (above). From then on I ran
  nothing that takes that lock while an attempt was running.
- The examples suite (`uv run --locked --offline pytest -q`), run at 18:00 UTC at a
  one-minute load of about 60 to 80, had 1 failure:
  `test_gpt2_product_real_child.py::test_real_product_child_runs_every_command_under_its_profile`.
  Its failure text was not kept. The test passed alone at 18:08 (load 35). The run after
  the measurements is reported under Tests.
- I did not connect to ports 8321 or 8399. The scripts checked them with `lsof` only:
  8321 had a listener (the owner's lab) and 8399 had none, before and after each Hub
  session. Neither the owner's `data/` nor `~/.modellab-owner-lab/` was written; the Qwen
  model folder there was read as a copy source.

## Evidence and reproduction

The evidence is in the git-ignored `.evidence/` folder of worktree
`agent-aa39af9d33e728157`:

| Folder | Files in `MEASUREMENTS.sha256` | SHA-256 of that file |
|---|---|---|
| `gpt2-acceptance-2026-12-25-batch-4` (attempt 1, failed) | 129 | b5c62c754793abee3243a0fd9bf560ae79e5826b5170f697de9decfa90d65675 |
| `gpt2-acceptance-2026-12-25-batch-4-attempt-2` (failed) | 8,996 | 81847fe803eccbab862dd87975fdc45cd6e3090a51234a73554af810b0c0ec1d |
| `gpt2-acceptance-2026-12-25-batch-4-attempt-3` | 24,732 | cca0bb77158794c6204976fb895327f1ab7d9b9cdddba205f13f4f7a5e6f56be |
| `hub-models-2026-12-25-batch-4` | 105 | 7b2796e2ff1dc72e2b820fab0edafabbd21735d28a295cd3b276c50bf6434c6a |

The GPT-2 manifests use batch 3's script (one space between hash and name, and the
llama.cpp clone's `.git` files left out); the Hub manifest uses two spaces, so
`shasum -a 256 -c` reads it, and lists every file in the folder, the cloned model files
included. Each GPT-2 folder's `workspaces/` holds clones of its workspaces; for attempts 1
and 2 that is the failed workspace.

To reproduce, use fresh evidence folders and the scripts kept in them, at the commit in
`commit.txt`, with a clean tree. For GPT-2 (attempt 3's scripts), run `preflight.sh`,
build the web app, then `scripts/retry-sequence.sh`, `audit.sh`, the `hub-guarded` stage
(`stage.sh hub-guarded $PY scripts/hub-run.py $R $DEV`), `archive.sh`, `archive-hub.sh`
and `qwen.sh`. For the Hub lesson, run `prepare_data.py <worktree> <source data> <new
data> <out.json>`, then `measure.py <worktree> <folder> runs`, then `stops`, then
`reproduce.sh <worktree> <folder>`, `summarise.py` and `hub_record.py`. Run nothing else
that takes the native lock meanwhile.

## Tests

`test_gpt2_comparison.py`, `test_hub_lesson_process.py`, `test_hub_lesson_runs.py` and
`test_hub_lesson_measurement.py`: 135 passed. `web/src/features/hubLesson/RunStep.test.tsx`:
85 passed. The examples suite (`cd examples/standard_tools && uv run --locked --offline
pytest -q`) at 21:12 UTC, after the measurements: 629 passed, 9 skipped.

## Limits

The GPT-2 inputs were authored random models, and the Hub folder states and the
publication interruption were staged. No physical exhaustion, power cut, Ollama import,
MPS or CPU chat comparison was measured. That the two Hub Stops landed in the model call
is inferred from stage times. No approval transfers to another source identity.
