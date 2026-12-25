# Locked batch 3 measured again, 25 December 2026

This is a measurement of 751d0770 on the owner's Mac (Apple M2 Max, macOS 15.6.1,
12 CPUs, 32 GiB) for lab-cb9 and lab-dvy. The owner approved the batch on
22 December 2026. The test used the worktree `agent-ab2bf756033a32531` with its own
installation, its own Python 3.13 example environments, rebuilt web pages and guarded
children. The GPT-2 inputs were authored random models, so these results say nothing
about their quality. The isolated labs used loopback ports 18490 and 18491. The owner's
lab gets no new approval or activation from this run. A second agent reviewed this
report on 25 December 2026 (`reacceptance-2026-12-25-independent-review.md`), which
made the three corrections marked *Corrected in review* below.

## What changed

- `server/modellab/tuning/chat_process.py` (5dea7cd9): `NativeWorker` keeps the first
  64 KiB of a child's error output in `stderr.log`. It counts the bytes it reads after
  that in the receipt's `stderr_discarded_bytes` and lets the child finish. Before this
  change, passing 64 KiB ended the child with `native stderr bound` (lab-dvy). A test
  first failed with that error and then passed:
  `test_error_output_past_64_kib_is_counted_not_fatal`.
- Five wordings in locked contracts say token, not piece (d305014f). These are
  `gpt2_contracts.py` lines 40 and 381, and `chat_lesson_contract.py` lines 454, 489
  and 520.
- `server/modellab/hub_lesson/jobs.py` joins the `gpt2_product` lock (266375a1), in
  the lock file and in `gpt2_product/supervision.SOURCE_FILES`. Its bytes are
  unchanged.
- Relock in 751d0770. The new Hub record is c12a5cce and the guides are 74f4808f.

## Identities

| Lock | Before | After |
|---|---|---|
| `gpt2_product` | 8d1176b40f31cd4924d9db96164564dc509ebc9d49ae511e61b94e704f9ffb45 | ed341edfadbf5670b58dc5fded3eb45071fee5ef261001b251a0143928ff3705 |
| `chat_tuning_device` | ead872fba080ef3a867540c3914d8b43d4ced47f635f3610f65d88133167ec14 | f513df106b92d090f76196c3cc20b2a261f99f3e29d7f9df9226903de201f79f |
| `chat_tuning_evaluator` | 81c4500ed9dd11027b2c1538dac79284f53f145b31ac1e8ddaae77b5b3008b54 | 2639a68d70dc47fd88e22e4481667b91660038ccf4a28e397ca586385df18d06 |
| `hub_models` | 4f9a6dfd7708b230d3ff5f0d037b653ed3d42d6d9b6378937137f0151d9c9fb3 | fb4881404fb60e2ce0a258c222b8b7f32c77b344083964136c1018fc81c9823c |

`chat_export` (6c6ef72e…), `chat_notes` (cb082687…), `chat_tuning` (b5306db3…) and
`gpt2_tuning` (2ea3d4fd…) are unchanged. `python scripts/relock.py --check` reported
all eight locks unchanged before and after every stage.

## GPT-2

The 22 December scripts were copied and run unchanged except for the worktree path, the
evidence folder, the port (18490) and the commit prefix. The 124M one-update trial
took 92.1 seconds. The main stage ran from 15:29:35 to 15:48:43 UTC. Every stage
began below a one-minute load of 8. The highest reading at a start was 7.93. The two
input folders matched the recorded inventories before and after.

| Check | Observation |
|---|---|
| Stop and Continue | On both model sizes the four states through update 3 agreed with the uninterrupted run in all named tensors and in metadata apart from run identity. |
| Control c71149e9d0f2 | All 40 updates replayed. Gradients were clipped at updates 2, 3, 5, 24, 29, 33, 35 and 37. Norms recovered from the moments differed from the expected post-clip norms by at most 2.36 × 10⁻⁷. |
| First AdamW update | The largest absolute error across the seven runs was 1.50 × 10⁻⁸ or less (1.4953 × 10⁻⁸). |
| Held-back loss | Standard: 10.913001 at update 0, 8.032474 at 3 and 5.424791 at 40, over 390 targets. Development: 5.561012 at 0 and 5.560510 at 3, over 518 targets. |
| Continuation a76c44e826de | All 41 states agreed with the control apart from run identity. Run 9e3f8ac63f55 stopped at its 1 GiB working-file limit and kept two states equal to the control's. |
| Faults | The six stages (deadline, resource, corrupt, publication, finish, forced) passed the committed runner's checks. The deadline stage counted down to its limit. |
| Supervision | The main workspace had 115 launches, all with supervisor receipts. One was the deliberate forced exit (−9) and 114 exited 0. The denial gate passed. |
| Resource samples | The peak child RSS in receipts was 2,489,729,024 bytes. The least available memory sampled with a child alive was 12,952,027,136 bytes. Samples cannot show every instant. |
| Earlier copy | The upgrade stage passed. The 7 December copy's listing was the same before and after. |
| Browser | The committed Chromium spec passed once with no retries in 46.4 seconds. |

The audit (`audit.sh`) passed all 15 checks. The run did not produce real memory
exhaustion or a power cut.

## Hub rows and prior jobs

`hub-run.py` ran once (stage `hub-guarded`) against the repository's local Hub HTTP
fixture. The lab built two datasets from Parquet, each with 18 rows for training and
two held back. GPT-2 refused the single split, which counts as one complete document.
Chromium showed the reason at 390 and 1280 px, with zero horizontal overflow, no console
errors and Prepare disabled.

A staged Hub job folder with a launch marker and no receipt made the guard refuse with
409 `chat_ownership_unresolved`. The API job failed with `work_refused`, and no new
GPT-2 launch was recorded. After a confirmed exit receipt was added to that folder,
preparation gave 2,078 training and 450 held-back targets. Run 4aa7613328ae reached
step 3. The folder states were staged. No Hub model child was killed.

## Chat export

`qwen.sh` ran once. The lab verified a disposable copy of the nine Qwen files. It read
them from `~/.modellab-owner-lab/models/qwen3-0.6b-c1899de289a04d12100db370d81485cdf75e47ca`
and did not change them. The reference reader was rebuilt from a clean clone of
llama.cpp at 1579b02545274244eb159d204218d8dfab37baf0. The real own-examples test
passed in 178.67 seconds.

The adapter trained for 12 updates. All three held-back rows had a lower reference
negative log likelihood with the adapter: 0.800 to 0.227, 0.627 to 0.268 and 1.519 to
0.367. Neither arm matched a reference literally. Merge parity held over 338 positions,
with a largest difference of 0.000290871 and no change to the top token. Each F16 GGUF
file was 1,198,182,240 bytes and passed 16 of 16 checks. The reference reader agreed
on prompt IDs, template and top tokens over 338 positions per file. The largest
absolute logit differences were 0.038929 for the base model and 0.036804 for the merged
model. The files' SHA-256 are 73dca7f5… (base) and 30df8488… (merged), the same as
on 22 December. The test did not import into Ollama.

## Chat tuning on MPS, the point of lab-dvy

The 21 December harness (`e2e.py`) was copied with three changes: new evidence and
scratch folders, the reference saves read from the 21 December evidence, and each
child's `stderr.log` and `stderr_discarded_bytes` recorded. It ran the app in process on
a fresh data folder with no port. It used the local bundle, then prepared, checked the
device (200 at the first try), started on MPS and stopped after update 6. It then
continued to 12 and ran the held-back comparison. It took 114.9 seconds, with a load of
2.52 before and 2.74 after.

- The saves at 0, 1, 4, 6, 8 and 12 equalled the 21 December reference bit for bit, and
  all 12 losses were equal. The tensor digests at 8 and 12 are 74285a3e… and f2810ac4…,
  the 3 December values.
- **Every case of both arms completed, `larch-citation` included.** On 21 December
  the base arm lost that case.
- The supervisor read 66,516 bytes of the base arm child's error output. It kept the
  first 65,536 bytes and counted 980 (`stderr_discarded_bytes`). The child exited 0 with
  its exit confirmed. Under the old code those 980 bytes would have ended it. The kept
  bytes hold 225 macOS MetalPerformanceShadersGraph "Error creating directory"
  warnings, the last cut off at the limit; the 980 counted bytes were not kept, so
  what they said is not known. *Corrected in review: this said the child wrote 66,516
  bytes and that the output is 224 warnings. The count is of bytes read, and the kept
  part alone holds 225.*
- The supervisor read 57,764 bytes from the tuned arm. The training children wrote 22,176 and 22,172 bytes,
  and the device probe wrote 292 bytes. All six children exited 0 with their exits
  confirmed.

CPU was not measured again, because CPU children wrote nothing to error output on
21 December.

## Hub lesson (hub_models)

A lab from this worktree on port 18491, with a disposable data folder in the evidence,
fetched CLIPSeg (`CIDAS/clipseg-rd64-refined` at 999e0328) and the example picture. It
did so through its own Download and Fetch routes, anonymously, with no Hugging Face
token in its environment. The download took 10.1 seconds and the picture 2.0 seconds.
All nine files matched the size and SHA-256 that `manifest.json` pins: 604,641,231 bytes
of model files and 173,131 bytes of picture, 604,814,362 in all. The weights' SHA-256
is d00ca85d6b859f9d07b7cfb8ef26fe9771cb275b34c9368f2ecf603139307f55.

There were 13 runs with the new bytes. `measurement.json` `remeasured` records them.

- All six finished runs of the example picture with its three phrases gave
  `maps.f32` with SHA-256 eca47a0f…, the web fixture's bytes.
- Finished runs took 5.4 to 13.0 seconds. The slowest was the first run after the lab
  started. Sampled peaks were 839,745,536 to 1,723,219,968 bytes, the second from a
  4,096 × 4,096 PNG with four phrases. Counted with the earlier runs, the record's rules
  give the same limits (60 s and 3.5 GiB).
- The EXIF orientation 6 JPEG was stored at 480 × 640 and reported at 640 × 480.
- A Stop at 1.1 s ended its child at once (−15, exit confirmed), and the next run
  finished with the example's maps. Two Stops were meant for the model call, in runs m8
  and s2, and neither was sent: the script waited for the page to show the stage `call`,
  but the page names that stage `running_model`, so both runs finished. A Stop during
  the model call was not measured again. *Corrected in review: this said one Stop did
  not land.*
- A 4,097 × 8 PNG gave 422 `hub_picture_too_large` and an 8 × 8 GIF gave 422
  `hub_picture_unreadable`, before any process started.
- The child's versions and classes equal the record's. No `child.py` process was left
  after any run.

The Reproduce commands and the sandbox's refusal log were not measured again.

## Incidents

- The first version of the Hub script checked whether ports 8321 and 8399 were in use by
  opening one TCP connection to each on loopback, at 15:27:51 UTC. It sent no data. Later
  versions use `lsof` only. Nothing else touched either port, and the owner's `data/`
  was not touched.
- The GPT-2 one-update trial began at 15:28:00, while the Hub download (15:27:51 to
  15:28:06) was finishing. The trial's start gate read a load of 7.06.

## Evidence and reproduction

The evidence is in the git-ignored `.evidence/` folder of worktree
`agent-ab2bf756033a32531`:

| Folder | Files in `MEASUREMENTS.sha256` | SHA-256 of that file |
|---|---|---|
| `gpt2-acceptance-2026-12-25` | 24,978 | 87dddad68ac45593862a851d452774d72fa93296b0e738e879bb57d18bd59b17 |
| `chat-mps-comparison-2026-12-25` | 27 | 3b715bbe882880c8492d5be41fa2512b442e097d0b31a7d4c8f1e520533c7af6 |
| `hub-models-2026-12-25` | 69 | a20fcbc7f5554f3f62e4fc1d6a482fa71049b9955b0863af1ff000088221a872 |

`gpt2-acceptance-2026-12-25/workspaces.txt` maps each temporary workspace to its copy.
The downloaded CLIPSeg files are kept in `hub-models-2026-12-25/data/hub-models/`. A
review can reuse them without another download.

To reproduce, use fresh evidence folders and the scripts kept in them, at the commit in
`commit.txt`, with a clean tree. For GPT-2, run `preflight.sh`, build the web app,
then run `sequence.sh`, `audit.sh`, the `hub-guarded` stage
(`stage.sh hub-guarded $PY scripts/hub-run.py $R $DEV`), `archive.sh`,
`archive-hub.sh` and `qwen.sh`. For MPS, run
`PYTHONPATH=server server/.venv/bin/python <folder>/harness/e2e.py mps` from the
worktree root. For the Hub lesson, run `measure.py <worktree> <folder> download`, then
`runs`, then `stops`, followed by `hub_record.py`.
