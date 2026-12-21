# Saving on Stop: measured acceptance, 21 December 2026

Status: measured on the owner's Mac; **not yet independently reviewed**. The owner
approved saving on Stop in chat tuning on 21 December 2026 (beads lab-0ha item 2), with a
fresh acceptance afterwards. This file is the measurement. `runtime/chat_tuning/numerical-history.json`
cites it by SHA-256 in `origins`; its `independent_review` is empty until a second agent
recomputes the results below from the kept files.

## What changed and what was measured

The fixed child (`examples/standard_tools/chat_tuning/worker.py`) may now save a completed
update at a step the recipe's schedule (0, 1, 4, 8, 12) skips, when the lab sends
`save {"stop": true}` after a Stop. The recipe, its revision
(`6af2f4c8…`), the maths and the checkpoint writer are unchanged.

- `chat_tuning` lock: `63b4b7c3…` to `b5306db374c04f0a83858bbf4618f57fa82e22a5f646764e8a63f8aa80d1d1cc` (worker.py).
- `chat_tuning_evaluator` lock: `e513fcba…` to `81c4500ed9dd11027b2c1538dac79284f53f145b31ac1e8ddaae77b5b3008b54` (chat_lesson_contract.py).

One Apple M2 Max, macOS 15.6.1, Python 3.13.5, torch 2.15.0, transformers 4.57.6, peft
0.18.1, safetensors 0.8.0, tokenizers 0.22.2, the Qwen3-0.6B bundle
`c1899de2…` (asset revision `78c18f27…`, only read). CPU and MPS were measured separately;
nothing is claimed across devices, for another machine or version, or for inference.

## How

A harness outside the repository drove the real child through
`chat_process.NativeWorker` exactly as the lab does (its Seatbelt profile, environment and
thread settings; the lab's shared model slot), after `chat_assets.verify_local_bundle`
copied the bundle into a scratch data folder. For each device:

- **Reference**: one child, 12 updates, a save after every step (`{}` at 0, 1, 4, 8, 12;
  `{"stop": true}` at 2, 3, 5, 6, 7, 9, 10, 11).
- **Control**: a separate child saving only on the schedule.
- **Restarts**: a fresh child restoring the reference's save at 4 and at each of 2, 3, 5,
  6, 7, 9, 10 and 11, trained on to 12, saving at every later scheduled step.
- **End to end**: the app in process on a fresh data folder (no port): use the local
  bundle, prepare, device check, start; the lab's own `TrainingWorker.stop` was called the
  moment `chat_run.drive` reported update 6, then `POST /api/runs/<id>/continue` to 12 and
  the held-back comparison.

Every tensor of every save (adapter, AdamW `exp_avg`, `exp_avg_sq` and `step`, the random
states) was compared byte for byte with the reference's save at the same step, and every
update reply (loss, target probabilities and positions, the step-1 capture; timings
removed) and the evidence written into each save's manifest were compared exactly. No
tolerance. `tensors_sha256` is the 3 December definition (`maths.tensor_digest`: names in
sorted order, canonical JSON `[name, shape, dtype]` then the raw bytes); the harness's own
implementation was checked against `maths.tensor_digest` on 24 files.

## Results

Every comparison is equal bit for bit, on both devices. Each child exited 0 with its exit
confirmed. Times are the child's whole life (copy of the model, load, work, close); load is
the one-minute average before and after. Another project's agents shared the Mac: the CPU
restart from 6 includes a 30-second wait for the lab's 8 GiB available-memory threshold.

| Device | Run | Saves compared | Result | Wall s | Load |
|---|---|---|---|---|---|
| CPU | reference | (0 to 12) | reference | 15.7 | 14.46 / 11.91 |
| CPU | control | 0 1 4 8 12 | equal | 13.6 | 7.88 / 6.86 |
| CPU | restart from 4 | 8 12 | equal | 11.1 | 6.86 / 6.49 |
| CPU | restart from 2 | 4 8 12 | equal | 12.5 | 6.49 / 6.12 |
| CPU | restart from 3 | 4 8 12 | equal | 12.1 | 6.12 / 5.71 |
| CPU | restart from 5 | 8 12 | equal | 11.3 | 5.71 / 5.29 |
| CPU | restart from 6 | 8 12 | equal | 40.9 | 5.29 / 4.66 |
| CPU | restart from 7 | 8 12 | equal | 9.7 | 4.66 / 4.49 |
| CPU | restart from 9 | 12 | equal | 8.7 | 4.49 / 4.72 |
| CPU | restart from 10 | 12 | equal | 8.2 | 4.72 / 4.69 |
| CPU | restart from 11 | 12 | equal | 8.8 | 4.69 / 4.56 |
| CPU | end to end, Stop at 6 | 0 1 4 6 8 12 | equal | 124.0 | 3.48 / 3.62 |
| MPS | reference | (0 to 12) | reference | 15.9 | 4.56 / 5.59 |
| MPS | control | 0 1 4 8 12 | equal | 14.2 | 5.59 / 5.18 |
| MPS | restart from 4 | 8 12 | equal | 14.3 | 5.18 / 5.30 |
| MPS | restart from 2 | 4 8 12 | equal | 14.0 | 5.30 / 4.94 |
| MPS | restart from 3 | 4 8 12 | equal | 13.4 | 4.94 / 5.66 |
| MPS | restart from 5 | 8 12 | equal | 13.2 | 5.66 / 5.17 |
| MPS | restart from 6 | 8 12 | equal | 12.4 | 5.17 / 4.45 |
| MPS | restart from 7 | 8 12 | equal | 11.7 | 4.45 / 4.23 |
| MPS | restart from 9 | 12 | equal | 11.0 | 4.23 / 4.11 |
| MPS | restart from 10 | 12 | equal | 10.8 | 4.11 / 3.96 |
| MPS | restart from 11 | 12 | equal | 11.3 | 3.96 / 4.19 |
| MPS | end to end, Stop at 6 | 0 1 4 6 8 12 | equal | 199.0 | 3.73 / 3.29 |

The end-to-end times include preparation, the device check and the held-back comparison.

Tensor digests of the saves every run reached:

| Step | CPU (449 tensors; 113 at step 0) | MPS (450; 114 at step 0) |
|---|---|---|
| 0 | `d14f4872…` | `1380930c…` |
| 4 | `7520948d…` | `1b232171…` |
| 6 (saved at Stop) | `dd27d64e…` | `0773317c…` |
| 8 | `caea7e385a3b7a0fceeeeb92be5efa555baab82d29f4a03d5f2001cba01704cc` | `74285a3ea9dcb53ceb5f886ca965e10b5ff2d40dfdb28571f55508c7d8230a17` |
| 12 | `08cefc38f91d989ea047a346c511938dc153fc55796411aafe8c54ea466d5ff5` | `f2810ac4e34bbf74cbd9e4e37a03dd6129ed45d952690cd4039efa5f0d1ae640` |

**The 3 December digests are reproduced** at steps 8 and 12 on both devices. The tensor
digest covers tensors only; the manifest (which names `worker_revision`, the
`chat_tuning` identity, and holds timings) is outside it, so the whole-file digests differ
from 3 December's, as they differ between any two runs. The CPU and MPS losses at steps 1,
4, 8 and 12 equal `fix1-measurement-summary.json`'s exactly (CPU 0.8829687237739563,
1.704092025756836, 1.1184816360473633, 0.6636475920677185).

The losses and every target probability of each restarted run equal the reference's at
every later step; the end-to-end run's 12 losses (from its metrics) equal them too. Saving
at every step did not change training: the control's five saves, its 12 update replies and
its step-1 capture equal the reference's.

## Observations outside this change

- On MPS, the held-back comparison's base arm stopped at its last case (`larch-citation`,
  "The guarded arm ended before this reply completed"): the evaluator child's standard
  error reached the 64 KiB bound (`native stderr bound`) with macOS
  MetalPerformanceShadersGraph warnings that it may not write its cache folder inside the
  fence; the tuned arm wrote 57 KiB. The comparison was published with that one case
  unavailable. The training child writes about 22 to 29 KiB of the same warnings per run.
  CPU was not affected.
- Each lesson run leaves its saves a second time in
  `data/chat-tuning-jobs/worker-*/output/` (and a `restore.safetensors` in the child that
  continued, and in each comparison arm). One run stopped at 6 and continued left 115.5 MB
  there on each device (73.9 MB of saves, three 13.8 MB restore copies). Settings, Reset
  clears the folder; nothing else does.
- Learn or look up's Qwen arms (`/api/learn-lookup`, `qwen.runnable`) were runnable in both
  end-to-end labs once the history verified.

## Kept evidence

`.evidence/chat-tuning-stop-save-2026-12-21/` in the measuring worktree (git-ignored;
checkpoints are never committed): per device and run the saves, `replies.json`,
`run.json`, `supervisor.json`, `profile.sb`, `stderr.log`; `comparison.json` per device;
the end-to-end saves, metrics and every job's supervisor receipt; the harness;
`environment.txt`; logs. `MANIFEST.sha256` lists 226 files; its SHA-256 is
`e38eb12541b7960f1c5801de64ad5e3163b6abe5a69ef0f59ace97f5740403bc`.

During the end-to-end runs the device check verified an interim history with the same
measured entries and no `end_to_end` or `origins` additions; the committed history adds
those and is the one the code pins.

## What the independent review should recompute

From the kept files, without trusting `comparison.json`: the tensor digest and byte
equality of every save against the reference at the same step; that the control equals the
reference at 0, 1, 4, 8, 12; the update replies of each restart against the reference;
each restart's `restore_sha256` against the reference's save; the supervisor receipts
(exit 0, confirmed, source `b5306db3…`); and that the history's entries equal those files.
