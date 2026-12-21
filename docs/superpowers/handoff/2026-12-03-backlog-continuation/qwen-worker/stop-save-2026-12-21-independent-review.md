# Saving on Stop: independent numerical review, 21 December 2026

Reviewer: a second agent that did not take the measurement. Subject: the measurement in
`stop-save-2026-12-21-report.md` (same folder), the kept raw evidence
`.evidence/chat-tuning-stop-save-2026-12-21/` in the measuring worktree, and the
`stop_restarts` entries of `runtime/chat_tuning/numerical-history.json`.

**Verdict: accepted.** Every number recomputed from the kept files with the reviewer's own
code agrees with the measurement and with the history. No disagreement was found. The
reviewer did not run the Qwen model; everything below is recomputed from kept files.

## What was recomputed, and with what code

The reviewer's scripts were written from scratch (not copied from the measuring harness or
from `comparison.json`) and are kept, with their outputs, in the git-ignored folder
`.evidence/chat-tuning-stop-save-2026-12-21-review/` beside the evidence:

| Script | SHA-256 | What it does |
|---|---|---|
| `recompute.py` | `a1a164765d0447d86c3e9d2c2a2707d1925c6c6276488563f3e445d877797b91` | loads every save with `safetensors` (numpy), compares every tensor's dtype, shape and bytes with the reference save at the same step, computes the tensor digest, checks receipts, restores and update replies |
| `torchcheck.py` | `d9f9c8a9fab0076511db2064d876a81f6dbb97bc09cd5b3a66fdead681c37cc8` | the same digests through `chat_tuning.maths.tensor_digest` on `safetensors.torch` tensors, against the 3 December history read from git |
| `histcheck.py` | `001b81c0e641ff064b26a6e2caf09f915a7c636b5df7d72e6fd8642a03643dd3` | every digest, count, flag and origin in the history against the recomputation |
| `adamw.py` | `b65265e2c886244abaf0f3898f9f8f56aac1fd6ffbf745b31f70f3c476470977` | one AdamW update by hand in float32 numpy |
| `adamw_negative_wd0.py` | `8d964d2d9419b2117dddb731ff0da202adc70518f71895864f4fc685e696e803` | the same with weight decay 0, to show the check can fail |

Interpreter: the examples runtime (Python 3.13.5, numpy 2.5.5, safetensors 0.8.0, torch
2.15.0 only for `torchcheck.py`).

## 1. Manifest and harness

- `shasum -a 256 -c MANIFEST.sha256`: all 226 files OK; no file in the folder is missing
  from the manifest. The manifest's own SHA-256 is `e38eb125…403bc`, as the history's
  `origins` and the report say.
- The harness drives the child through `chat_process.NativeWorker` with no environment,
  thread or profile of its own (those are set by `NativeWorker` and the child), recomputes
  the preparation revision exactly as `chat_run.drive` does, and hands the restore file in
  as a `CompletedFile` captured from the reference folder, as the lab does. It does not
  run the device check or live admission before training; those gate the queue and do not
  enter the arithmetic.
- Separate processes: 24 training children (reference, control and nine restarts per
  device), each with its own job folder name, its own Seatbelt profile file, its own
  supervisor receipt (exit 0, exit confirmed, source `b5306db3…`, no stop reason) and its
  own wall time and memory samples. The receipts carry no process id; job names and
  profile digests are all distinct. Each receipt's checkpoint observations list exactly the
  steps that run was asked to save.
- No file was compared with itself: every save after step 0 differs from the reference
  file as a whole file (its manifest holds that run's timings) while every tensor is equal.
  Step 0 files are identical as whole files across runs, as expected: a step-0 save has no
  update evidence and therefore no timings.
- What the harness normalises: it drops keys ending `_seconds`, `mps_observation` and
  `resources` before comparing update replies and manifests. The reviewer dropped only
  `_seconds` keys and `mps_observation` (the update replies and manifests hold no
  `resources`), and compared losses and target probabilities separately with no
  normalisation. Same result.
- No case was skipped: the only failure in the logs is the first CPU control attempt,
  refused before a child started (`insufficient parent available memory`); the retry ran
  and is the one kept.
- One weakness, harmless here: in `e2e.py` the end-to-end comparison passes the
  reference's own update replies as the run's replies, so its `updates_identical` is true
  by construction. The end-to-end losses were checked separately from `metrics.jsonl`, and
  the reviewer also compared every end-to-end save's manifest evidence (loss, every target
  probability, gradient norm) with the reference's: equal.

## 2. Bit-for-bit comparison, recomputed

Tensors in every save: 112 LoRA adapter tensors (`adapter.…lora_A/B…`, q and v projections
of 28 layers), and for steps 1 to 12 the AdamW state of each (112 `adam.exp_avg`, 112
`adam.exp_avg_sq`, 112 scalar `adam.step` equal to the step), plus the random state
(`rng.cpu`; on MPS also `rng.mps`). So 449 tensors on CPU and 450 on MPS, and 113 and 114
at step 0, which has no AdamW state.

Reference tensor digests (first 8 hex digits; tensor count):

| Step | CPU | MPS |
|---|---|---|
| 0 | `d14f4872` (113) | `1380930c` (114) |
| 1 | `6dc31b33` (449) | `1f837b5d` (450) |
| 2 | `ee6d3912` | `78e10d93` |
| 3 | `3f74f6c2` | `4d0a8905` |
| 4 | `7520948d` | `1b232171` |
| 5 | `d02cadbd` | `006b9ebb` |
| 6 | `dd27d64e` | `0773317c` |
| 7 | `3156e959` | `787eed3e` |
| 8 | `caea7e38` | `74285a3e` |
| 9 | `8e0c3dc8` | `078fb196` |
| 10 | `36322e07` | `fbece30e` |
| 11 | `efa2e31f` | `864be3e1` |
| 12 | `08cefc38` | `f2810ac4` |

Every other run, against the reference at the same step:

| Run | Saves | CPU | MPS |
|---|---|---|---|
| control (schedule only) | 0 1 4 8 12 | all tensors equal | all tensors equal |
| restart from 4 | 8 12 | equal; restored `7c80b081…` | equal; restored `1a228f7e…` |
| restart from 2 | 4 8 12 | equal; restored `206f1590…` | equal; restored `a93ccd6d…` |
| restart from 3 | 4 8 12 | equal; restored `d19763c4…` | equal; restored `9e693e8f…` |
| restart from 5 | 8 12 | equal; restored `c9348e23…` | equal; restored `65197636…` |
| restart from 6 | 8 12 | equal; restored `9fb6cb7d…` | equal; restored `464934c6…` |
| restart from 7 | 8 12 | equal; restored `81badb4c…` | equal; restored `1c44e079…` |
| restart from 9 | 12 | equal; restored `8b35b617…` | equal; restored `27e6ddcc…` |
| restart from 10 | 12 | equal; restored `18769cd5…` | equal; restored `3b31570c…` |
| restart from 11 | 12 | equal; restored `55be5b57…` | equal; restored `ab33142b…` |
| end to end, Stop at 6 | 0 1 4 6 8 12 | equal | equal |

"Restored" is the SHA-256 of the reference file the restart read. For every restart it is
equal in three places: the reference file's own digest, the harness's `restore_sha256`,
and the child's restore reply, whose manifest step is the restored step. Every restart's
update replies (loss, every target probability, gradient norm before clipping, positions
digest, token counts, example) equal the reference's at every later step, exactly.

**The 3 December digests are reproduced.** `git show main:runtime/chat_tuning/numerical-history.json`
gives CPU `caea7e385a3b…01704cc` (8) and `08cefc38f91d…66d5ff5` (12), MPS
`74285a3ea9dc…8230a17` (8) and `f2810ac4e34b…1ae640` (12). The reference, control and every
restart reach these at 8 and 12. The definition was fixed independently of the history:
`maths.tensor_digest` (names sorted; canonical JSON `[name, shape, "torch.<dtype>"]`; then
the tensor's raw bytes, scalars flattened), run on `safetensors.torch` tensors, gives the
same digests as the reviewer's numpy implementation on every file tried. A second,
independent link to 3 December: the adapter-only digest of the step-12 save equals the
`adapter_digest` recorded in `fix1-parity-summary.json` (CPU `6f6b399b…`, MPS
`087e905e…`), and every child's close reply. The reference losses at steps 1, 4, 8 and 12
equal `fix1-measurement-summary.json` exactly on both devices.

(A note for anyone repeating this: `numpy.ascontiguousarray` turns a 0-dimensional array
into shape `(1,)`. Used on the scalar `adam.step` tensors it changes the digest. The
reviewer's first pass did this and disagreed at every step with AdamW state; the fix is
not to promote scalars.)

## 3. One AdamW update by hand

From the CPU reference saves at 6 and 7, in float32 with numpy only, following
`torch/optim/adam.py` `_single_tensor_adam` (torch 2.15, decoupled weight decay, not
capturable) and the recipe in `runtime/chat_tuning/policy.json`: learning rate 2e-4
constant (`scheduler` is null), betas (0.9, 0.999), eps 1e-8, weight decay 0.01, clip norm
1.0, `foreach` and `fused` false.

- Gradient implied by the first moment, g = (m7 − 0.9·m6)/0.1: its global norm over all 112
  tensors is 0.99999994, as clipping to 1.0 predicts (gradient norm before clipping in the
  step-7 reply 9.8755; clipped norm 0.99999990).
- The second moment it implies, 0.999·v6 + 0.001·g², matches the saved v7 to a relative
  error of at most 3.3e-7 (about three float32 units in the last place, from recovering g
  from rounded moments).
- Weights: p7 = p6·(1 − lr·wd), then p7 + (−lr/(1 − 0.9^7))·m7 / (√v7 / √(1 − 0.999^7) + eps).
  **All 1,146,880 adapter elements equal the saved step-7 weights bit for bit (largest
  absolute difference 0, 0 units in the last place).** The same formula in float64 differs
  by at most 3.0e-9, which is float32 rounding.
- The same exact reproduction holds for 0→1, 3→4 and 11→12 on CPU and for 6→7 on MPS.
- Negative control: with weight decay 0 only 1,271 of 1,146,880 elements match (largest
  difference 6.7e-8). The check can fail.

So the saves hold the optimiser's real state: the saved moments and step reproduce the next
saved weights exactly under the recipe's AdamW.

## 4. The run through the app (end to end)

From the kept files, on each device: the run stopped with status `stopped` at step 6 with
saves at 0, 1, 4 and 6. `metrics.jsonl` shows `run.step` 6, then `run.checkpoint` 6,
then `run.step` 7 after Continue; the step-6 event's `checkpoint_revision` equals the
SHA-256 of the kept step-6 file (CPU `bc33e6c9…`, MPS `e62b3dd9…`). Step 6 is not on the
schedule, so it is a save made at Stop (the screen labels such a save from that fact; no
browser was used here). The first child's receipt observed saves 0, 1, 4, 6; the second
child's 8 and 12; both exited 0. `chat_run.drive` makes the second child restore the
latest save with the file's SHA-256 and refuses any other reply, and the second job holds
one restore copy the size of the step-6 file. Its saves at 8 and 12 equal the reference bit
for bit, and the run's 12 losses equal the reference's exactly.

**The interim history.** During the two end-to-end runs the device check verified an
interim history (`a9a09575…`, never committed) with a matching uncommitted
`HISTORY_SHA256`. This does not undermine the measurement: the device check gates the
queue only (`training_performed` false, no model opened), and the training children's
source identity (`b5306db3…`, in every receipt) is the committed one. It does mean the
lab has not yet been seen to admit a run with the final committed history and probe code.
Nothing numerical needs re-running. A device check on each device with the final pair
(seconds, no model opened) should be seen once when the owner's lab is next redeployed.

## 5. The history and the report against the files

Every digest, count and flag in `stop_restarts`, `checkpoints` and `supervisors` for both
devices equals the recomputation (`histcheck.py`: no mismatch). `source_revision` is the
digest of `runtime/chat_tuning/source-hashes.json` (`b5306db3…`); recipe, runtime, asset,
guard and platform fields are unchanged from 3 December; `origins` keeps the three
3 December entries and adds the report and the manifest with their correct digests. The
history is 26 KB, under the verifier's 32 KiB bound.

This review changed two fields of the history: `independent_review` now names this file,
and `scope` now says plainly what was not measured (another Mac, another macOS, Python or
library version, other load, inference). The measured entries are unchanged.

Report checked: wall times, load figures, digests, counts, losses and the 24-file
cross-check count are right. Two small inaccuracies, not corrected because the history
cites the report by digest: "Each child exited 0" is true of the 24 training children and
the end-to-end training children, not of the MPS comparison's base arm (exit −9, see 7);
"115.5 MB there on each device" is 115.5 MB on CPU and 115.7 MB on MPS. No user name, host
name, home path or IP address appears in the history, the report or this file.

## 6. The added checks in `verified_numerical_history`

The 14 added lines were correct for what they checked: a missing stop step, a false
flag, a missing later save, a digest not matching the reference, a wrong tensor count, a
missing reference step, an extra restart, or one device's evidence swapped or copied to the
other is refused. They were not sufficient: the history's `end_to_end` entry was never
read (a history saying the run through the app differed passed), unknown fields passed
(a claim nothing checks), a duplicated reference entry passed, and a save flag of `1`
passed as true. The reviewer added failing tests for each, then changed the check
(test first): the stop evidence must have exactly the known fields, 13 reference saves,
an `end_to_end` that is bitwise equal, stopped at a step Stop can save and saved on the
schedule plus that step, and save flags that are the boolean `true`. 15 new tests; all
device-probe tests pass.

## 7. The stderr bound on MPS

Not new with this change, and not caused by it. The MPS comparison's base arm was reaped at
the same 64 KiB stderr bound on 3 December (`qwen-evaluation/report.md`,
`qwen-evaluation/fix1-review.md`: "MPS base was reaped at the unchanged stderr bound (exit
-9)"), and `docs/chat-model-fine-tuning.md` already says the measured MPS base arm reached
the bound. The bound (`chat_process.py`, `len(self.stderr)>65536`) dates from the worker of
3 December. The 3 December report also found the writes go to the system per-user temporary
folder (`…/T/com.apple.MetalPerformanceShadersGraph/`) whatever `TMPDIR` or
`CFFIXED_USER_HOME` say.

Training: CPU children write nothing to stderr. MPS training children write one
two-line "Error creating directory … com.apple.MetalPerformanceShadersGraph" message each
time a graph is built; the count follows the number of updates (17 for one update, 100 for
twelve) and not the number of saves (the reference saving at every step and the control
saving five times both wrote 100). The largest is 29,179 bytes, 45 % of the bound, and a
lesson run's child does at most 12 updates, so training has about 36 KiB of headroom on
this Mac and macOS version. If a training child did reach the bound, the supervisor would
end it and the run would fail; saves already published stay whole (each is published
complete or not at all), and the updates since the last published save would be lost.

Comparison: generation builds many more graphs. On 21 December the MPS base arm passed the
bound and lost its last case, and the tuned arm finished close to it (the report gives
57 KiB; the arm's stderr file was not kept, and the job sizes agree to within a few KiB).
**So today the MPS held-back comparison is unreliable: it is expected to be incomplete,
and the tuned arm could also fail.** CPU is not affected.

Smallest correct fix: in `NativeWorker`, keep reading stderr past the bound but keep only
the first 64 KiB and count the bytes dropped (in the receipt), instead of ending the child.
That is a change to `server/modellab/tuning/chat_process.py`, which is in the
`chat_tuning_device` and `chat_tuning_evaluator` locks; it would need the owner's approval,
a fresh MPS comparison measurement and its review. Allowing writes to the system temporary
folder would widen the sandbox and is not recommended. Not fixed here.
