# Measuring real weight updates on Apple's graphics processor (MPS)

Ticket `lab-7va`, design only. Written on 29 December 2026 in a worktree made from `main` at
`3a0285b4`. The plan that carries it out is
`docs/superpowers/plans/2026-12-29-weight-update-measurement-on-mps.md`.

## Intent

The optional measurement **Measure weight updates** (`measure_weight_updates`, off by
default) records, for every update of a native GPT run, the L2 distance between the
weights just before and just after the real AdamW step. Today it runs on the CPU only and
refuses any other device. The owner decided on 29 December 2026 to build it for this Mac:
the CPU (unchanged) and Apple's graphics processor through PyTorch's MPS device. The CUDA
half cannot be checked here; it is listed in ticket `lab-7eh` (item 8), and this design
refuses CUDA explicitly, in words that say why, with no code path that claims to work there.

The question a learner asks: *"When my model trained on the Mac's graphics processor, how
far did its weights actually move in each update, and how far can I trust that number?"*

Afterwards the person can turn the measurement on for an MPS run, read the movement chart
and the raw rows on the Microscope's training measurements view, say which device and
which number format (precision) produced each reading, state how close it is to an exact
64-bit calculation and why, and see what the measurement itself cost (its own time, the
waits it adds, its memory).

Nothing new is claimed about training. The metric's definition does not change.

## What the lab already has (audit, read at `3a0285b4`)

| What | Where | What this design does with it |
| --- | --- | --- |
| The measurement: one FP32 "before" buffer on the CPU, a 8,192-value FP64 scratch, chunked subtract, square and sum in FP64 | `server/modellab/training/weight_updates.py` (`WeightUpdateMeasurement`, `weight_update_budget`, `UPDATE_BUFFER_LIMIT` 64 MiB, `SCRATCH_BYTES`) | Keeps the CPU path as it is, number for number; adds an MPS path in the same module |
| Update ordering: clip, set learning rate, `before_update`, `optimiser.step()`, `after_update` | `server/modellab/training/loop.py` `update_weights`, `training_step`, `train_gpt` (rows `weight_update_norm`, `weight_update_measure_s`, `weight_update_unavailable: "non_finite"`) | Keeps the ordering; adds an exclusive timing phase and two optional fields |
| Admission for new, queued and continued launches | `server/modellab/training/worker.py` `_training_device` calls `weight_update_budget(parameters, device)` | **Source-locked** (`runtime/gpt2_product/source-hashes.json`). Not edited: the design changes only what `weight_update_budget` accepts, so the locked call site stays as it is |
| The estimate on Train | `server/modellab/kinds/routes.py` (`weight_update_budget` → `gpt_memory(..., weight_update_measurement=...)`), `server/modellab/kinds/memory.py` | Adds the MPS figures (payload, host scratch, allocator allowance) |
| The training-peak estimate the fleet check and Train's peak share | `server/modellab/fleet/run_limits.py` `training_peak` (adds `4 * parameters + SCRATCH_BYTES`), `kinds/memory.py` `gpt_training_peak` (`PEAK_MARGIN` 5/4, `WORKING_SPACE_*`, `MPS_BLOCK_BYTES` 1 GiB) | Replaces the hand-written extra with the budget's own figures; adds the allocator allowance outside the margin |
| The tool that fitted that estimate in fresh processes | `server/tests/training_peak_memory.py` (`_footprint`, `mps_driver_peak`) | Gains a `measure_weight_updates` input so the estimate can be re-checked with the measurement on |
| Phase timing that waits for the device at each mark | `server/modellab/training/timing.py` (`PHASES`, `PhaseTiming.measure`, `synchronise`) | Gains one phase, `weight_measurement`, made exclusive of the phase it sits inside |
| MPS memory counters | `server/modellab/hardware.py` `_mps_gpu` (`current_allocated_memory`, `driver_allocated_memory`, `recommended_max_memory`) | Reused for the profile; the run's Hardware panel already shows the buffer inside "allocated" |
| Synchronised MPS timing in the inference lesson | `server/modellab/inference/cache_lab.py` (`torch.mps.synchronize` around each timed section; first-call warm-up kept and marked) | The same rule: nothing is timed as finished without a wait |
| MPS checked for real in retention | `server/tests/test_retention_check.py` (`needs_mps`) | The pattern for tests that run on MPS and skip elsewhere |
| Skips with a stated reason | `server/tests/prerequisites.py` `needs_mps` | Reused for every MPS test |
| The Microscope view | `web/src/features/microscope/metrics/TrainingMeasurementsPanel.tsx` (`WeightMovement`, `NumericRows`, the "Learning controls and movement" list) | Names the device and precision; empty-state text no longer says "CPU" only |
| Train's control help | `web/src/content/controls/train.ts` `train.gpt.measure_weight_updates` (and the generated `registry/train.json`) | Range and cost text rewritten for CPU and MPS |
| Memory bar on Train | `web/src/features/train/MemoryEstimate.tsx` | Shows the allocator allowance as its own labelled part |
| Where time goes | `web/src/features/runs/WhereTimeGoes.tsx`, `phaseTimings.ts` ("The optimiser phase includes the optional weight measurement.") | A new phase row; the old note kept for rows recorded before the change |
| The guide | `docs/read-training-measurements.md` ("Learning controls and actual weight movement", a mermaid flow) | One section on MPS: precision, waits, memory |
| Glossary | `docs/glossary.md` "Weight movement", "FP32 (float32)", "MPS", "Unified memory", "Norm" | Four new entries (below) |
| Earlier briefs | `docs/superpowers/handoff/2026-11-30-embedding-lab/microscope-metrics-brief.md` (section "True update magnitude"), `microscope-metrics-contract.md` (B), `microscope-metrics-report.md`, `microscope-metrics-source-audit.md` | The definition and constraints are kept word for word; the CPU profile (0.553 ms median measurement at 104,192 parameters, one thread) stays the CPU figure |

What it lacks: any path for a model on MPS, a way to accumulate without FP64, a stated
error bound, a measured memory overhead on MPS, waits that keep the measurement's time
apart from the optimiser's, and a refusal for CUDA that says it is unchecked rather than
"needs the CPU".

`docs/CURRENT-STATE.md` today: "GPU busy and temperature are never measured on a Mac";
MPS memory is read from `torch.mps` counters; real MPS runs were checked for retention on
28 December; the inference lesson measured MPS timings, with the quiet-machine runs still
owed (`lab-7eh` item 2). Nothing in it says weight movement is measured on MPS, and it must
not until phase 4 of this design records real evidence.

## The definition (unchanged from the CPU)

For one completed native AdamW update, over every unique parameter the optimiser owns
(each `Parameter` object once, so the tied input/output embedding counts once; biases,
layer-norm parameters and parameters with no gradient included):

    N = sqrt( sum over every scalar i of (after_i - before_i)^2 )

read immediately before and after the real `optimiser.step()`, after clipping and the
learning-rate assignment. It includes AdamW's adaptive step and weight decay. A zero
update is recorded as 0. If the calculation is not finite, the value is left out and the
row says `weight_update_unavailable: "non_finite"`. No gradients or optimiser state enter
it. A run that turns it on is refused before training when the layout is not the
validated dense, contiguous FP32 one, or two different parameters share storage.

What changes on MPS is only *how* `N` is computed and how precisely; the page says both.

`N` is the displacement of the *stored* FP32 weights, not the step AdamW meant to take.
When a weight's intended change is smaller than half the FP32 spacing at that weight
(about `|w| × 6 × 10⁻⁸`), the stored weight does not change and its share of `N` is
exactly 0: that is the truth about the weights the model will use, and the guide says so
in those words. The one place the MPS reading can differ from the stored truth by more
than rounding is a change below about 10⁻¹⁹ (its square is below FP32's smallest normal
number and the graphics processor counts it as 0): that is the absolute term `τ` in the
bound below. (Design review, 29 December 2026.)

## Approaches considered

**Where the "before" copy lives.**

1. *Scheduled transfer to the CPU* (copy the weights to a CPU buffer before the step, copy
   them again after, compute in FP64 on the CPU as today). Measured on this Mac
   (prototype `ToHost`, below): 9.3, 18.0, 37.5 and 44.5 ms of measurement per update at
   0.12, 0.84, 6.1 and 10.8 million parameters, 11 to 20 times the device-resident cost,
   and it is two whole-model device-to-CPU copies every update, which the ticket forbids.
   An asynchronous version (non-blocking copies into pinned memory) was not measured and
   would still move the whole model twice. **Rejected.**
2. *A device-resident buffer, compared on the device* (chosen). The before values stay on
   MPS; after the step the device subtracts, squares and sums in groups; only one FP32
   number per group (a 4 KiB group of values gives 4 bytes) crosses to the CPU, where the
   groups are added in FP64. Measured: 0.83, 0.90, 1.6 and 2.2 ms per update at the same
   four sizes.

**How the buffer is allocated.** One buffer of the whole size against segments of at
most 8 MiB. PyTorch 2.15's MPS allocator (`ATen/mps/MPSAllocator.h` in the installed
wheel: `kMinLargeAlloc` 10 MiB, `kLargeHeap` 32 MiB, `kXLargeHeap` 1 GiB) puts an
allocation of 10 MiB or more into a 1 GiB heap. Measured in fresh processes: at 6.1
million parameters one 24.4 MB buffer raised the MPS driver's memory by 704,643,072 bytes
(a new 1 GiB heap), while three segments raised it by 33,554,432 bytes (one 32 MiB heap).
**Segments of 2^21 values (8 MiB) chosen**: the overhead becomes whole 32 MiB heaps, at
most one per segment, instead of up to a gigabyte.

**Timing on the device.** Explicit `torch.mps.synchronize()` waits against MPS events
(`torch.mps.Event(enable_timing=True)`, which would time the device's work without making
the CPU wait). Events were not tried on this Mac and would report device time, not the
wall time the run loses. **Explicit waits chosen**; events are left out.

## Decisions, with reasons

Each is taken on the owner's behalf; the owner may overrule any of them.

1. **MPS uses a device-resident before buffer in segments of 2^21 FP32 values (8 MiB),
   padded with zeros to a whole number of groups of 1,024 values.** Reason: measured 11 to
   20 times cheaper than moving the weights to the CPU, no whole-model copy, and the
   allocator overhead bounded to 32 MiB heaps (above).
2. **Arithmetic in place, in the before buffer.** After the step each piece of the buffer
   is overwritten with `before - after`, squared in place, and each segment, viewed as
   rows of 1,024, is summed along its rows into one FP32 partial per group
   (`torch.sum(segment.view(rows, 1024), dim=1, out=partials[...])`). Reason: no second
   whole-size array; the buffer is refilled before every update anyway. Measured: live
   MPS memory rose by the payload only (payload 24,434,508 bytes; `current_allocated`
   +24,647,680 one-buffer, +25,040,896 segmented: allocation rounding, under 3%).
3. **Group size 1,024.** Reason: it fixes the error bound (below) at 3.06 × 10⁻⁵ of the
   value, against 1.22 × 10⁻⁴ for 4,096; at the 64 MiB cap there are at most 16,384
   partials (64 KiB) to move, and adding them in FP64 on the CPU took 0.245 ms (measured,
   `math.fsum` of 16,384 values). (Design review, 29 December 2026, load 3.4 to 4.8, so
   indicative: copying 16,384 partials to the CPU, `tolist` and `fsum` together took a
   median 0.39 ms; subtract, square and group sum of 6.3 million values took a median
   0.53 ms in groups of 1,024 against 0.45 ms in groups of 4,096, 40 alternating
   repeats each. The design-time timings below were all taken with groups of 4,096, so
   phase 4 must measure 1,024 and nothing may quote the 4,096 figures as this design's.)
4. **The groups are added on the CPU with `math.fsum` (correctly rounded, FP64).**
   Reason: it removes the second level of FP32 rounding from the bound; one explicit,
   counted transfer of `4 × groups` bytes per update.
5. **The CPU path is unchanged** (FP64 scratch, `CHUNK_VALUES` 4,095, the same numbers).
   Reason: its evidence (`microscope-metrics-report.md`) stays valid.
6. **The 64 MiB cap stays, for both devices**, on the device payload (before buffer
   including padding, plus the partials). Reason: the same admission rule and error code
   (`weight_update_budget`) on both; about 16.7 million parameters either way.
7. **Allocator allowance in the peak estimate: one 32 MiB heap per segment and one 8 MiB
   heap for the partials**, added after the 5/4 margin (like `MPS_BLOCK_BYTES`). Reason:
   it is an upper bound read from the allocator's own code, not a fit: in the installed
   header `getHeapTier` puts an allocation above 1 MiB and below 10 MiB (each 8 MiB
   segment) in the large tier and one of at most 1 MiB (the partials, at most 64 KiB) in
   the small tier, and `createHeapBlock` makes at most one new heap per allocation, of
   `kLargeHeap` (32 MiB) or `kSmallHeap` (8 MiB). The two measurements (32 MiB with 3
   segments, 128 MiB with 6) are inside it. What the code reading does not cover, and
   phase 4 must measure: temporary device buffers the reduction itself may take, and
   driver memory outside the heaps. Phase 4 re-measures with `training_peak_memory.py`.
   (Design review, 29 December 2026: the partials' small heap added; "fitted to two
   measurements" replaced by the reading of the header.)
8. **The measurement gets its own timing phase, `weight_measurement`, on both devices**,
   and `PhaseTiming.measure` becomes exclusive: time spent in an inner phase is taken out
   of the outer one. Reason: the task's rule that the measurement's time must not be
   reported as optimiser time; today it is, with a note. Old phase rows keep the old note.
9. **Four waits on MPS, all inside the measurement** (below), none when it is off.
   Reason: without them the measurement's own time would include the clipping's and the
   optimiser's queued work, or end before its own work did.
10. **Each step row also records `weight_update_device` (`"cpu"` or `"mps"`) and the two
    halves `weight_update_copy_s` and `weight_update_compare_s`** (their sum is
    `weight_update_measure_s`, kept). Reason: the page must name the device and precision
    for every reading, a run continued elsewhere may change device, and the overhead
    diagram needs measured figures. A row without `weight_update_device` is from before
    this change and so from the CPU (the only device then supported).
11. **One unavailable reason, `"non_finite"`, on both devices.** On MPS a single change
    above about 1.8 × 10¹⁹, or a group whose squares pass 3.4 × 10³⁸, also overflows FP32
    and is reported as unavailable; the page says so for MPS rows. Reason: telling overflow
    apart from NaN weights would need another pass over the weights; a run with such
    changes stops on a non-finite loss within a step or two in practice (not verified),
    so a second reason would teach little.
12. **CUDA is refused by name, at every admission point, with no CUDA code.** Code
    `weight_update_device`, status 422, words: "Measuring weight updates has been checked
    on the CPU and on Apple's graphics processor (MPS) only. It has not been checked on an
    NVIDIA graphics processor (CUDA)." Hint: "Choose cpu or mps, or switch off Measure
    weight updates." Any other device string gets the same code and hint and the first
    sentence only; the second sentence, naming CUDA, is said only for a device whose name
    starts with `cuda` (design review, 29 December 2026: "xpu" or "meta" must not be told
    it is an NVIDIA processor; in practice `pick_device` refuses a name outside
    `available_devices` with `device_unavailable` first, so only `cpu`, `mps` and `cuda`
    reach the budget). `weight_update_device`
    is added to the fleet's relayed codes (`fleet/received.py` `_RELAYED`): its words are
    fixed text. Reason: the owner's decision; `lab-7eh` item 8 holds the CUDA work.
    Other layouts need no new refusal: half precision, a non-contiguous parameter (the
    only way a memory format such as channels-last could reach a GPT parameter) and shared
    storage already give `weight_update_layout` in `__init__`, on both devices; the lab
    neither compiles the model (`torch.compile`) nor uses autocast (checked in
    `loop.py`, `model/gpt.py` and `kinds/gpt_kind.py` on 29 December 2026), and a compiled
    module would keep the same `Parameter` objects, which the checks read.
13. **The default stays off.** Device `auto` still picks MPS for a model of 1,000,000
    parameters or more; with this change that run is measured on MPS rather than refused.
14. **Same-seed parity against the CPU is an observation, not a gate.** The derived bound
    holds for the same weights (the MPS run's before and after values, reduced on the CPU
    in FP64). A CPU run and an MPS run from the same seed do not produce the same weights
    (different kernels; and two MPS runs from the same seed already differ, measured
    below), so no bound can be derived for them; their step-1 and step-10 norms are
    recorded side by side in phase 4 with their relative difference, labelled observed.

## How the MPS measurement works

```
before_update                       optimiser.step()          after_update
  wait (W1)                           (queued on MPS)           wait (W3)
  copy each parameter's values                                  each piece: before - after (in place)
    into its segment piece                                      square every segment in place
  wait (W2)                                                     sum rows of 1,024 into partials
                                                                copy partials to the CPU (W4: waits)
                                                                math.fsum in FP64, then sqrt
```

`__init__` (once per training session, before the first update): walks the optimiser's
groups as today; checks every parameter is on the run's device (`cpu` or `mps`), FP32,
strided, contiguous, offset 0, storage of exactly `numel × 4` bytes, and not sharing
storage with another parameter (all five checks were confirmed to read correctly for MPS
parameters on this Mac); computes `values = groups × 1,024`, `groups = ceil(P / 1,024)`;
calls `weight_update_budget(P, device)` before allocating; allocates the segments with
`torch.zeros` (padding must be zero) and the partials with `torch.empty`; precomputes the
list of copy pieces `(parameter view, start, end, segment, offset)` so a parameter may span
two segments. An allocation failure (`RuntimeError`, "MPS backend out of memory", or
`MemoryError`) gives `weight_update_memory` as today.

The four waits, with what each separates:

| Wait | Where | Why | Cost when nothing is queued |
| --- | --- | --- | --- |
| W1 | start of `before_update` | clipping's queued `mul_` is not timed as measurement | 0.16 to 0.34 µs measured |
| W2 | end of `before_update` | the copy is finished before its time is read, so it is not counted in the optimiser's time | the copy's own time |
| W3 | start of `after_update` | the optimiser's queued step is not timed as measurement | waits for AdamW, which `loss.item()` waited for anyway |
| W4 | `partials.cpu()` in `after_update` | the only evidence the device finished; nothing is reported before it | the comparison's own time |

`copy_s` is W1 to W2; `compare_s` is W3 to the end of the FP64 sum. (Design review, 29
December 2026: each clock is read *after* its wait returns, W1 and W3 included, or the
clipping's and AdamW's queued work would be counted. With phase timing on,
`PhaseTiming.measure("weight_measurement")` already waits on entry and exit, so W1 to W3
then find nothing queued; the waits are checked to be right where they are: W1 after
`clip_gradients`' `float()` has waited for the norm, so only its `mul_` is left; W3
after `optimiser.step()` has queued AdamW; nothing is read from the device between W3
and W4.) The waits also stop
the CPU from queueing the next work while the device runs, so a measured update grows by
more than `weight_update_measure_s`: on this Mac by 1.1 to 3.4 ms against a measurement of
0.83 to 2.3 ms (below). The page states both: the measurement's own time per update, and
that the update intervals of a measured run include it and the waits it adds.

On the CPU the copy and comparison are synchronous; there are no waits and nothing changes
but the two halves being timed separately.

## The precision, and its bound

MPS has no FP64. Weights are FP32 (`u = 2⁻²⁴`, unit roundoff). The derivation below
assumes each FP32 subtraction, multiplication and addition on MPS is correctly rounded to
nearest. (Design review, 29 December 2026: probed on this Mac, PyTorch 2.15.0: `1 + (2⁻²⁴
+ 2⁻⁴⁷)` gave `1 + 2⁻²³` and `1 + 2⁻²⁴` gave 1 (round to nearest, ties to even, not
truncation); `1 − (2⁻²⁵ + 2⁻⁴⁸)` gave `1 − 2⁻²⁴`; `(1 + 2⁻¹²)(1 + 2⁻¹² + 2⁻²³)` rounded up
to `1 + 2⁻¹¹ + 2⁻²²`, and `square_` agreed with the CPU. Four cases are evidence, not
proof, so phase 1 keeps them as an MPS test, `test_mps_arithmetic_is_as_the_bound_assumes`,
which fails if a later PyTorch or macOS changes them. If MPS only rounded faithfully
(error below `2u`), the same derivation gives 6.12 × 10⁻⁵ instead.) On MPS:

- each difference `d̂ = fl(b − a)` = `(b − a)(1 + δ₁)`, `|δ₁| ≤ u`;
- each square `ŝ = fl(d̂²)` = `d̂²(1 + δ₂)`;
- each group of `m = 1,024` squares is summed in FP32 in an order the Metal kernel
  chooses; for non-negative terms *any* order gives `|P̂ − Σŝ| ≤ γ₍ₘ₋₁₎ Σŝ`, with
  `γₖ = ku / (1 − ku)` (Higham, *Accuracy and stability of numerical algorithms*, 2nd
  edition, section 4.2: to be read and quoted with a date in phase 4; nothing was read while
  designing). The bound needs no particular order: whatever tree the kernel uses, each
  term passes through at most `m − 1` additions. (Design review: MPS uses neither a
  plain sequential nor a plain pairwise order: one row `[1, 1,023 × 2⁻²⁴]` summed to
  `1 + 1,016 × 2⁻²⁴` on MPS and `1 + 1,008 × 2⁻²⁴` on the CPU, where sequential order
  gives 1 and the exact sum is `1 + 1,023 × 2⁻²⁴`; that row belongs among the test's
  adversarial cases, as the summation's hard case, rather than "1,024 equal terms", which
  a tree sums almost exactly: 1,024 copies of `1 + 2⁻²³` came out exact);
- the partials are exact in FP64; `math.fsum` rounds once (`2⁻⁵³`); `sqrt` once.
- (Design review, checked by hand.) The count `m + 2` is right: the subtraction's
  `(1 + δ₁)` enters the square twice, the square's `(1 + δ₂)` once, and the sum's
  at most `m − 1` times. The square root halves the relative error; on the low side
  `1 − √((1 − u)^(m+2)) ≤ (m + 2)u/2`, which is below the formula's first term, so one
  expression covers both sides. `2⁻⁵⁰` covers `fsum`, `sqrt` and the reference's own FP64
  rounding (each about `2⁻⁵³`) with room to spare.

So the relative error of the sum `S` is at most `(1 + u)^(m+2) − 1`, and of `N = √S` at
most half of that plus FP64 rounding:

    ε = ((1 + u)^(m+2) − 1) / 2 + 2⁻⁵⁰ = 3.058 × 10⁻⁵ (for m = 1,024)

MPS arithmetic flushes subnormal numbers to zero (measured: `(1e-20)²` gave 0, while a
change of `1e-18` was measured as `1.0000000628e-18`). (Design review, 29 December 2026:
a *stored* subnormal survives: `1e-41` copied to MPS and back read `9.99967e-42`, so the
before copy keeps it; it is MPS *arithmetic* that flushes: `1.5 × 2⁻¹²⁶ − 2⁻¹²⁶` gave 0
where the CPU gives `5.9 × 10⁻³⁹`, 1,024 values of `2⁻¹³⁰` summed to 0, `(2⁻⁶³)²` gave
`2⁻¹²⁶` and `(0.99 × 2⁻⁶³)²` gave 0. The design's earlier "read back as 0" was not
reproduced.) Each flushed operand or result perturbs a difference by at most `2⁻¹²⁵`, and
a difference below `2⁻⁶³` loses its square (below `2⁻¹²⁶`). In the norm these are
perturbations of the vector of differences of at most `√P × 2⁻¹²⁵` and `√P × 2⁻⁶³`, so by
the triangle inequality they add at most `τ = √P × 2⁻⁶²` to `N`, in the same units as `N`
(the weights' own units): `8.9 × 10⁻¹⁶` at the cap of 16,760,832 values (design review:
was "9.1 × 10⁻¹⁶"). The bound used everywhere:

    |N_mps − N_ref| ≤ ε × N_ref + √P × 2⁻⁶²

where `N_ref` is the same before and after values reduced on the CPU in FP64 (`math.fsum`
of exact FP64 squares). It is a worst case. Observed on this Mac (prototype, groups of
4,096, 11 updates each): at most 7.4 × 10⁻⁹ of the value, about 16,000 times inside the
bound for groups of 4,096 (1.22 × 10⁻⁴) and about 4,000 times inside this design's bound
for 1,024. (Design review: that evidence was not taken with this design's group size; it
needs none, because the bound is derived, not fitted, and a shorter group only shortens
each chain of additions. What the full runs show is only that real errors sit far inside
the worst case. Measured per group on MPS in the review, 2,048 groups of squares of
normal random values at four scales from 10⁻¹² to 10³: at most 1.5 × 10⁻⁷ relative.)
**What must hold before a test may assert the bound**: the rounding probe above passes on
the machine (`test_mps_arithmetic_is_as_the_bound_assumes`), the flush probes above pass
(same test), and the bound test runs on MPS itself, not only on CPU tensors: the
every-machine version on CPU tensors proves the pieces, padding and segments, but CPU
`torch.sum` is a different kernel and proves nothing about MPS rounding. A zero update gives exactly 0 (`x − x = 0` in IEEE arithmetic, flushed or not),
measured on all four sizes at learning rate 0; tests check it exactly for that reason.

The server holds `MPS_GROUP_VALUES = 1024` and computes `MPS_RELATIVE_BOUND` from it (not
a typed constant). The page states, for MPS rows: "Measured on MPS in 32-bit numbers
(FP32): the changes are squared and added in groups of 1,024 on the graphics processor,
and the groups are added in 64-bit numbers on the CPU. Rounding can make the reading
differ from an exact 64-bit calculation by at most 0.0031% of its value, worked out from
how 32-bit numbers are rounded (the guide shows the working and what it assumes). A change smaller
than about 10⁻¹⁹ in one weight counts as zero, and one larger than about 1.8 × 10¹⁹ makes
the reading unavailable." For CPU rows: "Measured on the CPU in 64-bit numbers (FP64)."
The figure 0.0031% reaches the web through a fixture the server's test writes
(`weightUpdateScope.json`), with a drift test.

## Memory, and admission

Exact payload on MPS, for `P` unique parameter values, `G = ceil(P / 1,024)` groups:

| Part | Bytes | Where |
| --- | --- | --- |
| Before buffer (segments, zero padding) | `4 × 1,024 × G` | MPS |
| Partials | `4 × G` | MPS |
| Partials copied each update, and their Python list | `4 × G + 32 × G` (transient) | CPU |
| Allocator allowance | `32 MiB × segments + 8 MiB`, `segments = ceil(1,024 × G / 2²¹)` (the 8 MiB: one small heap for the partials; design review) | MPS heaps |

`weight_update_budget(P, "mps")` returns `{"before_copy_bytes", "scratch_bytes",
"host_scratch_bytes", "allocator_allowance_bytes"}`; the cap applies to
`before_copy_bytes + scratch_bytes` ≤ 64 MiB, the CPU rule. For the CPU it returns the
two keys it returns today, unchanged. A new non-raising `weight_update_bytes(P, device)`
gives the same figures for the estimates (for a device other than `mps` it gives the CPU
shape: an estimate only; admission refuses those devices).

Admission, in the lab's existing terms:

- **Before any allocation**, at estimate (`kinds/routes.py`), at launch, queue and continue
  (`worker._training_device`, locked, unchanged: it already calls
  `weight_update_budget(parameters, device)`), and in `WeightUpdateMeasurement.__init__`
  with the real count: device refused (`weight_update_device`), cap exceeded
  (`weight_update_budget`, "needs more than 64 MiB of extra arrays").
- **At allocation**: `weight_update_memory` if MPS cannot allocate.
- **Peak estimate** (Train's peak against the machine's memory; the fleet's check that a
  sent run's estimate is at most half the machine's memory): `run_limits.training_peak`
  counts `before + scratch + host_scratch` inside the 5/4 margin and the allocator
  allowance after it, in a new `gpt_training_peak` keyword `extra_allowance_bytes`.

Measured (fresh processes, six updates, batch 16, vocabulary 256, load average 5.5 to
12.3, so indicative): live MPS memory grew by the payload plus at most 2.7% rounding;
the driver's memory grew by 0 (0.84 M parameters, one segment), 32 MiB (6.1 M, three
segments) and 128 MiB (10.8 M, six segments); the physical footprint grew by about 35 MB
and 137 MB at the last two. With one unsegmented buffer the 6.1 M run grew by 672 MiB.

The run's Hardware panel already reads `torch.mps.current_allocated_memory`, so the buffer
shows inside "allocated" on MPS runs; the page says so.

(Design review, 29 December 2026.) Which of these numbers are facts: the payload bytes are
exact (the code allocates them); the allowance is an upper bound read from the allocator's
code (decision 7); the live and driver growth figures are two to three indicative
measurements on a busy machine. The refusal is conservative meanwhile in this sense: the
64 MiB cap limits the payload, an allocation MPS cannot make is refused in `__init__`
before the first update with `weight_update_memory`, and the peak estimate counts the
allowance at its upper bound (at the cap, 8 segments: 264 MiB) on top of the existing
1 GiB `MPS_BLOCK_BYTES`. What it does not guard: the measurement's arrays are allocated
before the first step's own arrays, so on a machine already near its limit the
*training* may then run out of memory; that surfaces as the run's ordinary
`out_of_memory` failure, not as a measurement refusal. For admission to be called safe a
builder must measure, in fresh processes with `training_peak_memory.py` and the
measurement on: driver memory and footprint growth against the allowance at one segment,
several segments, the 64 MiB edge, and a model whose own arrays fill the 32 MiB heaps
unevenly (many small layers); and that the estimate stays at or above every one.

## Off means unchanged

- **Structure (both devices, every machine).** With the setting off or absent,
  `WeightUpdateMeasurement` is never constructed (the existing monkeypatch test), no
  measurement wait is called (a test counts `torch.mps.synchronize` and `synchronise` calls
  through the measurement module: zero), and `update_weights` runs the same calls as
  before. `measure` defaults to `untimed`, so the ordinary path takes no extra clock
  readings.
- **CPU: bit for bit.** The existing end-to-end test (measured run and unmeasured run,
  same seed, every saved tensor `torch.equal`) stays, and gains the MPS-irrelevant check
  that phase rows of an unmeasured run are unchanged in shape.
- **MPS: the measurement writes nothing it should not, bit for bit; the run as a whole is
  only statistically comparable.** Measured: two *unmeasured* MPS runs from the same seed
  and the same batches, in one process, were not bit-equal after 25 to 35 updates (largest
  weight difference 5.7 × 10⁻⁶ to 2.1 × 10⁻⁵); a measured run differed from an unmeasured
  one by the same order (4.8 × 10⁻⁶ to 1.9 × 10⁻⁵). So a whole-run bit-for-bit test on MPS
  would fail with the measurement off too. The MPS test instead takes test-only copies of
  every parameter, gradient, AdamW moment and step count, and the CPU and MPS random
  states, immediately before and after `before_update` and `after_update`, and asserts
  `torch.equal` for all of them (measured on this Mac: random states unchanged). Normal
  timing is compared statistically in the phase 4 profile, not in a gate.
  (Design review, 29 December 2026.) Why that proves the point: if `before_update` leaves
  every input of `optimiser.step()` bit-identical and `after_update` leaves its every
  output bit-identical, a measured and an unmeasured run differ only by MPS's own
  non-determinism, which the unmeasured pair already shows. Values alone can miss a write
  that puts back the same bits, so the test also asserts, for every parameter, gradient
  and optimiser state tensor, that `_version` (PyTorch's in-place write counter, shared
  by views) and `data_ptr()` are unchanged, and it snapshots the run's own batch
  generator (`state.generator.get_state()`) beside the global CPU and MPS states. The
  snapshots are taken outside the dispatch-mode log below, so their own copies to the
  CPU are not counted.
- **No implicit whole-model copy.** A test runs `before_update` and `after_update` under a
  `TorchDispatchMode` that logs every operation whose tensors are on more than one device,
  and asserts the log is exactly one `aten._to_copy` of `4 × G` bytes in `after_update`
  and nothing in `before_update` (measured on this Mac with the prototype: one 120-byte
  copy for 30 groups, none before). (Design review, 29 December 2026: the "more than one
  device" rule does not see `.item()` or `float()` of an MPS tensor, which read a value
  back with only one tensor involved: probed, `aten._local_scalar_dense` on MPS was not
  logged. The log must also record every `_local_scalar_dense` whose tensor is not on
  the CPU, and assert none.)

## Timing and the phase report

- `timing.PHASES` gains `"weight_measurement"` between `"optimiser"` and `"evaluation"`.
- `PhaseTiming.measure` keeps a stack: entering an inner phase adds the outer phase's time
  so far to the outer phase and restarts it on exit, so phases never overlap and
  `other` stays `elapsed − sum(phases)`.
- ~~`update_weights(..., measure=untimed)` wraps `before_update` and `after_update`~~
  (Design review, 29 December 2026: changed.) `update_weights` and `training_step` are
  left exactly as they are. `update_weights` is inside the `training_step` excerpt that
  the One step page shows learners (`OneStepStages.tsx`, mark `optimiser.step()`), and
  leaving it alone also makes "off" structurally the same code. Instead
  `WeightUpdateMeasurement(optimiser, device, measure=untimed)` takes the run's `measure`
  from `train_gpt` and wraps its own `before_update` and `after_update` bodies in
  `measure("weight_measurement")`. With the setting off nothing is constructed, so no
  `measure("weight_measurement")` is ever entered and a run with phase timing on takes
  exactly the clock readings and waits it takes today; a test records every phase name
  entered and every `timing.synchronise` call in a phases-on, measurement-off run and
  asserts no `weight_measurement` entry and exactly two waits per entry.
- With no nesting (every phase today) the stack must take the same two clock readings
  and two waits per phase as now; only an inner phase adds readings.
- Every new phase row holds the key, 0 when the run does not measure (`flush` writes all
  of `PHASES`). The web shows the row only for a run with `measure_weight_updates` on, so
  an unmeasured run never shows "0 s" for something that did not run.
- The row's `step_duration_s` still contains the measurement and its waits, as now.

**Every consumer of phase rows** (design review, 29 December 2026; found by searching
`run.phases`, `PHASES`, `TrainingPhase`, `totalPhases` and the phase names):

| Consumer | What breaks or changes | What the build does |
| --- | --- | --- |
| `timing.py` `PHASES`, `flush` | the new key | as above |
| `server/tests/test_phase_timing.py` | asserts the exact key set and `all(duration > 0 ...)`: the new key is 0 when off, so the second assertion fails | key set gains `weight_measurement`; `> 0` for the others, `== 0` for it |
| `server/tests/test_training_flow_fixture.py` and `web/src/features/runs/trainingFlowFixture.json` | the drift test records `phase_keys` from a real run | regenerate the fixture through its test |
| `web/src/api/types/events.ts` `TrainingPhase`, `RunPhaseRow.seconds` | rows from before lack the key | `seconds: Record<Exclude<TrainingPhase, "weight_measurement">, number> & { weight_measurement?: number }`, so the type says old rows may lack it |
| `web/src/features/runs/phaseTimings.ts` `totalPhases` | `seconds[key] += row.seconds[key]` gives `NaN` for a missing key | sums the new key only over intervals that have it, and returns the steps those intervals cover |
| `WhereTimeGoes.tsx` | the note "The optimiser phase includes the optional weight measurement." | all intervals have the key: the new row, no note; none have it: no row, the old note; some have it (a run started before the change and continued after): the row, labelled with the steps it covers, and the note said of the earlier steps |
| `web/src/features/runs/trainingFlow.ts` (the training loop's flow, `LOOP`, line 70 sums every phase) | the same `NaN`; the measurement's share would belong to no box and the shares would no longer add up | the "Updating weights" box stands for `update_weights` plus the measurement around it: its share is `optimiser + weight_measurement`, with a second figure "of it, measuring weight movement" only when the key is present and the run measured |
| `web/src/features/runs/WhereTimeGoes.test.tsx`, `ExperimentPage.test.tsx`, `trainingFlow.test.ts` | fixtures typed with every key | old-row fixtures kept as old rows (the point of the tests), new ones added |
| `server/modellab/fleet/schemas.py` (`hardware_page` rows), `web/src/features/fleet/remoteRows.ts` | phase rows pass through generically; step rows are filtered field by field | see "Fleet copies" below |
| `docs/storage-and-timing.md` ("It records active time spent preparing batches, ... the optimiser, ...") | the list of phases | gains "measuring weight movement, when that setting is on" |
| `docs/read-training-measurements.md` | the guide | as planned |
| A control lab and a peer on different versions | an older control lab ignores the key, so its bars no longer sum to the elapsed time | the existing rule (both labs run the same version) covers it; said in the ledger, not fixed |

**Fleet copies** (design review, 29 December 2026). A sent run's step rows reach the
control lab through `remoteRows.ts`, which keeps only listed fields (`OPTIONAL_NUMBERS`):
as planned, `weight_update_device` would be dropped, and the control lab would then read
an MPS row as "(CPU, FP64)" by the rule "absent means CPU". So `remoteRows.ts` keeps
`weight_update_device` when it is `"cpu"` or `"mps"` and the two new times as optional
numbers, and `fleet/schemas.py` `_TYPED_NUMBERS` gains `weight_update_copy_s` and
`weight_update_compare_s`. A test sends an MPS-measured row through both and reads
"(MPS, FP32)".
- Web: `phaseTimings.ts` gains `{ key: "weight_measurement", label: "Measuring weight
  movement", meaning: "Copy the weights before the update and compare them after it. Only
  on runs that measure weight updates.", colour: "var(--ink-2)" }`; a row without the key
  (recorded before) shows the phase as not recorded and keeps the sentence "The optimiser
  phase includes the optional weight measurement."; `TrainingPhase` gains the key.

## What the learner sees

No new screen. Three existing places change; each keeps its loading, empty and error
states (the panel's existing `Empty` and query error views).

1. **Train, Where it runs, Measure weight updates** (`train.ts`, `gpt_kind.py` field
   help). Range: "On needs the CPU or Apple's graphics processor (mps) and a model whose
   measurement arrays fit in 64 MiB (about 16.7 million parameters); otherwise the start is
   refused. It has not been checked on an NVIDIA graphics processor (cuda), so a run there
   is refused." `notMeasured` keeps "its cost is recorded for each step". The memory bar
   (`MemoryEstimate.tsx`) shows "Weight update measurement" and, on MPS, a separate
   "Measurement allocator allowance" part, labelled as an allowance, not an array.
2. **Microscope, Training measurements.** The "Learning controls and movement" list reads
   "Weight movement 0.0833 (MPS, FP32)" or "(CPU, FP64)"; the movement chart's note names
   the device and gives the precision sentence above for the devices present in the run;
   the empty state reads "For a new GPT run on the CPU or MPS, turn on Measure weight
   updates under Where it runs on Train." The raw table (`NumericRows`) gains "Weight
   measurement device", "Copying before the update (s)" and "Comparing after the update
   (s)". A detail "How the measurement was made" holds a `ProcessFlow` (recorded mode) for
   the selected step with five boxes from the server's own list of steps: copy before
   (figure `copy_s`), AdamW update (no figure: timed under optimiser), compare on the
   device, move `4 × G` bytes to the CPU (bytes figure), add in FP64 (the last two share
   `compare_s`, said in words), with its table twin. On a CPU row the flow has three boxes
   (copy, update, compare in FP64).
3. **Runs, Where time goes.** The new phase row; for old rows the old note.

The guide `docs/read-training-measurements.md` gains a section "On Apple's graphics
processor" with the precision sentence, the four waits and the memory table, and a manual
command to re-check one MPS reading from two adjacent saved checkpoints in FP64 (the
existing fragment, given the device and the bound).

Nothing on the page says the measurement is accurate beyond the stated bound, that it is
cheap, or that it is supported on CUDA.

### New glossary terms (`docs/glossary.md`)

- **FP64 (float64, double precision)**: 64-bit floating-point numbers; the CPU
  measurement's arithmetic; MPS has none.
- **Rounding error bound**: the largest difference rounding can make between a computed
  result and the exact one, worked out from the number format and the order of operations.
- **Subnormal number (flushed to zero)**: values below the smallest normal FP32 number
  (about 1.2 × 10⁻³⁸); MPS treats them as zero.
- **Synchronisation point (device wait)**: where the CPU waits for work it has already
  queued on a graphics processor, so a time or a result can be read as finished.
- The "Weight movement" entry is rewritten: "The optional CPU or MPS GPT measurement".
- **Allocator allowance** (design review, 29 December 2026: the memory bar's new part
  uses the term): memory the estimate sets aside because PyTorch's MPS memory allocator
  reserves memory in blocks (heaps) larger than the arrays put in them.
- **Round to nearest** (design review: the guide's working of the bound uses it): the
  rule that a result which cannot be held exactly becomes the closest number the format
  can hold.

## Figures, and how each is measured

| Figure | From | Too few values |
| --- | --- | --- |
| `weight_update_norm` | the definition; CPU FP64 chunks, or MPS groups of 1,024 + FP64 sum | `non_finite` → "unavailable because the calculation was not finite"; old rows "not recorded" |
| `weight_update_device` | the parameters' device, checked equal to the run's device in `__init__` | absent → CPU (old rows) |
| `weight_update_copy_s`, `weight_update_compare_s`, `weight_update_measure_s` | `perf_counter` W1 to W2, W3 to end of the sum; measure = their sum | absent on old rows; shown "Unavailable" |
| Phase `weight_measurement` | `PhaseTiming`, exclusive | absent on old rows |
| Memory parts | `weight_update_budget` / `weight_update_bytes` | no measurement → no part |
| Precision sentence and 0.0031% | `MPS_RELATIVE_BOUND`, through the fixture | CPU rows: the FP64 sentence |

## Tests (what each proves)

Unit, every machine (Linux included):

- `test_mps_group_norm_stays_within_the_bound`: the device algorithm as a pure function
  (`_group_norm_fp32(pieces, before_segments, partials)` run on CPU tensors) against
  `math.fsum` of FP64 squares, for adversarial inputs: magnitudes from 10⁻¹² to 10³, sign
  changes, exact zeros, 1,024 equal terms in one group (the summation's worst case), a
  parameter spanning two segments, a count that is not a multiple of 1,024; asserts
  `|N − N_ref| ≤ ε N_ref + √P 2⁻⁶²` and never equality (except the zero case).
  (Design review, 29 December 2026: the hard summation case is the row `[1, 1,023 ×
  2⁻²⁴]` (as squares: differences of 1 and 2⁻¹²), not 1,024 equal terms; differences
  below 2⁻⁶³ and subnormal stored weights are added; and the same test is parametrised
  over `cpu` and, with `needs_mps`, `mps`, because only the MPS run tests the MPS kernel.)
- `test_mps_arithmetic_is_as_the_bound_assumes` (`needs_mps`; design review): the four
  rounding probes and the flush probes of "The precision, and its bound", exactly.
- `test_the_bound_is_derived_from_the_group_size`: `MPS_RELATIVE_BOUND` equals the formula
  for `MPS_GROUP_VALUES`, and the fixture holds the same value.
- `test_budget_on_mps_counts_padding_partials_host_and_heaps`: exact bytes for 1, 1,024,
  1,025, 2²¹ and 2²¹ + 1 values; the 64 MiB edge admitted, one group more refused.
- `test_cuda_and_unknown_devices_are_refused_with_the_stated_words`: `"cuda"`, `"cuda:0"`,
  `"xpu"` at `weight_update_budget`, at the estimate route and at launch (422,
  `weight_update_device`, no run created), with the device auto-resolving to CUDA by
  monkeypatch as the existing test does for MPS (that test is rewritten: MPS is now
  admitted).
- `test_phase_timing_nested_phase_is_exclusive`: a fake clock; the optimiser phase loses
  exactly the inner phase's time; `other` unchanged.
- `test_off_path_constructs_nothing_and_waits_nowhere` and the existing CPU bit-for-bit
  test.
- `test_step_rows_carry_exactly_the_documented_fields`: exact key set with and without the
  setting; `fleet/schemas.py` allows the new keys.

MPS, skipped with `needs_mps`'s stated reason where absent (GitHub's Linux runner):

- `test_mps_measurement_matches_fp64_on_the_same_weights`: a tiny lab run on MPS through
  `/api/runs` with `checkpoint_interval: 1`; each row's norm against the FP64 norm of the
  saved steps `k − 1` and `k`, within the bound; tied embedding counted once.
- `test_mps_zero_learning_rate_and_dormant_parameters_give_zero` (exact 0) and
  `test_mps_non_finite_is_unavailable` (inf, NaN, and a change of 10²⁰).
- `test_mps_measurement_changes_no_training_state`: the bit-for-bit state snapshots
  above.
- `test_mps_measurement_moves_only_the_partials`: the dispatch-mode log above.
- `test_mps_budget_is_checked_before_allocating`: `torch.zeros`/`torch.empty` patched to
  fail if called after a refusal.
- `test_mps_allocation_failure_is_weight_update_memory`: allocation patched to raise
  "MPS backend out of memory".
- `test_mps_continue_replaces_rows_after_the_last_full_save` and cancellation: the
  existing CPU continue test parametrised over `cpu` and `mps`; a stop mid-run leaves no
  half row.
- `test_mps_clipping_and_weight_decay_are_inside_the_movement`: clip 0 against clip 1 and
  decay 0 against 0.1 on one batch change the norm as the FP64 reference does, within the
  bound.

Web: the panel's device and precision words for CPU, MPS and old rows; the empty state;
the flow and its table twin; the phase row with and without the key; the memory bar's
allowance part; keyboard and 390 px in the existing screen specs (one e2e check on the
Microscope fixture).

## Real measurements to record on this Mac (phase 4)

A profile script `server/tests/weight_update_profile.py` (not collected as a test; like
`training_peak_memory.py`) runs each case in a fresh process and prints one JSON line:
model sizes tiny, small, medium (presets) and one of about 10.8 million parameters; CPU at
1 and 4 threads and MPS; one discarded warm-up run, then seven pairs of an unmeasured and
a measured run of 40 updates, alternating which goes first; updates 6 to 40 kept. It
records the medians and 10th and 90th percentiles of update time, the paired change in
update time, the medians of `copy_s` and `compare_s`, setup time, live and driver MPS
memory and footprint growth, the largest relative difference from the FP64 reference of
the same weights, and the same-seed CPU and MPS norms at steps 1 and 10 side by side.

**A quiet machine** for these means: the shared model-runs lock held for the whole
profile; the 1-minute load average below 2.0 on this 12-core M2 Max before and after
every pair (a pair taken above it is discarded and retaken, and the readings recorded
beside each pair); no other agent's training, inference or test suite running; the
owner's lab on 8321 not touched and assumed idle (it cannot be checked without touching
it, so the record says so). The design-time figures below were taken at load averages of
5.5 to 13.4 and are not that evidence.

The memory estimate is re-checked with `training_peak_memory.py` and the new input: the
estimate must stay at or above the footprint and MPS driver peak of every MPS run measured
with the setting on (the rule `gpt_training_peak` already states for 15 + 44 runs).

## Design-time probe (this Mac, 29 December 2026; not evidence, not on the page)

Apple M2 Max, 12 cores, 32 GiB, macOS 15.6.1, PyTorch 2.15.0, Python 3.15.2 (the worktree's
`server/.venv`). Disposable scripts in the session's scratch folder, the lab's own `GPT`,
`make_optimiser` and `training_step`, batch 16, vocabulary 256, clip 1, learning rate
3 × 10⁻³, under the shared lock (one sub-second check of tensor layout facts ran without it).

Per update, median of updates 6 onwards (30 updates; 20 at the two larger sizes), groups
of 4,096, one buffer, 1-minute load 5.5 to 6.3:

| Parameters | Unmeasured | Measured on device | Measurement | Through the CPU | Its measurement |
| --- | --- | --- | --- | --- | --- |
| 120,576 | 7.17 / 7.24 ms | 8.86 / 9.09 ms | 0.83 / 0.85 ms | 17.67 ms | 9.34 ms |
| 842,496 | 11.10 / 11.14 ms | 12.26 / 12.64 ms | 0.90 / 0.95 ms | 31.53 ms | 17.96 ms |
| 6,105,600 | 28.42 / 29.24 ms | 30.79 / 31.26 ms | 1.63 / 1.59 ms | 68.47 ms | 37.52 ms |
| 10,795,008 | 34.15 / 33.98 ms | 36.36 / 37.37 ms | 2.23 / 2.28 ms | 80.22 ms | 44.52 ms |

The segmented buffer, at load 12.0 to 13.4 (a busy machine; unmeasured medians moved by
up to 9 ms between repeats): measurement 0.84 to 1.51, 1.21 to 1.39, 3.11 to 4.19 and 2.82
to 3.33 ms at the four sizes. Same-weights precision, worst of 11 updates: 7.4 × 10⁻⁹,
3.2 × 10⁻⁹, 1.8 × 10⁻⁹, 7.0 × 10⁻¹⁰. Memory and determinism figures are in the sections
above. Not measured while designing: groups of 1,024 on full runs (only the edge cases
used 1,024), CPU thread settings, the lab's own run path end to end, a quiet machine.

## Limits and failure modes

- Cap: 64 MiB of device payload; refused before allocation with `weight_update_budget`.
- Allocation failure on MPS: `weight_update_memory`; the run does not start.
- A device that changes between admission and the loop (a continued run whose `auto`
  resolves differently): `__init__` checks the parameters' device and refuses with
  `weight_update_layout` if it is neither `cpu` nor `mps`, and records the actual device
  per row otherwise.
- A busy machine stretches every time; the run's hardware samples already carry the CPU
  load, and the profile discards pairs above the quiet threshold.
- Overflow on MPS: unavailable, said in words (decision 11).
- `torch.mps` missing in a future PyTorch, or the allocator constants changed: the
  allowance and the claims are for PyTorch 2.15.0 on this Mac; a test asserts the
  installed version's header constants where the header exists and skips otherwise.

## Deliberately left out

- CUDA (refused; `lab-7eh` item 8).
- Sampled or partial measurements (the definition is the full model).
- MPS events for timing (not tried; would report device time).
- Compensated summation on the device (the FP64 sum of groups already makes the bound
  small; Kahan sums on MPS would need a custom kernel).
- A whole-run bit-for-bit claim on MPS (measured false even with the measurement off).
- Measuring on the tiny-lesson runner (`tiny/runner.py`), which does not take the setting
  today.

## Locked files

`server/modellab/training/worker.py` is locked by `runtime/gpt2_product/source-hashes.json`.
This design needs no change to it: `_training_device` calls `weight_update_budget(parameters,
device)`, whose acceptance of `mps` changes inside the unlocked
`server/modellab/training/weight_updates.py`. Every other file named here is unlocked
(checked against every `runtime/*/source-hashes.json` on 29 December 2026). If a builder
finds the locked call needs different arguments, they must stop: that needs the owner's
approval and a fresh acceptance of the `gpt2_product` lock.

(Design review, 29 December 2026.) Every file the plan edits was checked against all nine
`runtime/*/source-hashes.json` (107 paths): only `worker.py` is locked, and the plan does
not edit it. No locked file calls `update_weights`, `training_step`, `PhaseTiming` or
`WeightUpdateMeasurement`; `worker.py` imports `prepare_gpt_state`, `read_checkpoint`,
`step_file_version`, `verify_step_inputs` and `GPTTrainingState` from `loop.py`, none of
which the plan changes. What the locked caller passes and receives:

| | Before | After |
| --- | --- | --- |
| Reached when | `kind.id == "gpt"`, `measure_weight_updates is True`, a parameter count known (chat tuning, MiniLM and GPT-2 LoRA return earlier) | the same |
| Passes | `GPTKind.parameter_count(config, vocab_size)` (an `int`) and `resolve_device(config, parameters)`, one of `available_devices()`: `"cpu"`, `"mps"`, `"cuda"` | the same |
| Uses of the reply | none: the dict is discarded; only a raised `LabError` matters | the same |
| `"cpu"` | dict of 2 keys, or `weight_update_budget` above the cap | unchanged, number for number |
| `"mps"` | `weight_update_device`, "currently needs the CPU" | dict of 4 keys (admitted), or `weight_update_budget` above the cap |
| `"cuda"` | `weight_update_device`, "currently needs the CPU" | `weight_update_device`, the new words |

So the locked file's bytes and calls are unchanged, but its *behaviour* changes for native
GPT runs with the setting on MPS: refused before, admitted after. That is the feature this
ticket builds, and it is not what the `gpt2_product` acceptance covers (its policy,
`gpt2-local-product-v1`, and its other files are all GPT-2 and Qwen fine tuning, whose
runs return before the call), so no fresh acceptance is needed; the ledger row for
phase 1 must still say in words that a locked file's behaviour changed through an
unlocked callee, so the owner can disagree.

## Phases (each one builder and one reviewer)

1. **Server core: the MPS algorithm, budget, refusals and exclusive timing.** Every-machine
   unit tests and the MPS tests that need no full run. Proves the bound, the bytes, the
   refusals, the state invariance and the single transfer. No quiet machine needed.
2. **Run path, rows, estimates and fleet.** `update_weights`/`training_step` wiring, the
   new fields, the phase, `run_limits`, `kinds/memory.py`, `received.py`, schemas, the
   MPS end-to-end parity and continue tests. Proves the lab's real path on MPS.
3. **Screens and words.** Train help and memory bar, Microscope device and precision,
   the flow, Where time goes, fixtures with drift tests, glossary. Proves the states,
   keyboard and 390 px.
4. **Real measurements, guide and current state.** The profile and peak-memory re-check
   on a quiet machine, the guide section, `docs/CURRENT-STATE.md`, the Higham citation
   read and dated. **Needs a quiet machine.** Until it is done the page claims only the
   bound and the per-row measurements, never a profile figure.

## Risks, and what a reviewer should press on

1. The bound assumes FP32 add and multiply on MPS round to nearest. Metal's fast-math mode
   may also flush subnormals (measured) and assume no NaN; the τ term covers flushing, and
   NaN and infinity were measured to propagate to "unavailable", but a reviewer should
   try values near the overflow edge and a NaN in one group among many.
2. The allocator allowance is fitted to two measurements; press on runs whose own arrays
   fill the 32 MiB heaps unevenly (many small layers) and on the 64 MiB edge.
3. The exclusive phase timing changes what "optimiser" means for CPU runs too; check that
   old and new phase rows sit side by side honestly on Where time goes.
4. MPS non-determinism: make sure no MPS test compares whole runs bit for bit, and that the
   state-invariance test really snapshots the AdamW `step` tensors.
5. `train.gpt.measure_weight_updates` text and `registry/train.json` must be regenerated
   together (their drift test).
6. The locked worker: confirm nothing in the branch touches it, and `relock.py --check`.

## Design review, 29 December 2026

A second agent read the design, the plan and the code they extend (`weight_updates.py`,
`timing.py`, `loop.py`, `worker.py`, `kinds/routes.py`, `kinds/memory.py`,
`fleet/run_limits.py`, `fleet/received.py`, `fleet/schemas.py`, `remoteRows.ts`,
`phaseTimings.ts`, `trainingFlow.ts`, `WhereTimeGoes.tsx`, the MPS allocator header) and
probed MPS on this Mac (PyTorch 2.15.0, under the shared lock, load 3.4 to 5.9, so the
two timings are indicative). Verdict: ready to build after the changes marked "design
review" above. In short:

1. **The bound holds as derived**, for groups of 1,024, under the assumption it states
   (correct rounding to nearest), which four probes support; `τ` is right in form and
   units but was 9.1 × 10⁻¹⁶ where the cap gives 8.9 × 10⁻¹⁶. The design-time full runs
   used 4,096 and so are evidence only that errors sit far inside the worst case. Added:
   an MPS test of the rounding and flush assumptions, the bound test run on MPS as well as
   CPU tensors, the summation's real hard case. "Stored subnormals read back as 0" was
   not reproduced: storage keeps them, arithmetic flushes them.
2. **Small updates**: the definition now says it is the stored FP32 displacement, and
   where the MPS reading can fall short of it (changes below about 10⁻¹⁹).
3. **Memory**: the allowance is now an upper bound read from the allocator's code, plus
   one small heap for the partials; what phase 4 must measure is listed.
4. **Timing**: `update_weights` is no longer changed (it is a teaching excerpt); the
   measurement wraps itself. Every phase-row consumer is listed, including three the
   design missed (`trainingFlow.ts` and its fixture, `totalPhases`' `NaN` on old rows,
   `docs/storage-and-timing.md`), and mixed old and new intervals in one run.
5. **Fleet**: `remoteRows.ts` would have dropped `weight_update_device`, so a sent MPS
   run would have read "(CPU, FP64)" on the control lab; fixed in the design.
6. **Locked caller**: exact inputs and replies before and after are tabled; the locked
   file's behaviour changes for native GPT on MPS through an unlocked callee, which the
   ledger must say.
7. **Off means unchanged**: the state test now also checks in-place write counters,
   storage pointers and the run's batch generator, and the transfer log catches
   `.item()`.
8. **Refusal words**: the CUDA sentence only for CUDA.

## Questions only the owner can answer

None. The decisions above are listed for the owner to overrule; the most consequential
are 8 (CPU phase rows change shape) and 14 (cross-device parity is an observation).
