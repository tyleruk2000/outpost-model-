# Weight-update measurement on MPS: implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking. In this repository `superpowers:<name>` means `.agents/skills/<name>/SKILL.md`.

**Goal:** The optional **Measure weight updates** setting works on Apple's MPS device as well as the CPU, with the same definition, a stated and tested rounding error bound, honest timing and memory accounting, and an explicit refusal on CUDA.

**Architecture:** `server/modellab/training/weight_updates.py` gains an MPS path: a zero-padded before buffer in segments of 2^21 FP32 values on the device, in-place subtract and square, a sum per group of 1,024 into FP32 partials, one copy of the partials to the CPU and a `math.fsum` there. `PhaseTiming` makes nested phases exclusive and gains `weight_measurement`. Estimates count the payload, host scratch and an allocator allowance of one 32 MiB heap per segment.

**Tech Stack:** Python 3.13 and the Mac's newer Python, PyTorch 2.15.0, FastAPI, pytest; React, Vitest, Playwright.

**Spec:** `docs/superpowers/specs/2026-12-29-weight-update-measurement-on-mps-design.md` (read it first; this plan does not repeat its reasons).

## Global constraints

- Leave `update_weights` and `training_step` in `loop.py` exactly as they are (they are the One step page's `training_step` excerpt); the measurement takes `measure` and wraps itself (design review).
- Never edit `server/modellab/training/worker.py` (locked by `runtime/gpt2_product/source-hashes.json`) or any other path in a `runtime/*/source-hashes.json`. `python scripts/relock.py --check` reports every lock unchanged at the end of each phase.
- Constants: `MPS_GROUP_VALUES = 1024`; `MPS_SEGMENT_VALUES = 2**21`; `MPS_HEAP_BYTES = 32 * 2**20`; `MPS_SMALL_HEAP_BYTES = 8 * 2**20` (one small heap for the partials; design review); `UPDATE_BUFFER_LIMIT` stays `64 * 1024 * 1024`; `MPS_RELATIVE_BOUND = ((1 + 2**-24) ** (MPS_GROUP_VALUES + 2) - 1) / 2 + 2**-50` (3.058e-5); absolute term `math.sqrt(P) * 2**-62`.
- The CPU path's arithmetic is unchanged (FP64 scratch, `CHUNK_VALUES`); its numbers must not move.
- Error code `weight_update_device`, status 422, words "Measuring weight updates has been checked on the CPU and on Apple's graphics processor (MPS) only. It has not been checked on an NVIDIA graphics processor (CUDA).", hint "Choose cpu or mps, or switch off Measure weight updates." for every device that is not `cpu` or `mps`; the second sentence (naming CUDA) only for a device whose name starts with `cuda` (design review). No CUDA branch anywhere in the measurement.
- Default stays off. Nothing connects out. No downloads.
- MPS tests use `needs_mps` from `server/tests/prerequisites.py` and skip with its reason elsewhere. No MPS test compares whole runs bit for bit (MPS runs are not reproducible, measured in the spec).
- Never compare an MPS norm with a reference exactly; use `|N - N_ref| <= MPS_RELATIVE_BOUND * N_ref + sqrt(P) * 2**-62`. Zero updates are asserted exactly 0.
- Model runs on this Mac take the shared lock first: `mkdir /private/tmp/claude-501/s/832526775272/scratchpad/model-runs.lock` (retry while it exists), `rmdir` afterwards whatever happens. Record `os.getloadavg()` with every timing. The lock is this session's convention, not the repository's: take it around the `pytest` command, never in test code or a fixture (a committed test must not name a scratch path).
- Text: British spelling, sentence case, plain words, only what was measured or what the code does; new terms in `docs/glossary.md`; tokens only; loading, empty and error states; keyboard; no page scroll at 390 px.
- Targeted tests only, on the Mac's Python and under 3.13 (`scripts/server-tests-py313.sh <paths>`); `pnpm vitest run <paths>` and `pnpm typecheck` for web. Commit with explicit paths, tests green.

## Review focus

1. **A run whose `device: auto` resolves to MPS with the setting on** (1,000,000 parameters or more). Expect: admitted, measured on MPS, the row says `"mps"`. Pinned in task 2.3, `test_auto_on_mps_is_measured_on_mps`.
2. **A parameter that spans two segments** (an embedding of more than 2^21 values). Expect: the norm within the bound. Pinned in task 1.1 (pure function) and task 2.3 (a run with vocabulary 8,192 and width 384 on MPS).
3. **A continued run whose device changed** (CPU run continued with `auto` on MPS). Expect: rows after the continue say `"mps"`, earlier rows `"cpu"`; the page names both. Pinned in task 2.3, `test_continue_on_another_device_records_each_device`.
4. **The 64 MiB edge on MPS with padding.** Expect: the largest admitted count and one group more refused, before any allocation. Pinned in task 1.2.
5. **Old runs and old phase rows** (no `weight_update_device`, no `weight_measurement` phase). Expect: CPU named, the old optimiser note, no crash. Pinned in task 3.2 and 3.3.
6. **A run whose intervals mix old and new rows** (started before the change, continued after) (design review). Expect: no `NaN` on Where time goes or the training-loop flow; the measurement row says which steps it covers. Pinned in task 3.3.
7. **A sent run measured on MPS, read on the control lab** (design review). Expect: "(MPS, FP32)", not the CPU default. Pinned in task 3.2 (`remoteRows.test.ts`).

## Phases

| # | Phase | Needs | Quiet machine |
| --- | --- | --- | --- |
| 1 | Server core: algorithm, budget, refusals, exclusive timing | — | no |
| 2 | Run path, rows, estimates, fleet | 1 | no |
| 3 | Screens, words, fixtures, glossary | 2 | no |
| 4 | Real measurements, guide, current state | 3 | **yes** |

Each phase ends with its targeted tests green on both Pythons, `pnpm typecheck` where web changed, `relock.py --check`, a second agent's review, and the coordinator's full gates on `main`. Phase 4's figures go into the ledger and the guide only after its review.

---

## Phase 1: server core

### Task 1.1: the MPS group norm and its bound

**Files:**
- Modify: `server/modellab/training/weight_updates.py`
- Test: `server/tests/test_weight_update_mps.py` (new)

**Interfaces:**
- Produces: `MPS_GROUP_VALUES`, `MPS_SEGMENT_VALUES`, `MPS_HEAP_BYTES`, `MPS_RELATIVE_BOUND`; `mps_error_bound(norm_ref: float, values: int) -> float`; `_plan_pieces(sizes: list[int]) -> tuple[list[int], list[tuple[int, int, int, int, int]]]` (segment lengths; pieces `(array index, start, end, segment, offset)`); `_group_norm_fp32(arrays: list[Tensor], segments: list[Tensor], partials: Tensor, pieces) -> float | None` (expects segments already holding the before values; returns the norm or None if not finite; device-agnostic, so it runs on CPU tensors in tests).

- [ ] **Step 1: Write the failing tests**

```python
def test_the_bound_is_derived_from_the_group_size():
    assert MPS_RELATIVE_BOUND == ((1 + 2**-24) ** (MPS_GROUP_VALUES + 2) - 1) / 2 + 2**-50
    assert 3.0e-5 < MPS_RELATIVE_BOUND < 3.1e-5

def test_pieces_cover_every_value_once_and_split_across_segments():
    lengths, pieces = _plan_pieces([3, 2**21 + 5, 1024])
    assert sum(lengths) % MPS_GROUP_VALUES == 0 and all(n <= MPS_SEGMENT_VALUES for n in lengths)
    assert sum(end - start for _, start, end, _, _ in pieces) == 3 + 2**21 + 5 + 1024
    assert any(index == 1 and segment == 1 for index, _, _, segment, _ in pieces)

@pytest.mark.parametrize("device", ["cpu", pytest.param("mps", marks=needs_mps)])
@pytest.mark.parametrize("case", ["wide_magnitudes", "sign_changes", "one_large_then_many_small",
                                  "below_the_square_floor", "stored_subnormals",
                                  "not_a_multiple_of_1024", "spans_two_segments"])
def test_mps_group_norm_stays_within_the_bound(device, case):
    # one_large_then_many_small: differences [1, 1,023 x 2**-12] in one group, the summation's
    # hard case (design review); below_the_square_floor: differences under 2**-63.
    before, after = adversarial(case)            # lists of FP32 CPU tensors, seeded
    norm = run_group_norm(before, after)         # fills segments, then _group_norm_fp32
    reference = math.sqrt(math.fsum(float(x) for b, a in zip(before, after) for x in (a.double() - b.double()) ** 2))
    assert abs(norm - reference) <= mps_error_bound(reference, sum(t.numel() for t in before))

def test_an_unchanged_model_gives_exactly_zero_and_non_finite_gives_none(): ...

@needs_mps
def test_mps_arithmetic_is_as_the_bound_assumes():
    # design review: 1 + (2**-24 + 2**-47) == 1 + 2**-23; 1 + 2**-24 == 1; 1 - (2**-25 + 2**-48) == 1 - 2**-24;
    # (1 + 2**-12) * (1 + 2**-12 + 2**-23) == 1 + 2**-11 + 2**-22; square_ equals the CPU's;
    # 1.5 * 2**-126 - 2**-126 == 0; (0.99 * 2**-63) ** 2 == 0; (2**-63) ** 2 == 2**-126;
    # a stored 1e-41 copied to MPS and back is unchanged; a NaN in one group of 64 makes the sum NaN.
```

- [ ] **Step 2: Run and see them fail** — `cd server && uv run --offline pytest -q tests/test_weight_update_mps.py` → ImportError.
- [ ] **Step 3: Implement** the constants and the three functions. In `_group_norm_fp32`: for each piece `segments[s][o:o+n].sub_(arrays[i][start:end])`; for each segment `square_()` then `torch.sum(segment.view(-1, MPS_GROUP_VALUES), dim=1, out=partials[row:row+rows])`; `total = math.fsum(partials.cpu().tolist())`; return `math.sqrt(total)` if finite else None.
- [ ] **Step 4: Run and see them pass**; also under `scripts/server-tests-py313.sh tests/test_weight_update_mps.py`.
- [ ] **Step 5: Commit** `server/modellab/training/weight_updates.py server/tests/test_weight_update_mps.py`.

### Task 1.2: budget, bytes and refusals

**Files:**
- Modify: `server/modellab/training/weight_updates.py`
- Test: `server/tests/test_weight_update_mps.py`, `server/tests/test_weight_update_measurements.py` (rewrite `test_budget_is_checked_at_estimate_and_admission_when_auto_selects_an_accelerator` to auto-select `cuda`)

**Interfaces:**
- Produces: `weight_update_budget(parameters: int, device: str) -> dict[str, int]` (CPU: today's two keys; MPS: `before_copy_bytes`, `scratch_bytes`, `host_scratch_bytes`, `allocator_allowance_bytes`; any other device raises `weight_update_device`); `weight_update_bytes(parameters: int, device: str) -> dict[str, int]` (never raises; MPS shape for `"mps"`, CPU shape otherwise).

- [ ] **Step 1: Failing tests**

```python
@pytest.mark.parametrize("values, groups", [(1, 1), (1024, 1), (1025, 2), (2**21, 2048), (2**21 + 1, 2049)])
def test_budget_on_mps_counts_padding_partials_host_and_heaps(values, groups):
    segments = -(-groups * 1024 // 2**21)
    assert weight_update_budget(values, "mps") == {
        "before_copy_bytes": 4 * 1024 * groups, "scratch_bytes": 4 * groups,
        "host_scratch_bytes": 36 * groups, "allocator_allowance_bytes": segments * 32 * 2**20 + 8 * 2**20}

def test_mps_budget_admits_the_64_mib_edge_and_refuses_one_group_more(): ...   # 16,368 groups (16,760,832 values) admitted, 16,369 refused

@pytest.mark.parametrize("device", ["cuda", "cuda:0", "xpu", "meta"])
def test_cuda_and_unknown_devices_are_refused_with_the_stated_words(device):
    with pytest.raises(LabError) as raised:
        weight_update_budget(1000, device)
    assert raised.value.code == "weight_update_device" and "checked on the CPU and on Apple's" in str(raised.value)
    assert ("has not been checked on an NVIDIA" in str(raised.value)) == device.startswith("cuda")

def test_cpu_budget_is_unchanged():
    assert weight_update_budget(104_192, "cpu") == {"before_copy_bytes": 416_768, "scratch_bytes": 65_536}

def test_the_allocator_constants_the_allowance_relies_on():
    # reads torch/include/ATen/mps/MPSAllocator.h when the wheel ships it; skips with that reason otherwise
    # asserts kMinLargeAlloc MB(10), kLargeHeap MB(32), and MPS_SEGMENT_VALUES * 4 < 10 MiB
```

- [ ] **Step 2: Fail.** **Step 3: Implement.** **Step 4: Pass on both Pythons.** **Step 5: Commit** the three paths.

### Task 1.3: the MPS measurement class

**Files:**
- Modify: `server/modellab/training/weight_updates.py` (`WeightUpdateMeasurement` gains the MPS branch; adds `copy_seconds`, `compare_seconds`, `device`)
- Test: `server/tests/test_weight_update_mps.py`

**Interfaces:**
- Consumes: task 1.1 and 1.2.
- Produces: `WeightUpdateMeasurement(optimiser, device, measure=untimed)` accepts `"cpu"` and `"mps"`; `before_update` and `after_update` each run inside `measure("weight_measurement")` (design review); attributes `seconds` (= `copy_seconds + compare_seconds`), `copy_seconds`, `compare_seconds`, `norm: float | None`, `device: str`. On MPS `before_update` does wait, copy pieces, wait; `after_update` does wait, `_group_norm_fp32`. Layout check: every parameter's `device.type == device`. Allocation via `torch.zeros` for segments, `torch.empty` for partials, after `weight_update_budget`.

- [ ] **Step 1: Failing tests** (all `@needs_mps` except the first)

```python
def test_construction_on_an_unsupported_device_is_refused(): ...   # device "cuda" with CPU params → weight_update_device

@needs_mps
def test_mps_zero_learning_rate_and_dormant_parameters_give_zero(): ...   # lr 0 and a parameter with no grad: norm == 0

@needs_mps
def test_mps_non_finite_is_unavailable(): ...   # inf, nan, a change of 1e20 → norm is None

@needs_mps
def test_mps_measurement_changes_no_training_state():
    # tiny GPT on MPS, one batch: snapshot parameters, grads, every optimiser state tensor (exp_avg,
    # exp_avg_sq, step), torch.get_rng_state(), torch.mps.get_rng_state() and the run's batch generator
    # before and after each of before_update and after_update (test-only .cpu() clones, taken outside
    # the dispatch log); assert torch.equal for all, and unchanged _version and data_ptr() for every
    # parameter, gradient and state tensor (design review).

@needs_mps
def test_mps_measurement_moves_only_the_partials():
    # TorchDispatchMode logging ops whose tensor arguments and results span devices:
    # before_update logs nothing; after_update logs exactly one aten._to_copy of 4 * groups bytes.
    # Also log every aten._local_scalar_dense on a non-CPU tensor (.item(), float()): the
    # two-device rule does not see them (probed in the design review); assert none.

@needs_mps
def test_mps_budget_is_checked_before_allocating(monkeypatch): ...   # a too-large fake count: torch.zeros patched to fail if called

@needs_mps
def test_mps_allocation_failure_is_weight_update_memory(monkeypatch): ...   # torch.zeros raises RuntimeError("MPS backend out of memory")

@needs_mps
def test_mps_off_path_waits_nowhere(monkeypatch): ...   # count torch.mps.synchronize in a training_step without measurement: 0 from weight_updates
```

- [ ] **Step 2: Fail.** **Step 3: Implement.** Waits use `timing.synchronise(device)` only when `device == "mps"`; read each clock after its wait returns. **Step 4: Pass** (MPS tests run on this Mac under the shared lock; check they skip under `scripts/server-tests-py313.sh` only if MPS is absent there). **Step 5: Commit.**

### Task 1.4: exclusive phases

**Files:**
- Modify: `server/modellab/training/timing.py` (`PHASES` gains `"weight_measurement"` after `"optimiser"`; `PhaseTiming.measure` keeps a stack and pauses the enclosing phase)
- Test: `server/tests/test_training_phases.py` (or the existing timing test file; grep `PHASES` in `server/tests`)

**Interfaces:**
- Produces: phase rows whose `seconds` holds the new key; nested `measure` calls never double count.

- [ ] **Step 1: Failing test** `test_phase_timing_nested_phase_is_exclusive`: a fake `perf_counter` stepping 1 s per call; `with measure("optimiser"): with measure("weight_measurement"): pass`; assert optimiser and weight_measurement seconds sum to the outer span and `other` is unchanged; and that an un-nested phase takes exactly two clock readings and two waits, as now. Update every test that compares `PHASES` or a phase row's keys exactly: `server/tests/test_phase_timing.py` asserts the key set and `all(duration > 0 ...)`, which the new key (0 when off) breaks: keep `> 0` for the others and assert `== 0` for it.
- [ ] **Step 2–4: Fail, implement, pass on both Pythons.** **Step 5: Commit.**

Phase 1 review: the reviewer reverts each piece (drop a group, skip the zero padding, double count a nested phase, add a `.cpu()` of a parameter) and sees a test fail.

---

## Phase 2: run path, rows, estimates and fleet

### Task 2.1: wiring and rows

**Files:**
- Modify: `server/modellab/training/loop.py` (`update_weights` and `training_step` unchanged; `train_gpt` builds the measurement after `measure` is known, as `WeightUpdateMeasurement(optimiser, ctx.device, measure=measure)`, and adds `weight_update_device`, `weight_update_copy_s`, `weight_update_compare_s` beside the existing fields)
- Modify: `server/modellab/fleet/schemas.py` (`_TYPED_NUMBERS` gains `weight_update_copy_s`, `weight_update_compare_s`)
- Test: `server/tests/test_weight_update_measurements.py`

- [ ] **Step 1: Failing tests:** `test_step_rows_carry_exactly_the_documented_fields` (exact key sets on, off; `weight_update_device == "cpu"`; `copy_s + compare_s == measure_s` to 1e-12); extend the CPU bit-for-bit test to assert a measured run's phase rows have `weight_measurement > 0` and an unmeasured run's `== 0`; `test_off_enters_no_measurement_phase_and_adds_no_wait`: a phases-on, measurement-off run records every phase entered and every `timing.synchronise` call: no `weight_measurement`, exactly two waits per entry.
- [ ] **Step 2–4.** **Step 5: Commit** the three paths.

### Task 2.2: estimates, peak and fleet

**Files:**
- Modify: `server/modellab/kinds/memory.py` (`gpt_training_peak(..., extra_bytes=0, extra_allowance_bytes=0, mps=False)`; the allowance added after the margin and reported as `extra_allowance`)
- Modify: `server/modellab/fleet/run_limits.py` (`training_peak` uses `weight_update_bytes(parameters, device)`: payload, scratch and host scratch as `extra_bytes`, the allowance as `extra_allowance_bytes`)
- Modify: `server/modellab/kinds/routes.py` (nothing beyond what `weight_update_budget` now returns; check), `server/modellab/fleet/received.py` (`_RELAYED` gains `weight_update_device`)
- Modify: `server/modellab/kinds/gpt_kind.py` (field help for `measure_weight_updates`: "Choose the CPU or mps and a model whose extra measurement arrays fit within 64 MiB.")
- Modify: `server/tests/training_peak_memory.py` (request key `measure_weight_updates` builds the real `WeightUpdateMeasurement` and passes it to `training_step`)
- Test: `server/tests/test_estimate_training_peak.py`, `server/tests/test_fleet_peer_runs.py`, `server/tests/test_weight_update_measurements.py`

- [ ] **Step 1: Failing tests:** `test_the_weight_update_measurement_is_counted_as_the_check_counts_it` extended for `device="mps"` (extra = before + scratch + host; allowance after margin); `test_estimate_on_mps_shows_the_allowance` (estimate route, MPS forced by monkeypatch, `weight_update_measurement` holds the four keys); a sent run with the setting to a peer that resolves `cuda` is refused with `weight_update_device` and its words relayed.
- [ ] **Step 2–4.** **Step 5: Commit.**

### Task 2.3: the real path on MPS

**Files:**
- Test: `server/tests/test_weight_update_mps_runs.py` (new, all `@needs_mps`; the builder takes the shared model-runs lock around the `pytest` command, not in the test)

- [ ] **Step 1: Tests (they should pass once 2.1 and 2.2 are in; write them first and run them):**
  - `test_mps_measurement_matches_fp64_on_the_same_weights`: tiny run, `device: "mps"`, `checkpoint_interval: 1`, `save_initial`, 4 steps; for each step `k` the row's norm against the FP64 norm of saved steps `k-1` and `k` (tied `head.weight` skipped), within `mps_error_bound`; `weight_update_device == "mps"`.
  - `test_auto_on_mps_is_measured_on_mps`: `device: "auto"`, width 384, layers 1, 2 steps.
  - `test_a_parameter_spanning_two_segments_is_measured`: vocabulary 8,192 (needs a tokeniser of that size from the existing fixtures; if none, build the pure-function case in 1.1 only and say so in the review), width 384.
  - `test_mps_clipping_and_weight_decay_are_inside_the_movement`: clip 0 against 1 and decay 0 against 0.1, each within the bound of its own FP64 reference.
  - `test_mps_continue_replaces_rows_after_the_last_full_save`: the CPU continue test parametrised over `cpu` and `mps`.
  - `test_continue_on_another_device_records_each_device`: CPU for 2 steps, stop, continue with `device: "mps"`.
- [ ] **Step 2: Run on this Mac under the lock; record the load average in the commit message.** **Step 3: Commit.**

---

## Phase 3: screens and words

### Task 3.1: fixture and drift test

**Files:**
- Create: `web/src/features/microscope/metrics/fixtures/weightUpdateScope.json` (written by a server test: `{"mps_group_values": 1024, "mps_relative_bound": 3.058e-05, "mps_change_floor": 1.08e-19, "mps_change_ceiling": 1.84e19}`, the last two `2**-63` and `sqrt(fp32 max)` rounded as the server writes them)
- Test: a server test that regenerates and compares it; `web/src/features/microscope/metrics/weightUpdateScope.test.ts` that the panel's words use it.

### Task 3.2: Microscope panel

**Files:**
- Modify: `web/src/features/microscope/metrics/TrainingMeasurementsPanel.tsx`, `web/src/api/types/hardware.ts` (`weight_update_device?: "cpu" | "mps"`, `weight_update_copy_s?`, `weight_update_compare_s?`), `web/src/features/fleet/remoteRows.ts` (keeps `weight_update_device` when `"cpu"` or `"mps"`, and the two times; design review: otherwise a sent MPS run reads "(CPU, FP64)" on the control lab)
- Test: `remoteRows.test.ts` (an MPS row keeps its device; another string is dropped)
- Test: `TrainingMeasurementsPanel.test.tsx`

- [ ] Tests: the list reads "(MPS, FP32)" and "(CPU, FP64)"; a row without the device reads "(CPU, FP64)"; the chart note gives the MPS precision sentence with "0.0031%" only when an MPS row is present; the empty state's words; `NumericRows` has the three new rows; the "How the measurement was made" detail draws a `ProcessFlow` of five boxes (MPS) or three (CPU) with a table twin, and nothing when no row is selected; keyboard reaches the detail.

### Task 3.3: Train and Where time goes

**Files:**
- Modify (design review): `web/src/api/types/events.ts` (`RunPhaseRow.seconds` has `weight_measurement?` optional), `phaseTimings.ts` `totalPhases` (sums the key only over intervals that have it, with the steps they cover; never `NaN`), `web/src/features/runs/trainingFlow.ts` (the "Updating weights" box's share is `optimiser + weight_measurement`, with a second figure for the measurement only when recorded), regenerate `web/src/features/runs/trainingFlowFixture.json` through `server/tests/test_training_flow_fixture.py`, `docs/storage-and-timing.md` (the list of phases)
- Test: `trainingFlow.test.ts` (old rows without the key, new rows, a run whose intervals mix both: no `NaN`, shares add up), `WhereTimeGoes.test.tsx` (all old, all new, mixed: row labelled with its steps, the old note said of the earlier steps)
- Modify: `web/src/content/controls/train.ts` and regenerate `web/src/content/controls/registry/train.json` the way its drift test says; `web/src/features/train/MemoryEstimate.tsx` (an "Measurement allocator allowance" part, `series` reusing the measurement's style with the words "allowance"); `web/src/api/types/kinds.ts`; `web/src/features/runs/phaseTimings.ts`, `WhereTimeGoes.tsx`, `web/src/api/types/events.ts`
- Test: `MemoryEstimate.test.tsx`, the phase tests, `WhereTimeGoes` tests.

- [ ] Tests: the range words name cpu, mps and the CUDA refusal; the allowance part appears only with `allocator_allowance_bytes`; a phase row with `weight_measurement` shows the new row and no old note; one without shows the old note.

### Task 3.4: glossary and the end-to-end check

**Files:**
- Modify: `docs/glossary.md` (new: FP64 (float64, double precision); Rounding error bound; Subnormal number (flushed to zero); Synchronisation point (device wait); Allocator allowance; Round to nearest; rewrite Weight movement)
- Modify: the existing Microscope e2e spec (fixture-driven: an MPS row shows its device words at 1440 and 390 px, no page scroll)
- Run: `cd server && uv run --offline pytest -q tests/test_docs.py`; the e2e spec alone with `MODELLAB_E2E_PORT` set (never 8321 or 8399).

---

## Phase 4: real measurements, guide and current state (quiet machine)

### Task 4.1: the profile

**Files:**
- Create: `server/tests/weight_update_profile.py` (not collected; fresh process per case; prints one JSON line per case)

- [ ] Run under the shared lock with the quiet-machine rule of the spec (1-minute load below 2.0 before and after each pair, pairs above it retaken; the record says the owner's lab could not be checked). Sizes: presets tiny, small, medium and one of about 10.8 million parameters; CPU at 1 and 4 threads and MPS; one discarded warm-up, seven alternating pairs of 40 updates, updates 6 to 40 kept.
- [ ] Record: medians and 10th/90th percentiles of update time, paired change, `copy_s` and `compare_s`, setup time, MPS live and driver memory and footprint growth, the largest same-weights relative difference, CPU and MPS same-seed norms at steps 1 and 10 with their relative difference (labelled observed).
- [ ] Re-check the peak estimate: `training_peak_memory.py` with `measure_weight_updates` on MPS for at least six configurations including one segment, several, the 64 MiB edge and a model of many small layers; the estimate must be at or above every footprint and driver peak. If it is not, raise the allowance in `kinds/memory.py` with the measurement in its docstring, and rerun task 2.2's tests.

### Task 4.2: guide, current state, citation

**Files:**
- Modify: `docs/read-training-measurements.md` (section "On Apple's graphics processor": the precision sentence, the four waits, the memory table, the measured profile figures with machine, date and load; the manual FP64 re-check command), `docs/CURRENT-STATE.md` (weight movement measured on CPU and MPS, refused on CUDA, what was measured), the ledger row (coordinator), `lab-7eh` item 8 stays open.
- Read Higham, *Accuracy and stability of numerical algorithms*, section 4.2 (summation error bound) from a copy the owner provides or a local library; quote it with the date read. If none is available offline, the guide states the bound's derivation in its own words without the citation and says so.

Phase 4 review: a second agent reruns one profile case and the parity test on this Mac and compares.
