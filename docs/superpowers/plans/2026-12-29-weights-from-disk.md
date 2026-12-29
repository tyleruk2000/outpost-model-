# Memory and disk: saved GPT weights read from their file, implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Load a saved GPT for Explore and Chat on this Mac's CPU without a second copy of its weights, and, where it is safe, straight from its verified step file through a private memory mapping; then measure the three loads on the person's own model and teach what disk can and cannot do.

**Architecture:** Phase 1 changes `_rebuild` in `kinds/gpt_kind.py` to build the model on the meta device and adopt the saved tensors (`assign=True`). Phase 2 adds `kinds/mapped_weights.py` (eligibility, a per-disk probe in a child, a `map_if` decider) and one keyword to the existing verified reader in `training/loop.py`, so the mapping is of the very descriptor that was checked. Phases 3 to 5 add a bench of fresh child processes, a lesson screen and the recorded evidence.

**Tech Stack:** Python 3.13+ server (FastAPI, PyTorch 2.15.0, `psutil`, standard-library `mmap` and `ctypes`), React and TypeScript web app, Vitest, Playwright.

**Spec:** `docs/superpowers/specs/2026-12-29-weights-from-disk-design.md` (read it first: its measurement tables are the evidence every threshold here comes from).

## Global Constraints

- No new dependency; no Accelerate, DeepSpeed or safetensors; nothing connects out.
- Never edit a file named in any `runtime/*/source-hashes.json` (among them `server/modellab/training/worker.py`, `kinds/gpt2_kind.py`, `training/custody.py`, `training/auxiliary.py`); `python3 scripts/relock.py --check` reports every lock unchanged after each task.
- Mapping only when: device `cpu`, `sys.platform == "darwin"`, PyTorch's default mapping option is `MAP_PRIVATE` at the moment of the decision, the descriptor's `st_dev` and the data folder's equal that of the loaded PyTorch library (`torch._C.__file__`) and `diskutil` reports that disk internal, fixed and not a disk image, the per-disk probe passed this server run, the file starts with `PK\x03\x04`, and `MODELLAB_MAPPED_WEIGHTS` is not `0`. Refusal words exactly as the spec's eligibility table.
- A mapped adapter returns a result only if its file's version held around the computation (the spec's "Checking the file while the weights are in use"): a hole punch reaches a private mapping on this Mac (measured by the design review), so the in-use check is not optional.
- Parity is bit-identical (`torch.equal` on float32 scores) against the ordinary path, never "close".
- Tests that need macOS's private-mapping behaviour, `hdiutil` or memory readings skip elsewhere with a stated reason (`server/tests/prerequisites.py`); they never fail for that reason. Mechanism tests run on Linux too.
- Run server tests on the Mac's Python and again with `scripts/server-tests-py313.sh <paths>`.
- Teaching text: British spelling, sentence case, plain words, only what was measured or what the code does; new terms in `docs/glossary.md`.
- Commit with explicit paths, small steps, tests green. Ports: never 8321 or 8399; end-to-end runs set `MODELLAB_E2E_PORT`.

## Review Focus

1. A tied checkpoint whose saved `head.weight` differs from `tok_emb.weight` (an edited file): the person expects the same answer as today; the new paths must fall back, not silently use the embedding.
2. The step's name replaced between the reader's check and its load: the model must be the checked file's, and the version must report the change.
3. A step in a named location or the archive on another disk, or a data folder on an external disk: never mapped (a detached mapped disk kills the server with `SIGBUS`, measured).
4. A run deleted, retained away, archived or retrained while its mapped adapter is cached: the adapter is forgotten and its storage released; a request in flight still finishes with the old, verified numbers.
5. A second load of the same descriptor (the shared `/dev/fd` offset on macOS): must succeed; two threads loading one step at once: both succeed.
6. A hole punched in a mapped step's file (`fcntl(F_PUNCHHOLE)`): no result computed after it is returned; the adapter is forgotten; deleting the file is not mistaken for a change.
7. Every direct read of a mapped model's weights (not through a module call) calls `check_backing`.

---

## Phase 1: no second copy (one builder, one reviewer)

### Task 1.1: rebuild by adopting the saved tensors

**Files:**
- Modify: `server/modellab/kinds/gpt_kind.py` (`_rebuild`, about lines 1089 to 1106)
- Test: `server/tests/test_gpt_rebuild_no_copy.py` (new)

**Interfaces:**
- Produces: `_rebuild(saved: dict, tokeniser: Tokeniser, device: str, checkpoint: Path) -> GPTAdapter` (signature unchanged) and `_adopt(saved_model: dict, config: GPTConfig) -> GPT | None` (None means "use the ordinary path"), used again by phase 2.

- [ ] **Step 1: Write the failing tests.** A helper `_saved(config, *, tie=True, full=False)` builds a model with the lab's `GPT`, `make_optimiser` and one `training_step` on random ids (seeded), and returns the dict `save_checkpoint` would hold, round-tripped through `torch.save` and `torch.load` into a `BytesIO`. `_ordinary(saved)` reproduces today's path (`GPT(...)` then `load_state_dict`). Tests:
  - `test_adopted_model_scores_equal_the_ordinary_path_to_the_bit` parametrised over tied, untied, `use_position=False`, `use_layer_norm=False`, `use_mlp=False`, `use_residual=False`, snapshot and full: `torch.equal(adopted(prompt)[0], ordinary(prompt)[0])` for ids `range(1, 17)`; and `[s["token"]["id"] for s in generate(..., seed=3, max_new_tokens=12)]` equal with `use_cache` True and False.
  - `test_tied_model_shares_one_parameter`: `model.head.weight is model.tok_emb.weight`; untied: `data_ptr()` differ.
  - `test_no_meta_tensor_is_left`: no `p.is_meta` among parameters and buffers.
  - `test_tied_file_with_a_different_head_falls_back`: set `saved["model"]["head.weight"] = head.clone() + 1`; `_adopt` returns None and `_rebuild`'s scores equal `_ordinary`'s.
  - `test_float16_weight_falls_back`: one tensor `.half()`; `_adopt` returns None; scores equal `_ordinary`'s.
  - `test_rebuild_does_not_advance_the_global_generator`: `torch.get_rng_state()` equal before and after.
  - `test_adopted_model_matches_the_ordinary_flags`: `model.training` False and every parameter's `requires_grad` and `dtype` equal to the ordinary path's (measured by the design review: True and float32 both ways, since `assign` keeps the module's `requires_grad`).
- [ ] **Step 2: Run them to see them fail.** `cd server && uv run --offline pytest -q tests/test_gpt_rebuild_no_copy.py` — expected: the tie and fallback tests fail (`_adopt` undefined).
- [ ] **Step 3: Implement `_adopt` and use it in `_rebuild`.** Build `GPT(config)` inside `torch.device("meta")` under the existing `GLOBAL_RNG_LOCK` and `fork_rng`; return None unless every saved tensor is `torch.float32` and contiguous and, with `tie_weights`, `saved_model["tok_emb.weight"].data_ptr() == saved_model["head.weight"].data_ptr()`; `load_state_dict(saved_model, strict=True, assign=True)`; re-tie with `model.head.weight = model.tok_emb.weight`; raise `LabError("checkpoint_unreadable", ...)` (today's words) if any tensor is still meta. `_rebuild` uses `_adopt`, else today's code; then `.to(device).eval()` as now.
- [ ] **Step 4: Run the new tests and their neighbours.** `uv run --offline pytest -q tests/test_gpt_rebuild_no_copy.py tests/test_gpt_kind.py tests/test_registry.py tests/test_sampling.py` (and any `grep -l "_rebuild\|load_verified_gpt" tests/`), then the same paths with `scripts/server-tests-py313.sh`. Expected: all pass.
- [ ] **Step 5: Commit.** `git add server/modellab/kinds/gpt_kind.py server/tests/test_gpt_rebuild_no_copy.py` and commit "GPT rebuild adopts the saved tensors: no second copy of the weights (lab-xtv phase 1)".

---

## Phase 2: mapped weights for Explore and Chat on this Mac (one builder, one reviewer)

### Task 2.1: the reader maps the descriptor it checked

**Files:**
- Modify: `server/modellab/training/loop.py` (`read_checkpoint_with_version`)
- Test: `server/tests/test_checkpoint_mapped_read.py` (new)

**Interfaces:**
- Produces: `read_checkpoint_with_version(path, *, max_checkpoint_bytes=None, expected_version=None, map_if: Callable[[os.stat_result, int], bool] | None = None, on_map_failed: Callable[[Exception], None] | None = None)`; `map_if(node, fd)` is called once, after the size check, with the descriptor's `fstat` and number. Return value unchanged. With both left out the function runs exactly today's statements (the locked worker and every other caller depend on it).

- [ ] **Step 1: Failing tests** (run on Linux and macOS; they call the reader with `map_if=lambda node, fd: True`):
  - `test_mapped_read_equals_the_ordinary_read`: every tensor `torch.equal`, same keys, same version.
  - `test_mapped_tensors_are_backed_by_the_file` (macOS only; skip elsewhere with "needs macOS's proc_pid_rusage"): in a fresh child, the footprint added by the mapped read of a Medium snapshot is under 25 % of its weights' bytes. (Design review: in PyTorch 2.15.0 `UntypedStorage.filename` is a property, not a method, and it is `None` for the tensors `torch.load(mmap=True)` returns, which are slices of one mapped storage, so it cannot be used.)
  - `test_name_replaced_after_the_check_maps_the_checked_file`: `map_if` replaces the path with another valid step (`os.replace`) before returning True; the loaded weights equal the first file's; and with `expected_version` given, the reader raises `input_evidence_mismatch` ("The selected checkpoint changed while it was being read.") because the descriptor's ctime changed.
  - `test_two_mapped_reads_of_one_descriptor`: a `map_if` that itself calls `torch.load(f"/dev/fd/{fd}", mmap=True, ...)` once first; the reader's own load still succeeds (the `lseek` to 0).
  - `test_two_threads_read_one_step`: two threads call the reader on the same path with `map_if` true at once (a barrier inside `map_if`); both results equal the ordinary read.
  - `test_without_map_if_nothing_changes`: `torch.load` is called with the stream (patched spy), never with a path.
  - `test_mapped_read_error_falls_back_on_the_same_descriptor`: patch the mapped `torch.load` to raise `RuntimeError("x")`; the result equals the ordinary read and `map_if`'s owner can see the failure through a second callback `on_map_failed(error)` (add it as a keyword with the same default None).
- [ ] **Step 2: Run to see them fail.** `uv run --offline pytest -q tests/test_checkpoint_mapped_read.py`.
- [ ] **Step 3: Implement.** Inside the existing `with open(...)` block, after the size check: if `map_if` and `map_if(node, stream.fileno())`: `os.lseek(fd, 0, os.SEEK_SET)`, `torch.load(f"/dev/fd/{fd}", map_location="cpu", weights_only=True, mmap=True)`; on `RuntimeError`/`ValueError` that is not a memory error, call `on_map_failed`, `stream.seek(0)` and read as now. Every existing `except` stays as it is.
- [ ] **Step 4: Run** the new file and `tests/test_snapshots.py tests/test_runs_api.py tests/test_training_loop.py` (and `grep -l read_checkpoint tests/`), on both Pythons.
- [ ] **Step 5: Commit** `server/modellab/training/loop.py server/tests/test_checkpoint_mapped_read.py`.

### Task 2.2: eligibility and the per-disk probe

**Files:**
- Create: `server/modellab/kinds/mapped_weights.py`
- Test: `server/tests/test_mapped_weights_eligibility.py`, `server/tests/test_mapped_weights_probe.py`

**Interfaces:**
- Produces: `@dataclass(frozen=True) class Eligibility: mapped: bool; reason: str | None`; `eligibility(node: os.stat_result, fd: int, device: str, data_dir: Path) -> Eligibility`; `internal_disk(st_dev: int) -> bool` (the PyTorch library's `st_dev` and `diskutil info -plist` of its mount point, cached per `st_dev` per process, 10 s limit, any failure false); `volume_probe(data_dir: Path) -> bool` (cached per `st_dev` per process; `_reset_probe_cache()` for tests); `class Decider` with `__call__(node, fd) -> bool` (keeps `os.dup(fd)` when it maps), `on_map_failed(error)`, attributes `decision: Eligibility | None` and `kept_fd: int | None`; `REASONS: dict[str, str]` holding the spec's exact words, keys `off`, `cuda`, `mps`, `platform`, `mmap_option`, `other_disk`, `probe`, `format`, `failed`.

- [ ] **Step 1: Failing tests (eligibility, run everywhere, platform and device patched):** one test per row of the spec's table, in order, asserting the exact reason string and that earlier rows win (for example `MODELLAB_MAPPED_WEIGHTS=0` with device `mps` gives the `off` reason); `test_linux_is_refused_for_real` with `pytest.mark.skipif(sys.platform == "darwin", reason="checks the refusal on a non-macOS system")`; `test_other_disk_is_refused` with a fake `st_dev`; `test_non_zip_file_is_refused` with a file written by `torch.save(..., _use_new_zipfile_serialization=False)`; `test_pytorch_maps_privately`: `torch.serialization.get_default_mmap_options() == mmap.MAP_PRIVATE`; `test_shared_mapping_option_is_refused`: inside `torch.serialization.set_default_mmap_options(mmap.MAP_SHARED)`, eligibility gives `mmap_option`; `test_internal_disk_needs_diskutil_to_say_internal_and_fixed` (diskutil's plist patched: removable, ejectable, "Disk Image", no answer, a time-out: each false).
- [ ] **Step 2: Failing tests (probe, macOS only; skip elsewhere with "needs macOS's private-mapping behaviour"):** `test_probe_passes_on_the_data_disk` (a `tmp_path` data folder; returns True; the probe folder is empty afterwards); `test_probe_checks_an_untouched_page_and_the_punch` (the child's report names page 200 untouched before the change, the mapping is `ACCESS_COPY`, and the punched file's version changed); `test_probe_fails_when_the_punch_is_refused` (`fcntl` patched to raise `OSError(ENOTSUP)`: False); `test_probe_runs_once_per_disk` (child start counted); `test_probe_child_killed_fails_safely` (patch the child to `os.kill(os.getpid(), signal.SIGBUS)`; returns False; this process carries on); `test_stale_probe_folder_is_swept`; and, with `needs_hdiutil`, `test_disk_image_reports_its_own_device` (a 64 MB APFS image as `test_retention_full_disk.py` makes it: its `st_dev` differs from the PyTorch library's, measured by the design review as 16777243 against 16777231, `internal_disk` is false for it, and eligibility gives `other_disk`).
- [ ] **Step 3: Run to see them fail.**
- [ ] **Step 4: Implement** as the spec's "Eligibility" and "The volume probe" sections (two probe files: write and truncate on one, `F_PUNCHHOLE` on the other; the child maps with `ACCESS_COPY` and reads a touched and an untouched page). The probe child is `subprocess.run([sys.executable, "-B", "-P", "-c", CHILD], pass_fds=(fd,), timeout=10, ...)` with a one-line handshake on its standard input and output; no PyTorch import in the child. The probe file lives in `<data>/memory-and-disk/probe/` and is removed in a `finally`.
- [ ] **Step 5: Measure the probe's time** on this Mac (ten runs, load average beside) and set the child's limit to at least ten times the slowest, recorded in a comment with the date. Run both test files on both Pythons.
- [ ] **Step 6: Commit** the module and the two test files.

### Task 2.3: GPT kind loads mapped where eligible, and says so

**Files:**
- Modify: `server/modellab/kinds/gpt_kind.py` (`GPTKind.load`, `GPTAdapter.describe`, `GPTAdapter.check_backing` and the methods that read weights without a module call), `server/modellab/kinds/mapped_weights.py` (`Backing`), `server/modellab/kinds/base.py` (`ArchInfo`), each direct `adapter.model` call site that reads weights (`grep -rn "adapter\.model\b" server/modellab`; list them in the as-built notes), `scripts/environment_variables.py` and the `docs/environment-variables.md` it writes
- Test: `server/tests/test_gpt_kind_mapped_load.py` (new)

**Interfaces:**
- Consumes: `_adopt` (task 1.1), the `map_if`/`on_map_failed` keywords (task 2.1), `Decider` (task 2.2).
- Produces: `GPTAdapter.weights_backing: dict` `{"mapped": bool, "reason": str | None, "file_bytes": int}`; `ArchInfo["weights_backing"]` (`NotRequired`).

- [ ] **Step 1: Failing tests** (fixture run in `tmp_path` made by the existing test helpers that make a GPT run with saved steps; `volume_probe` patched True and platform patched to darwin where the test is about the kind, not the probe):
  - `test_explore_load_is_mapped_and_identical`: `registry.read_step(..., device="cpu", cached=True)`; `weights_backing["mapped"] is True`; the adapter's `forward` scores and `generate` ids equal those of a load with `MODELLAB_MAPPED_WEIGHTS=0`, to the bit; same tokeniser JSON.
  - `test_reason_is_in_describe`: `describe()["weights_backing"]["reason"]` is the exact `off` reason when turned off.
  - `test_archived_step_is_not_mapped` (an archive fixture as the storage tests make one, on a fake `st_dev`): `other_disk` reason; scores equal.
  - `test_unlinked_file_keeps_answering`: unlink the step after load; `forward` still equals.
  - `test_each_deletion_path_releases_the_mapping`: parametrised over run deletion, retention apply, archive move, reset and a retrain's `forget_adapters`: a `weakref.ref(adapter.model)` is dead after the path and `gc.collect()`. If one path does not call `forget_adapters`, stop and report it rather than adding a call to a locked file.
  - `test_mps_and_cuda_loads_are_not_mapped`: device patched; reasons exact; with `needs_mps`, one real MPS load for the `mps` reason.
  - `test_hole_punch_is_caught_in_use` (macOS, skip elsewhere with "needs macOS's F_PUNCHHOLE"): punch the mapped step's file; the next `forward` raises `checkpoint_changed`, the adapter is forgotten (weakref dead after `gc.collect()`), and the next `read_step` loads the new version; a `generate` stream started before the punch ends with the error and yields no step computed after it; `embedding_table()` after a punch raises.
  - `test_times_changed_by_hand_are_refused`: `os.utime` on the mapped file (link count unchanged): the next `forward` raises.
  - `test_deleted_file_is_not_a_change`: unlink the mapped file; `forward` still answers with the original scores.
  - `test_every_direct_weight_read_is_checked`: for each call site in the as-built list, a mapped adapter whose `check_backing` is patched to raise makes the route return `checkpoint_changed` (one parametrised test).
  - `test_in_memory_check_makes_no_system_call`: `os.fstat` patched to fail; an in-memory adapter's `forward` works.
- [ ] **Step 2: Run to see them fail.**
- [ ] **Step 3: Implement.** `GPTKind.load` creates a `Decider(device, data_dir)` and passes it as `map_if` and `on_map_failed`; builds with `_adopt` (a mapped load whose `_adopt` returns None is rebuilt in memory with the reason "The saved weights could not be used in place; they were copied into memory." added to `REASONS` as `adopt` and to the spec's table in the as-built notes); sets `weights_backing`; when mapped, wraps the `Decider`'s kept descriptor in a `Backing` (closed by `weakref.finalize` on the adapter) and registers its pre- and post-hooks on every module (`model.modules()`). Describe `MODELLAB_MAPPED_WEIGHTS` in `scripts/environment_variables.py` (in the group that fits: it is read at each eligible load, not only at start-up; who: the person who starts the lab) and run `python3 scripts/environment_variables.py`; `tests/test_environment_variables.py` must pass.
- [ ] **Step 4: Run** the new file, `tests/test_registry.py`, `tests/test_environment_variables.py`, the Chat and Explore route tests that compare whole replies of `describe()` (`grep -ln "describe\|arch_info\|ArchInfo" tests/`), on both Pythons; `python3 scripts/relock.py --check`.
- [ ] **Step 5: Commit** the paths named above.

---

## Phase 3: the bench (one builder, one reviewer)

### Task 3.1: memory readings shared by tests and the bench

**Files:** Create `server/modellab/memory_readings.py`; modify `server/tests/training_peak_memory.py` to import from it. Test: `server/tests/test_memory_readings.py`.

**Interfaces:** `footprint() -> tuple[int, int] | None` (now, lifetime peak; None off macOS); `rss() -> int`; `reading() -> dict` with keys `rss`, `footprint`, `footprint_peak`.

- [ ] Tests: on macOS `footprint()` returns two positive ints with peak ≥ now; elsewhere None (skip reason for the macOS test: "needs macOS's proc_pid_rusage"). `training_peak_memory.py`'s output keys unchanged (its existing test `test_fleet_sent_run_limits.py`'s opt-in still imports it).
- [ ] Run, both Pythons; commit.

### Task 3.2: the bench child

**Files:** Create `server/modellab/memory_disk/__init__.py`, `server/modellab/memory_disk/worker.py`. Test: `server/tests/test_memory_disk_worker.py`.

**Interfaces:** run as `python -B -P -m modellab.memory_disk.worker` with the step's descriptor inherited (`pass_fds`) and one JSON request on standard input after the ready byte (`child_exchange` as the edge bench uses it): `{"fd": int, "method": "ordinary" | "no_second_copy" | "mapped", "prompt_ids": [int], "new_tokens": 64, "replies": 3, "expected_version": [int, ...]}`; one JSON report: `version_ok`, `load_ms`, `first_forward_ms`, `tokens_per_second` (list), `scores_sha256`, `reply_ids`, `readings` (`after_warm_up`, `after_load`, `after_first_forward`, `after_replies`, each a `reading()`), `tied`, `error` or None. The child never opens a path other than `/dev/fd/<fd>` and never reads `data_dir`.

- [ ] Tests (fixture step file, CPU, seconds): each method's `scores_sha256` equal across the three; `version_ok` False when the file is replaced before the child starts (the child `fstat`s its descriptor against `expected_version`); the warm-up happens before `after_warm_up`; the mapped method in the child refuses (`error` with the `platform` reason) off macOS rather than mapping; a child given a closed descriptor reports `error`, never a traceback.
- [ ] Run, both Pythons; commit.

### Task 3.3: host, service, store and routes

**Files:** Create `server/modellab/memory_disk/host.py`, `service.py`, `store.py`, `routes.py`; modify `server/modellab/app.py`, `server/modellab/deletion_kinds.py`, `server/modellab/reset_data.py`, Storage's listing (as the edge bench was added: follow `edge-bench` through `grep -rn "edge-bench\|edge_bench" server/modellab`), `server/modellab/source/excerpts.py` (excerpts `mapped_read` around the `map_if` branch in `training/loop.py`, `no_second_copy` around `_adopt`). Tests: `server/tests/test_memory_disk_service.py`, `test_memory_disk_routes.py`, `test_memory_disk_storage.py`.

**Interfaces:** routes under `/api/memory-and-disk` exactly as the spec's "Server pieces"; `bench.json` version 1 exactly as the spec; repetitions 3, alternating methods (ordinary, no second copy, mapped, then again), start-up limit 120 s per child, a whole-bench limit measured by the builder (record: the largest shape's three methods × 3 on this Mac, × 3 for margin, stated in a comment with the date and load).

- [ ] Tests with a fake child: progress by method and repetition; Stop kills the child's process group and keeps nothing; a second bench while one runs is refused (409, busy words); a private run without `confirm_private` is refused as Speed, size and quality refuses it; a child that never becomes ready ends with the start-up limit in words; a failed method is recorded with its reason and the others kept; `bench.json` over 64 KiB is refused; the 21st bench removes the oldest; deletion kind `memory-disk-bench` removes one bench; reset removes `<data>/memory-and-disk/`; Storage counts it; `GET /overview` starts no child and contacts nothing (patched `subprocess` and socket).
- [ ] One real bench of a Tiny fixture run on the CPU (seconds).
- [ ] Opt-in memory test as the spec's "Memory (opt-in, macOS)"; first measure Medium's ordinary against no-second-copy peak difference and set that test's margin from it, recorded in a comment.
- [ ] Fixture: `web/src/features/memoryDisk/memoryDiskFixture.json` written by a server test from the Tiny bench, with a drift test that regenerates and compares.
- [ ] Run the new tests and `tests/test_storage*.py tests/test_reset*.py tests/test_deletion*.py` (the files those greps name), both Pythons; `relock --check`; commit.

---

## Phase 4: the screen (one builder, one reviewer)

### Task 4.1: the lesson page

**Files:** Create `web/src/features/memoryDisk/` (`MemoryDiskScreen.tsx`, `memoryDiskApi.ts`, `memoryDiskMath.ts` (medians and ranges from raw rows, the moments-per-update arithmetic), `placesFlow.ts` (section 2's `example` record), `loadFlow.ts` (section 4's three lanes from a bench record), `MemoryDiskScreen.test.tsx`, `memoryDiskMath.test.ts`, `placesFlow.test.ts`, `loadFlow.test.ts`, `memoryDisk.css`); modify `web/src/app/nav.ts`, the router, `web/src/features/map/patterns.ts` (a card for this lesson, status `runs`), `docs/glossary.md` (the spec's new entries, Hole punching among them; widen Memory mapping).

**Interfaces:** consumes the routes of task 3.3 and the fixture; `ProcessFlow`, `TableScroll`, `StateViews`, `GlossaryTerm`, `CodeExcerpt` from the shared layer.

- [ ] Tests first: every state in the spec's "States" list renders its words; medians and ranges recomputed from fixture rows equal the table's text; "identical to the bit" only when all three SHA-256 are equal, otherwise the first differing method named; a refused mapping shows the exact server reason and two methods; the training section's bytes per update equal `adamw_moment_bytes` from the estimate; `loadFlow` boxes come only from the record (a test that every box id has a matching raw figure); `placesFlow`'s numbers are recomputed by its test. No request is made when a help panel opens.
- [ ] Implement sections 1 to 9 of the spec in order, with tokens only.
- [ ] `pnpm vitest run src/features/memoryDisk src/app src/features/map` and `pnpm typecheck`; commit.

### Task 4.2: Explore's line, and the browser check

**Files:** modify Explore's model details component (find it with `grep -rln "parameters" web/src/features/explore/*.tsx`), `web/src/api/types.ts` (`ArchInfo.weights_backing?`); create `e2e/memory-disk.spec.ts`.

- [ ] Vitest: the line reads "Weights read from the saved file: the lab holds no copy of its own" when mapped and "Weights copied into the lab's memory: <reason>" otherwise; absent field (older server) shows nothing. No text on the page or the line says the model uses no memory (a test searches the rendered text for "no memory" and "not copied into memory").
- [ ] Playwright, `MODELLAB_E2E_PORT` set to the port your task gives: the page against the fixture at 390 px with no page scroll, reading order by Tab, both themes, reduced motion; Explore's line present for a fixture run.
- [ ] Run that spec only; commit.

---

## Phase 5: recorded runs and the guide (one builder, one reviewer; quiet machine)

### Task 5.1: the owner's recorded bench

- [ ] On a quiet machine (load average under 4 before each bench, recorded), take the shared model lock, then run the bench from the screen on a Medium run and on a run of the largest Train shape (trained for a few steps in a scratch data folder, never the owner's `data/`). Save both records as `web/src/features/memoryDisk/recordedEvidence.json` with date, machine, macOS and load; re-measure beside it the spec's training table with `tests/training_peak_memory.py`, a steady update's time on the CPU and on MPS for the largest shape, and the disk write rate (one `fsync`ed write of the largest model's moment bytes in the scratch data folder, three repetitions, median). None of the spec's own numbers (taken at load 4.4 to 12.9) may appear on the page. A test checks the file's numbers against its raw rows and fails if any recorded figure the page shows (bench, training table, update times, write rate) is missing from it.
- [ ] Commit.

### Task 5.2: guide, current state, outside claims

**Files:** create `docs/memory-and-disk.md`; modify `docs/CURRENT-STATE.md`, `README.md` if it lists lessons, the spec's "As built" notes.

- [ ] The guide follows the page's order and says only what the bench measured or the code does; manual commands to reproduce each table (the bench child invoked by hand).
- [ ] Outside claims from the spec's list: the owner has not allowed this work to connect out, so none is on the page; the guide lists them as not sourced. Quoting them is the owner's optional later step, not part of this task.
- [ ] Screenshots under `docs/screenshots/` (each under 600 kB and shown in a doc, as `test_docs.py` requires).
- [ ] `cd server && uv run --offline pytest -q tests/test_docs.py`, both Pythons; the wide-text audit once for the new screen (`MODELLAB_E2E_WIDER=1` on its spec); commit.

## After each phase (coordinator)

Full gates on `main` after the merge, GitHub's Linux run watched, the 3.13 suite run, and the ledger row in `docs/superpowers/handoff/2026-12-finish/progress.md` with the phase marked reviewed or unreviewed.
