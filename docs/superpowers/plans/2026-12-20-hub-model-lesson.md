# Use a model from the Hub implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking. Not approved: the design's "Decisions for the owner to confirm" come first.

**Goal:** One page, `/hub-model`, that takes a person from a Hub model's card through its example code to a run on their own picture with the masks drawn, then to a script that does the same without the lab, using CLIPSeg (`CIDAS/clipseg-rd64-refined`) as the model that runs and SAM 3 as the gated model it explains.

**Architecture:** A pinned manifest and passive status route; the pinned files fetched through Downloads on the person's action; a new optional environment `examples/hub_models/` holding one `segment` function used by both the lab's sandboxed child and the Reproduce script; a supervisor that holds the shared model slot and runs the child under `sandbox-exec`; a web feature with five steps and authored line explanations tied to pinned excerpts by tests.

**Tech Stack:** FastAPI/Pydantic, the Downloads service, macOS `sandbox-exec`, Python 3.13 with torch 2.15.0, transformers 4.57.6, tokenizers 0.22.2, safetensors 0.8.0, numpy 2.5.5, Pillow 13.0.0; React, Vitest, Playwright.

**Spec:** `docs/superpowers/specs/2026-12-20-hub-model-lesson-design.md`. Ticket `lab-5rj.4`.

## Global Constraints

- Model: `CIDAS/clipseg-rd64-refined` at revision `999e0328d9e10b484360c477313983f9afdd7050`; 8 files, 604,641,231 bytes; sizes and SHA-256 exactly as the spec's table. Never `pytorch_model.bin`.
- Example picture: `http://images.cocodataset.org/val2017/000000039769.jpg`, 173,131 bytes, SHA-256 `dea9e7ef97386345f7cff32f9055da4982da5471c48d575146c796ab4563b04e`; phrases "a cat", "a remote", "a blanket".
- Pinned excerpts: transformers `v4.57.6` `src/transformers/models/clipseg/modeling_clipseg.py` lines 1251–1269; transformers `v5.0.0` `docs/source/en/model_doc/sam3.md` lines 45–76; prompts `>>> ` and `... ` removed.
- The lab connects out only on these presses: Check the Hub now, Download CLIPSeg, Fetch the example picture. Opening any step makes no outbound request. No Hub token anywhere; a child is refused if `HF_TOKEN` is in its environment.
- Do not edit a source-locked file. `tuning/chat_process.py`, `training/auxiliary.py`, `tuning/chat_ownership.py` are used read-only. `python scripts/relock.py --check` reports every lock unchanged after every task (task 6 adds a new lock; existing ones stay unchanged).
- Limits: picture PNG or JPEG, ≤ 10,485,760 bytes, ≤ 4,096 px a side, ≤ 16,777,216 px; 1–4 phrases, 1–60 characters, ≤ 77 tokens; whole-run deadline 180 s until task 6 sets it from measurement; sampled child RSS backstop 4 GiB; refuse to start under 2 GiB available; device `cpu`; maps reply ≤ 1,982,464 bytes; JSON reply ≤ 64 KiB.
- The person's picture and phrases: never in a URL, log line, event, error body or browser storage; job folder mode 0700; kept only as the spec says.
- British spelling, sentence case, plain words; tokens only; loading, empty and error states; keyboard; no page scroll at 390 px; both themes; new terms in `docs/glossary.md`; every button wrapped in `Explained` with a registered control.
- Each task leaves `cd server && uv run pytest`, `cd web && pnpm test && pnpm typecheck && pnpm build` and the end-to-end suite green on Linux without the model, the environment or `sandbox-exec`; tests needing them skip with a stated reason.

## Review Focus

1. A picture whose header claims a small size but decodes huge (a decompression bomb), or a file that is neither PNG nor JPEG, must be refused before the model loads, with a message, not a crash (tasks 4, 5).
2. Stop pressed while the weights load, or as the child writes its reply, must leave no process, free the slot and show "Stopped", never a stale result (task 5).
3. A download interrupted, or a file replaced on disk after verification, must make Run refuse with "the model files changed" rather than load unverified bytes (tasks 2, 5).
4. A phrase with non-ASCII text or emoji, or one tokenising past 77 tokens, must be accepted or refused by token count, never silently truncated (task 4).
5. A portrait photo with EXIF rotation must draw its masks over the picture the right way up: the child and the page must use the same orientation (tasks 4, 9).

---

## Order and parallel work

| Wave | Tasks | Notes |
| --- | --- | --- |
| 1 | 1 | Manifest and status route: every later task reads its names |
| 2 | 2, 3, 4, 7 | In parallel: download, Hub check, environment and `segment`, web shell |
| 3 | 5, 8 | Supervisor (needs 4's protocol); code step (needs 7) |
| 4 | 9 | Run step (needs 5's routes and 7) |
| 5 | 6 | Real measurement and lock on the owner's Mac (needs 2, 4, 5; the owner's approved download) |
| 6 | 10, 11 | Guide, glossary and end-to-end; acceptance in a browser on the Mac |

Rough sizes: S under half a day, M a day, L two days. 1 S, 2 M, 3 S, 4 M, 5 L, 6 S, 7 M, 8 M, 9 L, 10 M, 11 S.

### Task 1: Manifest and passive status

**Files:**
- Create: `server/modellab/hub_lesson/__init__.py`, `server/modellab/hub_lesson/manifest.json`, `server/modellab/hub_lesson/catalogue.py`, `server/modellab/hub_lesson/routes.py`
- Modify: `server/modellab/app.py` (include the router)
- Test: `server/tests/test_hub_lesson_catalogue.py`

**Interfaces:**
- Produces: `load_manifest() -> Manifest` (frozen dataclasses: `Manifest(models: dict[str, ModelFacts], examples: dict[str, PinnedExcerpt], picture: PinnedFile, recorded_on: str)`; `ModelFacts(repository, revision, licence, task_tag, library, gated: bool | str, runs_in_lab: bool, reason_not_run: str | None, files: tuple[PinnedFile, ...], total_bytes: int, minimum_transformers: str)`; `PinnedFile(name, bytes, sha256, upstream_algorithm: "sha256" | "git", upstream_digest)`; `PinnedExcerpt(tag, path, first_line, last_line, sha256, local_path)`).
- Produces: `GET /api/hub-lesson` → `{"recorded_on", "models": {...}, "model_files": "absent"|"downloading"|"ready"|"changed", "picture": same, "environment": {"present": bool, "python": str}, "sandbox": bool, "latest_run": RunSummary | null}`; starts nothing, reads no file bytes beyond `stat`.

- [ ] **Step 1: Write the failing tests** `test_manifest_matches_the_recorded_clipseg_files` (8 files; sum 604,641,231; `model.safetensors` sha256 `d00ca85d…307f55`; no `pytorch_model.bin`), `test_sam3_is_recorded_as_gated_and_not_run` (`gated == "manual"`, `runs_in_lab is False`, `minimum_transformers == "5.0.0"`), `test_status_starts_nothing` (monkeypatch `subprocess.Popen` and the fetcher to raise; GET returns 200 with `model_files == "absent"`), `test_status_needs_no_network`.
- [ ] **Step 2: Run** `cd server && uv run pytest tests/test_hub_lesson_catalogue.py -q`. Expected: FAIL, module missing.
- [ ] **Step 3: Implement** the manifest with every value from the spec's tables, the loader (refuse unknown keys, check each sha256 is 64 hex), and the route. Environment present = `Path(os.environ.get("MODELLAB_HUB_MODELS_PYTHON", ROOT/"examples/hub_models/.venv/bin/python")).is_file()`. Sandbox = `Path("/usr/bin/sandbox-exec").is_file()`.
- [ ] **Step 4: Run** the tests, then `uv run pytest tests/test_environment_variables.py tests/test_relock.py -q` and regenerate `docs/environment-variables.md` with `scripts/environment_variables.py`. Expected: PASS.
- [ ] **Step 5: Commit** the listed files and `docs/environment-variables.md`.

### Task 2: Pinned download of the model and the example picture

**Files:**
- Create: `server/modellab/hub_lesson/assets.py`
- Modify: `server/modellab/hub_lesson/routes.py`, `server/modellab/deletion_kinds.py` (or the registry the Storage page uses; register `hub-models` and `hub-lesson` folders), `server/modellab/reset_data.py` if Delete lab data lists folders explicitly
- Test: `server/tests/test_hub_lesson_assets.py`

**Interfaces:**
- Consumes: `load_manifest()`; `downloads.service.DownloadService.start(url, title, file_name, expected_bytes, sha256, purpose, note, limit_bytes)`, `claim`, `wait`, `release` (pattern: `tuning/chat_assets.py` `ChatAssetService.download`).
- Produces: `POST /api/hub-lesson/download {"acknowledge": true}` and `POST /api/hub-lesson/picture {"acknowledge": true}` → `{"downloads": [id, ...]}`; `model_folder(data_dir) -> Path | None` (only when every file's size and SHA-256 match the receipt and the manifest); published folder `<data>/hub-models/clipseg-rd64-refined-999e0328/` with `receipt.json`; picture `<data>/hub-models/examples/coco-000000039769.jpg`.

- [ ] **Step 1: Write the failing tests** with the Downloads test server used by `test_chat_tuning_assets.py`: `test_download_requires_acknowledgement` (422 without it), `test_download_plans_eight_files_at_the_pinned_revision` (URLs end `/resolve/999e0328d9e10b484360c477313983f9afdd7050/<name>`, each `expected_bytes` and `sha256` from the manifest), `test_a_wrong_checksum_publishes_nothing`, `test_a_file_changed_after_publishing_reads_as_changed` (status `model_files == "changed"`, `model_folder` returns None), `test_not_enough_disk_refuses_with_sizes`, `test_storage_lists_and_removes_the_model_folder`.
- [ ] **Step 2: Run** `uv run pytest tests/test_hub_lesson_assets.py -q`; expected FAIL.
- [ ] **Step 3: Implement.** Small files' sha256 is the lab's measured value (manifest), checked on arrival, as for Qwen. Publish atomically (write to a work folder, rename), files mode 0444. Purpose `{"kind": "hub-lesson", "key": <file name>}`. In this task also check and record the COCO picture's licence from COCO's annotations listing page and put the licence name and Flickr address in the manifest (a public page, read once; say the date); if it cannot be confirmed, the page says "licence not confirmed" next to the picture.
- [ ] **Step 4: Run** the tests and `uv run pytest tests/test_downloads.py tests/test_storage*.py -q`; PASS.
- [ ] **Step 5: Commit.**

### Task 3: Check the Hub now

**Files:**
- Create: `server/modellab/hub_lesson/hub_check.py`, `server/tests/fixtures/hub_lesson/` (recorded API replies for both models, at main and at the pinned revision, taken on 20 December 2026)
- Modify: `server/modellab/hub_lesson/routes.py`
- Test: `server/tests/test_hub_lesson_check.py`

**Interfaces:**
- Produces: `POST /api/hub-lesson/check` → `{"checked_at", "models": {repo: {"reachable": bool, "facts": [{"name", "recorded", "now", "same": bool}], "main_revision": str}}}`. Uses the checked fetcher in `datasets/fetch.py`; only `https://huggingface.co/api/models/<repo>` and `/revision/<sha>`; no token header; 10 s timeout; 1 MiB reply limit.

- [ ] **Step 1: Write the failing tests** `test_check_reports_unchanged_facts` (recorded replies → all `same`), `test_check_reports_a_new_main_revision_without_moving`, `test_check_offline_is_an_error_with_recorded_facts_kept` (503 with code `hub_unreachable`), `test_check_sends_no_authorisation_header`, `test_check_refuses_a_request_without_the_page_header` (as `require_page`).
- [ ] **Step 2–4:** run (FAIL), implement, run (PASS), plus `uv run pytest tests/test_cross_site.py -q`.
- [ ] **Step 5: Commit.**

### Task 4: The optional environment, `segment` and the Reproduce script

**Files:**
- Create: `examples/hub_models/pyproject.toml`, `examples/hub_models/uv.lock`, `examples/hub_models/README.md`, `examples/hub_models/clipseg_segment.py`, `examples/hub_models/child.py`, `examples/hub_models/pinned/clipseg_forward_example_v4.57.6.py`, `examples/hub_models/pinned/sam3_text_prompt_example_v5.0.0.py`, `examples/hub_models/tests/test_segment.py`, `examples/hub_models/tests/test_child.py`, `examples/hub_models/tests/tiny_clipseg.py`

**Interfaces:**
- Produces: `segment(model_dir: Path, image_path: Path, phrases: list[str], *, on_stage: Callable[[Stage], None] = lambda s: None) -> Segmentation`, where `Stage(name: Literal["load_processor","load_model","prepare","call","post"], seconds: float, shapes: dict[str, list[int]], dtypes: dict[str, str])` and `Segmentation(image_width, image_height, grid: 352, probabilities: numpy.ndarray[float32, (n,352,352)], logits_min: list[float], logits_max: list[float], token_counts: list[int], versions: dict[str,str], stages: list[Stage])`.
- Produces: `statistics(probabilities, threshold, image_width, image_height) -> list[PhraseStats]` with `PhraseStats(highest, highest_row, highest_col, highest_x, highest_y, mean, cells_at_or_above, share, box: tuple[int,int,int,int] | None)`; box and pixel positions in the picture's pixels (cell centre scaled by width/352 and height/352).
- Produces the child protocol: stdin one JSON `{"protocol": 1, "model_dir", "image", "phrases"}`; stdout one JSON `{"protocol": 1, "ok": true, "image_width", "image_height", "grid": 352, "phrases": n, "token_counts", "logits_min", "logits_max", "stages", "versions"}` or `{"protocol": 1, "ok": false, "code": "picture_unreadable"|"picture_too_large"|"phrase_too_long"|"model_files", "detail"}`; maps in `output/maps.f32` (float32 little-endian, row-major, n×352×352).
- Produces the CLI: `python clipseg_segment.py --model DIR --image FILE --phrase TEXT [--phrase ...] [--threshold 0.5]` printing the statistics table.

- [ ] **Step 1: Write the failing tests.** `tiny_clipseg.py` builds a random-weight `CLIPSegForImageSegmentation` from a small `CLIPSegConfig` (hidden sizes 32, two layers, seed 0) with the real `preprocessor_config.json`, `vocab.json`, `merges.txt` copied from the pinned bytes in the test's fixture folder (they are 1.6 MB; if that is judged too large for the repo, a 300-entry vocabulary written by the test), saved with safetensors to `tmp_path`. Tests: `test_shapes_follow_the_docstring` (three phrases → probabilities shape `(3, 352, 352)`, stage `prepare` shapes `pixel_values == [3,3,352,352]`), `test_probabilities_are_the_sigmoid_of_the_logits`, `test_statistics_threshold_edges` (all below, all above, exactly equal counts as at or above), `test_box_in_picture_pixels` (a 704 × 352 picture doubles x), `test_exif_rotation_is_applied_once` (a JPEG with orientation 6 reports swapped width and height), `test_decompression_bomb_refused` (`Image.MAX_IMAGE_PIXELS = 16_777_216`; a 5,000 × 5,000 PNG → `picture_too_large`), `test_phrase_past_77_tokens_refused`, `test_unicode_phrase_accepted`, `test_child_and_script_agree` (same table text from both), `test_child_refuses_hf_token` (env with `HF_TOKEN` → exit non-zero, no load), `test_offline_load` (`HF_HUB_OFFLINE=1`, `local_files_only=True`, `use_safetensors=True`), `test_pinned_excerpts_match_recorded_hashes`, and `test_real_model_on_the_example_picture` skipped unless `MODELLAB_TEST_CLIPSEG_DIR` and `MODELLAB_TEST_CLIPSEG_PICTURE` are set (reason stated).
- [ ] **Step 2: Run** `cd examples/hub_models && uv sync --locked --python 3.13 && uv run --locked --offline pytest -q`; expected FAIL.
- [ ] **Step 3: Implement.** `pyproject.toml` copies `examples/embeddings/minilm/pyproject.toml`'s pins, environments and CPU index, adds `pillow==13.0.0`, `numpy==2.5.5`. Loading: `AutoProcessor.from_pretrained(dir, local_files_only=True)`, `CLIPSegForImageSegmentation.from_pretrained(dir, local_files_only=True, use_safetensors=True)`, `model.eval()`, `torch.inference_mode()`, device `cpu`. Image: `ImageOps.exif_transpose(Image.open(path)).convert("RGB")`. Probabilities `torch.sigmoid(logits)`. Stage times with `time.perf_counter`. The excerpts are copied byte for byte from the tags with the prompts removed; their SHA-256 go into the manifest (task 1's file; coordinate by editing only the two `examples` entries).
- [ ] **Step 4: Run** the suite; PASS (the real-model test skips with its reason). `python scripts/relock.py --check` unchanged.
- [ ] **Step 5: Commit** the listed files and the manifest entries.

### Task 5: The sandboxed model process and run routes

**Files:**
- Create: `server/modellab/hub_lesson/process.py`, `server/modellab/hub_lesson/runs.py`
- Modify: `server/modellab/hub_lesson/routes.py`, `server/tests/prerequisites.py` (add `HUB_MODELS_RUNTIME`, `needs_hub_models_runtime`, `needs_clipseg_files`)
- Test: `server/tests/test_hub_lesson_process.py`, `server/tests/test_hub_lesson_runs.py`, `server/tests/test_hub_lesson_sandbox.py`

**Interfaces:**
- Consumes: task 4's protocol; `tuning.chat_process.seatbelt_profile`, `profile_string`, `interpreter_executables`, `runtime_environment`, `reap_owned_group`, `ModelSlotBusy`; `training.auxiliary.operation(worker, operation_id, cancelled, heavy=True, kind="hub-run")`; the native flock at `Path(tempfile.gettempdir())/f"modellab-chat-native-{os.getuid()}.lock"`, taken non-blocking and inherited by the child; task 2's `model_folder`.
- Produces: `POST /api/hub-lesson/runs` (body: picture bytes, `Content-Type: image/png|image/jpeg`; header `X-Hub-Lesson-Request` JSON `{"phrases": [...], "picture": "own"|"example", "operation_id": uuid}`) → `RunSummary {"id", "state": "queued"|"running"|"finished"|"stopped"|"failed", "stage", "error": {"code","message","hint"} | null}`; `GET /api/hub-lesson/runs/latest` → `RunResult` (summary plus task 4's reply, `peak_rss_bytes`, `device`, `model_revision`, and `maps` base64 float32); `POST /api/hub-lesson/runs/{id}/stop`; `DELETE /api/hub-lesson/runs/{id}`. Events `hub_lesson.stage` carry stage name and seconds only.

- [ ] **Step 1: Write the failing tests.** With a stand-in child (`sys.executable` running a test script that speaks the protocol; `sandbox` switched off by a constructor argument tests pass, never an environment variable): `test_run_returns_stages_and_maps`, `test_picture_over_10_mib_refused_while_reading`, `test_not_png_or_jpeg_refused`, `test_header_dimensions_over_4096_refused_before_launch`, `test_phrase_rules` (0 or 5 phrases, 61 characters), `test_slot_busy_names_the_holder` (`training_busy`), `test_stop_during_load_leaves_no_process_and_frees_the_slot`, `test_reply_after_stop_is_discarded`, `test_deadline_kills_the_group`, `test_oversize_maps_file_fails` (> 1,982,464 bytes), `test_rss_backstop_stops_the_child` (stand-in allocates; backstop lowered by argument), `test_model_files_changed_refuses`, `test_no_picture_or_phrase_in_events_logs_or_errors` (capture logs and the bus), `test_next_run_deletes_the_previous_folder`, `test_sweep_removes_folders_older_than_24_hours`, `test_unsupported_platform_without_sandbox_exec` (runs on Linux). Marked `needs_macos_sandbox` and `needs_hub_models_runtime`: `test_real_child_under_the_profile_cannot_reach_the_network` (the child's attempt to open a socket fails) and `test_real_child_cannot_write_outside_output`.
- [ ] **Step 2: Run** `uv run pytest tests/test_hub_lesson_process.py tests/test_hub_lesson_runs.py tests/test_hub_lesson_sandbox.py -n 2 -q`; FAIL.
- [ ] **Step 3: Implement.** Order: validate request → take the heavy lease → take the native flock → check `model_folder` → write the picture to `jobs/<id>/input/picture` (0600) → profile with read roots (job, model folder, `examples/hub_models/` code) → `Popen(["/usr/bin/sandbox-exec","-p",profile, python,"-I","-B", child.py], start_new_session=True, env=runtime_environment(job), stdin/stdout pipes, stderr DEVNULL, pass_fds=(lock_fd,))` → watchdog every 125 ms (RSS with psutil, deadline, stop flag) → read the reply within limits → teardown with `reap_owned_group` → write `supervisor.json` → release flock then lease. A teardown that cannot be confirmed keeps both and reports `teardown_unconfirmed`.
- [ ] **Step 4: Run** the tests (PASS, sandbox tests skip on Linux with reasons), `uv run pytest tests/test_relock.py tests/test_environment_variables.py tests/test_child_exchange.py -q`, `python scripts/relock.py --check`.
- [ ] **Step 5: Commit.**

### Task 6: First real measurement and the source lock (owner's Mac)

**Files:**
- Create: `runtime/hub_models/source-hashes.json` (members: `examples/hub_models/child.py`, `clipseg_segment.py`, `pyproject.toml`, `uv.lock`, `server/modellab/hub_lesson/process.py`, `server/modellab/hub_lesson/manifest.json`), `runtime/hub_models/measurement.json`
- Modify: `server/modellab/hub_lesson/process.py` (deadline and backstop set from the measurement), `server/tests/test_relock.py` if it enumerates locks
- Test: `server/tests/test_hub_lesson_measurement.py`

- [ ] **Step 1:** With the owner's approved download done through the page (task 2) into a disposable data folder on a spare port (never 8321 or 8399), run `MODELLAB_TEST_CLIPSEG_DIR=… MODELLAB_TEST_CLIPSEG_PICTURE=… uv run pytest -q` in `examples/hub_models` and the sandboxed real-child tests in `server`. Record pass counts.
- [ ] **Step 2:** Run the example picture and phrases three times through `POST /api/hub-lesson/runs`; record each stage's seconds, peak RSS, the per-phrase statistics at threshold 0.5, the machine (`/api/system`), date and versions in `measurement.json`, labelled "measured on the owner's Mac".
- [ ] **Step 3:** Set the deadline to the larger of 60 s and three times the slowest measured run (rounded up to 10 s) and the backstop to the larger of 2 GiB and twice the highest peak RSS; test `test_limits_follow_the_measurement` reads `measurement.json`.
- [ ] **Step 4:** Create the lock with the listed members by hand, then `python scripts/relock.py hub_models`; `python scripts/relock.py --check` reports every lock unchanged. Copy the recorded reply into `web/src/features/hubLesson/fixtures/recorded-example-run.json` for task 9's tests (labelled with the date and machine).
- [ ] **Step 5: Commit**; ledger row says unreviewed until a second agent reviews it.

### Task 7: Web shell, card step and kinds step

**Files:**
- Create: `web/src/features/hubLesson/HubLesson.tsx`, `HubSteps.tsx`, `CardStep.tsx`, `KindsStep.tsx`, `queries.ts`, `types.ts`, `hubLesson.css`, `HubLesson.test.tsx`, `CardStep.test.tsx`, `KindsStep.test.tsx`; `web/src/content/controls/hubLesson.ts` and its generated `registry/hubLesson.json`
- Modify: `web/src/app/routes.tsx`, `web/src/app/nav.ts` (group "Build with models", label "Use a model from the Hub", `/hub-model`), `web/src/app/Layout.test.tsx`, `web/src/app/App.test.tsx` if it lists routes, `web/src/features/map/layers.ts`, `e2e/content-security-policy.spec.ts` (`screens`)

**Interfaces:**
- Consumes: task 1's `GET /api/hub-lesson`, tasks 2 and 3's POST routes.
- Produces: `HubLesson` route component with child addresses `/hub-model`, `/hub-model/card`, `/code`, `/run`, `/yourself`, `/kinds`; `useHubLesson()` query; `StepFrame({step, children})` for later steps.

- [ ] **Step 1: Write the failing tests:** steps are links with `aria-current="page"`, arrow keys move between them, phone layout folds to "Step 2 of 5: Read the code"; card table shows CLIPSeg and SAM 3 columns from the fixture status with "Recorded from the Hub on 20 December 2026"; states loading, error, absent (Download button with "604.6 MB" and licence link), downloading (progress), changed (Remove and download again), ready (card text as plain text, links not fetched); Check the Hub now shows its "Sends no picture and no account" line before pressing and the per-fact result after; opening any step issues only `GET /api/hub-lesson` (assert on the fetch mock); the kinds table marks rows "In the lab" or "Not in the lab yet".
- [ ] **Step 2: Run** `cd web && pnpm test src/features/hubLesson src/app`; FAIL.
- [ ] **Step 3: Implement** with `PanelIndex`-style step list, `LearningFlow`, `TableScroll`, `StateViews`, `Explained`, tokens only.
- [ ] **Step 4: Run** the tests, `pnpm test src/content/controls`, `pnpm typecheck`, `pnpm build`; PASS.
- [ ] **Step 5: Commit.**

### Task 8: Code step with authored line explanations

**Files:**
- Create: `web/src/features/hubLesson/CodeStep.tsx`, `LineExplainer.tsx`, `CodeStep.test.tsx`, `LineExplainer.test.tsx`, `web/src/content/hubLesson/clipsegExample.ts`, `web/src/content/hubLesson/sam3Example.ts`, `web/src/content/hubLesson/excerpts.test.ts`

**Interfaces:**
- Produces: `ExplainedLine = {text: string; step: "load"|"prepare"|"call"|"use"; what: string; goesIn: string; comesOut: string; why: string; source: string; seeInLab?: {label: string; href: string}; measuredKey?: string}`; `LineExplainer({lines: ExplainedLine[], measured?: Record<string, {shape: number[]; dtype: string}>, measuredAt?: string})`.

- [ ] **Step 1: Write the failing tests:** `excerpts.test.ts` reads `examples/hub_models/pinned/*.py` (via `?raw` import) and asserts each `ExplainedLine.text` equals its line, no line lacks an explanation, and the file's SHA-256 equals the manifest's; `LineExplainer` is a listbox (`role="listbox"`, options with `aria-selected`), ↑/↓/Home/End move, Enter selects, the explanation panel follows; with `measured`, "What comes out" shows "float32 [3, 352, 352]" and "from your run at <time>", without it only the source's text; the SAM 3 switch shows "Not run in the lab" and no shapes; at 390 px the panel sits below the code.
- [ ] **Step 2–4:** run (FAIL), write the explanations from the transformers sources (cite file and line for each), implement, run (PASS), `pnpm typecheck`, `pnpm build`. Run `cd server && uv run pytest tests/test_docs.py -q` for glossary terms used with `*...*`.
- [ ] **Step 5: Commit.**

### Task 9: Run step: picture, phrases, masks and the table

**Files:**
- Create: `web/src/features/hubLesson/RunStep.tsx`, `PictureChooser.tsx`, `MaskOverlay.tsx`, `MaskTable.tsx`, `maskMaths.ts`, `RunStep.test.tsx`, `MaskOverlay.test.tsx`, `maskMaths.test.ts`, `YourselfStep.tsx`, `YourselfStep.test.tsx`

**Interfaces:**
- Consumes: task 5's routes; task 4's statistics definitions (re-implemented in `maskMaths.ts` and checked against the recorded fixture from task 6, or a stand-in fixture labelled synthetic in tests until then).
- Produces: `statisticsAt(maps: Float32Array, phrases: number, threshold: number, width: number, height: number) -> PhraseStats[]` matching task 4's fields.

- [ ] **Step 1: Write the failing tests:** `maskMaths` equals the fixture's server statistics at 0.5 exactly and recomputes at 0.3; chooser refuses a non-image and a file over 10 MiB before sending, draws the preview with `createImageBitmap` on a canvas (no `blob:` image); Run sends one POST with the picture as body and phrases only in the header; stage list fills from events; Stop sends stop and shows "Stopped"; the overlay draws one layer per phrase with outline and fill, legend names each phrase, per-phrase toggles; the threshold slider (0.05–0.95, step 0.05) updates the table; the keyboard cursor moves by 1 and by 16 with Shift and announces "row r, column c: <phrase> <p>, …" politely; states: empty, not downloaded, not installed (exact command), not available on this computer (`MacOnly`), busy, failed per error code; nothing about the picture goes to `localStorage` or the URL; the Reproduce step shows the commands from the spec with the lab's real model folder path from status and a Copy button.
- [ ] **Step 2–4:** run (FAIL), implement, run (PASS), `pnpm typecheck`, `pnpm build`.
- [ ] **Step 5: Commit.**

### Task 10: Guide, glossary and end to end

**Files:**
- Create: `docs/use-a-model-from-the-hub.md`, `e2e/hub-model.spec.ts`
- Modify: `docs/glossary.md` (the spec's ten entries; "Gated dataset" points to "Gated model"), `web/src/features/guides/guideCatalogue.json`, `docs/which-tool-runs-which-model.md` (lines 107–108: say what is now built and that SAM 3 still is not), `web/src/content/explain*.ts` if a panel topic is added

- [ ] **Step 1: Write the failing end-to-end spec** on a spare `MODELLAB_E2E_PORT`: every step opens with no non-localhost request (the `lab.spec.ts` request recorder); card step shows "Not downloaded" and the size; code step's listbox works by keyboard; run step shows "not installed" or "not available on this computer"; kinds table; no horizontal page scroll at 390 px in both themes.
- [ ] **Step 2–4:** run (FAIL), write the guide (purpose first; the worked example; how to read a card; the code explained; the run; reproducing; limits; "where to see it" section as `test_docs.py` requires), glossary entries, catalogue entry; run `uv run pytest tests/test_docs.py tests/test_guides.py -q`, `pnpm test src/features/guides`, the spec; PASS.
- [ ] **Step 5: Commit.**

### Task 11: Acceptance on the owner's Mac

- [ ] Run the whole journey in a browser on a disposable data folder and spare port with the real model: download, card, code with measured shapes, run on the example picture and on an authored own picture (a photo taken for the test, not the owner's), Stop during load, threshold, keyboard read-out, Reproduce script in Terminal giving the same table; 1440 px and 390 px, light and dark, reduced motion. Record what was seen, timings and screenshots in the ledger; list any state not reached. Then run all four gates. A second agent reviews before the ledger drops "unreviewed".

## Tickets to create

1. `lab-5rj.4.1` Manifest, Hub check and pinned download: tasks 1–3.
2. `lab-5rj.4.2` Optional environment, `segment`, Reproduce script: task 4.
3. `lab-5rj.4.3` Sandboxed model process and run routes: task 5.
4. `lab-5rj.4.4` Web shell, card, kinds and code steps: tasks 7–8.
5. `lab-5rj.4.5` Run step, mask drawing, table and Reproduce step: task 9.
6. `lab-5rj.4.6` Real measurement, source lock, guide, end to end and acceptance: tasks 6, 10, 11.
7. Later (separate designs): SAM 1 by click; SAM 3 with the person's own access; read any card; image classification and speech to text in the tour; MPS for this lesson.

Each carries `lab-5rj`'s learner-facing acceptance text and this ticket's "specific focus".

## Plan self-review

- Spec coverage: facts and manifest (1), Check the Hub (3), download and picture (2), environment and Reproduce (4, 9), sandbox, limits, privacy, Stop (5), measurement and lock (6), five steps and states (7–9), glossary and guide (10), acceptance (11). The tour is a table only (7), as the spec's first release says.
- Review focus items each have a named test: 1 in tasks 4 and 5, 2 and 3 in task 5 (3 also task 2), 4 in task 4, 5 in task 4 (`test_exif_rotation_is_applied_once`) and task 9 (the page draws the child's reported width and height).
- Names used across tasks: `segment`, `statistics`, `PhraseStats`, `model_folder`, `RunSummary`, `RunResult`, `load_manifest` are defined once, in tasks 4, 2, 5 and 1.
- No step edits a locked file; task 6 adds a new lock.
