# Use a model from the Hub implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking. Not approved: the design's "Decisions for the owner to confirm" come first.

**Goal:** One page, `/hub-model`, that takes a person from a Hub model's card through its example code to a run on their own picture with the masks drawn, then to a script that does the same without the lab, using CLIPSeg (`CIDAS/clipseg-rd64-refined`) as the model that runs and SAM 3 as the gated model it explains.

**Architecture:** A pinned manifest and passive status route; the pinned files fetched through Downloads on the person's action; a new optional environment `examples/hub_models/` holding one `segment` function used by both the lab's sandboxed child and the Reproduce script; a supervisor that holds the shared model slot and runs the child under `sandbox-exec`; a web feature with five steps and authored line explanations tied to pinned excerpts by tests.

**Tech Stack:** FastAPI/Pydantic, the Downloads service, macOS `sandbox-exec`, Python 3.13 with torch 2.15.0, transformers 4.57.6, tokenizers 0.22.2, safetensors 0.8.0, numpy 2.5.5, Pillow 13.0.0; React, Vitest, Playwright.

**Spec:** `docs/superpowers/specs/2026-12-20-hub-model-lesson-design.md`. Ticket `lab-5rj.4`.

## Global Constraints

- Model: `CIDAS/clipseg-rd64-refined` at revision `999e0328d9e10b484360c477313983f9afdd7050`; 8 files, 604,641,231 bytes; sizes and SHA-256 exactly as the spec's table. Never `pytorch_model.bin`.
- Example picture: `http://images.cocodataset.org/val2017/000000039769.jpg`, 173,131 bytes, SHA-256 `dea9e7ef97386345f7cff32f9055da4982da5471c48d575146c796ab4563b04e`; phrases "a cat", "a remote", "a blanket".
- Example picture licence: "Cats and remote controllers" by DocChewbacca, `https://www.flickr.com/photo.gne?id=210383891`, CC BY-SA 2.0 (COCO licence id 5); attribution shown wherever the picture is drawn. `https` does not answer at that host: the `http` address is used and the SHA-256 is checked.
- Pinned excerpts, stored verbatim (indentation and prompts kept, lines joined with `\n`, one final `\n`): transformers `v4.57.6` `src/transformers/models/clipseg/modeling_clipseg.py` lines 1251–1269 → `examples/hub_models/pinned/clipseg_forward_example_v4.57.6.txt`, 806 bytes, SHA-256 `9237320825b6ca010dcddfa65626e7cbad5f921ce8a053cdaa2ac471c5b833fd`; transformers `v5.0.0` `docs/source/en/model_doc/sam3.md` lines 45–77 → `examples/hub_models/pinned/sam3_text_prompt_example_v5.0.0.txt`, 1,121 bytes, SHA-256 `c7a0b279be9a8fa5fd66d09fe74c9f38bf976fd266b7b1b02b4b86d2a19a4eb5`. Display rule: drop the common indentation, then a leading `>>> ` or `... ` (a bare `...` is an empty line); a line with no prompt is printed output (CLIPSeg line 1269).
- The shared slot: take it with `worker.auxiliary_operation(operation_id, cancelled)`; call `lease.assert_active()` and `lease.register_owner(record, settled)` before `Popen`, treat `lease.cancelled` as Stop, and call `lease.confirm_teardown()` after the reap; never queue (a busy slot is a refusal).
- The lab connects out only on these presses: Check the Hub now, Download CLIPSeg, Fetch the example picture. Opening any step makes no outbound request. No Hub token anywhere; a child is refused if `HF_TOKEN` is in its environment.
- Do not edit a source-locked file. `tuning/chat_process.py`, `training/auxiliary.py`, `tuning/chat_ownership.py` are used read-only. `python scripts/relock.py --check` reports every lock unchanged after every task (task 6 adds a new lock; existing ones stay unchanged).
- Limits: picture PNG or JPEG, ≤ 10,485,760 bytes, ≤ 4,096 px a side, ≤ 16,777,216 px; 1–4 phrases, 1–60 characters, ≤ 77 tokens; whole-run deadline 180 s until task 6 sets it from measurement; sampled child RSS backstop 4 GiB; refuse to start under 2 GiB available; device `cpu`; maps reply ≤ 1,982,464 bytes; JSON reply ≤ 64 KiB.
- The person's picture and phrases: never in a URL, log line, event, error body or browser storage; job folder mode 0700; kept only as the spec says.
- British spelling, sentence case, plain words; tokens only; loading, empty and error states; keyboard; no page scroll at 390 px; both themes; new terms in `docs/glossary.md`; every button wrapped in `Explained` with a registered control.
- Each task leaves `cd server && uv run pytest`, `cd web && pnpm test && pnpm typecheck && pnpm build` and the end-to-end suite green on Linux without the model, the environment or `sandbox-exec`; tests needing them skip with a stated reason.

## Review Focus

1. A picture whose pixel count is between one and two times `Image.MAX_IMAGE_PIXELS` (where Pillow only warns), or larger, or a file that is neither PNG nor JPEG, must be refused before the pixels are decoded, with a message, not a crash (tasks 4, 5).
2. Stop pressed while the weights load, or as the child writes its reply, must leave no process, free the slot and show "Stopped", never a stale result (task 5).
3. A download interrupted, or a file replaced on disk after verification, must make Run refuse with "the model files changed" rather than load unverified bytes (tasks 2, 5).
4. A phrase with non-ASCII text or emoji, or one tokenising past 77 tokens, must be accepted or refused by token count, never silently truncated (task 4).
5. A portrait photo with EXIF rotation must draw its masks over the picture the right way up: the child and the page must use the same orientation (tasks 4, 9).
6. The lab stopping (Ctrl-C) during a run, or the lab dying, must not leave the slot free while a child still runs: shutdown sets `lease.cancelled`, which the supervisor treats as Stop; an orphaned child ends itself by its deadline or when its parent changes; the start-up sweep keeps an unconfirmed job folder while the native flock is held (task 5).

---

## Order and parallel work

| Wave | Tasks | Notes |
| --- | --- | --- |
| 1 | 1 | Manifest (with the excerpts, picture licence and SAM 3 card map), status route and the router layout: every later task reads its names |
| 2 | 2, 3, 4, 7 | In parallel: download, Hub check, environment and `segment`, web shell. Each server task owns its own router module and adds one `include_router` line to `routes.py` (expect a one-line merge conflict there; keep both lines). No wave-2 task edits `manifest.json` |
| 3 | 5, 8 | Supervisor (needs 2's `verify_model_folder` and 4's protocol); code step (needs 7 and task 1's excerpts) |
| 4 | 6 | Real measurement and lock, on this Mac (needs 2, 4, 5; the owner approved the download on 20 December 2026). Produces the recorded fixture task 9 tests against |
| 5 | 9 | Run and Reproduce steps (needs 5's routes, 6's fixture and 7) |
| 6 | 10, then 11 | Guide, glossary and end-to-end; then acceptance in a browser on this Mac |

Rough sizes: S under half a day, M a day, L two days. 1 S, 2 M, 3 S, 4 M, 5 L, 6 S, 7 M, 8 M, 9 L, 10 M, 11 S.

**Who can do tasks 6 and 11.** An agent working on the owner's Mac can do both: the owner approved downloading "SAM 3 or a small stand-in" on 20 December 2026, the download goes to a disposable data folder through a server on a spare port (never 8321 or 8399, never the owner's `data/`), and nothing needs the owner's account. What needs the owner: the decisions listed in the spec, and the comprehension feedback `lab-sf8` asks for (whether the owner, reading the finished page, can say which block of SAM 3's card to read and what each line does). Task 11 records that feedback as "not yet given" until the owner gives it.

### Task 1: Manifest and passive status

**Files:**
- Create: `server/modellab/hub_lesson/__init__.py`, `server/modellab/hub_lesson/manifest.json`, `server/modellab/hub_lesson/catalogue.py`, `server/modellab/hub_lesson/routes.py` (an `APIRouter` holding only the status route; later tasks add their own router modules and one `include_router` line each), `examples/hub_models/pinned/clipseg_forward_example_v4.57.6.txt`, `examples/hub_models/pinned/sam3_text_prompt_example_v5.0.0.txt` (copied byte for byte from the tags, as the Global Constraints say)
- Modify: `server/modellab/app.py` (include the router)
- Test: `server/tests/test_hub_lesson_catalogue.py`

**Interfaces:**
- Produces: `load_manifest() -> Manifest` (frozen dataclasses: `Manifest(models: dict[str, ModelFacts], examples: dict[str, PinnedExcerpt], picture: PinnedPicture, sam3_card_headings: tuple[str, ...], recorded_on: str)`; `ModelFacts(repository, revision, licence, task_tag, library, gated: bool | str, runs_in_lab: bool, reason_not_run: str | None, files: tuple[PinnedFile, ...], total_bytes: int, minimum_transformers: str)`; `PinnedFile(name, bytes, sha256, upstream_algorithm: "sha256" | "git", upstream_digest)`; `PinnedPicture(url, bytes, sha256, title, author, source_page, licence, licence_url)`; `PinnedExcerpt(tag, path, first_line, last_line, bytes, sha256, local_path)`).
- Produces: `GET /api/hub-lesson` → `{"recorded_on", "models": {...}, "model_files": FilesState, "picture": FilesState, "environment": {"present": bool, "python": str}, "sandbox": bool, "latest_run": RunSummary | null}` where `FilesState = "absent"|"downloading"|"verifying"|"ready"|"failed"|"changed"`; starts nothing, reads no file bytes beyond `stat`. Until tasks 2 and 5 exist the route reports `"absent"` and `latest_run: null` through two functions they replace: `files_state(data_dir, kind) -> FilesState` and `latest_run(data_dir) -> RunSummary | None` in `catalogue.py`.

- [ ] **Step 1: Write the failing tests** `test_manifest_matches_the_recorded_clipseg_files` (8 files; sum 604,641,231; `model.safetensors` sha256 `d00ca85d…307f55`; no `pytorch_model.bin`), `test_sam3_is_recorded_as_gated_and_not_run` (`gated == "manual"`, `runs_in_lab is False`, `minimum_transformers == "5.0.0"`, `task_tag == "mask-generation"`), `test_pinned_excerpts_match_recorded_hashes` (each file's bytes and SHA-256 equal the manifest and the Global Constraints values; line count equals `last_line - first_line + 1`), `test_picture_licence_is_recorded` (`licence == "CC BY-SA 2.0"`, author `DocChewbacca`), `test_status_starts_nothing` (monkeypatch `subprocess.Popen` and the fetcher to raise; GET returns 200 with `model_files == "absent"`), `test_status_needs_no_network`.
- [ ] **Step 2: Run** `cd server && uv run pytest tests/test_hub_lesson_catalogue.py -q`. Expected: FAIL, module missing.
- [ ] **Step 3: Implement** the manifest with every value from the spec's tables (including the SAM 3 card headings and the picture's attribution), the loader (refuse unknown keys, check each sha256 is 64 hex), and the route. Environment present = `Path(os.environ.get("MODELLAB_HUB_MODELS_PYTHON", ROOT/"examples/hub_models/.venv/bin/python")).is_file()`. Sandbox = `Path("/usr/bin/sandbox-exec").is_file()`.
- [ ] **Step 4: Run** the tests, then `uv run pytest tests/test_environment_variables.py tests/test_relock.py -q` and regenerate `docs/environment-variables.md` with `scripts/environment_variables.py`. Expected: PASS.
- [ ] **Step 5: Commit** the listed files and `docs/environment-variables.md`.

### Task 2: Pinned download of the model and the example picture

**Files:**
- Create: `server/modellab/hub_lesson/assets.py` (with its own `router`)
- Modify: `server/modellab/hub_lesson/routes.py` (one `include_router` line; replace `catalogue.files_state`), `server/modellab/deletion_kinds.py` (or the registry the Storage page uses; register `hub-models` and `hub-lesson` folders), `server/modellab/reset_data.py` (`_assert_idle` refuses while the publishing worker runs) and `server/modellab/app.py` (`/api/system` `busy` includes it), as `chat_assets.busy()` is in both; neither file is source-locked
- Test: `server/tests/test_hub_lesson_assets.py`

**Interfaces:**
- Consumes: `load_manifest()`; `downloads.service.DownloadService.start(url, title, file_name, expected_bytes, sha256, purpose, note, limit_bytes)`, `claim`, `wait`, `release` (pattern: `tuning/chat_assets.py` `ChatAssetService.download`).
- Produces: `POST /api/hub-lesson/download {"acknowledge": true}` and `POST /api/hub-lesson/picture {"acknowledge": true}` → `{"downloads": [id, ...]}`; `files_state(data_dir, kind) -> FilesState` (stat only: size, inode and modification time against `receipt.json`); `verify_model_folder(data_dir) -> Path` (reads and hashes all 8 files in full against the manifest; raises `LabError("hub_model_files_changed", …, status=409)` on any difference; called by task 5 under the lease, never by the status route); `HubAssets.busy() -> bool`; published folder `<data>/hub-models/clipseg-rd64-refined-999e0328/` (0500, files 0444) with `receipt.json`; picture `<data>/hub-models/examples/coco-000000039769.jpg`.

- [ ] **Step 1: Write the failing tests** with the Downloads test server used by `test_chat_tuning_assets.py`: `test_download_requires_acknowledgement` (422 without it), `test_download_plans_eight_files_at_the_pinned_revision` (URLs end `/resolve/999e0328d9e10b484360c477313983f9afdd7050/<name>`, each `expected_bytes` and `sha256` from the manifest), `test_picture_is_fetched_from_the_pinned_http_address` (URL exactly the manifest's, `expected_bytes` 173,131, its sha256), `test_a_wrong_checksum_publishes_nothing`, `test_an_interrupted_download_publishes_nothing` (one of 8 fails: status `"failed"`, no folder), `test_a_file_changed_after_publishing_reads_as_changed` (status `model_files == "changed"` after a `touch`; `verify_model_folder` raises `hub_model_files_changed` after one byte is changed with size kept), `test_status_reads_no_file_bytes` (monkeypatch `open`/`Path.read_bytes` on the folder to raise), `test_not_enough_disk_refuses_with_sizes`, `test_storage_lists_and_removes_the_model_folder`, `test_reset_refuses_while_publishing`.
- [ ] **Step 2: Run** `uv run pytest tests/test_hub_lesson_assets.py -q`; expected FAIL.
- [ ] **Step 3: Implement.** Small files' sha256 is the lab's measured value (manifest), checked on arrival, as for Qwen. Publish atomically (write to a work folder, rename), files mode 0444. Purpose `{"kind": "hub-lesson", "key": <file name>}`. The picture's licence is already in the manifest (task 1, from the Flickr page and a public mirror of COCO's annotations); if COCO's own annotation listing can be read in this task without downloading the 241 MB archive, confirm licence id 5 and note the date in the ledger; otherwise leave the manifest as it is.
- [ ] **Step 4: Run** the tests and `uv run pytest tests/test_downloads.py tests/test_storage*.py -q`; PASS.
- [ ] **Step 5: Commit.**

### Task 3: Check the Hub now

**Files:**
- Create: `server/modellab/hub_lesson/hub_check.py` (with its own `router`), `server/tests/fixtures/hub_lesson/` (recorded API replies for both models, at main and at the pinned revision, taken when the task is built and dated; replies are about 4 to 5 KB each)
- Modify: `server/modellab/hub_lesson/routes.py` (one `include_router` line)
- Test: `server/tests/test_hub_lesson_check.py`

**Interfaces:**
- Produces: `POST /api/hub-lesson/check` → `{"checked_at", "models": {repo: {"reachable": bool, "facts": [{"name", "recorded", "now", "same": bool}], "main_revision": str}}}`. Uses the checked fetcher in `datasets/fetch.py`; only `https://huggingface.co/api/models/<repo>` and `/revision/<sha>`; no token header; 10 s timeout; 1 MiB reply limit.

- [ ] **Step 1: Write the failing tests** `test_check_reports_unchanged_facts` (recorded replies → all `same`; facts compared: `sha` at the pinned revision, `gated`, the `license:` tag, `pipeline_tag`, `library_name`, each pinned file's size and LFS SHA-256 where the reply has them), `test_check_sends_nothing_but_the_repository_names` (the captured requests are exactly the four GETs, no body, no cookie, no token), `test_check_reports_a_new_main_revision_without_moving`, `test_check_offline_is_an_error_with_recorded_facts_kept` (503 with code `hub_unreachable`), `test_check_sends_no_authorisation_header`, `test_check_refuses_a_request_without_the_page_header` (as `require_page`).
- [ ] **Step 2–4:** run (FAIL), implement, run (PASS), plus `uv run pytest tests/test_cross_site.py -q`.
- [ ] **Step 5: Commit.**

### Task 4: The optional environment, `segment` and the Reproduce script

**Files:**
- Create: `examples/hub_models/pyproject.toml`, `examples/hub_models/uv.lock`, `examples/hub_models/README.md`, `examples/hub_models/clipseg_segment.py`, `examples/hub_models/child.py`, `examples/hub_models/reproduce.json` (the three commands the page shows, with `{model}`, `{image}` placeholders and the example's phrases), `examples/hub_models/tests/test_segment.py`, `examples/hub_models/tests/test_child.py`, `examples/hub_models/tests/test_reproduce.py`, `examples/hub_models/tests/tiny_clipseg.py` (the pinned excerpts already exist from task 1; this task does not edit the manifest)

**Interfaces:**
- Produces: `segment(model_dir: Path, image_path: Path, phrases: list[str], *, on_stage: Callable[[Stage], None] = lambda s: None) -> Segmentation`, where `Stage(name: Literal["load_processor","load_model","prepare","call","post"], seconds: float, shapes: dict[str, list[int]], dtypes: dict[str, str])` and `Segmentation(image_width, image_height, grid: 352, probabilities: numpy.ndarray[float32, (n,352,352)], logits_min: list[float], logits_max: list[float], token_counts: list[int], versions: dict[str,str], stages: list[Stage])`.
- Produces: `statistics(probabilities, threshold, image_width, image_height) -> list[PhraseStats]` with `PhraseStats(highest, highest_row, highest_col, highest_x, highest_y, mean, cells_at_or_above, share, box: tuple[int,int,int,int] | None)`; box and pixel positions in the picture's pixels (cell centre scaled by width/352 and height/352).
- Produces the child protocol: stdin one JSON `{"protocol": 1, "model_dir", "image", "phrases", "deadline_seconds"}`; stdout one JSON `{"protocol": 1, "ok": true, "image_width", "image_height", "grid": 352, "phrases": n, "token_counts", "logits_min", "logits_max", "stages", "versions", "classes": {"tokenizer", "image_processor"}}` or `{"protocol": 1, "ok": false, "code": "picture_unreadable"|"picture_too_large"|"phrase_too_long"|"model_files", "detail"}` (`detail` is a fixed sentence per code, never the phrase, a path or Pillow's message); maps in `output/maps.f32` (float32 little-endian, row-major, n×352×352). The reply never carries EXIF or any other metadata. The child ends itself with `os._exit(3)` when `deadline_seconds + 10` passes or `os.getppid()` changes (checked every second by a daemon thread).
- Produces `open_picture(path: Path) -> PIL.Image.Image`: `Image.open(path, formats=["PNG", "JPEG"])`, refuse if a side is over 4,096 or the product over 16,777,216 (header only), `warnings.simplefilter("error", Image.DecompressionBombWarning)`, then `load()`, `ImageOps.exif_transpose`, `.convert("RGB")`.
- Produces the CLI: `python clipseg_segment.py --model DIR --image FILE --phrase TEXT [--phrase ...] [--threshold 0.5]` printing the statistics table.

- [ ] **Step 1: Write the failing tests.** `tiny_clipseg.py` builds a random-weight `CLIPSegForImageSegmentation` from a small `CLIPSegConfig` (hidden sizes 32, two layers, seed 0) with the real `preprocessor_config.json`, `vocab.json`, `merges.txt` copied from the pinned bytes in the test's fixture folder (they are 1.6 MB; if that is judged too large for the repo, a 300-entry vocabulary written by the test), saved with safetensors to `tmp_path`. Tests: `test_shapes_follow_the_docstring` (three phrases → probabilities shape `(3, 352, 352)`, stage `prepare` shapes `pixel_values == [3,3,352,352]`), `test_probabilities_are_the_sigmoid_of_the_logits`, `test_statistics_threshold_edges` (all below, all above, exactly equal counts as at or above), `test_box_in_picture_pixels` (a 704 × 352 picture doubles x), `test_exif_rotation_is_applied_once` (a JPEG with orientation 6 reports swapped width and height), `test_side_over_4096_refused` (a 4,097 × 1 PNG → `picture_too_large`), `test_pixels_between_one_and_two_limits_refused` (a 5,000 × 5,000 PNG, 25 M pixels, which Pillow alone would only warn about → `picture_too_large`, and `load()` was never called), `test_gif_and_webp_refused` (→ `picture_unreadable`), `test_truncated_png_refused`, `test_reply_has_no_metadata` (a JPEG with EXIF GPS and a PNG text chunk: no key or value from them appears in the reply), `test_phrase_past_77_tokens_refused`, `test_unicode_phrase_accepted` (accents and an emoji, counted in tokens), `test_child_and_script_agree` (same table text from both), `test_child_refuses_hf_token` (env with `HF_TOKEN` → exit non-zero, no load), `test_child_exits_when_its_parent_changes` and `test_child_exits_after_its_deadline` (with a tiny deadline), `test_offline_load` (`HF_HUB_OFFLINE=1`, `local_files_only=True`, `use_safetensors=True`), `test_reproduce_commands_run_as_written` (reads `reproduce.json`, fills the tiny model's folder and a test picture, runs the commands with `subprocess` from `examples/hub_models`, and checks the printed table equals `segment`'s), and `test_real_model_on_the_example_picture` skipped unless `MODELLAB_TEST_CLIPSEG_DIR` and `MODELLAB_TEST_CLIPSEG_PICTURE` are set (reason stated).
- [ ] **Step 2: Run** `cd examples/hub_models && uv sync --locked --python 3.13 && uv run --locked --offline pytest -q`; expected FAIL.
- [ ] **Step 3: Implement.** `pyproject.toml` copies `examples/embeddings/minilm/pyproject.toml`'s pins, environments and CPU index, adds `pillow==13.0.0` and `numpy==2.5.5` (numpy is already 2.5.5 in the MiniLM lock, as a dependency of transformers), and creates `uv.lock` with `uv lock --python 3.13` before the first `uv sync --locked` (no torchvision: the slow `ViTImageProcessor` is the one used and recorded). Loading: `AutoProcessor.from_pretrained(dir, local_files_only=True)`, `CLIPSegForImageSegmentation.from_pretrained(dir, local_files_only=True, use_safetensors=True)`, `model.eval()`, `torch.inference_mode()`, device `cpu`. Image: `open_picture`. The processor call is the docstring's own (`processor(text=phrases, images=[image] * len(phrases), padding=True, return_tensors="pt")`), so `segment` differs from the example only in the three ways the spec lists. Scores `torch.sigmoid(logits)`. Stage times with `time.perf_counter`. Record the tokeniser and image processor class names in `classes`.
- [ ] **Step 4: Run** the suite; PASS (the real-model test skips with its reason). `python scripts/relock.py --check` unchanged.
- [ ] **Step 5: Commit** the listed files.

### Task 5: The sandboxed model process and run routes

**Files:**
- Create: `server/modellab/hub_lesson/process.py`, `server/modellab/hub_lesson/runs.py` (with its own `router`), `server/modellab/hub_lesson/picture_header.py`
- Modify: `server/modellab/hub_lesson/routes.py` (one `include_router` line; replace `catalogue.latest_run`), `server/tests/prerequisites.py` (add `HUB_MODELS_RUNTIME`, `needs_macos_sandbox_and_hub_runtime` (Darwin, `/usr/bin/sandbox-exec` and the hub environment; not the standard-tools one), `needs_clipseg_files`)
- Test: `server/tests/test_hub_lesson_process.py`, `server/tests/test_hub_lesson_runs.py`, `server/tests/test_hub_lesson_sandbox.py`, `server/tests/test_hub_lesson_picture_header.py`

**Interfaces:**
- Consumes: task 4's protocol; `tuning.chat_process.seatbelt_profile`, `profile_string`, `interpreter_executables`, `runtime_environment`, `child_exited`, `wait_exited`, `reap_owned_group`, `ModelSlotBusy`; `worker.auxiliary_operation(operation_id, cancelled)` and the lease's `assert_active`, `register_owner`, `cancelled`, `confirm_teardown`; `worker.work_status()` for the refusal's wording; the native flock at `Path(tempfile.gettempdir())/f"modellab-chat-native-{os.getuid()}.lock"`, opened and checked as `NativeWorker._acquire_model_slot` does, taken non-blocking and inherited by the child; task 2's `verify_model_folder`.
- Produces: `picture_header(data: bytes) -> tuple[Literal["png","jpeg"], int, int]` (PNG `IHDR`, JPEG `SOF0`–`SOF15` except `DHT`/`JPG`/`DAC` markers; raises `LabError("hub_picture_unreadable")` otherwise).
- Produces: `POST /api/hub-lesson/runs` (body: picture bytes, `Content-Type: image/png|image/jpeg`; header `X-Hub-Lesson-Request` JSON `{"phrases": [...], "picture": "own"|"example", "operation_id": uuid}`) → `RunSummary {"id", "state": "running"|"finished"|"stopped"|"failed"|"teardown_unconfirmed", "stage", "error": {"code","message","hint"} | null}` (no `queued`: a busy slot is a 409 refusal); `GET /api/hub-lesson/runs/latest` → `RunResult` (summary plus task 4's reply, `peak_rss_bytes`, `device`, `model_revision`, and `maps` base64 float32); `GET /api/hub-lesson/runs/latest/picture` (the stored picture; `Cache-Control: no-store`, `X-Content-Type-Options: nosniff`, type from `picture_header`); `POST /api/hub-lesson/runs/{id}/stop`; `DELETE /api/hub-lesson/runs/{id}`. Events `hub_lesson.stage` carry stage name and seconds only.

- [ ] **Step 1: Write the failing tests.** With a stand-in child (`sys.executable` running a test script that speaks the protocol; `sandbox` switched off by a constructor argument tests pass, never an environment variable): `test_run_returns_stages_and_maps`, `test_picture_over_10_mib_refused_while_reading`, `test_not_png_or_jpeg_refused`, `test_picture_header_reads_png_and_jpeg_sizes` (and refuses truncated headers, GIF, WebP, a PNG with a JPEG name), `test_header_dimensions_over_4096_refused_before_launch`, `test_phrase_rules` (0 or 5 phrases, 61 characters), `test_slot_busy_is_refused_not_queued` (a fake training run holds the slot: 409 naming "A training run"; another auxiliary lease holds it: 409 "Another model job"; the flock is held by another process: `model_slot_busy`), `test_lease_is_registered_and_confirmed` (a fake worker records `register_owner` before `Popen` and `confirm_teardown` after the reap), `test_lab_shutdown_stops_the_run` (set `lease.cancelled`: the group is killed, the receipt written, the lease released), `test_teardown_unconfirmed_keeps_slot_and_flock` (`reap_owned_group` stubbed to fail: state `teardown_unconfirmed`, the lease is not released and the flock fd stays open), `test_stop_during_load_leaves_no_process_and_frees_the_slot`, `test_reply_after_stop_is_discarded`, `test_deadline_kills_the_group`, `test_oversize_maps_file_fails` (> 1,982,464 bytes), `test_oversize_reply_fails` (> 64 KiB), `test_rss_backstop_stops_the_child` (stand-in allocates; backstop lowered by argument), `test_too_little_free_memory_refuses` (available memory stubbed under 2 GiB), `test_model_files_changed_refuses`, `test_no_picture_or_phrase_in_events_logs_or_errors` (capture logs and the bus), `test_picture_route_names_no_file` (the address is fixed; headers as above), `test_next_run_deletes_the_previous_folder`, `test_sweep_removes_folders_older_than_24_hours`, `test_sweep_keeps_an_unconfirmed_folder_while_the_flock_is_held`, `test_system_reports_busy_during_a_run` (`/api/system` `activity.busy` is true), `test_unsupported_platform_without_sandbox_exec` (runs on Linux). Marked `needs_macos_sandbox_and_hub_runtime`: `test_real_child_under_the_profile_cannot_reach_the_network` (the child's attempt to open a socket fails), `test_real_child_cannot_write_outside_output` and `test_real_child_cannot_read_outside_its_roots` (a file in the data folder beside the job is unreadable).
- [ ] **Step 2: Run** `uv run pytest tests/test_hub_lesson_process.py tests/test_hub_lesson_runs.py tests/test_hub_lesson_sandbox.py tests/test_hub_lesson_picture_header.py -n 2 -q`; FAIL.
- [ ] **Step 3: Implement.** Order: validate request and header → check free memory (≥ 2 GiB available) → take the heavy lease (`worker.auxiliary_operation`) → take the native flock → `verify_model_folder` (timed stage "check the model files") → write the picture to `jobs/<id>/input/picture` (0600, folder 0700) → profile with read roots (job, model folder, `examples/hub_models/`, and the interpreter's two roots exactly as `NativeWorker` computes them: `python.parent.parent.resolve()` and `python.resolve().parent.parent`) and `executables=interpreter_executables(python)` → `lease.assert_active()`, `lease.register_owner(record, settled)` → `Popen(["/usr/bin/sandbox-exec","-p",profile, python,"-I","-B", child.py], start_new_session=True, env=runtime_environment(job), stdin/stdout pipes, stderr DEVNULL, pass_fds=(lock_fd,))` → watchdog every 125 ms (RSS with psutil over the group, deadline, Stop, `lease.cancelled`) → read the reply within limits → teardown with `reap_owned_group` → write `supervisor.json` with `child_exit_confirmed` and `return_code` (the shape `chat_ownership._confirmed_receipt` accepts) → `lease.confirm_teardown()` → release flock, then leave the lease context. A teardown that cannot be confirmed keeps both and reports `teardown_unconfirmed`: do not call `confirm_teardown`, keep the flock fd open, and catch the `RuntimeError` the locked `release()` raises as the context exits (that error is what keeps the slot held; log its code, not the picture or phrases).
- [ ] **Step 4: Run** the tests (PASS, sandbox tests skip on Linux with reasons), `uv run pytest tests/test_relock.py tests/test_environment_variables.py tests/test_child_exchange.py -q`, `python scripts/relock.py --check`.
- [ ] **Step 5: Commit.**

### Task 6: First real measurement and the source lock (this Mac)

An agent on the owner's Mac does this task; the owner approved the download on 20 December 2026. Use a disposable data folder and a lab started on a spare port (never 8321 or 8399, never the owner's `data/`, never started from `/private/tmp`).

**Files:**
- Create: `runtime/hub_models/source-hashes.json` (members: `examples/hub_models/child.py`, `examples/hub_models/clipseg_segment.py`, `examples/hub_models/pyproject.toml`, `examples/hub_models/uv.lock`, `server/modellab/hub_lesson/process.py`, `server/modellab/hub_lesson/manifest.json`), `runtime/hub_models/measurement.json`, `web/src/features/hubLesson/fixtures/recorded-example-run.json`
- Modify: `server/modellab/hub_lesson/process.py` (deadline and backstop set from the measurement). `scripts/relock.py` and `server/tests/test_relock.py` need no change: both find every `runtime/*/source-hashes.json` by globbing
- Test: `server/tests/test_hub_lesson_measurement.py`

- [ ] **Step 1:** Download the model and the picture through `POST /api/hub-lesson/download` and `/picture` on that lab, then run `MODELLAB_TEST_CLIPSEG_DIR=… MODELLAB_TEST_CLIPSEG_PICTURE=… uv run --locked --offline pytest -q` in `examples/hub_models` and the sandboxed real-child tests in `server`. Record pass counts and the tokeniser and image processor classes the child reports.
- [ ] **Step 2:** Run the example picture and phrases three times through `POST /api/hub-lesson/runs`; record each stage's seconds, peak RSS, the per-phrase statistics at threshold 0.5, the machine (`/api/system`: operating system, CPU count, memory), date and versions in `measurement.json`, labelled "measured on the owner's Mac on <date>". Write no sentence about what the masks show until this step is done; any such sentence quotes these numbers.
- [ ] **Step 3:** Set the deadline to the larger of 60 s and three times the slowest measured run (rounded up to 10 s) and the backstop to the larger of 2 GiB and twice the highest peak RSS; test `test_limits_follow_the_measurement` reads `measurement.json`.
- [ ] **Step 4:** Create the lock with the listed members by hand, then `python scripts/relock.py hub_models`; record the printed identity in `measurement.json` as `source_lock`; `test_measurement_names_the_current_lock` recomputes the identity the way `scripts/relock.py identity()` does and compares. `python scripts/relock.py --check` reports every lock unchanged. Copy the recorded reply into the web fixture, labelled with the date and machine, and its maps as `web/src/features/hubLesson/fixtures/recorded-example-maps.f32` (3 × 352 × 352 float32, 1,486,848 bytes), read by the tests as raw bytes.
- [ ] **Step 5: Commit**; ledger row says unreviewed until a second agent reviews it.

### Task 7: Web shell, card step and kinds step

**Files:**
- Create: `web/src/features/hubLesson/HubLesson.tsx`, `HubSteps.tsx`, `CardStep.tsx`, `KindsStep.tsx`, `queries.ts`, `types.ts`, `hubLesson.css`, `HubLesson.test.tsx`, `CardStep.test.tsx`, `KindsStep.test.tsx`; `web/src/content/controls/hubLesson.ts` and its generated `registry/hubLesson.json`
- Modify: `web/src/app/routes.tsx`, `web/src/app/nav.ts` (group "Build with models", label "Use a model from the Hub", `/hub-model`), `web/src/app/Layout.test.tsx`, `web/src/app/App.test.tsx` if it lists routes, `web/src/features/map/layers.ts`, `e2e/content-security-policy.spec.ts` (`screens`)

**Interfaces:**
- Consumes: task 1's `GET /api/hub-lesson`, tasks 2 and 3's POST routes.
- Produces: `HubLesson` route component with child addresses `/hub-model`, `/hub-model/card`, `/code`, `/run`, `/yourself`, `/kinds`; `useHubLesson()` query; `StepFrame({step, children})` for later steps.

- [ ] **Step 1: Write the failing tests:** the first screen says why SAM 3 is not run and that CLIPSeg is, before the step list (the spec's sentence); steps are links with `aria-current="page"`, arrow keys move between them, phone layout folds to "Step 2 of 5: Read the code"; card table shows CLIPSeg and SAM 3 columns from the fixture status with "Recorded from the Hub on 20 December 2026"; states loading, error, absent (Download button with "604.6 MB" and licence link), downloading (progress), verifying, failed (Try again), changed (Remove and download again), not enough disk, download turned off, ready (card text as plain text, links not fetched); the example picture's button says the address is plain http and checked by SHA-256, and its attribution (title, author, CC BY-SA 2.0) appears with it; Check the Hub now shows its "Sends no picture and no account" line before pressing and the per-fact result after; opening any step issues only `GET /api/hub-lesson` (assert on the fetch mock); the kinds table marks rows "In the lab" or "Not in the lab yet".
- [ ] **Step 2: Run** `cd web && pnpm test src/features/hubLesson src/app`; FAIL.
- [ ] **Step 3: Implement** with `PanelIndex`-style step list, `LearningFlow`, `TableScroll`, `StateViews`, `Explained`, tokens only.
- [ ] **Step 4: Run** the tests, `pnpm test src/content/controls`, `pnpm typecheck`, `pnpm build`; PASS.
- [ ] **Step 5: Commit.**

### Task 8: Code step with authored line explanations

**Files:**
- Create: `web/src/features/hubLesson/CodeStep.tsx`, `LineExplainer.tsx`, `CardMap.tsx`, `CodeStep.test.tsx`, `LineExplainer.test.tsx`, `CardMap.test.tsx`, `web/src/content/hubLesson/displayLines.ts` (the display rule), `web/src/content/hubLesson/clipsegExample.ts`, `web/src/content/hubLesson/sam3Example.ts`, `web/src/content/hubLesson/excerpts.test.ts`

**Interfaces:**
- Produces: `displayLines(verbatim: string) -> {text: string; kind: "code"|"output"|"blank"; sourceLine: number}[]`; `ExplainedLine = {text: string; step: "load"|"prepare"|"call"|"use"; what: string; goesIn: string; comesOut: string; why: string; source: string; seeInLab?: {label: string; href: string}; measuredKey?: string}`; `LineExplainer({lines: ExplainedLine[], measured?: Record<string, {shape: number[]; dtype: string}>, measuredAt?: string})`.

- [ ] **Step 1: Write the failing tests:** `excerpts.test.ts` imports `examples/hub_models/pinned/*.txt` with `?raw` (as `features/knowledge/changedNote/evidence.ts` imports from `examples/`) and asserts each `ExplainedLine.text` equals its displayed code line, no code line lacks an explanation, CLIPSeg's last line is `kind: "output"` (`torch.Size([3, 352, 352])`) and is labelled "the library's example prints this", and the first displayed SAM 3 line is `from transformers import Sam3Processor, Sam3Model` and the last `# - scores: Confidence scores` (the server test of task 1 owns the hashes); `CardMap` lists the manifest's SAM 3 headings grouped by library, input and image or video, marks "Text-Only Prompts" as the one this page explains, and shows the date recorded; the "what the lab's run changes" list names exactly the three changes; `LineExplainer` is a listbox (`role="listbox"`, options with `aria-selected`), ↑/↓/Home/End move, Enter selects, the explanation panel follows; with `measured`, "What comes out" shows "float32 [3, 352, 352]" and "from your run at <time>", without it only the source's text; the SAM 3 switch shows "Not run in the lab" and no shapes; at 390 px the panel sits below the code.
- [ ] **Step 2–4:** run (FAIL), write the explanations from the transformers sources (cite file and line for each), implement, run (PASS), `pnpm typecheck`, `pnpm build`. Run `cd server && uv run pytest tests/test_docs.py -q` for glossary terms used with `*...*`.
- [ ] **Step 5: Commit.**

### Task 9: Run step: picture, phrases, masks and the table

**Files:**
- Create: `web/src/features/hubLesson/RunStep.tsx`, `PictureChooser.tsx`, `MaskOverlay.tsx`, `MaskTable.tsx`, `maskMaths.ts`, `RunStep.test.tsx`, `MaskOverlay.test.tsx`, `maskMaths.test.ts`, `YourselfStep.tsx`, `YourselfStep.test.tsx`

**Interfaces:**
- Consumes: task 5's routes; task 4's statistics definitions (re-implemented in `maskMaths.ts` and checked against task 6's recorded fixture and maps); `examples/hub_models/reproduce.json` (via `?raw`) for the Reproduce step.
- Produces: `statisticsAt(maps: Float32Array, phrases: number, threshold: number, width: number, height: number) -> PhraseStats[]` matching task 4's fields.

- [ ] **Step 1: Write the failing tests:** `maskMaths` equals the recorded run's statistics at 0.5 exactly (counts, boxes and positions; means within 1e-6) and recomputes at 0.3; chooser refuses a non-image and a file over 10 MiB before sending, draws the preview with `createImageBitmap(file, {imageOrientation: "from-image"})` on a canvas (no `blob:` image); the overlay is sized from the child's reported width and height; after a reload the result's picture comes from `GET /api/hub-lesson/runs/latest/picture`; the words "chance" and "probability" do not appear for the scores; every state in the spec's step 3 list has a test (loading, empty, refused before sending, not downloaded, downloading, changed, not installed, not available, too little memory, busy, running, stopped, each failure code, teardown not confirmed, result, reopened result); Run sends one POST with the picture as body and phrases only in the header; stage list fills from events; Stop sends stop and shows "Stopped"; the overlay draws one layer per phrase with outline and fill, legend names each phrase, per-phrase toggles; the threshold slider (0.05–0.95, step 0.05) updates the table; the keyboard cursor moves by 1 and by 16 with Shift and announces "row r, column c: <phrase> <p>, …" politely; states: empty, not downloaded, not installed (exact command), not available on this computer (`MacOnly`), busy, failed per error code; nothing about the picture goes to `localStorage` or the URL; the Reproduce step shows the commands from `reproduce.json` with the lab's real model folder path from status and a Copy button, says that `uv sync` downloads packages the first time, and the copied text equals the file's commands with only the placeholders filled.
- [ ] **Step 2–4:** run (FAIL), implement, run (PASS), `pnpm typecheck`, `pnpm build`.
- [ ] **Step 5: Commit.**

### Task 10: Guide, glossary and end to end

**Files:**
- Create: `docs/use-a-model-from-the-hub.md`, `e2e/hub-model.spec.ts`
- Modify: `docs/glossary.md` (the spec's ten entries; "Gated dataset" points to "Gated model"), `web/src/features/guides/guideCatalogue.json`, `docs/which-tool-runs-which-model.md` (lines 107–108: say what is now built and that SAM 3 still is not), `web/src/content/explain*.ts` if a panel topic is added

- [ ] **Step 1: Write the failing end-to-end spec** on a spare `MODELLAB_E2E_PORT`, with the harness starting its server with `MODELLAB_HUB_MODELS_PYTHON` set to a path that does not exist (so the result is the same on the owner's Mac, where the environment may be installed, and on Linux): every step opens with no non-localhost request (the `lab.spec.ts` request recorder); card step shows "Not downloaded" and the size; code step's card map and listbox work by keyboard; run step shows "not available on this computer" where `sandbox-exec` is absent and "not installed" where it is present (the spec asserts the one its platform should give); kinds table; no horizontal page scroll at 390 px in both themes; reduced motion.
- [ ] **Step 2–4:** run (FAIL), write the guide (purpose first; the worked example; how to read a card; the code explained; the run; reproducing; limits; "where to see it" section as `test_docs.py` requires), glossary entries, catalogue entry; run `uv run pytest tests/test_docs.py tests/test_guides.py -q`, `pnpm test src/features/guides`, the spec; PASS.
- [ ] **Step 5: Commit.**

### Task 11: Acceptance on this Mac

An agent on the owner's Mac does this task, under the same port and data rules as task 6.

- [ ] Run the whole journey in a browser on a disposable data folder and spare port with the real model: download, card, card map, code with measured shapes, run on the example picture and on two authored pictures the agent makes with a script and keeps out of the repository (a PNG of plain shapes, and a portrait JPEG with EXIF orientation 6, to check the masks land the right way up), Stop during load, threshold, keyboard read-out, a refused picture (a GIF, and a PNG over 4,096 pixels a side), Reproduce commands in Terminal exactly as the page shows them giving the same table; 1440 px and 390 px, light and dark, reduced motion. Record what was seen, timings and screenshots in the ledger; list any state not reached. Then run all four gates and `cd examples/hub_models && uv run --locked --offline pytest -q` (not run on GitHub). Record the owner's comprehension feedback as "not yet given". A second agent reviews before the ledger drops "unreviewed".

## Tickets to create

1. `lab-5rj.4.1` Manifest, Hub check and pinned download: tasks 1–3.
2. `lab-5rj.4.2` Optional environment, `segment`, Reproduce script: task 4.
3. `lab-5rj.4.3` Sandboxed model process and run routes: task 5.
4. `lab-5rj.4.4` Web shell, card, kinds and code steps: tasks 7–8.
5. `lab-5rj.4.5` Run step, mask drawing, table and Reproduce step: task 9.
6. `lab-5rj.4.6` Real measurement, source lock, guide, end to end and acceptance: tasks 6, 10, 11.
7. Later (separate designs): SAM 1 or SAM 2.1 tiny by click; adding `hub-lesson/jobs/` to the locked prior-job guard (owner's approval); SAM 3 with the person's own access; read any card; image classification and speech to text in the tour; MPS for this lesson.

Build order across tickets: `.1` (task 1, then 2 and 3) and `.2` (task 4) and the first half of `.4` (task 7) in parallel; then `.3` (task 5) and task 8; then task 6 from `.6`; then `.5` (task 9); then tasks 10 and 11.

Each carries `lab-5rj`'s learner-facing acceptance text and this ticket's "specific focus".

## Plan self-review

- Spec coverage: facts and manifest (1), Check the Hub (3), download and picture (2), environment and Reproduce (4, 9), sandbox, limits, privacy, Stop (5), measurement and lock (6), five steps and states (7–9), glossary and guide (10), acceptance (11). The tour is a table only (7), as the spec's first release says.
- Review focus items each have a named test: 1 in tasks 4 and 5, 2 and 3 in task 5 (3 also task 2), 4 in task 4, 5 in task 4 (`test_exif_rotation_is_applied_once`) and task 9 (the page draws the child's reported width and height).
- Names used across tasks: `segment`, `statistics`, `PhraseStats`, `open_picture`, `files_state`, `verify_model_folder`, `picture_header`, `RunSummary`, `RunResult`, `load_manifest`, `displayLines` are defined once, in tasks 4, 2, 5, 1 and 8.
- No step edits a locked file; task 6 adds a new lock.
- Design review, 20 December 2026: corrected the SAM 3 excerpt's last line (77, not 76) and stored both excerpts verbatim with measured hashes; moved the excerpts and the picture licence into task 1 so no wave-2 tasks share `manifest.json`; made each server task own its router; replaced the decompression-bomb test, which Pillow's warning band would have let through; spelled out the lease protocol the locked `auxiliary.py` requires (`register_owner`, `confirm_teardown`, `cancelled`); split stat-only status from the full re-hash before a run; moved task 6 before task 9 so the run step tests against a real recording; made the end-to-end state independent of the machine; said who can do tasks 6 and 11.

## Deviations

Task 1, built 21 December 2026 (the smallest choices consistent with the design):

- Models and excerpts are keyed by repository (`catalogue.CLIPSEG`, `catalogue.SAM3`).
- `ModelFacts` also records `licence_tag` (the Hub's `license:` tag, `apache-2.0` and `other`, which task 3 compares) and `licence_url` (the card step links the licence).
- SAM 3 has `files == ()` (nothing of it is downloaded, and no SHA-256 of its weights was recorded); its `total_bytes` is `model.safetensors`, 3,439,938,512 bytes. The loader requires `total_bytes` to be the files' sum only for a model the lab runs.
- CLIPSeg's `minimum_transformers` is `4.25.1`: the first tag whose tree has `src/transformers/models/clipseg/` (absent at `v4.24.0`; there is no `v4.25.0` tag), checked on GitHub on 21 December 2026.
- SAM 3's card headings are `tuple[CardHeading(level, text), ...]`, not bare strings, so task 8 can group them, with `sam3_card_recorded_on` (`2026-12-21`) and `sam3_card_source_page`. Read again from the public model page on 21 December 2026: the list above is right, and the card also has four level-5 headings under "Basic Image Segmentation" ("Single Point Click", "Multiple Points for Refinement", "Bounding Box Input", "Multiple Objects Segmentation"), now recorded. Its "Text-Only Prompts" block was again identical to the pinned excerpt.
- The manifest also holds the tour table (`tour`: kind, repository, revision prefix, licence, weights bytes, in the lab).
- `GET /api/hub-lesson` also sends `examples`, `example_picture` (the attribution; `picture` stays the `FilesState`), `sam3_card` and `tour`, which tasks 7 and 8 draw. The route in `routes.py` calls `catalogue.recorded()`, `catalogue.local_tools()`, `catalogue.files_state` and `catalogue.latest_run`; task 2 changes the two `files_state` calls to its own, task 5 the `latest_run` call, and each deletes the stand-in from `catalogue.py`.

Task 3, built 21 December 2026:

- The pinned-revision request is `/api/models/<repo>/revision/<sha>?blobs=true`: without `blobs=true` the Hub lists file names only, so no size or digest could be compared. Still four GETs, all under `huggingface.co/api/models/`.
- Facts are compared against the pinned revision's reply: `Revision` (`sha`), `Gated`, `Licence tag`, `Task tag` (`pipeline_tag`), `Library` (`library_name`), and for each pinned file its size and its digest (`lfs.sha256` for `model.safetensors`, the git `blobId` for the others, as the manifest's `upstream_digest`). SAM 3, with no pinned files, compares `model.safetensors size` with its recorded `total_bytes`. The `main` reply gives only `main_revision`.
- A model whose Hub answer is not 200 (a revision removed, say) reads `reachable: false`, each fact `now: null, same: false`, `main_revision` null if unknown. Only no connection at all is `hub_unreachable` (503); a reply that is not a JSON object or is over 1 MiB is `hub_unexpected` (502).
- The request uses `datasets.fetch.open_stream` with its own `TimeRules` (10 s to the first byte and for the whole reply), because `fetch()` takes no time rules; `fetch.py` is unchanged. The route needs the page header (`require_page`).
- `tests/test_access.py`'s route walker now adds up include prefixes: a router included inside `hub_lesson/routes.py`'s prefixed router keeps paths such as `/check` (FastAPI 0.165 includes lazily). Tasks 2 and 5 need this and need not repeat it.
- Recorded replies: `server/tests/fixtures/hub_lesson/` (four files and `index.json`, recorded 21 December 2026).

Task 2, built 21 December 2026:

- `files_state(data_dir, kind, service=None)`: the third, optional argument is the app's `HubAssets` (`app.state.hub_assets`), which knows "downloading", "verifying" and "failed"; without it only the disk is read ("absent", "ready", "changed"). Called with two arguments, as the plan names it, it still works.
- `GET /api/hub-lesson` also sends `file_downloads: {"model"|"picture": {"downloads": [ids], "error": str | null}}`: the Downloads entries of the latest press, so the card step can show their progress from `/api/downloads/<id>`, and why it failed. A download that needs attention in Downloads (the Hub could not be reached, a checksum failed twice) reads as `"failed"` with Downloads' own message, while the worker keeps waiting: pressing the button again retries those entries in place and returns the same ids.
- Once published, each Downloads copy is retired with `DownloadService.drop_file` (its history entry stays, marked removed), so the 604.6 MB is not kept twice. Publishing copies rather than moves, so a download folder on another drive works too.
- Pressing Download while the files are published and match their receipt starts nothing and returns `{"downloads": []}`. Pressing it when they read as "changed" downloads afresh and replaces the folder only once the new copy is checked (the "Remove and download again" action is the same button).
- Storage: one deletion kind, `hub-lesson-download`, in `deletion_model_kinds.py` (ids `clipseg-rd64-refined-999e0328` and `examples`), and a row "Hub lesson downloads" in `web/src/features/storage/SavedRecords.tsx` so the person can reach it. It takes the model slot (`_custody`), so it cannot remove the files under a run. Delete lab data names `hub-models` and `hub-lesson` (`reset_data.COLLECTIONS`). Both make the 0500 folders writable first (`assets.make_removable`), as a 0500 folder cannot be emptied.
- Also added: `verify_picture(data_dir) -> Path` (as `verify_model_folder`, for the example picture: `hub_picture_not_downloaded` or `hub_picture_changed`), and `hub_model_not_downloaded` (409) from `verify_model_folder` when nothing is published.
- COCO's licence id: COCO's own annotation listing is only inside the 241 MB `annotations_trainval2017.zip`, so it was not read; the manifest stays as task 1 left it (the Flickr page and the public mirror).

Task 4, built 21 December 2026:

- The child's request also carries `output_dir` (the job's `output/` folder, where it writes `maps.f32` with mode `xb`), rather than relying on its working folder; the request must have exactly the six keys, and `deadline_seconds` must be a number above 0.
- `Segmentation` also carries `classes` (`{"tokenizer", "image_processor"}`), which the child's reply needs. `segment` raises `SegmentError(code)` with `code` in `picture_unreadable`, `picture_too_large`, `phrase_too_long`, `model_files` and `str(error)` the fixed sentence in `DETAILS`; it raises `ValueError` for 0 or more than 4 phrases or a phrase outside 1 to 60 characters (the server and the page check those first). The picture and the phrase count are checked before anything loads, the tokens after the processor loads and before the weights.
- The child returns exit code 3 at once if its parent is already process 1 when it starts (the lab went before its watch began); otherwise its watch thread checks every second. Exit 2: a Hugging Face token (`HF_TOKEN` or `HUGGING_FACE_HUB_TOKEN`) in its environment. Any other failure: non-zero, no reply.
- The tiny test model's tokeniser files and `preprocessor_config.json` are written by the test (a byte-level vocabulary of 522 entries; the processor settings as the spec records them), not copied from the Hub's bytes, which the task may not download.
- `statistics`: the highest square is the first in row order; positions and the box use cell centres, `floor((cell + 0.5) * size / 352)`; the threshold is compared with the float32 scores widened to doubles (as the page compares them); the mean is taken in doubles. `table(phrases, rows, logits_min, logits_max, *, threshold, image_width, image_height)` is the printed text (scores to 4 places, share as a percentage to 2, logits to 3).
- `test_pixels_between_one_and_two_limits_refused` uses 5,000 × 5,000 as the plan says; at Pillow's default limit that picture is not in the warning band, so `test_pillow_warning_band_is_an_error` lowers `Image.MAX_IMAGE_PIXELS` to check the warning is made an error.
- `reproduce.json` is `{"directory", "phrases", "threshold", "commands"}`; the test runs the three commands joined with `&&` from the repository's root with `UV_OFFLINE=1`.
- `MODELLAB_TEST_CLIPSEG_DIR` and `MODELLAB_TEST_CLIPSEG_PICTURE` are registered in `scripts/environment_variables.py` (and `docs/environment-variables.md`), which the drift test requires.

Task 7, built 21 December 2026:

- The card's own text needs a route no task listed: the card step asks `GET /api/hub-lesson/card` → `{"text": <README.md as UTF-8>}` only when `model_files == "ready"`, and shows its error state otherwise. Task 2, which owns the published folder, adds it (read `README.md` after the same stat check as the status; 409 `hub_model_files_changed` on a difference) and its path to `web/src/features/guides/guideApiPaths.json`.
- Progress and failure details come from Downloads (`GET /api/downloads`, read only while a state is `downloading` or `failed`, then kept current from `download.updated` events). The card step finds the lesson's entries by `purpose.kind == "hub-lesson"` and tells the model's from the picture's by `purpose.key`: a key that is one of CLIPSeg's 8 file names is the model's, any other is the picture's. Task 2 must key them so. Pause and Cancel are Downloads' own, linked from the step.
- "Download turned off" is shown where the status says `sandbox: false` (no `/usr/bin/sandbox-exec`: Linux, the Docker image), as Chat-model fine-tuning turns its download off on a computer that cannot run it; both the model and the picture buttons are then absent, with the reason. On Linux the step still shows "Not downloaded" and the size.
- Not enough disk is the download route's `disk_low` refusal (Downloads' `check_room`, which names the free space and the size), shown after the press, so opening the page still reads only `GET /api/hub-lesson`; the free space is not shown before the press.
- "Remove and download again" for a changed file links to Storage, which removes the folder (task 2 registers it); no remove route is called from the card step.
- `/hub-model/code`, `/run` and `/yourself` show "This step is not built yet" inside `StepFrame` until tasks 8 and 9 replace `NotBuilt` in `HubLesson.tsx`'s `stepContent`.
- The controls registry entries (`web/src/content/controls/hubLesson.ts`) name `web/src/features/hubLesson/queries.ts` and `downloads/service.py` as their source, because task 2's and task 3's modules did not exist yet; those tasks point them at `assets.py` and `hub_check.py`.
- Glossary: task 7 added "Model card" and "Gated model" (and pointed "Gated dataset" to it); task 10 adds the spec's other entries.
- `/api/hub-lesson` was missing from `guideApiPaths.json` (task 1's route); task 7 added it.

Integration of tasks 2, 3, 4 and 7, and their review, 21 December 2026:

- `GET /api/hub-lesson/card` → `{"text"}` (`assets.model_card`): the folder must match its receipt by `stat`, then `README.md` alone is read and must have its recorded size and SHA-256; 409 `hub_model_not_downloaded` or `hub_model_files_changed`; `Cache-Control: no-store`. Listed in `guideApiPaths.json`.
- Downloads stay on without `sandbox-exec` (the card's text and step 4's script use the files on Linux). They are off only in the lab's Docker container (`MODELLAB_CONTAINER=1`, where neither step 3 nor `uv` exists): the status sends `downloads_off: true` and both POST routes refuse with 409 `hub_downloads_off`; the card step shows "Download turned off in the lab's Docker container". This is the design's "download turned off (Docker setting)" state.
- The lab stopping mid-download no longer cancels the lesson's Downloads entries (Downloads carries them on at the next start, as every download); at start `HubAssets.rejoin()` waits for them again when every file of a kind has a matching entry, so the status reads "downloading", not "absent". It starts nothing itself.
- Work folders in `hub-models/` are `.stage-<kind>-…` and `.old-<kind>-…`; each publish clears only its own kind's.
- Check the Hub now passes a fact's `now` on only as text of at most 200 characters, a number or true/false (else null), and `main_revision` only as 40 hex digits.
- A pinned file's name must match `[A-Za-z0-9][A-Za-z0-9._-]{0,127}` and is never `receipt.json`.
- The web's tests use the routes' real replies: `web/src/features/hubLesson/fixtures/status.json` and `check.json`, kept equal to the routes by `test_the_web_tests_use_the_status_routes_real_reply` and `test_the_web_tests_use_the_routes_real_reply`. Task 5 changes `latest_run` and must update `status.json` (and the type) in the same commit; the test says so.
- `examples/hub_models/README.md` is listed in the guides catalogue (`guideCatalogue.json`, `catalogue.ts`).

Task 8, built 21 December 2026 (not yet reviewed by a second agent):

- `LineExplainer` takes `example: PinnedExample` (from `web/src/content/hubLesson/`), not `lines`; one explanation may cover a small group of lines (a call written over two lines, a comment block), and a blank line is shown with its number but is not a choice. `displayLines(verbatim, firstLine)` takes the excerpt's first upstream line so every display line keeps its upstream number.
- `measuredKeys` is an array of `"<stage>.<name>"` keys (line 1262 has three inputs); `measuredFromStages(stages)` in `LineExplainer.tsx` builds the map from a run's `stages`.
- `web/src/content/hubLesson/excerpts.test.ts` also checks each excerpt's bytes and SHA-256 against `fixtures/status.json`'s `examples`, so a changed excerpt fails there too.
- `CodeStep` takes optional `measured` and `measuredAt` props; task 9 passes them from the latest run; without them the CLIPSeg lines show only their written explanation, and SAM 3's lines say they are not run.
- The line listbox is a registry entry, `hubLesson.code.line` (a view choice with `term: null`); the two "CLIPSeg: run in the lab" and "SAM 3: not run in the lab" switch buttons are exempt as views (`web/src/content/controls/exempt/hubLesson.json`).
- Glossary: task 8 added Bounding box, Hub token, Hugging Face processor, Image processor, Inference mode, Instance segmentation, Mask threshold, Post-processing, Python import and Segmentation mask, and widened Batch to say what it means outside training; task 10 adds Image segmentation, Zero-shot and Task tag.
- `HubLesson.tsx`'s not-built hint now reads "Steps 1, 2 and 5 work now." (task 9: "Steps 1, 2, 3 and 5")

Task 8's review, 21 December 2026:

- The four parts of an example are named without numbers ("Load: …", "Prepare the inputs", "Call the model", "Use the output: …") so they are not read as the lesson's steps 1 to 5.
- `LineExplainer` has a visually hidden `role="status"` line, empty until a line is chosen, that reads the new line's "why" and "what"; the focus stays on the code.
- `e2e/hub-lesson-code.spec.ts` covers the step in a real browser: 390 and 1440 px, both themes, keyboard choice, the SAM 3 switch, one `GET /api/hub-lesson`, nothing off the machine.
Task 5, built 21 December 2026:

- A fourth module, `hub_lesson/jobs.py`, holds the job folder layout, the shared native flock (`take_flock`, opened and checked as `NativeWorker._acquire_model_slot` does), the start-up `sweep` and `inspect_jobs`, written for the locked prior-job guard. The owner-approved line for the separate locked batch (the `gpt2_product` lock), in `chat_ownership.assert_jobs_settled` after `_export_jobs(data, budget)`: `from modellab.hub_lesson.jobs import inspect_jobs; inspect_jobs(data, budget)`. `test_inspect_jobs_is_ready_for_the_locked_guard` adds that line by wrapping and checks it. A folder is unsettled when it has the `launched` mark (written just before the child starts) and no confirmed `supervisor.json`.
- `RunSummary` is `{"id", "state", "stage", "stages": [{"name", "seconds"}], "error"}`; the web type has `stages` too (`status.json` is unchanged: `latest_run` is null on a new data folder). Protocol 1 sends the child's five stages only with its reply, so while the child works `stage` is `running_model`; `check_model_files` and `start_process` arrive as they happen, the child's five at the end.
- `X-Hub-Lesson-Request` must be ASCII JSON (at most 4,096 bytes), with non-ASCII characters written as `\uXXXX`: browsers refuse header values outside Latin-1, and the phrases must not go in the address. The page must escape them (`JSON.stringify(x).replace(/[\u007f-￿]/g, c => "\\u" + c.charCodeAt(0).toString(16).padStart(4, "0"))`).
- `"picture": "example"` is sent with an empty body; the server reads the fetched picture after `assets.verify_picture`. For `"own"`, the declared `Content-Type` must be the type the first bytes show (a PNG sent as `image/jpeg` is `hub_picture_unreadable`).
- `GET /runs/latest` nests the child's reply under `reply` (null until finished) beside `phrases`, `picture`, `picture_type`, `picture_width`, `picture_height`, `maps` (base64, null until finished), `peak_rss_bytes`, `rss_sample_count`, `sample_interval_ms`, `seconds`, `device`, `model_revision`, `limits`. `DELETE /runs/{id}` replies `{"id", "cleared": true}`.
- The busy refusal keeps the locked code `training_busy` with the message from `worker.work_status()` ("A training run is using the model slot.", "Training runs are waiting for the model slot, and they go first.", "Another model job is using the model slot.", or "The lab is stopping, ..." when the worker is closing); the flock held elsewhere is `model_slot_busy`; this lesson's own run is `hub_run_running`.
- The model files' state (stat only) is checked before the slot is taken (409 `hub_model_not_downloaded`, `hub_model_downloading`, `hub_model_files_changed`); the full re-hash under the slot failing makes the run `failed` with that code, before any process.
- Stop and the lab stopping: SIGTERM to the group, SIGKILL after 0.25 s, then `reap_owned_group`. A reply that arrived before Stop was seen is discarded. The lab's shutdown calls `HubRuns.close` before the worker's, and the worker's own `lease.cancelled` is treated as Stop.
- Also bounded: what the child writes into `output/` and `cache/` (64 MiB, `hub_run_wrote_too_much`). Every limit is in `process.Limits`; the lab's are `process.LIMITS`.
- A folder the sweep keeps (unsettled while the flock is held elsewhere) reads as `latest_run` with state `teardown_unconfirmed` and error code `hub_run_still_ending`; its picture is not served. A run the lab stopped mid-way whose exit was confirmed reads as `stopped` with `hub_run_interrupted`.
- `/api/system`'s `busy` and Delete lab data's idle check also ask `app.state.hub_runs.busy()` (the held lease already makes `work_status()` busy; this also covers the moments before the lease and a kept unconfirmed teardown). Storage needs no new kind: "Where the space goes" lists `hub-lesson` by its `reset_data.COLLECTIONS` name.

Task 5 review, 21 December 2026:

- The profile ends with two more rules: deny reads in the data folder (`job.parents[2]`), then allow the read roots again, without their parents. `seatbelt_profile` alone leaves a data folder outside `/Users`, `/Volumes` and `/private` readable whole, and lets the child list `hub-lesson/jobs/` and `hub-models/`. Shown under the real `sandbox-exec`; the tiny CLIPSeg still runs.
- A JPEG must have exactly one frame header, and a scan after it (the design's "more than one frame type").
- If `Popen` itself fails, the `launched` mark is removed (no child exists), so the folder reads as settled. Without this, the approved line in `assert_jobs_settled` would refuse every model job until a restart.
- `/api/hub-lesson/runs/latest` and `/runs/latest/picture` are listed in `guideApiPaths.json`.

Task 6, built 21 December 2026 on the owner's Mac (not yet reviewed by a second agent):

- Measured in three series through the lab's own routes on a disposable data folder and a spare port (`runtime/hub_models/measurement.json`, 26 runs): series 1 under heavier load from other agents' tests (6 to 19 s a run), series 2 under lighter load (3 to 4 s), series 3 with the code the lock names. Every series counts for the limits. Runs: the example picture with one, three and four phrases, a JPEG with EXIF orientation 6, a 4,096 × 4,096 PNG with four phrases and its JPEG with one, five Stops, and the two refusals (a 4,097-pixel-wide PNG, a GIF). The plan's "three times" became nine runs of the example picture with its three phrases, which all gave the same scores value for value.
- Limits: deadline 60 s (three times the slowest run, 18.9 s, rounded up to 10 s: 60); memory backstop 3.5 GiB (twice the highest sampled peak, 1,800,716,288 bytes, rounded up to 256 MiB, a rounding the plan did not name); the free-memory check equals the backstop (a run starts only when the computer has as much memory available as the run may use), where the plan said only "to match".
- The weights are float32, read from the safetensors header: 462 float32 tensors and 2 int64 tensors (the text and vision position ids, 274 values).
- From the task 5 review, before the lock: the lab's own Python (`-I -S -c FSIZE_LAUNCHER`) sets `RLIMIT_FSIZE` soft and hard to `job_write_bytes`, then execs `sandbox-exec` (same process and group), so no file the child writes can pass 64 MiB between checks; the total of `output/` and `cache/` is checked every watch tick (it was every eighth) and once more after the exit, before the exit code is read. Residual: several files written between two checks could together pass 64 MiB before the run is failed; each stays under it. A check is every 125 ms plus the time `_job_bytes` takes to walk `output/` and `cache/`, so a child that first made very many files would lengthen the gap; the deadline still ends it. If `supervisor.json` cannot be written after a confirmed exit, the `launched` mark is removed (or, failing that, the folder), so the folder does not block model jobs falsely; after an unconfirmed exit the folder stays unsettled. `inspect_jobs` passes over a plain file whose name starts with a dot (Finder's `.DS_Store`, `._<name>`), and still refuses a hidden folder, a link or any other name: such a file cannot hide a child, and refusing it would block every model job until the person found it.
- The web fixture `recorded-example-run.json` is `{"recorded", "route", "maps_file", "maps_sha256", "note", "result"}`, where `result` is `GET /api/hub-lesson/runs/latest`'s reply for run f14 as it came, except `maps: null`; the scores are `recorded-example-maps.f32` (1,486,848 bytes). No web type was added: `RunResult` is task 9's.
- The lock also has a `README.md`, as `chat_notes` and `chat_tuning_device` do; `measurement.json` holds the acceptance in the form `numerical-history.json` uses (`source_lock` as its `source_revision`, `independent_review` null until a second agent reviews it). `docs/architecture.md`'s "Source locks" paragraph names the new lock.

Task 6 review, 21 December 2026 (a second agent measured again on the same Mac with its own lab and data folder; `measurement.json`'s `independent_review`):

- The scores, statistics, maps file, classes, number types and Reproduce table were the same; times 2.9 to 4.3 s; a 4,096 × 4,096 JPEG with four phrases peaked at 1,819,328,512 bytes, 1% above the first highest peak, which the backstop's rule still makes 3.5 GiB. `test_limits_follow_the_measurement` counts the review's runs too.
- The lock gained two members, no member's bytes changing: `examples/hub_models/reproduce.json` (the record states what its commands printed) and `server/modellab/tuning/chat_process.py` (the supervisor builds the fence, the child's environment with its four threads, and the reaping from it; it is in the chat device probe's and evaluator's locks for the same reason). The routes, `picture_header.py`, `jobs.py` and `assets.py` are not members: they decide which requests start a run, and unit tests check them. Identity `4f9a6dfd7708b230d3ff5f0d037b653ed3d42d6d9b6378937137f0151d9c9fb3`; the first measurement's (`2f306088…`) is kept as `source_lock_measured`.
- The free-memory refusal printed the 3.5 GiB limit as "4 GiB" and could round the available memory up to the limit; it now gives both in tenths, the available memory rounded down (`runs.memory_low`).
- The independent-review field holds the review inline (date, the lock change, the runs, what was found) rather than a review document's path and SHA-256 as `numerical-history.json` does, because no review document may be added under `docs/`.
Task 9, built 21 December 2026 (the run step; not yet reviewed):

- `maps` holds sigmoid scores in [0, 1], not logits (the child writes `result.probabilities` and the server checks the range), so the page applies only the threshold. The table's lowest and highest logit come from the reply's `logits_min` and `logits_max`.
- `maskMaths.statisticsAt` is checked against `web/src/features/hubLesson/fixtures/statistics.json`, which `server/tests/test_hub_lesson_web_statistics.py` writes from `clipseg_segment.statistics` itself (three known grids, two thresholds, two picture sizes), not against task 6's recorded run, which did not exist yet; `fixtures/runLimits.json` is checked equal to `runs.py`'s picture and phrase limits, and the page reads the run limits from `limits` in `/runs/latest`.
- `GET /runs/latest` also sends `started_at` and `finished_at`, so the code step can say when its shapes were measured. `fixtures/standInRun.json` is the route's real reply after a stand-in run, normalised; `server/tests/test_hub_lesson_run_reply.py` keeps the two equal.
- `api.postBytes` sends the picture as the raw body. While a run is running the page also polls `/runs/latest` once a second, besides the `hub_lesson.stage` and `hub_lesson.run` events, so a missed event cannot leave it waiting.
- The picture is drawn at the reply's `image_width` × `image_height` (after EXIF orientation); if the browser's decoded size differs, the page says the squares may not line up.
- Run and Stop are one button position with two literal ids, so the focus stays; it is never disabled while a request is out (`aria-disabled`).
- Glossary: EXIF.
- Test seam for `e2e/hub-lesson-run.spec.ts`: the suite's lab cannot run CLIPSeg, so, as `own-qwen-fixture.ts` does, the spec answers the run routes with `page.route`: the status is the lab's real reply with the files marked ready, and a run's reply is `standInRun.json` with scores made in the spec; the picture is a JPEG made in the browser with EXIF orientation 6. The spec's first test reads the real lab's status and asserts the notice its platform should give. No server switch was added.
- Not built here: `YourselfStep.tsx` and its test (step 4, Reproduce). `/hub-model/yourself` still shows "This step is not built yet".

Task 9 review, 21 December 2026 (with the real CLIPSeg on this Mac):

- The page's numbers equal `clipseg_segment.statistics` on the same maps at all 19 thresholds from 0.05 to 0.95 for the example picture; boxes of drawn shapes in a tall PNG, a 4,096 px PNG, a large noisy PNG, a tiny PNG, a PNG with an eXIf orientation of 6 and JPEGs with orientations 5 and 6 land where the shapes are.
- A reply whose scores cannot be read (wrong length, or another number of phrases) is said inside the step with Clear this run, not by crashing the page.
- A run reopened after a reload copies its phrases and picture choice into the form only if the status named it when the step opened; for the person's own picture the step asks for the file again.
- The keyboard cursor's polite read-out speaks after 300 ms of rest; the threshold's `<output>` is `aria-live="off"`. Clear this run moves the focus to the run panel's heading.
- `fixtures/requestHeaders.json` ties the page's `X-Hub-Lesson-Request` to the server: the web test checks the page writes it, the server test sends it to the real route with the stand-in child. No end-to-end spec drives the real run routes: the stand-in is a constructor argument by design, never a switch the harness's server could be started with.
