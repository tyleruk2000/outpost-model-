# Exact saved-model observation foundation

Task lab-g3c.1. The scoped patch is ready for independent technical review. No commit, service, external action, owner data or Outpost access was part of this work.

## API and identity

`POST /api/runs/{run_id}/model-state` accepts the required integer `step` (0 through 10¹⁸−1), an optional 64-character lowercase hexadecimal `expected_revision`, and the strict boolean `confirm_private` (default false). Extra fields and coercions are refused. All endpoint responses use `Cache-Control: no-store`.

The frozen manifest contains `run_id`, `step`, `kind` (gpt), `format` (checkpoint or snapshot), `file_bytes` (exact selected descriptor length) and `revision`. Architecture includes model dimensions, head size, dropout, all six switches, unique parameter count and the actual supported float32 payload bytes. Settings include the saved seed, batch size, steps, learning rate, weight decay, warm-up steps, gradient clip and sampling. Tokeniser contains only its catalogue ID, type and frozen training-byte SHA-256. Capabilities derive from the actual GPT build. A snapshot or archived run omits the local full-checkpoint one-step ability. Other views retain their own data-availability requirements.

The known source is selected through RunStore.get(measure=False, recover_placed=False) and RunStore.open_step(require_settled=True). Local weights additionally use a no-follow descriptor chain and single-link regular-file checks. Named and archive reads retain their verified descriptor. An exact device/inode/size/mtime-ns/ctime-ns version accompanies the captured bytes. Run/config/privacy/format and descriptor identity are checked again before native decode and after all callback calculations. The public revision is Chat’s existing digest over that descriptor identity and the reconstructed frozen tokeniser. It is an opaque identity of that saved version, not a portable content hash. Old catalogues or files lacking frozen evidence refuse inspection. Scratch and other kinds report unsupported explicitly. No mutable catalogue tokeniser or path-keyed adapter cache is used.

Private GPT access without explicit acknowledgement fails before loading weights or checkpoint metadata. Missing privacy evidence refuses. Private dataset names, paths, split text, arbitrary settings/checkpoint objects, optimiser and RNG contents never appear in the manifest. The route returns existing structured errors for missing steps, stale selection, evidence mismatch, unavailable storage/transfer and private acknowledgement, plus model_state_busy, model_state_unsupported and size limits. Pending named placement is never recovered by the reader.

## Server contract

`observe(data_dir, sources: tuple[Source, ...], measure: Callable[[Observation], T]) -> tuple[T, ...]`. A Source holds its run_id and frozen StateRequest. Supply one or two independently authorised sources, possibly from different runs. All sources are selected and checked for file size before either payload is read. Each callback gets its own immutable manifest and `parameter_window(name, start, count)` (a tuple of exact CPU floating-point values, row-major). Each window is bounded to 1–1,024 actual cells. The view releases all weights when its callback exits, including exceptions. Results are returned only after BOTH sources pass the final identity/privacy check. Trusted callbacks must retain only bounded results and never publish while running. No large model or cache is retained across requests. Future cross-run comparisons must additionally check the dimensions, names and tokeniser identity appropriate to their claim.

## Resource and format decisions

One process-wide inspection slot refuses immediately; HTTP admission occurs before thread-pool dispatch. The request body is at most 1,024 bytes. Each file is at most 96 MiB, and each model at most 32 MiB of unique float32 weights. Bounds for a GPT are 12 layers, 16 heads, width and context 1,024 and vocabulary 8,192. The native lab writer’s uncompressed protocol-2 ZIP uses at most 1,024 entries, 128 KiB of directory and 2 MiB of metadata. The non-executing metadata reader recognises the writer’s data-only records, validates all contiguous storage declarations against actual ZIP members before native allocation, allows only dense float32 and byte tensors of rank ≤2, bounds opcode/tree work to 100,000 and limits nesting to 32. Native CPU materialisation uses torch.load(weights_only=True, map_location="cpu") on the *same immutable bytes*. The actual returned weight keys, dtypes and shapes are checked. Local data providers cannot supply a path, unpickler, model class or upload. The tokeniser reuses the existing validated reader (1 MiB file/expanded pieces; at most 256 bytes per BPE piece). A new PyTorch writer format or different kind needs deliberate support.

The 32 MiB parameter cap and 1,024-cell callback window are distinct from the 96 MiB file/decode cap. A full checkpoint temporarily includes optimiser/RNG/metadata on load. Files are read and decoded one at a time, and temporary bytes and auxiliary state are released before another arm. These byte limits are not a hard OS RSS quota. GPT shape validation builds the native GPT on the allocation-free meta device; no CPU initialisation draws, GPU allocation, live model changes or mutable adapter cache are involved. The selected model tensors are already native CPU float32, with shared parameter storage accounted once. Snapshots deliberately omit optimiser and generator state. A full slot requires the saved optimiser/state groups and byte generator state; this manifest does not promise a complete optimiser-state audit or deterministic continuation.

## Verification

The first actual saved-step API test failed at the absent route. Further red cases caught missing settings, privacy before decoding, path disclosure in catalogue errors, missing no-store on refusals, corrupt pinned versions, invalid full formats and snapshot capability overclaim. Dedicated cases cover actual private full 0 and 24, an ordinary named snapshot with all six switches off, a real 300-piece BPE model, safe exact windows against separately loaded CPU tensors, linked files, archive disconnect, bounded requests, file and metadata limits, layout/dtype/alias checks, missing history, pair consent, two-source replacement, rewind, promotion, interleaved training RNG, a cached live adapter and slot cleanup. The interleaving test draws genuine global-generator numbers in the training lock on either side of a second thread’s inspection and compares them against an independently advanced generator. Focused tests use authored temporary labs only. Repository-wide release gates belong to root integration.

Five additional observations from two newly trained, temporary authored runs were verified through the actual HTTP route and typed reader against separately loaded native CPU tensors. The exact source SHA-256, revision, frozen tokeniser digest, counts, file sizes and first three values are recorded below. Temporary source models were removed after verification.

```json
[
  {
    "run_id": "34d6e93c6f54",
    "step": 0,
    "format": "checkpoint",
    "revision": "8516e8e4f7b0654a8edad48ef4b0c2d65a3ca21dfab80abc51e559145d187386",
    "model_count": 106240,
    "model_bytes": 424960,
    "vocab_size": 32,
    "source_bytes": 450121,
    "source_sha256": "7b74d3c98e1e5b80693f7cf0bf9f6f258f24a9b2babb6b49feb01409d1da7191",
    "tokeniser_sha256": "74c3aa27aebde49d8903b3e6b8d616e5960abbf3d5e5f7509e16617b968e152e",
    "first_three_tok_weights": [
      -0.00815904513001442,
      0.021957632154226303,
      0.006667719222605228
    ]
  },
  {
    "run_id": "34d6e93c6f54",
    "step": 12,
    "format": "checkpoint",
    "revision": "275b47e9940f9ee4d5ef50cfad774830edf1faa8f17b57cd48da29d604160b7d",
    "model_count": 106240,
    "model_bytes": 424960,
    "vocab_size": 32,
    "source_bytes": 1322331,
    "source_sha256": "b5b05568a901a8361a0208d28d432f09c5361a1981ab35f5ce980fa5c10e35ae",
    "tokeniser_sha256": "74c3aa27aebde49d8903b3e6b8d616e5960abbf3d5e5f7509e16617b968e152e",
    "first_three_tok_weights": [
      0.01830374449491501,
      0.047485947608947754,
      0.015118916518986225
    ]
  },
  {
    "run_id": "34d6e93c6f54",
    "step": 24,
    "format": "checkpoint",
    "revision": "bf016ebbde136f826666f153a94acecf496d922374ab21c0399999218e28df5a",
    "model_count": 106240,
    "model_bytes": 424960,
    "vocab_size": 32,
    "source_bytes": 1322331,
    "source_sha256": "c681593fd19f72bc7646c9612e337b664f358549eb6e77934a42ce916f84d38d",
    "tokeniser_sha256": "74c3aa27aebde49d8903b3e6b8d616e5960abbf3d5e5f7509e16617b968e152e",
    "first_three_tok_weights": [
      0.028827762231230736,
      0.054771505296230316,
      0.02265390381217003
    ]
  },
  {
    "run_id": "4d1fde15cdaf",
    "step": 1,
    "format": "snapshot",
    "revision": "b3432435dfd2296d9dcc96368f718794ce26326f8d4a36e6693d946e1655425c",
    "model_count": 37376,
    "model_bytes": 149504,
    "vocab_size": 32,
    "source_bytes": 156805,
    "source_sha256": "08d152199d54437da312a6b3350b9798b1af618c3a248930bbb6d6aa25543eaa",
    "tokeniser_sha256": "74c3aa27aebde49d8903b3e6b8d616e5960abbf3d5e5f7509e16617b968e152e",
    "first_three_tok_weights": [
      0.01264528650790453,
      0.03216686099767685,
      -0.014415327459573746
    ]
  },
  {
    "run_id": "4d1fde15cdaf",
    "step": 3,
    "format": "checkpoint",
    "revision": "658dbcd0b58c9400a3050feb1fb8b5741448710af3b0ae7d6a0e340c37bd01c6",
    "model_count": 37376,
    "model_bytes": 149504,
    "vocab_size": 32,
    "source_bytes": 469608,
    "source_sha256": "25cf3b014643ec5dfe03a36ecd376de74226b04d38df2a67ab188913a0c1e263",
    "tokeniser_sha256": "74c3aa27aebde49d8903b3e6b8d616e5960abbf3d5e5f7509e16617b968e152e",
    "first_three_tok_weights": [
      0.012642821297049522,
      0.03216058760881424,
      -0.014412516728043556
    ]
  }
]
```

## Owned patch hashes

SHA-256 of exact workspace file bytes at review hand-off. app.py contains its two registration lines.

- `0bc090449e31d10f1bb5018c78853ce6ad44b75d284f07132aa8520b478c81b8`  `server/modellab/app.py`
- `4c4789f75c3324bcaba1c03a74fbaae25e75f50270aa853e5a329b08acfa7c78`  `server/modellab/inspect/checkpoint.py`
- `89cb4e22235cc13467969edc99d33a70e60f01b2c588337b70ea6d02e8576909`  `server/modellab/inspect/checkpoint_decode.py`
- `1673a9ec065c002595fb28b8e74de0fa20365bd068818f8ec53509fd56841e6e`  `server/modellab/inspect/checkpoint_metadata.py`
- `78712c07d1d5bf8b642c9f0edd0e2c6ca8bf8d35576cb5c19d68240356b43a43`  `server/modellab/inspect/model_state_routes.py`
- `f8dd093b63703912880086ef7ad84a2dab171341329f3ebd1bda708c825730fa`  `server/tests/test_model_state.py`

SHA-256 of the app.py git diff: `f1956d68b762878a97ab7b007e1e9618d2d5689431f2a7bbbc0454360dde3943`.

The final targeted gate exited 0 with 149 tests passing in 20.34 s, including all 40 dedicated cases. Command from server: `.venv/bin/python -m pytest -q -n 0 tests/test_model_state.py tests/test_training_lesson_inspection.py tests/test_chat_walkthrough.py tests/test_input_evidence.py tests/test_storage_runs.py tests/test_data_locations.py`. The separate fixture capture also exited 0. All six listed patch files await independent review before downstream use.

## Independent review, correction round 1

The four findings in /private/tmp/modellab-microscope-foundation-review.md have been addressed. This section supersedes the initial format, read-authorization and capability descriptions above.

1. **Container agreement.** The lab accepts one contiguous native ZIP beginning at byte zero, with matching local and central records, declared member lengths and streaming data descriptors, a recognised uncompressed PyTorch container version and byte order, and an exact ordinary/ZIP64 end. Prefixes, trailing bytes and concatenated archives are refused before native materialisation. Python validates the actual stored metadata and storage contents, then supplies only those members plus version/byte order in a newly written ZIP under a fixed root. The native CPU weights-only loader therefore cannot choose a different source container or dispatch through the original bytes. Formatting hints and serialization IDs are discarded. The fresh container adds a bounded temporary copy (up to the selected file budget plus bounded ZIP directory/header overhead; streaming transfer uses 64 KiB chunks). Whole-checkpoint decode can still exceed the model's parameter payload in memory. Synthetic header/footer tests intercept the native loader, and a positive real-writer test compares the exact republished members with their validated originals. Native numeric comparisons, BPE, named storage and archive tests remain green.
2. **Privacy recheck.** Each arm reacquires current run authorization, verifies its run/config/format and pins the matching descriptor together under the transfer lock, immediately before its first payload byte. A changed second arm with missing private consent produces a refusal even before raw file bytes or metadata are read. The transfer lock is released during expensive work. The pre-native and post-calculation checks remain, including a final check of both sources.
3. **Capability scope.** The capabilities list covers read-only GPT views supported by the verified model build. It excludes one_step for *all* formats. A full slot validates the structural presence of saved training state; it does not establish that an optimiser, RNG, dataset or training session can be restored. This keeps the original saved weights inspectable even when the byte generator is correctly shaped as a vector but unusable for resuming. A one-byte native generator record was used to verify the manifest makes no replay promise.
4. **Pinned files exceeding the file-size limit.** An unpinned selection remains HTTP 413 checkpoint_too_large. Any expected_revision selecting a descriptor over the file-size cap returns HTTP 409 checkpoint_revision_unavailable before any payload read. This is intentionally the same for a previously admitted microscope revision and one obtained via Chat: the service cannot establish whether that version changed or was always too large without verifying its tokeniser. UI recovery is to refresh the available steps and select a smaller file.

### Correction evidence and hashes

Seven targeted cases covered the four findings. On the original reviewed bytes six failed as expected (leading/trailing layout, validated members, per-arm consent, replay claim, size-policy); the concatenated-native case already refused. Two pytest teardown errors in the initial negative run were the mocked native-loader fail-fast escaping the test server; neither occurred after correction. The first broad positive run identified Python 3.15's ZIP64 end-record position semantics. Correcting that check against the actual 22-byte final footer restored native-writer acceptance.

- Final focused run from server: `.venv/bin/python -m pytest -q -n 0 tests/test_model_state.py` — 47 passed in 7.35 s, exit 0.
- Final related run from server: `.venv/bin/python -m pytest -q -n 0 tests/test_model_state.py tests/test_training_lesson_inspection.py tests/test_chat_walkthrough.py tests/test_input_evidence.py tests/test_storage_runs.py tests/test_data_locations.py` — 156 passed in 20.58 s, exit 0.
- The exact fix-only diff passed forward apply-check on a copy of the independently reviewed base and reverse apply-check on the fixed workspace. Path `/private/tmp/modellab-microscope-foundation-fix1.patch`. SHA-256 `f463c1ed712f21c7eac29af83cb41688d691e252f5e8b176205928505a2995b4`.
- `server/modellab/inspect/checkpoint.py` fixed SHA-256 `f75bc29ca73cfa2e14a24302c07f331eee8fe075c5d64bc3d6a4a9054d3bf7a9`.
- `server/modellab/inspect/checkpoint_decode.py` fixed SHA-256 `b3165ebae5d2872920a7f01838cebf93461ba18af0799efedcfe0de482fb28e0`.
- `server/tests/test_model_state.py` fixed SHA-256 `e3eb8b13afbda14fbbe200f83774037af3792096cada1a49b1bb34a597e3f0aa`.
- The remaining three owned files have the SHA-256 values listed at the original hand-off. No initial-state, memory, web or unrelated files were edited during this correction.
