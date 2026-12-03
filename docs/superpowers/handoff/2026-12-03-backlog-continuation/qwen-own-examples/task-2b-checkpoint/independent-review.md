# Own Qwen Task2b component2 independent review

Verdict: changes required for one P2 strict-format finding. No other confirmed actionable issue from this scoped pure/static review. Numerical save/restore and RecipeBackend execution remain unverified.

Reviewed private `/private/tmp/qwen-own-task2b`, report and four added files. Verified exact incremental patch `37acab2a41e90c030006316843ed63dceba4ae556eb8e353f41ee0d380a15bb9`, all four recorded file hashes and byte-for-byte reconstruction of the added files from the patch.

## P2: reject non-UTF-8 safetensors headers in the preallocation validator

`examples/standard_tools/qwen_examples/checkpoint.py:_json` passes raw header bytes to json.loads, which automatically recognises UTF-16/UTF-32. Consequently validate_bytes accepts a header encoded in either format, with correctly adjusted header length/digest/body offsets, although the actual safetensors header is UTF-8 JSON. The purported complete byte-format validator can therefore return a valid manifest for a file that the actual numerical loader cannot consume. This is an early-validation correctness gap, not evidence of tensor allocation, successful restoration, or state corruption.

Independent `/private/tmp/test_qwen_task2b_c2_review.py` reproduces both cases without importing torch/safetensors or loading a model. Output `/private/tmp/qwen-task2b-c2-independent-probes.log`: 2 failed, 3 passed. Explicitly decode byte headers as strict UTF-8 before parsing while retaining the existing bounded safe exception conversion. Nested manifest strings should retain their current string parsing. Include malformed-encoding refusal tests before tensor-loading code.

## Review observations and limits

Byte checks bind exact identity, supported save/cursor, supplied parameter inventory, CPU RNG length, exact tensor names/dtypes/shapes and contiguous complete nonoverlapping body coverage. Numeric booleans in layout fields refuse. Native serializer/restore paths lazily import numerical dependencies, check finite tensors and nonnegative second moments, require per-parameter optimizer counters, validate RNG using a separate CPU generator, stage live-state replacements and attempt rollback on commit failure. This is static inspection only: actual safetensors serialization, AdamW/RNG compatibility, rollback behaviour and resumed tensor parity have not been exercised.

Dispatcher validates operation/input/preparation/identity bindings, exact sequence, preparation roles, input-order twelve-step schedule, required save cadence and parent's exact latest-restore receipt before update/save. It rejects repeat or completed continuation and poisons itself following invalid output or cancellation after backend work. Close remains usable for a normal early stop, so it is not a proof of completed training. Future supervisor owns cleanup after poisoned dispatch.

RecipeBackend construction is dependency-light, takes only training rows and validates source/mask structure before optional imports. Open reuses fixed numerical recipe and checks fixed identity; actual update/save/restore call real numerical methods. Full target-byte proof and current authority remain required from a future custodian. All transitive fixed source/policy dependencies must be explicitly pinned later. No entrypoint, heavy/process custody, current permission, owned I/O implementation, readiness or source approval is supplied here; the report correctly states these boundaries.

Fresh independent supplied suite: **55 passed in 0.12s** across the five qwen_examples test files using the server interpreter, `PYTHONPATH=examples/standard_tools`, `--noconftest -o addopts=''`. Independent header/layout probes: **2 expected failures, 3 passes in 1.00s**.

No root edits, torch/model/tokeniser execution, native jobs, network, source-lock change or broad gates. Numerical acceptance is deferred regardless of this structural finding's correction.

## UTF-8 correction independently accepted

Verified exact fix `3c286a2b4bd6437765d8d35d37e58f6794f1500cb1f8b7872a57458285029054`, corrected four-file component patch `b54deb3c8ff26cd5ad89c6320956a073754c35f5b2a057092038ea8db13801fe`, and all four actual file hashes. Only checkpoint.py and its regression tests changed. Byte headers now decode as strict UTF-8 inside the existing fixed-error/suppressed-context boundary; nested manifest string handling is unchanged.

Fresh independent full pure component suite plus original five review probes: **62 passed in 0.15s**. Both originally failing header probes pass. No remaining actionable finding. Component2 accepted at pure/static implementation scope at this corrected identity. Actual numerical serialization/restore, RecipeBackend execution, guarded custody, source admission and readiness remain unproved and outside this acceptance. No native or root work performed.
