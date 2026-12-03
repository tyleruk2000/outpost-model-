# Task 5a native product component — frozen candidate for independent review

Baseline: private `git archive ed17877`, then exact accepted Task 2 `/private/tmp/gpt2-product-task2-fix1-package/full.patch` and Task 3 `/private/tmp/gpt2-product-task3-fix1/full.patch`. Root approved command/file/session/checkpoint seams before implementation and subsequently approved mandatory run ID and lineage revision. No root/shared edits. Seven owned files: three existing optional product files, two new optional helpers and two new optional test files.

Patch: `task5a.patch`, SHA256 `2cac81bc1e9157ce31f6dcd119c5411a5751d03dd1cee7e5c7eb1cf77202464b`. Per-file hashes: `hashes.json`. Proposed source-lock entries: `source-lock-additions.json`. Read-only `git apply --check` against current root passed. All 13 tracked original proof namespace files match `ed17877` byte for byte. No fixture-only proof selector is used; product admission remains the accepted shape/content validator. No policy/approval/source-hash manifest edited and no public activation added.

## Concrete parent/native interfaces

`ProductWorker(receipt, *, job_parent, lease, check_stop, operation=None, inputs=None, session_budget=None)` preserves existing admission-only callers. `lease.assert_active()` is checked; no app auxiliary lease is acquired here. Existing inherited native flock remains held through teardown. Ordinary run ownership must supply the run-generation lease bridge from Task 5b.

For prepare/train, all three new arguments are required. `SessionBudget(session_id, started_monotonic, deadline_monotonic)` is frozen; ID is 32 lower-case hex, times finite/non-boolean, `0 <= start < deadline <= start + 900`, and start must not be in the future. Parent passes the same immutable budget through all fresh segments. Explicit Continue may start a new budget towards the unchanged original goal. Parent watchdog, command deadlines and child before/after-command checks use the absolute session deadline. Segment start does not reset it. Existing stage/resource/disk/RSS/stderr caps remain in place.

`InputFile.capture(absolute_owned_path, limit=MAX_JSON or MAX_CHECKPOINT)` returns a frozen descriptor-checked byte/hash/stamp reference. Use `.record(fixed_name)` for the launch reference. Inputs map keys match operation file slots. Each file is copied into the held job directory before child launch; original identity is rechecked during copying, ordinary health checks and close. Reads are bounded `limit+1` even after a successful stat check. JSON rejects duplicate keys and non-finite constants. Names, lengths, SHA256s and operation fields are strict.

Operation shape:

```python
{
  'version': 1,
  'mode': 'prepare',  # or 'train'
  'asset_id': '<opaque>', 'asset_revision': '<sha256>', 'base_digest': '<numerical sha256>',
  'files': {'documents': {'name': 'documents.json', 'length': n, 'sha256': sha}},
  'training': None,
  'restore_step': None,
}
```

Preparation uses only `documents` / `documents.json`, whose content is Task 3 `DocumentReceipt.payload()` (internal only).

Training uses `preparation` / `preparation.json`, containing the **full** Task 3 `PreparedGpt2Inputs.payload()` envelope, including asset/document/preparation/consent and parent revision. A restore adds `restore` / `restore.safetensors` and an explicit `restore_step` less than original goal. There is no missing-checkpoint fresh fallback. `training` is the exact identity dictionary:

- `run_id`: 12 lower-case hex, reserved server-side before native work.
- `lineage_revision`: immutable descendant-config digest derived by parent, never a browser assertion.
- `asset_id`, `asset_revision`, `base_digest`.
- `preparation_revision`: full parent preparation-envelope revision.
- `product_preparation_revision`: `body['preparation']['revision']`.
- `goal`1..40, `seed`0..2147483647, finite `learning_rate`1e-6..0.01.
- `runtime_revision`, `source_revision`, `guard_revision`, `policy_revision`.

Execution identity follows Task 2 exactly: runtime revision = canonical runtime-policy digest; policy revision = SHA256 of original policy file bytes; guard revision = canonical digest of platform, source revision and raw policy revision. Task 3's separate internal canonical policy digest is also checked during preparation reconstruction. Current source revision comes from checked product sources, not browser input or a historical proof receipt.

Protocol remains v2. Requests <=8 KiB, replies <=256 KiB. Exact empty payloads for inspect/preflight/prepare/open/restore/update/close/probe; `save` accepts only `{name: 'step-N.safetensors'}` with N0..40 and exact actual cursor. Compare remains reserved/fail-closed. No text generation.

Normal flows after the constructor's guard probe:

- Prepare: `inspect {}` → `prepare {}` → `close {}`. Worker writes `output/preparation.json` exclusively (<=128 MiB), returning only fixed name/length/SHA/revision/target counts and `available=False`. Payload never goes through the control frame.
- New run: `inspect {}` → `open {}` → `save {'name':'step-0.safetensors'}` → `close {}`.
- Next segment: `inspect {}` → `restore {}` at explicit committed step → `update {}` → `save` exact next step → `close {}`.

The native state machine requires saved zero before any update and saving each current step before another update. It refuses updates past goal and completed-goal restore. Task 6 must close/reap after each save before publication and hold scheduler ownership across fresh segments. A save reply is **not** publication authority. Supervisor receipts retain confirmed child exit, return code, failures and session budget; uncertain/nonzero/orphaned exits remain failures.

## Numerical and checkpoint implementation

`gpt2_product.training.Training(base, full_prepared_body, identity, *, source_revision)` validates exact source/lineage/runtime/policy/goal/settings and reruns only bounded original-tokenizer preparation to establish Task 3 whole-document/dedup/split/EOS/window/target semantics before constructing a model. This does not fit or alter the dictionary. It derives a separate legacy numerical preparation digest for the unchanged reviewed `gpt2_tuning.Recipe` validator. Product and numerical digests remain distinct and are both bound.

`Training.restore(..., CheckpointReceipt, source_revision=...)` validates all product identities, numerical manifest and named tensor/shape/dtype/counter/moment/RNG evidence before model construction. New product safetensors metadata has exactly the original numerical `manifest` plus a `product` manifest (version, full identity and numerical preparation digest). Only the extra product metadata is stripped in a bounded in-memory header view for the unchanged proof container validator; every tensor payload byte and offset is preserved. The saved product container itself is never relabelled as a proof artifact. No pickle or parent torch.load.

One original CPU FP32 base is constructed per open/restore segment. Reuses the exact rank4/alpha8 c_attn fan-in/fan-out recipe, frozen base, preserved original dropout, AdamW, actual CPU RNG and sampler states. Actual adapter/moments/counters/RNG/sampler tensors are saved, <=16 MiB.

`checkpoint_budget(base, goal)` derives named adapter shapes from admitted config and conservatively budgets adapter + two moments + counters + two CPU RNG states + the bounded header, `goal+1` retained checkpoints and two transient writes. Native open/restore checks this before model allocation. **Task 5b/6 still must perform equivalent parent metadata-only pre-run disk reservation before child/run creation**; do not import this optional numerical module into the parent. The helper is not a replacement for that lifecycle admission gate.

## Validation and TDD

Optional interpreter: `/Users/tylerallen/Documents/projects/outpost-model-/examples/standard_tools/.venv/bin/python` (Python3.13.5). Disposable authored development fixtures only. No actual guarded product/native jobs, full-size model, owner data, downloads or outward calls. Existing supervisor regression tests start only their disposable idle Python processes; fresh restore test starts one ordinary tiny-fixture Python process, not the native guard.

RED logs:

- `red-execution.log`:10 failing missing execution/protocol checks.
- `red-training.log`:14 failing missing training implementation.
- `red-commands.log`:2 failing operation/worker command paths,24 existing passes.
- `red-supervision-extension.log`:2 failing shared-deadline/staging seams,11 existing passes.
- `red-lineage.log`:2 failing mandatory run/lineage fields.

Final command:

```text
<optional-python> -m pytest examples/standard_tools/tests/test_gpt2_product_execution.py examples/standard_tools/tests/test_gpt2_product_training.py examples/standard_tools/tests/test_gpt2_product_supervision.py examples/standard_tools/tests/test_gpt2_product_preparation.py -q
```

**74 passed in11.83s**, `final-tests.log`. Includes:

- Fixed requests/slot names, duplicate/nonfinite JSON, strict finite session bounds and a second segment retaining the original absolute deadline.
- Descriptor/hash/identity replacement and link refusals; bounded launch input staging; prior product guard/lifecycle regressions preserved.
- Real tiny base dropout `.1`, exact zero adapter effect and empty optimizer, actual first adapter change with every frozen base tensor unchanged.
- In-process and fresh-process interrupted restore/next-update parity: every named adapter, moment, counter, CPU RNG and sampler tensor bitwise equal. Original bundle moved before fresh restore; original file hashes unchanged.
- Each identity mismatch including run/lineage, goal/settings and runtime/source/guard refuses before model construction. Product metadata extras, NaN, negative second moment, wrong counter, missing sampler and wrong step refuse before model allocation.
- Actual in-process worker inspect/open/save0/update/save1/close through bounded protocol; actual prepare output reference hashes match file bytes, replies contain no document/window payload.
- Deadline expiry after preparation suppresses success reply; any staged file remains unpublished output for Task 6 cleanup, never completion evidence.

## Outstanding integration and limits

Independent review required before root integration. Root Task4 source list/manifest must reconcile its newer parent service entries with the proposed new native dependencies; old source lock intentionally no longer validates these modified files until root freezes the full new source inventory. Approval stays unavailable until separate matching source/runtime/guard/product acceptance. No old proof relabelling.

Parent Tasks5b/6 own run identity reservation, current model/data access, parent disk admission, ordinary queue/generation lease, exact original-operation retry semantics, checkpoint publication after confirmed teardown, storage journals/recovery, reset/delete/retention/reference guards and dataset-independent retained-child restore. This candidate is not whole-product activation, guarded-resource acceptance or a model-quality claim.
