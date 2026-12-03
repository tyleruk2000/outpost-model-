# Device eligibility and measured-read contract amendment

Candidate for independent review, not integrated. Base commit `7f8dc3f3da2df346a30eff852aafa1ebd66f3177`. Only owned source/test/JSON paths changed in the private archive at `tree/`; no main code edits, downloads, model runs, helper implementation or full gates. Root owns independent review, integration and release.

## Plan and execution record

Approved staged plan: implement the accepted admission proposal's contract seam only; isolate from root; inspect actual Task 2 reply and Task 5 mocks; write rejection/mapping/preservation tests; implement schemas; run focused contract and asset regressions; freeze patch and migration examples for review.

1. Archived exact base to private checkout; baseline 41 contract tests passed.
2. Added missing-seam tests, observed 37 failures/41 passes (`red.log`). Implemented strict DeviceCheck, DeviceStatus migration, DeviceCheckRequest, measured native-open inventories and checkpoint file bytes. Initial green: 78 contract tests.
3. Coordinated helper identity with native worker owner: distinct required `probe_revision` (helper code) and `source_revision` (numerical worker). Test observed missing helper-identity failure (`probe-red.log`), then passed. Added real accepted preparation digest regression.
4. Found Pydantic numeric Literal accepts equal-valued floats even in strict mode. Added 3 rejection tests (`strict-red.log`, 3 failed/81 passed), changed new fixed integer dimensions to strict bounded ints with equal lower/upper bounds. No shared Strict/older models changed.
5. Final focused contract+asset run: **110 passed**, `final-tests.log`. Full command used existing installed server interpreter with `PYTHONPATH` pointing at private tree; no installation needed. `git apply --check admission-contract-full.patch` passed against base root. Root bead modifications were observed during final status, not touched by this task.

## Owned deliverables

- `server/modellab/tuning/chat_lesson_contract.py`
- `server/tests/test_chat_tuning_contract.py`
- `server/tests/fixtures/chat_tuning_native_open.json` — actual `opened` payload copied from Task 2 retained CPU release result, no synthetic run provenance added to that fixture.
- `server/tests/fixtures/chat_tuning_accepted_preparation.json` — accepted real preparation from that same result, used only for digest stability.

`admission-contract-full.patch` and `admission-contract-incremental.patch` are identical for this initial amendment, both relative to base 7f8dc3f. No previous amendment was applied. `deliverable-hashes.json` records before/after source hashes and patch/schema/example hashes. `contract-schemas.json` and `contract-examples.json` are exported review/UI migration artifacts, not additional repository edits. Schema illustrations remain explicitly synthetic; they are not numerical proof. The native observation fixture and the sample outer run identity in tests are deliberately distinct: the test verifies direct wire mapping, not authentication of the historical run.

AST source-section comparison confirms `Preparation`, `DeviceAdmission`, and `verify_admission` source bytes unchanged (`preserved-contract-sections.json`). The existing illustrative preparation JSON SHA-256 remains `d8e3e9e2c227b2db9bb0c1c24d733cff49fa79e6d3c0ea6ae3241ea0386fd521`; the actual canonical preparation revision remains `4f266e8c698c47871093b8ca2abd8f95b00e543f94aa7a7756aa0c235baf56e8`. Regression computes the latter from the validated dump excluding only preparation_revision.

## UI and Task 3 migration

**Breaking readiness clarification, approved by root:** `DeviceStatus.admission` is removed and rejected as unknown; `DeviceStatus.check` holds `DeviceCheck`. `ready` means checked eligibility to queue, never permission to execute a native update. Missing matching check/device/evidence/runtime/profile refuses ready. `unavailable` prohibits check AND all duplicated evidence/runtime/profile fields, preventing retention of stale successful provenance. Task 5 `deviceReady`, its TS interface and ready mocks must change together; current mocks use `f.device_admission` and must use `f.device_check`. Setup default now says the device has not been explicitly checked in this app session. New strict request export `device_check_request` accepts asset_revision/device only. No route is implemented here.

`DeviceCheck` fields and semantics:

- `scope='queue-eligibility-only'`; exact supported Darwin/arm64/15.6.1/Apple M2 Max; `device` equals actual `observed_device`; FP32 dtype and finite actual `probe_result`.
- `app_instance_revision` identifies the current server registry lifetime; `source_revision` identifies exact reviewed numerical worker source; `probe_revision` separately identifies the lightweight helper; `numerical_history_revision` identifies the checked bundled historical proof.
- runtime/asset/stable `guard_policy_revision` match frozen contract values. `profile_revision` and `session_revision` describe the **completed check**, not the future training job. `DeviceStatus.guard_revision` remains this historical profile digest for continuity with the existing duplicate field; do not replace it with the policy digest.
- `native_device_verified`, `guard_boundary_verified`, `parent_backstop_verified`, `resource_checks_verified` must be strict true booleans; `model_opened`, `training_performed`, `inference_available` must be strict false booleans. In this record native_device_verified refers only to the lightweight actual device operation. It is not model-open proof.

DTO validation checks shape/consistency, not evidence truth. Registry must verify trusted history/source/helper digests, actual child observations and watchdog installation, cache invalidations and app-instance lifetime. Fresh live `DeviceAdmission` remains mandatory inside each training worker's shared slot after actual model-open; unchanged `verify_admission` compares its own fresh session/profile. Do not convert cached DeviceCheck into live admission, or compare a new job against the completed check's transient profile.

**Additive read fields:** `RunEvidence.model_observation` is null by default with `model_observation_unavailable_reason='A native model-open observation was not recorded.'`. For available evidence supply a matching run_id/identity plus observation_revision/source_revision, and directly pass native `inventory`, `frozen_parameters_digest`, `adapter_inventory`. It validates known architecture, bounded counters, tied aliases/offset spans, strict exact named q/v LoRA shape set, count totals and device binding. The shape/count values must come from actual native open; fixed schema expectations are validation, never a substitute for measuring them. There is no invented live base dtype/device field. Default absence supports older evidence; present observation requires explicit reason=null.

`Checkpoint.file_bytes` is nullable with `file_bytes_unavailable_reason`, defaulting to an explicit older-evidence reason. Present size is a strict positive integer <=16 MiB and requires reason=null. Derive from the checked completed saved descriptor and verify against save receipt. No addition to the native safetensors manifest, no self-referential digest/length, and no preparation model/default changes. Task 2 existing `step_evidence` continues to validate with absence defaults; Task 3 should supply actual final file size on dedicated reads.

Source inventory includes unique live elements/tensors separately from stored/alias-inclusive counts and stored BF16 elements. No memory-peak or historical inference claim is implied. Direct inventory mapping is bounded to 112 exact adapter names, two alias records and a single measured stored dtype; other architectures/dtypes require an explicit future contract review.

## Not claimed complete

No queue, registry, device helper, routes, UI migration, source authentication or lifetime enforcement is implemented by this contract patch. No inference, expanded hardware/OS or changed recipe. Independent review is still required before root applies it. Root should review especially history/helper provenance semantics and unavailable-state migration, then hand the frozen exports to Task 3/5.
