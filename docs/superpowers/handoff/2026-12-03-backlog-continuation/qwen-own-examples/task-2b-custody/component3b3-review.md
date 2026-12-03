# Component 3b3 independent review

Verdict: changes required before component acceptance. No production or native approval is implied by this review.

Frozen patch SHA256: 71de4d9d3057e89b22a24874264fda8ec8e92fd3cd5af6a22192a397451547a5. All five source hashes in component3b3-hashes.json independently match the private tree. Read report and implementation. Fresh scoped author tests: 17 passed in 1.30s. Independent negative probes: 3 failed in 1.82s, demonstrating the findings below. No models, tokenisers, subprocesses, runtime probes, root edits or native work. Original files/package unchanged.

## Findings

1. P2 — acceptance context can be rebound through mutable path. QwenPreparationAcceptance.recheck checks the held original folder/marker/data identities but never binds public path back to them. checked_execution uses acceptance.path/data to check the actual worker root. Changing path to another disposable root leaves acceptance.recheck successful while redirecting that context check. Bind the path used for admission to immutable held identity; refuse rebinding. Probe: test_acceptance_path_rebinding_cannot_move_isolated_context.

2. P2 — original-asset gate validates declared identity and metadata but not original bytes. AssetReceipt is a publicly constructible dataclass; its recheck is metadata-only. A genuine receipt over nine one-byte files carrying the original revision and filenames progresses into source admission. Existing chat_assets._verify_handles enforces original manifest sizes/hashes through checked handles; this gate needs equivalent verified-byte authority. The probe uses genuine scheduler-issued OperationBinding and matching request, with an abort sentinel at source inventory. It does not manufacture positive execution authority: missing future modules still make the normal path unavailable. Probe: test_typed_nonoriginal_asset_refused_before_source_admission.

3. P2 — failed directory construction can lose custody and report clean closure. Pins.add appends a HeldDirectory only after its constructor returns. That constructor allocates ancestors, then calls close on failure; an uncertain close can escape before Pins retains the object. Pins.close then sees no items and sets closed=True. The independent probe uses the real constructor, injected ancestry-check failure and uncertain os.close, verifies allocated handles survive, and observes the false clean result. Test cleanup explicitly closes its disposable handles. Retain a preallocated owner before construction and preserve sticky uncertainty without retrying possibly reused descriptor numbers. Audit the acceptance issuer's analogous construction boundary. Probe: test_failed_directory_constructor_cannot_be_reported_clean.

Additional source-authority correction: checked_execution reopens runtime/chat_tuning/policy.json by pathname after hashing/pinning that source. Parse the bytes returned from the verified pin instead. The fresh pathname read is not the checked bytes and could observe a transient substituted parent tree even if final original pins remain intact. This is an inspection finding, not a demonstrated native execution or positive-authority bypass.

## Evidence and boundaries

Probes: /private/tmp/test_qwen_c3b3_review.py. Log: /private/tmp/qwen-c3b3-independent-probes.log. Command, from /private/tmp/qwen-own-task2b:

    PYTHONPATH=server:server/tests:examples/standard_tools:examples/standard_tools/tests /Users/tylerallen/Documents/projects/outpost-model-/server/.venv/bin/python -m pytest --noconftest -o addopts='' /private/tmp/test_qwen_c3b3_review.py -q

The intent marker is explicitly production_ready=false and synthetic intent tests do not claim measured/runtime approval. Future qwen_process and supervision sources are absent; no current executable authority is available. LaunchDescription remains a strict immutable description with bounded canonical payload, exact descriptor roles/modes and plan/profile joining; actual descriptor ownership, guard enforcement and native settlement belong to later components. Static import closure and package METADATA evidence are appropriately described as prospective and limited, not proof of installed executable behaviour.

## Correction rereview — accepted at component scope

Independently verified corrected full patch f952bf19eaee405e8320379cbca4901d8f753d93ebb218deb1838f50bd58b08f and incremental b356bbebd443946ae7c921dd96e4ee0fa3733773885718880a2233a43d2f9df2, plus all six fixed file hashes. Original frozen package remains preserved.

All three original independent negative probes now pass. Fresh bounded run: 25 passed in 2.16s, comprising the original execution/launch tests, five checked-in review regressions, and three unchanged independent probes. No native/process/model/tokeniser execution or root edits.

The acceptance context now derives from retained original absolute path parts and refuses rebinding of either convenience path, including simultaneous aliases. Original asset verification checks the fixed manifest digest (independently confirmed 78c18f2779924e2f9427fd085d00022d91d7865a660777f35a047de7069cfd8f), all original sizes, and streamed SHA256 with binding checks between bounded blocks. This review did not open actual model assets or manufacture positive executable authority.

Pins and issuer now retain preallocated RetainedDirectory before construction. Its uncertain-close flag prevents a second attempt using possibly reused descriptors; Pins retains failed items and cannot report closed after uncertainty. The issuer regression confirms exception.owner retains the partially constructed folder and subsequent close does not retry. Fixed runtime policy parsing consumes the exact captured bytes hashed into source inventory, removing the fresh pathname authority read.

No actionable finding remains in this correction. Acceptance is limited to this intent/checked-description component. Missing future supervisor sources still prevent positive execution authority; actual launch, source approval, guard behaviour, native settlement, and production readiness remain explicitly unproved and outside this slice.
