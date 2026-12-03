# GPT-2 product Task 1 — independent policy/security review

Reviewed frozen patch `282a67f37189242a572b84f34c975dd74fac664792ff4cadfeb68cf40b38ebe1`, all eight candidate files, approved product Task 1/contracts/activation contract, and preflight review. Root and candidate sources were read-only. Probes used private copies of a tiny authored fixture; no heavy full-size allocation, acquisition, owner input, or model training.

## Strengths

- The separate product namespace preserves accepted proof sources and policy. Arbitrary compatible weight hashes are accepted; the standard shape inventory is structural, with no authored-fixture hash exemption. Header validation covers exact names/shapes/F32 dtype, strict integer dimensions/offsets, contiguous nonoverlapping intervals and exact payload coverage before model construction. Finite-value scanning uses bounded views.
- Config aliases use the reviewed effective-dimension validation. The standard class additionally enforces the explicitly planned dimensions, activation, dropout, BOS/EOS and tied/no-cross-attention requirements. Development limits are retained.
- Offset-only ByteLevel postprocessing is checked before Rust construction, with exact boolean fields; all eight accepted combinations have real Unicode/whitespace/special-text ID parity tests. The original backend bytes, dictionary and recorded identity are retained. Expanding graphs remain rejected.
- Strict metadata DTOs reject extra fields, boolean integers, nonfinite numeric observations, invalid IDs, oversized files and mismatched receipt totals. TypeScript types/fixtures are deterministically generated from server schemas. The default contract import test traps optional ML imports.
- ApprovalReceipt is separate digest-bound operator metadata. Missing/malformed/mismatched receipt checks return false without source access. Structural receipts explicitly remain unavailable pending preflight and approval. No routes or browser-settable activation switch are introduced.

## Issues

### Critical

None found.

### Important

1. **[P2] Reject header encodings/string values the pinned safetensors parser cannot read.** `examples/standard_tools/gpt2_product/admission.py:93–98`.

   `inputs._decode(raw)` delegates to Python `json.loads(bytes)`, whose accepted input language is broader than safetensors' JSON parser. On otherwise valid tiny fixtures, (a) prefixing the UTF-8 header with a BOM, or (b) putting the escaped lone surrogate `\ud800` in an inert metadata value both pass `inspect_product_base` and return `checked_product_development_structure`. The same unchanged bytes fail the installed safetensors 0.8.0 loader:

   - BOM: `SafetensorError: Error while deserializing: invalid JSON in header: expected value at line 1 column 1`
   - Lone surrogate: `SafetensorError: Error while deserializing: invalid JSON in header: unexpected end of hex escape at line 1 column 50`

   This is an invalid structural receipt and violates full container validation: later loading/preflight necessarily fails despite structural success. It does not currently grant readiness because preflight/approval remain required.

   Fix only the **new product validator**, leaving the source-locked proof helper unchanged. Validate strict UTF-8 header text without BOM/alternate encodings and reject invalid Unicode scalar strings, or use a bounded no-tensor safetensors metadata validation step whose accepted format matches the actual loader. Preserve duplicate-key/type/coverage checks. Add BOM and lone-surrogate regressions proving refusal before a successful receipt and before tensor/model loading; retain valid non-ASCII inert metadata coverage.

   Reproducer: `/private/tmp/gpt2-product-task1-header-review-repro.py`; raw tiny fixtures and exact pinned errors are recorded by `/private/tmp/gpt2-product-task1-header-review-repro.log`. The script creates separate copies and preserves all original fixture bytes.

### Minor

None raised.

## Independent verification

- **56 contract tests passed in 0.24 seconds**, using installed server interpreter, bytecode/cache disabled and private temporary test output.
- **48 product-admission tests passed in 3.49 seconds**, using installed optional interpreter and explicit authored v3 source. Includes actual standard header/dictionary checks without full-size tensor allocation.
- Standalone strict TypeScript compilation exited 0 without diagnostics. Server suite verifies exact generated TypeScript equality.
- Independently verified frozen patch SHA-256, all eight candidate source hashes, and all eleven listed proof/train files against both manifest and accepted root.
- Independently reproduced both malformed-header acceptance/loader-refusal cases on tiny disposable bundles. Existing focused tests do not cover these parser differences.
- Did not duplicate the implementer's 51 unchanged proof tests or run full server/web suites.

## Declined to judge

- Source consent before first byte/hash, permission/config/privacy changes, scan freshness and owned-copy admission custody: explicitly Task 2 by coordinator clarification. Current functions are structural helpers, not an authorisation path.
- Guarded custom-base load/finite forward, runtime/platform/resource eligibility and public asset activation: Task 2 and later acceptance. No self-asserted public readiness was introduced in this task; actual availability must consume trusted preflight and approval evidence.
- Applying the source manifest to the future child execution path: Task 2 must extend/review the actual worker/supervisor source lock. The present structural dependency manifest is internally accurate but is not that future execution attestation.
- Config numerics/flags beyond the plan's explicit fixed standard fields (for example layer_norm_epsilon and attention scaling): these remain inherited from the checked config contract. I verified differing values can classify as standard124m but did not impose additional unplanned defaults. Invalid numerical behaviour must fail the required later finite preflight; executor should retain that distinction when describing “standard” compatibility.
- Training, saved lifecycle, original-goal Continue, shared queue/ownership, publication/recovery, private inheritance, UI and real 40-step full-size product acceptance: later tasks, absent here.
- Approval receipt installation provenance/authentication and route-level no-store: later trusted installation/routes; the pure matcher and exported header constant do not claim to implement them.

## Assessment

**Ready to integrate: With fixes — resolve the single P2 parser-compatibility issue and re-review the bounded correction.** Other reviewed Task 1 boundaries align with the approved plan. Integration must preserve default unavailability; completing this validator is not public product acceptance or permission to access a configured source.
