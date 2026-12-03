# GPT-2 product plan preflight review

Verdict: approve the bounded product approach, subject to two small contract clarifications before their dependent tasks. Task 1 policy/validator work can begin after root acceptance; freeze the missing scan contract before calling the DTO boundary complete. No product implementation or heavy work was performed in this review.

Reviewed the temporary plan against the approved own-model design, current main 73d91c5, and the accepted supervised proof/publication reports and supervisor. The plan preserves the design's native/GPT-2 separation and truthfully leaves Qwen custom rows pending. It does not generalise the authored fixture hash exception. The clean-process-per-committed-update choice is conservative but consistent with confirmed-exit publication, provided its real 40-update acceptance passes unchanged caps. No redesign is requested.

## Minimal corrections

1. **Complete the explicit scan DTO before freezing Task 1.** The authoritative contracts and route list include POST `/scan`, but define neither its request nor the `ScanReceipt` used to obtain `expected_source_revision`. `scan_source(source_id, expected_permissions, check_stop)` also leaves `expected_permissions` undefined. Specify the strict scan request (opaque source ID, operation ID and exact private-use acknowledgement as applicable), bounded returned receipt/revision, and what permission/config identity is captured. State that private consent is checked before hashing private source bytes, not only before Admit. Add a contract/API test for scan without consent and configuration/privacy changes between scan and admission. This closes a concrete missing interface; it does not require a different source-selection workflow.

2. **Define acceptance activation without changing the identity just measured.** Tasks 1–9 keep the product policy unavailable until independent acceptance, while Task 9 requires the real app API to run 40 updates before advertising that bound and then says to mark the policy accepted. The product policy itself is source-locked. Specify how the isolated acceptance app invokes the exact production admission/training path while public readiness stays disabled, and how review enables readiness without silently changing the policy/source digest of the accepted worker. A separate approval receipt bound to frozen execution/policy/runtime digests is one narrow solution; a deliberate final-policy rerun is another. Do not use a fixture-hash admission exemption or mock the route/queue/guard/publication in acceptance. The real API/browser evidence must identify which activation mode ran. This can be settled before Tasks 8–9; it need not hold up the validator.

## Required integration dependency, already aligned with intent

Task 4 must consume the root's separately reviewed shared ownership/reset-orphan fix rather than develop a competing ownership seam. Its tests should explicitly include a surviving GPT-2/Qwen child after server death blocking new native/Tiny/embedding/MiniLM as well as optional work until ownership is reconciled, and reset must not delete its live owned roots. The existing proof flock is explicitly independent of the app queue; naming both locks is not alone evidence that native training respects surviving ownership. The plan already requires no second heavy owner and orphan reconciliation; add the exact root prerequisite/test name once available. This is an integration condition, not a new root finding or permission request.

## Coverage accepted

- Arbitrary compatible hashes within the explicit shape/tokeniser contract; actual custom-base guarded finite preflight before asset availability; no optional imports in default app paths.
- Whole-document reconstruction with coordinates, refusal when evidence cannot prove coverage, deterministic separate holdout and exact original IDs/EOS masks.
- Immutable copies, pre-publication original recheck, source disappearance after admission tolerated, private inheritance never downgraded, current consent checked again, owned corruption refused.
- Fixed original goal 1–40/default 3; unchanged Continue configuration; shared 900-second session across all segments, clean teardown before committed publication, up to 41 states and simultaneous staging in disk admission.
- Fault injection around publication/recovery/delete/reset; real API queue and fresh-server continuation; original moved away; actual full-size measurements and original hashes.
- Native UI/regression coverage, real keyboard/390px/themes flow, docs/glossary and repository/optional gates.

Update the plan's stale base sentence from “bb8bcf7 plus accepted proof awaiting integration” to “73d91c5 accepted proof integrated” when root copies it. This is editorial only.
