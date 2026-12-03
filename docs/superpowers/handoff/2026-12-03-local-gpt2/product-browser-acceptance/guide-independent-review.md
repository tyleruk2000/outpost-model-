# Recorded comparison guide review and Task 10 documentation gaps

Accepted the new “Read a recorded GPT-2 comparison” section and two screenshot copies. No inaccurate measured claim or premature production-readiness claim found in this addition.

The standard authored random fixture's accepted main-API evidence establishes40 updates/all41 states, recorded loss10.913000930883946→5.663523026422048 and unchanged original inventories. The guide's rounded values match. It explicitly distinguishes those mechanics from pretrained language quality and distinguishes the browser's separate3480-parameter/three-update fixture. The no-generated-answer and non-general writing-improvement statements match the actual UI/observations. Existing final-acceptance-pending and matching-approval language remains intact.

Both screenshot copies match the accepted actual browser files byte-for-byte:
- local-gpt2-comparison-light.png:493ebd4e903ff79b6a500bdcb94d9e42eb16a4570b22552af7b89ce85cd7fae4 (actual1440Light).
- local-gpt2-comparison-390-dark.png:041515413755587a1b40deea92f6523c395b33ae2977f2e1c13ebaf3359301aa (actual390Dark).

Both were independently visually reviewed in the browser audit. The narrow screenshot genuinely keeps the fingerprint within the page and uses contained scrolling for the wide numerical table. No newly introduced unexplained teaching term identified in this small addition. No native jobs or root edits by reviewer.

Concrete Task10 items still needed for final release documentation, beyond this accepted addition:

1. The guide currently states CPU FP32 and900seconds but does not identify the pinned macOS/Apple-silicon host/runtime support boundary or concrete declared resource limits (4GiB child RSS,2GiB job,1GiB temporary storage and admission memory/disk gates). Task10 explicitly requires pinned runtime/guard host and resource limits. Add a compact supported-environment/budget explanation or link to an accurate maintained operator reference; distinguish sampled observation from enforced/polled caps and avoid claiming these fit every input.
2. The owned-base paragraph explains dependency/reopen but not the storage/reference lifecycle and deletion/archive/reset constraints required by Task10. Add concise user/operator guidance on preserving exact owned base+child records, pending/unresolved custody refusal, and deliberate whole-lab Reset's distinct settled deletion rule. Do not imply arbitrary removal or model swapping is supported.
3. At final acceptance, update the currently stale README line300 (“Downloaded GPT-2 ... remain in development”) and architecture lines667–668 (“final full-size acceptance ... pending”) to the exact achieved scope. Keep custom Qwen readiness separate. The guide already appears in guideCatalogue.json, so no new catalogue entry is needed.
4. The named subsequent-product-plan.md still presents the product seam as future work. Task10 names it for update: retain its historical proof boundary, but add a clear current implementation/evidence/release-status pointer to the final product ledger/report. That report still needs final fault evidence, gate results, approval installation/release status and owner-preservation verification as they become available. Current pending labels should not be removed merely because main API/browser passed.

These are final-release completion items, not reasons to withdraw the narrow recorded-results documentation. Root owns glossary/doc checks and release status; reviewer did not rerun broad gates.

## Follow-up: environment and dependency sections

Accepted the added “Supported environment and limits”, “Keep a child's dependencies together” and GiB glossary definition. Checked the exact runtime/gpt2_product/policy.json: all eight pinned interpreter/package versions, macOS15.6.1/M2Max/one-thread host, 512MiB bundle,8GiB pre-open/4GiB running-memory thresholds,4GiB sampled child RSS,6GiB free disk,2GiB job/1GiB temporary,16MiB checkpoint,900second attempt and125ms sampling match. The sampling and non-reservation caveats accurately avoid claiming continuous allocation guarantees or universal eligibility.

Checked worker.check_can_delete/storage_operation and reset_data categories/idle barriers. Run delete/move refuses active/queued runs and unresolved GPT-2 publication; deliberate settled whole-lab reset includes the named owned GPT-2 categories without reaching the external original. The backup/dependency text correctly distinguishes owned base+preparation/run/work records from a standalone exported adapter and keeps original-source preservation explicit. GiB's binary/decimal distinction is exact. These additions close prior documentation gaps1/2; pending final-readiness/ledger items3/4 remain intentional until the remaining fault/release work finishes. No runtime jobs or root edits by reviewer.
