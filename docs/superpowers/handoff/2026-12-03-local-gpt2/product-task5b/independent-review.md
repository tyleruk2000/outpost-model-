# Independent Task5b parent lifecycle review

Reviewer /root/gpt2_ui_review, 2026-12-03. Frozen candidate /private/tmp/gpt2-product-task5b/tree, baseline db38f8a13864c8f4ec35e93ffbecae29d43cfd14. Verified full.patch SHA256 2038e3247cf117c73a3ded8984cff203aa1f4d27630735a89bf57cf23cf0d754, all17 owned after-hashes and six dependency hashes including independently accepted Task6fix3 publication65380f0425952819d6c0b3fd3f194ba64eba74e40321da89a49e008588701698. Reviewed actual production changes and tests. No root/frozen source edits.

Verdict: **accepted at parent component scope; no actionable findings** in this review. This is not actual optional-model/runtime acceptance, full Task5/Task6 acceptance or release approval.

## Independent execution

- Re-ran exact reported joined matrix: run routes, parent training, harmless-child segments, checkpoint schema, ownership, run guard, publication, chat ownership, queue, auxiliary scheduling and teaching-docstring gate. **234 passed in14.21s**. Log: /private/tmp/gpt2-task5b-independent-tests.log.
- Two separate review probes in /private/tmp/test_gpt2_parent_review.py: **2 passed in1.95s**. Private saved read refuses before committed-byte reader without acknowledgement; successful saved read does not install an execution grant; changing current permission during verified listing discards the result.
- Separate isolated passive import probe denies subprocess.Popen and checks loaded namespaces: no child launched and no gpt2_product/gpt2_tuning/transformers/peft module imported by the parent lifecycle/checkpoint/route/ownership/kind modules.

Segment tests run actual harmless Python children, real parent queue/custody/checked publication, and synthetic numerical responses with explicitly substituted runtime readiness. They prove structural lifecycle and clean child settlement only. No optional model, guarded/full-size execution, owner data, network acquisition or activation was performed.

## Boundaries checked

- Dedicated typed Start rejects generic product-marker admission. Continue uses strict GPT2 DTOs while ordinary CarryOn keeps its validation/error shape. Product responses/errors are no-store and bounded. Saved-read route registration remains root-owned.
- Start pins immutable source/preparation/shape/lineage and inherited privacy. Current access is rechecked before owned reads and after result production. Passive RunInfo uses metadata-only recorded_steps and cannot trigger optional worker/model access. Start/Continue durable operation records are not consent; retries do not replace execution grants.
- Exact concrete Gpt2RunLease binds ordinary starting/running generation. Constructor ownership is retained before allocation; stale/revoked/fake grants refuse. All actual owners remain retained until process exit, lock release, watchdog and parent input cleanup settle. Unknown cleanup keeps custody and blocks queue handover.
- One900-second SessionBudget spans each explicit Start/Continue attempt, including validation restore and subsequent fresh segments. Graceful Stop keeps the current safe update/save boundary; forced shutdown revokes and keeps unsettled custody visible. Step0 and every update are reported only after clean segment settlement and checked publication.
- Continue validates the exact committed state in a fresh native segment before history rewind. It retains original goal/settings/preparation, rejects completed state continuation and missing/pending saved history, and never falls back to random initialisation after recorded updates. Later explicit Continue receives a new attempt budget.
- Checkpoint inspection is bounded and dependency-light, with strict integer/schema/identity/shape/offset/hash validation. The pinned native loader remains responsible for tensor values/RNG semantics. Current run config is compared canonically so numeric JSON aliases cannot replace immutable controls.
- Selective delete/move refuses pending publication; live work remains represented by the ordinary run/claim/thread and lease. Publication and reset share storage.transfer_lock. Reset repeats its idle/process checks under the final deletion barrier; managed reset also quiesces retained work before this barrier.

## Reset ruling confirmed by root

The owner-scoped integration ruling is that deliberate whole-lab Reset may remove interrupted/pending publication artifacts once all real native/process/watchdog/lease/thread custody has settled and the shared reset/deletion barrier is held. It intentionally clears the whole lab. Selective run deletion/movement continues to refuse pending publication. A journal alone does not prove a live owner. Under that ruling, no missing active-owner/reset-barrier defect was found: publication holds transfer_lock and the reset handler repeats _assert_idle/assert_jobs_settled inside that same final barrier; active publication also retains ordinary worker ownership.

## Remaining integration/acceptance

Root must wire/rebind app.state.gpt2_runs, saved-read routing, parent comparison provider and source-lock union coherently. The candidate intentionally fails the old source identity until integration refreshes the complete supervisor allowlist/hash inventory and obtains new source-bound acceptance. Pending-custody reconciliation work is separately delegated and not silently accepted by this review. Full integrated server/web gates, real model stop/restart/continue/checkpoint equivalence, actual resource/guard proof and API-backed browser acceptance remain outstanding. No full product or deployment claim follows from this component verdict.
