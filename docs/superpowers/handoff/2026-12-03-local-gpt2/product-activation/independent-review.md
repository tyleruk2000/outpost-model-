# Independent isolated activation component review

Scope: uncommitted component at root, read-only review. Task9 frozen activation contract; no model or owner work. Startup integration was still being implemented during review, and this is not real API/browser/full-size acceptance.

## Finding P2: marker check and read are not bound to the same inode/mode

`server/modellab/fine_tuning/gpt2_activation.py:37-50`: `_record` validates the marker from an initial stat, calls `read_metadata` separately, then returns the initial stamp. If marker replacement with identical bytes or chmod0666 occurs between that stat and the read, `IsolatedAcceptance.recheck()` succeeds using old identity even though the actual current marker violates the pinned identity or private-mode rule. The inner metadata reader protects its own read, but does not link that read to the initial validated stat. Revalidate marker stamp/ownership/type/link count/private mode after reading, or read through a pinned descriptor with matching initial/current identity.

Two independent deterministic probes at `/private/tmp/test_gpt2_activation_review.py` reproduce both races: 2 failed (expected refusal did not happen), log `/private/tmp/gpt2-activation-review-probes.log`. No source files were changed. Finding sent to root immediately.

## Verification

`cd server && .venv/bin/python -m pytest tests/test_gpt2_activation.py tests/test_gpt2_runtime.py -q -n 0`: 32 passed in1.18s. Log `/private/tmp/gpt2-activation-independent-suite.log`. The component preserves separate acceptance authority, does not fabricate a production ApprovalReceipt, and routes through the same checked source/helper path. Normal approval matching remains unchanged.

## Integration boundaries still outstanding

Root is implementing HTTP client-loopback gate and public DTO/UI activation labels. Ensure actual listener binding stays loopback, every asset/job/run service uses the session data root, operator flag is startup-only, source accesses retain explicit consent, and isolated results cannot be displayed as reviewed readiness. Current startup code calls activation before mkdir/election and passes its exact root to the executor/services. Full-size/API/browser acceptance remains outstanding and is not inferred from these tests.

## Source snapshots

- `server/modellab/fine_tuning/gpt2_activation.py`: `a48534dc33441304de9072390fc1d88b562e14072ade47fefd5a33c232916bf5`
- `server/modellab/fine_tuning/gpt2_assets.py`: `54f2d533af2f6c2b015cb525ae626f119235e7c67f8abe6aa48fdcbee5c5a9e9`
- `server/modellab/fine_tuning/gpt2_runtime.py`: `058846f99a8ac9a4954a3d746bbfba3ea522ca5c23544174422be17f581da5d6`

## Same-reviewer fix and integration follow-up

Accepted the reviewed activation component with no remaining actionable findings in this scope. The original P2 is resolved: `_record` compares full post-read stamp to initial stamp (includes mode, uid, link count, inode and timestamps). Both original independent fault probes now pass. The extra exact integer directory identities reject numeric aliases.

Reviewed startup before first data mkdir/election, services root equality, runtime lease.worker.data_dir equality on admission and recheck, HTTP/WebSocket loopback and authority rechecks, unchanged production ApprovalReceipt path, strict activation DTO additions, asset/preparation propagation and UI notices. Standard entrypoint has proxy_headers=False. Startup registers GPT-2 Start and saved POST and binds the same RunService to the shared worker. No additional model-content reading was introduced into RunInfo by this activation delta.

Independent verification: activation+runtime+contracts+original probes 106 passed in2.07s; expanded original probes including remote WebSocket, revoked loopback WebSocket and revoked loopback HTTP 5 passed in0.83s; UI component pair28 passed; pnpm typecheck passed. Logs `/private/tmp/gpt2-activation-rereview.log`, `/private/tmp/gpt2-activation-ui-rereview.log`, `/private/tmp/gpt2-activation-types-rereview.log`. All run locally with disposable fixtures; no actual model/native-heavy work.

Scope limits: comparison provider is not yet present in root, so its ComparisonInfo must explicitly propagate asset.activation_mode when integrated; the default alone would label an isolated comparison review_approved. Root was notified of this pending integration requirement. This review does not approve yet-pending source-union actual-entrypoint verification, API/browser interaction or full-size model acceptance. No new rendered browser claim is made for the small notice addition.

Reviewed follow-up snapshots:

- `server/modellab/fine_tuning/gpt2_activation.py`: `d89b573f4a68f7404a7d22479516ca5ee80c94f91a2a5060374ca2e3f54c5375`
- `server/modellab/fine_tuning/gpt2_runtime.py`: `8b2d04fed1dc1bda1df0c6089d4131b93068de59f55ed43c0164c516a86f7a0f`
- `server/modellab/fine_tuning/gpt2_assets.py`: `975472ffe8fafd2345366f6f7eac7ed16fc1e15f1f1e0f28e711b73368800d31`
- `server/modellab/fine_tuning/gpt2_services.py`: `87a197b284199f4048a9c8a7b7f199cd6ff0262857f85b8d50086dad69e02ee9`
- `server/modellab/app.py`: `a029475305cd2102bc0d59c0e0704cd826a04d8f0c37cf19cde13889f46f648a`
- `server/modellab/fine_tuning/gpt2_contracts.py`: `f8ac3ec842d0f789a9b9a99e72e8878e75826444a7222b26b84c3fa8230bd43e`
- `server/modellab/fine_tuning/gpt2_preparation.py`: `357242950fb75976d9de03f47d09eb2de376ba698d83f3f367fd389e3509b29c`
- `web/src/features/fineTuning/Gpt2FineTuning.tsx`: `d6da215d3357937a65d83a6c15291c8383c266c895ddf57cf3e7a672c7c856d0`
- `web/src/features/fineTuning/Gpt2FineTuningResult.tsx`: `d34505bd49e1ded5d19910468c238aba66812ab8325af2a7f9343bb6a7f56ca5`
- `web/src/features/fineTuning/gpt2Types.ts`: `243bb7e85aa10cb1948bd2375f6c5d5787562eb1ff566e911fbb574ad1cb21ab`
