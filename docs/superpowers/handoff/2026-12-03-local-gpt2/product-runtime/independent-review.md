# GPT-2 checked runtime review

Status: changes requested for one confirmed authority/cache defect. Read-only review; no model job or child process launched by the reviewer. Root source not edited.

## P1: cached guard policy comes from an unchecked import-time read

`gpt2_runtime._helpers` compiles verified supervision bytes, but supervision executes `POLICY=json.loads(POLICY_PATH.read_bytes())`. This fresh path read does not consume the verified policy snapshot. A transient replacement at that read followed by restoration before the final recheck admits helpers whose cached POLICY, contract.STAGE_LIMITS/RESOURCE_POLICY and MIN_WRITE_FREE differ from the approved policy. Later snapshot verification cannot detect the cached divergence, and the same helpers are reused by source revision.

Deterministic harmless reproduction: `PYTHONPATH=server server/.venv/bin/python /private/tmp/gpt2-runtime-policy-probe.py`. The probe substitutes only the import-time Path.read_bytes result, leaving descriptor-based snapshots and disk bytes intact. Observed result: approved_identity_retained=true, actual_cached_lifetime=123456, disk_lifetime=900. checked_runtime and subsequent recheck both succeed. No child/native/model work is involved.

Required correction: bind helper policy and all policy-derived constants to the verified bytes, or reject a helper whose imported policy differs before caching it. Include a deterministic changed import read regression and verify that failed loading never poisons cache. Avoid a process-global I/O monkeypatch in production.

## Test fixture correction

The scoped cross-root test mutates the executor retained by its first CheckedRuntime. Its final first.recheck therefore checks the changed second root and properly fails. Construct a distinct executor for the second installation to test isolation.

## Reviewed positives and integration boundaries

Explicit trusted verifier is required and must return literal True; active ownership is checked before admission and again after loading. Source inventory bounds are 128 members, 1 MiB each and 8 MiB aggregate; canonical relative names and expected digests are checked, and HeldDirectory/read_metadata provide no-follow identity checks. Only protocol/execution/supervision are compiled from verified source bytes, with exact SOURCE_FILES set equality. Cache has a 32-revision bound and keys installation root plus source revision. Runtime recheck observes cancellation, lease revocation, current approval and source changes. Caller still owns source/data permissions and asset descriptors; this runtime does not grant those rights. Production callers must keep their recheck in the owned construction/operation boundary.

## Fix review — accepted

Root now compares the imported policy's canonical digest with the verified policy snapshot before inserting the helper package into the cache. A mismatch raises and removes all newly loaded helper modules. The deterministic policy-swap regression refuses the altered import, then loads and rechecks the valid policy successfully; no poisoned cache survives. Because policy-derived constants are constructed synchronously from that imported policy, this closes the reported divergence without global monkeypatching in production.

CheckedRuntime also pins its installation root and refuses executor root rebinding; the cross-root isolation test now uses distinct executors. Independent focused runtime tests: 12 passed. Root joined scoped log: 93 passed. Accepted for the checked_runtime component; separate existing GuardedExecutor loader reuse and final joined-source native proof are not claimed by this acceptance.

## Admission-loader reuse — accepted

GuardedExecutor now enters checked_admission_runtime rather than its old path-import cache. Before construction this uses the same bounded byte snapshot, exact source inventory, policy equality check, concrete production lease verifier and current approval. Admission may lack a pre-admitted AssetInfo, but still requires at least one explicitly approved shape for the exact execution identity; the actually inspected shape is subsequently matched through approves_shape, which first rechecks current authority. The initial approval bytes must equal the runtime approval digest. After clean child exit, receipt verification and runtime.recheck preserve the revocation/source-change barrier. Existing construct_owned, cleanup_owned, finite preflight evidence and strict successful exit conditions remain intact.

Independent runtime plus actual harmless-child custody tests: 17 passed in 10.37 seconds with unhandled thread warnings treated as errors. Root scoped log reports 69 passed. This accepts the loader integration, not a native guarded-model execution proof under the newly changed source identity.
