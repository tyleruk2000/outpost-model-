# Comparison callback authority correction

Frozen private candidate: `/private/tmp/gpt2-comparison-authority/tree`. Exact base is `7389560eeb56a0753ddcd98bbc9e530348b442b8` (BASE file), not a presumed later root commit. Eight-file patch and explicit before/after hashes are adjacent. No root edits, model jobs, policy changes or deadline changes.

## Confirmed cause and change

Actual JobService cancellation callback performed full comparison selection repeatedly: RunStore.get -> _info -> publisher _Scope construction. It did not repeatedly hash checkpoint tensor payloads. In the instrumented old 8 MiB copy, 69 outer polls caused 897 selections, 1794 publisher scopes and 290038 os.open calls. Prior stand-in callback measurements omitted this actual chain.

JobService now passes an explicit cancellation-only callback alongside its unchanged full source/privacy callback. Full request admission remains before lease/execution; ComparisonJobs performs full selection at admission, before/after each arm and before publication. The publication callback retains full source reconciliation. Legacy callers omitting the new callback fall back to the original full callback: slower, fail-closed.

New CheckedComparisonAccess holds nofollow descriptors and anchored parent identities for immutable run config, admitted asset receipt and operator config. It verifies bounded bytes on capture, with before/after stability, and refuses descriptor/link/ancestor changes or closed use. Every outer poll calls current Permission, checks source privacy floor and brackets that callback with held pin checks. Source removal/reconfiguration invalidates the operator pin. Nested callbacks retain live cancellation, exact concrete scheduler custody/lease checks and session budget. Existing runtime source/approval/isolation pins, held base/preparation/saved-index/output checks, full saved-content checks at arm/publication boundaries and supervisor pre-Popen verification remain. There is no global catalogue cache or recursion skip.

## TDD and focused checks

- `red.log`: initial 8 authority tests failed for absent implementation.
- `permission-race-red.log`: Permission callback mutation after initial pin check reproduced; second pin check fixes same-poll refusal.
- `dispatch-regression-red.log`: deliberately removing actual JobService check_cancel handoff reproduces per-copy catalogue reconstruction. Restored production handoff passes (`dispatch-regression-green.log`).
- Final command from candidate/server: root `server/.venv/bin/python -m pytest tests/test_gpt2_comparison_authority.py tests/test_gpt2_comparison.py tests/test_gpt2_comparison_jobs.py -q -n 0`: **52 passed in 10.67s**, `final-green.log`.
- All 40 source manifest hashes match actual files and exact supervisor SOURCE_FILES inventory. The new execution helper is explicitly included. Immutable proof and policy bytes unchanged. Source manifest raw SHA256 is `c5af7cdeb8958d59b1c59369001dcddecce4c8e1100c0a9fad82b4d6719be888`.

Structural provider fixtures explicitly replace only the checked-access context for their fake assets; real pin tests use AssetService. Actual JobService dispatch regression copies 2 MiB with a genuine held ProductAssetReceipt and real scheduler lease, forbids RunStore._info during copying, then deliberately stops before constructor. Existing queued privacy/cancellation/publication tests remain. The separate diagnostic below uses real recorded full-size receipt/checkpoints and live configured source permission callback.

## Actual-chain harmless staging evidence

Artifacts at `/private/tmp/gpt2-round5-profile/`; scripts, cProfile results and JSON outputs retained. The harness uses actual JobService._run, ComparisonJobs, RunStore, concrete pending custody/auxiliary lease and held actual round5 asset/preparation/checkpoints. Only arm execution becomes a bounded real receipt.copy_to; ProductWorker.check_stop is called on an uninitialised object with real budget/input checks. Popen is prohibited. Job save/terminal-witness writes are suppressed; audit guards prohibit original/root mutations. Private copied files are independently hashed. This is diagnostic staging, not native or joined-source product acceptance.

Fair matched audit/profile old 8 MiB: **6.302588s**, `baseline-matched/result.json`. Corrected 8 MiB: **0.253926s**, `corrected/result.json`; no _info/_Scope calls during copy. The latter precedes only the extra post-Permission pin bracket; the full-size measurement uses the final production source. The earlier 19.5678s old run used a more expensive audit guard and is not the fair timing comparison.

Final full copy: `/private/tmp/gpt2-round5-profile/full-copy/result.json`: **500914762 bytes, 13.644040s copy / 14.264619s total**. Every original held file and private destination hash matches its receipt. Model payload 497774176 bytes retains SHA256 `e448a9f22479d59a62e1dab7c1f60e57b49a84f2050a89051f5e7f3637875235`. `native_constructors=0`, `lease_released=true`, `pending_custody=0`. Deliberate BoundedStop terminates the mocked arm only after complete copy/hash verification; recorded job failure is intentional, not a production success claim.

The harness loads the original frozen runtime source identity while executing the corrected parent to preserve recorded run identity. Root must integrate the source union and obtain fresh actual runtime/API proof. No watchdog exit, successful comparison, numerical result or native acceptance is claimed here. No full gate was run; independent focused review is required before root integration.
