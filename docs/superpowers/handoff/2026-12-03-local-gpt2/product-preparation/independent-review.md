# GPT-2 preparation component review

Status: pending fixes/re-review. Read-only review against root changes from HEAD 83aa480; no model/native jobs or root edits by reviewer.

## Confirmed P2: replay retains the service lock across preparation validation

JobService.submit returns self.get(previous, ...) inside its outer RLock when an operation ID is replayed. Although the updated get releases its own nested acquisition before preparations.view, the submit acquisition remains held. Completed preparation replay therefore performs byte/dataset validation under the lock needed for active status, cancellation, completion and shutdown.

Bounded independent repro: /private/tmp/gpt2-prepare-review/test_replay_lock.py. It completes a fake preparation, blocks the replay provider.view on an event, and asks another thread for jobs.active(). The status call cannot complete until the view releases; observed failure: `replay view holds outer submit lock`. All threads release/join in finally; no child is launched. Move the replay get outside submit's lock.

## Root-identified GET side effect: pending correction

PreparationJobs.view calls open_preparation, which calls stage_documents and builds.read_split_in_child to reconstruct Parquet text. A completed-job GET therefore starts another dataset reader child. Root identified this during the review and is replacing it with bounded immutable-envelope verification plus current dataset metadata and asset authority. Strong document restaging remains appropriate for explicit fresh Start, not passive job result polling.

## Reviewed invariants

Preparation metadata resolves current asset revision/access and dataset revision/privacy before text. Execute requires the injected concrete lease verifier and uses held Task3 reconstructed documents plus a held owned asset. Checked runtime binds current approval/source/policy and shared ownership. construct_owned registers the preallocated worker before constructor execution. Original owner thread, staged input and dataset/asset handles remain retained while uncertain process/lock/watchdog cleanup is retried. Publication requires closed worker, strict zero return code, settled process/lock/watchdog and no worker failure, followed by fresh cancellation/authority/document/input/asset checks. Output name/length/hash/base/revision/target counts are checked; the Task3 publisher further validates the full immutable recipe and rechecks authority around final marker visibility.

Composition remains passive until explicit POST prepare. Typed dispatch stores source/privacy metadata, uses the existing lease/thread host, rechecks current dataset privacy on reads and work, and does not introduce a second native scheduler. Current GET correction and replay lock fix need independent follow-up before acceptance.

## Explicit integration boundaries

Shared prior-job guard support for PrepareRequest is not yet integrated; current conservative guard refusal is not claimed as usable production dispatch. No-child failed-prevalidation records remain conservatively unresolved until a separately reviewed affirmative receipt design. No actual guarded preparation proof or activation under the new source identity is claimed. These declared gaps remain outside this component verdict.

## Delta review: original issues fixed; final authority ordering pending

The original independent replay barrier and the new passive saved-read test both pass: duplicate submit now calls get after leaving its lock, and read_preparation_info performs bounded immutable-envelope verification with no stage_documents/data reader child.

A new independent reader probe finds a remaining P2: its final current dataset metadata/asset-authority check precedes the final marker/prepared-byte hashing loop. Changing dataset privacy to true during the final prepared.json hash still lets view(request, result, False) return saved text. Probe: /private/tmp/gpt2-prepare-review/test_read_privacy.py::test_dataset_privacy_change_during_final_saved_hash_refuses. This test fails with DID NOT RAISE. Move/repeat current metadata/admission and asset authority after the bounded content hashing, immediately before returning.

The same probe file checks canonical null in info.json and prepared.json. Both currently raise unhandled TypeError at set(container), rather than the controlled ValueError refusal handled by the route. Add explicit mapping/container validation before set/index/get in this new reader; reader-red.log retains evidence. Existing strong open_preparation for explicit Start remains unchanged and outside this delta.

## Final delta — accepted at component scope

The final reader validates marker/body/document containers before mapping operations and converts malformed nested saved evidence into a bounded ValueError refusal. Its current dataset metadata/admission and asset-authority checks now follow final marker/body hashing. PreparationJobs.view also re-resolves current dataset/source privacy after the potentially long asset-readiness check, retaining increased privacy rather than returning a stale public result. Explicit Start's stronger document reconstruction remains unchanged.

Independently reran the original privacy/null-container probes, original replay-lock barrier, preparation component, typed jobs and route tests with unhandled thread warnings treated as errors: 36 passed in 2.75 seconds. Thus all previously reported failures are now green; no remaining actionable component finding. Root's joined final reader log reports 113 passed, and its final naming-only scoped run reports 14 passed.

The actual metadata-only supervisor checked_sources entry point accepts all 25 locked files with source revision c878216ebcb544d8ee84f6285f2e3c7fffd9a5e28b53a972eaad80430e61060f. This is source verification, not guarded model execution.

Verdict: preparation component and dispatch accepted within the declared boundaries. Prior-job guard PrepareRequest integration, conservative no-child receipt/reconciliation design, real guarded preparation evidence and final API/browser integration remain outstanding. No activation or native acceptance is implied.

## Actual command timing fields — accepted narrow correction

The product worker adds operation_cpu_seconds and operation_wall_seconds to command results; the supervisor returns them unchanged. PreparationJobs now requires both fields, validates literal int/float (not bool), finite values in [0,900], and removes them from a copy before applying the existing exact preparation receipt schema. This corrects the mock/real reply mismatch without loosening output identity or publication checks. Six invalid-duration regressions refuse publication after child cleanup. Independent final preparation suite: 20 passed in 1.78 seconds. Manifest change rehashes only the preparation dispatch module. Real guarded preparation remains unclaimed.
