# Mixed-operation restart independent review

Changes required: one P2 collision gap. Frozen patch `05b8b17c45ec552d9ac7b443d3bb850b4028f61aabd0b9a3a7fd72043ca1451c` verified, all38 source hashes verified. Independent supplied join180 passed2.77s; actual source-lock entry test1 passed1.82s. No native/model jobs or root edits.

The extracted validator preserves original run identity fields/phase semantics and adds deliberate canonical UUID/string-phase checks. Metadata reads remain bounded plain single-link nofollow, with descriptor/path stamps and held ancestry; classification rechecks entries to reject simultaneous job/run appearance. Readable unresolved state is not mislabelled settled; actual tests confirm shared guard continues blocking launch/reset.

P2: `_run_operations` is only a startup snapshot. A valid training attempt created after JobService construction can use an operation UUID later supplied to a background request. `submit` checks only the snapshot (`gpt2_jobs.py:137`); `_save` accepts the existing directory and writes job.json next to run.json (`:99-112`). This creates exactly the ambiguous record that the new restart classifier refuses, so the next app restart fails. Repro `/private/tmp/test_gpt2_restart_collision_review.py` constructs service, writes a genuine Gpt2Training._record through the existing test helper, submits the same UUID with scan, and expects refusal. Actual result **1 failed in0.99s**, submit does not refuse. No background thread is started; test cleanup handles the deliberately unstarted thread. Initial probe had an unrelated cleanup join error, corrected before the reported rerun.

Require collision refusal against the held operation folder at publication (including error/status saves), preserving legitimate job retries. Root and author notified. Though the permissive _save predates this patch, it defeats the newly claimed UUID collision protection and mixed-record restart guarantee; correction can remain narrow.

## Fix1 scoped re-review — accepted

Verified full patch `34829ef5f85a015a63064b1760a295d3decd497dc7880d5326e8239442ee4465`, incremental `1cc0286a6a8c973f5a81189de2a13de1397ae12f987068617afb1d7388174437`, and all38 source-manifest file hashes. New source revision `28454383ed4525ffee94a8616daccc160547dda69996254dac6bc5a36ada3b67` remains pending fresh root proof.

The collision finding is resolved: current held operation-folder check precedes pending/job registration, and every _save checks before temporary creation and immediately before final replacement. Any run.json entry refuses regardless of type. Ordinary job retry semantics remain. Late collision preserves prior job bytes; failure-save cannot publish into the collided directory and retains unreconciled ownership/cleanup_error rather than pretending cleanup. Training's exclusive operation-directory creation supplies the reciprocal legitimate-writer boundary; arbitrary external mutations after final checks are not claimed atomic.

Independent final join including the unchanged original reviewer probe: **184 passed in2.88s**. Actual optional source-lock entry test: **1 passed in1.93s**. No remaining actionable finding in this narrow correction. No native/model jobs or root edits; completed component tests are not successful actual restart/Continue acceptance on the new source.
