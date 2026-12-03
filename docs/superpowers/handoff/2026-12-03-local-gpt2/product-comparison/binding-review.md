# Independent app/service/reset binding review

Accepted final narrow binding delta with no remaining findings. `open_services` creates the shared Gpt2RunService and ComparisonJobs against actual assets/worker and concrete verifier; app and reset obtain that exact worker.gpt2_runs. Constructor recovery only reconstructs metadata before binding provider; it does not execute comparisons. Failed reset after deletion remains behind existing failed gate, preventing stale services from resuming. Normal reset rebinds assets, jobs, run service, comparison provider and task references.

Review found and root fixed P2: isolated reset dropped executor.acceptance, silently returning to review-approved mode while retaining isolated middleware. Original actual disposable app/reset POST probe `/private/tmp/test_gpt2_reset_binding_review.py` failed1time2.13s, log `/private/tmp/gpt2-reset-binding-review.log`. Final reset passes the previously captured executor.acceptance to replacement services before tuple assignment; no environment reread and parent marker preserved. Original probe plus activation suite now28passed1.75s, log `/private/tmp/gpt2-reset-binding-fix-review.log`.

Services/reset/dispatcher plus independent composition probe57passed4.54s, log `/private/tmp/gpt2-service-binding-independent.log`. `/private/tmp/test_gpt2_service_binding_review.py` uses actual open_services, ComparisonJobs.execute, JobService, pending ticket, auxiliary lease and shared guard. Only selected input metadata/recheck is substituted and open_owned deliberately refuses at boundary; proves authority reaches input boundary and no-child receipt releases actual custody, not numerical/model execution.

Run-no-child collection change independently confirmed: only parametrised random UUID replaced with a constant valid canonical UUID. Test semantics unchanged; three run-specific production modules still match reviewed hashes exactly. Shared guard additionally contains separately reviewed comparison dispatch delta. Collection correction accepted.

No native-heavy/model/owner work. Real joined numerical/API/browser/resource acceptance and final source manifest gate remain separate.

Final snapshots:
- `server/modellab/fine_tuning/gpt2_services.py`: `3546f86123cb91326b43a750692ec62761baaa773b35a2dc188a5bd873385b1e`
- `server/modellab/app.py`: `c510aa1dbc3721b78b44cdf655a54b4560ba520068c30d465ed24f3362f88eea`
- `server/modellab/reset_data.py`: `22be86afe444eabe263238b0890e1badcca892ddd21dc0bb7fc1c84d8b0f02e7`
