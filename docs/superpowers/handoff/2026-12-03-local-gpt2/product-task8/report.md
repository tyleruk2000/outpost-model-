# Task 8 fix 1

Frozen original candidate/package remain unchanged. Fixed private tree: /private/tmp/gpt2-product-task8-fix1. Only two production components and their two test files changed.

Full patch SHA256: 866ec8126ae784a8ff79363a65aa43fede903fa0e16ee76639bd590536a4d362
Incremental against original SHA256: 4d93bc153294d9eca7011105c3d033a6a3b12926c6825c149562f6b25a6a328b

## Corrections

Continue no longer uses progress to infer committed state. It requires explicit checked saved metadata containing step 0, a latest committed step below the original goal, and failed/stopped/interrupted status. Before the saved read, the page explains that the read checks restoration eligibility. Empty saved metadata does not invent a restoration source; separate no-step-0 recovery remains backend-owned. Completed runs and a goal already committed do not offer Continue. Original-goal/lineage semantics and private acknowledgement are unchanged; the private saved read and Continue require separate confirmations.

Scan/admit/prepare and comparison retire the current operation ID after a matching kind and operation_id returns a known terminal status (complete/failed/cancelled/interrupted), before reporting terminal failure. A subsequent deliberate action gets a fresh UUID. Transport failures and identity-uncertain outcomes retain the UUID to avoid duplicate work. Start and Continue return ordinary RunInfo, not JobInfo: their existing successful-response retirement and uncertain-transport retention already have the required behaviour and are unchanged.

## Evidence

New behavioural tests first produced 9 failures / 15 passes: progress-at-goal recovery for three statuses, terminal retry for each scan/admit/prepare action, and three comparison terminal outcomes. The comparison transport-uncertainty regression stayed green. Existing direct-Continue tests were then updated to perform the newly required explicit saved read and preserve independent privacy assertions. Added negative boundaries for empty saved metadata, committed goal, and finished status.

Final focused suite including the native branch: 54 passed across four files. TypeScript and production build pass. Logs are retained. No browser/API acceptance was rerun or claimed; this narrow component correction awaits the same-reviewer follow-up. Root source, native/model jobs, installation approval and owner data were untouched. Existing route/backend/real disposable API-browser acceptance boundaries in the original report still apply.
