# Actual acceptance round 1 — admission passed, preparation refused

The isolated development-model admission passed on source `5429ab5867e9ffceb311cf97c3d2f22e3317f3d01f09895db36848c0a97350a7`. Its one native child exited successfully. Preparation then refused before any preparation child was registered; its affirmative no-native receipt is retained. No training or full-size acceptance succeeded in this attempt.

Root reproduced the failure through `stage_documents`: `_metadata` passed the entire cleaning summary into `records.fingerprint`, whose canonical input is the cleaning steps list. The actual dataset builder stores that list under `cleaning.steps`. This diagnosis concerns the parent preparation boundary, not the model.

Original fixture inventories and frozen source inventories compared equal before/after. Server shutdown returned exit 0. These are disposable authored fixtures, not evidence of pretrained model quality. The live owner deployment was unchanged.
