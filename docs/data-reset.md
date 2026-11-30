# Clear the lab and start again

In **Settings → Delete lab data**, preview what will be removed. The preview
shows the lab's data folder and the collections found there. Type
`DELETE MODEL LAB DATA`, then use **Permanently delete lab data** to confirm.
Pressing Enter in the confirmation field does not delete anything.

```mermaid
flowchart LR
  A[Preview the local data] --> B[Read what will be removed]
  B --> C[Type the confirmation phrase]
  C --> D[Press Permanently delete lab data]
  D --> E[Start again with an empty lab]
```

This removes the lab's datasets, tokenisers, training runs and checkpoints,
experiments, temporary uploads, downloads and saved lab settings. You cannot undo
this in the app. Save anything you want to keep before confirming.

Your original source files outside the lab's data folder, external archive
locations, the application code and a connected Outpost server are not deleted.
Downloaded files, token files, checkpoints and snapshots on named external locations stay there. Reset removes the local catalogue and its connections to those files and to archived runs. Back up the local data folder before resetting if you want to reopen them later. Unrecognised files in the data folder are kept. Your browser's colour theme is
also kept.

The lab refuses to reset while work is active. Stop or wait for training,
downloads and other background tasks, then preview again. A preview expires after
five minutes; changed files also require a fresh preview. If deletion stops part
way through, the app reports the failure and blocks further data changes until
it is restarted, so it does not continue using stale information.

After a successful reset, open Datasets to create your first dataset again.
Other open tabs refresh to Settings rather than displaying deleted results.
