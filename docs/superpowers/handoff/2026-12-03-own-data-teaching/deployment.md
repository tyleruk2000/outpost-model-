# Own-data teaching deployment

Source `ef6f36db0eb17fa1501caa0f7a769908d42a08b3` was committed and pushed to
`origin/main`, then built from the committed checkout. Product commits:

- `23d9403`: own-document embedding preparation, training and exact inspection.
- `ed8a746`: connected training examples, losses and checkpoint comparisons.
- `9ede3d3`: RAG passage identity, exact inputs and confirmed execution.

The guarded deployment backed up the current owner data to
`/private/tmp/modellab-owner-rollback-20261203-053737` before restarting the local
app. Exact file inventory and SHA-256 checks confirmed all **405 saved files**
were byte-for-byte identical after the restart, with no additions or removals.

The app is available at `http://192.168.1.232:8321`, with the Knowledge-base lab
at `/knowledge`. The process started as PID 26538. Browser viewing remains
token-free as the owner requested; the separate coding runner key remains
private. Existing local model settings were retained. No live Outpost changes
or new downloads were made.

Release checks and independent reviews are in [release evidence](release.md).
The final read-only live Chromium check passed for Knowledge, Follow, Embeddings
and scratch Train at 1440 and 390 px, in both themes. It retained keyboard checks
for buttons and disclosures; native select values used Playwright selection
after Chromium on this Mac ignored the End key in the initial check.

No external, mutating, coding-runner or WebSocket requests were made. Four
explicit read-only embedding memory estimates ran. No browser page errors were
observed. The live app had no available saved Knowledge answer attempt or local
Embeddings corpus, so those live reopen checks were explicitly skipped; the
joined disposable-data browser journeys cover them. The report is
`/private/tmp/modellab-owner-app/own-data-live-check.json`.

After the browser checks, the complete inventory and every saved-file hash
still matched the backup: **405 identical files, no additions or removals**.
