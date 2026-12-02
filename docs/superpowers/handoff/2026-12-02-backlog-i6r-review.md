# Independent review of temporary upload recovery

**Changes requested.** Reviewed the `lab-i6r` ticket, the [implementation brief](2026-12-02-backlog-i6r.md), the frozen diff in `/private/tmp/modellab-i6r-full-review.KQHpYM` and the adjacent server paths. The implementation reports 57 passing web tests and seven passing server tests. This review traced the actual startup, retry and draft transitions in source.

1. **P2 — The restart path never offers the new recovery link after retry.** Startup expires staging before it calls `fail_interrupted_builds`, which stores `dataset_interrupted` for a build that was running. When the user retries, `retry_dataset` calls `check_sources` and returns `upload_not_found` without updating the saved dataset. `DatasetDetail.tsx` only shows its new link for the saved error, while `DatasetBuild.tsx` renders the retry error without the link. Share the recovery affordance with the retry-error state and test an interrupted record followed by a real-shaped missing-upload retry response. The current test seeds a saved error of `upload_not_found` and misses this route.
2. **P2 — A draft with several uploads cannot reliably identify the row to replace.** The ordinary server error identifies the upload by receipt ID, while `NewDatasetForm.tsx` renders only filenames. The recovery tells the user to remove the missing row but gives no correspondence. File names can be repeated, including re-imports. The instructed removal clears the mutation error and removes the recovery button before the next step. Supply a reliable ID-to-row mapping or an explicit, unambiguous fallback without removing valid sources, and retain the recovery action through removal. Test two uploads with a single missing receipt, keep the other source and form settings, select a replacement and verify the second submission.
3. **P3 — Recovery can steal focus after the recovery action is over.** In `Sources.tsx`, the file focus effect depends on `hub` and `kind` as well as a permanently non-zero `showUploads`. After using recovery once, manually revisiting the Upload files selection pulls focus away from the source-type control. Initialise a directly linked form with the correct source selected and have the remaining recovery focus run once per explicit request. Test a later keyboard source-type change.
4. **P3 — The expiry explanation needs to distinguish a read that does refresh it.** `archive_uploads.preview_archive` opens the archive with `use_upload`, so opening a ZIP preview refreshes `last_used_at` even though it is a GET. Ordinary Dataset and Storage views stay passive. Qualify the general “viewing” language in the guide, and either scope the recovery affordance to file uploads explicitly or add a separate instruction for an expired Outpost preview, which returns `outpost_receipt_unavailable` and needs the original passage read again.

The backend policy stayed unchanged. Comparing the strict greater-than boundary, startup cleanup and saved-copy semantics with code confirmed the substance of the new teaching. Backup and inventory instructions cover staging separately, keep it private, and restore by deliberate re-import. Buttons in the reviewed UI do not automatically upload a file or resubmit a build. The initial draft inputs held by the outer form remain mounted when the recovery selects the uploader. The review makes no claim about a real browser run or the full repository gates.

## Scoped re-review

**Approved for the ticket scope.** Reviewed the corrected diff at `/private/tmp/modellab-i6r-rereview.Qp9GIQ`.

- A retry response can now offer re-import when the saved error remains `dataset_interrupted`. The new navigation regression exercises the retry first and reaches the Upload files form.
- The draft identifies upload rows by receipt ID during recovery. The action survives removal, and the two-upload regression verifies that the second submission keeps the valid receipt and adds the replacement. The name and other form settings remain in the mounted parent.
- The focus guard consumes the request once. The regression verifies that a later manual source-type switch keeps focus on the selector. The initial deep link still selects Upload files after the first render, which can trigger the normal passive folder setup reads. Those reads are local and no transfer or build starts.
- The shared wording and storage guide distinguish ZIP preview from passive saved-record reads. An expired Outpost preview now gets its own draft instruction to manually select the passage again.

Independent focused run passed all four recovery tests across both files. The implementer also reports 59 passing web tests and seven passing server tests. The release gates remain part of the parent batch.

Final scoped check confirmed the direct re-import link now initialises the source
picker to Upload files before the first render. It no longer briefly mounts
Folder setup.
