# Task 3 fix round 1 — independent rereview

**Verdict: accepted for this component scope. The original P2 finding is closed.** No further actionable finding in the correction or adjacent container-validation logic. Root integration, full gates, product/browser acceptance and Task 4 remain separate as described in `independent-review.md`.

Reviewed incremental patch SHA-256 `345780007d7e312bccdafd89cffe6f798c23cadbaadf3493e59c4c1720ef2a2e` and full candidate `e2a0784a997fcce384e8b3674192cea8fe69b326dd93860707662be323519ec7`. Verified all fix-one evidence hashes and all ten candidate file hashes. Only the saved reader and its tests change from the original candidate.

The reader now establishes mapping types before mapping operations on header, metadata, manifest, identity, named shapes and tensor records. It validates manifest encoding and dimensions/extent array containers before using them. The original null-header AttributeError is converted to the existing `chat_checkpoint_changed` LabError. Source/digest/size checks, exact tensor inventory, offsets and complete-file authority are preserved; native numerical code is unchanged.

Independently ran the entire candidate test file using the existing server interpreter, private candidate PYTHONPATH and pytest cache disabled: **62 passed in 2.16 s**. Its 21 malformed-container variants exercise catalogue GET, selected-step GET and Continue POST for a complete file without a checkpoint event. They assert 409 with the correct error code, unchanged file bytes/history/stopped status and no active worker. This directly covers the original finding rather than relying only on a private parser test. The retained red log documents six failing variants before the correction; the broader retained focused log reports 154 passed and one optional skip, not independently rerun here.

Also independently invoked the corrected `read_saved` on all ten retained actual CPU/MPS step 0/1/4/8/12 checkpoints. Every exact expected revision and recorded byte count validated. No model, helper, numerical job, download or full suite was started. Earlier independent evidence of 449 CPU / 450 MPS exact continuation tensors and sixteen reaped children remains applicable; this correction changes no native writer or mathematical source.

No root or candidate source edits were made by this reviewer. This report is the only rereview output written.
