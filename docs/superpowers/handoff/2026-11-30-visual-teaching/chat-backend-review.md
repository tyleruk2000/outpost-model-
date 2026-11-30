# Chat token inspection review

The initial independent review covered the GPT checkpoint loader, sampler, Chat stream, new inspection routes and focused tests. The subsequent full server gate found an archive compatibility issue beyond those focused tests.

- **Recorded choice.** The sampler records the point it drew and the interval containing it. Across 15 paired decisions, enabling recording preserved the original token, candidates, cache counts and global random state. The pairs included greedy sampling, a forced token and a context window rolling over.
- **Reconstructed calculation.** Five selected-token scores recalculated from the retained input agreed with their recorded scores within the trace’s four-decimal display precision. The selected output enters the input for the following decision. Cached generation can differ slightly from a full forward pass.
- **Saved step.** Loading checks the file descriptor’s version before and after reading. Inspection checks that the recorded file version and vocabulary match the in-memory adapter used for the calculation. Review fixes covered old saves without an internal step number, a local file disappearing during the check, and a precise message when the file version changes.
- **Limits and privacy.** Private runs require explicit confirmation before model loading. Both routes take the token IDs in a POST body. Input is capped at 1,024 IDs and the model’s own context length. The full trace validates vocabulary IDs and head selection and permits one calculation at a time.
- **Verification.** All 64 tests in `test_chat_walkthrough.py`, `test_dataset_privacy.py`, `test_generate_api.py` and `test_sampling.py` passed using the repository server interpreter and an explicit repository `server` import path. They include a replaced checkpoint, private confirmation, an old save, and existing generation and sampling behaviour.

## Archive regression from the full gate

Five existing tests failed on macOS when opening saved steps on archives or external storage. Asking for metadata through the private `/dev/fd` alias returned a different device number from the descriptor used to read the same file. The comparison rejected valid saved steps.

The corrected loader takes the version directly from the file descriptor it passes to PyTorch, before and after reading. Chat reopens the selected archived step and checks its pinned descriptor. All five affected tests and the three Chat walkthrough tests passed on an independent rerun. A separate temporary training run exercised Chat and token inspection at an archived snapshot and checkpoint. Both returned embedding lookup, attention projections, attention mix, feed-forward projection, final normalisation and output scores. After restoring the run, inspection with the old archive revision returned HTTP 409. The archive fix and full-trace response passed this review.

## Browser handoff

Chat’s reconstructed path uses the checked adapter for the calculation itself. The separate Explore handoff checks the step when entering Explore, whose ordinary panels then use the currently available checkpoint. The browser review needs to verify this distinction in the visible wording, confirm operation on plain HTTP on the LAN, and check that submitting a prefilled Chat prompt keeps its text and IDs out of the address and browser history. All three were reported to the implementer. The backend verdict covers the server surface.

## README and guide reader findings

The README’s screen names, disclosure labels and data flow match the implemented controls. It now directs readers to an individual run for its loss chart and supplies an accessible name and description for the flowchart. The alternate source reader shows the underlying file and line numbers.

The Chat guide and architecture guide now describe keeping the retained input in the current tab’s memory when moving to Explore.

## Final archive and complete-trace review

The independent reviewer approved the descriptor-based version capture and full trace response. Eight additional checks passed, including the five regressions from the first full suite. A real test run recorded and reconstructed a Chat token from both an archived snapshot and an archived checkpoint. Both traces included embedding, QKV, attention mixing, MLP, final normalisation and unembedding. Restoring the weights caused the old revision to return 409 as intended. `SavedStep.stat()` uses the pinned descriptor for archived files.

The independent frontend reviewer subsequently verified the LAN-safe reference, private in-memory prompt resubmission, fresh-Explore labelling, legacy/partial evidence, forced and greedy choices, and keyboard calculation selector. All 63 focused Chat/Explore tests passed. No unresolved review finding remains; complete integration checks are recorded in progress.md.
