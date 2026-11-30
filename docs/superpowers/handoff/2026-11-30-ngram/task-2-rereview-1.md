# Task 2 re-review, round 1

1. **Restore before rewind — addressed.** `server/modellab/training/loop.py:562` loads the full checkpoint into the model, optimiser and generator that will train. `server/modellab/training/worker.py:585` checks the restored step and run config, then checks the file version immediately before rewind. Both launch paths pass the restored objects to training at lines 663 and 813. `server/tests/test_snapshots.py:783` covers unreadable weights, optimiser groups and generator state. The restart test at line 653 verifies a single restore before rewind and compares the final model weights and generator state with uninterrupted training for verified and legacy runs.

2. **Stale evidence on repeated programmatic training — addressed.** `server/modellab/training/loop.py:525` consumes the worker's single-use marker. Every direct invocation measures the supplied inputs, including a second call on a context that already holds evidence. `server/tests/test_snapshots.py:812` changes the training tensor between calls and checks that rejection preserves the first checkpoint and emits no new rows.

3. **Timeline isolation for a mismatched frame — addressed.** `server/modellab/training/loop.py:357` gives a file-specific evidence failure its own exception type. Shared catalogue failures still propagate. `server/modellab/inspect/timeline.py:177` treats the file-specific failure as an unreadable frame. `server/tests/test_timeline.py:495` checks that a neighbouring valid frame survives and that strict comparison rejects the substituted file. Synthetic frames now carry their intended run and step at `server/tests/test_timeline.py:59`.

**New breakage in the fix diff:** None found. **Out-of-scope observations:** None.

**Verification:** The implementer's report records five regression cases failing before the fixes and passing afterwards, followed by 261 focused passes in 60.33 seconds. The six-file fix diff contains the corresponding implementation changes and assertions. No suites were repeated for this re-review.

**Spec compliance:** Approved for Task 2. **Task quality:** Approved. All three findings are addressed, with no new Critical or Important finding in the fix diff.
