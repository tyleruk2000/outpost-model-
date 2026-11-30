# Task 2 independent review

**Spec compliance — issues found.** A continuation can destroy history before the selected checkpoint successfully restores. A reused programmatic context can save evidence for different training IDs.

**Task quality — needs fixes.** The first two findings were reproduced using temporary lab data and the installed environment. The controller's server gate exposed the Timeline integration issue.

## Findings

1. **Important — an unreadable restore state passes the pre-rewind check.** `server/modellab/training/worker.py:573` checks that `optimiser` and `batch_rng` keys exist. At line 590 the worker rewinds the run. The training thread first tries to restore the model, optimiser and generator at `server/modellab/training/loop.py:486`. I used the normal Continue endpoint on a finished two-step run marked interrupted. I kept its evidence and weights intact and replaced only `batch_rng` with a one-byte `uint8` tensor. Continue returned HTTP 200, both the later metric and snapshot disappeared, and the run failed when PyTorch refused the generator state. Complete a real restore of the selected payload before discarding history, and carry the restored state into training. Add a regression that verifies the later history survives a readable but unrestorable checkpoint.

2. **Important — a second programmatic training call can certify stale evidence.** `server/modellab/training/loop.py:515` measures direct callers' IDs only while `ctx.input_evidence` is empty. Line 520 stores that measurement on the caller's mutable context. I trained once using the matching tokeniser and tensor-backed splits, filled the training tensor with zeros, then called `train_gpt(ctx)` again. The second call trained and saved a checkpoint with the first call's ID digest. The caller supplied no evidence. Recheck programmatic inputs on each invocation. Limit any shortcut for the worker's already-measured readers to the preparation and launch that own them. Test the public training entry point with the same context across two calls.

3. **Important — Timeline does not recognise a step-specific evidence failure.** `server/modellab/kinds/gpt_kind.py:882` verifies the file's run and step during ordinary Explore loading. A substituted snapshot raises `input_evidence_mismatch`. At `server/modellab/inspect/timeline.py:140`, only `checkpoint_unreadable` qualifies for the existing skip-one-frame behaviour. One wrong snapshot therefore aborts even a request that has other readable frames. Preserve file-level isolation in Timeline and keep strict comparison rejecting the substituted checkpoint. The six failing Timeline tests also use `server/tests/test_timeline.py:59`, which copies a step-5 payload verbatim under different run IDs and step numbers. Give those synthetic frames their intended identities and add one genuinely mismatched frame alongside a valid one to check the Timeline recovery path.

## Verified behaviour

- `server/modellab/datasets/input_evidence.py:41` normalises valid IDs to little-endian uint32 before hashing. Line 73 checks the live text, open reader identity and token counts for both splits. `server/tests/test_input_evidence.py:15` checks the digest against the eight specified literal bytes.
- `server/modellab/tokenisers/store.py:486` constructs the ready tokeniser from the saved bytes. `server/modellab/datasets/encoded.py:321` selects or encodes the reader against that identity. The BPE child receives that tokeniser's serialisation at `server/modellab/datasets/encoded.py:470`.
- `server/modellab/kinds/gpt_kind.py:905` reads a single size-checked payload under the selected step's lifetime. That same payload supplies its evidence, causal setting, model and tokeniser. `server/tests/test_snapshots.py:646` exercises placed and archived checkpoints and snapshots. `server/tests/test_snapshots.py:605` covers an interrupted legacy chain without backfilling.
- `server/modellab/training/worker.py:784` registers dequeued readers for cleanup before measuring inputs. The queue test at `server/tests/test_queue.py:625` covers same-length text, same-size shard and raw tokeniser changes, retained history and the following queue item.

## Review evidence

All 11 file hashes matched the supplied manifest for the frozen diff against `ed28d912ee5c60da62613df7004a6dd74d79b9ab`. The implementer reports 153 focused passes and 246 wider passes with one Linux-specific skip. The controller's full server gate recorded 2,233 passes, five skips and six Timeline failures. I ran only the two additional behavioural checks above. Their standalone test client emitted FastAPI's existing Starlette/httpx deprecation warning.

For integration checks I inspected the BPE encoder boundary, split hashing and dataset reader lifetime, `TokenSource.read`, selection in `RunStore.open_step` and the pinned descriptor in `SavedStep.for_kind`, experiment reader sharing, reader cleanup after training, and the restore and model reconstruction code where diff hunks ended mid-function. The owner-approved reader identity changes are within the brief.
