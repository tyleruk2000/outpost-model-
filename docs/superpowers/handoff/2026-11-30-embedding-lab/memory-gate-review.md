# Independent review of the large dataset memory test

Reviewed patch SHA-256 `f66ba959095330517b15216ba2a57c814b80ac9697cec67fd40789ce5cf3f317`. Both working-tree file hashes matched the implementer's report, reverse patch checking succeeded and `git diff --check` found no whitespace errors in the two files.

## Specification verdict — pass

Both children generate the same deterministic corpus, import the same dependencies, warm up with the same small build and take a baseline before their measured build. The thresholds still select streamed and whole-file readers respectively. The streamed child's second measurement covers the build and character encoding together against the same baseline. The test compares the resulting dataset fingerprints and retains all three strict comparisons against 32,000,000 bytes. The independent whole-read process removes the influence of the earlier streamed workload's lifetime peak on macOS. Linux retains the `/proc` high-water reset. The patch changes only the test and its child helper.

## Quality verdict — pass with one non-blocking finding

In `server/tests/test_large_datasets.py` at line 101, a timed join leaves a hung child alive. The test can raise `queue.Empty` or fail its exit-code assertion, then multiprocessing may still wait for the live non-daemon child at worker shutdown. The old harness had the same failure path. Normal execution drains the small result before joining, checks the exit code and closes the queue. If this path is hardened, kill and reap a child that remains live after the bounded join and retain the original test failure, including when the child supplied a result but exceeded the shutdown deadline.

The recorded focused macOS run reports nine passes across two workers. Both measured replays preserve the fingerprint and place build plus encoding between 22.9 and 25.9 MB and the whole read between 88.2 and 91.8 MB. The failed full run and historical macOS baseline identify the same test, and the controlled prior-peak replay establishes the failure mechanism. I inspected the existing evidence and did not rerun pytest. The integrated gate and Linux execution remain outside this review.
