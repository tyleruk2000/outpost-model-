# Independent sparse saved playback proof review

## Verdicts

- **Specification:** Approved for lab-g3c.11.4. The proof covers native private saves at 0, 6 and 10, plus a run with only 6 and 10, and retains the earlier lifecycle proof.
- **Quality:** Approved. No blocking findings. A future strengthening would assert a nonempty candidate list before checking the visible meters, so that this assertion cannot go vacuous. The frozen run independently records 12 visible meters for each final frame.

## Evidence

I verified patch SHA-256 `9cd5296b2f14b9a093e7339f0c2c6b13449b1958e39f58b068281b7fb63ee754`, all proof and runtime hashes, the frozen test file, clean forward and reverse patch checks, and the exact extraction of the 34-line Python oracle. The diff changes only `e2e/model-saved-playback.spec.ts`. The earlier journey keeps the actual training form, wait and pause, stale-file history, Stop reading, and prompt-expiry checks. Its smaller legacy fixture is superseded by stricter assertions for the actual sparse run without an initial save.

The browser verifies no pre-consent manifest, frame or prompt reads. It independently names the saves in the picker, checks zero-based slider values and accessible actual-step labels with keyboard navigation, and reads the labels for both gaps. The second run's positive step 6 is shown as the first of two saves. Raw inventories and all observed requests account for precisely the real saved steps. The five automatic state requests use the exact inventoried frame stamps. The observation requests carry explicit permission, exact source revisions and identical retained IDs and position in both runs. The recorded generation and debugger-capture counters are zero.

The oracle verifies the disposable path, enumerates the native checkpoint and snapshot files, safely reloads actual configuration and weights on CPU, independently re-encodes the text, and runs the normal GPT forward pass with dropout inactive. It does not invoke the inspection forward path. It uses float64 softmax and separately derives revision from file identity and tokeniser evidence for exact comparison with actual responses. I independently recalculated the deltas from the exported JSON. All 32 values in each of the five API vectors are within the stated `1e-7` absolute tolerance. The largest difference is `5.3193e-9` rounded up. The 12 visible meters in each final frame have largest difference below `2.85e-9`. The record has two inventories, ten manifest responses and seven successful prompt observations. The previous journey's 20 manifest requests, seven prompt requests and six successful observations match its record.

The supplied logs record both Chromium journeys passing in 27.3 seconds and all ten native frame tests passing. I reviewed their logs and artifacts without rerunning the unchanged suites or reading live data.
