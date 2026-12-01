# Sparse saved playback acceptance proof

The patch changes `e2e/model-saved-playback.spec.ts`. It retains the real step-0/2/3 training-form, wait and pause, stale-file history, Stop reading and prompt expiry journey. A second Chromium journey verifies the sparse fixtures. The before bytes match the working tree and the integrated Task 11 A and Chat correction candidate at `/private/tmp/modellab-playback-teaching-candidate-g_vhxbd1`. The proof ran from this directory's `source` copy. See `proof-source-hashes.sha256` for the before and after hashes and `frozen-runtime-hashes.sha256` for the compared runtime source hashes.

## Authored fixtures and browser behavior

Both runs use the same explicitly private pasted dataset and fitted character tokeniser. The dataset has 24 lines numbered 0 to 23 in the form “Harbour note 0. The oar slips into the water. Two gulls turn over the boats.” Its text SHA-256 is `3a1419356086bc3bd0568eb6897822c88c3a63563f397e3aa801456fb8d10277`. Both CPU GPTs have one layer, two heads, width 32, context 16, batch size 2, dropout 0.35, seed 71, 10 updates, a 10-update full-save and evaluation cadence, a six-update snapshot cadence, zero warmup, learning rate 0.003, AdamW weight decay 0.1, clip 1 and random batches. The prompt and training sample text are “The oar”. The second run omits `save_initial` and uses the same remaining settings.

Before each keyboard Space confirmation, neither timeline nor input is present and no frame, manifest or prompt observation request has begun. ArrowRight selects steps 6 and 10 at zero-based slider values 1 and 2. Home returns to step 0. The accessible value text gives the actual step and one-based position in three saves. At 0 and 6 the manual gap labels say that steps 1–5 and 7–9 respectively have no saved weights. With no initial save, the picker lists only 6 and 10, the slider starts at 0 of a maximum of 1 and the heading is “Saved step 6”. Pressing Enter on Play reads each authorised saved frame in order, including the first positive save in the run without a starting checkpoint.

The step-6 screenshots show the 7–9 label in a 1440 px dark viewport and a 390 px light viewport. The 390 px page had a horizontal layout width of 390 px. The screenshot files are beside the sparse browser JSON. The separate lifecycle journey captured both themes at both widths.

## Native calculation

Playwright checks that its own private temporary directory is current. It runs `../server/.venv/bin/python -c <native-oracle.py contents> <disposable-data-dir> <run-id> "The oar" <retained-input-json>` from `source/e2e` with `PYTHONPATH` set to `source/server`. `native-oracle.py` is an exact extraction of the Python passed to `-c` by the test. The browser runner created the short-lived data directory and removed it at shutdown.

The calculation enumerates native save files after playback, reads each with weights-only CPU loading, checks the saved run and step, restores GPT from that file's configuration and tensors, and independently encodes the authored text with that file's frozen tokeniser. The exact retained IDs are `[15, 20, 18, 2, 24, 16, 26]` in both runs, with position 6 selected in a seven-token window beginning at 0. The forward pass executes once per file in inference mode with dropout inactive. The oracle applies float64 softmax across all 32 logits. The independent descriptor and tokeniser revision calculation agrees with the manifest and prompt request and response. The file SHA-256 records the native bytes separately from the revision.

All 32 probabilities in each of the five playback API responses match within `1e-7` absolute, allowing rounding between the API's float32 softmax and the oracle's float64 softmax. All 12 visible probability meters at the final step of each run also match. The largest visible-meter error was about `2.85e-9`.

| Starting save | Native step | Format | File bytes | Largest absolute API error |
| --- | ---: | --- | ---: | ---: |
| Saved | 0 | checkpoint | 77,293 | 3.9101e-09 |
| Saved | 6 | snapshot | 66,099 | 5.3192e-09 |
| Saved | 10 | checkpoint | 199,008 | 2.8482e-09 |
| Omitted | 6 | snapshot | 66,035 | 5.3192e-09 |
| Omitted | 10 | checkpoint | 199,008 | 2.8482e-09 |

## Request evidence

The sparse journey recorded two frame inventories, ten manifests and seven prompt requests with seven successful prompt observations. The with-initial run made one manual text observation at step 0, then automatic ID observations at exactly 0, 6 and 10. The no-initial run made one manual text observation at step 6, then automatic ID observations at exactly 6 and 10. All five automatic model-state requests carried their inventoried file stamp. All three observation request types carried run-specific confirmation after consent. Generation, debugger capture starts, off-origin requests and page errors each total zero. The native file listings and request traces account for all observed frames.

The original lifetime journey recorded 20 manifest requests, seven prompt requests and six successful prompt observations, including the deliberately stopped read. Its generation, debugger capture and error counters were also zero.

Full source revisions, save-file and tokeniser SHA-256 values, raw probability vectors, token IDs, settings, inventory stamps and browser requests are in `/private/tmp/modellab-playback-sparse-proof-8dnasAW3/chromium/model-saved-playback-plays-95bf5-lities-on-one-private-input-chromium/sparse-saved-playback.json`.

## Verification

From this proof directory, using the existing installed environments and Chromium:

```sh
cd source
PYTHONPATH="$PWD/server" pnpm --dir e2e exec playwright test model-saved-playback.spec.ts --output=/private/tmp/modellab-playback-sparse-proof-8dnasAW3/chromium
cd server
PYTHONPATH="$PWD" .venv/bin/python -m pytest -n 0 tests/test_model_frames.py
```

The browser run passed both journeys in 27.3 s, including 14.6 s for the lifecycle journey and 8.8 s for the sparse journey. The project configuration rebuilt the web app and started a loopback-only server. The Browser plugin was unavailable so the repository's Playwright configuration drove Chromium directly. The native frame suite passed all 10 checks in 3.42 s. See `chromium.log` and `native-tests.log` for output.

The first fixture draft surfaced a missing mandatory `sample_prompt` at admission and was corrected before the passing frozen run. This proof awaits independent review and integration.

Release integration note: independent review is approved; see the adjacent review report. Evidence paths above refer to local verification artifacts, not files shipped in the repository.
