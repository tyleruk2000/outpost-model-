# Microscope recovery while a saved read finishes

`lab-guw` concerns a selected-save read that can be refused just after a browser navigation aborts its earlier request. Server-side checkpoint decoding owns a single admission slot through the calculation. Cancelling the browser fetch stops the abandoned result from being used, while the server can still be finishing the original work.

## Reproduction

The recorded 2 December browser trace found consecutive step-zero model-state requests 5–10 ms apart. The first browser request was aborted on route-entry change. The next server response was HTTP 409 with `model_state_busy`. The earlier verification encountered the failure once in three isolated debugger runs, outside the concurrent full-suite run.

An independent timing wrapper ran the existing real held-read server test, `test_inspection_preserves_interleaved_training_rng_and_live_adapter`. It used the actual checkpoint and endpoint. The first read paused at meta model construction behind the test's release event. A second request started 36.75 ms after the first, refused with HTTP 409 and exact `model_state_busy` after 1.31 ms, and the first returned HTTP 200 at 47.35 ms. These measurements describe one deliberately overlapped fixture. The timing wrapper lives at `/private/tmp/modellab-guw-timing.Hlf8xB/guw_timing.py`.

## Behaviour

A busy save reports that the earlier read can finish after the person leaves its view. **Try selected save again** is an explicit, keyboard-operable action for the current saved selection. It goes through the existing verifier and preserves the consent, run, steps and expected revision pins. The deleted, changed or unverifiable-save routes keep their existing reopen behaviour. The server's admission slot, continuation rules and read bounds are unchanged.

The real debugger browser test can retry only `model_state_busy`, with up to three explicit keyboard actions. The test still asserts zero saved-model/debugger observations before consent, and checks the original raw capture, exact source and calculations. A different error fails the journey. Any filtered Chromium console conflict must be backed by an actual status-409 response on the model-state route, and all such responses must name `model_state_busy`.

## Verification

- The held-read UI and pinned revision tests initially failed on the missing busy action. All 50 tests in `MicroscopeScreen.test.tsx` then passed. The new test controls only the latency/refusal at the fetch boundary, traces the aborted request signal, proves no automatic retry, and verifies the resumed exact private selection and discarded old result.
- The real interleaved server test passed both normally and with the timing wrapper. The wrapper only measures request timing and leaves the endpoint and its held-read barrier intact.
- The real private debugger scenario passed three isolated Chromium runs in 33.6 seconds, with actual captured arrays and clean shutdown of the disposable lab. The first restricted attempt could not bind a local socket. A permitted local run was used for the measurements.
- A separate disposable copy of the browser test replaced just the first authorised step-zero HTTP response with the server's exact named 409. The next read and all captures used the real server. Chromium received the refusal, exercised the keyboard recovery and matched the console conflict to the named response. The complete journey passed in 15.4 seconds with clean shutdown. That controlled copy is at `/private/tmp/modellab-guw-browser.NMamvT/e2e/model-debugger.spec.ts`.

## Integrated browser gate follow-up

The first combined Chromium run passed the private debugger and exposed a
separate Chat handoff test race. It opened a real recorded receipt for token 1
while the test expected token 2. There was no busy error at the failed
assertion. In Chat, **Explain this reply** can open as soon as the first
streamed token is present. **Next token** is disabled until the second piece is
available. The harness sent two adjacent keyboard commands without looking for
the enabled Next control or the selected token in between. Playwright's
`locator.press` focuses and sends the keys without checking whether the control
is enabled. The correction checks that the Next control is enabled, presses it
once, and waits for the visible token 2 selection before opening the receipt.
The recorded token, exact input and numerical assertions are unchanged.
Failure artifact: `/private/tmp/modellab-guw-chat-token-race-error-context.md`.

The integrated run ended with 69 passing cases, four optional skips and the one
Chat readiness failure above (5.5 minutes), with a clean disposable shutdown.
Log: `/private/tmp/modellab-guw-full-browser-20261202.log`.
The fresh run of all four Chat handoff cases plus the original debugger journey
passed all five in 33.1 seconds and shut down cleanly. Log:
`/private/tmp/modellab-guw-handoff-rerun-20261202.log`. The only correction
between these runs was in the browser test. The checked SHA-256 of
`e2e/model-chat-handoff.spec.ts` is
`e5df23932aa9e44cb302548fa9061e6b199f590cde282cc4480f7d7b970411fc`.
