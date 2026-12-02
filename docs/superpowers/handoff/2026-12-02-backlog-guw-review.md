# Independent review — lab-guw

Root reviewed the implementer's three-file diff separately from implementation,
against the ticket and held-read regression. Approved pending final integrated
browser gate. The UI special-cases only model_state_busy, keeps the selected save
and requires a new deliberate action. It does not introduce polling/retry on page
load, relax private consent or reinterpret stale/replaced evidence. Other errors
retain their existing handling.

The regression holds step 0, moves to step 3 with private consent, proves the
old response is ignored and proves the retry reads exactly step 3. The real server
held-read test provides the concurrency mechanism and timings in the implementer
report. Browser retries are bounded and assert the exact refusal code before
pressing the actual control; excluded Chromium HTTP errors are cross-checked
against response bodies. This does not ignore arbitrary 409s or console errors.

Evidence from implementer: 50 microscope tests, three ordinary real browser
repetitions and a controlled named-refusal browser run with real capture data.
No critical or important remaining findings in this scoped change.
