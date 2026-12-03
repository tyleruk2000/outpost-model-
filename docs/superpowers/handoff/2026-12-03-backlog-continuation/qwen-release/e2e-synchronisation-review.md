# Real chat lesson browser test synchronisation review

Read-only diagnosis and review; no live test actions, native starts, process signals or source edits performed.

The retained interrupted test identifies `clickAction('Prepare authored examples', ...)` as waiting for a POST response that never arrived. This is consistent with the concrete source race: the device-check handler awaits the POST, then awaits `invalidateQueries`, then clears `pending`. The test's POST response waiter returns before that follow-up setup refresh and React state completion. During the gap, Prepare remains intentionally disabled.

The installed Playwright 1.63 implementation (`coreBundle.js`, `_press` around line 20565) focuses the element and sends the keyboard key; it does not wait for the button to become enabled. Pressing Enter during this disabled state need not trigger any POST. The old `waitForResponse` then inherited the very long test timeout. This explains the no-run observation without evidence of a stalled product operation. The disabled UI guard is correct; no product change is indicated by these observations.

The corrected helper first obtains the exact role/name button and awaits `toBeEnabled`, then registers its POST response waiter before pressing Enter. The explicit 120-second response timeout prevents another silent 30-minute wait. This preserves the actual keyboard interaction and will fail with a useful readiness assertion if the page never becomes ready.

The final test drives local admission, CPU selection/device verification, authored preparation and Start through the actual UI, asserts the four expected POST paths, then switches to blocked-and-recorded writes and outward requests while checking saved evidence. Its remaining API polling is read-only. The opt-in/disposable-server boundary is retained. No additional material issue found in these test changes.

Acceptance: synchronisation correction accepted statically. The corrected actual Playwright execution remains necessary; this review does not claim its result.

Reviewed test SHA256: `956c5cd518021b12a94a84d44635e6b5d28b6ac8aceb490b83fcff2a4d33007f`.
