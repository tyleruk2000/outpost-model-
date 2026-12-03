# Read the local connection test and download forecast

This bounded `lab-sf8.13.3` increment follows the
[click-first audit](2026-12-02-backlog-sf813-click-first.md) and its F11 support findings.
The private baseline is `3d84112da81e6533c080a86af33ba8668dd90343`.

## Settings

**Send test message** explains the short connection test beside the existing message input.
It requests up to 32 new tokens and may finish sooner. The displayed limit and the actual
compatible-API request share one value. **Open Chat** takes the learner to ordinary
conversation. Settings uses the selected compatible model name, which may follow a newer
saved step. The normal Chat destination lets the learner choose its own saved source.

The real browser test trained one small CPU GPT on authored orchard text in a disposable
catalogue and enabled the temporary local chat setting. Enter sent the prefilled
“The rain fell on” once through the native compatible API with `max_tokens: 32`.
The native reply reported 16 generated tokens and a stop finish. Enter on **Open Chat**
caused no generation request. The test restored the temporary API setting.

[Phone view of the connection test](../../screenshots/settings-connection-test.png).

## Download plan

Choose a file name or its bar to highlight the same row. The selected control keeps focus
and shows the estimated start → transfer end. Its labelled row gives status, exact whole
seconds from the current plan, exact remaining bytes, and the existing file-detail link.
Start and end are estimates relative to now. The speed above the chart carries its
recorded basis, measured total, configured limit or unknown. A paused or attention row
is outside the forecast. A verification row has finished transfer and can still be
checking the file. An unknown time has no bar. The table scrolls within its own keyboard
region on a narrow screen.

The unmodified native download service generated the browser fixture from a temporary
queue with its scheduler never started. Browser routing supplied those actual plan,
list and detail responses. This lets a learner check the display of a real estimate
with no transfer. At a configured 20 kB/s with one slot, the authored orchard row
was estimated at 0 → 6 seconds and the 760,000-byte river row at 6 → 44 seconds.
The latter bar used those same offsets on the 44-second scale. A file of unknown
size had no end. The file behind it had neither time. A paused file stayed outside the
estimates. Opening the river detail kept its exact file identity and made no write request.
File checks and dataset preparation are separate from transfer timing.

[Selected row and its matching time bar](../../screenshots/download-plan-estimates.png).

## Verification and remaining support coverage

The component regression covers active measured speed, the configured limit, unknown sizes,
unknown times, paused and checking rows, and keyboard row selection. The real browser
case checks desktop and 390 pixels in both themes, focus and scroll inside the table.
The Settings browser case checks the same widths and themes and the actual native reply.
The existing task/outage and missing-route browser coverage still applies.

The focused gate passed 55 web tests, two existing native estimator checks and six
Chromium cases. The browser built the production interface and stopped its disposable
server after the checks. TypeScript and the 21 documentation checks passed. Raw captures
and browser request evidence are in `/private/tmp/modellab-support-reading/browser-exact`
and `browser-exact.log` at the same workspace root.

The rest of the support route and state audit remains open. The forecast evidence records
estimated times. First-time learner feedback remains separate.
