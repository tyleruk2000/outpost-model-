# Saved-state teaching increment

Baseline `551c293`. Product scope: Map distinguishes next-token prediction from
embedding search and links both existing readers; the stack guide matches.
N-gram text identifies its configured output cap as a request limit rather than
a measurement. A new disposable browser journey adds missing/controlled-error,
recovery and actual saved-count evidence. No backend runtime behaviour changed.

The private implementer supplied five frozen files with patch SHA-256
`729a1e35928f3d6d611c47b4746f3d8bc44fdd3ed5feb1ed9fef3822242bc66b`.
Root verified the patch and every predecessor before applying it. An independent
reviewer approved the patch and checked actual source, hashes, screenshots and
state JSON; see [review](teaching-review.md) and [state matrix](teaching-state-matrix.md).
Root added the two real Map captures and their README/Guide links.

## Joined verification

- Server baseline: **3,729 passed, 21 skipped**, 493.25 s. Existing fork warning
  in the retention external-reader test. Localhost test access was required;
  the restricted attempt failed at the fixture socket bind, not a product change.
- Integrated web suite: **1,710 passed, 145 files**, 27.44 s.
- Integrated TypeScript and production build passed; build 1.31 s.
- Final documentation/Guides checks: **23 passed**, 2.51 s.
- Integrated native Chromium: **three passed**, 41.1 s: dataset/tokeniser,
  n-gram held-back comparison, and the new saved-state journey. Each uses
  disposable data and a temporary loopback server; its shutdown completed.
- Real state captures include 1440/390 and both themes, keyboard interactions,
  no horizontal overflow and deliberately labelled injected HTTP errors.

The implementer's first full web run had an unrelated microscope-selection
failure. The unchanged isolated test, implementer's final full rerun and root's
integrated full rerun passed. Keep this history; do not claim it was fixed.

Logs are `/private/tmp/modellab-continuation-baseline-server-unrestricted.log`,
`/private/tmp/modellab-continuation-web-integrated.log`,
`/private/tmp/modellab-continuation-build.log`,
`/private/tmp/modellab-continuation-docs-final.log` and
`/private/tmp/modellab-continuation-browser.log`.

## Boundaries and remaining work

No parent teaching ticket closes from this bounded pass. The matrix names the
remaining screen states and human-comprehension requirement. Review noted minor
assertion gaps: empty dataset/tokeniser catalogues and the final destination
are captured but not fully asserted; expected HTTP console-status filtering is
broad. Horizontal checks do not prove vertical page-scroll behaviour. These
limitations are retained rather than relabelled complete coverage.

Own-model fine-tuning, the Qwen product and managed retention remain separate
work. Their plans/rehearsals are not shipped capabilities in this increment.
Deployment and exact owner-data preservation must be recorded separately.
