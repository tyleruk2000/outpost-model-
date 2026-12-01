# Private checkpoint copy and passive Recorder status

The four production files matched the approved integrated candidate at
`/private/tmp/modellab-playback-teaching-candidate-g_vhxbd1` before editing.
The seven-path patch applies to those exact before bytes and reproduces the
recorded after bytes. Independent review and release are pending.

## Private input notice

The shared browser notice links the private dataset to the run. The notice
describes word-for-word repetition as possible after a model trains on that
input. Compatible model lookup and the server's named private refusal explain
the same distinction. The inspection refusal uses neutral run wording and
continues to omit the dataset name. The code, fields, consent choice and scope,
and requests' existing permission checks stay the same.

The real server fixture has saves at steps 0 and 24. It checks the model-state
403 and successful explicit confirmation at both steps, confirms the compatible
API model warning and the refusal's `confirm_private` parameter, and checks
that direct Chat refusal and successful explicit confirmation work for both
saves. The shared component test checks accessible description, Space, refusal,
run-level scope through a save change, and a fresh choice when reopened.

The disposable browser trained an authored three-step CPU model. Initial save
0 and trained save 3 each displayed the new accessible wording. Decline,
revoke and reload left Send disabled, while Space and Enter produced one
request for each save, both with `confirm_private: true`. The actual streams
completed. All eight viewport and theme combinations had width equal to the
viewport, with no browser problems. The browser plugin was absent and the
repository's Chromium Playwright workflow was used.

## Passive pairing status

The bounded passive observer treats `RecursionError` as uncertain evidence.
The tests first observe a clean paired store as idle, then exercise each real
pairing path with either invalid JSON on disk or a simulated decoder-limit
exception. Both paths return HTTP 200 with `Cache-Control: no-store` and report
busy. File bytes and modification times, Recorder ownership and cleanup state
are checked. Recovery and Docker are trapped. The exceptional decoder state is
injected, so there is no crafted recursion-triggering JSON payload.

## Verification

- Four server regression cases failed before the production edits for the two
  earlier messages and both uncaught decoder exceptions. The web regression
  failed on the earlier accessible description.
- Focused server suite passed with 111 passed and 1 skipped. See
  `/private/tmp/modellab-private-passive-JDMsnDwd/server-green.log`.
- Focused web suite passed with 126 tests in five files. See
  `/private/tmp/modellab-private-passive-JDMsnDwd/web-green.log`.
- The candidate production build completed within the Playwright workflow.
  The browser passed one end-to-end test and shut down the disposable service.
  See `/private/tmp/modellab-private-passive-JDMsnDwd/browser.log`.
- `/private/tmp/modellab-private-passive-JDMsnDwd/private-passive.patch`, `before/`, `after/`,
  `/private/tmp/modellab-private-passive-JDMsnDwd/before.sha256`, `/private/tmp/modellab-private-passive-JDMsnDwd/after.sha256` and
  `/private/tmp/modellab-private-passive-JDMsnDwd/artifact.sha256` record the review package.
- `browser/` contains eight screenshots and the recorded observations.
  `candidate/e2e/private-notice-proof.spec.ts` is the temporary browser test.

No owner data, live service, Git commit, branch change, or ticket update was used.

## Independent runtime review and decoder measurement

The independent reviewer approved the seven-path runtime patch. The integration
check also decoded ordinary arrays at nesting depths 1,500, 2,000 and 2,047
with local CPython 3.15.2 and its reported default recursion limit of 1,000.
The JSON inputs were 3,001, 4,001 and 4,095 bytes. All three decoded, so these
bounded inputs produced no native `RecursionError` on the local runtime. The
status tests verify that exception path with controlled injection.

## Private notice documentation correction

The architecture guide, private dataset glossary entry and two server route
docstrings now explain when a run records private training input and why the
initial save also receives the warning. The text makes possible word-for-word
repetition conditional on training and preserves the documented request fields
and refusal scope. The two Python files are identical under an AST comparison
after excluding the module docstrings.

The four-file baseline matched the approved integrated candidate. The scoped
`/private/tmp/modellab-private-passive-JDMsnDwd/closeout-docs/documentation.patch` applies cleanly to
the archived before bytes and recreates the four after files. The docs and
permission-route checks passed all 26 tests. See the
`/private/tmp/modellab-private-passive-JDMsnDwd/closeout-docs/docs-and-permissions.log`. The independent
documentation review is pending.

Release integration note: independent review is approved; see the adjacent review report. Evidence paths above refer to local verification artifacts, not files shipped in the repository.
