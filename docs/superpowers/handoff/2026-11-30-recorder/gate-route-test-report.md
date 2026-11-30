# Guides route test diagnosis

The failing smoke test puts first-time lazy route loading and the heading
assertion under Testing Library's 1,000 ms DOM query deadline.
`createMemoryRouter` starts initial navigation synchronously, leaving
`router.state.initialized` false until the dynamic import and its dependencies
finish. While they load, the registered route displays “Loading guides…”.
The Guides component returns its level-one heading synchronously when rendered.
Its index reads the bundled catalogue and has no API request to wait for.

The full-gate failure at
`/private/tmp/modellab-handoff-gates-fon50yww/web.log` reported 1,075 ms and
showed that genuine route fallback. The run had no import error. The earlier
raw-module denial is a different failure and the test cache and Vite file
policy are unrelated to the proposed change.

## Evidence

All probes were run in a private archive of HEAD (`e4338e3`), with the
working-tree `guideApiPaths.json` copied in and pinned dependencies reused.
Logs and instrumentation are in
`/private/tmp/modellab-route-probe-GH1oqie9/`.

| Probe | Result |
| --- | --- |
| Focused, unchanged App test file, Vite load/transform tracing (`cold-baseline.log`) | All 16 passed. |
| Focused, cold Guides route with timing instrumentation (`cold-timing.log`) | Initially uninitialised with no router error. Vite processed 48 raw Markdown file load/transform pairs in a 46 ms window. The catalogue's synchronous heading extraction took 503 ms for 48 guides. The router finished without error at 746 ms and the real H1 was found at 778 ms. |
| Unchanged App test file with a private, Vite-only 1,200 ms delay in loading `docs/real-world/system-overview.md` (`exact-baseline-slow-red.log`) | Guides failed in 1,014 ms with “Loading guides…” still visible. The other 15 passed. |
| Exact proposed patch under the same delay (`exact-patch-slow-green.log`) | Guides passed in 1,719 ms and all 16 App tests passed. |
| Exact patch at normal speed, App, Guides and catalogue tests (`exact-patch-normal-green.log`) | All 24 tests across three files passed. |

The Markdown glob grew from 35 eligible docs files (366,708 bytes) at the
Deeper look handoff commit `c29a29a` to 45 (463,555 bytes) at HEAD. The three
root documents are additional imports in both cases. This creates more work
on a first load. The isolated measurements show cold route graph processing
and local Markdown evaluation can consume most of the existing deadline.
The original concurrent run was not instrumented, so its exact breakdown
between Vite, module execution and worker scheduling is unknown.

## Proposed test-only change

`/private/tmp/modellab-route-test-fix.patch` adds
`await act(() => vi.dynamicImportSettled());` after rendering each nav route,
before the existing real level-one heading assertion. Vitest waits for the
import graph and React flushes resulting updates. This gives test-runner
module loading a separate completion signal, keeps the existing one-second
DOM query deadline, and remains bounded by Vitest's per-test deadline.
If the import fails, the real router error boundary still lacks the expected
heading, so the assertion still fails. The memory router and real registered
routes are exercised, including lazy initial navigation.

`git apply --check /private/tmp/modellab-route-test-fix.patch` passed.
No repository files were edited. The probe hook is private. No full suite,
typecheck, build, server or Docker checks were run for this diagnosis.

## Review and application

The independent reviewer `review_route_test` approved the candidate patch.
The patch was applied to `web/src/app/App.test.tsx` for `lab-bok`.
The focused check on the working tree passed all 24 tests across three files
in 2.38 s with the normal Vite configuration.

```sh
cd web
pnpm exec vitest run src/app/App.test.tsx src/features/guides/Guides.test.tsx src/features/guides/catalogue.test.ts
```
