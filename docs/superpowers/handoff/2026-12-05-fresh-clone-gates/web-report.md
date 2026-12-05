# Web and end-to-end gates: report (5 December 2026)

Branch `claude/friendly-edison-ja2seg`, starting at 3aa284c. Linux container, 4 CPUs,
Node 22.23.5, pnpm 10.28.0, @playwright/test 1.63.0 (pinned; found the pre-installed
Chromium in `/opt/pw-browsers` through `PLAYWRIGHT_BROWSERS_PATH`, nothing installed).
`data/` in the repository is empty and was not touched.

## Result

- Web gate: green. 152 files, 1,806 tests passed; typecheck clean; build clean, no warnings.
- End-to-end gate: green, twice in a row. 107 tests: 97 passed, 10 skipped, 0 failed.
- No production safety guard changed. No e2e test changed, skipped or weakened.

## Commits (not pushed)

1. `c07aadc` Drop exact option from regex role queries in tokeniser origin test
2. `28867d3` Let Guides open the GPT-2 product policy the fine-tuning guide links
3. `e4bc84a` Keep the Microscope's default step while its address is being recorded

(The other agent's commits `eee4aab`, `7edc5a0` and `5786bb6` are interleaved on the branch.)

## Failures, causes and fixes

### 1. Type-check: `exact: true` in role queries

`web/src/features/tokenisers/TokeniserOrigin.test.tsx` lines 264 and 269 passed
`exact: true` with `getByRole`/`findByRole`. Role queries have no `exact` option. With a
string name `exact` is not relevant either, and the names here are anchored regular
expressions (`/^A\s*1$/`), which already match the whole name. Removed the option from
both lines. What the test matches is the same.

### 2. Guide catalogue: `docs/fine-tune-your-model.md:193` → `../runtime/gpt2_product/policy.json`

Cause: Guides opens a repository file only if it is listed in the source-view
catalogue, `SOURCE_LOADERS` in `web/src/features/guides/guideAssets.ts`. That list is
bundled read-only at build time and holds exactly the files reader guides link to
(the comment says so). `runtime/recorder/README.md` is already listed for the same
reason. The policy file is tracked, holds only public limits and package versions,
and has no secrets. Opening it in the app is safe and follows this pattern.
Fix: added `"../../../../runtime/gpt2_product/policy.json"` after the Recorder README
(guideAssets.ts line 26). The guide is unchanged.

Side note (not fixed, outside web/e2e): the Dockerfile's web-build stage copies no
`runtime/` folder and only two `server/tests` files. In a Docker build the glob silently
leaves out `runtime/recorder/README.md` (already listed before this change),
`server/tests/test_recorder_proxy.py`, other listed test files and now
`runtime/gpt2_product/policy.json`. Those links would show as unavailable in the
container image. `pnpm build` from a clone is not affected. If the image should match,
add `COPY runtime ./runtime` and the listed test files to the web-build stage.

### 3. Microscope race (product bug, fixed in the component)

Test: `MicroscopeScreen.test.tsx` › "picks and pins the latest real step without calling a
legacy positive save initial or finished". Before the fix it failed in 1 of 3 plain runs
here. With instrumentation, every failing run showed the address replaced with
`?run=…&step=6`. It came from the address-canonicalising effect in
`MicroscopeScreen.tsx` (formerly line 700).

Cause: when the address has no step, `SavedMicroscope` picks the newest save
(`steps.at(-1)`) and records it with a replace navigation. React Router 8's
`RouterProvider` applies router state to React inside `React.startTransition`. So
`router.state` already says `step=2`, but React has not yet rendered that address. A run
event (here `setQueryData`, in the app the live run stream) is an urgent update. It
renders the old step-less address again with the longer list `[0, 2, 3, 6]`. The default
becomes 6, and the effect replaces the address with step 6. This breaks the promise in
the code's own comment that "later run events … cannot move the step the address now
names". The same thing can happen in the browser. The window can be long when the
transition suspends on a lazy chunk.

Fix (`web/src/features/microscope/MicroscopeScreen.tsx`, `SavedMicroscope`, the
`defaultStep` ref just above `const step = …`): hold the default chosen for this history
entry, keyed by `location.key` and run ID. If that same entry renders again before the
recorded address arrives, and the held step is still saved, use it. A new history entry
(another navigation, a run change, a reopen) gets a fresh default as before. No retries,
sleeps or assertion changes.

Proof: the whole file ran 20 times in a row, 20 passed, 0 failed (54 tests each).

## Commands and final output

```
cd web && pnpm install --frozen-lockfile && pnpm test && pnpm typecheck && pnpm build
  Already up to date
  Test Files  152 passed (152)
       Tests  1806 passed (1806)
    Duration  145.55s
  tsc --noEmit            (no output)
  vite v8.4.0 … ✓ 2573 modules transformed … ✓ built in 1.74s   (no warnings)
  real 2m36.6s

for i in 1..20: pnpm exec vitest run src/features/microscope/MicroscopeScreen.test.tsx
  pass=20 fail=0   (Tests 54 passed (54) each)

pnpm --dir e2e exec playwright test --trace off      (run 1)
  Running 107 tests using 1 worker
  10 skipped
  97 passed (14.4m)          real 14m25.6s

pnpm --dir e2e exec playwright test --trace off      (run 2)
  10 skipped
  97 passed (14.1m)          real 14m6.5s
```

The ledger's two remaining browser failures (Recorder ownership refusal before reset,
then retained busy state; stale loss-chart assertion) did not come back. The fixture
cleanup and corrected assertions in 3aa284c hold on this machine. The only server
messages were the expected unreadable-PDF dataset failure that a test provokes on purpose.

## End-to-end tests skipped, and why

Each skips through `test.skip(<environment variable absent>, reason)` inside the test,
so it runs wherever the variable says the prerequisite is present. None of these
prerequisites exist here.

| Test | Gate | Reason given |
| --- | --- | --- |
| chat-tuning.spec.ts:4 fixed local chat training publishes exact readable saved evidence | `MODELLAB_QWEN_E2E=1` | Requires explicitly configured, verified local Qwen training assets and tools |
| checkpoint-retention-preview.spec.ts:33 protects verified saves from two tabs… | `MODELLAB_E2E_RETENTION=1` | Requires the disposable managed browser lab |
| dataset-spark.spec.ts:63 opens the real Spark split… | `MODELLAB_E2E_SPARK=1` | Requires the installed optional Spark environment and Java 21 |
| dataset-spark.spec.ts:168 keeps Python available when the local Spark runtime is unconfigured | `MODELLAB_E2E_SPARK_UNCONFIGURED=1` | Requires an explicit run without a Java home in the lab environment |
| embedding-development.spec.ts:36 opens the frozen development report and reruns it… | `MODELLAB_DEVELOPMENT_TEST_REPORT` | Needs the separately measured, frozen retrieval report |
| gpt2-acceptance.spec.ts:6 local GPT-2 actions produce exact saved comparison… | `MODELLAB_GPT2_BROWSER_ACCEPTANCE=1` | Requires the reviewed disposable acceptance instance (GPT-2 weights) |
| knowledge-practice.spec.ts:81 runs the exact public practice via the local preview… | `MODELLAB_RAG_PRACTICE_E2E=1` | Needs the exact isolated local MiniLM and Qwen model |
| knowledge-vectors.spec.ts:240 compares real BM25, scratch and MiniLM ranks… | `MODELLAB_MINILM_PYTHON` and `MODELLAB_MINILM_ASSETS` | The verified local MiniLM reader and assets are optional |
| minilm-adaptation.spec.ts:6 trains the pinned MiniLM… | `MODELLAB_MINILM_TEST_INPUT` | Needs the approved offline MiniLM model, Python environment and frozen pair bundle |
| scratch-encoder.spec.ts:384 trains the staged Outpost encoder… | `MODELLAB_E2E_EMBEDDING_STAGE` | Needs a verified lab-owned documentation stage |

## Clean-up

After each run, `ps` showed no modellab server, serve.mjs, Chromium, Playwright, Vite or
Vitest process. No `/tmp/modellab-e2e-*` data folder was left (serve.mjs removes it), and
`git status` was clean apart from committed work.

## Not done or not verified

- The skipped tests were not run (no Qwen, GPT-2, MiniLM, Spark/Java, frozen reports or
  managed retention lab here). They are unverified on this machine.
- The Dockerfile gap above is not fixed and the Docker image was not built.
- Nothing pushed, as instructed.
