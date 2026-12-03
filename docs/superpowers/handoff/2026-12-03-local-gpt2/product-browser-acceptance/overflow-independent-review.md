# Narrow GPT-2 fingerprint overflow review

Accepted the one-line component correction and proof-only diagnostic change. No actionable findings.

The actual failed 390px screenshot visibly shows the original dictionary's unbroken 64-character fingerprint extending beyond the viewport. Wrapping precisely asset.tokeniser_revision in code applies the existing scoped `.gpt2-fine-tuning code { overflow-wrap: anywhere; }` rule. It preserves the full exact fingerprint and accessible text, changes no state/actions/consent/API behaviour, and introduces no new stylesheet rule. No backend change.

The spec writes a full-page screenshot and explicit overflow JSON to Playwright outputPath before the document-width assertion, retaining diagnostics even with the list reporter. The assertion still waits for document.scrollWidth <= viewport width. Diagnostic records report overflowing element geometry/style and bounded text; these are private disposable-fixture artifacts. The normal success screenshot remains after the assertion, so failed diagnostics cannot masquerade as passed layout evidence.

Independent existing component verification: 2 test files, 28 tests passed in1.37s. Initial pnpm test --run syntax was rejected before tests; corrected to pnpm exec vitest run. No reviewer browser/server/model job. Actual post-fix 390/1440 and light/dark browser proof remains root-owned and necessary; component tests are not layout proof.

Reviewed SHA256: Gpt2FineTuning.tsx 0429a399e052f8416324654d5c2da159efafd9e2f23e4e75a68fd89eb5ed7adc; e2e/gpt2-acceptance.spec.ts 787139d9c246a7d1f8d4f88e7703d916797b9d98ab136a5411affbf601a1f81d.
