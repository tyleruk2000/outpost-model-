# Independent review: saved reply and Run teaching slice

Reviewed 3 December 2026. Base `81d8254afbde2f801ae620f3a6afc8ec832971a8`; frozen patch SHA256 `750d8413261c2e72cf99cae159f963c6e4920390fbc354e32b8537b7d977d5c8`.

## Strengths

- The narrow production change fixes the demonstrated epistemic error: matching written prompts does not establish matching token IDs, retained context or historical generation settings. `CompareRuns.tsx:295–304` provides per-run evidence destinations and explicitly describes passive reading. The full sample reader conditions its recipe sentence on recorded `sample_settings`; the compact `/losses` route actually omits those fields.
- The Guide makes the same distinction and does not promote historical sample differences into a controlled result. The new component regression checks both unsupported claims and the two actual run destinations.
- The native browser audit uses real CPU model observations and separates controlled missing-settings/zero-loss cases from native measurements. The disposable directory guard, restored checkpoint files, response-derived measurement assertions and before/after file hashes support its safety and evidence claims.
- The two Follow expectation updates match current UI wording, retain snapshot source assertions and add the checkpoint source assertion. They do not weaken source identity or change Follow production behaviour.

## Issues

Critical: none found.

Important: none found.

Minor: none requiring a change to this patch.

## Evidence checked

Read the brief, state matrix, report, full frozen diff, relevant comparison/sample-reader source and server metrics routes, plus the disposable browser harness. Independently recomputed the frozen patch hash and all five candidate-file hashes; all match the manifest.

Read the final focused, docs, typecheck, native state and linked-journey logs: 133 focused tests, 23 docs checks, typecheck, and both native browser tests passed. The browser harness builds the candidate production app before starting its disposable server. I did not rerun these suites; this review validates their supplied logs and receipts, not a second independent execution.

Inspected the final native `observations.json`: 11 recorded state names; exactly one page POST, the deliberate Chat send; no console errors or external/page faults; four original checkpoint hashes equal afterwards; 27 actual prompt IDs, four generated pieces, complete CPU measurement, one retained RSS sample. Its times agree with the inspected measurement screenshots (8.831 ms process CPU, 9.072 ms reply work). The export assertion compares the entire measurement object and the import assertion preserves exact reply text.

Visually inspected final desktop light and narrow dark comparison captures, narrow light resource measurement, narrow dark imported measurements, desktop dark original reply, narrow light expired reply, narrow dark controlled list and narrow light missing-weights state. The comparison texts and run links render in both inspected themes/widths. The original-reply and list overview captures intentionally cover only portions of tall content, so DOM assertions/receipt values, rather than those partial screenshots alone, support the off-screen identity and zero-versus-missing claims. Narrow views show wrapping without horizontal page overflow; the test checks width and keyboard activation throughout. This is not a claim of a manual Tab-order or novice-comprehension study.

## Recommendations

Integrate the bounded patch and preserve its controlled/native/prior-evidence labels. Run the joined release gates under the executor's existing plan. Do not describe this increment as a whole-app teaching audit or fresh verification of every historical reply variant.

## Declined to judge

- Whole-app educational quality, every microscope/Knowledge/embedding state and remaining Guide chapters: expressly outside this slice and retained in the wider audit.
- Fresh native verification of private admission, changed revisions, partial/stopped streams and unavailable sensors: the matrix explicitly relies on prior review and focused coverage for these variants.
- First-time learner comprehension and complete manual keyboard traversal: no novice study or manual Tab-order audit is supplied; automated Enter/Home and focus-return assertions support only the narrower interaction claims.
- GPU/platform performance and live-owner data behaviour: this audit deliberately uses disposable CPU fixtures; no new production model execution path is introduced.

## Assessment

**Ready to integrate: Yes**, subject to the executor's joined release gates. No blocking correctness, provenance or bounded-scope regression was found. The production patch corrects an unsupported causal claim, and the supplied native evidence supports the reported observations without claiming invented model quality or measurements.
