# Guided evidence implementation plan

Approved outcome and design: ../specs/2026-12-02-guided-evidence-design.md.
Baseline main/live7707fb6. Previous connected batch is complete; do not repeat it.

1. Root: Tiny beginner story, QKV/attention/MLP diagrams and exact worked tables,
   recorded decoded text, clear progress/actions and retained prediction position.
   Own web/src/features/tiny, server/modellab/tiny/capture.py, tiny tests and guide.
   First add tests for real operand arithmetic, unknown/old capture absence, linked
   query/key/neurons, clamping remaining horizon and replay not causing updates.
2. Reply implementer: actual receipt phase player, stable original reply, accurate
   odds/mass and selected token round-trip. Own chat playback/RecordedExplore,
   additive sampling and portable receipt types/tests as needed. Do not change
   ordinary microscope workspace. Test no execution on playback, late reconstruction,
   old/imported evidence, expiry/access generation and BPE prefix fidelity.
3. Microscope implementer: source/consent-scoped inspection trail, preserved drafts,
   selected-stage meaning/shape table, shared tensor coordinate and linked prompt
   attention/number selection. Own normal microscope source excluding recorded Chat
   wrapper; no Tiny edits. Test exact numeric mapping and clear on source/consent.
4. RAG implementer: guided changed-note flow with ordinary immutable records and
   existing model selectors. Own knowledge/changedNote modules and new route export,
   related Knowledge API/types only if needed, separate guide and fixtures/tests.
   Test baseline -> changed draft -> actual stale read -> published refresh -> actual
   output -> deletion/empty result -> historical reopen; failed refresh preserves old.
5. Root integration: route/navigation/guide catalogue, shared types coordinated,
   independent cross-review, real browser fixtures, source-state fault tests,
   screenshots/README and repository gates. Reuse existing live runtime but tests
   never mutate owner data. Close completed Beads only against reviewed evidence.
6. Explicit-path commits and push to main; backup/verify all owner files; safe
   idle-only snapshot release and live read-only checks. All source/selection and
   chart/table mappings must be honest. Human comprehension remains owner feedback.

Agents first read their own detailed audit and the written design, then add focused
failing regressions before implementation. Parallel ownership is disjoint; root
owns shared builds and browser server. Agents may run focused unit tests/typecheck.
No agent starts a competing full build/browser or commits under another worker.
