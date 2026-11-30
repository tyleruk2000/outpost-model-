# SDD ledger — plan: docs/superpowers/plans/2026-11-30-code-context.md

30 November: owner requested application context, diagrams in unused panel space,
coloured collapsible code and a richer palette throughout the app.

Ruling: proceed under the owner's explicit request and prior delegation of design
choices; no further design approval question. Use accurate per-excerpt contexts,
native disclosure and theme tokens. Risk of a wrong presentation choice is a
reversible UI revision.

Ruling: this independent frontend task may run alongside the n-gram server fix and
recorder read-only review. Ownership excludes their files; root freezes all writers
before shared gates. User explicitly authorised parallel agents.

Task 1: pending implementation; Task 2 follows review of Task 1.

Task1 dispatched to code_context_ui (astra/high), Bead lab-iah. Narrow ownership extended to Guides.tsx whole-file reader so source links receive the same safe colouring while preserving line navigation. No global palette edits until Task2.

Task1 frozen, independent review_code_context (astra/high) underway.92focusedweb/58source tests+typecheck. Root isolatedbuiltbrowser checkpassed at1440/390 light/dark: Enter/Space disclosure, exactmanualcopy andalignedgutters, no pageoverflow/errors. Evidence /private/tmp/modellab-code-context-browser-Zui9Lv. Root approved true source-line mapping andnarrowStageCodefix; lab-iah.1 tracks marker offbyone. Task2 brief prepared.

Task1 independentreview requests oneP2: keyedsource disclosure loseskeyboardfocus aswalkthrough stepschange. Othercontext/sourcefidelity/safetychecks approved; exactfilemaps and21markersverified. Fixround1/5 assignedoriginalcode_context_ui; prefix /private/tmp/modellab-code-context-pre-fix1. Preservefocus throughnewexcerptloading aswell aslineselection, retainnativeEnter/Space. Task2palettewaitsreviewedfix.

Task1 fixround1/5 approved(P2focusclosed). Frozenfullgate0b8f85u7:2250server/5skipspassed;1018webpass2fail(Sourcesglobal-listselector, Runssingletextnode assertion). Originalauthorfixround2/5: scopedsemantic assertions, sourcefidelitypreserved. No serverrerunneededunlessproductchangesbeyondtests. Prefix /private/tmp/modellab-code-context-pre-fix2.

Task 1: integration fix round 2/5 approved. Task 2 palette review found a minor route-fallback mismatch with the brief; original author corrected it in a narrow follow-up with four reproduced invalid-route cases, 50 focused tests and typecheck. Scoped re-review pending.

Task 2 palette and route follow-up approved. Root reviewed the recorder navigation test-only adjustment: path/label/utility and saved routes remain checked, new optional colour metadata is allowed. Full web1036/typecheck/build passed. Eight browser profiles passed basic disclosure/copy/colour/MCP flow. A separate real Walkthrough check found a hidden selected line after delayed excerpt load; original Task1 author investigating before release. Minor deferred: narrow dataset-table names/private badge need readable minimum columns (new Bead).

Task 1: fix round 3/5 approved (native disclosure race addressed, zero open). Author verified eight actual Chromium profiles and deterministic same-turn regression. Root final combined web gate passed 1,037 tests, typecheck and build (/private/tmp/modellab-handoff-gates-5k3bukv0); final browser journeys underway. Task 2 table follow-up is six scoped CSS lines, reviewed by root: readable12rem catalogue name column and nonwrapping Private badge inside existing local scroll area; browser result pending.

Integrated verification complete; see integration-check.md. The full gates passed: 2,347 server tests, 1,037 web tests, typecheck, build, 19 browser journeys and eight theme/viewport/MCP/keyboard profiles. Final catalogue CSS verified separately after rebuild: four profiles, maximum 48.5 px sample row height, readable names/badges and keyboard table scrolling without page overflow. All Task 1 and Task 2 findings addressed.

Released locally as a98a652 with MCP importer c851c56 and n-gram service d616a08. Owner preview PID 54556, frozen source /private/tmp/modellab-owner-preview/a98a6522a64f. Loopback smoke at1440/390 verified the address control and context diagram with no runtime errors/page overflow. Home-network address returned HTTP200. Data, token and shared roots preserved. Evidence /private/tmp/modellab-owner-app/new-ui-smoke.json.
