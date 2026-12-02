# Whole-app visual teaching implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement task by task. Steps use checkbox syntax.

**Goal:** Explain the actual object, values, calculation, purpose and limits beside existing visuals throughout the app.

**Architecture:** Reuse current API readers and plots. A compact shared VisualReading provides plain-language meaning and selected observation immediately, with source/calculation/limits in an expandable table. Each caller supplies domain-specific actual evidence; no generic claim substitutes for it. Model workspaces and coding runner have separate parallel plans.

**Tech Stack:** Existing React/TypeScript, SVG charts, Vitest, Playwright, existing CSS tokens.

**Spec:** ../specs/2026-12-02-learning-first-design.md

## Global constraints

- Existing design tokens, British spelling, keyboard access and 390 px no page overflow.
- No new model calculation, downloads or external requests from explanation disclosure.
- Actual recorded evidence only; estimates, subsets, rounded numbers and missing observations disclosed.
- Preserve owner data, all original identity/consent/revision/deadline restrictions and offline Outpost.
- Approval already supplied for parallel implementation; root handles shared integration and release.

## Review focus

- Tiny probability tails: use saved omitted mass; do not subtract rounded rows and claim exactness.
- Different measurement populations: training/validation, raw/cleaned text, full tensor/visible window must stay named.
- Ties/empty/zero/nonfinite values: do not invent winners or treat a full-width relative bar as certainty.
- Old data: explain missing evidence, no guessed source provenance or newly fabricated measurements.
- Selection and timing: a new selection changes its reading, never attributes previous values to it.

## Task 1: Shared visual reading

Files: new web/src/components/VisualReading.tsx, .css, .test.tsx.
Interface: VisualReading({what, how, notice?, why, source, limits}), all ReactNode; notice optional when no actual observation exists. Visible what/how/notice; details with why/source/limits. Semantic named region, native details, no side effects and token-based responsive grid.
- [ ] Test visible meaning, meaningful labels, disclosure keyboard and missing-notice behaviour.
- [ ] Implement without networking/state duplication and run component tests.

## Task 2: Sources, counts, map and operational resources

Files: datasets/Stats.tsx and relevant tests; downloads/DownloadDetail.tsx tests; map/layers.ts MapScreen.tsx/tests; operational tables identified by route audit.
- [ ] Test data statistics label cleaned/pre-split population and truthful ties/subsets.
- [ ] Explain word ranks/character bars/length histograms with source, counts and why use them.
- [ ] Test download retained interval measurements against configured limits and missing/zero samples.
- [ ] Replace obsolete planned-store Map copy with actual local snapshot architecture and links.
- [ ] Inspect remaining storage/resources/settings/recorder/download tables; add measured scope/unit/purpose where absent; leave review evidence per route.

## Task 3: Tokeniser, n-gram, Chat and embedding/retrieval visuals

Files: tokenisers/VocabularyOverview.tsx; ngram/InspectCounts.tsx; chat/CandidatesPanel.tsx; embeddings visual components and knowledge/SearchComparison.tsx with route tests.
- [ ] For tokeniser vocabulary link fixed IDs, source-trained vocabulary and model-independent counts; explain each drawn piece and approximation.
- [ ] For n-gram rows name model/source/training split/frozen vocabulary; probabilities use full-vocabulary denominator and observed count versus smoothing.
- [ ] For Chat show actual decision identity; full-width means 100% using max=1; explain settings and exact saved omitted mass, older unavailable evidence, forced or one-choice draws.
- [ ] For embeddings/retrieval distinguish token vectors from question/passage encoders, projection from actual high-dimensional similarity and ranks from probabilities. Label actual selected pair and score population.
- [ ] Add regression tests for existing real fixture data and run focused suites.

## Task 4: Training and run chart readings

Files: runs/RunCharts.tsx/tests and relevant train visual components.
- [ ] Pin selected recorded evaluation; compare only same-step training/validation readings; no nearest-step substitution.
- [ ] Explain loss/gradient/rate/speed chart objects, operations, units, recorded scope and non-inferences with actual selected values.
- [ ] Check initial/empty/older runs and no automatic training on explanation interactions.

## Task 5: Whole-route evidence and integration

- [ ] Finish route inventory for every navigation destination and details; retain any unresolved exact gaps as Beads, not falsely mark all complete.
- [ ] Independent code/teaching review with fixes, then focused browser real fixtures at desktop and narrow widths, keyboard and both themes.
- [ ] Run full web/test/typecheck/build and server gates once stable, then applicable browser journeys; reuse existing native fixtures.
- [ ] Update README screenshots/docs/glossary as required; commit explicit paths, push main, verified backup then idle-safe frozen-snapshot deployment.
