# Beginner learning implementation plan

> For agentic workers: use executing-plans in this session; a fresh reviewer checks the resulting changes.

**Goal:** Make the existing playground understandable without prior knowledge and connect its observations to real applications.
**Architecture:** Shared typed page orientation, a local learning page, recorded-data explanations and contextual help at controls. Retain all existing computation and workflows.
**Tech Stack:** React, TypeScript, existing CSS tokens, Vitest, Playwright.
**Spec:** docs/superpowers/specs/2026-11-29-beginner-learning-design.md

## Global constraints
Use the working branch and preserve the earlier macOS filename fixes. Only outpost-model changes. Evidence-backed teaching text, British spelling, no new dependencies. Record Beads before implementation.

## Review focus
Unknown or imported dataset provenance must not become a fictional build story. Guidance must work on direct links and empty/error states. Experiment instructions must name real controls. Mobile text and links must wrap. Loss readings must not imply factual understanding or universal evaluation quality.

## Tasks
1. Review all main and utility screens and record findings under lab-hny.28, using lab-hny.37 for the learning path rather than duplicating it.
2. Add typed LearningGuide content and explicit Page guide props on the six main pages and utilities; add the /learn route and navigation. Verify route navigation and existing page states with the web suite.
3. Add DatasetStory from recorded sources, cleaning metadata and split counts; show definitions beside the split. Test sample, mixed, imported, legacy, building and failed cases before implementation.
4. Improve tokeniser controls, Train settings and run charts; add plain descriptions for Explore panels and a practical learning guide. Verify examples against actual code and routes.
5. Run web tests, typecheck/build, server gates and browser flows; obtain a fresh independent review, fix findings, update Beads, ledger and docs. Keep the app running with the rebuilt frontend.

## Progress
Review recorded; implementation follows the owner’s explicit go-ahead. No further design approval is needed for this agreed scope. Prose-only changes need no snapshot tests. Native execution keeps the current live workspace and prior authorised changes intact.
