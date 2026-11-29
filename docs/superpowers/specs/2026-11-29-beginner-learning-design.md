# Beginner learning review and improvements

Approved through the owner’s 2026-11-29 request to assume no prior knowledge, review the entire app, file Beads, implement the findings and update documentation.

## Intent
Teach the purpose, inputs, transformations, outputs and interpretation of each screen. Explain unfamiliar words before using them. Connect experiments to building real applications, distinguishing scratch training, inference, retrieval, MCP and model serving. Avoid promising complete coverage of AI or claiming that a tiny text model can answer questions reliably.

## Approach
Add concise, always-visible orientation before controls; keep deeper explanations and source code available. Add a linked learning path with lessons, experiments, self-check questions and real-world implementation guidance. Use recorded dataset metadata for the story of a build, never infer missing provenance. Explain training versus validation alongside the actual totals. Explain Train versus Runs on both screens. Keep established navigation labels and workflows; make no changes to Outpost.

A tooltip-only glossary was rejected because learners need the purpose before knowing which word to ask about. Replacing the app with a linear wizard would hide the playground and disrupt existing users; linked guidance retains free exploration.

## Constraints and verification
British spelling; existing design tokens; keyboard access; useful at 390px; no new frontend dependencies. No automatic external calls. Existing server failures are baseline limitations, not permission to claim a green suite. Tests cover conditional provenance and navigation, not prose snapshots. Browser-check the six main pages, a real dataset detail, learning lessons and utilities in desktop/mobile layouts. Keep related broader Beads open where their full scope remains unfinished.
