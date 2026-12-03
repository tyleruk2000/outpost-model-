# First actions independent review

Verified all twenty candidate paths and strict application of patch
`d8a3fb02e818223ed5ffaeccd031720d407e52d988b93fe7ba0d1cd25828cb85`.
The adjacent manifest preserves exact source hashes; README has separate root
wording updates describing the new first actions.

Root read every changed production component. Missing Run/Experiment recovery
is restricted to the named 404 response; transient failures keep retry. The
invalid Work ID remains excluded from API reads. Coding's editor jump preserves
its local source and does not execute or download. Embeddings moves the existing
explicit authored-corpus action without changing its handler. Tiny keeps source
choice and private consent, saves before focusing the result, and scrolls only
a newly created run into view. Existing chosen runs retain their reading position.
The initial receipt still exposes recorded starting weights with no fabricated
example or activation.

Independent integrated gates:

- 1,674 interface tests passed across 145 files in 24.34 seconds.
- TypeScript passed. The actual browser runner also built the app successfully.
- Seven real Chromium cases passed in 32.8 seconds: exact missing-ID recovery,
  runner-unavailable editing, task failures, first actions and Tiny initial,
  captured, checkpoint-only and resumed states.
- Three existing corpus Chromium cases passed in 7.7 seconds, covering the
  actual authored lookup, source/import/changed-save handling and unavailable
  optional reader setup. These used disposable local data.
- Documentation passed 21 checks in 2.61 seconds before this evidence note.

No blocking finding. Root also inspected the narrow Tiny first-action capture.
The normal app entry points, both themes, desktop and narrow keyboard behaviour
were exercised. The full server source and tests remain byte-for-byte unchanged
from `4ae98d2`, whose full server gate passed 3,729 tests with 21 optional skips;
this interface-only increment does not require repeating that eight-minute run.

The broader page/state audit remains open. See the
[first-action handoff](../2026-12-02-backlog-sf813-first-actions.md) for exact
observations, the separate 78 Guide returns and remaining states. These are
agent observations, not a claim that a new human learner understood everything.
