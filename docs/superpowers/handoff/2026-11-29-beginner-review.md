# Beginner review, 2026-11-29

Scope: every core screen, main detail views and shared utilities; the owner explicitly requested assuming no prior knowledge and connecting the playground to building real applications.

Findings are recorded as children of lab-hny.28. Existing lab-hny.37 covers the learning path, and lab-hny.40 covers the larger all-documents Guides browser. This work does not close Task 28’s whole-branch/end-to-end remit or the Guides browser merely by adding explanations.

Reviewed: Datasets list/builder/detail/source/statistics/pipeline/export; Tokenisers list/form/encoding/vocabulary; Train settings/experiments; Runs list/detail/loss/rate/gradient/samples/checkpoints; Explore’s eleven panels; Chat; Map; Downloads; Storage; Settings; Resources. Common failure: implementation details precede intent and vocabulary. Related failure: operational status and statistical claims are presented without explaining what the evidence can and cannot show.

Implementation and verification results will be appended here. Outpost integration remains separate and unimplemented. MCP was enabled with explicit permission and its tool discovery verified.

Ruling: the current owner explicitly asked for visual beginner examples. The separate toy neuron computes from editable inputs and is labelled as a teaching calculation, never as checkpoint evidence. Actual experiment values remain sourced from the model and recorded data. Historical “no illustrative data” is preserved for experiment charts; conceptual arithmetic is clearly separated.

Beads restored from the tracked JSONL after the remote was found to contain no Dolt data. `bd init --from-jsonl --skip-agents --skip-hooks` automatically created bc62a87 (Beads setup), with no application code in that commit. No reset of existing issue history was performed.

Browser plugin is not available in this session. Using the repository’s pinned Playwright/Chromium workflow for desktop/mobile verification; dependencies installed from the existing lockfile.

## Beginner foundations and reset verification

The six core pages and utility pages now explain purpose, first action, expected
results and real-project context. Dataset provenance distinguishes recorded facts
from absent metadata; training and validation are explained beside their counts.
Tokenisers show text → pieces → IDs. Train is configuration; Runs is recorded
training and its measurements. Explore introduces each panel before its details.
Chat starts in plain-text mode, with token inspection and advanced explanations
available on request. Its default is 500 new tokens, the existing server maximum;
stopping and continuation are explained. This is a local generation guard, not a
claim that language models generally require a 500-token limit.

The Learning path has twelve lessons, box diagrams, links into the lab and an
editable, explicitly illustrative neuron calculation. New vocabulary is in the
glossary. Data reset has a preview, expiring confirmation and explicit phrase;
its scope and protections are in `reset-data-report.md` and `docs/data-reset.md`.

Independent reviewers approved the beginner changes (including the final simpler
Chat delta) and reset implementation. Web gates: 833 tests passed across 75 files;
typecheck and production build passed. Browser verification covered 60 route,
viewport, theme and interaction checks. The final repository end-to-end run passed
all eight tests in 19.9 seconds, including keyboard lessons in both themes, sample
to chat, run reload, attention hover stability and confirmed reset. The hover test
now waits for the independently loaded embeddings above the grid before measuring;
diagnostics showed that loading moved the page, while hover left it stable. Its
original position assertion remains unchanged.

The owner authorised clearing the live local lab. The original server was stopped,
the new reset workflow previewed and cleared its known collections, and datasets,
tokenisers and runs each returned an empty list. The reset server was stopped.
Outpost was not changed. Temporary end-to-end servers also shut down normally.

The full server run after reset additions had 1581 passes, 33 failures and four
skips. The same 33 failures existed before these changes; see
`2026-11-29-deeper-look/macos-baseline-failures.md` and ticket lab-hny.43. This is
not a clean whole-branch gate yet. Platform fixes and a fresh serial run are pending.
Full Task 28 and the all-documents Guides browser remain open.

Final combined gates after the independently reviewed Mac and Task 22 fixes:
**1,655 server tests passed, four existing skips, 119.96 seconds** in a private
temporary directory with no other test suite running; **839 web tests passed**
(75 files, 8.48 seconds), typecheck and production build passed; **eight Chromium
tests passed in 20.1 seconds**. The temporary server shut down normally. The
previous Mac baseline failures are resolved without weakening their assertions.
