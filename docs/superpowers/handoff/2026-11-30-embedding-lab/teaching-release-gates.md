# Teaching release verification, 1 December 2026

Frozen candidate based on d1d2499, with the explicit overlay manifest at
`/private/tmp/modellab-teaching-release.json`. It contains reviewed dataset
help, vocabulary visuals, memory estimates/disk-backed inputs, manual Chat
CLI and optional MLflow lesson, plus Guides/README integration. It excludes
the in-progress microscope foundation and general initial-checkpoint work.

- Full server run: 2795 passed, 9 skipped, one test failed because its exact
  settings-field inventory omitted the newly supported token_read_mode.
  The test-only correction adds that field and asserts automatic default and
  both accepted choices. Its original failure was reproduced on the frozen
  source. The corrected test and related suites passed 37 checks; root also
  repeated the exact failing test successfully. No production change followed
  the full run. Log: `/private/tmp/modellab-teaching-release-server.log`.
- Full web: 1226 passed across 98 files; TypeScript and production build passed.
- Normal Chromium journeys: 35 passed, 3 optional integration skips.
  Two test files now select Dataset split with an exact accessible label so
  the new help button is not mistaken for the select.
- Independent private browser review: 28 checks passed across 1440 and390px
  in light/dark, with no browser console errors or horizontal overflow.
  Guides, diagrams, source/clipboard links, memory formula and dataset/vocab
  interactions checked. All private test servers stopped cleanly.
- Optional pinned MLflow: 11 real unittest cases passed; separate from core.
- Documentation: 21 tests passed, including links/glossary/screenshot bounds.

The final README uses actual authored-fixture screenshots. Dataset screenshot
was replaced with the fuller reviewed capture; memory detail has a direct
screenshot link. The subsequent normal browser run rebuilt those assets.
Temporary absolute paths are local evidence, not portable project dependencies.
No live Outpost changes or model downloads occurred.
