# Captured update and tokeniser comparison release checks

The final source snapshot combines the independently reviewed training debugger
(task lab-g3c.7), saved-catalogue tokeniser comparison (task lab-g3c.8 A) and the
reviewed pure numerical projection core (preparatory part of lab-g3c.9). It
excludes the unfinished frequency-counting and projection provider/service/UI
integrations. Their Beads remain open. No owner data or Outpost changes were
part of these checks.

## Frozen source and full checks

Snapshot: `/private/tmp/modellab-debugger-comparison-release-u6alwc37`, from
base `4c5b5a550614001c159d383ae3ebeb0a3f9e1f1b`, with an explicit 70-path
implementation/documentation manifest. This gate record is the additional
71st path. Source hashes were checked before freezing and again before commit.
The five reviewed projection-core paths were separately committed as `2779cf8`
without changing their tested bytes.

| Check | Final result |
| --- | --- |
| Full server | 3,031 passed, 9 skipped in 349.14 s |
| Full web | 1,300 passed across 105 files |
| Typecheck and production build | Passed |
| Full normal Chromium | 46 passed, 3 optional-runtime skips in 2.6 minutes |
| Final documentation/guide checks | 23 passed |

Server execution used the frozen checkout explicitly on PYTHONPATH and the
installed environment. Browser fixtures were disposable and local. The normal
browser run includes the authored private captured-step path, both tokeniser
comparison fixtures and existing tokeniser origin/lesson flows. Browser and
server processes exited normally. Local logs:

- `/private/tmp/modellab-debugger-comparison-server.log`
- `/private/tmp/modellab-debugger-comparison-web.log`
- `/private/tmp/modellab-debugger-comparison-browser.log`

## Independent corrections and actual evidence

Debugger integration correction 1/5 addressed both P2 findings: delayed claim
errors now use safe public diagnostics, and capture inventory limits precede a
named-volume shard scan. The independent reviewer verified all 29 final hashes
and reran the three regressions. The ordinary reader's inherited config/status
metadata limit remains explicitly tracked in detailed follow-up lab-fg3.
Numerical core, native batch parity, CPU training overlap and immutable replay
proof are in microscope-debugger-report/review and the prior core reports.

Comparison correction 1/5 addressed all six findings, including mixed complete
and partial Unicode pieces, excerpt-boundary behaviour, precise fitted-byte
revision semantics, narrow keyboard evidence, duplicate-key refusal and the
manual guard/port wording. TokenStrip's corresponding shared announcement and
dependent tests were included. Refreshed README images are actual final browser
outputs. Full details are tokeniser-compare-report/review.

Projection core correction 1/5 fixed cosine endpoint ties before sorting and
truncation. All 25 focused numerical cases and the full server suite pass. The
independent SVD/native-row receipt remains valid. The math module alone does
not supply the still-unfinished 2D/3D product view.

## Run the guides by hand

Both documents were executed verbatim again against this final combined source.
Each used its own private sample practice lab, which was stopped and removed.

- `docs/inspect-training-update.md`: authored run `70b4c667b1d7`, saved step 0
  to isolated update 1, B4 by T64. Both programs exited 0. The second opened the
  32,879-byte JSON recording after the server was stopped. Document SHA-256
  `db612d8ca44c23e5c73e70d522ed8224b9805c18dcfb2a3632e23cea2bb11efd`.
  Receipt `/private/tmp/modellab-debugger-final-manual-proof.json` contains all
  source hashes; same-prefix client logs preserve the actual output.
- `docs/compare-tokenisers.md`: authored run `c2584c173330`. Actual BPE fitting
  and three submitted inputs passed, including Unicode and empty input; saved
  fitted-byte pins were reused. Document SHA-256
  `5d0d1963ca94ffc27e4274254a54f88dc6576f74ae92fdbbf2b1e25366b738e0`.
  Receipt `/private/tmp/modellab-tokeniser-compare-final-manual-proof.json`
  retains source hashes and the 8,769-byte observation file.

The debugger's weight frame has actual 1440 and 390 px images in both themes;
its nine stages, keyboard replay and unchanged record were checked by the
browser test. Comparison evidence includes both narrow cards and the mixed-byte
case. These checks are Chromium evidence, not real-phone or accelerator parity
claims. Model capture is an explicitly bounded CPU experiment.
