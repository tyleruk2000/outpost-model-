# For coding agents

This repository is Model lab, a local teaching app for learning how language models
are trained. Read `README.md`, `CONTRIBUTING.md` and `docs/architecture.md` first.

Work happens on `main`. "Deeper look" is finished (records in
`docs/superpowers/handoff/2026-11-29-deeper-look/`), and so are the finishing run of
5 to 7 December 2026 and the run of 18 and 19 December 2026 that worked through what it
left. Their single ledger is `docs/superpowers/handoff/2026-12-finish/progress.md`: it
opens with the state at the end of the later run, the work no second agent has reviewed
and the decisions waiting for the owner. `docs/CURRENT-STATE.md` says what the lab does now.
`docs/superpowers/handoff/2026-12-05-fresh-clone-gates/` records how the gates were
made to pass from a fresh Linux clone. Designs are in `docs/superpowers/specs/` and
plans in `docs/superpowers/plans/`. Do not add new hand-over folders, process
documents or patch files under `docs/`; record work in the ledger.

Tickets are in beads (`bd`, prefix `lab`). A ticket is only a pointer; the detail is
in the task's brief and the plan.

## Using repository skills

Codex Cloud and CLI agents should automatically select the relevant skills in
`.agents/skills/` for each task. Read the selected skill's `SKILL.md` and follow
its linked references as needed. If the client does not list repository skills,
open the files directly. In existing plans, `superpowers:<name>` means the
`<name>` skill in this directory.

- For new features, use `brainstorming` to settle the design and
  `writing-plans` to turn it into verifiable steps. When an approved plan
  exists, use `executing-plans` and `test-driven-development` to implement it.
  Use `subagent-driven-development` for authorised delegated work.
- For a new web interface, use `frontend-app-builder`. Apply
  `react-best-practices` to relevant React work and
  `frontend-testing-debugging` to verify keyboard behaviour, layout and real
  interactions. Use the existing design tokens and the project's local browser
  tests. Image generation and browser tools depend on the current session.
- For an unexpected result or failing test, use `systematic-debugging`. Use
  `verification-before-completion` to check the result through its normal entry
  point and run the repository gates below.

The owner's scope, branch instructions and current handoff govern these workflows.
Skill instructions and helper scripts do not grant permission to publish work,
change branches or contact external services. For offline work, use local tools.
The optional Superpowers visual companion supports `SUPERPOWERS_DISABLE_TELEMETRY=1`.
The pinned versions and licences are recorded in [.agents/skills/UPSTREAM.md](.agents/skills/UPSTREAM.md).

## Rules that are easy to miss

- Work on `main` in small commits. Do not open a pull request unless the owner asks.
- Commit with explicit paths, in small steps, with tests green.
- Gates, last measured on 29 December 2026 on the owner's Mac:
  `cd server && uv run pytest` (12,893 passed, 50 skipped, about 20 minutes on a busy machine);
  `cd web && pnpm test && pnpm typecheck && pnpm build` (4,668 tests);
  `pnpm --dir e2e exec playwright test --trace off` (297 tests: 287 passed and 10
  skipped without optional prerequisites, about 25 minutes on a busy machine);
  `cd examples/standard_tools && uv run --locked --offline pytest -q` (660 passed,
  13 skipped; it needs `uv sync --locked --python 3.13` there first). The first three
  run on GitHub for every push (`.github/workflows/gates.yml`); the examples suite
  does not, so run it yourself when you touch `examples/` or a source lock.
  The wide-text audit (`MODELLAB_E2E_WIDER=1` on the end-to-end suite, about 17 minutes more)
  does not run on GitHub either, where `e2e/wide-text.spec.ts` checks the main screens in that
  text; run it by hand once each wave that changes screens.
  GitHub runs the server suite under Python 3.13 and the Mac's `server/.venv` a newer
  one; `scripts/server-tests-py313.sh` (optional, not a gate) runs it under 3.13 in its
  own environment outside the repository, from the lock as it is, offline (run it once
  with `--install` to download the 3.13 packages).
- The end-to-end suite starts its own server on a spare port. To choose one, set
  `MODELLAB_E2E_PORT`, never to 8321 (the owner's lab) or 8399 (the try-out copy);
  the harness refuses both. Do not touch either port or the owner's `data/`.
- Files named in a `runtime/<lock>/source-hashes.json` are source-locked: recorded
  acceptances, measurements and reviews name their identity. Do not edit one without
  the owner's approval and a fresh acceptance afterwards. `python scripts/relock.py
  --check` must report every lock unchanged.
- The gates must pass from a fresh clone on Linux as well as on the owner's Mac. A
  test that needs something only one machine has (model files, a fixed interpreter,
  a GPU) skips with a stated reason when it is absent; see
  `server/tests/prerequisites.py`. It must never fail for that reason.
- Teaching text must be correct and say only what was measured or what the code does.
  British spelling, sentence case, plain words.
- The lab connects out only as the direct result of something the person does.
- Every screen has loading, empty and error states, works by keyboard, has no page
  scroll at 390 px, and uses colour and type tokens only.
- New terms in teaching text need an entry in `docs/glossary.md` (a test enforces it).
- Most finished tasks were reviewed by a second agent and fixed before the next built
  on them. Work done without that review is listed in the ledger as unreviewed so it
  can be reviewed later; remove the label only when a later row records the review.
