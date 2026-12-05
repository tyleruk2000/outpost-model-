# For coding agents

This repository is Model lab, a local teaching app for learning how language models
are trained. Read `README.md`, `CONTRIBUTING.md` and `docs/architecture.md` first.

Work happens on `main`. The first large piece of work, "Deeper look", is finished;
its records are in `docs/superpowers/handoff/2026-11-29-deeper-look/`. The current
ledger is `docs/superpowers/handoff/2026-12-finish/progress.md`, and
`docs/superpowers/handoff/2026-12-05-fresh-clone-gates/` records how the gates were
made to pass from a fresh Linux clone. Designs are in `docs/superpowers/specs/`
and plans in `docs/superpowers/plans/`.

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
- Gates: `cd server && uv run pytest` (5,074 passed and 21 skipped in about 4 minutes
  on the owner's Mac with six workers on 5 December 2026; about 14 minutes on GitHub's
  Linux runner the same day, with two workers); `cd web && pnpm test && pnpm typecheck && pnpm build` (about 1,800 tests);
  `pnpm --dir e2e exec playwright test --trace off` (108 tests: 98 passed and 10
  skipped without optional prerequisites, in about 7 minutes).
  The same three run on GitHub for every push (`.github/workflows/gates.yml`).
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
- Each finished task so far was reviewed by a second agent and fixed before the next
  built on it. Work done without that review should be listed in the ledger as
  unreviewed so it can be reviewed later.
