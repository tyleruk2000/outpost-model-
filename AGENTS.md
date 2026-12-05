# For coding agents

This repository is Model lab, a local teaching app for learning how language models
are trained. Read `README.md`, `CONTRIBUTING.md` and `docs/architecture.md` first.

Work happens on `main`. The first large piece of work, "Deeper look", is finished;
its records are in `docs/superpowers/handoff/2026-11-29-deeper-look/`. The newest
ledger is `docs/superpowers/handoff/2026-12-03-backlog-continuation/progress.md`,
and `docs/superpowers/handoff/2026-12-05-fresh-clone-gates/` records how the gates
were made to pass from a fresh Linux clone. Designs are in `docs/superpowers/specs/`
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
For Deeper look, resume from the tracked `progress.md` in the handoff above.
It records which tasks are already implemented and which still need review.
Skill instructions and helper scripts do not grant permission to publish work,
change branches or contact external services. For offline work, use local tools.
The optional Superpowers visual companion supports `SUPERPOWERS_DISABLE_TELEMETRY=1`.
The pinned versions and licences are recorded in [.agents/skills/UPSTREAM.md](.agents/skills/UPSTREAM.md).

## Rules that are easy to miss

- Work on `main` in small commits. Do not open a pull request unless the owner asks.
- Commit with explicit paths, in small steps, with tests green.
- Gates: `cd server && uv run pytest` (about 4,900 tests; about 8 minutes on the
  owner's Mac, about 16 on a small Linux machine);
  `cd web && pnpm test && pnpm typecheck && pnpm build` (about 1,800 tests);
  `pnpm --dir e2e exec playwright test --trace off` (about 107 tests, 14 minutes).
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

## Tasks that can be picked up as they are

These have a full brief and do not depend on unfinished work:

- Task 22, web half: finish `web/src/components/ReproduceThis.tsx` (half-written, in
  the commit titled "WIP"), with tests. The server half is in
  `server/modellab/snippets/`. Neither half has been reviewed.
- Task 23: examples and attention in plain NumPy.
- Task 24: build-it-yourself exercises.
- Task 25: the Map page, Settings and the stack guide.
- Task 26: storage and an archive location.
- Task 34, web half: the Downloads and tasks page. The server API is described in
  `task-34-report.md` (the API section, as amended at the end of the file).

## Tasks that need more care or a decision first

- Task 36 (more data sources: file readers for untrusted files, a site crawl, reading
  Outpost's library): security-sensitive; follow its brief closely.
- Task 21 (datasets screens): depends on Task 36's server work and the Downloads page.
- Task 30 (network mode) and Task 31 (Docker): security-sensitive.
- Task 35 (storage locations and where the time goes): depends on Task 26.
- Task 28 (documentation, Guides, learning path, end-to-end tests): last.
- Ticket `lab-5rj.5` (Outpost's chat through the lab) and the other later projects:
  each needs a short design agreed with the owner before any building.
