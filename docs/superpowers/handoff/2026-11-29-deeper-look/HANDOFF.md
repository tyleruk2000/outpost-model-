> Closeout, 2 December 2026: all Deeper look tickets are closed. The owner's
> later instruction to use compatible libraries across the app resolves the old
> dependency allowlist decision; the installed and bundled notices were rechecked.
> Model lab remains MIT. See [the closeout evidence](../2026-12-02-backlog-reconciliation.md#1-deeper-look-closeout).
> The pending decision mentioned below is historical. New educational and later
> projects continue in their own Beads; this does not declare those complete.

> Continuation, 30 November 2026: the owner subsequently authorised merging to
> `main` and the connected learning programme. Its current ledger is
> [connected learning journey](../../plans/2026-11-30-connected-learning-journey.md).
> The expanded tokeniser source lesson is reviewed and released at `cc57011`;
> guided Chat and the connected training experiment are also reviewed.
> Corpus preparation and scratch encoder training, inspection and evaluation
> are reviewed and live at `8cd5912`. The isolated real MiniLM reader is reviewed
> at `5a21207`; adaptation and product integration remain unfinished. The current
> embedding ledger also records the expanded all-playground manual-running
> requirement and optional Spark/Delta Lake/MLflow work. Remaining embeddings/RAG
> and comparison/tuning still follow. Do not repeat the completed work below. The local
> and home-network app is running with the owner's existing data.

> Current status, 30 November 2026: implementation and independent technical
> review are complete through `71e82b7`. The owner library licence decision
> `lab-hny.28.25` and its affected parents remain open. Read
> `final-review-verdict.md`, `task-28-report.md` and the end of `progress.md`
> before resuming. The original paused handoff below is retained as history.

# Hand-over: Deeper look, paused 2026-11-29

The build was paused because the account's weekly usage limit was reached (it resets
on 5 December, 04:00 UTC). Everything is on branch `claude/friendly-edison-ja2seg`.
No pull request is open; do not open one unless the owner asks.

## Where things are

- Design: `docs/superpowers/specs/2026-11-28-deeper-look-design.md`
- Plan (37 tasks): `docs/superpowers/plans/2026-11-28-deeper-look.md`
- Ledger, in order, with every ruling and every deferred minor: `progress.md` in this
  folder. Read it first.
- Per task: `task-N-brief.md` (what to build), `task-N-report.md` (what was built,
  with each fix round appended). Rules given to builders and reviewers:
  `implementer-rules.md`, `reviewer-rules.md`, `rereview-rules.md`,
  `global-constraints.md`, `web-context.md`.
- Tickets: `bd --sandbox list` (prefix `lab`; see the repository's notes on setting
  beads up in a fresh clone).

This folder is a copy of the git-ignored working folder
`.superpowers/sdd/2026-11-28-deeper-look/`, which is lost when the container is
reclaimed. A new session should copy these files back there (the briefs and rules are
read from that path) or work from here.

## Done and reviewed (24 of 37)

Tasks 1–20, 29, 32, 33, 37, and the server half of 34. Each was built, reviewed,
fixed and re-reviewed; its ticket is closed.

## In progress when the build stopped

1. **Task 22, "Reproduce this" snippets.** The server part is committed
   (`9a61da3`: `server/modellab/snippets/`, tests). The web part was half-written and
   is in the commit titled "WIP (unfinished, unreviewed)": `ReproduceThis.tsx`,
   `ReproduceBody.tsx`, their CSS, one-line additions to the Explore and Runs panels,
   and edits to `web/src/api/types.ts` and the explain text. It has NOT been
   type-checked, tested or reviewed, and there are no tests for the component yet.
   Nothing of Task 22 has been reviewed, including the server commit.
2. **Task 34, web half (the Downloads and tasks page).** Just started; nothing
   committed. Its API is in `task-34-report.md` (the API section, as amended at the
   end of the file by each fix round).
3. **Task 36, server half (books, site crawl, Outpost's library, private datasets,
   Parquet export).** Just started; nothing committed.

The last server follow-up of Task 34 (`2accb9e`) and a few other small follow-ups
were not re-reviewed on their own; the ledger marks each "include in final review".

## Still to do, in this order

Finish 22 (web part, then review) · 34 web · 36 server · 21 (datasets screens,
including the Hugging Face tab, the Pipeline tab and Task 36's sources) · 23 · 24 ·
25 · 26 · 27 · 35 · 30 · 31 · 28 (documentation, the Guides section, the learning
path page, end-to-end tests), then one whole-branch review, one fix wave working
through the deferred minors in the ledger, and the owner's choice of how to merge.

## How to check the branch

    cd server && uv run pytest            # about 1,170 tests, about 180 s
    cd web && pnpm test && pnpm typecheck && pnpm build
    pnpm --dir e2e exec playwright test --trace off

At the commit before the WIP commit, the server suite passed (1172) and the web
suite passed (647). The WIP commit may break the web typecheck; either finish
Task 22's web part or revert that one commit.

## Not verified anywhere

The start script on a Mac (stock bash), the Apple GPU (`mps`) and NVIDIA paths, GPU
hardware metrics, touch gestures on a real phone, Ollama export, and the lab on
Windows. Ticket `lab-xk9` lists the checks for a real Mac and NVIDIA card.
