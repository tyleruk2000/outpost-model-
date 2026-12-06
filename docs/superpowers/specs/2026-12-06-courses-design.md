# Courses: bite-sized lessons on the lab's real machinery

Status: decided and built under the owner's delegation, 6 December 2026. The owner
asked for "something like" the short, interactive AI lessons of a learning site they
found (its lesson screens are behind a sign-in; only its public format was known:
courses of a few sections, bite-sized lessons with one idea at a time, instant
feedback and hints, learning by experimenting, a small project at the end). Asked how
game-like it should be, they chose **progress and checks only**: no points, streaks,
levels, leaderboards or timers. Nothing of that site's names, wording or look is used.

## What the person sees

- **Courses** (`/courses`, in the menu's Start group): three courses, each with its
  sections, lessons done of lessons, a **Continue** link to the step they left and a
  **Review** link when they have answers to look at again.
- **A course** (`/courses/<course>`): its sections and lessons, each lesson with its
  steps done, minutes and what it makes in the lab.
- **A lesson** (`/courses/<course>/<lesson>?step=n`): one step per screen. A step is a
  sentence or two, a picture or a live widget, and usually one exercise. A strip of
  step marks (done, this one, later; a word with each mark) sits above it. Back and
  Next move between steps; Next is always available, so no step is a dead end, and a
  step left undone is listed at the lesson's end. The step is in the address, so reload
  and "continue where you left off" land on it. A lesson's live views use the newest
  run with a saved step and its tokeniser; a lesson that makes a tokeniser of its own
  (`Lesson.tokeniser`) uses that one. Saved progress that cannot be read is reported on
  its course alone, kept, and deleted only from Storage.
- **Review** (`/courses/<course>/review`): the exercises answered wrong at least once
  and not yet answered right in review, one at a time, with the same feedback.
- **The start screen** offers **Take the guided course** (first course) as its only
  primary action; the strip at the top of every screen follows the first course (lesson
  n of N, Continue) instead of a separate six-step path, and the six things you make
  on the way are listed under the lesson that makes them.

## Why this shape

- **One step per screen at 390 px** keeps each idea small; the step in the address
  keeps the browser's Back and reload honest.
- **Feedback says why for the answer given**, not just right or wrong: every option of
  an authored exercise carries its own explanation, so a wrong choice teaches the
  specific confusion. A hint is one button away; retry is always allowed; nothing is
  scored.
- **Computed answers are computed**: "how many tokens", "what is ln V for your
  tokeniser", "where does validation loss first drop below ln V" are asked of the
  lab's own code at run time (the person's tokeniser, run and searches), so they never
  go stale. Authored numbers that come from code (24 updates in the short experiment,
  temperature 0 is greedy) are listed as facts in the course manifest and a server test
  compares each with the constant in the code.
- **Do-it steps are checked by the server**, against what the lab holds (a tokeniser of
  the asked size, a finished run, a fine-tune), by named checks in
  `server/modellab/courses/checks.py`. The client never decides that a do-it is done.
- **Progress lives on the server** in the lab's data folder (`courses/<course>.json`,
  written whole to a temporary name and renamed), so it follows the person between
  browsers on the home network; Storage lists and deletes it per course with the
  shared preview-then-confirm deletion ("course progress"), and Delete lab data
  removes the folder.
- **Content is data**: each course is a typed TypeScript file under
  `web/src/content/courses/`. A web test validates it (glossary terms exist, links go
  to real routes, widgets exist, every option has its explanation, step limits) and
  generates `server/modellab/courses/manifest.json`, which the server uses to accept
  only real course, lesson and step ids and which a server test checks against the
  registered checks and the code facts.

## Exercise kinds

`choose` (one), `several`, `order`, `fill` (number with a stated tolerance, word with
accepted spellings, or computed by the lab), `predict` (commit, then the lab runs the
real thing and shows it) and `doit` (a task in the lab, checked by the server). Keys:
Tab between options, Enter or Space to choose, Enter in a blank to check; after
checking, focus moves before paint to the feedback, and from the feedback Next is the
following stop.

## Not built

Points, streaks, levels, timers, leaderboards (owner's choice). Lessons that need
Ollama say so with the lab's local-only notice and offer the recorded run or the fixed
script, so no course is a dead end.
