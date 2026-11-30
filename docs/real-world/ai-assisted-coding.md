# AI-assisted coding

AI-assisted coding means using a model to help read, plan, write or check
software. You might paste a small example into a chat or give a coding
assistant limited access to a project and its tests. People sometimes call
building through successive plain-language requests *vibe coding*. The
useful habit is to say what should happen in terms you can check, then
trace what the software actually does.

Start with a small job. If a button's label is hard to understand, describe
the new label, where it appears and how you will find it by keyboard. Read
the change and run the relevant screen test. If that button starts work that
can continue after the page closes, the question is bigger. You need to
check who starts the work, what happens when it stops and what the person
sees when they return. This chapter gives you prompts for both scales.

A prompt is a request. Tools and their permissions determine what the
assistant can do. An assistant can miss a caller, read an old comment as
current behaviour or claim a test covers a case it never exercises. Use
the requirement, the code and the observed result to make the decision.
For an example of how permissions and approval fit into a tool loop, see
[tool use and agents](agents.md).

## Give the assistant a job you can check

Name the purpose, supply the context and put a fence around the work.
One good sentence for each part is enough to begin.

| Part | What to supply | Model lab example |
| --- | --- | --- |
| Purpose | The outcome a person needs | Show the result after someone returns to a dataset that has finished building. |
| Context | The project, revision and known starting point | A named revision of Model lab, the architecture guide and Datasets. |
| Scope | The path, files or cases to examine | The dataset status, live events and reload. |
| Boundaries | What the assistant may read, run or change | Read local source and tests. Leave files, data and tickets untouched. |
| Evidence | What can support a claim | A source location and the test assertion or observed behaviour for that case. |
| Output | What you want back | A short path map, ranked findings and the smallest next check for each uncertainty. |

In Guides, choose **Copy code** under one of the prompts. Replace each
bracketed part with your project, one expected result and the files or
checks you can name. Paste it into a coding assistant that can read your
local copy of the project, or supply the relevant excerpts yourself.
Model lab's Chat screen generates text from a saved checkpoint. [Chat and generation](../chat-and-generation.md)

Give the assistant the smallest material needed. A made-up name, a short
local sample and a redacted error often carry the facts a check needs. Keep
tokens, private datasets and personal logs out of prompts. Check the
assistant's actual workspace and network access before giving it a
directory or asking it to run a command.

```mermaid
flowchart TD
  accTitle: From a coding request to verified evidence
  accDescr: Name the expected behaviour, read the relevant path and check the evidence. A separate authorisation allows a bounded change, which is checked before handoff.
  A[Describe expected behaviour] --> B[Read the relevant path]
  B --> C[Check the evidence]
  C --> D{Is a change authorised}
  D -->|Yes| E[Make one bounded change]
  E --> F[Run the relevant checks]
  D -->|Pending| G[Report findings and open questions]
  F --> H[Record the result and limits]
```

## Choose a prompt

- Follow one user's task across screens and services with the [cross-feature integration audit](#cross-feature-integration-audit).
- Check what will make a future change harder with the [codebase health audit](#codebase-health-audit).
- See whether a person can understand and complete a task with the [product-quality audit](#product-quality-audit).
- For a specific change, [plan it](#make-a-scoped-change-plan), [diagnose a bug](#reproduce-and-diagnose-a-bug), or [make an agreed edit](#make-a-bounded-change).
- For work already drafted, [review the diff](#review-a-diff) or [verify and hand it off](#verify-and-hand-off).

## Cross-feature integration audit

A cross-feature integration audit follows one person's task across parts of
the app that have to agree. A screen might pass its own tests while the
server saves a different state from the one the screen expects. The signs
are often questions you can ask without reading code. “If I cancel here,
will the task disappear there?” “When I reload, will I still see the
failure?” “What happens if the export begins while the build is finishing?”

Use this audit before changing a shared state, bringing in a new background
job, or changing what happens on restart or reset. Narrow the audit to the
affected path and one or two risky timings. A label or spacing change can
usually be reviewed in place. A tour of every feature adds work without
checking the behaviour the small edit actually changes.

### Follow a dataset through Model lab

**Try in this lab.** Use the [local launch example](../../README.md#install-and-first-run)
with a fresh writable folder for `MODELLAB_DATA` and a free `PORT`.
Open the address for that instance and go to
[Datasets](http://127.0.0.1:8321/datasets). Choose **New dataset**, give
it a name, choose **Built-in sample**, then choose **Add source** and
**Make dataset**. Open the named dataset once it is ready. Reload the
detail page and check that the same dataset and split counts appear.

[Downloads and tasks](http://127.0.0.1:8321/downloads) lists longer work.
The built-in sample can finish within the creation request, so it may
never appear as active work. To check cancellation and retry, use a test
that holds a build open.

```mermaid
flowchart TD
  accTitle: A dataset through the app
  accDescr: The API can return a finished small build or start background work. The task board lists active work. The saved dataset lasts beyond the task and is read after reload. Export checks readiness and reset checks idle work and deletion scope.
  A[Datasets form] --> B[Create dataset API]
  B --> C{Does work continue}
  C -->|Yes| D[Background build]
  C -->|Ready in request| E[Saved dataset state]
  D -->|Save outcome| E
  D -->|While active| F[Tasks and live progress]
  E --> G[Reload reads dataset]
  E --> H[Export checks readiness]
  E --> I[Reset checks work and deletion scope]
```

1. **Start at the screen and follow the request.** Find the action and
   the request it sends. Record which id and options cross the boundary
   between browser and server, what a successful reply contains and which
   errors the caller can show. Model lab starts a dataset with
   `POST /api/datasets`. Check both possible returns, a small dataset
   already ready and a longer one still building. [Architecture](../architecture.md)
2. **Find who owns the work.** Follow the build in the server. Write down
   who can change its state, who can cancel it and what the Tasks view
   observes. In Model lab, Datasets controls its build. The Tasks list
   reports work and is read-only. A network transfer for a remote source
   involves a separate download and additional rules. Use local examples
   when you need to be offline. [Downloads and tasks](../downloads-and-tasks.md)
3. **Match the identifiers.** The dataset has one ID. The task list uses
   `dataset_build:<dataset id>` for its active row. Retry keeps the dataset
   ID, so the task row key still identifies the same dataset. The server
   uses a separate worker object for each attempt and checks the current
   object before publishing. Follow that ownership if a new attempt
   starts while an older worker is still cleaning up.
4. **Find what lasts.** Identify the saved dataset state and the point
   when prepared records become available to readers. Compare the saved
   result with the event used to refresh a screen. Open the detail after
   reload and ask what re-establishes the view if a tab missed an event.
   [Data pipeline](../data-pipeline.md) · [Reading saved dataset state](../../server/modellab/datasets/store.py)
5. **Check actions that consume or remove the result.** Export requires a
   ready dataset, and private text requires explicit confirmation. Reset
   has a preview and checks that the lab is idle. Where local and external
   storage meet, check which files the app owns and which survive. Dataset
   deletion and a whole-lab reset are different actions with different
   scopes. Exercise destructive cases only in authorised disposable
   data. [Clear the lab](../data-reset.md) · [Storage and training time](../storage-and-timing.md#archive-restore-and-reset)

Give each case an expected result first. While a long build runs, the
dataset can show Building and have an active Tasks row. After success,
the same dataset opens Ready after reload and a fresh Tasks read omits its
build. Cancel saves `failed` with the code `dataset_cancelled`, which lets
the person retry. If A's worker later reports a different failure after
retry B starts, B keeps its own state. A test can hold A at a known point
until B is ready, then release A. That checks the intended order directly.

### Copy a cross-feature audit prompt

For the journey, give a starting action and ending view, such as cancel
then reopen the dataset. Start with one timing, such as a retry finishing
before its request returns. In the returned path, check how each identifier
is derived and what it identifies. Open the test named for that timing.

```text
Audit [one user journey] at [revision] against [expected behaviour].
Read [entry point, project guide and tests]. Follow the UI action through
the API, worker, saved state and the next read after reload. Include
[export or reset] only where it uses or removes the same state.

Map identifiers and their relationships, state ownership, cancellation,
retry and missed or late events.
This pass is read-only. Use [permitted local evidence]. Leave source,
real data and tickets untouched. Ask before running anything else.

Return the path and a small ranked table. For each finding give the
trigger, expected and actual result, source or test evidence, user
impact and smallest next check. Mark untested cases as open questions.
```

### A filled-in prompt and example result

```text
Audit Model lab's Datasets create, cancel and retry flow at e4338e3.
After success the same dataset ID opens Ready after reload, and a fresh
Tasks read has no active row for it. Retry keeps the dataset ID. Check
how the server distinguishes the older and current workers and protects
the new result from a late failure.

Use docs/architecture.md, docs/downloads-and-tasks.md,
server/tests/test_dataset_builds.py,
web/src/features/datasets/DatasetLifecycle.test.tsx and
web/src/features/downloads/DownloadsOverview.test.tsx. Follow Make
dataset to POST /api/datasets, the worker, its saved state and the
browser refresh. Include export readiness and reset's active-work
check. Limit this pass to local dataset sources and storage.

Read the local checkout and existing test source only. Keep files,
lab data and tickets untouched. Return a path map and ranked findings
with locations. Say which checks still need a disposable local run.
```

This example report reads source and test assertions at `e4338e3`.
The tests listed here are evidence to inspect or run on a disposable lab.

| Case | Evidence to inspect | Example verdict and next check |
| --- | --- | --- |
| A small sample is ready before Tasks shows it | Datasets creation route and the read-only task board | Expected on the small path. Hold a longer local build open when you want to check Tasks. |
| A cancelled worker fails after its retry succeeds | `test_a_cancelled_build_that_fails_later_does_not_overwrite_its_retry` in `server/tests/test_dataset_builds.py` | The test releases A's failure after B becomes Ready, then asserts that B's saved record stays Ready. |
| Screens reconnect after a missed update | `web/src/features/datasets/DatasetLifecycle.test.tsx` and `web/src/features/downloads/DownloadsOverview.test.tsx` | Datasets changes its mock response to Failed and checks the visible row. Downloads checks for another `/api/tasks` request. To verify the Ready detail and the active row's disappearance together, check a real local build. |
| Export is attempted on a building dataset, or reset is requested while it is active | Readiness rule in `server/modellab/datasets/export_routes.py` and idle checks in `server/modellab/reset_data.py` | Guards exist in source. An authorised test with local disposable data can check the refusal and that the saved data remain. |

“Retry looks flaky” gives a maintainer nothing to check. A useful
finding would say “In the proposed change, release attempt A's failure
after retry B starts for the same dataset. The older handler writes
`failed` over B's state, so the screen shows a failure for work still
under way.” Attach the write location, the evidence identifying each
attempt and the failing assertion before calling it observed. This is a
possible regression, where a change breaks behaviour that used to work.
The existing build test completes B before releasing A, then asserts
that the saved record stays ready. A Tasks row may briefly show old
progress between reads. Check the next server response and compare what
the page shows before calling it stale state.

Prioritise by consequence and reach. Losing completed output, exporting
the wrong data or deleting work in use matters more than a brief old
label that corrects itself. A permanently wrong label can still prevent
someone from knowing whether to retry. Record how often the trigger can
occur, how easily a person can recover and how sure you are of the
evidence. Severity and confidence can differ.

## Codebase health audit

A codebase health audit asks how easy it is to make the next change
correctly. A codebase is the project's source and the tests and docs
that explain it. Start with one change people expect to make or one
area that has caused repeated mistakes. Trace its callers, rules,
dependencies, tests and instructions. Look for a specific cost, such as
having to remember the same rule in four places or being unable to tell
which test detects a mistake.

Use this before a substantial extension, when several fixes have
repeated the same work, or when a handover leaves the next maintainer
unsure which paths still run. A small patch with clear callers and a
good test can use a diff review. Expand to several subsystems only when a
planned change or recurring problem crosses them. File length, repetition and a missing
test are search clues. Each needs a reason tied to behaviour or the
work required to change it.

### Walk through one question

Suppose you expect to revise what a person sees when dataset creation
is cancelled. Start with Datasets and its Cancel and Retry controls.
Follow the request to the server and back to the saved status and error.
Read the task board and the reset guard because they observe some of the
same work. Search the tests for the expected permission, state and user
message. Then read the documents that explain what Cancel means.

| Check | Evidence to bring back |
| --- | --- |
| Who owns a rule? | The writer of the saved status, the readers and the code that decides which controls are offered. |
| Do similar paths really share a rule? | Callers, inputs and expected outcomes for each path, including older saved data. |
| What can tests catch? | The exact assertion. Show whether it checks the message, the state written to disk or the journey after a reload. |
| Is a branch or dependency unused? | Check runtime registration, configuration, scripts, supported older data and indirect callers before recommending removal. |
| What does a maintainer have to keep in sync? | Name a realistic next change and show the places it would touch. Cite any actual conflicting behaviour or instructions. |

**Worked conclusion at `e4338e3`.** The message shown after
**Cancel build** comes from `_cancelled()` in
`server/modellab/datasets/builds.py`. It becomes part of the saved error
and the API response. `web/src/features/datasets/DatasetDetail.tsx`
displays the saved message, hint and error code. The adjacent
`DatasetBuild.tsx` supplies **Cancel build** and **Retry build**.
`DatasetLifecycle.test.tsx` feeds the screen “Build cancelled.” from a
mock and asserts that it appears. To verify new server wording, check
the real cancel response in `server/tests/test_dataset_builds.py`.

A wording change belongs at the server message. The Tasks list shows
active work and leaves the controls on Datasets. The browser's decision
to offer Cancel and the API's check on a direct cancellation protect
different callers. Both have a purpose, so this change needs no shared
status mapping. [Downloads and tasks](../downloads-and-tasks.md#tasks) · [Architecture](../architecture.md)

“Clean up the status code” gives no change a maintainer can verify. A usable finding would say
“If two mappings for the same cancelled response disagree about whether
a retry is possible, the list can offer Retry while the detail forbids
it for that same response. Here are both mappings and the shared input.
Add a test feeding that response to both views, then share the decision
if all callers need the same rule.” This example describes a possible
mismatch in a future change. A test may show that each view handles a
different state, or that a shared helper already supplies the rule. Follow the evidence before proposing a change.

Rank verified risks by frequency of change, cost of a mistake and
effort to correct it. A shared transition with two inconsistent
implementations is worth examining before a cosmetic naming pass. A
teaching file that spells out the maths may be long on purpose. Model
lab's [contributing guide](../../CONTRIBUTING.md) explains why it keeps
model calculations visible. A refactor rearranges code while keeping
behaviour. If it would make an important rule harder for a learner to
follow, count that as a maintenance cost.

### Copy a codebase health audit prompt

Name one subsystem and a change you expect in it, such as adding a new
failed-build explanation. Ask for paths and callers. Confirm that each
finding costs real work or risks a concrete mistake before opening an issue.

```text
Audit [one subsystem] at [revision] for the next change [example].
Use [project rules, entry points and tests]. Trace callers, ownership
of shared rules, compatibility paths and what tests actually assert.

Read local files only. Leave code, configuration and tickets untouched.
Look for demonstrable maintenance cost, test gaps that matter and
contradictions between code and instructions. Check why similar code
may differ before proposing consolidation.

Return ranked findings. For each one name the next change made harder,
the relevant paths and callers, the evidence and its limits, and the
smallest change or check worth considering.
```

## Turn evidence into work another person can finish

A read-only audit can draft a ticket in its report. File it only when
asked. Model lab uses Beads for tracking work. When authorised, check
for an existing issue first. In a project with Beads configured,
`bd create` adds a ticket. Follow the project's local issue workflow. Give
each independent problem its own ticket, and link work when its order
matters. [Beads command reference](https://github.com/gastownhall/beads)

Write a title that includes the affected path and failure. Record the
revision, repeatable steps or the specific code path, expected and
actual results, scope and user impact. Include how to tell when the fix
works and any important constraint, such as compatibility with older
saved data. Keep unverified suspicions in the audit report unless you
explicitly want to track a task to investigate them.

For the hypothetical retry regression, an acceptance condition could
read “A controlled test stops attempt A, starts B, releases A's late
failure and asserts that B retains its own state. Datasets shows B's
result after reload.” A bounded server test can hold the ordering.
A browser check can confirm the separate reload result if that part
changed. Keep the existing success, cancel and retry checks. Get
separate authorisation for the fix, run the focused check before and
after, then run the broader checks the project calls for.
[Model lab test suites](../../CONTRIBUTING.md#the-three-test-suites)

## More prompts for a small change

### Make a scoped change plan

If you want to change the explanation after a cancelled build, give the
assistant the current and intended wording, the screen and any state that
should keep its wording. Expect a short list of files and checks. Open the
first named view and test to confirm that the plan starts at the real entry
point.

```text
Plan [change] at [revision] so [person] can [observable result].
Read [project guide, entry point and relevant tests]. Name the existing
behaviour and the paths or callers the change should affect.

Plan only. Leave files and data untouched. Return ordered steps,
small checkable outcomes, the tests for each and any requirement that
needs a decision before edits.
```

### Make a bounded change

Once you have approved one change, give the assistant the exact file,
the result and the behaviour it must preserve. This filled example
changes only the cancellation message and its server check.

```text
In server/modellab/datasets/builds.py, change the cancellation message
from “Making the dataset was cancelled.” to “You cancelled this dataset
build.” Keep status failed, code dataset_cancelled and the retry hint.

In server/tests/test_dataset_builds.py, add a message assertion to
test_cancelling_marks_the_dataset_at_once_and_its_work_is_thrown_away.
Run that test locally on its disposable fixture and report the result.
Keep edits within these two files. Return the diff and exact command.
```

Confirm the response shows the requested text and the existing assertions
still check the cancellation and saved state. Review the diff before
using the broader [verification prompt](#verify-and-hand-off).

### Reproduce and diagnose a bug

Start from the person’s steps and expected result. Reduce the example
until those steps still show the problem. Compare with a nearby case
that succeeds. If a cancellation error is missing, check whether the
server reply already lacks it before changing the visual component. Give
the prompt the shortest steps you know and a disposable setup. Repeat the
steps yourself or read the failing assertion before accepting the cause.

```text
Diagnose [symptom] at [revision] using [steps and expected result].
Use [permitted local fixture and commands] only. Keep the working
copy and real data untouched. Record the smallest repeatable case,
actual result, and the first point where the actual path differs.

Give one evidence-backed cause or clearly label the open hypotheses.
Include a focused test that could distinguish them and note what you
could not reproduce. Stop before changing anything.
```

### Review a diff

A diff shows changes between chosen versions or states. Give the
reviewer the exact comparison and the requirement, including the names
of any newly added files it should read. Check callers outside the
changed lines when an interface changes. For each finding, try its
trigger or inspect the assertion. A clean review covers only the paths
and evidence the reviewer considered. [Git diff reference](https://git-scm.com/docs/git-diff)

```text
Review [base and proposed revision, or named local changes] for
[requirement]. Read [new files, relevant callers and tests]. Leave
all files untouched and use only [permitted local checks].

Return actionable findings first, ranked by impact. Each needs a
location, trigger, consequence, evidence and a focused check. If
you find none, report the scope and what remains unverified.
```

### Product-quality audit

A product-quality audit asks whether someone can understand, complete and
recover from a task in the product. Pick one audience, one journey and a
result they can recognise. Use it before releasing an unfamiliar flow or
when a screen feels busy and people struggle to find the next action.
The same approach works for your own changes and AI-assisted ones.

- **Follow the task.** Start where the person would. Check what tells them
  to act, what happens after the action, and how they know it worked.
  Compare labels and feedback across the screens they use.
- **Walk the awkward states.** Check loading, an empty result and a
  recoverable error. Try the keyboard and a narrow viewport. Can you
  reach and see the focused control, tell what it does and recover
  without a mouse? Check that the state is clear from its words alone.
- **Use the guide or help text as a learner would.** Follow one
  instruction. Keep copy and diagrams that explain a choice, an action
  or a result. Flag repeated advice, unexplained terms and filler.
  Check that descriptions of available features, planned work and measured
  results match their evidence and conditions.

Trace code and tests when they explain what the person sees. A retry
wrapper that only forwards its arguments may add a place to inspect with
little benefit. Check its callers before removing it. A test that only
finds the Retry button may pass after the recovery flow breaks. Look for
duplicate helpers, apparently unused code and new requirements that lack
a source when they make outcomes harder to understand or maintain.

**Illustrative finding.** Suppose proposed Tasks help says “Manage all
builds here.” In Model lab, a dataset task links to its dataset detail,
which supplies **Cancel build**. The proposed wording could
send someone looking for a control on the wrong screen. Suggest “Open
the dataset from its task to cancel the build.” Check the proposed help
by following that link with the keyboard on a narrow screen, ending at
**Cancel build**. In a disposable instance, verify that cancellation
leaves **Retry build** available. The source supports the control's
location. The wording's effect on people is a usability judgement.
[Downloads and tasks](../downloads-and-tasks.md#tasks)

A verified defect has a reproducible result or a source path that
demonstrates a requirement is broken. A usability judgement points to
something in the product and explains the likely difficulty. A
hypothesis names a condition still to check. Prioritise by harm and
whether the person can finish or recover. Report the smallest fix and
how to verify it. Taste in spacing or colour alone supplies little
reason for redesign.

```text
Audit product quality for [person completing one task] at [revision].
Use [expected result, product guide and relevant source or tests].
Inspect [authorised local browser paths or recorded evidence]. Keep
product files, real data and tickets untouched.

Follow the task through completion or recovery. Check consistent
labels, loading, empty and error states, keyboard use and narrow
layout. Check whether the content helps the person act and whether
current, planned and measured claims have evidence. Trace code or
test assertions when they explain an outcome.

Return the few highest-impact findings with the user impact and evidence.
Label each a verified defect, usability judgement or untested hypothesis.
State what you observed and what you inferred. Give the smallest fix,
its priority and a concrete browser or test check.
```

### Verify and hand off

The handoff is what another person needs to resume or review the work.
Record the revision checked, the commands that ran and their results.
For a Model lab change, check the relevant server or web behaviour and
the normal browser journey where it matters. Distinguish a check you ran
from one skipped for hardware or because the setup could not start.
Fill in the exact checks you want run and the disposable setup they may
use. Compare each reported result with the command and its output.
Use the project's required checks for integration.
[Model lab test suites](../../CONTRIBUTING.md#the-three-test-suites)

```text
Verify [change and expected behaviour] at [revision]. Read the project's
check instructions and run [authorised commands] on [disposable setup].
Leave unrelated files and real data untouched.

Report what changed, the exact checks and outcomes, skipped or blocked
cases, and how another person can repeat them. If a check fails, capture
the evidence and stop before widening the fix or changing the test.
```

For a first practice run, pick one path on a local project you can
read. Fill in the scoped plan or one audit prompt, then check one
assertion yourself. The [small end-to-end project](first-project.md)
gives you another path to audit outside Model lab, from a question
about a tool to the passages selected as evidence.
