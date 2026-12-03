# First safe actions and missing record recovery

This is the next `lab-sf8.13` increment after the
[click-first route audit](2026-12-02-backlog-sf813-click-first.md). The private candidate starts
from `0c79941e2340dd945e358dd219b0e44724cdf920` and the accepted four-control patch
`fc823fbf305efc4866fbb7db30c1f410f0c7f2c792d2607f0f714d6d9674a09a`. A temporary local
catalogue held the authored practice data.

## First real return action

| State | Earlier observation | Current keyboard result |
| --- | --- | --- |
| Missing Run | Try again read the same ID and received 404. There were no links in the main region. | **Back to every run** opens Runs. The named missing response was read once. |
| Missing Experiment | Try again read the same ID and received 404. There were no links in the main region. | **Browse guided experiments** opens the guided experiment chooser in Train. The named missing response was read once. |
| Invalid Knowledge Work address | The page showed Unknown work and mentioned Downloads without a link. | **Open Downloads and tasks** opens the task board. The invalid Work ID is never sent to the server. |

The Run and Experiment links apply to their named HTTP 404 responses. A routed 500 fixture
for each detail retained **Try again** and reopened the selected record from the second read.
The real keyboard returns issued only catalogue reads.

## First action beside the lesson

| Surface | Earlier narrow location | Current visible action and next result |
| --- | --- | --- |
| Tiny laboratory | Initialise was around y1823 after the first diagram and the recipe details. | **Set up starting weights** focuses the existing setup and brings the source and **Initialise** controls into view. The jump sends nothing. Explicit Initialise saves step 0 and focuses the result. **Begin with starting weights** reads the actual recorded initial numbers, together with the network diagram. It shows no training example because no update took place. |
| Coding laboratory | The first exercise disclosure was around y1135 and opened instructions. | **Open the Python editor** focuses Experiment code. The bundled source is editable there. Returning through the link preserves an unsaved edit and sends no execution request or download. |
| Embeddings | The field-station example started around y872. | **Open the field-station example** appears beside Prepare a corpus. The single deliberate action saves the bundled passages and graded questions, then focuses the saved corpus. The result offers the BRINE-410 example so the learner can read an actual passage next. |

Phone captures show the first controls in [Tiny](../../screenshots/first-action-tiny-390.png),
[Coding](../../screenshots/first-action-coding-390.png) and
[Embeddings](../../screenshots/first-action-embeddings-390.png).

## Verification

- The new browser test exercised all three steps with Enter at 1440 and 390 pixels in both
  themes. Each action was already in the first viewport, and all checked views fit the page
  width. The saved Tiny result originally received focus below the next useful button on a
  narrow screen. The final test covers both focus and the next button in view.
- Each Tiny example issued one explicit initialisation and one explicit read of its recorded
  step 0. The read returned the actual embedding table, eight values per vocabulary row,
  positive weight bytes and zero activation bytes. No example input was recorded and no
  training update ran. Each Embeddings click saved or reopened the real authored corpus.
- The final Chromium gate passed ten cases in 30.6 seconds including startup. This included the
  real recovery, first-action, Tiny captured/checkpoint-only and corpus tests. The new first-action
  test took 9.7 seconds. Six component suites passed 116 tests. Raw captures and fixture results
  are in `/private/tmp/modellab-first-safe-action/browser-final`. Independent integration review
  and broader release gates remain separate.

## Guide and earlier return checks

A separate disposable Chromium pass opened and returned from all 78 distinct Guide index links
with Enter. Each opened its actual article and heading. The same pass followed the existing
**Back to every run** links from One Step and Timeline, **Open the tiny laboratory** from empty
Follow and **Guide contents** from a missing article. Valid but missing snapshot, search,
comparison and Work IDs already offered return links to Knowledge. Those visits issued no
side-effect requests and had no outside requests or page errors. The detailed evidence is in
`/private/tmp/modellab-click-first-audit/browser-return-only`.

## What to check next

- Follow a ready dataset through its first data, split, statistics and pipeline controls. Continue
  with the same text and source bytes into a fitted tokeniser and one exact inspection.
- Start from the plotted values in the ready and private Run, Follow and Chat flows. Check which
  selected record stays fixed across return and which evidence may be unavailable. Keep the
  earlier capture-only and checkpoint-only checks distinct from these entry results.
- Record first safe actions for ready and failed local task details, supported recorder files and
  optional services where there is a disposable fixture. The Settings send presently requests
  up to 32 new tokens. An adjacent short connection-test limit and a link to normal Chat are
  suitable for the next Settings pass.

The wider route and state ledger remains open. This walkthrough measures actions and visible
results in the lab. Feedback from someone using the lab for the first time remains separate.
