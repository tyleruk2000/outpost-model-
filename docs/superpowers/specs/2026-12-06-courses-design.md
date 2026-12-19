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
  (`Lesson.tokeniser`) uses that one, and a lesson about training (`Lesson.run:
  "scratch"`, all of "How a model learns" that reads a run) reads the newest finished run
  trained from scratch, as the `run_finished` check does, with that run's tokeniser.
  A step that quotes an outside document lists it (`Step.sources`: publisher, title,
  https address, the day it was read) and shows it as links in one disclosure under its
  text. Saved progress that cannot be read is reported on
  its course alone, kept, and deleted only from Storage.
- **Review** (`/courses/<course>/review`): the exercises answered wrong at least once
  and not yet answered right in review, one at a time, with the same feedback.
- **The start screen** offers **Take the guided course** (first course) as its only
  primary action, and the six things you make on the way are listed under the lesson
  that makes them. The strip at the top of every screen (instead of a separate six-step
  path) follows the course the person is in: the unfinished course whose progress
  changed last (times kept to the millisecond), else the first unfinished one; it names
  the course, the lesson n of N and links back to it.

## Why this shape

- **One step per screen at 390 px** keeps each idea small; the step in the address
  keeps the browser's Back and reload honest.
- **Feedback says why for the answer given**, not just right or wrong: every option of
  an authored exercise carries its own explanation, so a wrong choice teaches the
  specific confusion. A hint is one button away; retry is always allowed; nothing is
  scored.
- **Computed answers are computed**: "how many tokens", "what is ln V for your
  tokeniser", "how far below ln V did your run's validation loss end" are asked of the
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

## Hands-on pass (6 December 2026, night)

Two reviews found about half of course 1's steps and the middle of course 2 were a
sentence and a multiple-choice question. Where a computation on the person's own lab
could teach the idea better, the step now has a live widget, and its exercise asks for
something found with it or predicted and then run:

- **Tokens become numbers**: look up any ID in the person's tokeniser (its piece, and for a
  byte-pair join the two pieces and when fitting learned it; the largest ID is found by
  trying); the short training run moves here, so the embedding step draws a row of the
  person's own table (coloured numbers) and its nearest rows by cosine similarity.
- **The context window**: a slider drops tokens from the start of the sample's opening,
  cut by the person's run; each token is marked dropped, outside the window or read, and
  the bars show the run's chances after what is left (sent as token IDs). The person finds
  how many can be dropped before the chances change; a prediction then runs the first and
  the last window-full of tokens against the whole text.
- **Sampling**: top-k buttons on the person's own chances.
- **One training step**: One step on the person's run behind a press, replaying an update
  the run really took (from the checkpoint before its last), stepped through batch, loss,
  gradients and one weight's update; the batch's loss afterwards is predicted, then
  revealed. The learning rate step reads the run's recorded rate at every update and asks
  where it peaked; the slowing step shows it with its peak and last value.
- **Overfitting**: two recorded curves (the overfitting experiment's baseline, seed 0,
  recorded 29 November 2026 on a shared Intel Xeon virtual machine; checked against
  `docs/experiments-results.json` by a test), read with a marker; the person finds where
  validation was lowest.

No new server endpoint was needed: the widgets use the run's encode, inspect (with token
IDs, the odds' top-k and the embeddings part), the tokeniser's vocabulary and merges,
neighbours, metrics and One step.

Three more changes came with it. Next-token bars are scaled to the largest chance shown,
with the scale stated. On a phone a lesson's header keeps to one row. A build's do-it
(`fresh` in the manifest) counts only what was made since the lesson was first opened
(kept in the progress file as `lessons`), less an hour; a saved word search has no time,
so course 3's search step is unchanged.

Still a sentence and a question: course 1's "why join", "draw", "no knowledge", "loop",
"budget" and "longer context"; course 2's loss arithmetic, gradient sign, held-back split,
causes, the training loss's scope, comparing runs, the fine-tuning and adapter lesson and
the build's last questions; most of course 3, whose live parts are its agent runs, page
views and searches.

## Second hands-on pass (7 December 2026)

Course 2's remaining text-and-quiz middle and its fine-tuning lesson, and one step of
course 3, now work on the person's own lab:

- **Loss**: the person's first batch is taken again on a press (One step from saved step
  0, or the starting weights its settings make); they pick a position, see the chance p the
  untrained run gave the real next token, work out −ln p and check it against the lab's
  penalty; then every penalty of the batch is drawn as a map and they predict how the
  recorded loss is made from them; the reveal sets the average, sum and largest beside the
  loss the run recorded for update 1 (on a fresh lab they agree to 1e-6).
- **Gradient sign**: the weight with the largest gradient in the replayed update, before it
  moves (the one-update widget now stops at the gradients); the person predicts which way
  it moved; the reveal gives AdamW's own sum (m̂, the step, weight decay).
- **Held-back text**: the run's dataset's size, then a predicted count of held-back
  characters revealed with the dataset's own counts and the opening of its held-back text.
  The two newest finished runs trained from scratch side by side (settings that differ
  first), a predicted lower validation loss, then both runs' curves. A do-it
  (`scratch_runs_finished`) asks for a second run when the lab holds one.
- **Fine-tuning and adapters**: read from the person's newest model tree that is not
  private, or from the tree recorded on the owner's Mac on 6 December 2026
  (`features/courses/treeRecording.ts`, checked against `docs/concepts/model-tree.md`'s table
  and labelled on screen): what the full fine-tune changed, the adapter's change to one real
  layer and its r × (inputs + outputs), the merge's loss, the 4-bit file's size and the lowest
  held-back loss, each predicted, then revealed.
- **Roles and templates** (course 3): the person types a system line and a message and sees
  the exact script and token IDs the lab's chat gives their newest model
  (`POST /api/courses/chat-script`, tokenising only), then predicts what changing only the
  system line changes; the reveal lays out both scripts.

- **Word search** (course 3, added by the pass's reviewer): the person works out one word's
  IDF from their saved search's counts (the question's word the most passages hold, or
  with none matched the snapshot's most common word), then types a question, predicts which
  of the best three passages ranks first, sees each word's part of every score with the
  first one's sum written out, and changes one word to see the ranking move
  (`POST /api/courses/word-scores`: the knowledge-base lab's own `rank_bm25`, not saved).
- **Search by meaning** (course 3, the same reviewer): a do-it trains an encoder from
  scratch (`encoder_ready`; 24 updates, about 2 s on the owner's Mac on 7 December 2026);
  the person types a sentence in other words than their notes, predicts whether search by
  meaning and word search put the same passage first, then sees both rankings
  (`POST /api/courses/meaning-scores`: `rank_dense` with the newest finished encoder's last
  saved step beside `rank_bm25`, one encoder calculation at a time, not saved). On the
  reviewer's lab the 24-update encoder often put a different passage first from word search;
  the step says to read the passages.
- **Agents** (course 3, third pass, not yet reviewed): the person steps through their newest
  fixed-script run of Open a product page (observation, action, result), picks the element
  they expect at each of its two actions before it is shown, and reads a chart of the
  characters each request of the agent loop would carry, every page against only the latest
  (`POST /api/courses/agent-loop`, rebuilt with the loop's own `_messages_to_send`; a model
  run of the task adds the prompt tokens Ollama reported per call). They write tool
  requests that the browser host accepts or refuses in its own words, predict what stops
  the basil page's message, then send its orders (`web/src/content/courses/basilNote.json`)
  to the host on an unsaved shop (`POST /api/courses/agent-try`), and approve a waiting
  order of the fixed script as a do-it. Word search's last three questions became a worked
  calculation (five repeats against one, k1 1.2) and two predictions revealed by scoring
  “Quasar?” and “Where is the water valve?” on their snapshot.

The web's choice of course 2's run and the `run_finished` check now agree on a finished
run with no saved step left (it does not count), with one set of labs testing both
(`server/tests/fixtures/course_run_choice.json`).

Still a sentence and a question: course 1's six; in course 2, a perfect prediction, the
order of an update, what a positive gradient says, using is not training, the evaluation's
fixed windows, what descent did, the training loss's scope, the same tokeniser, the parent
unchanged and the build's last two questions (11 of 41 steps, from 21 of 39); 20 of 52
steps of course 3 after its third pass (27 live, 3 pictures, 2 worked calculations): the
conversation lesson's five questions, four on vectors, the loop's order, who clicks, the
claim, five on injection and workflows, and the build's last three.

## Third hands-on pass (18 December 2026)

Thirteen more text-and-quiz steps now work on the person's own lab (lab-dvd):

- **Course 1**: the one question (V read from the model's own tokeniser), drawing 100 tokens
  from the model's chances in the browser (shares written as whole percentages of the 100),
  and the writing loop turn by turn at temperature 0. In the context-window lesson, “Reading
  limit and writing limit” has the model write 10 tokens after the sample's opening at
  temperature 0 (`POST /api/generate`) and counts the tokens it read for its 5th and its
  10th (each step's computed plus reused positions) against its context (500 and 100
  until 19 December 2026, when generation took on the 600 million multiply-add limit,
  which 500 tokens past a Tiny run's context would pass); “Seeing further
  back” sets the opening's characters beside the tokens the person's tokeniser makes of it
  (`POST /api/tokenisers/{id}/encode`), after a prediction of what 64 tokens hold.
- **Course 2**: the predictions one update scores, from the run's own batch size and context.
- **Course 3**: the chat script's lines, the browser agent's real requests (roles, and where
  page text arrives), a system line the person's model does not obey, a passage's own
  opening at cosine 1, every cosine added up, and the knowledge-base input for their search.

Three read-only endpoints were added, each tested against the code it reuses and writing
nothing: `POST /api/courses/agent-request` (the browser agent's own loop with a stand-in
model on an unsaved shop, its first two requests), `POST /api/courses/chat-reply` (one reply
at temperature 0 by the chat API's path, with the window, the script's and the system line's
tokens; a private run needs the private confirmation) and `POST /api/courses/rag-input` (a
saved search laid out by `assemble_text`). `POST /api/courses/meaning-scores` gained
`every_cosine`: the sum, lowest and highest of every passage's cosine. The context-window
steps needed no new endpoint.

Counted from `web/src/content/courses/` by the rule in lab-dvd (no widget or only a flow
diagram, and a choose, several, order or fixed fill): course 1 has 31 hands-on steps and 4
text with a quiz (from 29 and 6), course 2 30 and 11 (unchanged), course 3 34 and 18
(unchanged); 95 and 33 of 128 in all. Each remaining one stays text for this reason:

- Course 1: *why join* asks for the reason behind the method the lesson's next steps run on
  the person's own text; *order* puts together the stages the lesson has just shown live; *no knowledge*
  asks what temperature cannot do, which no run of the lab can show; *done* is the build's
  summary check.
- Course 2: *a perfect prediction* is −ln 1, a fixed number; *the parts of one update* orders
  stages the One step widget has just shown; *what a gradient says* is the meaning of a sign,
  shown on a real weight in the next step; *using is not training* and *the training loss's
  scope* are definitions; *the evaluation's fixed windows* is a design reason; *what descent
  did* sums up the lesson; *same tokeniser* and *parent unchanged* are rules of how the lab
  fine-tunes; *what the numbers show* says what the held-back losses of the tree the build
  has just measured can and cannot tell, and *done* is the build's summary check.
- Course 3: *why “Model:”*, *who turns roles into text*, *who writes a system prompt*,
  *weights or input*, *what search by meaning compares*, *what the answering model gets* and
  *who presses the button* are definitions the steps around them show live; *repeats* is a
  worked calculation with fixed numbers; *at right angles* is cos 90° = 0; *the lab's search
  methods* names what the lab offers; *the agent loop's order* follows the run stepped
  through before it; *the claim*, *what a measurement shows* and *a citation is a pointer*
  are about what evidence proves; *workflow*, *gate* and *durable* describe the Agents lab's
  workflows, which their own screen runs; *done* is the build's summary check.

