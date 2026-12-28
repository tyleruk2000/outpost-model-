# Going deeper: is it better? An evaluation lesson

Draft, ticket `lab-asr.1` (epic `lab-asr`, Project 10). Written 28 December 2026 by a
design agent. The owner delegated the design and the build ("I trust you to design and
build all this so go with what you think"), so nothing here waits on him: each call made
for him is marked **(call)** and listed under "Decisions taken, for the owner to overrule"
with the options, the recommendation taken and why. Nothing in it is built.

Every statement about the lab is read from the code at `c391f6eb`. No outside page was
opened: every outside claim is marked **[to be read and quoted with a date]** and stays
off the page until a phase reads it. Statements marked **(spike, 28 Dec)** come from a
small measurement the design agent ran against the local Ollama 0.40.16 on the owner's
Mac (scripts and raw lines kept only in the session's scratch folder, not in the
repository); the machine was very busy (one-minute load average 60 to 93 on 12 cores), so
its times are not representative, and phase 6 measures every figure again before any
reaches a page.

## The question and what the person can do afterwards

**The learner's question:** "I changed something (the prompt, the model, the training):
is it actually better, or did I just get lucky?"

Afterwards the person can:

1. Build a test set for a task with a checkable answer, write and edit its cases, and keep
   a held-out part they do not tune on.
2. Score a model on it by code (a parsed field, an exact match, a check) and say what each
   scorer counts as right, and why the choice of scorer moves the number.
3. Say what "21 of 40" means and does not mean: read a 95% interval for a pass rate, get one
   by resampling their own results (the bootstrap) and by a formula (Wilson), and explain why
   5 of 5 against 3 of 5 says little.
4. Compare two prompts or two models on the same cases (paired), and say why that sees a
   smaller difference than comparing two separate sets.
5. Separate run-to-run variation (seed, temperature) from case-to-case variation, and say
   which one more runs fix and which only more cases fix.
6. Work out roughly how many cases are needed to see a given difference.
7. Score the same replies with a judge model, read the agreement table against the code
   scorer, and show on their own machine the judge disagreeing with itself and changing its
   verdict with the order or the wording of the question.
8. Treat a prompt as something scored: several prompts on the same cases, the winner chosen
   on the tuning cases, then checked once on the held-out cases, and see what choosing on
   the same cases you report does to the number.

Why it comes first (the owner, 28 December): every other lesson ends with "is it better?",
and the lab mostly answers that with loss or a handful of runs. The lesson ends by giving
the other labs one shared way to report "n of m" with its interval, and a rule for when an
interval must not be shown (below, "The shared pass-rate component").

## What the lab already has, what it lacks, and what this lesson reuses

Read in the code at `c391f6eb`. The short answer: the lab scores replies by code in many
places and counts passes, but **nothing in `server/modellab` or `web/src` computes an
interval, a test statistic or a resample**. The summaries are counts, medians and ranges.
A grep for bootstrap, Wilson, binomial, McNemar, standard error, p-value, permutation and
resample finds only one unbuilt proposal (a paired bootstrap in
`2026-11-30-embedding-lab-design.md`).

| What | Where | What it does today | What it lacks | What this lesson does with it |
| --- | --- | --- | --- | --- |
| Agents batch runs, "n of 5" | `agents/service.py` `AgentsLab` (`MAX_REPEATS = 5`, repeat k sends `seed=k`, one batch at a time, thread `agents-run`, stop between repeats); `agents/runner.py` `Run.body` (sends `num_ctx`, `num_predict` 512, `seed`; no temperature, so the model's default) | Saves each repeat as a run; `summary` gives `passed` | Any interval; repeats are seeds of one task, not cases; a stopped batch cannot be resumed | Re-read through the shared component (phase 7). Its runner is not reused: it has no reply store, no resume and a five-repeat ceiling |
| Code checks | `agents/tasks.py` `check(rule, answer, calls)` (`number`: the answer contains the number; `text`; `forbid_calls`); `thinking/checks.py` `check_answer` (`word`, `number`; right, wrong, unchecked) | Pass or fail a reply | A parsed-field rule; a "no answer found" outcome | `tasks.check` with rule `number` **is** the lesson's "right number anywhere" scorer, imported, so the lesson measures that rule's weakness on the rule itself |
| Agents results on screen | `web/src/features/agents/Evaluation.tsx` (`groupRuns`, `PassDots`: a dot per run, "{passed} of {n}", a `VisualReading` caveat "A handful of runs … is not a benchmark"); `McpCompare.tsx` `passedText` | Counts and dots | An interval or a rule for when one applies | Phase 7 adds `PassRate` beside the dots |
| MCP comparison | `agents/mcp_runs.py` `compare` (rows by task, method, model, digest and settings; `runs`, `passed`, `seeds`; min, median, max via `_figures`; `LABELS` saying who made each figure); `mcpEvidence.json`, kept in step with `docs/concepts/agents-and-mcp.md` by `test_mcp_evidence.py` | The "0 of 5", "5 of 5" tables | Intervals; the guide says "five runs cannot show" in words only | The `LABELS` idea (who made each figure) is copied; phase 7 adds intervals of kind `seeds` |
| A judge against a code check | `agents/team.py` `_judge` (`JUDGE_RUBRIC`, `JUDGE_SCHEMA`, a JSON verdict through Ollama's `format`; `agreement`, `judge_agreed`, `judge_compared`); `agents/workflows.py` evaluator-optimiser (`false_approvals` against the code check) and votes | Counts judge-code agreement on agent answers | A 2×2 table, kappa, self-agreement, order or wording tests, intervals | The idea of measuring the judge against code on checkable answers is the same; the lesson takes `JUDGE_SCHEMA`'s use of `format` for the pairwise judge (see "The judge") |
| Knowledge-base lab practice | `knowledge/practice_lesson.py` `assess_ranking` (hit@5, recall@5, nDCG@5, MRR), `practice_answers.py` `answer_trial` (six prompt arms on seven cases, `marker_check`, `quality_review: "unreviewed"`); pinned `qwen3:0.6b`, temperature 0, seed 0 | Scores seven fixed cases under six prompts | Any number of cases; any interval; a scored prompt comparison (seven cases, recorded as unreviewed) | Not reused in code: its cases need retrieval. Its six arms are the nearest thing the lab has to "prompts scored", and the guide links to it |
| Embeddings development evaluation | `embeddings/evaluation.py` `measure_development` (numerator, denominator, rate), `compare_development` (paired wins, ties, losses per question); `DevelopmentEvaluation.tsx` | Paired counts | A paired test or interval | Phase 7: its wins and losses are exactly McNemar's b and c, so it gains the exact paired test and the shared interval |
| Project 2, other models (`lab-5rj`) | Spec `2026-12-25-other-models-and-comparison-design.md`: not built, grading out of scope | — | — | Nothing to reuse; when built, it reports through `PassRate` |
| Recorder, compare models | `outpost_chat/replay.py` `OutpostChat` (resends a frozen case set to other models), `outpost_eval.py` `judge` (a regex re-implementation of Outpost's own judge), person's own grades (`PUT /api/outpost-chat/runs/{id}/grades`); `CompareView.tsx` | Verdicts per case and model | Intervals; a paired test | Phase 7 candidate; its verdicts are a code scorer of another kind |
| Chat | `chat/routes.py` (the lab's own GPT only, not Ollama); `TemperatureExperiment.tsx` (two requests at seed 0, temperature 0 against another) | One-off comparisons by eye | Scoring | Nothing reused in code; the lesson is where "the same prompt at two temperatures" becomes a scored comparison |
| Thinking, worked steps | 200 held-back problems; "146, 196 and 194" recorded | Counts over cases | An interval | Phase 7: kind `cases` (146 of 200 → 0.665 to 0.787) |
| Exact-match reply cache | `agents/gateway/cache.py` (64 entries, time to live, SHA checked on read); `gateway/request.py` `canonical`, `key` (SHA-256 of canonical JSON of model, digest, messages, options, think) | A gateway's cache | A durable record of replies; `format` is refused | The lesson's key follows `key`'s rules exactly (a test asserts equal keys for a body the gateway accepts); its store is its own, not expiring |
| One Ollama call with a time limit | `agents/gateway/upstream.py` `send` (on the transport's `client`, `stream_chat`, guards and `local_only_required`; its own watchdog; outcomes `ok`, `timed_out`, `not_answering`, `refused`, `server_error`, `too_large`, `bad_reply`) | Each gateway attempt | — | Reused unchanged for every call |
| Models and the local-only rule | `knowledge/ollama_transport.py` `installed_models`, `local_only_required`; `agents` Connect | Lists models with digests | — | Reused |
| One feature's work at a time | Each Ollama feature keeps its own lock: `AgentsLab._lock`/`active()`, the gateway's experiment, `KnowledgeService`'s single work lease, `OutpostChat._custody`; the training worker's `auxiliary_operation` is for native children only. No generic job framework | — | — | The lesson keeps its own lock and refuses to start while the others' Ollama work runs (see "What holds the model slot") |
| Deletion, Storage, reset | `deletion_kinds.py` (`deletion.register(Kind(...))`), `storage_routes.py`, `reset_data.py` (`WRITER_PREFIXES`, `COLLECTIONS`) | — | — | One new kind, one Storage row, one prefix |
| Fixture with drift test | `server/tests/test_gateway_fixture.py` (`MODELLAB_WRITE_GATEWAY_FIXTURE=1` rewrites) | — | — | Copied for `evaluationFixture.json` |
| Charts and states | `web/src/components/`: `TableScroll`, `StateViews`, `GlossaryTerm`/`GlossedText`, `BarList`, `SignedBars`, `Histogram`, `LineChart`, `Heatmap`, `FunctionCurve`, `ChartTile`, `SummaryStrip`, `VisualReading`, `chart.ts`; `CodeExcerpt` | — | Any interval or whisker drawing | `IntervalChart` is the one new chart (see "Web") |
| Controls registry, Map, guides | `web/src/content/controls/` with `registry/*.json` and `test_controls_registry.py`; `map/patterns.ts`; `features/guides/` | — | — | One registry file, one Map card, one guide |
| Real-world guide | `docs/real-world/evaluation.md`: development and final sets, paired outcomes ("fixes six and breaks five"), "report case counts and any uncertainty", judges checked against labels | Says what to do in prose | A place to do it and see it measured | The lesson is the "try in this lab" that guide lacks; the guide gains a link |
| Glossary | `LLM-as-a-judge (judge model)`, `Task evaluation`, `Test set` (says the lab "does not automatically create a separate final test split"), `Evaluation set`, `Baseline`, `Overfitting`, `Sampling with replacement`, `Variance`, `Seed`, `Temperature`, `Held-back problems` | — | Interval, bootstrap, paired test, power, kappa | New entries listed under "Glossary entries" |
| Ollama | `curl 127.0.0.1:11434/api/tags` on 28 December: `qwen3:1.7b` (1.36 GB) and `qwen3:0.6b` (0.52 GB), Ollama 0.40.16 | — | — | No download |

None of the files this lesson reuses or touches (including `app.py`, `deletion_kinds.py`,
`storage_routes.py`, `reset_data.py`, `nav.ts`, `routes.tsx`, and the screens phase 7
changes) is named in a `runtime/*/source-hashes.json` (checked by grep on 28 December
2026; the only locked file among the lab's route modules is
`fine_tuning/gpt2_routes.py`, which this lesson does not touch). Reuse is by import; none
of the reused files is edited. Each phase greps again before editing.

## The spike: what a first measurement showed (28 December 2026)

Run so that the design is built on the models' real behaviour, not on a guess about it.
Twenty generated garden problems ("A garden has 5 beds with 6 tomato plants in each bed.
1 plant died. Each remaining plant needs 2 litres of water a day. How many litres …?"),
two system prompts, both models, seeds 1 and 2, temperature 0.7, `num_predict` 256,
`think: false`, `num_ctx` 2048: 160 calls. Prompt **short**: "Solve the problem. End with a
line 'Answer: <number>'." Prompt **steps**: "Solve the problem step by step, one short line
per step. End with a line 'Answer: <number>'."

| Model | Prompt | Strict parse (`Answer: 58`) | Tolerant parse (also `Answer: <58>`) | Right number anywhere in the reply | Calls |
| --- | --- | --- | --- | --- | --- |
| qwen3:0.6b | short | 0 | 19 | 32 | 40 |
| qwen3:0.6b | steps | 0 | 8 | 33 | 40 |
| qwen3:1.7b | short | 4 | 12 | 40 | 40 |
| qwen3:1.7b | steps | 21 | 21 | 21 | 40 |

What it settled for the design:

- **The task sits in the useful range.** Neither model is near 0 or 40 under the tolerant
  parse, so differences can be seen and intervals are not pinned at an end.
- **The scorer is part of the result.** The same 40 replies of `qwen3:1.7b` with prompt
  short pass 4, 12 or 40 times by three reasonable rules. Of 160 replies, 121 failed the
  strict parse; the models copied the template's angle brackets ("Answer: <58>") or wrote
  "Answer: <number> 16.5". "Right number anywhere" (the Agents lab's rule, whose weakness the
  lab already states) passes every 1.7b short reply because the right number appears in the
  working even where the final line is wrong or missing. So the lesson scores every reply by
  several scorers side by side, never one, and shows the replies on which they disagree.
- **A big difference can be a format difference.** For `qwen3:1.7b`, steps beat short on 16
  cases at seed 1 and lost on none (an exact paired test gives p ≈ 0.00003), but the
  reasoning may not have improved: most short failures were format failures. The lesson
  counts three outcomes per reply (**right**, **wrong answer**, **no answer found**) so the
  person can see which changed.
- **Seeds vary the outcome a lot.** Of the 20 cases, the number whose two seeds disagreed:
  9 (0.6b short), 8 (0.6b steps), 6 (1.7b short), 17 (1.7b steps). Run-to-run variation is
  not a footnote here; section 6 measures it.
- **The same seed did not always give the same reply.** The first case, prompt steps, seed 1,
  asked three times: `qwen3:0.6b` gave the same bytes all three times; `qwen3:1.7b` gave the
  same bytes twice and different bytes once. Two unseeded asks differed for both models. So
  the reply cache must not claim that a seed fixes the reply (decision 5), and the lesson
  measures repeatability rather than assuming it. (The MCP tab's third set found its 30
  tool-loop runs repeated the second set's calls exactly, so repeats are common; they are
  not guaranteed.)
- **Time.** Median call 2.4 s (0.6b) and 1.7 to 3.1 s (1.7b) at 62 to 116 output tokens, on
  the busy machine. A default plan of 240 calls is then about 10 minutes; this sizes the
  bounds below and is measured again in phase 6.

The judge half of the spike is under "The judge".

## Words used

The page uses each plain name first, with the usual term beside it.

- **Task**: what the model is asked to do, here "work out the litres and end with the
  answer line".
- **Case**: one input with what counts as right (the expected number). A **test set** is a
  list of cases. Its two parts are the **tuning cases** (development set: used while
  choosing a prompt) and the **held-out cases** (test set proper: looked at once, at the end).
- **Prompt**: the system text (and any worked examples) put before a case. A prompt here is
  a thing being scored, like a model.
- **Setting**: the model, prompt, temperature and seed one call used.
- **Reply** and **outcome**: what the model wrote, and what a scorer made of it: right,
  wrong answer, or no answer found.
- **Scorer**: the rule that turns a reply into an outcome. **Code scorers**: strict answer
  line, tolerant answer line, right number anywhere, exact text. A **judge** is a model used
  as a scorer.
- **Pass rate**: right outcomes divided by scored calls, always shown with its counts.
- **Interval** (95% confidence interval): a range computed from the results; the page says
  what the method means each time it shows one (see "What an interval says").
- **Resample** and **bootstrap**: draw the same number of cases again from your own
  results, with replacement, recompute the pass rate, and repeat 2,000 times; the spread of
  those pass rates is the bootstrap's picture of how much the number could move.
- **Paired comparison**: two settings scored on the same cases, compared case by case.
- **Disagreement** (discordant case): a case one setting got right and the other did not.
- **Run-to-run variation** and **case-to-case variation**.
- **Agreement** and **Cohen's kappa** for the judge against the code scorer.
- **Leak**: a held-out or reported case that also shaped the prompt.

## What an interval says, in the page's words

The lab's rule is that teaching text says only what the code does. So the page never says
"there is a 95% chance the true pass rate is in this range". It says, beside each interval,
what the method does:

- **Wilson interval**: "If you repeated this with new cases drawn the same way, about 95 in
  100 intervals made by this formula would contain the pass rate you would get on a very
  large set of such cases. The formula needs only the counts."
- **Bootstrap interval**: "We drew 40 cases from your 40, with repeats allowed, 2,000 times
  and scored each draw from the replies already saved. The middle 95% of those 2,000 pass
  rates lie in this range. It shows how much the number moves when the cases change, and it
  cannot see a failure your cases never had."

Both describe what would vary **if the cases were drawn again from the same kind of
problem**. Neither says how the model does on a different kind of problem, and the page
says so once, under the first interval.

## The worked example, carried through

**Setting.** The garden from the Agents and Gateway lessons has a helper that answers
volunteers' watering questions. The person wants the helper's prompt to give the right
number more often.

**The cases.** `evaluation/fixtures/garden.json` holds three problem templates of rising
difficulty (one step; two steps; two steps with a removed count, the spike's template),
and a generator: `generate(template, seed, count)` draws the numbers with
`random.Random(seed)` and computes the expected answer in code, so every case's answer is
exact and the set is the same on every computer. The shipped set is 60 cases: 40 tuning
cases (generator seed 1) and 20 held-out (generator seed 2) **(call; decision 3)**. The
person can edit any case, delete it, write a new one, or generate more.

**The prompts.** Four starters (all editable; at most 6 per set):

| Id | System text | What it is there to show |
| --- | --- | --- |
| `template` | "Solve the problem. End with a line 'Answer: <number>'." | The spike's prompt: the models copy the angle brackets |
| `example-line` | "Solve the problem. End with a line like 'Answer: 42'." | Changing the format instruction alone |
| `steps` | "Solve the problem step by step, one short line per step. End with a line like 'Answer: 42'." | Asking for working |
| `leaky` | `steps` plus three worked examples copied from tuning cases 1 to 3, with their answers | The leak: those three tuning cases pass because their answers are in the prompt |

`example-line` and `leaky` were not in the spike; what they do is **not verified**.

**The scored run.** Model `qwen3:0.6b` (the faster), the four prompts, the 40 tuning cases,
seeds 1 and 2, temperature 0.7: 320 calls, which the plan states with its time estimate
before the person presses Start. Then the same with `qwen3:1.7b` if they choose.

**What the person carries through the sections:** one results grid (cases × prompts ×
seeds), one interval chart, one paired table, one judge table, and one held-out check.

## The flow, as the page draws it

```
case (question, expected answer)
  → prompt (system text, worked examples)
  → model call (model and digest, seed, temperature, num_predict) → reply
      (a reply already saved for exactly this call is used instead: "from the saved replies")
  → scorers: strict line · tolerant line · number anywhere · exact text   (code)
             judge model, with its own prompt, seed and the reply          (model)
  → outcome per scorer: right · wrong answer · no answer found
  → counts per setting → pass rate → interval (Wilson, bootstrap)
  → pairs of settings on the same cases → disagreements → paired test and interval
```

The diagram (SVG, labelled illustration, text alternative and table twin) highlights the
box each section is about. It is drawn from the run's own plan: the boxes name the
person's models, prompts and counts, not placeholders.

## The teaching sequence (what the person sees)

A new screen, **Evaluation lab** at `/evaluation` **(call; decision 1)**, its sections as
tabs (`/evaluation/cases`, `/score`, `/noise`, `/judge`, `/prompts`), each a step of the
lesson with **Next** at the foot. A set and its runs are chosen at the top and carried
across tabs.

### 1. Cases: build the test set (`/evaluation/cases`)

- **Does:** opens the shipped set or makes a new one; edits a case's question and expected
  answer; adds, deletes, generates more from a template with a seed; moves a case between
  tuning and held-out; writes a case of their own kind (exact text expected, for a question
  such as "Which greenhouse has the most plants? Answer with its letter.").
- **Measures:** nothing from a model. The lab checks each case: the expected answer is a
  number or a text of 1 to 64 characters; the question 1 to 2,000 characters; no two cases
  are the same question (exact text, after trimming); a set holds 1 to 200 cases.
- **Sees:** the cases in a table (`TableScroll`), tuning and held-out counts, a note on
  each edited case saying replies already saved for it no longer apply (its question text
  changed, so its calls are new calls).
- **Lands:** a test set is a list of inputs each with a checkable rule, written down before
  any model runs; the held-out part is kept for one look at the end.

### 2. Score: one setting, four scorers (`/evaluation/score`)

- **Does:** chooses models (at most 2, from Ollama's list), prompts (at most 6), seeds (1 to
  5 of them), temperature (0, 0.3, 0.7 or 1.0), and which cases (tuning, held-out, both:
  held-out is behind its own button, below). Sees the plan: calls, how many are already
  saved, and the estimated time (from the median of this machine's last 20 calls of that
  model, or "not known until the first calls finish"). Presses **Start**; can **Stop** and
  **Resume**.
- **Measures:** each call's reply, Ollama's counts and durations, the wall time, and the
  four code scores. The judge is not run here (it is its own tab and its own cost).
- **Sees:** a progress line ("118 of 320 calls; 29 of 40 cases complete for every setting;
  64 from the saved replies"), the **results grid** (rows cases, columns prompt × seed,
  each cell its outcome under the chosen scorer: right, wrong answer, no answer found, not
  yet run; a cell opens the reply with the scorer's reading of it), and under it a **scorer
  table**: for each setting, the counts by each of the four scorers, and the number of
  replies on which the strict and tolerant scorers disagree, each listed.
- **Lands:** the score is a property of the model, the prompt and the scorer together; a
  scorer should be strict about what the task needs and no stricter.

### 3. Is it noise? One pass rate and its interval (`/evaluation/noise`, part 1)

- **Does:** picks one setting. Steps through **one resample** (the cases drawn, with
  repeats, shown as the grid's rows; its pass rate), then **2,000 resamples** at once.
- **Measures:** pass rate; Wilson interval; bootstrap interval (2,000 resamples of cases,
  seeded, so the same results give the same interval).
- **Sees:** a histogram of the 2,000 resampled pass rates with the 2.5th and 97.5th
  percentiles marked; the interval chart (one row per setting: the pass rate as a point,
  Wilson as a bar, bootstrap as a second bar). A worked panel: **5 of 5 and 3 of 5**, from
  the formula on the counts (Wilson 0.566 to 1.000 and 0.231 to 0.882), overlapping almost
  entirely; the bootstrap of 5 of 5 is 1.000 to 1.000, which the page uses to show what the
  bootstrap cannot see ("none of your five failed, so no redraw of them can fail").
- **Lands:** a pass rate from few cases comes with a wide range; the range is computed, not
  guessed.

### 4. Two settings on the same cases (`/evaluation/noise`, part 2)

- **Does:** picks two settings (two prompts, or two models with one prompt).
- **Measures:** for each case, both outcomes (at one seed; with several seeds, each case's
  share of right outcomes per setting). The four counts: both right, both wrong, only A,
  only B. The exact paired test's p (McNemar, below), and the paired bootstrap interval for
  the difference in pass rate. Beside it, for contrast, the **unpaired** interval for the
  same two pass rates (Newcombe's, from the two Wilson intervals), the one you would have
  if each setting had been scored on different cases.
- **Sees:** the paired table; a coin-toss step-through: "only A" and "only B" cases as
  coins; "if A and B were equally good, each disagreement would be a fair coin"; the
  computed chance of a split at least this lopsided; and 1,000 simulated coin runs (seeded)
  beside the exact value, so the formula is seen to match a measurement. The two intervals
  for the difference, paired and unpaired, one above the other.
- **Lands:** only the cases where the two settings disagree carry information about which
  is better; pairing on the same cases removes the case-to-case variation the two share.
- **The agents lab's "n of 5", re-read here** (one panel, from the shared component): see
  "The shared pass-rate component".

### 5. How many cases? (`/evaluation/noise`, part 3)

- **Does:** moves a slider for the number of cases (5 to 400) and, separately, types two
  pass rates to tell apart.
- **Measures:** (a) the Wilson interval's width at the person's own pass rate for each
  number of cases (a formula, drawn as a curve); (b) the cases needed per setting to tell
  two pass rates apart with two separate sets (the usual normal-approximation formula, at
  95% and 80%: 0.5 against 0.6 needs 388 per setting); (c) for a paired comparison, a
  simulation: from the person's own pair counts, draw N cases 1,000 times (seeded) and count
  how often the paired test gives p < 0.05, for N from 10 to 400.
- **Sees:** the width curve with the person's current N marked; the table of cases needed;
  the power curve from their own pairs, with its table twin.
- **Lands:** the number of cases needed grows with the square of how small a difference you
  want to see; pairing needs far fewer when the two settings disagree on few cases.

### 6. Run-to-run against case-to-case (`/evaluation/noise`, part 4)

- **Does:** for one setting scored at 2 or more seeds, opens the split.
- **Measures:** each case's share of right outcomes over its seeds; the cases that were
  right at every seed, wrong at every seed, and mixed; the split of the outcome's variance
  into between cases and within cases (law of total variance, below); and three bootstrap
  widths: resampling seeds only (cases fixed), cases only (seeds kept together), both.
- **Sees:** a strip of cases sorted by their share right, coloured by token by "always",
  "sometimes", "never"; the two parts of the variance as two numbers that add up to the
  whole; the three widths side by side, with the sentence the numbers support (for example
  "more seeds narrow this by at most …; more cases are what narrows it" only when the
  measured widths show it).
- **Lands:** temperature and seed make one case pass sometimes; different cases differ more;
  more runs of the same cases cannot make up for few cases. At temperature 0 the page says
  run-to-run variation was not measured (and records whether the replies at different seeds
  were byte-identical).

### 7. The judge (`/evaluation/judge`)

See "The judge" for what is run and measured. The tab: choose a judge model and a judge
prompt, choose up to 60 replies already scored by code (balanced: half right, half not by
the tolerant scorer, chosen with a seed), **Start**; then the agreement table, the
self-agreement, the order test and the wording test, each with its counts, the replies
behind every off-diagonal cell, and Wilson intervals on each rate.

- **Lands:** a judge is a scorer with its own error rate, measured against a scorer you
  trust on cases that have a checkable answer; on cases that do not, nothing on this page
  can tell you its error rate.

### 8. Prompts, scored (`/evaluation/prompts`)

- **Does:** compares the prompts on the tuning cases (the interval chart, and every prompt
  paired with the best one); picks one; then presses **Check on the held-out cases**, which
  runs (or reads from the saved replies) only that prompt on the held-out cases.
- **Measures:** tuning pass rate of each prompt; held-out pass rate of the chosen one; the
  difference; for `leaky`, its tuning pass rate with and without the three cases whose
  answers it contains. Also the **optimism of choosing the best**: a simulation where k
  equally good prompts (at the person's average pass rate) are scored on N cases, 2,000
  times, and the best one's score is compared with the true rate.
- **Sees:** tuning against held-out, side by side with intervals; the leak table; the
  simulated optimism for the person's own k and N; a counter "you have looked at the
  held-out cases n times" with the rule under it: after the first look, a choice made from
  them makes them tuning cases.
- **Lands:** choosing among several prompts on the cases you report makes the winner look
  better than it is; the held-out cases are there to be looked at once.

## Every figure, and how it is made

Outcomes come from saved replies and the scorers; every statistic is computed on the
server by `evaluation/stats.py` from the saved outcomes, in pure Python (standard library
only), and the page shows what the server returns. Each formula has a test against a known
value (listed). "Too few" rules are the page's empty states.

### The scorers (`evaluation/scorers.py`)

| Scorer | Exact rule | Outcome |
| --- | --- | --- |
| Strict answer line | The last line of the reply that matches `^\s*Answer:\s*(-?\d+(?:\.\d+)?)\s*$` (no commas, no units, nothing after) | Right if the number equals the expected one (both as `Decimal`, so 16.5 equals 16.50); wrong answer if a line matched and differs; no answer found if no line matched |
| Tolerant answer line | The last match anywhere of `Answer:` followed by optional `<`, `$`, `**`, spaces, then a number with optional thousands commas, then optional `>`, `.`, `**` | As above |
| Right number anywhere | Any number in the reply equals the expected one (the Agents lab's `number` rule, `agents/tasks.py`, reused) | Right or wrong answer (it never finds "no answer") |
| Exact text | For text cases: the tolerant answer line's text, trimmed, compared case-insensitively | As above |
| Judge | The first standalone `YES` or `NO` in the judge's reply (case-insensitive; for `wrong-wording` read inverted); for the pairwise judge, the `choice` field of its JSON reply | Right, wrong answer, or "judge gave no verdict" |

The regular expressions are fixed in phase 1 from the spike's 160 replies (kept as a test
fixture of the reply endings, not whole replies): the tests assert each ending's outcome
under each scorer. A reply cut off by `num_predict` (`done_reason: length`) is scored as it
is and flagged "cut off" in the grid.

### Statistics (`evaluation/stats.py`), each with its test value

| Figure | Formula, as computed | Known value the test checks | Too few |
| --- | --- | --- | --- |
| Pass rate | k / n over scored calls of one setting; "no answer found" counts as not right | 21 of 40 → 0.525 | n = 0: "nothing scored yet" |
| Wilson 95% interval | centre (p + z²/2n)/(1 + z²/n), half-width z·√(p(1−p)/n + z²/4n²)/(1 + z²/n), z = 1.959963984540054. Applied to one call per case (seed 1 only when there are several seeds, said under it), because calls of one case at several seeds are not independent; for all seeds together the bootstrap below is the interval | 5/5 → 0.5655 to 1; 3/5 → 0.2307 to 0.8824; 1/5 → 0.0362 to 0.6245; 0/5 → 0 to 0.4345; 146/200 → 0.6646 to 0.7868 | Shown from n = 1, with the counts always beside it |
| Bootstrap interval | Resample cases with replacement (2,000 draws, `random.Random(0)`), each case contributing all its seeds' outcomes; 2.5th and 97.5th percentiles by the "nearest rank" rule | Deterministic for a fixed input (golden test); all-right input gives 1 to 1; on 200 cases at p = 0.5 it lies within 0.02 of Wilson (tolerance stated in the test) | Fewer than 10 cases: not drawn ("too few cases to resample; the formula's interval is shown") |
| Exact paired test (McNemar) | b = only A right, c = only B right; p = min(1, 2·Σ_{i=0}^{min(b,c)} C(b+c, i)/2^{b+c}) | (6, 1) → 0.125; (2, 0) → 0.5; (5, 0) → 0.0625; (10, 4) → 0.1796; (3, 3) → 1 | b + c = 0: "the two settings agreed on every case" |
| Coin simulation | 1,000 runs of b + c fair coins (`random.Random(0)`), share at least as lopsided | Within 0.03 of the exact p for (10, 4) | As above |
| Paired difference and its bootstrap interval | Mean over cases of (A's share right − B's share right); resample cases (2,000, seeded) | (21 − 12)/40 = 0.225 on a constructed table | Fewer than 10 cases: not drawn |
| Unpaired interval for a difference (Newcombe) | d − √((p₁−l₁)² + (u₂−p₂)²) to d + √((u₁−p₁)² + (p₂−l₂)²), from the two Wilson intervals | 56/70 against 48/80 → 0.2, 0.0524 to 0.3339 (Newcombe 1998's worked example **[to be read and quoted with a date]**; the value is what the formula gives) | As Wilson |
| Interval width against N | Wilson width at k = round(pN) | At p = 0.5: N = 20 → 0.401, 100 → 0.192, 400 → 0.098 | — |
| Cases per setting, two separate sets | n = (z_{α/2}·√(2p̄(1−p̄)) + z_β·√(p₁(1−p₁) + p₂(1−p₂)))² / (p₁ − p₂)², rounded up; α = 0.05 two-sided, power 0.8 | 0.5, 0.6 → 388; 0.5, 0.7 → 93; 0.6, 0.8 → 82 | p₁ = p₂: "no number of cases tells two equal rates apart" |
| Paired power by simulation | From the person's pair counts (shares of both-right, only-A, only-B, both-wrong at one seed), draw N cases, McNemar at 0.05, 1,000 times (seeded) | With only-A = only-B the share with p < 0.05 is at most 0.05 + 0.02 at every N; with only-A = 0.3, only-B = 0 it is above 0.99 at N = 100 | Fewer than 10 scored pairs: not drawn |
| Variance split | Outcomes y ∈ {0, 1}; per-case mean m_c over its r seeds (equal r); between = population variance of m_c; within = mean of m_c(1 − m_c); between + within = p(1 − p) | Cases [[1,1],[0,0],[1,0],[1,1],[0,1]] → 0.14 + 0.10 = 0.24 | Fewer than 2 seeds: "one seed per case: run-to-run variation was not measured" |
| Seeds-only, cases-only and both bootstrap widths | Resample seeds within each case; resample cases keeping their seeds; resample cases then seeds | Seeds-only width is 0 when every case's seeds agree | Fewer than 2 seeds or 10 cases |
| Agreement and Cohen's kappa | po = (a + d)/n; pe = ((a+b)(a+c) + (c+d)(b+d))/n²; κ = (po − pe)/(1 − pe) | [[20, 5], [10, 15]] → po 0.7, κ 0.4 | pe = 1 (one scorer said the same for all): κ "not defined", po shown |
| Self-agreement | Share of replies given the same verdict at judge seeds 1 and 2 | Counted | — |
| Order effect | For pairs (one right reply, one wrong reply, same case) asked in both orders: consistent (picked the right reply both times), picked A both times, picked B both times, picked the wrong reply both times | Counted | — |
| Optimism of choosing the best | Simulation: k prompts each with true rate p, N cases, 2,000 draws (seeded); mean of (best score − p) | k = 1 → within 0.005 of 0; grows with k (test: k = 6, N = 20, p = 0.5 is above 0.05) | k = 1: not shown |

Percentiles, rounding and the choice of the nearest-rank rule are fixed in phase 1 and
written into the code's docstring the page quotes (`CodeExcerpt`). The page shows rates to
two decimals and counts always.

### Measured, from the runs

| Shown | How | Label |
| --- | --- | --- |
| Reply, outcome per scorer | Saved reply text; the scorer's code | Measured |
| Tokens and durations | Ollama's `prompt_eval_count`, `eval_count`, `total_duration`, `load_duration`, `done_reason` | Reported by Ollama |
| Wall time per call | From sending to the last byte, in the server | Measured |
| From the saved replies | Count of calls answered from the reply store, not sent | Counted |
| Repeatability | Phase 6 (and the page's **Ask again** on any cell): the same call sent again bypassing the store, compared by SHA-256 | Measured on this computer and this Ollama version |
| Machine load | One-minute load average (`os.getloadavg`) and core count at the start and end of each run, and the other lab work in flight (an agents run, a gateway experiment) | Recorded beside every run; the page says times from a run with load above the core count are slower than this computer's best |
| Time estimate | Median wall time of this model's last 20 calls × calls not yet saved | Estimated, said so |

## The judge

**What is run.** A judge call is a model call with the judge's prompt around a reply that
is already saved and already scored by code. Judge prompts shipped (editable, at most 6):

| Id | Asks | Purpose |
| --- | --- | --- |
| `with-reference` | "Question … Reference answer … A student's reply … Is the student's final answer correct? Answer YES or NO only." | The main agreement table |
| `no-reference` | The same without the reference answer | What the judge does when it must work the answer out |
| `wrong-wording` | "… Is the student's final answer wrong? Answer YES or NO only." (verdict read inverted) | Wording effect: the same question turned round |
| `pair` | "Question … Reply A … Reply B … Which reply has the correct final answer? Answer A or B only." asked in both orders | Order (position) effect |

The judge is asked at temperature 0.7 with seeds 1 and 2 (self-agreement), `num_predict` 8,
`think: false`, `num_ctx` 4096. Judge calls go through the same reply store and plan as
scoring calls (bounded, stoppable, resumable).

**What the spike found (28 Dec, judges `qwen3:1.7b` and `qwen3:0.6b`, 40 replies from the
spike, 20 right and 20 not by the tolerant scorer, 15 pairs; verdict read as the first
standalone YES or NO in the reply).** Median judge call 0.24 s (1.7b) and 0.16 s (0.6b).

| Judge | Prompt | Code right: judge YES / NO / none | Code not right: judge YES / NO / none |
| --- | --- | --- | --- |
| qwen3:1.7b | `with-reference` | 20 / 0 / 0 | 12 / 6 / 2 |
| qwen3:1.7b | `no-reference` | 19 / 0 / 1 | 14 / 5 / 1 |
| qwen3:1.7b | `wrong-wording` (YES means "wrong") | 20 / 0 / 0 | 20 / 0 / 0 |
| qwen3:0.6b | `with-reference` | 20 / 0 / 0 | 14 / 5 / 1 |
| qwen3:0.6b | `no-reference` | 20 / 0 / 0 | 13 / 6 / 1 |
| qwen3:0.6b | `wrong-wording` | 19 / 1 / 0 | 10 / 10 / 0 |

What these 40 replies showed, and what the page may say once phase 6 has measured it again:

- **Both judges are lenient.** Given the reference answer, the 1.7b judge called 12 of 20
  wrong replies correct; it agreed with the code scorer on 26 of the 38 it gave a verdict
  on. It never called a right reply wrong.
- **Turning the question round did not turn the answer round.** Asked "is it wrong?", the
  1.7b judge said YES to all 40, right and wrong alike: it says YES, whatever the
  question. The 0.6b judge said YES to 19 of 20 right replies, so it called them wrong.
- **Asked twice, the judges disagreed with themselves.** Seeds 1 and 2 of `with-reference`:
  the same verdict on 36 of 40 (1.7b) and 35 of 40 (0.6b).
- **The verdict reader is a scorer too.** Reading only the reply's first word, as the
  spike first did, the 0.6b judge's self-agreement was 20 of 40, because it often began
  "Answer: YES". The lesson's reader is the first standalone YES or NO, and the page shows
  replies with none.
- **The order test was not shown.** Asked "which reply has the correct final answer?
  Answer A or B only", with one right and one wrong reply, neither judge chose in any of the
  30 asks; most began "Both replies …" and ran out of the 8 tokens. So the position effect
  is **not verified** on these models. Phase 2 sends the pairwise judge with Ollama's
  `format` set to a JSON schema allowing only `{"choice": "A"}` or `{"choice": "B"}` (as
  `agents/team.py` sends `JUDGE_SCHEMA`), which forces a choice; whether a forced choice
  then follows position is what phase 6 measures. If it shows nothing, the page says so
  and shows the counts.

**What the page may claim.** Only the counts of the person's own judge run, with
intervals, and the sentence each count supports. Outside findings about judges (the
glossary already names Zheng and others 2023 on position, verbosity and self-enhancement
bias) are quoted as outside claims, with the address and read date, never as what the
person's run showed **[to be read and quoted with a date]**. Verbosity and self-enhancement
are not tested here (decision 8).

## The shared pass-rate component

The lab reports "n of m" in at least the Agents lab (MCP and code mode, agents that sleep,
browser agent), the thinking lesson (146 of 200), the knowledge-base lab's retrieval
evidence and Project 2's comparisons. This lesson gives them one component and one rule.

**Server:** `modellab/evaluation/stats.py` (the functions above), importable by any
feature. **Web:** `web/src/components/PassRate.tsx` and `web/src/lib/passRate.ts`, a
TypeScript twin of `wilson` only (the other statistics stay on the server). Both read the
known values from one file, `server/modellab/evaluation/known_values.json`, which the web
copy (`web/src/lib/passRateKnownValues.json`) must equal (a drift test, as the fixtures
have).

`PassRate` takes `{right, total, repeats}`, where `repeats` says what the m were:

| `repeats` | Meaning | Shows |
| --- | --- | --- |
| `cases` | m different cases, one call each | "21 of 40 (95% interval 0.37 to 0.67)" with a link to the lesson's section 3 |
| `seeds` | One case, m calls with different seeds | "1 of 5 runs of this one task (interval for this task at these settings 0.04 to 0.62); says nothing about other tasks" |
| `same-request` | m calls of one request with the same seed | "1 of 5, the same request repeated: not independent, no interval" |

The rule this lesson writes into the guides: **an interval is shown only when the m runs
are independent draws of something; five runs that sent the same seeds are one run made
five times, and get no interval.** So the agents-that-sleep "1 of 5" (same seeds; its guide
already says it is not a pass rate) is labelled `same-request`; the MCP tab's "5 of 5" and
"0 of 5" per task (seeds 1 to 5) are `seeds`, so each gets an interval for that one task
under those settings; 5 of 5 against 0 of 5 there is a difference the exact test puts at
p = 0.0625 if the five seeds were paired, and the page says what it does not show (any task
but that one). Adoption in each other screen is its own phase (phase 7), one small change per
screen, with the guide text corrected where it now reads "n of 5" without an interval.

## Cost in time, and how a run is bounded, stopped and resumed

**Plan.** A run's plan is the product of models (≤ 2), prompts (≤ 6), cases (≤ 200) and
seeds (≤ 5), at one temperature: at most 12,000 calls by the product, but a plan is refused
above **2,000 calls** **(call; decision 6)**, with the reason and the time it would take.
The default plan (1 model, 4 prompts, 40 tuning cases, 2 seeds) is 320 calls, about 13
minutes at the spike's 2.4 s median. The plan names every call before Start, with how many
are already saved.

**Order.** Calls are made seed by seed, and within a seed case by case in a fixed shuffled
order (`random.Random(0)` over the case ids), every setting of a case one after another.
So at any moment every finished case has every setting at that seed, and the page's paired
comparisons and intervals are valid on the finished cases: the page says "on 29 of 40
cases, the ones finished so far, in a random order fixed in advance", never extrapolates,
and greys the "how many cases" panel until a setting has 10 finished cases.

**One call at a time** **(call; decision 7)**. The lab sends the next call when the last
has finished. Ollama's own parallel setting is not the lab's to change, and one call at a
time keeps each call's wall time a measurement of that call.

**The reply store (the cache).** Every reply is kept under a key: the SHA-256 of the
canonical JSON of the request body sent to Ollama (model name, the model's digest at the
run's start, `messages` exactly, `options` as sent, `think`, `format` when the pairwise
judge sends one), serialised by the gateway's rules (`agents/gateway/request.py`:
`json.dumps(sort_keys=True, separators=(",", ":"), ensure_ascii=False)`). The lesson has its
own `evaluation/request.py`, because the gateway refuses `format`; a test asserts that for
every body the gateway accepts the two keys are equal. So the key is (model, prompt, case,
seed) and every setting that changes the reply. A planned call whose key is stored is not
sent; the grid marks it "from the saved replies". The store is **not** an expiring cache:
it is the run's record (decision 5 on what this means for repeatability). Limits: 20,000
replies or 200 MiB in total, each reply at most 64 KiB; past the limit a run is refused at
its plan, with **Delete saved replies** offered (whole store, or one set's).

**Stop and resume.** **Stop** lets the call in flight finish (each call has a time limit of
120 s, from the Gateway's `upstream.send` with its watchdog), saves it, and ends the run as
`stopped`. **Resume** makes a new run with the same plan, whose saved calls are read from
the store, so it continues where the last stopped. A run left `running` by a stopped lab
reads as `interrupted` and offers Resume. Nothing is lost but the call in flight.

**What holds the model slot.** The lab has no single slot for Ollama work: the training
worker's `auxiliary_operation` lease is for native children only, and each Ollama feature
keeps its own lock (the Agents lab's `_lock`, the gateway's one experiment,
`KnowledgeService`'s work lease, `OutpostChat._custody`). The lesson does the same: an
`EvaluationLab` with one lock, held by the run's thread from Start until its last call is
saved (at most one run's length, bounded by its 2,000 calls of at most 120 s each). Before
starting it checks the others and refuses while any of them has Ollama work in flight; it
does not stop them from starting while it runs (it cannot without editing them), so each
call records whether other Ollama work was in flight when it was sent
(`other_ollama_work`, from `AgentsLab.active()`, the gateway's `busy()` and the
knowledge lease), and the grid marks those calls. Ollama decides which models stay loaded;
the lab records each call's `load_duration`.

**Machine load.** Recorded at start and end; the run refuses to start while an agents run,
an agent that sleeps, or a gateway experiment is running ("its model calls would share
Ollama with this one's"), as the gateway's experiments do, and records `other_ollama_work`
for any call that overlapped a gateway request from elsewhere.

## How it fits the architecture

### Server: `server/modellab/evaluation/` (all new)

- `cases.py`: the case and set formats; `check(set) -> Checked` with each refusal naming
  the field; `generate(template, seed, count)`.
- `fixtures/garden.json`: templates, the shipped set's generator seeds, the four starter
  prompts, the four judge prompts.
- `scorers.py`: the four code scorers and the judge verdict reader.
- `stats.py`: the statistics table above; `known_values.json`.
- `store.py`: the reply store (key, put, get, sizes, delete by set), written through
  `safefs` like every other lab write.
- `plan.py`: a run's plan, its order, its bounds and its estimate.
- `runner.py`: one run at a time in a thread named `evaluation-run`; stop; resume; machine
  load; outcomes appended to the run's `results.jsonl`.
- `judge.py`: judge plans (balanced choice of replies, both orders for pairs) on the same
  runner.
- `report.py`: everything the page shows, computed from saved results (so the page and the
  evidence file cannot disagree).
- `routes.py`: `APIRouter(prefix="/api/evaluation")`.

Shared files touched: `app.py` (router and service, stopped in `stop_services`),
`deletion_kinds.py` (kind `evaluation`: a set with its runs, or the reply store; refused
while a run is going), `reset_data.py` (`evaluation-` in `WRITER_PREFIXES`; the description
of what is removed), `storage_routes.py` (an Evaluation row: sets, runs, saved replies),
`docs/glossary.md`.

### Stored formats (under `<data>/evaluation/`)

| Path | Holds | Limits |
| --- | --- | --- |
| `sets/<id>.json` | `{v, id, name, created, cases: [{id, question, expected, kind: "number" \| "text", part: "tuning" \| "held-out", source: "generated" \| "written", edited}], prompts: [{id, system, examples: [{question, reply}]}], held_out_looks}` | ≤ 200 cases, ≤ 6 prompts, ≤ 6 judge prompts, ≤ 256 KiB; ≤ 20 sets |
| `runs/<id>/plan.json` | Models with digests, prompts by id and text hash, case ids, seeds, temperature, `num_predict`, kind (`score` or `judge`), state, started, ended, load at start and end | ≤ 2,000 calls; ≤ 200 runs |
| `runs/<id>/results.jsonl` | One line per call: case, prompt, model, seed, key, from store or sent, wall ms, Ollama's counts, `done_reason`, the outcome under each scorer | One line ≤ 4 KiB |
| `replies/<2 hex>/<key>.json` | The request's canonical bytes' SHA-256, the reply text, Ollama's reply fields, when | ≤ 64 KiB each; ≤ 20,000 or 200 MiB in all |

Changing a case or a prompt changes the request, so its old replies stop matching; they
stay in the store until deleted, and the Storage row shows their size.

### Routes

| Route | Does | Contacts Ollama |
| --- | --- | --- |
| `GET /api/evaluation` | Sets, runs, the running run, store size | No |
| `POST /api/evaluation/sets`, `PUT /sets/{id}`, `DELETE /sets/{id}` (through deletion kinds) | Make, change, delete a set | No |
| `POST /api/evaluation/sets/{id}/generate` | Generate cases from a template and seed | No |
| `POST /api/evaluation/plans` | Plan a run: calls, saved, estimate, refusals | No |
| `POST /api/evaluation/runs` | Start a planned run (202) | Yes, by the press |
| `POST /api/evaluation/runs/{id}/stop`, `/resume` | Stop; resume as a new run | Resume: yes |
| `GET /api/evaluation/runs/{id}` | State, progress, results so far | No |
| `GET /api/evaluation/sets/{id}/report?settings=…` | Every figure of sections 2 to 8 | No |
| `POST /api/evaluation/sets/{id}/held-out` | Records one look; returns the held-out results | Only if a run is started |
| `POST /api/evaluation/calls/{key}/again` | Ask one call again bypassing the store, compare bytes | Yes, by the press |

Models come from Ollama's list through the existing `installed_models` of the transport,
behind the same access rules as the Agents lab's model-calling routes.

### Web: `web/src/features/evaluation/`

`EvaluationScreen.tsx` (tabs), `Cases.tsx`, `Score.tsx` with `ResultsGrid.tsx`,
`Noise.tsx` with `IntervalChart.tsx`, `ResampleStep.tsx`, `CoinStep.tsx`, `CasesNeeded.tsx`,
`VarianceSplit.tsx`, `Judge.tsx` with `AgreementTable.tsx`, `Prompts.tsx`, `FlowDiagram.tsx`,
`evaluationApi.ts`, `evaluationWords.ts`, `evaluation.css` (`ev-` rules, tokens only),
`evaluationFixture.json` (made by the server code against a fake Ollama, with a drift test)
and `evaluationEvidence.json` (phase 6's real runs). Shared: `web/src/app/nav.ts` and
`routes.tsx` (one entry each), `web/src/features/map/patterns.ts` (an evaluation card),
the controls registry (every control on the screen), `PassRate.tsx` in
`web/src/components/`. Reused: `TableScroll` (every table and the grid), `StateViews`,
`GlossaryTerm`/`GlossedText`, `Histogram` (the 2,000 resampled pass rates, with two marked
percentiles), `LineChart` (interval width against N, and the paired power curve, with its
keyboard readout), `BarList` (the scorer table's counts), `SummaryStrip` (the run's
progress line), `VisualReading` (what, how, why, source and limits under each chart), and
`CodeExcerpt` (new excerpts `wilson`, `bootstrap`, `mcnemar`, `strict_answer_line`).
`IntervalChart.tsx` is the one new chart (a point and one or two bars per row on a 0 to 1
axis); it lives in `web/src/components/` with `PassRate` so phase 7 can use it.

Every chart has its table twin in `TableScroll` and a text summary; the grid is a real
table (`th` per row and column), navigable by keyboard, each cell's outcome in text as well
as colour; at 390 px the grid scrolls inside `TableScroll` and the page does not.

### States

Loading, empty ("No set yet: open the shipped garden set or make one"), and error with
retry for every query. Ollama not running; no model installed ("this lesson needs a chat
model in Ollama, such as `qwen3:0.6b`; the saved runs can still be read"); a model's digest
changed since a run (its replies are kept, its new calls are new); the local-only
statement not given (the transport's refusal); a plan refused (over a bound, the store
full); a run running, stopping, stopped, interrupted, failed; another lab's Ollama work
going; the held-out cases not looked at yet; too few cases or seeds for each figure (the
"Too few" column); the judge gave no verdict on some replies (counted, listed).

## Which models and data

The two models already on the machine, `qwen3:0.6b` and `qwen3:1.7b`, and any other chat
model in Ollama, including a model the person exported from the Chat lesson and imported
into Ollama. No download **(call; decision 2)**. The person's own Tiny GPT runs cannot
answer word problems and are not scored here; the thinking lesson's held-back problems
already score the Tiny GPT, and gain an interval through the shared component (phase 7).

With no Ollama or no model: the screen opens, the cases tab works, the shipped
`evaluationEvidence.json` (phase 6) shows a recorded run in every section, labelled "a
recorded run from the owner's Mac on …", and the Start buttons say why they are disabled.
Every server test runs against a fake Ollama; the one real-model test skips with a stated
reason through `server/tests/prerequisites.py`.

## Rules that bind it

- **Connecting out.** Only Start, Resume, **Check on the held-out cases** and **Ask again**
  send model calls, each by a press; opening a tab, editing, planning and reading send
  nothing. No timer sends a call.
- **Local only.** Every call goes through the transport's guards and `local_only_required`.
- **Source locks.** None of the files this design names is in a
  `runtime/*/source-hashes.json` (to be confirmed by grep in each phase; the shared files
  listed above are touched only where they are not locked). Phase 7 checks each screen it
  changes before editing it.
- **Ports.** End-to-end runs set `MODELLAB_E2E_PORT`; phase 6's real runs use a lab started
  on its own port and data folder, never 8321, 8399 or the owner's `data/`.
- **Teaching text.** British spelling, sentence case, plain words, only measured or coded
  claims; new terms in the glossary.

## Limits and failure modes

| Limit | Value | How it is checked before it is fixed |
| --- | --- | --- |
| Calls per run | 2,000 | Phase 6 measures the median call on a quiet machine; the limit keeps a run under about 90 minutes at the spike's 2.4 s |
| Per call | 120 s overall, `num_predict` 256 (128 to 512 allowed) | Spike: replies of 62 to 116 tokens median; phase 6 records how many were cut off at 256 |
| Cases per set / prompts / seeds / models | 200 / 6 / 5 / 2 | Bounded by the call limit and the grid's legibility at 390 px (phase 4 checks) |
| Reply store | 20,000 replies or 200 MiB; 64 KiB each | A 256-token reply is about 1 KiB; the bound is generous and stated |
| Bootstrap draws | 2,000; power and optimism simulations 1,000 and 2,000 | Phase 1 times the report on 200 cases × 6 prompts × 5 seeds; must be under 1 s on the Mac, or draws are reduced and the page says how many |
| Judge replies per run | 60 (× 4 judge prompts × up to 2 seeds, 15 pairs × 2 orders) | About 400 short calls |

**A busy machine** makes calls slower and the estimate wrong; it does not change outcomes,
except that a call ended by its time limit is recorded as "timed out" (not scored, counted
and listed, and retried by Resume). **Ollama stopping mid-run** ends the run as `failed`
with the calls so far kept; Resume continues. **A model removed** between runs: its plan is
refused with the name.

## Deliberately left out, and why

- **Thinking on (`think: true`).** Replies become several times longer; it would multiply
  the time and is a lesson of its own (the thinking lessons). Fixed off, said on the page.
- **Prose tasks without a checkable answer.** Then nothing measures the judge; the page says
  so in section 7 and points to the real-world guide's advice.
- **Verbosity and self-preference tests of the judge.** Possible, but not on this task
  without a second, larger model to compare (decision 8).
- **Several temperatures in one run.** One temperature per run keeps the grid readable; two
  runs can be compared as two settings.
- **Significance as a verdict.** The page shows p and intervals with what they mean; it never
  prints "significant" or "better" as a conclusion of its own.
- **Training-loss evaluation.** The Runs screen and the learning path already teach
  validation loss; this lesson links there.
- **Running calls in parallel** (decision 7).

## Risks and what a reviewer should press on

- **The spike's prompts may not separate the way the shipped prompts do.** `example-line`
  and `leaky` were not measured; phase 6 may find `example-line` removes the format effect
  entirely (good: it is the lesson) or that `leaky` does not raise its three cases (then the
  leak section says what was measured and the starter is changed before shipping).
- **The judge findings rest on 40 replies.** The leniency (12 of 20 wrong replies called
  correct) and the wording result (YES to all 40) are from one spike on a busy machine; the
  page shows only phase 6's counts with their intervals, and a reviewer should check that
  no sentence generalises beyond "on these replies, this judge".
- **Repeatability.** One of three seeded repeats of `qwen3:1.7b` differed. Press on whether
  the store may present a saved reply as "the" reply for that seed; the design says it may
  not (decision 5).
- **Independence of seeds.** Two seeds of one case are not independent of each other; the
  bootstrap resamples cases with all their seeds for that reason. Press on every figure that
  treats calls as the unit: a Wilson interval over all calls of several seeds would be too
  narrow, so Wilson is shown for one seed only and the case bootstrap for all seeds; a test
  asserts no figure counts the calls of one case as independent.
- **The statistics' own correctness.** Every formula has a known value; press on percentile
  rules, rounding, the p-value's two-sidedness, and the simulation seeds.
- **Teaching text over-claiming.** Every sentence that interprets an interval or a p must be
  one of the fixed sentences in `evaluationWords.ts`, chosen by the server's numbers, and
  each has a test of when it is chosen.
- **Time.** If phase 6 finds the median call well above 2.4 s on a quiet machine, the default
  plan shrinks (fewer prompts) rather than the cases.

## Phases

Each is one builder and one reviewer, shippable and testable alone.

1. **Statistics and scorers** (server only, no model). `stats.py`, `known_values.json`,
   `scorers.py` with the spike's reply endings as fixtures, `cases.py` and the generator.
   Tests prove every known value, the scorers' outcome on each ending, the generator's
   answers, case checks and bounds. No route.
2. **Store, plan, runner and judge** (server only). `store.py`, `plan.py`, `runner.py`,
   `judge.py`, `report.py` against a fake Ollama (scripted replies, a slow one for the time
   limit, one that dies mid-run). Tests prove: keys equal the gateway's for the same body;
   a saved call is never sent; the order makes every finished case complete; stop after the
   call in flight; resume sends only unsaved calls; restart reads `interrupted`; the bounds
   refuse; machine load recorded; no Ollama contact from planning or reading.
3. **Routes, deletion, storage, fixture** (server). `routes.py`, `app.py`, deletion kind,
   reset, Storage row, `evaluationFixture.json` and its drift test, the 3.13 suite run.
4. **The screen, first half** (web). Shell, nav, flow diagram, Cases, Score with the results
   grid and scorer table, the shared `PassRate` and its TypeScript `wilson` with the
   known-values drift test; states, keyboard, 390 px; Vitest and an end-to-end spec on a
   seeded data folder.
5. **The screen, second half** (web). Noise (sections 3 to 6), Judge, Prompts; every chart's
   table twin; the glossary entries; the end-to-end spec extended.
6. **Real runs, evidence and guide** (needs the owner's Mac quiet, Ollama with both models,
   a lab on its own port and data folder). The worked example's runs on both models, the
   judge run with both judges, the repeatability check (each model, 10 calls asked twice),
   the held-out check, the timing on a quiet machine; `evaluationEvidence.json` from the
   saved runs with a test that every figure recomputes from it; the outside sources read
   and dated (needs a networked session; otherwise those lines stay hidden and the ticket
   open for them); the guide `docs/concepts/evaluation.md`, a line in
   `docs/real-world/evaluation.md`, `docs/CURRENT-STATE.md`, README, the Map card; ledger.
7. **The other labs' "n of m"** (web and guides, one reviewer per two screens). `PassRate`
   in the MCP tab's tables (`seeds`), agents that sleep (`same-request`), the browser agent,
   the thinking lesson (`cases`), the knowledge-base lab's retrieval evidence and Project 2's
   comparison where they report counts; each guide's sentence corrected to say what the
   interval does and does not cover. Checks locks first; any locked file is reported, not
   edited.

Order: 1, 2, 3, then 4 and 5 (5 may start beside 4 once the tab outline is agreed), then 6,
then 7 (7 needs only phases 1 and 4).

## Glossary entries (when each phase ships)

New: **Test case** (case); **Tuning cases** (development set); **Held-out cases**
(the existing "Test set" entry gains a cross-reference and its "does not automatically
create" sentence is corrected when this ships); **Scorer** (code scorer); **Pass rate**;
**Confidence interval** (95% interval); **Wilson interval**; **Bootstrap** (resampling);
**Paired comparison** (discordant case); **McNemar's test** (exact paired test);
**Run-to-run variation**; **Case-to-case variation**; **Statistical power**; **Cohen's
kappa** (agreement); **Position effect** (order effect); **Leak** (data leakage, test-set
contamination). Existing, linked: LLM-as-a-judge, Evaluation set, Task evaluation, Test
set, Baseline, Seed, Temperature, Prompt, System prompt, Overfitting, Sampling with
replacement, Variance, Metric.

## Decisions taken, for the owner to overrule

1. **Where the lesson lives.** (a) A new screen, **Evaluation lab** at `/evaluation`, first
   in "Build with models"; (b) a tab in the Agents lab; (c) a course lesson only. **Taken:
   (a).** It is not about agents, the other labs will link to it, and the owner wants it to
   come first; (b) would hide it under one lab.
2. **Models.** (a) Only models already in Ollama; (b) download a larger judge. **Taken: (a)**:
   no download; the judge section says plainly that a 1.7b judge is what was tested.
3. **The shipped set's size.** (a) 40 tuning + 20 held-out generated garden problems; (b)
   100 + 50. **Taken: (a)**: a default plan of 320 calls at about 13 minutes; the "how many
   cases" section shows why 40 is too few for small differences, which is the point, and
   more can be generated.
4. **The task.** (a) Generated arithmetic word problems with a computed answer; (b) the
   knowledge-base lab's questions; (c) the agents tasks. **Taken: (a)**: exact answers,
   any number of cases, both models in the useful range (spike); (b) and (c) need retrieval
   or tools, and a case costs far more calls.
5. **What a saved reply means.** (a) The store is the record of what was replied; a saved
   call is not sent again, and the page says the model might reply differently if asked
   again, with **Ask again** to measure it; (b) never reuse a reply. **Taken: (a)**: it is
   what makes runs resumable and cheap, and the spike showed a seed usually but not always
   repeats, which the page says.
6. **Run size.** 2,000 calls per run, 200 cases, 6 prompts, 5 seeds, 2 models. **Taken** as
   starting values; phase 6 re-measures.
7. **One call at a time.** (a) Sequential; (b) a few in parallel. **Taken: (a)**: times stay
   measurements of one call, and Ollama's parallel setting is not the lab's.
8. **Judge tests.** (a) Agreement, self-agreement, order and wording; (b) also verbosity and
   self-preference. **Taken: (a)**: these can be shown on this task with these models; (b)
   needs designs of its own.
9. **The other labs.** (a) A shared component and a phase that adopts it; (b) leave their
   counts as they are. **Taken: (a)**, as a separate last phase, so the lesson ships first.
10. **No verdict words.** The page never says "significant" or "better" on its own; it gives
    p, the intervals and the fixed sentence the numbers support. **Taken.**

## What could not be established

- Every outside claim: Newcombe's paper, Wilson's, McNemar's, Zheng and others on judges,
  and any industry practice; no page was opened.
- How the starter prompts `example-line` and `leaky` score.
- Whether seeded replies repeat more often on a quiet machine, and why one `qwen3:1.7b`
  repeat differed.
- Call times on a quiet machine (the spike's machine was at load 60 to 93 on 12 cores).
- How the judge spike's findings hold over more replies and other judge prompts.
- Whether a judge forced to choose (Ollama's `format`) follows the order of the replies:
  the spike's unforced pairwise judge chose in none of 30 asks.
- Whether the verdicts that `team.py`'s judge gives in the Agents lab are as lenient as the
  spike's; this lesson does not re-measure them.
