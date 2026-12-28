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
   scorer, and test on their own machine whether the judge agrees with itself, and whether
   its verdict changes with the wording of the question or the order of two replies. The
   page shows each effect only when the person's own run shows it (design review, 28
   December 2026: the spike showed the wording effect and self-disagreement; the order
   effect is shown only on a forced choice, see "The judge").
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
| Thinking, worked steps | 200 held-back problems; "146, 196 and 194" recorded, three training seeds (`thinking/steps_recorded.json`; `docs/concepts/thinking-models.md` pinned by `test_thinking_steps.py`) | Counts over cases | An interval | Phase 7: kind `cases`, one interval per training seed (146 of 200 → 0.665 to 0.787, and seeds 1 and 2 lie outside it, which is the sentence it gains: an interval over cases says nothing about another training run) |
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
  person can see which changed. (Checked by hand in the design review: the exact two-sided
  p for 16 disagreements all one way is 2 × 0.5¹⁶ = 0.0000305.) This is also the one
  difference the spike shows to be large enough to see on 20 to 40 cases; smaller
  differences between prompts will mostly read "cannot tell" at these sizes (see section 5).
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
  large set of such cases. The formula needs only the counts." And, under it, the figure
  phase 1 computes exactly (design review, 28 December 2026: worked by the reviewer by
  summing the binomial over every k): "That 95 is an average over pass rates. With 5 to 40
  cases and a pass rate near 0 or 1, the share can be as low as 83 in 100; for pass rates
  between 0.1 and 0.9 it stays above 89 in 100 at every size from 5 to 40 cases, and above
  91 in 100 from 20 cases." (Corrected in the phase 1 review, 28 December 2026, from "above
  92 in 100 at 20", which holds at 20 cases but not at 21 to 35. The exact least coverage,
  `wilson_least_coverage`, over all rates: 0.832 at n = 5, 0.837 at n = 20 and 40, never
  below 0.8315 for n = 5 to 40; over 0.1 to 0.9: 0.891 at 5, 0.926 at 20, 0.928 at 40, and
  0.919 at 35, the least from 20 to 40. The design reviewer's grid gave 0.833, 0.852,
  0.852 and 0.892, 0.926, 0.928. `test_wilson_least_coverage_at_every_size_from_5_to_40`
  pins these; the page quotes the test's numbers.)
- **Bootstrap interval**: "We drew 40 cases from your 40, with repeats allowed, 2,000 times
  and scored each draw from the replies already saved. The middle 95% of those 2,000 pass
  rates lie in this range. It shows how much the number moves when the cases change, and it
  cannot see a failure your cases never had." The bootstrap is a picture for teaching; with
  few cases it is narrower than it should be, so no sentence on the page is chosen from a
  bootstrap interval (design review, 28 December 2026; see "Paired difference" below for a
  case where it misleads).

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
exact and the set is the same on every computer. The shipped set is 40 tuning cases
(generator seed 1) and 100 held-out (generator seed 2) **(call; decision 3, changed in the
design review of 28 December 2026 from 20 held-out: only the one chosen prompt is ever run
on the held-out cases, so 100 of them cost 100 calls at one seed, about 4 minutes, and
narrow the held-out interval from about ±0.21 at 20 cases to about ±0.10)**. The person
can edit any case, delete it, write a new one, or generate more.

The generator's rules (design review, 28 December 2026), each with a phase 1c test: every
expected answer is a whole number (so the scorers never meet 16.5 against 16.50 against
"16,5" in a generated case; written cases may still use decimals); the expected answer is
not equal to any number written in the question (otherwise "right number anywhere" passes
a reply that only repeats the question); a generated question that equals an existing one
is drawn again, not dropped, so a set always has the count asked for. The numbers are drawn
fresh, so no model can have seen these exact problems; what a model may know is the
template's kind of problem, which the page says.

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

- **First look (design review, 28 December 2026).** The tab opens on the recorded run
  (`evaluationEvidence.json`, or before phase 6 the spike's counts labelled as a busy-machine
  spike) with the scorer table first: the same replies passing 4, 12 or 40 times by three
  rules, and three of the replies on which the rules disagree. Its first button is **Score
  10 cases**: the person's chosen model, prompt `template`, the first 10 tuning cases, seed
  1, ten calls (about 30 seconds at the spike's median). So the lesson's sharpest finding is
  on screen before any long run, and then on the person's own replies within a minute. The
  full plan below is the second step.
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
- **Measures:** for each case, both outcomes at the plan's first seed. The four counts: both
  right, both wrong, only A, only B. The exact paired test's p (McNemar, below), and the
  paired interval for the difference in pass rate (Bonett and Price's, below; design
  review, 28 December 2026, replacing the paired bootstrap as the interval that chooses a
  sentence). Beside it, for contrast, the **unpaired** interval for the same two pass rates
  (Newcombe's, from the two Wilson intervals), the one you would have if each setting had
  been scored on different cases. With several seeds, each case's share of right outcomes
  per setting and the paired case bootstrap of the difference in shares are shown as well,
  labelled as a picture, never choosing a sentence.
- **The sentence** (fixed, in `passRateWords.ts`, chosen by the server): "A was right more
  often on these cases" only when the paired interval excludes zero **and** the exact
  test's p is below 0.05; "on these cases this comparison cannot tell A and B apart"
  when neither does; and when they disagree (it happens at the edge, for example 5 against
  0 disagreements: the interval excludes zero, p = 0.0625), "the interval and the exact
  test disagree: this is the edge of what these cases can show". Never "significant" and
  never "better".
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
- **A larger set, on a press (design review, 28 December 2026).** **Generate 200 tuning
  cases** and a two-prompt plan at one seed (400 calls, about 16 minutes at the spike's
  median), so the person can see a difference the 40 cases could not tell apart become
  visible, or still not. The reviewer's power simulation for the paired test: if A alone is
  right on 25% of cases and B alone on 5%, the test finds it 20% of the time at 20 cases,
  57% at 40, 79% at 60 and 96% at 100; with 15% against 5%, 3%, 17%, 33% and 55%. So at 40
  cases a format difference like the spike's (16 against 0 disagreements on 20 cases) is
  seen, and a modest one is usually not: the page says that "cannot tell" on 40 cases is
  the expected result for a modest difference, not a failure of the lesson.
- **Lands:** the number of cases needed grows with the square of how small a difference you
  want to see; pairing needs far fewer when the two settings disagree on few cases.

### 6. Run-to-run against case-to-case (`/evaluation/noise`, part 4)

- **Does:** for one setting scored at 2 or more seeds, opens the split.
- **Measures:** each case's share of right outcomes over its seeds; the cases that were
  right at every seed, wrong at every seed, and mixed; the run-to-run and case-to-case
  variances, estimated as below (corrected in the design review of 28 December 2026: the
  plain split counts part of the run-to-run noise as case-to-case); and from them the
  standard error of the pass rate now, with unlimited seeds, and with twice the cases.
  (The seeds-only bootstrap is dropped: with 2 seeds each case's redraw is one of four
  pairs, and the width it gives is too small by about half.)
- **Sees:** a strip of cases sorted by their share right, coloured by token by "always",
  "sometimes", "never"; the two variances; the three standard errors side by side, with the
  sentence the numbers support ("more seeds of these cases could narrow this to at most …;
  twice the cases would narrow it to …"), computed, not chosen by eye.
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
- **What the person's own run can and cannot show (design review, 28 December 2026).** The
  optimism of picking the best of k equally good prompts is small beside the noise at these
  sizes: the reviewer's simulation gives a mean optimism of about 0.08 for 4 prompts on 40
  cases at p = 0.5 and 0.14 for 6 prompts on 20, while one held-out pass rate on 100 cases
  moves by about ±0.10. So a drop from tuning to held-out on one run is never called
  over-fitting on the page: the tuning-against-held-out difference gets its unpaired
  (Newcombe) interval and the fixed sentence that interval supports, and the optimism is
  taught by the simulation, labelled as one. Editing prompts by hand does not change this:
  each edit is one more prompt chosen on the same 40 cases (the counter of prompts tried on
  the tuning cases is shown beside the simulation's k, so the person sees their own k grow).
  The leak table is the one direct demonstration, case by case, needing no statistics.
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

The regular expressions are fixed in phase 1c from the spike's 160 replies (kept as a test
fixture of the reply endings, not whole replies): the tests assert each ending's outcome
under each scorer. A reply cut off by `num_predict` (`done_reason: length`) is scored as it
is and flagged "cut off" in the grid.

### Statistics (`evaluation/stats.py`), each with its test value

| Figure | Formula, as computed | Known value the test checks | Too few |
| --- | --- | --- | --- |
| Pass rate | k / n over scored calls of one setting; "no answer found" counts as not right | 21 of 40 → 0.525 | n = 0: "nothing scored yet" |
| Wilson 95% interval | centre (p + z²/2n)/(1 + z²/n), half-width z·√(p(1−p)/n + z²/4n²)/(1 + z²/n), z = 1.959963984540054; low and high clamped to [0, 1] (at k = 0 and k = n the formula gives 0 and 1 exactly in arithmetic, and the clamp keeps rounding from giving −1e-17). Applied to one call per case (the plan's first seed when there are several, said under it), because calls of one case at several seeds are not independent; for all seeds together the case bootstrap below is the picture | 5/5 → 0.5655 to 1; 3/5 → 0.2307 to 0.8824; 1/5 → 0.0362 to 0.6245; 0/5 → 0 to 0.4345; 0/20 → 0 to 0.1611; 20/20 → 0.8389 to 1; 21/40 → 0.3750 to 0.6706 (shown "0.37 to 0.67": 0.37497 rounds down); 146/200 → 0.6646 to 0.7868 (all checked by the reviewer, 28 December 2026). Coverage: a test sums the binomial exactly and asserts the least coverage over p in (0, 1) at n = 5, 20, 40 (reviewer: 0.833, 0.852, 0.852; exact, as built: 0.832, 0.837, 0.837) and over p in [0.1, 0.9] (0.892, 0.926, 0.928; exact: 0.891, 0.926, 0.928, and 0.919 at n = 35), the numbers the page quotes | Computed from n = 1; shown with an interval from n = 5 (`MIN_N`, the shared rule below), counts alone below that and always beside it |
| Bootstrap interval | Resample cases with replacement (2,000 draws, `random.Random(0)`), each case contributing all its seeds' outcomes; 2.5th and 97.5th percentiles by the nearest-rank rule: with the B = 2,000 values sorted ascending as v[1..B], low = v[⌈0.025·B⌉] = v[50] and high = v[⌈0.975·B⌉] = v[1950] (design review, 28 December 2026: so two builders get the same number). Never chooses a sentence | Deterministic for a fixed input (golden test); all-right input gives 1 to 1; on 200 cases at p = 0.5 it lies within 0.02 of Wilson (tolerance stated in the test) | Fewer than 10 cases: not drawn ("too few cases to resample; the formula's interval is shown") |
| Exact paired test (McNemar) | b = only A right, c = only B right; p = min(1, 2·Σ_{i=0}^{min(b,c)} C(b+c, i)/2^{b+c}) | (6, 1) → 0.125; (2, 0) → 0.5; (5, 0) → 0.0625; (10, 4) → 0.1796; (3, 3) → 1 | b + c = 0: "the two settings agreed on every case" |
| Coin simulation | 1,000 runs of b + c fair coins (`random.Random(0)`, one `random()` < 0.5 per coin), share with min(heads, tails) ≤ min(b, c) (two-sided, as the exact test) | A golden value for (10, 4) at seed 0, and within 0.04 of the exact 0.1796 (about 3.3 standard errors of a 1,000-run share; 0.03 was 2.5, too tight for a builder's different draw order; the reviewer's draw gave 0.201) | As above |
| Paired difference and its interval (design review, 28 December 2026) | One seed, binary outcomes: d = (b − c)/n. Interval by Bonett and Price's adjusted Wald (2012 **[to be read and quoted with a date]**): p̃b = (b + 1)/(n + 2), p̃c = (c + 1)/(n + 2), d̃ = p̃b − p̃c, d̃ ± z·√((p̃b + p̃c − d̃²)/(n + 2)), clamped to [−1, 1]; the point shown is d, not d̃ | (4, 0, 40) → 0.1, −0.0154 to 0.2059; (6, 1, 40) → 0.125, −0.0162 to 0.2543; (9, 0, 40) → 0.225, 0.0737 to 0.3548; (16, 0, 20) → 0.8, 0.5025 to 0.9520; (0, 0, 20) → 0, −0.1260 to 0.1260. Coverage by simulation (seeded, 6,000 draws per point) at n = 10, 20, 40 over a grid of only-A and only-B shares: at least 0.93 (reviewer's least: 0.960, 0.953, 0.932). Corrected in phase 1: summed exactly, it is at least 0.963, 0.957, 0.939 on that grid, but off it 0.891 at n = 10 (every case a disagreement, split evenly), 0.928 at n = 20 (only B 0.2) and 0.930 at n = 40, so no page may claim 0.93 for every pair of shares. Why not the paired bootstrap: on (4, 0, 40) its percentile interval is 0.025 to 0.200, excluding zero, while the exact test gives p = 0.125; and scaling an exact interval for b of b + c covered the truth only 55% of the time when c's true share is 0 | n = 0: not shown; from n = 1 computed, shown from `MIN_N` |
| Paired difference in shares, several seeds | Mean over cases of (A's share right − B's share right); paired case bootstrap (2,000, `random.Random(0)`) | (21 − 12)/40 = 0.225 on a constructed table | Fewer than 10 cases: not drawn; never chooses a sentence |
| Unpaired interval for a difference (Newcombe) | d − √((p₁−l₁)² + (u₂−p₂)²) to d + √((u₁−p₁)² + (p₂−l₂)²), from the two Wilson intervals | 56/70 against 48/80 → 0.2, 0.0524 to 0.3339 (Newcombe 1998's worked example **[to be read and quoted with a date]**; the value is what the formula gives) | As Wilson |
| Interval width against N | Wilson width at k = round(pN) | At p = 0.5: N = 20 → 0.401, 100 → 0.192, 400 → 0.098 | — |
| Cases per setting, two separate sets | n = (z_{α/2}·√(2p̄(1−p̄)) + z_β·√(p₁(1−p₁) + p₂(1−p₂)))² / (p₁ − p₂)², p̄ = (p₁ + p₂)/2, rounded up; α = 0.05 two-sided (z_{α/2} = 1.959963984540054), power 0.8 (z_β = 0.8416212335729143); no continuity correction; assumes independent cases and a normal approximation, which the page says | 0.5, 0.6 → 388; 0.5, 0.7 → 93; 0.6, 0.8 → 82 | p₁ = p₂: "no number of cases tells two equal rates apart" |
| Paired power by simulation | From the person's pair counts (shares of both-right, only-A, only-B, both-wrong at one seed), draw N cases, McNemar at 0.05, 1,000 times (seeded) | With only-A = only-B the share with p < 0.05 is at most 0.05 + 0.02 at every N (the exact test is conservative: the reviewer's 0.10/0.10 gave 0.00 to 0.04 for N = 10 to 400); with only-A = 0.3, only-B = 0 it is above 0.99 at N = 100; with 0.25/0.05 it is between 0.50 and 0.65 at N = 40 (reviewer: 0.567) | Fewer than 10 scored pairs: not drawn |
| Run-to-run and case-to-case variance (corrected in the design review, 28 December 2026) | Outcomes y ∈ {0, 1}; only cases with all r seeds scored (r ≥ 2, equal r); N such cases; per-case share m_c; p = mean of m_c. Plain split: B = population variance of m_c, W = mean of m_c(1 − m_c), B + W = p(1 − p). But B holds part of the run-to-run noise and W underestimates it by (r − 1)/r, so the page shows run-to-run σ²_run = W·r/(r − 1) and case-to-case σ²_case = max(0, B − σ²_run/r) | Cases [[1,1],[0,0],[1,0],[1,1],[0,1]]: B 0.14, W 0.10 (sum 0.24 = 0.6 × 0.4); σ²_run 0.20, σ²_case 0.04 | Fewer than 2 seeds: "one seed per case: run-to-run variation was not measured"; fewer than 10 complete cases: counts only |
| Standard error now, with unlimited seeds, with twice the cases | SE(N, r) = √(σ²_case/N + σ²_run/(N·r)); now = SE(N, r), which equals √(B/N) exactly, the case bootstrap's picture; unlimited seeds = √(σ²_case/N); twice the cases = SE(2N, r) | Same five cases, r = 2: now 0.1673, unlimited seeds 0.0894, twice the cases 0.1183 | As above |
| Agreement and Cohen's kappa | po = (a + d)/n; pe = ((a+b)(a+c) + (c+d)(b+d))/n²; κ = (po − pe)/(1 − pe), over replies with a verdict (no-verdict replies counted apart). Both depend on the share of right replies in the sample, and the judge's sample is balanced (half right), so the page says "on a sample chosen half right, half not" and never applies them to the run's own mix | [[20, 5], [10, 15]] → po 0.7, κ 0.4; the spike's 1.7b `with-reference` table [[20, 0], [12, 6]] → po 0.684, κ 0.345 (reviewer) | pe = 1 (one scorer said the same for all): κ "not defined", po shown |
| Self-agreement | Share of replies given the same verdict at judge seeds 1 and 2, at the judge's temperature, which is said beside it (at 0.7 some disagreement is the sampling the person asked for; at 0 it measures what is left) | Counted | — |
| Order effect | For pairs (one right reply, one wrong reply, same case) asked in both orders: consistent (picked the right reply both times), picked A both times, picked B both times, picked the wrong reply both times | Counted | — |
| Optimism of choosing the best | Simulation: k prompts each with true rate p, N cases, 2,000 draws (seeded); mean of (best score − p) | k = 1 → within 0.01 of 0 (0.005 was about 2 standard errors of a 2,000-draw mean; the reviewer's draw gave −0.0011); grows with k (k = 6, N = 20, p = 0.5 is above 0.05; reviewer 0.141; k = 4, N = 40, reviewer 0.082) | k = 1: not shown |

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
  the same verdict on 36 of 40 (1.7b) and 35 of 40 (0.6b), at temperature 0.7. (Design
  review: at 0.7 this is partly the sampling asked for; the page says the temperature, and
  phase 6 also measures self-agreement at temperature 0 so the person can see what remains.)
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
- **A forced choice, eight asks (design review, 28 December 2026, load average 13 on 12
  cores).** One pair (the spike's first problem; a right reply ending "Answer: 58" and a
  wrong one ending "Answer: 60"), `format` set to a schema with `choice` in `["A", "B"]`,
  temperature 0.7, seeds 1 and 2, both orders, both judges: every one of the 8 replies was
  `{"choice": "A"}`, so in the 4 asks with the right reply second, both judges picked the
  wrong one. Ollama 0.40.16 honoured the schema on every ask. This is one pair: it shows
  the mechanism works and that a position effect is likely to appear, not its size.

**What the judge tab shows, and when (design review, 28 December 2026).** Each of the four
tests is a panel that states its counts always and its sentence only when the person's own
run supports it:

- Agreement with the code scorer: always (the table and kappa, with their counts).
- Leniency (judge YES on replies the code scorer marks not right): the count always; the
  sentence "this judge called k of m wrong replies correct" with its Wilson interval.
- Wording (`with-reference` against `wrong-wording` on the same replies): the 2×2 of
  verdicts always; "turning the question round did not turn the verdict round on k of m
  replies" only when k > 0.
- Self-agreement: the count and the judge's temperature always.
- Order: the four counts of the "Order effect" row always; "this judge picked the first
  reply in both orders on k of m pairs" only when k > 0, with its interval; otherwise "on
  these pairs the order did not change the choice". No sentence about judges in general.

**What the page may claim.** Only the counts of the person's own judge run, with
intervals, and the sentence each count supports. Outside findings about judges (the
glossary already names Zheng and others 2023 on position, verbosity and self-enhancement
bias) are quoted as outside claims, with the address and read date, never as what the
person's run showed **[to be read and quoted with a date]**. Verbosity and self-enhancement
are not tested here (decision 8).

## The shared pass-rate component

The lab reports "n of m" in at least the Agents lab (MCP and code mode, agents that sleep,
browser agent), the thinking lesson (146 of 200), the knowledge-base lab's retrieval
evidence and Project 2's comparisons, and two sibling designs of 28 December need it: agent
safety (`lab-asr.2`, asking for `rate(k, n)`, a paired comparison over shared seeds and a
rates-with-intervals chart) and distillation (`lab-asr.4`, asking for `wilson(k, n)` and a
paired difference with its interval). This lesson owns those pieces and ships them first
(phases 1 and 1b), so neither sibling needs its fallback. The contract below was written
in the design review of 28 December 2026 so the three designs agree; the siblings should
cite it and drop their fallbacks.

### Server: `modellab/evaluation/stats.py`

Standard library only, and it imports nothing else from `modellab` (a test reads its
imports), so any feature imports it without loading the lesson's runner or routes.

```python
Unit = Literal["cases", "seeds", "same-request"]
MIN_N = 5                      # the shared rule: an interval is shown from 5 units
Z95 = 1.959963984540054        # NormalDist().inv_cdf(0.975)

def wilson(k: int, n: int, level: float = 0.95) -> tuple[float, float]:
    """Wilson score interval, clamped to [0, 1]. ValueError if n < 1 or k not in 0..n."""

@dataclass(frozen=True)
class Rate:
    k: int; n: int; unit: Unit
    rate: float | None          # None when n == 0
    low: float | None; high: float | None   # None when not shown
    shown: bool                 # whether an interval may be drawn
    reason: Literal["nothing-scored", "too-few", "same-request"] | None
    method: str = "wilson"

def rate(k: int, n: int, *, unit: Unit = "cases", level: float = 0.95) -> Rate: ...

@dataclass(frozen=True)
class Paired:
    n: int; both_right: int; only_a: int; only_b: int; both_wrong: int
    difference: float | None    # (only_a - only_b) / n
    low: float | None; high: float | None   # Bonett and Price, clamped to [-1, 1]
    p_exact: float | None       # McNemar's exact two-sided p; 1.0 when only_a + only_b == 0
    shown: bool
    verdict: Literal["a-more", "b-more", "cannot-tell", "edge", "too-few", "same-request"]
    method: str = "bonett-price"

def paired(a: Sequence[bool], b: Sequence[bool], *, unit: Unit = "cases",
           level: float = 0.95) -> Paired:
    """a[i] and b[i] are the same unit (one case, or one seed of one task) under two settings.
    ValueError if the lengths differ. verdict: a-more or b-more only when the interval
    excludes zero and p_exact < 0.05; edge when exactly one of the two holds."""

def mcnemar_exact(only_a: int, only_b: int) -> float: ...
def newcombe(k1: int, n1: int, k2: int, n2: int, level: float = 0.95) -> tuple[float, float, float]:
    """Unpaired difference p1 - p2 and its interval from the two Wilson intervals."""
def bootstrap_rate(outcomes: Sequence[Sequence[bool]], *, draws: int = 2000, seed: int = 0
                   ) -> tuple[float, float] | None:
    """outcomes[c] are case c's outcomes at its seeds. None below 10 cases."""
def paired_bootstrap(a: Sequence[Sequence[bool]], b: Sequence[Sequence[bool]], *,
                     draws: int = 2000, seed: int = 0) -> tuple[float, float, float] | None: ...
```

The rest of the statistics table (power, variance, kappa, optimism) are in the same module
but are the lesson's own; siblings use `rate`, `paired` (or, as built, `paired_counts`
from four counts and `paired_shared` over the keys both settings have), `wilson`, and agent
safety's `paired_power` beside a "cannot tell". Mapping
to what the siblings asked for: agent safety's `rate(k, n, level)` is `rate` (its `shown`
and the threshold are here, `MIN_N`); its `paired(a, b)` is `paired` (`b`, `c` are
`only_a`, `only_b`); its "say lower only when the interval excludes zero" becomes "only when
`verdict` is `a-more` or `b-more`". Distillation's `wilson(k, n, confidence)` is `wilson`;
its `paired_difference(a_right, b_right, *, seed, resamples)` is `paired(...)` read as
`(difference, low, high)`, with no seed because the interval is a formula.

### Web: `web/src/components/` (the shared layer, no new folder)

There is no `web/src/lib/` in the app, and a fifth top-level folder would sit outside the
four layers `docs/architecture.md` names, so everything shared lives in `components/`.
Because it is a shared layer, any feature imports it directly and
`web/src/importBoundaries.test.ts` is satisfied without a feature index; in turn none of
these files may import a feature (so the sentences live here, not in
`features/evaluation/`).

```ts
// passRate.ts
export type Unit = "cases" | "seeds" | "same-request";
export const MIN_N = 5;
export function wilson(k: number, n: number): { low: number; high: number };
export function rate(k: number, n: number, unit: Unit): {
  k: number; n: number; unit: Unit; rate: number | null;
  low: number | null; high: number | null; shown: boolean;
  reason: "nothing-scored" | "too-few" | "same-request" | null;
};
export type PairedVerdict = "a-more" | "b-more" | "cannot-tell" | "edge" | "too-few" | "same-request";

// passRateWords.ts: the fixed sentences, by unit and verdict (the only place they are written)

// PassRate.tsx: inline text, not a chart
type PassRateProps = {
  right: number; total: number; unit: Unit;
  of: string;                                  // what one unit is: "case", "run of this task", "problem"
  interval?: { low: number; high: number; method: string }; // the server's, when it sent one
  explain?: boolean;                           // link to /evaluation/noise (default true)
};

// IntervalChart.tsx: a point and one or two bars per row, with its TableScroll twin
type IntervalRow = {
  id: string; label: string; value: number;
  low: number | null; high: number | null;     // null: the point and "no interval", in words
  second?: { low: number; high: number; label: string };   // a second method's bar
  right?: number; total?: number;              // counts, shown in the row and the twin
  note?: string;
};
type IntervalChartProps = {
  rows: IntervalRow[];
  domain: "rate" | "difference";               // 0 to 1, or -1 to 1 with a marked zero
  caption: string; valueLabel: string; source: string;
};
```

`passRate.ts` is a TypeScript twin of `wilson` and `rate` only; every other statistic is
computed on the server and sent. Both sides read their test values from one file,
`server/modellab/evaluation/known_values.json`, which the web copy
`web/src/components/passRateKnownValues.json` must equal (a server drift test, as the
fixtures have). `PassRate` uses `interval` when the server sent one and its own `wilson`
otherwise, and a test asserts the two agree on the known values.

| `unit` | Meaning | Shows |
| --- | --- | --- |
| `cases` | m different cases, one call each | "21 of 40 cases (95% interval 0.37 to 0.67)" with a link to the lesson's section 3 |
| `seeds` | One task, m calls with different seeds | "1 of 5 runs of this one task (interval for this task at these settings 0.04 to 0.62); says nothing about other tasks" |
| `same-request` | m calls of one request with the same seed | "1 of 5, the same request repeated: no interval" |

### The rule for when no interval may be shown

Written into `passRateWords.ts`, the guide `docs/concepts/evaluation.md` and each adopting
screen, and tested through `rate` and `paired`:

1. **Nothing scored** (n = 0): the count only ("nothing scored yet").
2. **The same request repeated** (`same-request`): never an interval. The agents-that-sleep
   runs sent seed 1 for the message and seed 2 for the timer every time, and still differed
   (1 of 5): that spread is Ollama's own nondeterminism, not draws from the settings'
   distribution, and nothing says what an interval over it would cover.
3. **Fewer than `MIN_N` = 5 units**: counts only. (The lesson's own worked panel, 5 of 5
   against 3 of 5, sits exactly at the threshold.)
4. **Units that are not independent** are not passed as units: several seeds of one case
   are one case (`rate` takes one outcome per unit; the lesson's report has a test that no
   figure counts the calls of one case as independent).
5. **What the interval covers is said every time**: cases drawn the same way, or seeds of
   this one task. An interval over cases says nothing about another training run. The
   thinking lesson shows why: answer-only seed 0 got 146 of 200, Wilson 0.665 to 0.787,
   and seeds 1 and 2 got 196 and 194 of 200, far outside it; its adoption (phase 7) shows
   one interval per training seed and that sentence.

A difference between two settings uses `paired` when they share units, and `newcombe`
otherwise; never two overlapping or non-overlapping single intervals read by eye. On the
MCP tab, 5 of 5 against 0 of 5 over the same seeds 1 to 5 gives `only_a` 5, `only_b` 0:
exact p = 0.0625, Bonett and Price 0.196 to 1, so the verdict is `edge`, and the page says
what it does not show (any task but that one).

## Cost in time, and how a run is bounded, stopped and resumed

**Plan.** A run's plan is the product of models (≤ 2), prompts (≤ 6), cases (≤ 200) and
seeds (≤ 5), at one temperature: at most 12,000 calls by the product, but a plan is refused
above **2,000 calls** **(call; decision 6)**, with the reason and the time it would take.
The default plan (1 model, 4 prompts, 40 tuning cases, 2 seeds) is 320 calls, about 13
minutes at the spike's 2.4 s median (320 × 2.4 s = 768 s, checked in the design review). The
plan names every call before Start, with how many are already saved. The largest plan is
2,000 calls: 80 minutes at 2.4 s, 103 minutes at `qwen3:1.7b`'s 3.1 s; the plan states its
own figure, never "under 90 minutes" as a rule (design review, 28 December 2026).

**The estimate (design review, 28 December 2026).** The median wall time of the last 20
calls of the same model **and the same kind** (`score` at its `num_predict`, or `judge`),
since a judge call of 8 tokens takes a tenth of a scoring call; times calls not yet saved.
While a run goes, the remaining time is recomputed from this run's own finished calls once
there are 5, and the progress line shows elapsed time, calls done and the estimate, with
the load average when it is above the core count.

**A run that stops answering.** Three calls in a row that end `timed_out` or
`not_answering` end the run as `failed` ("Ollama stopped answering: 3 calls in a row"),
with Resume offered. So the lock is held at most one run's calls, and a machine too busy to
answer frees it within about 6 minutes (3 × 120 s), not after hours of time-outs.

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
`Noise.tsx`, `ResampleStep.tsx`, `CoinStep.tsx`, `CasesNeeded.tsx`,
`VarianceSplit.tsx`, `Judge.tsx` with `AgreementTable.tsx`, `Prompts.tsx`, `FlowDiagram.tsx`,
`evaluationApi.ts`, `evaluationWords.ts`, `evaluation.css` (`ev-` rules, tokens only),
`evaluationFixture.json` (made by the server code against a fake Ollama, with a drift test)
and `evaluationEvidence.json` (phase 6's real runs). Shared: `web/src/app/nav.ts` and
`routes.tsx` (one entry each), `web/src/features/map/patterns.ts` (an evaluation card),
the controls registry (every control on the screen), and, from phase 1b, `passRate.ts`,
`passRateWords.ts`, `PassRate.tsx`, `IntervalChart.tsx` and `passRateKnownValues.json` in
`web/src/components/` (the contract under "The shared pass-rate component"). Reused: `TableScroll` (every table and the grid), `StateViews`,
`GlossaryTerm`/`GlossedText`, `Histogram` (the 2,000 resampled pass rates, with two marked
percentiles), `LineChart` (interval width against N, and the paired power curve, with its
keyboard readout), `BarList` (the scorer table's counts), `SummaryStrip` (the run's
progress line), `VisualReading` (what, how, why, source and limits under each chart), and
`CodeExcerpt` (new excerpts `wilson`, `bootstrap`, `mcnemar`, `strict_answer_line`).
`IntervalChart.tsx` is the one new chart (a point and one or two bars per row on a 0 to 1
axis, or −1 to 1 for a difference); it lives in `web/src/components/` with `PassRate` so
the sibling lessons and phase 7 can use it.

**The flow diagram (design review, 28 December 2026).** The shared run-driven flow
component is owned by the flow-diagrams design (`lab-e5i`,
`2026-12-28-flow-diagrams-design.md`, `web/src/components/processFlow/`), which already
lists an evaluation run as one of its uses. `FlowDiagram.tsx` here is an adapter onto it
when it has merged by phase 4 (the run's `stages` in its shape: plan, calls with `rounds`
= cases, scorers as `fanOut: "all"`, counts, intervals); if it has not, phase 4 draws the
static plan diagram with the existing illustration pattern and a later small phase moves it
onto the shared component. This design does not build a second flow component.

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
| Calls per run | 2,000 | Phase 6 measures the median call on a quiet machine; at the spike's medians the largest run is 80 minutes (0.6b) to 103 minutes (1.7b), stated in the plan |
| Time-outs in a row | 3, then the run ends `failed` | Phase 2's fake Ollama tests it; phase 6 records how many time-outs a busy machine gave |
| Per call | 120 s overall, `num_predict` 256 (128 to 512 allowed) | Spike: replies of 62 to 116 tokens median; phase 6 records how many were cut off at 256 |
| Cases per set / prompts / seeds / models | 200 / 6 / 5 / 2 | Bounded by the call limit and the grid's legibility at 390 px (phase 4 checks) |
| Reply store | 20,000 replies or 200 MiB; 64 KiB each | A 256-token reply is about 1 KiB; the bound is generous and stated |
| Bootstrap draws | 2,000; power and optimism simulations 1,000 and 2,000 | Phase 2 times the report on 200 cases × 6 prompts × 5 seeds; must be under 1 s on the Mac, or draws are reduced and the page says how many |
| Judge replies per run | 60 (× 3 single-reply judge prompts × 2 seeds = 360, plus 15 pairs × 2 orders × 2 seeds = 60) | 420 short calls per judge model, about 2 minutes at the spike's 0.24 s (design review: the arithmetic) |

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
  one of the fixed sentences in `passRateWords.ts` (shared) or `evaluationWords.ts` (this
  lesson's own), chosen by the server's numbers (`Rate.reason`, `Paired.verdict`), and each
  has a test of when it is chosen. No sentence is chosen from a bootstrap interval.
- **Builders of phase 1, watch (design review, 28 December 2026).** The paired verdict is the
  contract the siblings' words depend on: test it exhaustively over small tables, not on a
  few examples. Clamp every interval. Keep `stats.py` free of `modellab` imports. Do not
  reintroduce a percentile bootstrap as the paired interval.
- **Time.** If phase 6 finds the median call well above 2.4 s on a quiet machine, the default
  plan shrinks (fewer prompts) rather than the cases.

## Phases

Each is one builder and one reviewer, shippable and testable alone.

1. **The shared statistics** (server only, no model; design review, 28 December 2026:
   split so the piece the sibling lessons need merges first and small). `stats.py` with the
   public functions of "The shared pass-rate component" exactly, `known_values.json`. Tests
   prove every known value in the statistics table; Wilson's clamp and its exact coverage
   figures; Bonett and Price's coverage by seeded simulation (at least 0.93 at n = 10, 20,
   40 on the stated grid); `paired`'s verdict over every (only A, only B) with n ≤ 40 against
   its rule (interval and exact test both, or `edge`); `rate` and `paired` refusing
   `same-request` and below `MIN_N`; the nearest-rank percentiles on a hand-made list; the
   module importing only the standard library. No route.

   **As built (28 December 2026).** `server/modellab/evaluation/stats.py`,
   `known_values.json` and `server/tests/test_evaluation_stats.py`. The contract's names
   and shapes are unchanged. Added beside them: `interval_reason(n, unit)` (the rule, which
   `rate` and `paired` call), `paired_counts(both_right, only_a, only_b, both_wrong)` (for
   callers holding counts, such as the embeddings lab's wins and losses), `bonett_price`,
   `bootstrap_rates` (the 2,000 values for the histogram), `nearest_rank`,
   `coin_simulation`, `wilson_width`, `wilson_coverage`, `wilson_least_coverage`,
   `cases_needed`, `paired_power`, `variance_split`, `agreement`, `optimism`, `z_value`.
   Decisions: when `shown` is false, `Paired.low`, `high` and `p_exact` are None (as
   `Rate.low` and `high` are); a paired table of 0 units has verdict `too-few`; `rate`'s
   `reason` puts nothing scored before same-request. Self-agreement and the order effect
   are plain counts and are left to phase 2's report. Corrections found while building:
   (1) `NormalDist().inv_cdf(0.975)` is 1.9599639845400534, one unit in the last place from
   `Z95`; the module uses the constant. (2) Wilson's least coverage over (0, 1) is an
   infimum approached just outside an interval's end, and is 0.832, 0.837 and 0.837 at
   n = 5, 20 and 40, not 0.833, 0.852, 0.852 (a grid missed those points); over [0.1, 0.9]
   it is 0.891, 0.926, 0.928. The page's "as low as 83 in 100" and "above 89 … above 92"
   still hold. (3) Bonett and Price's coverage is summed exactly over every table instead
   of simulated: on the reviewer's grid it is at least 0.963, 0.957 and 0.939 at n = 10, 20
   and 40, but off that grid it falls below 0.93 (0.891 at n = 10 with every case a
   disagreement split evenly; 0.928 at n = 20 with only B 0.2), so the page may not claim
   0.93 for every pair of shares. (4) In no table of 5 to 200 cases is the exact p below
   0.05 while the interval holds zero, so `edge` always means "the interval excludes zero,
   the exact test does not reach 0.05". The Bonett and Price paper was not read (no
   networked session); its line stays marked.
1b. **The shared display** (web only; may run beside 1c and 2 once 1 has merged).
   `passRate.ts`, `passRateWords.ts`, `PassRate.tsx`, `IntervalChart.tsx`,
   `passRateKnownValues.json` in `web/src/components/`, and the server drift test that the
   two known-values files are equal. Vitest: `wilson` and `rate` on the known values; every
   unit and verdict's sentence; `IntervalChart` on both domains with its table twin, rows
   without an interval, keyboard and 390 px; `importBoundaries.test.ts` unchanged. This is
   what agent safety's and distillation's screens import, so it ships before either of
   their screen phases.

   **As built (28 December 2026, built beside phase 1, not yet reviewed).**
   - `passRate.ts` is **`passRateStats.ts`**: beside `PassRate.tsx` the design's name
     differs only in case, and on the Mac's case-insensitive disk an import of
     `./PassRate` found it instead of the component. Its exports are the contract's:
     `Unit`, `MIN_N`, `Z95`, `wilson(k, n) -> { low, high }` (RangeError when n < 1 or k is
     not a whole number in 0..n; ends exactly 0 and 1 at k = 0 and k = n), `rate(k, n,
     unit) -> Rate` (the rule in the order nothing scored, same request, fewer than
     `MIN_N`), `RateReason`, `PairedVerdict`.
   - `PassRate` props as the contract: `right`, `total`, `unit`, `of` (singular; the
     plural is made from its first word), `interval?: { low, high, method }`, `explain?`
     (default true). The rule wins over a sent interval (none below `MIN_N` or for
     `same-request`). Until the evaluation screen exists, `explain` links "95% interval"
     to the glossary's Confidence interval entry, not to `/evaluation/noise`; phase 4
     moves the link. Counts that cannot be a pass rate are said in words, not thrown.
   - `IntervalChart` props as the contract (`rows`, `domain`, `caption`, `valueLabel`,
     `source`; `IntervalRow` unchanged). It draws what it is given: null `low`/`high` is
     the dot alone, "no interval" and the row's `note`. Added beside it, not changing the
     contract: `rateRow({ id, label, right, total, unit, of, interval? })`, which builds a
     row with the rule applied and the reason as the note (null for nothing scored). The
     plot is one tab stop: arrow keys, Home and End move a polite read-out from row to row;
     the key names each mark in words; the `TableScroll` twin carries every value; rows
     stack at narrow widths and large text (a container query in rem).
   - `passRateWords.ts` exports `formatRate`, `formatDifference`, `plural`,
     `passRateWords`/`passRateText`, `afterCount`, `reasonSentence(reason, of)` and
     `pairedWords(verdict, { a, b, unit, of })`. The a-more sentence reads "On these cases,
     A was right more often than B. That is these cases only; …", so a lower-case setting
     name never starts a sentence.
   - `passRateKnownValues.json` holds `z95`, `min_n`, `tolerance`, `wilson`, `rate` and
     `paired` rows (the design's values to four decimals). Phase 1 was built at the same
     time, so whether its `known_values.json` has the same shape is not known:
     `server/tests/test_pass_rate_known_values.py` skips its equality test until
     `stats.py` is in the tree, then requires the two files to be equal. When they merge,
     copy the server's file over the web copy and adjust the two web tests that read it.
   - Glossary: Confidence interval (95% interval), Wilson interval, McNemar's test (exact
     paired test, exact test), Paired comparison (discordant case).
   - No screen draws it yet, and no browser test does. It was drawn once in a temporary
     page (removed) at 390 and 1440 px, in both themes, with the suite's wider text and at
     twice the text size: no page scroll and no overlapping ticks.
1c. **Scorers and cases** (server only, no model). `scorers.py` with the spike's reply
   endings as fixtures, `cases.py` and the generator. Tests prove the scorers' outcome on
   each ending, the generator's rules (whole-number answers, answer not in the question,
   redraw on a duplicate, the same set on every computer), case checks and bounds.

   **As built (28 December 2026).** `server/modellab/evaluation/scorers.py`, `cases.py`,
   `fixtures/garden.json`; tests `test_evaluation_scorers.py`, `test_evaluation_cases.py`
   and the fixture `server/tests/fixtures/evaluation_spike_endings.json` (the last line of
   each of the spike's 160 replies, 108 different, with each scorer's outcome). Applied to
   the spike's whole replies (in the session's scratch folder, not kept), the scorers give
   the spike table exactly: 0/19/32, 0/8/33, 4/12/40, 21/21/21. Outcomes are `right`,
   `wrong-answer`, `no-answer`; the judge reader gives `no-verdict` for none; `score(reply,
   expected, kind)` gives None for a scorer that does not apply (exact text on a number
   case, the three number scorers on a text case). "Answer:" is matched as the prompts
   write it (a lower-case "answer:" is not read); the tolerant line reads "Answer: 58
   litres". Templates: `one-step` (61 usable questions only, see the review below), `two-steps`,
   `two-steps-removed` (the spike's); litres are drawn from 0.5, 1.5, 2 and 3 (not the
   spike's 1, which reads "1 litres") and plants that died from 2 to 5 (no "1 plants
   died"); a draw whose answer is not whole is drawn again. The shipped set uses the
   spike's template only, for both parts, so its difficulty is the one the spike
   measured; its questions and answers are pinned by a SHA-256 test. `generate` takes
   `existing=` (the set's questions) and returns cases without id or part; the shipped
   ids are `t001`… and `h001`…. Bounds this phase chose: ids 1 to 64 of `[a-z0-9-]`, a
   name up to 80 characters, a system text up to 4,000, up to 10 worked examples per
   prompt with replies up to 4,000. The judge prompts are the spike's, word for word,
   with named fields; where a set keeps its own judge prompts (at most 6) is left to
   phase 2's judge plan.

   **Review of phases 1, 1b and 1c (28 December 2026, one reviewer, the three branches
   merged into one).** Checked: `stats.py` against a third route (Wilson by bisection on the
   score test at 3 of 10, 0 of 5, 21 of 40 and 146 of 200; the exact p as fractions, 4
   against 0 → 1/8 and 9 against 2 → 67/1024; Bonett and Price for 7 and 2 of 40 in
   fractions), all equal; the exhaustive verdict test's reference really is another method
   (an interval in exact fractions and 40-digit decimals, and the exact p as the sum of
   every split no more likely than the one seen); the two sides apply the rule in the same
   order. Changed: (1) `known_values.json` is the source and
   `server/tests/test_pass_rate_known_values.py` copies it byte for byte to the web
   (`MODELLAB_WRITE_PASS_RATE_KNOWN_VALUES=1`), failing when they differ, as the gateway
   and edge fixtures do; it gained the web's two extra `rate` rows (0 of 0 repeats is
   nothing scored; 4 of 4 seeds is too few) and the third-route values (3 of 10, 9 against
   2, the tables 9 and 2 and 7 and 2 of 40, the first an `edge`); the web tests check every
   `rate` row's ends against the file. (2) The Wilson coverage sentence above was corrected
   (above 92 in 100 is not true from 21 to 35 cases). (3) `paired_shared(a, b)` pairs two
   mappings over the keys both have (agent safety's "over seeds where both conditions
   have an included run"). (4) `variance_split([])` says too few, not one seed. (5) The web
   gained the `Paired` type (the server's dataclass as JSON), `pairedRow` for a difference
   chart, `pairedCounts` ("Of 40 cases, steps alone was right on 4 and template alone on
   0.") and an `outcome` word in `PairedNames` (default "right"; agent safety's
   "steered"). (6) The prompts `example-line`, `steps` and `leaky` write "Answer: 42", and
   the shipped set had 42 as the answer of `t008` and `h064`, so a model copying the
   example line was right there by every scorer; the generator now draws again when the
   answer is a number in a starter prompt's system text (`prompt_numbers()`), the shipped
   set's pin changed, and `one-step` has 61 usable questions. (7) `evaluation` joined the
   teaching packages of `test_docs.py` (docstrings, no black boxes).
2. **Store, plan, runner and judge** (server only). `store.py`, `plan.py`, `runner.py`,
   `judge.py`, `report.py` against a fake Ollama (scripted replies, a slow one for the time
   limit, one that dies mid-run). Tests prove: keys equal the gateway's for the same body;
   a saved call is never sent; the order makes every finished case complete; stop after the
   call in flight; resume sends only unsaved calls; restart reads `interrupted`; the bounds
   refuse; machine load recorded; no Ollama contact from planning or reading.

   **As built (28 December 2026, not yet reviewed).** `server/modellab/evaluation/`
   `request.py`, `store.py`, `plan.py`, `runner.py`, `judge.py`, `report.py`; tests
   `test_evaluation_store.py`, `_plan.py`, `_runner.py`, `_judge.py`, `_report.py`, all
   against `tests/fakes/ollama.py` (`FakeOllama` in an `httpx.MockTransport`) and, for the
   time limit through a real socket and the Gateway's watchdog, `tests/ollama_loopback.py`.
   Nothing is wired into `app.py` yet, so nothing starts a run; no `MODELLAB_*` variable
   was added.
   - **Request and key.** A scoring body is the system text, each worked example as a user
     and an assistant turn, then the question; `think: false`; options `num_ctx` 2048,
     `num_predict` (256, or 128, 384, 512), `seed`, `temperature`. A judge body is one user
     turn, `num_ctx` 4096, `num_predict` 8, and for the pair prompt `format` =
     `request.PAIR_SCHEMA`. `request.key` follows `gateway/request.py`'s rules with `format`
     added; a test asserts equal keys and equal bytes for every starter prompt × seed ×
     temperature body the gateway accepts, and for hand-made ones (`{}` against no
     options, `1` against `1.0`).
   - **Store.** One file per reply as the table above says, `{v, key, model, digest, reply,
     reply_sha256, fields, wall_ms, at}`, written whole and durably through `safefs`; a
     temporary file a crash left is removed when the store next counts itself (a scan on
     first use, then kept in memory); a file that is not JSON, names another key, or whose
     text no longer matches its SHA-256 is not used, so the call is sent again and
     replaces it; a link is never followed. `put` answers `kept`, `too-large` (64 KiB) or
     `full`. Decision: the plan refuses when its unsaved calls would pass 20,000 replies or
     the store is already at 200 MiB (it does not guess reply sizes); a reply that would
     pass 200 MiB mid-run is scored, not kept, and ends the run `failed` with Resume
     offered. `delete(keys)` and `clear()`; "one set's replies" are the keys in that set's
     runs' results, which phase 3's deletion kind gathers.
   - **Plan.** `plan.make(set, spec, digests, store, timings)`; spec `{kind: "score",
     models, prompts, seeds, temperature, cases: "tuning" | "held-out" | "both" | [ids],
     first?, num_predict?}` (`first` is "Score 10 cases": the first n of the part in the
     set's order). Planning sends nothing: it takes the digests last listed. **Start lists
     the models again** (by the press) and plans with the digests now, so a model Ollama
     no longer lists is refused by name and a changed digest makes new calls. `summary()`
     gives calls, saved, to send, the estimate (or "not known") and every refusal by field.
   - **The leak rule.** `plan.leaks` refuses a number case whose answer is a number in the
     system text of a prompt in the plan (the phase 1 review's 42), naming the case and the
     prompt, for any set loaded, written or edited; the shipped set has none (tested). The
     worked examples are not checked: the `leaky` prompt's leak there is the lesson.
   - **The model slot.** Checked in the code: there is no lab-wide slot (the training
     worker's `auxiliary_operation` lease is for native children; the knowledge-base work
     lease is that lab's own and covers all its work, not only its Ollama calls).
     `runner.ollama_work(...)` reads each feature's own accessor: `AgentsLab.active()`,
     `ActorHost.held()`, `Gateway.busy()`, the gateway experiments' `running()`,
     `KnowledgeService.busy()` and `OutpostChat.active()` (the last three beyond the
     design's list, so a Recorder comparison or a knowledge-base answer also refuses a
     start). Phase 3 passes it as `others`. Each sent call records `other_ollama_work`.
   - **Runner.** As the design states, plus: calls that end `refused`, `server_error`,
     `too_large` or `bad_reply` are recorded and not scored, and do not count toward the
     three in a row; a call read from the store has `wall_ms` null; `results.jsonl` lines are
     appended without an fsync each (the reply itself is durable, and a line a crash lost
     is read from the store by Resume); at most 200 runs are kept, refused at Start, never
     trimmed. Resume plans again from the set as it is now, with the same settings. The
     thread is named `evaluation-run`; `evaluation-` joins `reset_data.WRITER_PREFIXES` in
     phase 3 with the wiring.
   - **Judge.** Spec `{kind: "judge", source_run, model, prompts?, replies? (2 to 60),
     pairs? (0 to 15), seeds? ([1, 2]), temperature? (0.7), sample_seed? (0)}`. A set may
     keep its own `judge_prompts` (at most 6, `{id, kind, inverted, text}`, checked by
     `judge.check_prompts`, which `cases.check` calls since the review); without them the four shipped ones are used. Pairs come from
     cases with a right and a not-right reply (tolerant scorer) anywhere in the run, so the
     two replies may be of different prompts or seeds. The judged sample may hold two
     replies of one case (two prompts); the page's unit for its rates is replies.
   - **Report.** `score_report(set, [(record, lines)…], scorer="tolerant", focus=(),
     simulations=True)` and `judge_report(record, lines, judge_prompts)`. A setting is
     model, prompt and temperature; every interval takes one outcome per case at the
     setting's smallest seed, over the cases every setting has finished (a test asserts
     `n` is cases, not calls, at three seeds). Text cases are scored by exact text whatever
     number scorer is chosen. The bootstrap with its 2,000 values, the paired case
     bootstrap, the coin runs and the power curve are made only for the (up to two) settings
     in `focus`; optimism only with `simulations`. Judge statements are ids with their
     counts (`lenient`, `self-disagreement`, `wording-not-turned`, `first-both`,
     `second-both`, `order-unchanged`), each only when the counts show it; the wording test
     pairs an inverted prompt with the plain one that has the same `{reference}`. Measured
     on the owner's Mac at a load average of about 50 on 12 cores: 200 cases × 6 prompts × 5
     seeds with two settings in focus, 0.66 to 0.89 s, inside the design's 1 s, so no draws
     were reduced (a quiet machine was not available to measure).
   - **Review of phase 2 (28 December 2026, a second agent).** Changed: (1) the plan
     refuses more than one setting (model × prompt) on any held-out case (`held_out_rule`),
     as the design says only the chosen prompt is run there, and the report makes every
     comparison, interval, picture and the optimism on the **tuning** cases every compared
     setting finished, the held-out cases only in `parts` and `held_out`; before, a run of
     `cases: "both"` with six prompts compared (and so let a choice be made) on held-out
     cases. (2) A line counts only while it is a result of the set as it is now
     (`plan.current`: the set would send its key now, and the case's expected answer is the
     one it was scored against; lines record `expected`); stale lines are counted per run
     and never scored, and the judge sample leaves them out. (3) A setting is model **with
     its digest**, prompt, temperature and `num_predict`: a model pulled again under its name
     no longer merges with the first. (4) The bootstrap, variance split and paired shares
     are on the finished cases, as the Wilson interval beside them. (5) Seeds run smallest
     first, so a stopped run holds the report's seed. (6) Three **sent** calls in a row
     that do not end `ok`, of any kind, end the run `failed` (`evaluation_calls_failing`
     unless all three were time-outs or not answering): a model removed mid-run answered 404
     at once and the run ended `complete` with nothing scored. (7) Other Ollama work is
     asked at the send and at the reply; `shutdown()` refuses every later start
     (`evaluation_closed`). (8) A judge prompt's field may not carry a format or conversion.
     (9) `score_report(..., settings=)` keeps only the settings named. The one outcome per
     case is the setting's smallest seed (not a majority or "any right"), so each interval is
     over cases at that seed; the page must say so. The finished cases of a stopped run are
     the first of an order shuffled in advance, a random part of the planned cases.
   - **Left to phase 3 and later**: routes, `app.py` wiring and `stop_services` (the lab has
     `shutdown()`), set storage (`sets/<id>.json`) and `held_out_looks`, the deletion kind,
     reset prefix, Storage row, the fixture; **Ask again**; the one-resample step-through and
     cases needed for typed rates (both straight from `stats.py` in a route).
3. **Routes, deletion, storage, fixture** (server). `routes.py`, `app.py`, deletion kind,
   reset, Storage row, `evaluationFixture.json` and its drift test, the 3.13 suite run.

   **As built (28 December 2026, reviewed the same day; the review's changes are below).** New: `sets.py` (`SetStore`),
   `views.py` (what each route answers), `routes.py`, `deletion_kind.py`; changed:
   `runner.py`, `store.py`, `plan.py`, `judge.py`, `report.py`, `cases.py`, `app.py`,
   `reset_data.py`, `deletion_kinds.py`. Tests: `test_evaluation_sets.py`,
   `test_evaluation_routes.py`, `test_evaluation_fixture.py` and additions to the phase 2
   files.

   *Routes* (all under `/api/evaluation`; the routes take ids only, never a set or a run's
   lines; "page" means `Depends(hosts.require_page)`, the header only the lab's page sends):

   | Route | Answers | Sends to Ollama |
   | --- | --- | --- |
   | `GET ""` | sets, runs, the run going, reply store size, models last listed, limits | No |
   | `POST /connect` (page) | the models with their digests, kept for planning | Lists models |
   | `POST /sets` (201), `GET`/`PUT /sets/{id}`, `POST /sets/{id}/generate` | a set, whole | No |
   | `POST /plans` `{set_id, spec}` | calls, saved, to send, estimate, refusals | No |
   | `POST /runs` `{set_id, spec}` (page, 202) | the run started | Lists models, then the calls |
   | `POST /runs/{id}/stop`; `POST /runs/{id}/resume` (page, 202) | the run | Resume: unsaved calls |
   | `GET /runs/{id}` | record, progress, summary (with `stale`), lines | No |
   | `GET /runs/{id}/judge` | every figure of the judge tab | No |
   | `GET /sets/{id}/report?runs&settings&focus&scorer&simulations` | sections 2 to 6 and 8, tuning cases only, with `finished`, each run's `stale` and `not_ok`, and `held_out_looks` | No |
   | `GET /sets/{id}/resample?setting&draw` | one of the bootstrap's own 2,000 draws | No |
   | `GET /cases-needed?p1&p2` | cases per setting, and the interval's width at set sizes | No |
   | `GET /sets/{id}/calls/{key}` | one call's line and saved reply (refused, 409, for a held-out case) | No |
   | `POST /sets/{id}/held-out` `{setting, start}` (page) | 202 with a started held-out run and no figure, or 200 with the held-out figures and the new look count | Only when it starts a run |
   | `POST /calls/{key}/again` `{set_id}` (page) | the saved and new reply, `same`, `kept: false` | One call |

   Deleting goes through `/api/deletions/evaluation/{item}`, never a route here.

   *Decisions.* (1) Held-out outcomes reach the page only through `POST …/held-out`, and
   every answer with a figure adds one to `held_out_looks` (`SetStore.look`); the report,
   the run view (held-out lines lose `scores`, `verdict`, `choice`, `picked`), the call view,
   Ask again and the judge sample all leave held-out cases out. The count is written only by
   the lab: a `PUT` keeps the stored value, and only deleting the set removes it. Starting
   the held-out run counts no look. The held-out run is the chosen setting at its first
   tuning seed and refuses (`evaluation_digest_changed`) if the model's digest is no longer
   the one it was scored with. (2) Ask again sends through the Gateway's `upstream.send`
   with the saved request, never writes the store or any run's results, and refuses a
   held-out case, a stale call, a run going and other Ollama work. (3) A plan is made with
   the models last listed by Connect; nothing listed, or a model listed without a digest,
   is a refusal naming `models[i]`; a start lists again. (4) One `EvaluationLab` is made at
   start-up (`recover()` marks a run left going `interrupted`); its `others` is
   `ollama_work(...)` over the Agents lab, agents that sleep, the Gateway, gateway
   experiments, the knowledge-base lab and Outpost chat, each read through its own
   accessor; a gateway experiment also waits for an evaluation run (`_shares_ollama`).
   `stop_services` calls `shutdown()` after the routes stop taking requests: the call in
   flight ends, the run reads `stopped`, the thread is waited for and nothing more is sent
   (tested). (5) The deletion kind `evaluation` has three items: `set.<id>` (the set, every
   run on it, and the saved replies its runs name that no other set's run names),
   `replies.<id>` (only those replies) and `replies` (the whole store); replies are removed
   through the lab's one `ReplyStore`; nothing is deleted while a run or Ask again is going,
   and a deletion holds the set lock so no run starts meanwhile. The data reset names
   `evaluation`, waits for a run, knows the `evaluation-` writer thread and makes the lab
   forget its store count and listed models. Storage's other-folders row names
   `evaluation`; the web's saved-records group is left to phase 4, when `/evaluation`
   exists to link to. (6) Phase 2 fixes made here: a model listed without a digest is
   refused at planning (plan and judge); `timings()` reads each ended run's results once;
   a kept reply's `record_sha256` covers the whole record (store version 2).

   *The leak rule is narrower than this design asked* (for the owner to confirm). A prompt
   is refused only when its system text holds an example answer the scorers would read as
   a case's expected answer: the text after "Answer:", read as the tolerant scorer reads a
   number, or casefolded as the exact-text scorer reads text. The refusal names the prompt
   and each case with its answer. It misses an answer written another way ("the answer is
   42", "forty-two"), a worked example that copies a case's question without its answer
   line, and any leak through a judge prompt.

   *Who can start a run.* Every `/api` route is behind the host and origin checks (no page
   on another site can send to it), the access token when the lab asks for one (this
   computer is let in without it) and the data reset's gate; the routes that send to Ollama
   also need the page's header. The owner's lab runs networked with no access token, so any
   program on the network that reaches its address with an allowed host name and sends
   `x-modellab-page: 1` can start a run, as it can start an Agents lab batch; a browser
   page on another site cannot.

   *Fixture* (`web/src/features/evaluation/evaluationFixture.json`, about 550 KB), made by
   `test_evaluation_fixture.py` through the routes against the scripted stand-in for Ollama
   (no reply, count or time is a real model's; `real_model: false`). Keys: `about`,
   `made_with`, `real_model`, `overview_empty`, `set`, `plan_not_listed`, `connect`,
   `plan_first_look`, `plan`, `plan_too_large`, `no_page_header`, `run_started`,
   `run_going`, `overview_going`, `busy`, `run_complete`, `report`, `report_focus`,
   `resample`, `cases_needed`, `call`, `again`, `held_out_unscored`, `held_out_started`,
   `held_out_run`, `held_out_look`, `judge_plan`, `judge_run`, `judge_report`, `stop`,
   `run_stopped`, `run_resumed`, `run_failed`, `overview`, `set_after`, `storage`,
   `deletion_preview`. Each is a route's reply; an error entry is `{status, body}`. The
   drift test compares facts (states, counts, refusals, intervals) and every field name;
   `MODELLAB_WRITE_EVALUATION_FIXTURE=1` writes it again.

   *Review (28 December 2026).* Two ways round the look counter were closed. (1) Moving the
   held-out cases to the tuning part after their run put their saved outcomes in the report
   uncounted: a case that any scoring run of its set has a line for (or that a run going
   plans) now keeps its part (`evaluation_part_scored`, 422, naming the cases), and each
   result line records its case's `part`, so a line planned as held-out is never in the
   report, the run view, the call view, Ask again or the judge's sample, whatever the set
   says now (`plan.held_out_line`). (2) A tuning case asking a held-out case's question with
   the same setting is the same request, so the saved held-out reply answered it: a plan
   now refuses a tuning call whose key is a held-out line's key in any run of any set
   (`answered_from_held_out`, field `cases`). The leak rule also refuses a prompt whose
   system text holds a planned case's question (casefolded, spaces collapsed) and a worked
   example that is a held-out case's question; a worked example of a tuning case stays the
   `leaky` lesson, counted apart by the report. Still missed: a question reworded or with
   other numbers, a copy inside a worked example's reply, an answer written in prose, and
   any leak through a judge prompt. What the counter does not see: the same cases in a
   second set (a second garden import, or a set deleted and made again) start their own
   count at 0, and that set's held-out run is answered from the saved replies; the deletion
   preview now says a set made again starts at 0. A held-out line's `fields` (token counts,
   `done_reason`) and the run's `cut_off` count stay visible: no outcome, but not nothing.
   Also: a set's body is read only up to 512 KiB and a plan's to 64 KiB, refused (413)
   before parsing; a safety experiment refuses while an evaluation run is going, and an
   evaluation run names a safety experiment; the Agents lab's batches, agents that sleep,
   the knowledge-base lab and Recorder comparisons still start during an evaluation run
   (each such call is marked `other_ollama_work`). The fixture gained `plan_no_digest`,
   `plan_held_out_settings`, `plan_from_held_out`, `part_scored`, `report_stale`,
   `report_too_few`, `plan_copied_question` and `run_interrupted`, and a check that it names
   no machine path. It is imported by nothing in the web app yet, so it is in no bundle
   (`pnpm build`); phase 4 must import it only from tests, as the edge and gateway fixtures are.
4. **The screen, first half** (web). Shell, nav, flow diagram (on `lab-e5i`'s component if
   merged), Cases, Score with the first look, the results grid and scorer table, using
   phase 1b's shared display; states, keyboard, 390 px; Vitest and an end-to-end spec on a
   seeded data folder.

   **As built (28 December 2026, not yet reviewed).** `web/src/features/evaluation/`:
   `EvaluationScreen.tsx` (the shell, steps "1. Cases" and "2. Score" at `/evaluation/cases`
   and `/evaluation/score`, the set carried in `?set=`, the run shown in `?run=`), `Cases.tsx`,
   `Score.tsx` (first look, Connect, plan form, Start, Stop, Resume, the run's flow),
   `ResultsGrid.tsx` (one tab stop, arrow keys, Home and End; a cell opens the saved reply
   with every scorer's reading), `ScorerTable.tsx` (counts by each scorer, strict and
   tolerant disagreements, `PassRate` and `IntervalChart` `rateRow` from the server's
   report), `HeldOutCheck.tsx`, `runFlow.ts` (`ProcessFlow` in plan, live and recorded
   modes, box ids plan, saved, send, score, report), `evaluationWords.ts`, `evaluationApi.ts`.
   Decisions: the held-out check (section 8's one button) is built now, at the foot of the
   Score step, so the held-out discipline holds from the first screen; it always sends
   `start: true`, so a press with calls still to make starts that run (202, no look counted,
   the run shown) and a press once all are scored looks (200, figures with the count, a
   second look said to be no longer unseen); the figures are not kept on the page. The
   comparison of prompts, the paired verdicts and the leak table stay in phase 5, as do the
   judge flow and `PassRate`'s link to `/evaluation/noise` (it still links the glossary). A
   run going is read every 2 seconds (`POLL_MS`); the report is read once it has ended. The
   fixture gained `plan_over_limit` and `plan_store_full`, the two plan refusals the screen
   shows. Also: the nav entry under "Build with models", the Storage saved-records group,
   the controls registry (`content/controls/evaluation.ts`), the glossary's evaluation
   terms, `/evaluation` in the CSP spec, and `e2e/evaluation.spec.ts`, which fakes every
   `/api/evaluation` request from the fixture rather than seeding a data folder.

   **Review of phase 4 (28 December 2026, a second agent).** Changed: (1) the held-out check
   **resumes** the setting's stopped, failed or interrupted held-out run instead of starting
   another, and shows nothing of it; resuming a held-out run now refuses
   (`evaluation_digest_changed`) when the model's digest is not the one the setting was
   scored with (before, `resume` planned with the digests listed now). (2) After a held-out
   run whose calls did not all end ok, a counted look at the scored cases only is offered
   (`start: false`), saying how many of the held-out cases it covers; before, a call that
   kept failing left Check starting runs for ever. (3) Where the count of looks is shown, a
   sentence says it is the set's own (a second copy of the same cases starts at 0); a
   held-out cell no longer says its reply was cut off. (4) The screen's `li` rule capped the
   interval chart's rows at the text measure while its axis spanned the width, so every dot
   and bar sat at the wrong place at 1440 px; the screen's text rules now leave figures
   alone, and the end-to-end spec checks the rows against the axis. (5) A failed run's error
   is shown in the server's words (it read "Something went wrong."); in its flow only the
   call to Ollama reads failed; a run's flow no longer says one branch of the saved replies
   was chosen for the whole run; a refused plan is not said to have 0 calls to send. (6) The
   scorer table's calls not ok, stale lines and load are the tuning runs' only. (7) One
   end-to-end path runs against the suite's own server (garden set, an edit refused, a case
   written and deleted, cases generated, a plan refused by the server, the held-out check
   waiting, the set deleted from Storage); the suite's server has no scripted stand-in for
   Ollama, so Connect is answered in the spec and runs stay covered against the fixture only.
   Not changed: the spike table cannot be recomputed from anything kept (the endings fixture
   holds no model or prompt per reply); it is labelled with its date, models and "not this
   computer". **For phase 5:** Noise (sections 3 to 6), Judge (its plan, run, flow,
   agreement table and four tests), Prompts (comparison on the tuning cases, every prompt
   paired with the best, the leak table, the optimism simulation with the count of prompts
   tried), `PassRate`'s link to `/evaluation/noise`, and a lab-wide count of looks per
   held-out case (by question and expected answer across sets, so a second copy of the same
   cases carries its count); `LOOKS_ARE_THIS_SETS` then changes with it.
5. **The screen, second half** (web). Noise (sections 3 to 6), Judge, Prompts; every chart's
   table twin; the glossary entries; the end-to-end spec extended.

   **As built (28 December 2026, not yet reviewed).** All three steps were built; nothing
   of the phase was left for later except what is listed under "Not done" below.

   *The lab-wide count of looks* (`server/modellab/evaluation/looks.py`, `LookLedger`, kept
   in `<data>/evaluation/looks.json`, written whole and durably through `safefs` with a
   temporary file and a rename, at most 4 MiB and 20,000 cases; a fuller count refuses the
   look, `evaluation_looks_full`, rather than dropping any). A case's identity is the SHA-256
   of its question as `plan.question_text` compares it (capitals and runs of spaces ignored)
   and its expected answer (a number by its decimal value, so 30, 30.0 and "30" are one
   answer; text the same way as a question). A held-out look records one more against every
   case it covers before the set's own count, so a failure to write leaves no figure shown.
   The bypasses planted in `server/tests/test_evaluation_looks.py` and
   `test_evaluation_lab_looks.py`, and what was decided for each: a copied set shares the
   count (same identities); a renamed case keeps it (the id is not in the identity); a
   question respaced or recapitalised keeps it; a case moved to another set keeps it, and a
   held-out case that is a tuning case of another kept set is counted and said
   (`tuning_elsewhere`), because that set's report shows its outcome without a look. Not
   caught, and said in `LOOKS_FOLLOW_CASES` and the glossary: a changed expected answer, or a
   question reworded or with other numbers, is another case (the answer part changed later the
   same day: see "A case is its question alone" below). Deleting a set, or every set,
   or the saved replies keeps the count (the deletion preview says so); only resetting the
   lab's data removes it, so deleting every set and making the garden set again shows its
   cases as looked at. A count that cannot be read (damaged, a link, too large) is never
   read as 0: the look is refused (`evaluation_looks_damaged`, 409) and every place that shows
   the count shows the server's words instead. The count is in the overview's set summaries,
   the report, and both held-out answers (`lab_looks`, and `covered` for the cases a look
   covered); `LOOKS_ARE_THIS_SETS` became `LOOKS_FOLLOW_CASES`.

   *Noise* (`Noise.tsx`): two settings chosen; one rate with Wilson and bootstrap rows in one
   `IntervalChart` (bootstrap as `second`), the 2,000 rates binned on the page into a
   `Histogram` with a table twin, one resample stepped through from
   `GET /sets/{id}/resample` (focus moves to it), 5 of 5 against 3 of 5 from the shared
   `wilson`; the paired table, `pairedCounts` and `pairedWords` with the unit named, the exact
   p, the paired and the Newcombe unpaired rows, pairs dropped per setting (each setting's
   scored tuning cases minus the cases every compared setting finished), the coin runs, and
   the share bootstrap labelled a picture; cases needed from `GET /cases-needed`, the width
   curve and the power curve, each with a table twin, not drawn under 10 finished cases;
   always, sometimes and never, the two variances and three standard errors, the seed
   sentence from the spike's measured repeat (0.6b same bytes 3 of 3, 1.7b once different of
   3, busy machine) and the setting's own `repeats`, and the temperature 0 note.
   *Judge* (`Judge.tsx`, `judgeFlow.ts` with its test): a scoring run on the tuning cases,
   a listed model, replies and pairs, the judge prompts each shown whole; the plan's cost;
   Start, Stop and Resume (the Score step's `RunStatus`); the run as a `ProcessFlow` (plan,
   saved, send, read, compare); per prompt the 2×2 table, the agreement through `PassRate`,
   kappa, leniency, self-agreement with the temperature, the server's statements, and every
   disagreement and no-verdict with what the judge wrote (`judge_report` now names
   `judge_reply`) and the reply judged on a press. *Prompts* (`Prompts.tsx`): each setting's
   rate on the tuning cases; every other setting paired with the one with the highest pass
   rate (the page does not say "best"), with the server's verdict; the leak table
   (`report.leak_table`: question in system text, as a worked example, answer after
   "Answer:"; ids and parts only); the copied-example rates with and without; the optimism
   simulation beside `prompts_tried` (distinct prompt texts scored on the tuning cases);
   a press that asks for a plan of every prompt on the held-out cases and shows the server's
   refusal in its words; and the held-out check, moved here from the Score step, which now
   points to it. `PassRate` links its interval's name to `/evaluation/noise`. The legend of
   the shared line chart now wraps a long series name (it reached past 390 px at twice the
   text size with wide text).

   *Not done.* A scripted stand-in for Ollama in the end-to-end suite: the Ollama address is
   `MODELLAB_OLLAMA_URL`, read from the environment of the one server the suite starts for
   every spec (`e2e/playwright.config.ts`), and no route changes it; pointing it at a stub
   would change what the agents, wide-text and MCP specs see (they assert the local Ollama
   address is not answering), and a spec cannot change a running server's environment. The
   phase's browser tests therefore fake `/api/evaluation` from the fixture, as phase 4's do.

   *Review of phase 5 (28 December 2026, a second agent).* Changed: (1) a case's identity
   drops Unicode format characters (zero-width space, soft hyphen, byte-order mark) and reads
   compatibility forms as plain (NFKC), so a question that reads the same on the page is the
   same case; -0 is 0; and answers are normalised at 200 digits, since the default 28 rounded
   two different 40-digit answers into one. (2) `tuning_elsewhere` counted only tuning cases of
   sets kept now, so held-out cases copied into another set as tuning cases, scored there and
   that set deleted (or the tuning case edited) read as never seen. `looks.json` now also keeps
   `tuned`, the identities (hashes only) of every case a tuning run is started on, written
   before the run starts (a record that cannot be written refuses the start); only the data
   reset forgets it, and the page's sentence says "or was in a tuning run's plan in this lab".
   (3) A judge run resumes only with the judge model's digest and each judge prompt's text as
   they were (`evaluation_digest_changed`, `evaluation_judge_changed`); before, a resume
   silently judged with another model or question. (4) The Score step links to the held-out
   check (`/evaluation/prompts#ev-held-out`), which takes the focus on arrival. (5) The count
   of prompt texts tried is beside the comparison, with "choosing one of them on these same
   cases is itself tuning"; the power curve says what it assumes (your pair shares taken as
   the truth, independent cases) and the meta-phrase "labelled as one" is gone; the coin runs
   no longer claim to match. (6) The looks sentence names a reworded question as another case.
   Checked and left: the paired power simulation agrees with the exact multinomial sum to
   within 0.007 at 10 to 100 cases; the reset gate refuses while a look request is in flight;
   Storage's evaluation row counts `looks.json`. A scripted Ollama for the end-to-end suite
   could run in a second lab on a spare port, as `fleet-processes.mjs` `startMachineLab`
   starts one with its own environment, with a small Node stand-in for `/api/tags` and the
   streamed `/api/chat`; it is not small, so it is left for phase 6.

   *A case is its question alone (28 December 2026, the coordinator's choice on the phase 5
   reviewer's recommendation; the owner may overrule).* The identity above hashed the question
   and the expected answer, so correcting a wrong answer started the case's count again at 0,
   though the person had already seen how the model did on that problem. `looks.identity` now
   hashes the question alone, compared as before (NFKC, format characters dropped, capitals
   and runs of spaces folded); the `tuned` record uses the same identity. A reworded question
   is still another case. `looks.json` is version 2: `cases` and `tuned` by the new identity,
   and `earlier` and `tuned_earlier`, the version 1 entries (`looks.earlier_identity`, the old
   hash, unchanged). A version 1 file is read with all its entries as earlier ones. Each case is
   given to the ledger as `looks.key(case)` (both identities); its count is the larger of its
   entry and its earlier one, so no count goes down. A look writes one more than that and drops
   the earlier entry, which can then never be the larger, since an entry only grows. The earlier
   entry is found only through the answer the case has now, so (review of this change) a set's
   change or deletion first moves its cases' earlier entries and tuning marks to their
   questions' (`LookLedger.carry`): an answer corrected after the change keeps its count and its
   mark; a tuning run moves an earlier mark the same way rather than adding one beside it. A
   case whose answer was corrected before the change, or whose set was deleted before it, reads
   what it read before (the earlier entry for the question and answer it has now), not the older
   count, whose hash cannot be found again. Earlier entries count towards the 20,000-case bound; a
   damaged file of either version still refuses every look. Two held-out cases with the same
   question are now one case in the counts. The page's sentence (`LOOKS_FOLLOW_CASES`), the
   glossary's held-out cases entry, Storage's description and the held-out check's control
   text say a corrected expected answer keeps the count. Tests:
   `server/tests/test_evaluation_looks.py` (the migration cases) and
   `test_evaluation_lab_looks.py` (a corrected answer and a reworded question through the
   routes).
6. **Real runs, evidence and guide** (needs the owner's Mac quiet, Ollama with both models,
   a lab on its own port and data folder). The worked example's runs on both models, the
   judge run with both judges, the repeatability check (each model, 10 calls asked twice),
   the held-out check, the timing on a quiet machine; `evaluationEvidence.json` from the
   saved runs with a test that every figure recomputes from it; the outside sources read
   and dated (needs a networked session; otherwise those lines stay hidden and the ticket
   open for them); the guide `docs/concepts/evaluation.md`, a line in
   `docs/real-world/evaluation.md`, `docs/CURRENT-STATE.md`, README, the Map card; ledger.
7. **The other labs' "n of m"** (web and guides, one reviewer per two screens). Each screen
   computes its interval at render from the counts its evidence file already holds, so no
   recorded evidence file is edited; only screens, their words files and guides change.
   The files, as found in the design review of 28 December 2026 (none is named in a
   `runtime/*/source-hashes.json` at `bb9cf088`; the phase greps again before each edit):
   - MCP tab (`seeds`): `web/src/features/agents/McpTab.tsx`, `McpCompare.tsx`; evidence
     `mcpEvidence.json` read only; guide `docs/concepts/agents-and-mcp.md`, whose
     comparison tables `server/tests/test_mcp_evidence.py` parses row by row against the
     evidence, so intervals go in a sentence or a table of their own under them, or the
     test changes in the same commit; `McpTab.test.tsx`.
   - Agents batch runs (`seeds`): `web/src/features/agents/Evaluation.tsx` (`PassDots`,
     and its `VisualReading` caveat, which gains the rule).
   - Agents that sleep (`same-request`, no interval): `ActorTab.tsx`, `ActorRecorded.tsx`,
     `actorWords.ts`; `actorEvidence.json` read only; pinned by `ActorRecorded.test.tsx`
     and `ActorTab.test.tsx`; guide `docs/concepts/agents-that-sleep.md`.
   - Browser agent: `BrowserTab.tsx`; `browserEvidence.json` read only; `BrowserTab.test.tsx`;
     guide `docs/concepts/browser-agents.md`. Its unit is decided by reading which seeds
     its runs sent.
   - Thinking (`cases`, one interval per training seed, and rule 5's sentence):
     `web/src/features/thinking/StepsLesson.tsx`; `server/modellab/thinking/steps_recorded.json`
     read only; guide `docs/concepts/thinking-models.md`, read by
     `server/tests/test_thinking_steps.py`.
   - Embeddings development evaluation (`paired`): `DevelopmentEvaluation.tsx`, from
     `embeddings/evaluation.py` `compare_development`'s wins and losses.
   - Recorder compare (`paired` over the frozen cases): `outpostChat/CompareView.tsx`.
   Each guide's sentence is corrected to say what the interval does and does not cover,
   and quotes the rule for when none may be shown.

   **As built, phase 6 in part (28 December 2026, not reviewed by a second agent).** Done
   without a real model: the guide `docs/concepts/evaluation.md` (concept 34), whose test
   `server/tests/test_evaluation_guide.py` allows only numbers the code, the shipped set, the
   spike table or the known values give and rebuilds its key sentences; the Map card "Test set
   scored by code, with intervals" (`patterns.ts`, `docs/engineering-patterns.md`); README,
   `docs/CURRENT-STATE.md` and a "Try in this lab" line in `docs/real-world/evaluation.md`.
   The guide says the full runs are not recorded and gives only the spike's figures. Not done,
   for want of a quiet Mac and a networked session: every real run, `evaluationEvidence.json`
   and the outside sources; Bonett and Price's paper is still unread. A scripted stand-in for
   Ollama now covers a whole scoring run end to end: `server/tests/ollama_fake_process.py`
   runs the server tests' `FakeOllama` behind `ollama_loopback.serve` with
   `evaluation_script.answer` (moved out of `test_evaluation_routes.py`), steered over stdin
   (delay, chats, requests); `e2e/fleet-processes.mjs` `startFakeOllama` starts it and
   `startMachineLab({ fleet: false, environment })` a second lab pointed at it; the last test
   of `e2e/evaluation.spec.ts` connects, plans, starts, stops, resumes and completes the first
   look, then runs the held-out check and reads the lab-wide count.

   **As built, phase 7 (28 December 2026, not reviewed by a second agent).** The shared
   words gained `brief` rows (the range without what it covers; the same request repeated
   says only "no interval"), `intervalNote(unit, of)` for the sentence said once under a
   table, and `unitOf(seeds)` (seeds only when every run sent a different seed). Changed: the
   MCP comparison (`McpCompare.tsx`; `McpTab.tsx` needed nothing, its only count is a run's
   progress), the Agents batch table (`Evaluation.tsx`, with the rule in its limits), the
   browser comparison (`BrowserTab.tsx` `browserUnit`: the fixed script is the same program
   again), the agent that sleeps (`ActorRecorded.tsx`, `ActorTab.tsx`: no interval, same
   requests), the worked-steps lesson (`StepsLesson.tsx`: a table of each form and seed with
   its interval over the problems, and `outsideSentence` when another seed lies outside it),
   and a sentence in each of the four guides. Not done: the embeddings development evaluation
   and the recorder's comparison, which need the paired interval and exact test; the web has
   only Wilson, so they need either the server to send `paired_counts`' result or a web copy
   checked against `known_values.json`, a choice for the reviewer.

## Glossary entries (when each phase ships)

New: **Test case** (case); **Tuning cases** (development set); **Held-out cases**
(the existing "Test set" entry gains a cross-reference and its "does not automatically
create" sentence is corrected when this ships); **Scorer** (code scorer); **Pass rate**;
**Confidence interval** (95% interval); **Wilson interval**; **Bootstrap** (resampling);
**Paired comparison** (discordant case); **McNemar's test** (exact paired test);
**Paired interval** (Bonett and Price's interval; design review); **Standard error** (design
review); **Coverage** (of an interval; design review);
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
   100 + 50; (c) 40 tuning + 100 held-out. **Taken: (c)** (changed from (a) in the design
   review, 28 December 2026): the default tuning plan stays 320 calls at about 13 minutes;
   the held-out check runs one prompt only, so 100 held-out cases cost about 4 minutes at one
   seed and give an interval of about ±0.10 instead of ±0.21, which is the difference
   between "the held-out score can say something" and "it can only say cannot tell". The
   "how many cases" section shows why 40 tuning cases are too few for small differences,
   and **Generate 200 tuning cases** lets the person see a larger set at work.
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

11. **The shared threshold for an interval (design review, 28 December 2026).** (a) One
    rule for the lab, `MIN_N` = 5 units; (b) each lesson its own (agent safety 10,
    distillation 20, this design 1). **Taken: (a), 5**: Wilson is valid at small n and its
    width is the honest statement of how little 5 runs say; the MCP tab's "n of 5" needs it;
    hiding the interval below 10 or 20 hides exactly what the reader most needs. Agent
    safety and distillation should adopt `MIN_N` (their reviewers to change their tables).
12. **The paired interval (design review, 28 December 2026).** (a) Bonett and Price's
    adjusted Wald, with the sentence needing the interval and the exact test to agree; (b)
    the paired bootstrap the draft had; (c) Newcombe's paired score interval or Tango's.
    **Taken: (a)**: a closed formula, coverage at least 0.93 at n = 10 to 40 on the
    reviewer's grid (off that grid it falls to 0.891 at n = 10 and 0.928 at n = 20, summed
    exactly in phase 1), while (b) excludes zero at 4 against 0 disagreements of 40 where
    the exact p is 0.125; (c) is better studied but needs an iterative or cubic solution
    and is harder to show in a `CodeExcerpt`. Phase 1 did not read the paper (no networked session): no one
    has read it, the formula is the design's statement of it, and a later networked phase
    reads and quotes it with a date before any page names the paper.
13. **Who owns the shared pieces.** The statistics module and the pass-rate display
    (`PassRate`, `IntervalChart`, the words, the rule): this design, phases 1 and 1b. The
    run-driven flow diagram: the flow-diagrams design (`lab-e5i`); this lesson adapts to it.

## What could not be established

- Every outside claim: Newcombe's paper, Wilson's, McNemar's, Zheng and others on judges,
  and any industry practice; no page was opened.
- How the starter prompts `example-line` and `leaky` score.
- Whether seeded replies repeat more often on a quiet machine, and why one `qwen3:1.7b`
  repeat differed.
- Call times on a quiet machine (the spike's machine was at load 60 to 93 on 12 cores).
- How the judge spike's findings hold over more replies and other judge prompts.
- Whether a judge forced to choose (Ollama's `format`) follows the order of the replies:
  the spike's unforced pairwise judge chose in none of 30 asks; the review's 8 forced asks
  on one pair chose "A" every time, which suggests it but is one pair.
- Whether the verdicts that `team.py`'s judge gives in the Agents lab are as lenient as the
  spike's; this lesson does not re-measure them.
