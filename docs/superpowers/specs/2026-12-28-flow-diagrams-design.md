# Flow diagrams of real runs, one shared component

Draft for the owner, ticket `lab-e5i` (related: `lab-sf8.2` and its epic `lab-sf8`).
Written 28 December 2026 by a design agent with the owner away; he delegated design and
build that day. Not approved; nothing in it is built. Calls made for him are marked
**(call)** and listed under "Decisions taken, for the owner to overrule".

Every statement about the lab is read from the code at `c391f6eb`. The agent opened no
outside page and ran no model. A second agent reviewed it the same day against the code at
`c391f6eb` and, for the gateway tab, at main's `c5754184`; its changes are marked "(design
review, 28 December 2026)". Anything believed but not checked is marked
**(not verified)** and stays off every page until the phase named beside it checks it.

## Intent

The owner, 28 December 2026, after looking at n8n (a tool where a process is boxes wired
together on a canvas): "I do like workflows for visualisations so maybe we could add that
everywhere it makes sense."

**Interpretation designed to (call, decision 1).** Wherever a screen *runs* a process with
steps, show that process as a flow diagram: boxes and arrows in the order things happen,
driven by the real run, so the person sees which step is happening or happened, what
went in and came out of it, how long it took or how much it handled, which branch was
taken, and can select a box to read its detail. It is **not a workflow editor**: nobody
wires boxes together to build anything. The lab's processes are written in its code; the
diagram shows what that code did.

**Why the shape matters for learning.** The lab already shows most runs as tables and
lists. A table answers "how much"; a flow diagram answers "what happened in what order,
what fed what, and which way did it go". Those are exactly the questions in the lessons
on agents (a loop that goes round until it stops), gateways (a request that leaves early
when it is refused, limited or answered from the cache), workflows (one route chosen out
of three, or three sections all run and joined) and retrieval (a question and many
passages each encoded and then scored together). Where order and branching are not the
lesson, a diagram adds nothing and this design says "leave as is".

## A constraint from the last review

On 18 and 19 December the teaching review (`lab-sf8.2`, merge `0955c52c`; ledger
`docs/superpowers/handoff/2026-12-finish/progress.md`, row "Learning path, Follow, Map,
phone header…") **removed twelve generic box-and-arrow flows**, each with a reason: they
were "boxes of the lesson's vocabulary with generic Why? lines" (commit `65a6278a`), and
in Tiny laboratory "the recipe line shows where answers come from, in place of three
boxes" (`eaf82e88`). The epic's own words: "Existing flow boxes can restate jargon without
making the purpose clearer", and "no visualisation that invents measurements".

**What that review actually removed, and what it kept (design review, 28 December 2026).**
Read from the commits: it removed rows of boxes that were *vocabulary or instructions*
("Question, Application, Response"; "Choose a pattern, Read its card, Open its screen",
`93c83af2`; "Source, Transfer, Local files", `7831d79a`; Tiny laboratory's three boxes of
general words, `eaf82e88`), each because a real picture on the same page already showed
the thing. It did **not** remove flows as such: `65a6278a` *replaced* 13 vocabulary rows by
eight flows of the built-in sample's own numbers, fixed, labelled as an illustration, and
recomputed by `test_sample_walk.py` with the lab's code. And the fixed mechanism drawings
written after the review (`McpDiagram` and `ActorIdea` on 26 December, `GatewayDiagram` on
27 December) were reviewed and kept: each draws what a named piece of the lab's code does,
in order, and says "not measured data". The epic itself asks for "a labelled application
flow showing this page's position, inputs, output artifact and next consumer" and for
"measured, reconstructed, estimated, conceptual and unavailable evidence" to be
distinguished, not for conceptual drawings to be banned. So the lesson of 19 December is
narrower than "only records": **a box must stand for an operation, with what goes in and
what comes out, never for a word.**

So this design adds no diagram of fixed vocabulary. **Every box the new component draws is
one of three things, and the source line says which:** a step the server's code ran (a
record: `live` or `recorded`); before a run, a step the code will run (`plan`, from the
server's list or the code's structure, with a drift test against a recorded run); or a
step of a fixed worked example whose numbers the lab's own code computed (`example`, as
`sampleWalk.json` is, with a test that recomputes them, labelled "an illustration, not a
measurement of your lab"). A fixed mechanism drawing with no numbers (`GatewayDiagram`,
`McpDiagram`, `ActorIdea`) stays bespoke where it is; the component is not for those. The
component cannot be given a box without a source line. The 40 `LearningFlow` uses (in 34
files) stay as they are (see the audit); this is not a replacement for them.

## What the lab already has (audited in the code)

Three read-only audits of `web/src/features/` and `web/src/content/`, plus the server
records behind them, 28 December 2026. Paths are under `web/src/` unless they start
`server/`.

### Components that draw steps today

| Component | What it draws | How | Driven by | Keyboard | Twin |
| --- | --- | --- | --- | --- | --- |
| `components/LearningFlow.tsx` (41 lines), 38 call sites in about 33 files, and the course `Flow` widget | A row of steps with "→" | CSS `<ol>`, 14 small fixed SVG icons | About half fixed text, half fixed labels with real values in `detail` (`ngram/InspectCounts`, `learn/CheckpointLesson`, `runs/MatchedValidation`, `follow/StagePayloadFlow`, `content/sampleWalkFlows.ts` from `sampleWalk.json`) | Not selectable | Is its own text |
| `features/agents/WorkflowDiagram.tsx` (153) | The eight workflows' steps, with one run's state at each box | SVG; `diagramFor(pattern, votes, routes)` hand-places `col`/`row` per pattern; `nodeState(node, record)` maps `record.workflow.stages` to ten states; one loop arrow ("not approved") | Live (700 ms poll while running) and recorded `RunRecord.workflow.stages` | Every box with stages is `role="button"`, Enter/Space | An `<ol>` in `WorkflowsTab.tsx` and `StageDetail` |
| `features/agents/GatewayDiagram.tsx` (71) | Three callers, the gateway's five stages, two models | SVG, fixed coordinates, `role="img"` | Fixed; its header says "Nothing in it is measured" | No | A table |
| `features/agents/McpDiagram.tsx` (67) | Tool loop against code mode | SVG, fixed coordinates | Fixed | No | A table |
| `features/fleet/FleetDiagram.tsx` (36) | `hello` then `status` between two labs | HTML figure | Fixed | No | Is its own text |
| `features/fleet/SendRun.tsx` `StepList` | Sending a run: announce, upload, preparing, tokeniser, run, then done or refused | CSS `<ol>`, state per step (done, now, to come, not needed, waiting to try again) | Live: `SendView.step`, `state` from `server/modellab/fleet/send.py` `STEPS` | `aria-current` only | n/a |
| `features/remoteRun/DeploySection.tsx` `Steps` | The deploy's HTTP requests | A table | Live (500 ms) and recorded `DeployStep {n, method, path, status, milliseconds, outcome}` | n/a | Is the table |
| `features/explore/FlowView.tsx` + `flow.ts` `layoutFlow` | The whole forward pass, tokens to probabilities | SVG laid out from a real trace, d3-shape curves, d3-zoom; one tab stop, arrow keys | Recorded `TraceResult` | Yes | Hover words, Walkthrough |
| `features/classic/TreeDiagram.tsx` | A fitted decision tree | SVG, recursive tree placement | The real fitted tree | Twin is `role="tree"` | Yes |
| `features/tiny/TinyVisualsNetwork.tsx` (120) | A one-block GPT's forward pass | HTML/CSS rails and skip branches, `aria-pressed` nodes | Saved `Trace` shapes | Yes | Values in `TinyEvidence` |
| `features/microscope/ProcessDiagram.tsx` (171) | Nine stages text to update | ARIA tablist, roving tab index | Fixed stage list; facts from the manifest | Yes | Tables |
| `features/guides/GuideDiagram.tsx` | About 170 Mermaid flowcharts in about 80 guides under `docs/` | Mermaid `dagre` layout, rendered to an image data address, no interaction | Fixed text | No (an image) | The guide's prose |
| `runs/WhereTimeGoes.tsx`, `datasets/BuildReport.tsx` charts | Time per phase, CPU and memory | SVG charts | Live `run.phases`; recorded `build_report` | Range slider | Tables |

**Missed by the first audit (design review, 28 December 2026):**

| Component | What it draws | Driven by |
| --- | --- | --- |
| `features/agents/GatewaySend.tsx` `AttemptBars` and `AttemptsTable` | Each sent request's "Where the time went" (check and key, lookup, each attempt, the whole request on one time axis) and its attempts table; `LineDetails` in `GatewayLog.tsx` shows the attempts table for an opened log line | Recorded `LogLine` (measured times; Ollama's reported counts) |
| `features/agents/BrowserTab.tsx` action strip (`br-strip`) | A browser agent's actions in order, each with its verdict, then the site check: an agent loop **unrolled**, one box per action | Recorded `record.steps` |
| `features/explore/InferenceView.tsx` `LoopDiagram` | The generation loop: tokens in, forward pass (computed and reused positions), probabilities, pick, append | The selected step of a real generation |
| `features/agents/ActorIdea.tsx` | A sleeping agent's wake cycle | Fixed, "an illustration, not data" |
| `features/runs/WhereTimeGoes.tsx` | Time per training phase (data, transfer, forward, backward, optimiser, evaluation, checkpoint, snapshot) | Live and recorded `run.phases` rows (`api/types/events.ts` `RunPhaseRow`: seconds per phase, steps) |

So for the gateway, per-step **times are already shown** under each sent request; what the
flow adds there is the branch taken, not the times.

There is **no general graph layout** in the web code: no layering, no topological sort, no
edge routing. Mermaid's internal `dagre-d3-es@7.0.14` is in `web/pnpm-lock.yaml` only as
Mermaid's dependency; `elkjs` is removed by the `pnpm.overrides` entry in
`web/package.json`. `d3-scale`, `d3-shape`, `d3-selection` and `d3-zoom` are direct
dependencies.

### Processes with steps, how each is shown, and what would drive a flow

"Live" means the screen asks the server again every few hundred milliseconds while the job
runs (TanStack `refetchInterval`) or receives live events; "recorded" means saved with the
run; "fixed" means written in the web code.

| Screen | Process | Shown now | Would a flow teach more? | Data that would drive it |
| --- | --- | --- | --- | --- |
| Agents, Gateway tab (`GatewayTab`, `GatewayLog`) | One request through check, rate limit, cache, attempt, fallback, answer check | A fixed drawing (nothing measured) and a log table | **Yes**: which way *this* request went (refused, limited, answered from the cache, answered, answered by the fallback, timed out, full) and the time in each step; the fixed drawing cannot show a branch taken | Recorded `LogLine` (`gatewayApi.ts`): `outcome` (eight values, `core.py` `OUTCOMES`), `check_ms`, `bucket {before, after, capacity}`, `retry_after`, `cache` (hit, miss, skip, off, damaged), `lookup_ms`, `attempts[] {n, model, started_ms, ended_ms, ended, status, wall_ms, usage, timings_ns, request_bytes, response_bytes}`, `check.passed`, `gateway_ms` |
| Agents, Workflows tab | Eight workflows (single, chain, routing, sections, votes, evaluator, approval, durable) | `WorkflowDiagram`, already run-driven | **Some**: the boxes carry state but no figure; a shared component adds each step's time and tokens, says "one of these" (routing) against "all of these" (sections, votes) in words, and removes a bespoke drawing | Live and recorded `Workflow.stages[] {id, label, kind, state, calls, input, output, detail, started_ms, ended_ms, altered, source}`, joined to `calls[]` usage; `route`, `votes`, `majority`, `rounds`, `check`, `durable.attempts` |
| Agents, Patterns tab (`Trajectory`, `shared.tsx` `LiveProgress`) | Agent loop: model call, tool request and the host's verdict, result, again, answer, code check | A fixed `<ol>` per pattern and a list of `record.steps` | **Yes**: the loop is the lesson; a folded loop with "went round 4 times", the verdicts as labelled exits (refused, unknown tool, needs approval) and the reason it ended (`EndReason`: answer, call budget, context, …) show the shape the list hides | Recorded `Step` (`model_call`, `tool`, `parse_error`, `plan`), `Call` (usage, `wall_ms`, bytes), `Verdict`, `EndReason`; live `Active.live.steps` |
| Agents, MCP tab (`McpRun`) | Tool loop against code mode, through `tools/list` and `tools/call` | A fixed drawing and an `<ol>` of `McpStep` | **Yes, as a pair**: two flows side by side with the model calls counted make the point of code mode (fewer round trips) from the run itself | Recorded `McpStep {n, method, at_ms, ms, status}`, totals `mcp_calls`, `program_steps` |
| Knowledge-base lab, search (`RetrievalEvidence` `Measurements`) | Open snapshot, verify encoder files, prepare input, load encoder, encode the question, encode the passages, score and rank, fit the passage map | A table of times | **Some**: what feeds what (the question and the passages are encoded separately and meet at scoring); the table already gives the times well | Recorded `SearchTimings` (`server/modellab/knowledge/minilm_types.py`: `source_load_ms`, `asset_verification_ms`, `encoder_input_ms`, `model_load_ms`, `encoding_question_ms`, `encoding_passages_ms`, `scoring_ms`, `projection_ms`) |
| Knowledge-base lab, the four stages (`Teaching.tsx`) | Prepare, find passages, build model input, answer and check | Stage buttons with fixed text; work polled as one `stage` | **Some**, for one question's answer end to end; low cost only once the search flow exists | Live `JobStatus {kind, state, stage, done, total}`; recorded receipts |
| Datasets, build (`DatasetBuild` `BuildProgress`, `BuildReport`) | Sources, read, Spark, publish | Live: the current stage only; afterwards a table | **A little**: during a build, earlier stages stay marked done; after it, the table and charts are better | Live `dataset.progress {stage, label, done, total}`; recorded `build_report.stages[] {stage, start_ms, end_ms}` (at most 4, `build_report.py`) |
| Datasets, pipeline (`Pipeline.tsx`) | Sources, cleaning, records, shards, loader | Stage cards with counts | No: a straight line whose counts are the point; the cards already show them | `PipelineEvidence.stages` |
| Fleet, send a run (`StepList`) | Announce, upload, preparing, tokeniser, run, done or refused | A live step list with states | Little: already a live list in order; only the refused exit would be new | `SendView` |
| Run elsewhere, deploy (`DeploySection` `Steps`) | The deploy's HTTP requests | A live table | No: each row's method, path, status and time are the point, and a table shows them best | `DeployStep` |
| N-gram and classic jobs (`ngram/JobProgress`, `classic/JobStatus`) | Checking, encoding, counting, saving, scoring; classic fits several models | One status line and a progress bar | Later, for classic's fan-out to several models; **the server reports only the current stage**, with no start or end per stage, so nothing measured would drive earlier boxes | `{stage, state, done, total, elapsed_seconds}` (whole job); classic `fit_seconds` per model after the job |
| Downloads (`TaskList`, `DownloadDetail`) | A task's stages; a download's state changes | Progress rows; a dated event list | No: progress and rate are the point | `BackgroundTask`, `events[]` |
| Recorder (`CaptureDetail`) | One Outpost answer: question, passages, messages, Ollama exchanges, answer | Numbered stage buttons and an exchange list | Later: the exchanges with their times would make a flow; low priority beside the lab's own processes | `Exchange {phase, state, elapsed_ms, first_byte_ms, request_bytes, response_bytes}` |
| Thinking, steps lesson (`StepsLesson`) | Three forms trained over seeds, then checked | A list and tables | Little: the curves and the table are the result | `StepsJob`, `StepsRecord.arms[]` |
| Runs, one step (`OneStep`) | Batch, forward, backward, update | A stage navigation with the values | No: the values are the lesson; the order is a fixed five | `OneStepResult` |
| Explore, Chat (`FlowView`, `Walkthrough`, `ReplyWalkthrough`, `StepThrough`) | The forward pass and the generation loop | Their own data-driven views | No: they show numbers inside the model, with their own richer layouts; boxes for 21 operations would restate their names | `TraceResult`, streamed steps |
| Microscope, Follow, Tiny, tuning, lessons (`ProcessDiagram`, Follow's 18 stages, `ChatTuning`, `LearningFlow` uses) | A lesson's stages | Stage navigation with the selected example's values | No: these are a lesson's chapters, not a run; the last review made them carry real values and removed the generic ones | Fixed stages with recorded values |
| Guides (`GuideDiagram`, Mermaid) | Ideas and architectures | Static images | No: a guide is text written once; no run stands behind it | Fixed |
| Map | The stack and the patterns inventory | A drawing of layers; tables and cards | No: it is an inventory, not a process | `layers.ts`, `patterns.ts` |
| Runs, a training run (`WhereTimeGoes`, the run page) (design review, 28 December 2026) | The training loop: data, transfer, forward, backward, optimiser, repeated for every step, with an evaluation every so many steps and checkpoints | A chart and table of time per phase | **Yes, folded**: the lab's central process; one loop box group with "went round 2,000 times", evaluation and checkpoint as side steps with their counts, each phase's share of the time; the chart stays | Live and recorded `run.phases` (seconds per phase, `steps`); evaluation and checkpoint events |
| Edge lesson (`features/edge/`, Speed, size and quality, merged on main at `9d511955` after this design's base) | A bench of variants | Its own charts and tables | Not assessed here; its review decides | Its records |

## Where it makes sense, ranked

A flow earns its place when **order, branching or "what feeds what" is the thing taught,
and a measured record can drive every box**. Ranked by teaching value against cost:

| Rank | Screen | Value | Cost | Why this place |
| --- | --- | --- | --- | --- |
| 1 | Gateway request path | High | Low | The branch is the lesson (a hit never reaches a model, a limited request never reaches the cache); every field exists in `LogLine`; replaces nothing, so it is the safest first use. |
| 2 | Workflows tab | Medium | Medium | Already run-driven; moving it onto the shared component proves the component on loops, fan-outs, a person's approval, replayed steps and live polling, adds each step's time and tokens, and deletes a bespoke drawing. |
| 3 | Agent patterns (the loop) | High | Medium | Folding repeated rounds into one loop with its count shows the shape a list of twenty calls hides; the end reason becomes a labelled exit. |
| 4 | MCP: tool loop beside code mode | Medium | Low once 3 exists | Two flows of the same task, model calls counted. |
| 5 | Knowledge search | Medium | Low | The merge at scoring; times already recorded. |
| 6 | Training run's loop (design review, 28 December 2026) | Medium | Low | The lab teaches training, and this is its one process every person runs; the loop and its side steps (evaluation, checkpoint) are the shape, the phase times exist live. Ranked below the agents screens only because `WhereTimeGoes` already gives the times well (decision 10). |
| 7 | Dataset build | Low | Low | Earlier stages stay visible during a build. |
| — | Everything else in the table | — | — | Leave as is, for the reason given there. |

**Is the list short because the rule is strict? (design review, 28 December 2026.)** Mostly
not: the screens it leaves alone either already draw the real thing with richer layouts
(Explore, Chat, Follow, Tiny, Microscope, the Browser tab's strip) or are a straight line
whose counts or rows are the point (dataset pipeline, deploy, fleet send). The one place
the owner would most plausibly expect a flow and the first draft said nothing is a
**training run**; it is now rank 6. The Recorder's Outpost answer and classic's fan-out to
several models remain "later" for a real reason: nothing per step is recorded yet.

The five lessons designed in parallel today use it from their first build (see "How the
lessons designed today would use it").

## The component

### Where it lives

`web/src/components/processFlow/`:

- `types.ts`: the data shape below.
- `layout.ts`: the layered layout, pure functions, no React.
- `ProcessFlow.tsx` and `ProcessFlow.css`: the drawing, selection, the detail panel's
  place, the live announcement, the states.
- `ProcessFlowTable.tsx`: the table twin.
- Tests beside each: `layout.test.ts`, `ProcessFlow.test.tsx`, `ProcessFlowTable.test.tsx`.

Each screen writes one **adapter**, a pure function from its API record to a `FlowRecord`,
in its own feature folder (for example `features/agents/gatewayFlow.ts`), tested against
the fixture its server code already makes (`gatewayFixture.json`, checked by
`server/tests/test_gateway_fixture.py`). The component fetches nothing.

The name **process flow** is the code's; the page's caption says what it is in plain words
("The steps this request went through"). If any page text uses the words "flow diagram"
as a term, phase 1 adds a glossary entry for it.

### The data shape

```ts
/** What happened at one step. Never shown by colour alone: each has a word and a mark.
 *  skipped: the code reached it and chose not to run it ("the cache is off");
 *  not_reached: the run ended before it (design review, 28 December 2026: the first draft used
 *  "skipped" for both, which says the wrong thing about a hit's attempts). */
type StepState = "not_started" | "running" | "done" | "failed" | "skipped" | "not_reached" | "waiting" | "stopped";

/** A number (or a shape) the record holds, or one worked out from what it holds. */
interface Figure {
  label: string;                      // "time", "tokens read", "permits left", "new keys"
  value: number | null;               // null shows "not recorded", never 0
  text?: string;                      // instead of a number, a shape the record holds: "(1, 4, 1, 16)" (inference internals)
  unit: "ms" | "s" | "tokens" | "bytes" | "count" | "permits" | "share";  // share: a fraction of a whole (0.42), shown as "42%"
  basis: "measured" | "reported" | "worked_out" | "planned";
  // measured: by the lab's own clock or count; reported: by another program (Ollama's counts and
  // durations), said as such, as AttemptsTable already does; worked out: says so beside it;
  // planned: a plan's figure before the run ("336 calls planned", distillation)
}

interface FlowNode {
  id: string;
  label: string;                      // the step's own name, as the record or the server's list gives it
  kind: "model" | "code" | "check" | "tool" | "person" | "data" | "end";  // a word and a mark, not a colour
  state: StepState;
  stateNote?: string;                 // the record's own word when it says more: "Replayed from the journal", "429, retry after 7 s"
  figures?: Figure[];                 // at most 3 on the box; all of them in the detail and the table
  tags?: string[];                    // at most 2 words always on the box: "untrusted", "holds the planted text", "recomputed"
  marks?: string[];                   // as built (agent safety's review): short words on the box and in their own
                                      // table column ("trusted", "holds planted text"), never carried by colour alone
  highlight?: string;                 // at most one node per flow: a word and a thick patterned outline,
                                      // separate from selection: "replaced here" (intervening), "this section" (evaluation)
  fanOut?: "all" | "one";             // its outgoing edges: all of them run, or one is chosen
  rounds?: number;                    // a folded loop's step: how many times it ran
}

interface FlowEdge {
  from: string; to: string;
  label?: string;                     // why it was taken: "miss", "not approved"
  figure?: Figure;                    // what it carried: 412 tokens, 37 removed (one, on the drawing and in the table)
  taken: boolean | null;              // null before a run
  back?: true;                        // goes back to an earlier step (a folded loop); must be marked
  times?: number;                     // how many times a folded loop went back
}

interface FlowRecord {
  mode: "live" | "recorded" | "plan" | "example";
  // plan: before any run, the steps the code will run; example: a fixed worked example whose
  // numbers the lab's code computed, with a recompute test (design review, 28 December 2026)
  source: string;                     // shown under the caption: "Request g-20261228-0042, logged 28 Dec 2026 at 14:02"
                                      // or "The steps in server/modellab/agents/workflows.py; nothing has run yet"
  nodes: FlowNode[];
  edges: FlowEdge[];
  total?: Figure[];                   // the whole run's figures, shown once under the drawing
  note?: string;                      // the record's load note, shown beside the total
}
```

**What a person must select is a node, never an edge (design review, 28 December 2026).**
Edges stay `aria-hidden`. Where a lesson wants to open what an arrow carried (distillation:
"each arrow opening its removed examples"), the adapter adds a `data` node beside the step
("37 removed: not valid JSON") and the person selects that.

**Loops: unrolled or folded (design review, 28 December 2026; decision 9).** A loop whose
rounds are few and differ (an agent's rounds, each with its own tool, verdict and result;
the evaluator's at most `MAX_ROUNDS` = 4) is **unrolled**: one box per round in order, as
the Browser tab's strip already does and as the agent-safety design requires ("a run with
five calls draws five call boxes"). A loop whose rounds are many and alike (training steps,
tokens written) is **folded**: one set of boxes, a `back` edge with `times`, and `rounds`
on each box. An unrolled loop that would pass the node limit is folded, with the sentence
"Folded: {n} rounds; each is a row in the table". The adapter decides and its test says why.

**Lanes (design review, 28 December 2026).** MCP (rank 4), inference internals ("drawn
twice side by side"), and intervening in a model ("three lanes side by side") each draw two
or three flows of the same task beside each other. So the component takes `lanes?:
{ title: string; record: FlowRecord }[]` as well as one `record`, rows aligned where nodes
share an id, and optional `across?: { fromLane, from, toLane, to, label }[]` for an arrow
between lanes (intervening's "copied from here" to "replaced here"). The limits apply per
lane. Narrow: lanes stack one above the other, each with its title. Lanes are built in the
first phase that needs them (MCP, phase 4), but the types are fixed in phase 1.

The component's props: `label` (the caption), `record` (a `FlowRecord`, or `undefined`
while loading), `error` (an error with a retry, from the screen's query),
`detail(node) => ReactNode` (the screen draws its own detail: inputs, outputs, bytes,
links to the exact request and reply), and optionally `selected` and `onSelect` so a
screen can keep the choice in its address, as the lab does elsewhere.

**Rules the component enforces** (each with a test):

1. `source` is required and always shown. A record without it is a programming error and
   draws the error state.
2. `plan` mode draws every node `not_started` and every edge `taken: null`, with the words
   "Nothing has run yet". A plan is accepted only from an adapter whose steps come from a
   server list or the code's own structure (each adapter's test names the server file).
   Where the plan is written in the web (the Workflows tab's `diagramFor` is), the adapter's
   test checks its step ids against the stage ids a recorded run in the server-made fixture
   holds, so the plan cannot drift from the code (design review, 28 December 2026).
   `example` mode says "An illustration, not a measurement of your lab" under the caption.
3. A figure's `null` shows "not recorded". A `worked_out` figure says so. The component
   never computes a figure itself; for a running step it shows no elapsed time unless the
   record carries one (the browser's clock and the server's differ).
4. A cycle among edges not marked `back` is refused (error state, and a thrown error in
   tests), so a loop is always drawn as a loop and labelled.
5. At most 40 nodes and 60 edges. A larger record draws the table only, with the sentence
   "Too many steps to draw; here they are as a table" (decision 6).

### The layout

A small layered layout in `layout.ts`, written and tested in the lab (decision 3):

1. **Check**: unique ids, every edge names two nodes, the edges without `back` form a
   graph with no cycle (Kahn's algorithm), within the limits.
2. **Layers**: each node's layer is the length of the longest path to it from a node with
   no incoming edge (forward edges only). Reading goes top to bottom, layer by layer.
3. **Long edges**: an edge that spans more than one layer gets a pass-through cell in each
   layer between, so it never crosses a box (the standard layered-layout method).
4. **Order within a layer**: each node's wanted column is the median of its parents'
   columns; ties keep the order the adapter gave. **One sweep down only** (design review,
   28 December 2026: the first draft also swept up, which lets a layer added by a live
   poll reorder the layers above it, so boxes would jump while a person reads them). With
   a downward sweep only, the layout is **append-stable**: adding nodes in later layers
   never moves an earlier box, which a test checks by growing an unrolled agent run one
   round at a time. Deterministic: the same record always draws the same way.
5. **Columns**: a node takes its wanted column if free, otherwise the nearest free one to
   the right; the grid has as many columns as the widest layer.
6. **Loops**: each `back` edge is drawn as a bracket in a gutter to the right, spanning
   from the earlier step's row to the later one's, with its label and `times` ("went back
   2 times: not approved"). Several back edges each get their own gutter lane, the
   shortest span innermost, so brackets never cross (design review).
7. **Narrow form** (design review): the same function also returns the narrow grid, in
   which every layer with more than one box becomes one group cell (decision 5). Both
   forms come from the layout; CSS chooses between them by container query, so nothing is
   measured in the browser.
8. **Edge labels**: one per receiving box in the channel row. Where several edges arrive at
   one box (five votes into the tally), their labels go to the table and the detail only.

The layout depends only on the nodes' ids and the edges, not on states or figures, so it
is memoised on a key of those and is not recomputed on every poll. It is about 150 lines
(Kahn's check, longest-path layers, dummy cells, one median sweep, columns), each step
tested alone on small graphs whose answer is worked out by hand in the test.

**Why not a library (design review, 28 December 2026, with sizes read locally).**
`dagre-d3-es` 7.0.14 is MIT; its layout and `graphlib` folders are about 148 KB of
unminified JavaScript, importing `lodash-es` 34 times and declaring `d3` ^7.9.0 as a
dependency. Its output is pixel positions computed from node sizes the caller supplies, so
HTML boxes whose text wraps (and grows at twice the text size) would have to be drawn,
measured, laid out and drawn again, and a live poll that changes a box's text could move
the graph. It handles cycles by reversing edges itself, which hides the loop the lesson
wants marked. Mermaid is already shipped, but only as lazy chunks loaded by the guides
(in the last build in the main checkout: `mermaid.core` 77 KB, 25 KB gzipped; the
flowchart chunk 67 KB, 21 KB; its dagre chunk 23 KB, 9 KB; and a shared chunk of 436 KB,
86 KB gzipped), it draws one image with no selectable HTML boxes, and its internal dagre
is not importable across those chunk boundaries. A layered grid of under 40 boxes needs
none of the crossing reduction those libraries buy. Decision 3 stands.

**Drawing.** Boxes are HTML `<button>` elements placed in a CSS grid (row = layer, column
from the layout), so their text wraps, scales with the person's text size and uses the
type tokens. Between two layers sits a channel row holding one SVG whose view box is in
column units (`0 0 cols 1`, `preserveAspectRatio="none"`, `vector-effect:
non-scaling-stroke`), so an edge's ends are column centres and nothing needs measuring in
the browser. The arrowhead is a mark on the top of the receiving box (CSS), so it is not
stretched. An edge's label is an HTML line in the channel row at the receiving column.
Edges and brackets are `aria-hidden`; what they say is in the box text and the table.

**Marks, not colour.** Each state has a word that is always visible on the box and a mark:
done ✓, failed ✕, running ● (still; no animation, so nothing needs turning off for
reduced motion), waiting ⏸, skipped "–" with a dashed border, not reached "·" with a
dotted border and the word "Not reached", not started ○ with a dotted border, stopped ■.
The marks are `aria-hidden`; the word is the meaning. The colour tokens `--status-ok`, `--status-danger`, `--status-info`,
`--status-warn`, `--status-idle` and their `-ink` and `-wash` forms add colour on top. A
taken edge is solid and thicker; an untaken one is dashed and thin; the table says which.
`kind` shows as a small word above the label ("model call", "code", "check", "you").
`tokenLiterals.test.ts` already fails any literal colour or font size in the TSX.

### Wide screens and 390 px

- **Wide** (the flow's own box at least 48rem, by container query): the drawing on the left,
  the selected step's detail on the right, the n8n-like shape the owner liked.
- **Narrow** (below a container width in rem, so it moves with the person's text size):
  the detail goes under the drawing, and **every** layer with more than one box is drawn
  as **one group box** holding its boxes as a column (design review, 28 December 2026:
  the first draft grouped only "more boxes than fit", which needs measuring and changes
  with the font; grouping every wide layer is decided by CSS alone). The group is headed
  from the parent's `fanOut`: before a run "All of these run" or "One of these is chosen";
  after one, "All of these ran" or "This one was chosen: {label}". Arrows go into and out
  of the group. So the page never scrolls sideways at 390 px, and the branching is still
  said in words (decision 5). This is checked at 390 px for the widest flow each screen
  can produce (votes at 5, the largest of `VOTE_CHOICES`; routing with its routes), in
  the screen's own spec **and in `e2e/wide-text.spec.ts`** (the wider-text check every new
  screen state joins), and at twice the text size from the header's text-size control.

### Keyboard, screen readers, selection

- The boxes are one stop in the tab order (a roving tab index, as `ProcessDiagram` and
  `FlowView` do): Tab reaches the selected box, or the first; arrow keys move in reading
  order (layer by layer, left to right; Right and Down forward, Left and Up back); Home
  and End; Enter or Space selects (`aria-pressed`). Each box's accessible name is its kind,
  label, state word and figures: "Model call. Attempt 1, qwen3:0.6b. Done. 812 ms, 143
  tokens written." (decision 4). **Reading order, exactly** (design review, 28 December
  2026): by layer, then by column within the layer, the same order in the wide grid, the
  narrow groups and the table; in lanes, lane by lane. So branches are read left to right
  in the order the layout placed them, and a screen reader hears the same sequence as the
  table. Each box also has a description (`aria-describedby`) naming where the run went
  next and why: "Went on to: Look in the cache (permit taken)"; "Not reached"; for a box
  with several outgoing edges, each with taken or not. The arrows are hidden, so without
  this the branch taken would be in the table only.
- The boxes say "show details" and carry `data-no-explain="view"`, counted in the
  components' exemption file, as `WorkflowDiagram`'s boxes do now (`controls.test.ts`).
- Selecting a box shows its detail in a labelled region (`aria-controls`); focus stays on
  the box.
- **The table twin**, `ProcessFlowTable`, sits under the drawing in a `<details>` "The
  steps as a table", inside `TableScroll`: one row per step in reading order with its
  number, kind, name, state, figures, "comes from" and "goes to" (with edge labels and
  whether each was taken, with each edge's figure), tags and highlight, and one row per
  loop; its caption carries the mode and the source line, and a last row the totals and
  the load note. It is built from the same record by the
  same layout order; a test checks that the drawing and the table list the same steps in
  the same order with the same words.
- **Live**: a single polite live region says only state changes, once each, joined per
  poll: "Attempt 1 done, 812 ms. Attempt 2 running." Nothing is announced when a poll
  changes nothing. Focus and selection survive every poll (boxes are keyed by id). This
  follows the agents tabs' rule "announces only the wake's end … keeps focus through
  polls" (`ActorTab.test.tsx`).

### States

- **Loading** (`record` undefined, no error): `Loading` from `components/StateViews.tsx`
  with the caption, "Loading the steps of this request".
- **Empty** (a record with no nodes): `Empty`, with what to do: "No requests yet. Send one
  above to see its steps."
- **Error**: `ErrorState` with the screen's retry; also for a record the component refuses
  (rule 1, 4), with the reason in words.
- **Plan**: drawn, every box "Not started", the sentence "Nothing has run yet".
- **Too large**: the table only (rule 5).

## The first use: one gateway request, step by step

**The tab as it now is (design review, 28 December 2026).** This design's base, `c391f6eb`,
is older than the gateway's phase 4 (merged on main at `c8894cf8`). On main the tab's
sections are one list numbered from 2 after Connect: 2 What a gateway is for (with
`GatewayDiagram`), 3 The gateway's settings, 4 Send one request, 5 Experiments, 6 What
counts as the same, 7 The request log, 8 Cost, then Try it from a terminal (phase 5's "The
same idea elsewhere" will go before the terminal). The builder rebases onto main first.

Where, in two places:

- **Under each sent request** (section 4, `SentCard` in `GatewaySend.tsx`), above the
  existing "Where the time went" bars, which stay: the person has just pressed Send, and
  the flow says which way that request went; the bars say how long each part took.
- **For an opened log line** (section 7). Today a line's details open in an extra row
  *inside* the log's `TableScroll` (`colSpan` 11), which scrolls sideways on a phone since
  `e4c332ab`; a flow drawn in that cell would be as wide as the table and scroll with it,
  and its container query would see the table's width. So the opened line's details move
  out of the table into a region under it (the Details button keeps `aria-expanded` and
  `aria-controls`), and the flow is drawn there.

The purpose drawing `GatewayDiagram` stays where it is (section 2): it shows three callers
and why a gateway exists, which a single request's path does not (decision 7).

**The adapter, `gatewayFlow(line: LogLine): FlowRecord`.** The steps are the order of
`Gateway.handle` in `server/modellab/agents/gateway/core.py`, numbered there "1. check",
"3. limit", "4. cache", "5. in flight", then the attempts and "7. store and answer":

| Box | Kind | Shown when | State from | Figures (exact field) |
| --- | --- | --- | --- | --- |
| Check the request | code | always | `outcome == "refused_request"` → failed, with `error` as the note; else done | time: `check_ms` (measured from the request's start to the end of the checks, so it includes checking the body and making the cache key); null when the caller's name was refused before the checks were timed ("not recorded") |
| Rate limit | check | always | `outcome == "limited"` → failed with `stateNote` "429, retry after {retry_after} s", or, when `retry_after` is null (the gateway already keeps buckets for as many callers as it can, `error == "gateway_callers"`), "429, the gateway keeps no more callers' buckets"; `bucket` null after a passed check → skipped with note "This experiment takes no permit" | permits before and after: `bucket.before`, `bucket.after` (count, of `bucket.capacity`); no time (the code does not time it) |
| Look in the cache | check | always after the limit | `cache`: hit → done, `stateNote` "Hit"; miss → done "Miss"; skip, off, damaged → skipped with that word | time: `lookup_ms` (null when not looked: "not recorded") |
| Room with Ollama | check | every request that got past the cache (design review: the first draft drew it only for `full`, so a passed check would vanish) | `full` → failed "503, the gateway is full"; otherwise done, with `stateNote` "Ollama was also working on something else" when `other_ollama_work` | none (an immediate count, not a wait: `core.py` answers 503 at once) |
| Attempt *n*, *model* | model | attempt 1 always (named `attempts[0].model`, or `model_asked` when nothing was sent, then not reached); attempt 2 only when `attempts` has a second entry (the line does not record whether a fallback was set up, and `overall_ended` is removed before the line is written, so the adapter never says why no second attempt was made) | `ended == "ok"` → done; `refused_by_lab` → failed "Refused by the lab before sending: Ollama's cloud features are not attested off"; `injected` → failed "The lab refused this attempt itself (the experiment's planted failure)"; otherwise failed with `stateNote` from `ended` and `status` | time: `ended_ms − started_ms` (two readings of the gateway's clock, the same figure the bars and the attempts table show; a `refused_by_lab` attempt has no `wall_ms` key and an injected one a `wall_ms` of 0 that was never measured, so `wall_ms` is not used); tokens read `usage.prompt_eval_count`, tokens written `usage.eval_count` (basis `reported`, by Ollama); bytes in the detail |
| Answer (end) | end | outcome `answered`, `answered_by_fallback`, `cached` | done, with `stateNote` "From the cache" or "By the fallback model" | — |
| Refused, Limited, Full, Timed out, Failed (end) | end | the matching outcome | failed | `status` |
| Check the answer | check | `check` not null | `check.passed` → done "Passed", else failed "Failed" | — |

Every box after the one where the request ended is `not_reached`. Edges: each
step to the next, labelled with what decided it ("permit taken", "miss",
"hit", "attempt failed: {ended}, trying the fallback"); each step that can end the request
has an edge to its end box, `taken` true only on the path this line took. A hit's edge goes
from the cache straight to the answer, past the attempts (a long edge, so the attempts
show as not reached beside it). `total`: `gateway_ms` (measured), and "the steps' times added
up" (worked out: `check_ms + (lookup_ms or 0) + sum of attempts' (ended_ms − started_ms)`),
with the remainder "the gateway's own work between steps" (worked out). **Read in
`core.py` (design review, 28 December 2026):** all these come from one monotonic clock;
`check_ms` runs from the start, `lookup_ms` from after the limit, each attempt from its own
start, and `gateway_ms` is read in `finish` after all of them, so the intervals do not
overlap and lie inside `gateway_ms`; the in-flight step is a count, not a wait. The
remainder can still come out up to 0.1 ms per term below 0, because `_ms` rounds each
figure to 0.1 ms; below 0 it is shown as "under 0.5 ms". It holds the limit, the in-flight
count, keeping the bytes and storing the reply, none of which is timed alone.

**Fixture lines phase 1 adds (design review).** The server-made `gatewayFixture.json` has
lines for seven of the eight outcomes but none for `full`, none with a `refused_by_lab` or
`injected` attempt, none with the cache `off` or `damaged`, and none limited for want of a
caller's bucket. Phase 1 adds them through the fixture writer in
`server/tests/test_gateway_fixture.py` (not by hand), so phase 1 touches server test code.

**What it teaches that the page does not now.** On the same screen, a cached request's
flow stops before the attempts and takes a fraction of the time; a limited one stops at the
second box with the permits at 0; a fallback shows two attempt boxes, the first failed, and
the time the first cost. The person reads the difference from their own log lines.

**Tests.** Every `OUTCOMES` value draws a path ending at its own end box (fixture lines from
`gatewayFixture.json`, which the server writes and its drift test checks; if a value has no
fixture line, phase 1 adds one through the server test, not by hand). The adapter's list of
outcomes is compared with the fixture's, so a new server outcome fails a test. One
end-to-end spec: send a request twice from the tab, see "Miss" then "Hit" under each sent
request and the attempts "Not reached" on the second; open both log lines and see the same;
by keyboard only; at 390 px with no page scroll, with wider text and at twice the text
size; in both themes.

## How the other ranked screens would use it

- **Workflows** (`workflowFlow(record, pattern)`): the nodes and edges `diagramFor` writes
  now, without hand-placed `col`/`row` (the layout places them); states from `nodeState`,
  kept and moved into the adapter (its tests move with it); figures per step: time
  `ended_ms - started_ms` (worked out from the run clock's two readings), tokens from the
  step's `calls` joined to `calls[].usage`. `fanOut: "one"` for routing's choice (the chosen
  route's edge taken, the others skipped, `route.right` in the detail), `"all"` for
  sections and votes. Parallel steps say "all of these run", not "at the same time": the
  existing `ParallelBars` shows whether their times overlapped, which is measured. The
  evaluator's loop is a `back` edge with `times` from `rounds.length - 1`; the approval box
  is `person`, `waiting` while the record waits. Durable runs show `stateNote` "Replayed
  from the journal". When this ships, `WorkflowDiagram.tsx` is deleted. **Labels and
  states (design review, 28 December 2026):** `diagramFor`'s box labels ("The code reads
  the facts") are written in the web, not read from the record; the adapter uses each
  recorded stage's own `label` where a stage exists and `diagramFor`'s only for the plan,
  under rule 2's drift test. `nodeState`'s ten states map onto the component's eight:
  `idle` → not started, `skipped` ("Not reached") → not reached, `passed` and
  `check_failed` → done and failed with `stateNote` "Passed the check" or "Failed the
  check", `replayed` → done with "Replayed from the journal", and an `altered` stage keeps
  "injected" as a tag. The evaluator's rounds (at most 4) are unrolled (decision 9).
- **Agent patterns** (`patternFlow(record)`) (design review, 28 December 2026: unrolled,
  not folded): one row of boxes per round in order (model call, the tool it asked for with
  the host's verdict, the result), then the end reason as the end box, as the Browser
  tab's strip does and as the agent-safety lesson needs; a refused or unknown tool is that
  round's verdict box, failed, with the verdict's word. A run whose unrolled flow passes
  the limit (the call budget allows 12, about 38 boxes) is folded into one model-call box
  and one tool box with a `back` edge and `times`. The detail panel links each box to
  `Trajectory`'s row, which stays as the full list. Live from `Active.live.steps`; a new
  round appends a layer and moves nothing above it.
- **MCP**: two lanes, "tool loop" and "code mode", for the same task (one above the other
  when narrow), model calls and MCP calls counted from `totals`. This phase builds lanes.
- **Training run** (`trainingFlow(phases, events)`) (design review, 28 December 2026): a
  folded loop, data, transfer, forward, backward, optimiser, with `rounds` = steps done
  and each phase's seconds and share of the time (measured, from `run.phases`), and
  evaluation and checkpoint as side steps with how many times each ran. Live while
  training. The phases are measured as they are summed by the run's own code; the flow
  says nothing finer than `run.phases` records.
- **Knowledge search**: eight boxes from `SearchTimings` in the server's order, the question's
  and the passages' encodings as two boxes both feeding "score and rank" (a dependency;
  whether the code runs them one after the other is read and said, **(not verified)**,
  phase 6), times measured; the table under the receipt stays.
- **Dataset build**: four boxes from `build_report.stages` with times; during a build,
  boxes before the live `stage` are done "by the order the code runs them" (`stateNote`
  says so, since the live event names only the current stage) and have no time until the
  report is written.

## How the lessons designed today would use it

**What the five designs actually ask for (design review, 28 December 2026; each read in its
own worktree under `.claude/worktrees/`).** All five plan their own drawing; none cites
this one. This design **owns the shared component**; each lesson should use
`components/processFlow/` and drop its own:

| Lesson | Its own component today | What it asks of a flow | Covered by |
| --- | --- | --- | --- |
| Evaluation (`agent-a6e69a…`) | `FlowDiagram.tsx` in its feature | Boxes naming the person's models, prompts and counts "drawn from the run's own plan"; scorers as a fan (four code scorers and a judge); **the box each section is about highlighted** | `plan` and `recorded`; `fanOut: "all"`; `highlight` |
| Agent safety (`agent-ac4c20…`) | `SafetyFlow.tsx` "in the style of `WorkflowDiagram`" | Three sources fanning into call 1; **one box per call** (unrolled); each text box "trusted" or "untrusted" in words, a box holding planted text marked by word and outline pattern; host-check boxes only for switches that were on, each with its verdict; drawn from a saved run before any run; "stacks vertically below 640 px" | unrolled loops; `tags`; `highlight` for the planted text; `recorded` from the evidence file; the narrow form replaces its own stacking rule |
| Inference internals (`agent-a4db2c…`) | a new shared `components/FlowDiagram.tsx` (its decision 7, which defers to another design's component if one exists) | One decode step **drawn twice side by side** (without and with the cache); each box's shapes, e.g. `(1, H, T, D)`; a step-through with Next and Back | `lanes`; `Figure.text`; the screen's Next and Back drive `selected` |
| Distillation (`agent-a64e14…`) | `PipelineFlow.tsx` | An 11-step pipeline with **the count surviving each box** and **each arrow the count removed with the reason**, each arrow opening its removed examples; "planned" figures before a set exists | `Figure` with basis `planned`; `FlowEdge.figure`; a `data` node per removal to select |
| Intervening in a model (`agent-a8abad…`) | `ThreeRuns.tsx` | **Three lanes** (clean, corrupted, corrupted with one patch), each the forward pass's boxes with heads as small boxes; the chosen site outlined "copied from here" on one lane and filled "replaced here" on another, with an arrow between lanes; downstream boxes "recomputed", upstream "the same as the corrupted run"; the diagram follows a cell chosen in a heatmap | `lanes` and `across`; `highlight` and `tags`; controlled `selected`. Its lanes may pass 40 boxes in all (blocks × (heads + 4) + 4 each): the limit is per lane. It is a forward pass, which this design otherwise leaves to Explore; it belongs here because every box carries that run's own value and the swap is the lesson |

Each lesson's review should replace its own component with this one; if a lesson builds
before phase 1 is merged, it waits for it rather than writing its own. What follows was
this design's first expectation, kept for its notes on records. The rule for all five: a lesson's
server records its steps as a list `stages: [{id, label, state, started_ms, ended_ms,
…figures}]`, the shape `workflows.py` and `build_report.py` already use, so its adapter is
a few lines.

- **Evaluation**: one evaluation run as a flow: freeze the cases, run the model on each
  (one box with `rounds` = cases), grade by code or by a judge (`fanOut: "all"` when both),
  add up. Each case's own path (passed, failed, judge disagreed) in the detail.
- **Agent safety**: an agent run with its guards as boxes (the request check, the
  allow-list, the person's approval, the output check), each refusal an end box with the
  rule that refused it. The Patterns adapter (rank 3) is the base; a blocked injection
  reads as the path stopping at the guard.
- **Inference internals**: prompt reading then token-by-token writing as a loop with
  `times` = tokens written, the key-value cache's reused positions as a figure. Only the
  generation loop's steps, not the model's 21 operations (those stay in Explore).
- **Distillation**: a job pipeline (the teacher writes answers, filter, train the student,
  compare): `plan` mode before the job, `live` during it, `recorded` after, from its
  `stages` record.
- **Intervening in a model**: two flows of the same prompt, "as it is" and "with the
  change", the changed step marked in `stateNote`, the outputs compared in the detail.

## Limits and failure modes

| Limit | Value | How it was chosen, and how it is checked |
| --- | --- | --- |
| Nodes, edges | 40, 60 per lane | The largest flows ranked here: workflows' durable chain with the check, 9; votes at 5 (`workflows.VOTE_CHOICES` is 3 or 5), 8; an unrolled agent run at the call budget of 12 (`service.MAX_BUDGET`), about 38 (read in the code, design review). 40 leaves room for lessons. Phase 1 measures drawing time for 40 nodes in Vitest (jsdom) and in the end-to-end run, and lowers the limit if a redraw on poll takes more than one frame at 60 Hz on the owner's Mac. |
| Boxes side by side before grouping | from the container width and the box's minimum width token | Checked at 390 px and 1280 px in the end-to-end spec. |
| Figures on a box | 3 | More go to the detail and the table. |
| Live announcement | one per poll, state changes only | Vitest with two polls that change one box and one that changes none. |
| Poll rate | the screen's own (700 ms agents, 650 ms knowledge) | Unchanged; the component fetches nothing. |

A busy machine changes every time shown; each adapter puts the record's own load note
beside the total where the record has one (the gateway's `other_ollama_work`: "Ollama was
also working on something else during this request").

## Deliberately left out, and why

- **Editing, wiring, dragging, zooming.** It shows what the code did; nothing is built by
  drawing. Zoom is not needed under 40 nodes.
- **Animated playback.** The owner's rules forbid mandatory motion; the states are still
  marks and words. A screen that wants playback keeps its own (Explore, Chat).
- **Replacing `LearningFlow` or Mermaid guides.** They explain fixed ideas; the last review
  already cut the generic ones.
- **Fixed-vocabulary diagrams on screens with no run** (Map, Follow, Microscope, tuning,
  settings). See the constraint above.
- **Server changes in the first phases.** Every field used exists; phase 1 adds fixture
  lines through the server's test code only. Recording per-stage
  times for n-gram and classic jobs is a later choice (decision 8).

## Phases

Each is one builder and one reviewer, shippable and testable alone. None needs a quiet
machine; none runs a model in a gate (the gateway's fixture is written by the server's code
against a stand-in Ollama).

1. **The component and the gateway request path** (web, plus the gateway's fixture writer
   in server test code). Rebase onto main first (the tab changed at `c8894cf8`).
   `processFlow/` with the layout (both forms), the drawing, the table twin, states,
   keyboard and live announcement, and the full types including `lanes` (drawn from phase
   4); `features/agents/gatewayFlow.ts`; the flow under each sent request and for an
   opened log line, the details moved out of the log table. Tests: the layout (layers,
   long edges, determinism, append-stability, loops must be marked, gutter lanes, the
   narrow form, limits); the component (each state's word and mark, the reading order,
   each box's "went on to" description, roving keys, selection kept across a re-render,
   the table lists what the drawing lists, one announcement per change, "not recorded",
   plan and example words, the too-large table); the adapter against every outcome in
   the fixture, including the lines phase 1 adds; the end-to-end spec above and an entry
   in `e2e/wide-text.spec.ts`. Glossary entry only if "flow diagram" appears in page text.

   **As built (28 December 2026, branch of lab-e5i; reviewed the same day, the review's
   changes marked "(review)").**
   - *Files.* `web/src/components/processFlow/`: `types.ts`, `layout.ts`, `prepare.ts`
     (the rules, plan mode's states, the layout memoised on ids and edges, lane alignment),
     `words.ts` (the words the drawing and the table share), `ProcessFlow.tsx` and `.css`,
     `ProcessFlowTable.tsx`, and a test beside each. Features import the files directly
     (`components/processFlow/ProcessFlow`, `/types`); there is no index.
   - *Public props.* `ProcessFlow` takes `label` (the caption); `record?: FlowRecord`
     (undefined while loading) or `lanes?: { title, record }[]` with `across?: { fromLane,
     from, toLane, to, label }[]` (lane indices from 0); `error?` and `retry?` (the screen's
     query); `loading?` (the loading line) and `empty?: { title, hint? }`; `detail?(node,
     lane)` returning the screen's own detail; and `selected?` with `onSelect?(key)` to
     control the selection, where a key is the node id, or `<lane>:<id>` with lanes
     (`flowKey(lane, id, true)`). The table twin is drawn by the component (in a
     `<details>` "The steps as a table", or alone when a lane is too large).
   - *Data shape.* As above, plus `marks` (agent safety's review), the `share` unit
     (inference internals' review) and (review) a `score` unit for a signed figure with no
     unit of its own, such as a logit difference, shown "+8.92" or "−8.87" (intervening's
     design asked for it). A figure's basis is said beside it: "(reported)",
     "(worked out)", "(planned)"; measured says nothing; `null` says "not recorded".
   - *Layout.* Within a layer the nodes and the pass-through cells are placed in the order
     they came, each at the lower median of its parents' columns or the nearest free column
     to its right: a node by its place in the record, a pass by the later of its edge's two
     ends. Placing in that order (rather than sorting by wanted column) is what makes it
     append-stable: a node appended later, with the edges into it, is placed after every
     earlier box and pass. (Review: the build placed all nodes before all passes, so a node
     appended beside an earlier edge's pass took its column and moved the box below; 300
     random graphs grown a node at a time now check it.) Appending never moves a box's grid
     cell; a lane to the right of a lane that grows wider does move right.
   - *Edge labels (review).* Where several arrows reach a box and one is labelled, its label
     sits where that arrow starts in the channel (a hit's "hit" on the line past the
     attempts), unless another label is there. A label on an arrow not taken reads "Not
     taken: …".
   - *Drawing.* One CSS grid for all lanes, so boxes in the same layer share a row; a lane
     is shifted down so the boxes it shares with the first lane line up. (Review) Columns are
     one width, at most 16rem, with no column gap (the boxes keep a margin), so a one-column
     flow is a column of boxes rather than full-width rows, a column's centre is exactly
     its column units, and the drawing takes its own width beside the detail. Each channel's SVG
     is absolutely placed, so the row's height comes from its labels and a minimum, not
     from the view box. Wide and narrow are one set of boxes: in the narrow form (container
     below 48rem) the layer wrappers stop being `display: contents` and become blocks, each
     layer of several boxes a group headed from its parent's `fanOut` (or "Side by side in
     the wider drawing" when its boxes have no one parent with a fan-out), pass-through
     cells and SVG are hidden, and channels become "↓" with their labels.
   - *Arrows between lanes* are words on both boxes ("copied from here: to Corrupted,
     attn"), in the box's description and in the table ("goes to" on the box it leaves,
     "comes from" on the box it reaches). (Review) When the two boxes share a grid row, which
     lanes of the same steps do (intervening's three runs share every id), the arrow is also
     drawn: under that row, down from one box, across, and up into the other, placed in
     percentages of the grid's width, its words in the empty column between lanes beside the
     box it points to. Nothing is measured. Boxes in different rows keep the words only, and
     the narrow form (lanes stacked) shows words only. Two arrows across under the same row
     would overlap; no lesson designed so far draws two.
   - *Words added.* A fan-out box says on itself, as the narrow group does, "One of these
     is chosen" or "This one was chosen: {label}" (or "All of these run/ran"). A loop's
     bracket says "Went back {n} times to {label}: {edge label}".
   - *The gateway.* `gatewayFlow(line, { figures })` computes every figure the table above
     names (attempt time as `ended_ms − started_ms`, rounded to 0.1 ms; Ollama's counts as
     reported; the totals and the remainder, "under 0.5 ms" below 0), and its tests check
     them. The build drew the tab's flow with no figures, reading the design review's "what
     the flow adds there is the branch taken, not the times" as "show none". (Review) The tab
     now draws it with `figures: "time"`: one figure a box, the step's own time (the same
     number "Where the time went" draws), the permits left on the limit (which the code does
     not time), none on a box not reached or a cache not looked in, and the gateway's time as
     the total, so a hit's flow and a miss's can be compared on the boxes, which is what this
     section says the flow teaches. Ollama's counts, the bytes and the remainder stay in the
     attempts table and the bars. A box's detail says where the rest is. Labels use the tab's
     words for an attempt's end ("ended at its time limit: trying the fallback"), not the
     server's code word. Only the end box the request reached is drawn;
     a hit's long edge passes the room and attempt 1, both "Not reached"; a request that
     takes no permit (an experiment) shows the limit skipped. The Answer box is shown for
     the three answered outcomes and is followed by "Check the answer" when the line has a
     check. An opened log line's details are now a region under the table, named "Details of
     request {id}", which the row's Details button controls.
   - *Fixture.* `test_gateway_fixture.py` now also writes `flow_lines`: full (the in-flight
     count set to its bound), a lab-refused attempt (the local-only attestation removed for
     one send), the injected attempt and the time limit's request (read from those
     experiments' lines), the cache off, the cache damaged (its index written as bad JSON,
     then `reopen`), and a limit for want of a caller's bucket. The facts the drift test
     compares include each line's outcome, status, error, cache and attempts' ends. Making
     the file again dated its ids 28 December, so the web tests that named ids or times now
     read them from the fixture.
   - *Measured.* 40 boxes in Vitest's jsdom on the owner's Mac under a load of about 58:
     first draw 96 ms, redraw 35 ms. Not measured in a browser: no screen draws 40 boxes
     yet, so the limit stays 40 until one does (phase 3's longest agent run is the first).
   - *Not done.* Lanes are drawn and tested in the component but used by no screen; no
     glossary entry (no page says "flow diagram").
2. **Workflows onto the component.** `workflowFlow.ts`; delete `WorkflowDiagram.tsx`; move
   `nodeState`'s tests and its state mapping; recorded labels; the plan's drift test;
   add figures. Existing `WorkflowsTab.test.tsx` and the agents end-to-end spec keep
   passing; one new spec step: votes at 5 and routing at 390 px with no page scroll.

   **As built (28 December 2026, branch of lab-e5i; not yet reviewed).**
   - *Files.* `features/agents/workflowFlow.ts` (`planFor`, `workflowPlan`, `workflowFlow`,
     `CHECK`) and its test; `WorkflowDiagram.tsx` deleted with its styles (the `ag-node`
     state, gate and focus rules, `ag-diagram__head`, `ag-flowrun`); the drawing styles the
     tab's fixed idea drawings and the other tabs still use are kept.
   - *A server-made fixture.* No fixture held a run of every workflow made by the server's
     code (`workflowEvidence.json` is real runs, `durableEvidence.json` has no drift test),
     so `server/tests/test_agents_workflow_fixture.py` writes `workflowFixture.json` through
     the real routes against the fake Ollama: every workflow with every step reached, a chain
     stopped at gate 1 on purpose, a misroute, no majority, the evaluator approving in round
     2 and running out of rounds, an approval waiting, approved and rejected, a durable run,
     and a chain read back while each of its calls was out (`live`). The drift test compares
     each run's stages (id, label, kind, state, calls, source, altered), state, end and check.
     No server code changed: stages already carry `started_ms` and `ended_ms`.
   - *Plan and labels.* The plan uses the server's own stage labels, not `diagramFor`'s
     (which had drifted: "Gate 1: numbers in the facts?" against the server's "Gate 1: are
     the numbers in the facts?"), so a box has one name before and after a run; the test
     checks every recorded stage's id and label against the plan and every planned step
     against a recorded stage. The approval step is therefore "Waiting for your approval",
     the server's label, even once decided (its state and note then say what you chose).
   - *States and edges.* As this section's mapping, plus: a step a live or waiting run has
     not reached is "Not started", not "Not reached"; a route the router did not choose is
     skipped, "Not chosen", and the chosen edge says "chosen: a misroute" or "chosen: the
     route the task was written for"; a run that ended before its last step gets one arrow
     from the stage where it ended to the check, labelled with the tab's end word ("stopped
     by a gate", "you rejected it"), since `execute` checks the answer after any end. A
     stage's own `detail` is its note on the box (a gate's verdict, the route chosen, each
     review's verdict, the tally), except a tool stage's (the durable write's idempotency
     key). The component's "before a run" for an undecided edge reads "not yet" in a live
     record (a change to `words.ts`).
   - *Figures.* One a box: the stage's time, `ended_ms − started_ms`, basis measured (as the
     gateway's attempts; this section said "worked out", but a duration read from one clock
     twice is the clock's measurement); "not recorded" for a finished stage without times
     (the approval's write); none while running or waiting. Tokens and each call's context
     stay in the detail. The total: the run's time and model calls.
   - *What `WorkflowDiagram` showed, and where it is now.* Each workflow's steps before a run
     (section 3): now the plan, "Nothing has run yet". Ten states: mapped as above. A box
     standing for every evaluator round with "· n rounds": now one box a round. "· injected":
     the tag "injected". The loop arrow "not approved": the plan's loop; a run's rounds are
     unrolled with "not approved" on each arrow. Taken edges thicker: still. Boxes with
     stages as buttons with Enter and Space and every box a tab stop: one tab stop with
     arrow keys (decision 4), every box selectable (a not-reached box's detail says so).
     Opening on the stopped, waiting or running step, else the review: kept (the last
     review). The detail beside the drawing, focused on choice: the component's detail
     region, focus staying on the box (the design's rule); it keeps the stage's input,
     output, calls, tokens and Inspect context. The list "The steps of this run in words":
     replaced by the table twin. Sideways scroll for wide workflows: replaced by the narrow
     groups. The unit and end-to-end tests that named boxes by the old names now use the
     component's names.
   - *Found by screenshots.* The plan's source line holds a file path, one long word that at
     twice the text size widened the flow's grid past 390 px: `.pf__source` now wraps
     anywhere and the flow's children may shrink (a change to `ProcessFlow.css`). Gates'
     "passed" labels took the one label place under a failed gate, hiding "stopped by a
     gate": removed. A running model stage said "No model call: code only" (its call is not
     in the stage until the reply): it now says the call is out. A label ending "?" was
     followed by "." in a box's description: fixed in `words.ts`.
   - *Tests.* `workflowFlow.test.ts` (13); `WorkflowsTab.test.tsx` updated; the e2e spec gains
     the plan at five votes and a votes and a routing run by keyboard with `flowFits` (390 px
     both themes, wider text, twice the text size, 1440 px), moved to `e2e/helpers/flowFits.ts`
     from the gateway spec; `wide-text.spec.ts` adds the two runs.
   - *Not done.* Section 5 shows a live flow only for a running run opened from the list, as
     before; following the batch's current run is phase 3's (agent patterns).
3. **Agent patterns' rounds.** `patternFlow.ts`, unrolled, live during a run, folded past
   the limit; Vitest against recorded runs in the agents fixtures, including one grown
   round by round to check nothing moves; an end-to-end step on a fixed-workflow and a
   tool-loop run with the stand-in model.

   **As built (28 December 2026, branch of lab-e5i; not yet reviewed).**
   - *Files.* `features/agents/patternFlow.ts` and its test; `PatternRunFlow.tsx` (the flow
     with each box's detail); the Patterns tab draws it in section 5 above `Trajectory`,
     which stays the full list, and in section 3, under the batch's progress, for the run
     going now ("The run going now, step by step").
   - *Boxes.* One a step of `record.steps`, in its order: each model call ("Call n, role",
     its note what the reply did), each tool request (its call with arguments as the label,
     the host's verdict word as the note; refused or failed is failed, needing approval is
     stopped), the plan's check ("The code checks the plan", with the steps planned), an
     unreadable reply ("The host reads the reply", failed, the reason); then the end box
     (the tab's end word, `ended_detail` as the note when it is not an answer) and the
     code's check. Tools one reply asked for sit side by side under the call and all lead
     to the next call ("results sent back"); the call says "All of these ran" only when the
     host ran every one. The fixed workflow's tools (the code calls them) run one after
     another.
   - *Figures.* A call's time is its `wall_ms` (the time the list shows, measured by the
     Ollama client); a tool's is the characters sent back to the model (the length of the
     result the host added, counted); the plan's, its steps. A call still out has none.
   - *Folding.* Past 40 boxes or 60 arrows: "Model calls" and "Tool requests", each with
     how many times it ran, a loop back with its count, then the end and the check, and the
     note "Folded: n rounds; each is a row in the list of steps below". The fixture's run
     that asks for three tools a reply until 12 calls are spent is folded.
   - *Live: a server change.* The section's "live from `Active.live.steps`" was not enough:
     that holds the last six steps only, and a call's entry was saved only with its reply,
     so a poll never showed a call out. `Run.save_sent` (runner.py) now also saves the record
     when a call is sent; the agents lab's batches set it (service.py), a sleeping agent's
     wake does not (its test requires no call saved before the reply). The live flow reads
     the full record with `useRun(active.current)`, which polls while the record says
     running and stops when it ends or the view unmounts, as the tab already did. A call
     out is drawn last, running, "Sent; waiting for the reply". Boxes are keyed by the
     call's number or the step's place, which only grow, so a poll appends and moves none;
     the selection is kept. The workflows fixture was remade (its live reads now hold the
     call out; the drift test passed with no other change).
   - *Fixture.* `server/tests/test_agents_pattern_fixture.py` writes `patternFixture.json`
     through the real routes against the fake Ollama: fixed, a tool loop with two tools in
     one reply and a refused tool, ReAct with an unreadable reply, plan then execute, a plan
     that is not JSON, the 12-call loop, and a tool loop read at each of its four calls.
   - *Detail.* A call: its counts, reply text and Inspect context; a tool: its arguments and
     what was sent back; the plan: its steps; the check: its rule and reasons; the end: the
     answer. "Show this step in the list" moves focus to the step's row (rows now have ids
     and the list is named "Every step, in order").
   - *Found by screenshots.* A tool call as the label is one long word: at twice the text
     size it widened the detail past 390 px (`.pf-detail` now wraps its title anywhere, a
     change to `ProcessFlow.css`). "Model call / Model call 1" repeated itself: the label is
     "Call 1, agent". "All of these ran" would have been wrong with a refused tool in the
     group. The list link stretched across the detail: now a small button in a line.
   - *Tests.* `patternFlow.test.ts` (9, including the live reads and a tool loop grown step
     by step, no box moving); `AgentsLab.test.tsx` opens a box and follows its link to the
     row; `e2e/agents.spec.ts` gains a fixed and a tool-loop run by keyboard with
     `flowFits`, and a run going now served poll by poll (the first box keeps its place and
     focus).
4. **MCP pair, and lanes.** The two lanes for one task; Vitest; one end-to-end step.

   **As built (28 December 2026, branch of lab-e5i; not yet reviewed).**
   - *Files.* `features/agents/mcpFlow.ts` (`mcpFlow`, `partnerOf`, `mcpPair`) and its test;
     `McpRunFlow.tsx` (the flow, its partner and each box's detail). Section 6 draws it above
     the list of steps (`McpRun`, which stays the full account; its rows now have ids and the
     list is named "Every step, in order"); section 5 draws the run going now under the batch's
     progress, whose short list of live steps stays. No change to `components/processFlow/`.
   - *The pair.* The opened run's partner is a saved run by the other method with the same
     task, model, server, settings and seed, not running: one from the same batch first (a
     batch of both runs each seed by both), else the newest; what the run list does not hold is
     checked on the partner's record (`partnerDiffers`: the model's digest, the question, the tools
     listed, the server's version), and a partner that differs is named and not drawn (review).
     A drawn pair says what it was matched on and that one pair's times do not show which method
     is faster; a partner from another batch, that its times depend on the computer's load then. Lanes are tool calls first, code mode
     second; only "List the server's tools" shares an id, so both lanes start on the same row
     and the one with fewer round trips ends sooner. A sentence above says whether the two are
     from one batch, or that no partner exists yet ("run Both"). Each lane's total: model calls,
     MCP tool calls and the run's time, from `totals`. No arrow between lanes: no step of one
     run feeds a step of the other, so `across` is not used.
   - *Boxes.* The `tools/list` exchange (its time; the tools listed as its note); each model
     call (`wall_ms`; its note what the reply did, "Wrote a program" in code mode); tool calls:
     each tool request with the host's verdict and its `tools/call` exchange's time, those of
     one reply side by side under the call (as the Patterns tab); code mode: each program round
     (its state in the interpreter's words, its time) and then **one box for the tool calls the
     program made**, with how many in its note ("5 calls: ..."; not `rounds`, whose "Ran 5 times"
     read as one call run five times, review) and their exchanges' times added up (worked out),
     the tools named in its note. A box per program call would put five boxes side by side in
     the code-mode lane and make the pair scroll sideways at 1440 px; and they went to the
     program, not to the model, which the arrow words say ("its tool calls", "only what it
     printed", "how it ended"). A reply with no program is the program box, skipped. Then the
     end and the check. A lane past 40 boxes is the component's table only (no folding).
   - *Live.* The server already saves an MCP run when a call is sent (phase 3's `save_sent` is
     set for every batch), so no server change. The live flow reads the record with `useRun`,
     which polls while it runs and stops on its end, an error or unmount; while the code-mode
     run of a batch of both goes, the batch's finished tool-calls run is beside it. Box ids are
     a call's number or a step's place, which only grow; the selection is kept by id.
   - *Fixture.* `server/tests/test_agents_mcp_flow_fixture.py` writes `mcpFlowFixture.json`
     (`MODELLAB_WRITE_MCP_FLOW_FIXTURE`, described in `scripts/environment_variables.py`)
     through the real routes against the fake Ollama: best-run by both methods in one batch,
     read while each of its five calls was out, and loss-drop by both with a host refusal and
     a refused program; with the run list and the methods. Its drift test compares each run's
     calls, steps, exchanges, end and check.
   - *Found by screenshots.* Figure labels "time, the tools/call exchange" made every tool box
     two lines longer: now "time", the detail naming the exchange. A check's failure note read
     "Failed. Failed the check": now "Did not pass" with the first reason; a program's error
     note "Failed while running" likewise ("An error ended it while it ran"). At twice the text
     size with wider text the list's check rule (`get_run(run_id=run-c)`, one long word) passed
     390 px: it now wraps anywhere (`mcp.css`).
   - *Tests.* `mcpFlow.test.ts` (8: every fixture run drawn, both methods' boxes and figures, the
     refusals and every program ending, no note repeating its state word, live reads appending
     without moving a box, the partner rule, the two lanes' shift); `McpTab.test.tsx` gains the
     pair by keyboard with its link to the list, a run alone, and the run going now (focus and
     selection kept); its older assertions now look in the list, since the flow repeats some
     words. `e2e/agents-mcp.spec.ts` gains the pair and the refusals with `flowFits`, and a
     code-mode run going now (the first box keeps its place and focus); `wide-text.spec.ts` the
     two pairs.
5. **Dataset build.** The live and recorded build flow; Vitest against a build report
   fixture; end-to-end on the built-in sample's build.

   **As built (28 December 2026, branch of lab-e5i; not yet reviewed).** `buildStages.ts`
   (the stage names and meanings, moved out of `BuildReport.tsx` so the table and the flow
   share them, with `BUILD_STAGES` in the order `builds.py` runs them), `buildFlow.ts` (the
   adapter) and `BuildStagesFlow.tsx`, drawn inside the build report under its last
   observation, so it shows for a ready build in the "Build report" view and for a building,
   failed or cancelled one under the actions. The LearningFlow, the stages table and every
   other part of the report stay. A departure from the line above: `builds._record_stage`
   writes the report into the dataset's record at the start of every stage and closes the
   stage before it, so a stage that has finished has its measured time even during the build;
   nothing is marked done "by the order the code runs them". Boxes: one for each recorded
   stage, its figure the stage's end less its start (ms below a second, so a few ms is not
   "0 s"); the stage under way is running with no figure and no note (the record's note says
   once that a time is recorded when the next stage starts); stages not yet recorded come
   from `BUILD_STAGES` (Spark's split only for the Spark processor), "Not started" while it
   builds and "Not reached" after a failure or cancel, their arrows not taken. A failed stage
   carries the server's error message; a cancelled one "Cancel was pressed while it ran"; an
   interrupted one "The lab stopped while it ran; no end was recorded". Total: elapsed time
   and the saved record files' size. No end box. A dataset with no report draws nothing; its report's words say there are no stage
   times to draw (review).
   Live: only while the dataset is building, the page listens to `dataset.progress` for that
   dataset and reads the dataset again when the event's stage changes (progress within one
   stage reads nothing); the ready and failed events already read it. Ids are the stage
   names, so a read moves no box. Fixture: `buildFlowFixture.json`, written by
   `server/tests/test_dataset_build_flow_fixture.py` (`MODELLAB_WRITE_BUILD_FLOW_FIXTURE=1`)
   from real background builds with the reader in a child process: one read through the
   route at each stage's start, one refused by its reader, one cancelled; its drift test
   compares stages, outcomes and errors. Found by screenshots: times under a second read
   "0 s" (now ms), and the running note repeated the record's note (dropped); at twice the
   text size with wider text the failed state's error code (`fixture_reader_failed`) passed
   390 px (`datasets.css` now wraps it). Tests: `buildFlow.test.ts` (7), three in
   `BuildReport.test.tsx` (finished with the table kept, refused, a build going now with focus
   and places kept), a flow step in the real build's e2e test plus a live build served from
   the fixture, and a `wide-text.spec.ts` entry for the four states. No change to
   `components/processFlow/`.
6. **Knowledge search.** Read whether the two encodings run in sequence and say it; the
   flow under the receipt; Vitest; end-to-end on the stand-in encoder's search if the
   suite has one, otherwise skipped with the reason.

   **As built (28 December 2026, branch of lab-e5i; not yet reviewed).**
   - *Read in the code: one after the other.* Every path encodes the question first, then
     the passages, never together. The scratch encoder: `dense.rank_dense` encodes the
     question (one row), reports `encoding_question` done, then encodes the passages in
     batches of up to 32 (`MAX_ENCODER_ROWS`), in the lab's own process. MiniLM:
     `minilm_worker._run`, a separate process with `torch.set_num_threads(1)`, reads the
     tokeniser's files, prepares the input, checks the weights (both checks' times are added
     into `asset_verification_ms`), loads the model, encodes the question, then the passages;
     scoring and the map run back in the lab. Word search encodes nothing: open the snapshot,
     then `rank_bm25`. The page says so in one sentence above the flow.
   - *Files.* `features/knowledge/searchFlow.ts` (`STEPS` per kind, `STEP_LABELS`, which the
     receipt's timings table now also uses, `searchFlow`) and its test; `SearchRunFlow.tsx`
     (the sentence, the flow and each step's detail: what that step of the code does) and its
     test; drawn in "Search only" just above "Question-time measurements", which stays as it
     was.
   - *Boxes.* One for each step the receipt's kind runs, in the code's order, every one done
     (a receipt is saved only for a finished search), one figure each: the step's time from
     `timings`, measured ("not recorded" when null, as in a receipt older than the field).
     Notes from the record: the passages counted, "n passages ranked of m" or the no-match
     reason, the map's unavailable reason or "The question has no place on it". MiniLM's
     worker steps carry the tag "in the MiniLM process". Edges: the chain, "then, one after
     the other" from the question's box to the passages', and a long edge "the question's
     vector" from the question's box past the passages' to the scoring (only that arrow into
     the scoring is labelled, so its label is drawn). The total: `elapsed_ms` (measured; it
     starts after the snapshot is opened) and the steps inside it added up (worked out), with
     the note that the rest is work no step times (for MiniLM, such as starting its process:
     the practice example's real MiniLM search took 4,120 ms against 256 ms of steps).
   - *No plan, no live flow, no failed flow.* The live job names one coarse stage
     (`running_minilm` covers six steps), and a search that fails or is stopped saves no
     receipt; its job's error is shown by `WorkStatus` as before. So the flow is drawn only
     from a saved receipt.
   - *Fixture.* `server/tests/test_knowledge_search_fixture.py` writes `searchFixture.json`
     through the real route (a word search, one matching nothing, a scratch encoder trained
     for one step, the encoder given a blank question), cut to the fields the flow reads; the
     code's own progress reports for an encoder search; and `minilm_order`, read from the
     worker's source with `ast` (the worker needs the pinned runtime and weights, which a
     fresh clone lacks). The drift test compares each receipt's timed steps, counts and
     reasons, and the two orders. `MODELLAB_WRITE_SEARCH_FIXTURE` is described in
     `scripts/environment_variables.py`. The web test also reads the MiniLM timings of the
     practice example's real search.
   - *Shared component (small).* `words.ts`: a measured time above 0 and below 0.05 ms reads
     "under 0.1 ms", not "0 ms" (word search's steps take tenths of a millisecond).
   - *Found by screenshots.* Two labelled arrows into the scoring drew neither label: the
     passages' count moved to their box. A total of 4,120 ms beside boxes summing 256 ms read
     as an error: the steps added up and the note were added. At twice the text size the
     search form's question field (its own 20-character width) passed 390 px, before this
     phase: the fields in `.kb-fields` may now shrink (`knowledge.css`).
   - *Tests.* `searchFlow.test.ts` (8), `SearchRunFlow.test.tsx` (3), a `ProcessFlow` test of
     "under 0.1 ms"; `e2e/knowledge-base.spec.ts` opens a word search's step by keyboard and
     runs `flowFits`; `e2e/scratch-encoder.spec.ts` checks a real encoder search's six boxes
     and the sentence; `e2e/wide-text.spec.ts` draws each kind (`knowledge-search-fixture.ts`
     shows a real word search's receipt with the encoder kinds' recorded identities and
     times). No MiniLM search runs end to end (it needs the optional runtime and weights).
   **Review (28 December 2026).** The order was checked in `dense.rank_dense`,
   `retrieval.search_snapshot` and `minilm_worker._run`: one after the other, question first,
   on every path. Word search's step now says what `rank_bm25` does with repeats and passage
   length. Seen in a browser: each kind, a search that ranked none ("None ranked: …" on the
   scoring box) and a receipt that cannot be read (the screen's error state). A search job that
   fails saves no receipt; its error is shown by the work status, and no flow is drawn.
   Unverified: a MiniLM search's flow from a receipt this lab made (the drawings use the
   practice example's recorded MiniLM timings), and its "Open verified snapshot" time, which
   that record does not hold.
7. **Training run's loop** (design review, 28 December 2026). `trainingFlow.ts` from
   `run.phases` and the run's evaluation and checkpoint events, live and recorded, beside
   `WhereTimeGoes`; Vitest against the runs fixtures; one end-to-end step on the e2e
   suite's tiny run.

   **As built (28 December 2026, branch of lab-e5i; not yet reviewed).**
   - *No server change.* `training/loop.py`, `timing.py` and `routes.py` are not locked
     (`worker.py` is), but nothing needed changing: the run, its `/metrics` (a step row every
     step with its loss, the evaluation rows, `saved`: every checkpoint and snapshot the run
     recorded, removed ones included) and its `/phases` already hold every box's state, count
     and figure. The order is `train_gpt`'s, read in the code.
   - *Files.* `features/runs/trainingFlow.ts` and its test; `TrainingLoopFlow.tsx` and its
     test; on the run page a section "The training loop" (GPT runs, not encoders) under the
     loss chart and the tiles, with the page's explanation link for the training loop. It
     takes the page's metrics as they are (live rows gathered and redrawn every 150 ms,
     `metrics.ts` FLUSH_MS) and the phase timings from the query "Where the time goes" uses,
     read only when the run measured them: no request or redraw of its own. Nothing the page
     showed is moved or removed; "Where the time goes" keeps its chart and tables.
   - *Boxes (decisions 9 and 10).* "Save the starting weights" when a checkpoint at step 0
     is recorded; the five parts of a step once, named as "Where the time goes" names them,
     each with `rounds` = steps done; one arrow back from the update, "the next step", with
     `times` = steps − 1; evaluation, checkpoints and snapshots as side steps off the update,
     each labelled with its interval and counted from the records (a lesson run's evaluation
     "with each checkpoint"; snapshots "Off for this run", skipped, at interval 0). What
     follows evaluation ("then a save, if one is due on that step, then the next step") and a
     snapshot ("then the next step") is said in words, not drawn (an arrow back from each drew
     three more brackets and squeezed the boxes to half their width); in a live run an
     arrow to a side step not yet run is undecided, not "not taken"; then the end: Finished or Stopped (reached from the
     checkpoint, which `is_last` and Stop both save), Failed or Interrupted (reached from the
     step, "after step n was recorded" with the record's message: the record does not say
     which part of the next step failed). A queued run is a plan. Live (running, paused):
     the five parts are running or waiting, the end "not started", counts and figures grow;
     ids and arrows never change, so nothing refolds mid-run.
   - *Figures.* The latest step's loss on "Making predictions" and the latest held-back loss on
     "Evaluating progress" (measured; shown to three places through the figure's `text`, as
     the shared units have no loss); with phase timing on, each box's share of the measured
     time (worked out, as "Where the time goes" adds it). The total: steps done of those
     planned and, timed, the measured time a step; the note gives "other step work"'s share,
     or says phase timing was off.
   - *Fixture.* `server/tests/test_training_flow_fixture.py` trains tiny GPT runs through the
     routes and reads them back as the page does: finished and timed, untimed, one long run
     read while running, paused and stopped, and a failed run (its eighth batch made to raise
     `OSError` in the test, standing for a token file that went away). Drift test on shapes.
     `MODELLAB_WRITE_TRAINING_FLOW_FIXTURE` is described in `scripts/environment_variables.py`.
   - *Shared component (small, additive).* `words.ts`: a share above 0 and below 0.05% reads
     "under 0.1%"; `types.ts`: an optional `FlowNode.after`, words for what follows a box
     with no arrow out, used in place of "The run ended here". Each has a component test.
   - *Found by screenshots.* A side step's detail said "The run ended here": `after`.
     "Moving to the device: 0%" for a time that was not 0: "under 0.1%". A queued run's
     total said "steps done: 0" and its note "phase timing was off" for a run that will time
     its phases: a plan's total is its planned steps, and the note says when the shares will
     appear. The checkpoints' share includes the starting save (timed as a checkpoint), and
     says so.
   - *Fixed on the way (existing).* At twice the text size at 390 px the "Where the time
     goes" chart and its breakdown table pushed the page sideways: its grid columns are
     `minmax(0, 1fr)` and the table sits in `TableScroll`. The run page's header progress
     and the loss chart's legend still reach past 390 px at twice the size (not part of this
     phase), so the run page's check there is of the loop itself.
   - *Tests.* `trainingFlow.test.ts` (8), `TrainingLoopFlow.test.tsx` (3); `e2e/lab.spec.ts`:
     the timed run's loop by keyboard and its sizes (`loopFits`: flowFits's checks, with
     the loop alone at twice the text size), and the live run's "Making
     predictions" keeping focus while its count grows. The run screen's existing tests pass;
     the flow is not shown a second error when the metrics cannot be read at all.
   **Review (28 December 2026).** Every box checked against `train_gpt`, `compute_gradients`
   and `update_weights` (clipping is inside "Updating weights"; no accumulation or mixed
   precision); the section now says that setting the learning rate and clearing gradients
   happen between the parts, untimed. Shares checked by hand against a 24-step run's `/phases`
   (they and "other" make the whole; `other` is the timer's remainder). Fixed: the loop's
   bracket was drawn past the side steps' row, 450 to 550 px from the boxes it joins, so a lone
   loop now takes the first free column beside its boxes (`Loop.beside` in `layout.ts`); a
   snapshot step that is off carried "0%" (now no figure, and its arrow says "never: the
   snapshot interval is 0"); "other" was rounded to a whole per cent (now as the boxes'
   shares); a lesson's evaluation detail listed step 0, which its count leaves out; the time a
   step says it includes evaluation and saves. Seen at 150 ms redraws: no box remounted, focus
   kept, the live region silent while only counts change. The run page at twice the text size
   at 390 px still reaches 391 to 420 px through the header's `.progress__text` ("step … of
   100,000"), running, queued and stopped; the loss legend did not overflow in these runs. *Later the
   same day (lab-97v, 82ea59f6) the count wraps under its bar; the review re-ran
   `header-run-readout-text-size.spec.ts` (passes) and added `e2e/training-loop-failed.spec.ts`:
   a failed run's loop by keyboard, its end box "Failed" with the record's message, and the
   whole page within 390 px in both themes with wider text and at twice the text size.*

Order: 1, then 2, then 3 to 7 in any order (each touches one feature). The five lessons
adopt it in their own phases once 1 is merged (and lanes once 4 is).

## Risks, and what a reviewer should press on

- **Decoration creeping back.** Press on every box: which field set its state, which field
  is its figure. A box the adapter writes without a record field is a finding.
- **"All of these" read as "at the same time".** Parallel in the code is not concurrency on
  this machine; only measured overlap may say "at the same time".
- **Inferred states.** The dataset build's earlier stages are inferred from order; the
  `stateNote` must say so. No other inference is allowed.
- **The browser's clock.** No elapsed time for a running step unless the server sent it.
- **Narrow layout.** The group box must keep the branch's meaning in words; check the
  widest real flows, not a two-box example.
- **Live region noise** and **focus loss** on 700 ms polls.
- **Layout determinism.** The same record must always draw the same; snapshot the layout's
  output, not the DOM.
- **Controls registry.** The boxes' `data-no-explain="view"` counts must be updated, or
  `controls.test.ts` fails.

## Decisions taken, for the owner to overrule

1. **What "add that everywhere it makes sense" means.** (a) Flow diagrams of real runs, not
   an editor; (b) an n8n-like editor where the person builds workflows by wiring boxes; (c)
   flow diagrams on every screen, including fixed explanations. **Taken: (a).** The lab
   teaches what its code does; (b) is a product of its own and would teach a tool; (c)
   would undo the 19 December review.
2. **One component or one per screen.** **Taken: one**, with an adapter per screen; the
   Workflows tab's drawing moves onto it.
3. **Layout: the lab's own code or a library.** (a) A small layered layout in
   `layout.ts`, with tests; (b) `dagre-d3-es` 7.0.14, already in the lockfile as Mermaid's
   dependency, added as a direct dependency (installs offline from the lockfile; its size
   and licence **(not verified)**, believed MIT); (c) `elkjs`, which `package.json` already
   removes from Mermaid, large **(not verified)**; (d) Mermaid itself, which draws an image
   with no selectable boxes. **Taken: (a)**: the graphs have under 40 boxes, mostly chains
   with a few branches and loops, and the lab's layout can be read and tested like its
   other teaching code. *Review, 28 December 2026: confirmed, with the sizes and reasons
   under "Why not a library"; (b) would also mean measuring HTML boxes in the browser.*
4. **Keyboard: one tab stop with arrow keys, or every box a tab stop** (as
   `WorkflowDiagram` now). **Taken: one tab stop**, as `ProcessDiagram` and `FlowView` do;
   a 20-step flow would otherwise be 20 Tab presses to pass.
5. **A wide flow on a phone: grouped column or sideways scroll in its own box.** **Taken:
   grouped**, headed "All of these run" or "One of these is chosen", so the branch is said
   in words and nothing scrolls; sideways scroll inside the box (as tables do) is the
   fallback if the review finds a flow the grouping cannot draw. *Review: every wide layer
   is grouped below the width, chosen by CSS, rather than only layers that do not fit.*
6. **More than 40 steps.** **Taken: the table only**, saying why. The alternative, folding,
   is already what loops do.
7. **The gateway's purpose drawing.** (a) Keep `GatewayDiagram` for purpose and add the
   request's flow in the log; (b) replace it with the flow in plan mode. **Taken: (a)**: the
   three callers are the reason a gateway exists, and they are not steps of a request.
8. **Recording per-stage times for n-gram and classic jobs.** (a) Not now; (b) a shared
   server helper recording `{stage, start_ms, end_ms}` for every job, as `build_report.py`
   does. **Taken: (a)**; (b) when a lesson needs a job's flow (distillation is the likely
   first), in that lesson's phases.
9. **A loop: unrolled or folded** (design review, 28 December 2026). (a) Always folded
   (the first draft's agent patterns); (b) unrolled when rounds are few and differ, folded
   when many and alike or past the limit. **Taken: (b)**: an agent's rounds each carry a
   different tool, verdict and result, which a fold hides; the agent-safety lesson needs
   one box per call, and the Browser tab already draws its actions unrolled. Training
   steps and tokens written stay folded.
10. **A training run's loop** (design review). (a) Leave Runs as it is; (b) rank 6, phase
    7; (c) rank it first, before the agents screens. **Taken: (b)**: it is where a person
    learning how models are trained would most expect a flow, but `WhereTimeGoes` already
    gives its times, so the flow adds the loop's shape only. The owner may move it up.
11. **Worked examples in the component** (design review). (a) Records and plans only (the
    first draft); (b) also `example` mode, for a fixed worked example whose numbers the
    lab's code computed, with a recompute test. **Taken: (b)**: it is what the 19 December
    review put in place of the boxes it removed (`sampleWalk.json`), and the evaluation and
    agent-safety designs both draw a saved example before any run.
12. **Who owns the shared component** (design review). This design, at
    `components/processFlow/`; the five lessons of 28 December use it and drop their own
    (`FlowDiagram.tsx` twice, `PipelineFlow.tsx`, `SafetyFlow.tsx`, `ThreeRuns.tsx`).

## What could not be established

- ~~Whether the gateway's steps' times can add up to more than `gateway_ms`~~: read in
  `core.py` by the review; only by rounding, up to 0.1 ms a term.
- ~~The largest vote count~~: 5 (`VOTE_CHOICES`); evaluator rounds at most 4.
- ~~Whether the knowledge search encodes the question and the passages one after the other~~:
  it does, question first, on every path (phase 6's as-built notes).
- ~~`dagre-d3-es`'s size and licence~~: MIT, sizes under "Why not a library". `elkjs`'s
  is not read (it is not installed: `package.json` removes it).
- ~~How long a redraw of 40 boxes takes in the browser~~: measured by the review of 28 December
  in Chromium (the end-to-end harness, 1440 px, a 1-minute load of 29 on the owner's Mac): the
  agents fixture's 12-call run cut to 9 rounds drew 38 boxes unfolded, with no task of 50 ms or
  more while the page drew; ten arrow-key moves between boxes took 25 to 33 ms each to two
  frames. A throwaway spec, removed; the limit stays 40.
