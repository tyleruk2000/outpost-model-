# Flow diagrams of real runs, one shared component

Draft for the owner, ticket `lab-e5i` (related: `lab-sf8.2` and its epic `lab-sf8`).
Written 28 December 2026 by a design agent with the owner away; he delegated design and
build that day. Not approved; nothing in it is built. Calls made for him are marked
**(call)** and listed under "Decisions taken, for the owner to overrule".

Every statement about the lab is read from the code at `c391f6eb`. The agent opened no
outside page and ran no model. Anything believed but not checked is marked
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

So this design adds no diagram of fixed vocabulary. **Every box the new component draws is
a step the server's code ran (or, before a run, a step the code will run, read from the
server's own list), with that step's own state and measured figures.** The component
cannot be given a box without a source line saying which record or code it comes from.
The 38 `LearningFlow` uses stay as they are (see the audit); this is not a replacement for
them.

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
| Edge lesson | (screen not built: `features/edge/` holds only `edgeApi.ts`) | — | To be decided by its own design | — |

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
| 6 | Dataset build | Low | Low | Earlier stages stay visible during a build. |
| — | Everything else in the table | — | — | Leave as is, for the reason given there. |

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
/** What happened at one step. Never shown by colour alone: each has a word and a mark. */
type StepState = "not_started" | "running" | "done" | "failed" | "skipped" | "waiting" | "stopped";

/** A number the record holds, or one worked out from numbers it holds. */
interface Figure {
  label: string;                      // "time", "tokens read", "permits left"
  value: number | null;               // null shows "not recorded", never 0
  unit: "ms" | "s" | "tokens" | "bytes" | "count" | "permits";
  basis: "measured" | "worked_out";   // worked out shows "worked out" beside it
}

interface FlowNode {
  id: string;
  label: string;                      // the step's own name, as the record or the server's list gives it
  kind: "model" | "code" | "check" | "tool" | "person" | "data" | "end";  // a word and a mark, not a colour
  state: StepState;
  stateNote?: string;                 // the record's own word when it says more: "Replayed from the journal", "429, retry after 7 s"
  figures?: Figure[];                 // at most 3 on the box; all of them in the detail and the table
  fanOut?: "all" | "one";             // its outgoing edges: all of them run, or one is chosen
  rounds?: number;                    // a step inside a loop: how many times it ran
}

interface FlowEdge {
  from: string; to: string;
  label?: string;                     // what it carries or why it was taken: "miss", "412 tokens", "not approved"
  taken: boolean | null;              // null before a run
  back?: true;                        // goes back to an earlier step (a loop); must be marked
  times?: number;                     // how many times a loop went back
}

interface FlowRecord {
  mode: "live" | "recorded" | "plan"; // plan: before any run, the steps the code will run
  source: string;                     // shown under the caption: "Request g-0042, logged 28 Dec 2026 at 14:02"
                                      // or "The steps in server/modellab/agents/workflows.py; nothing has run yet"
  nodes: FlowNode[];
  edges: FlowEdge[];
  total?: Figure[];                   // the whole run's figures, shown once under the drawing
}
```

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
   columns; ties keep the order the adapter gave. One sweep down, one up. Deterministic:
   the same record always draws the same way, which the tests depend on.
5. **Columns**: a node takes its wanted column if free, otherwise the nearest free one to
   the right; the grid has as many columns as the widest layer.
6. **Loops**: each `back` edge is drawn as a bracket in a gutter to the right, spanning
   from the earlier step's row to the later one's, with its label and `times` ("went back
   2 times: not approved").

The layout depends only on the nodes' ids and the edges, not on states or figures, so it
is memoised on a key of those and is not recomputed on every poll.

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
reduced motion), waiting ⏸, skipped "–" with a dashed border, not started ○ with a dotted
border, stopped ■. The colour tokens `--status-ok`, `--status-danger`, `--status-info`,
`--status-warn`, `--status-idle` and their `-ink` and `-wash` forms add colour on top. A
taken edge is solid and thicker; an untaken one is dashed and thin; the table says which.
`kind` shows as a small word above the label ("model call", "code", "check", "you").
`tokenLiterals.test.ts` already fails any literal colour or font size in the TSX.

### Wide screens and 390 px

- **Wide** (the flow's own box at least 48rem, by container query): the drawing on the left,
  the selected step's detail on the right, the n8n-like shape the owner liked.
- **Narrow**: the detail goes under the drawing. A layer with more boxes than fit side by
  side (two at 390 px, with the box's minimum width) is drawn as **one group box** holding
  its boxes as a column, headed "All of these run" or "One of these is chosen" from the
  parent's `fanOut`. Arrows go into and out of the group. So the page never scrolls
  sideways at 390 px, and the branching is still said in words (decision 5). This is
  checked by the end-to-end spec at 390 px for the widest flow each screen can produce
  (votes with its largest count, routing with its routes).

### Keyboard, screen readers, selection

- The boxes are one stop in the tab order (a roving tab index, as `ProcessDiagram` and
  `FlowView` do): Tab reaches the selected box, or the first; arrow keys move in reading
  order (layer by layer, left to right; Right and Down forward, Left and Up back); Home
  and End; Enter or Space selects (`aria-pressed`). Each box's accessible name is its kind,
  label, state word and figures: "Model call. Attempt 1, qwen3:0.6b. Done. 812 ms, 143
  tokens written." (decision 4).
- The boxes say "show details" and carry `data-no-explain="view"`, counted in the
  components' exemption file, as `WorkflowDiagram`'s boxes do now (`controls.test.ts`).
- Selecting a box shows its detail in a labelled region (`aria-controls`); focus stays on
  the box.
- **The table twin**, `ProcessFlowTable`, sits under the drawing in a `<details>` "The
  steps as a table", inside `TableScroll`: one row per step in reading order with its
  number, kind, name, state, figures, "comes from" and "goes to" (with edge labels and
  whether each was taken), and one row per loop. It is built from the same record by the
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

Where: the Gateway tab's request log (`features/agents/GatewayLog.tsx`). Choosing a line
in the log (already a table) shows that request's flow beside it. The purpose drawing
`GatewayDiagram` stays where it is (section 1 of the tab): it shows three callers and
why a gateway exists, which a single request's path does not (decision 7).

**The adapter, `gatewayFlow(line: LogLine): FlowRecord`.** The steps are the order of
`Gateway.handle` in `server/modellab/agents/gateway/core.py`, numbered there "1. check",
"3. limit", "4. cache", "5. in flight", then the attempts and "7. store and answer":

| Box | Kind | Shown when | State from | Figures (exact field) |
| --- | --- | --- | --- | --- |
| Check the request | code | always | `outcome == "refused_request"` → failed, with `error` as the note; else done | time: `check_ms` (measured from the request's start to the end of the checks, so it includes checking the body and making the cache key); null when the caller's name was refused before the checks were timed ("not recorded") |
| Rate limit | check | always | `outcome == "limited"` → failed with `stateNote` "429, retry after {retry_after} s"; `bucket` null after a passed check → skipped with note "This experiment takes no permit" | permits before and after: `bucket.before`, `bucket.after` (count, of `bucket.capacity`); no time (the code does not time it) |
| Look in the cache | check | always after the limit | `cache`: hit → done, `stateNote` "Hit"; miss → done "Miss"; skip, off, damaged → skipped with that word | time: `lookup_ms` (null when not looked: "not recorded") |
| Room with Ollama | check | outcome `full` | `full` → failed "503, the gateway is full" | none |
| Attempt *n*, *model* | model | attempt 1 always (named `attempts[0].model`, or `model_asked` when nothing was sent, then skipped); attempt 2 only when `attempts` has a second entry (the line does not record whether a fallback was set up) | `ended == "ok"` → done; otherwise failed with `stateNote` from `ended` and `status` | time: `wall_ms` (measured, the upstream call); tokens read `usage.prompt_eval_count`, tokens written `usage.eval_count`; bytes in the detail |
| Answer (end) | end | outcome `answered`, `answered_by_fallback`, `cached` | done, with `stateNote` "From the cache" or "By the fallback model" | — |
| Refused, Limited, Full, Timed out, Failed (end) | end | the matching outcome | failed | `status` |
| Check the answer | check | `check` not null | `check.passed` → done "Passed", else failed "Failed" | — |

Every box after the one where the request ended is "skipped" (not reached). Edges: each
step to the next, labelled with what decided it ("permit taken", "miss",
"hit", "attempt failed: {ended}, trying the fallback"); each step that can end the request
has an edge to its end box, `taken` true only on the path this line took. A hit's edge goes
from the cache straight to the answer, past the attempts (a long edge, so the attempts
show as skipped beside it). `total`: `gateway_ms` (measured), and "the steps' times added
up" (worked out: `check_ms + (lookup_ms or 0) + sum of attempts' wall_ms`), with the
remainder "the gateway's own work between steps" (worked out). Remainders below 0 cannot
occur by construction (`check_ms` and the attempts' times are taken inside `gateway_ms`)
**(not verified for the in-flight wait; phase 1's test against recorded fixture lines
checks it, and if a line breaks it the remainder is not shown)**.

**What it teaches that the page does not now.** On the same screen, a cached request's
flow stops before the attempts and takes a fraction of the time; a limited one stops at the
second box with the permits at 0; a fallback shows two attempt boxes, the first failed, and
the time the first cost. The person reads the difference from their own log lines.

**Tests.** Every `OUTCOMES` value draws a path ending at its own end box (fixture lines from
`gatewayFixture.json`, which the server writes and its drift test checks; if a value has no
fixture line, phase 1 adds one through the server test, not by hand). The adapter's list of
outcomes is compared with the fixture's, so a new server outcome fails a test. One
end-to-end spec: send a request twice from the tab, choose each log line, see "Miss" then
"Hit" and the attempts skipped on the second; by keyboard only; at 390 px with no page
scroll; in both themes.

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
  from the journal". When this ships, `WorkflowDiagram.tsx` is deleted.
- **Agent patterns** (`patternFlow(record)`): one model-call box and one tool box with a
  `back` edge "the model asked for a tool" and `times` = the number of tool rounds;
  verdict exits (refused, unknown tool, bad arguments, needs approval) as labelled edges
  with counts; the end reason as the end box. The detail panel lists the rounds, each
  linking to `Trajectory`'s row, which stays as the full list. Live from
  `Active.live.steps`.
- **MCP**: two flows side by side (one above the other when narrow), "tool loop" and "code
  mode", for the same task, model calls and MCP calls counted from `totals`.
- **Knowledge search**: eight boxes from `SearchTimings` in the server's order, the question's
  and the passages' encodings as two boxes both feeding "score and rank" (a dependency;
  whether the code runs them one after the other is read and said, **(not verified)**,
  phase 6), times measured; the table under the receipt stays.
- **Dataset build**: four boxes from `build_report.stages` with times; during a build,
  boxes before the live `stage` are done "by the order the code runs them" (`stateNote`
  says so, since the live event names only the current stage) and have no time until the
  report is written.

## How the lessons designed today would use it

The five designs (`docs/superpowers/specs/2026-12-28-*-design.md`) did not exist when this
was written, so each line is what this design expects; **each lesson's own design decides,
and should cite this one rather than draw its own.** The rule for all five: a lesson's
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
| Nodes, edges | 40, 60 | The largest flow ranked here: workflows' chain with the check, 9; votes at the largest count the screen allows plus 4 **(not verified: phase 2 reads the server's maximum)**. 40 leaves room for lessons. Phase 1 measures drawing time for 40 nodes in Vitest (jsdom) and in the end-to-end run, and lowers the limit if a redraw on poll takes more than one frame at 60 Hz on the owner's Mac. |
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
- **Server changes in the first phases.** Every field used exists. Recording per-stage
  times for n-gram and classic jobs is a later choice (decision 8).

## Phases

Each is one builder and one reviewer, shippable and testable alone. None needs a quiet
machine; none runs a model in a gate (the gateway's fixture is written by the server's code
against a stand-in Ollama).

1. **The component and the gateway request path** (web only). `processFlow/` with the
   layout, the drawing, the table twin, states, keyboard and live announcement;
   `features/agents/gatewayFlow.ts`; its place in the log. Tests: the layout (layers, long
   edges, ordering is deterministic, loops must be marked, limits); the component (each
   state's word and mark, roving keys, selection kept across a re-render, the table lists
   what the drawing lists, one announcement per change, "not recorded", plan words, the
   too-large table); the adapter against every outcome in the fixture; the end-to-end spec
   above. Glossary entry only if "flow diagram" appears in page text.
2. **Workflows onto the component.** `workflowFlow.ts`; delete `WorkflowDiagram.tsx`; move
   `nodeState`'s tests; add figures. Existing `WorkflowsTab.test.tsx` and the agents
   end-to-end spec keep passing; one new spec step: the widest votes and routing flows at
   390 px with no page scroll.
3. **Agent patterns' loop.** `patternFlow.ts`, live during a run; the loop's count and the
   exits; Vitest against recorded runs in the agents fixtures; an end-to-end step on a
   fixed-workflow and a tool-loop run with the stand-in model.
4. **MCP pair.** The two flows for one task; Vitest; one end-to-end step.
5. **Dataset build.** The live and recorded build flow; Vitest against a build report
   fixture; end-to-end on the built-in sample's build.
6. **Knowledge search.** Read whether the two encodings run in sequence and say it; the
   flow under the receipt; Vitest; end-to-end on the stand-in encoder's search if the
   suite has one, otherwise skipped with the reason.

Order: 1, then 2, then 3 to 6 in any order (each touches one feature). The five lessons
adopt it in their own phases once 1 is merged.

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
   other teaching code.
4. **Keyboard: one tab stop with arrow keys, or every box a tab stop** (as
   `WorkflowDiagram` now). **Taken: one tab stop**, as `ProcessDiagram` and `FlowView` do;
   a 20-step flow would otherwise be 20 Tab presses to pass.
5. **A wide flow on a phone: grouped column or sideways scroll in its own box.** **Taken:
   grouped**, headed "All of these run" or "One of these is chosen", so the branch is said
   in words and nothing scrolls; sideways scroll inside the box (as tables do) is the
   fallback if the review finds a flow the grouping cannot draw.
6. **More than 40 steps.** **Taken: the table only**, saying why. The alternative, folding,
   is already what loops do.
7. **The gateway's purpose drawing.** (a) Keep `GatewayDiagram` for purpose and add the
   request's flow in the log; (b) replace it with the flow in plan mode. **Taken: (a)**: the
   three callers are the reason a gateway exists, and they are not steps of a request.
8. **Recording per-stage times for n-gram and classic jobs.** (a) Not now; (b) a shared
   server helper recording `{stage, start_ms, end_ms}` for every job, as `build_report.py`
   does. **Taken: (a)**; (b) when a lesson needs a job's flow (distillation is the likely
   first), in that lesson's phases.

## What could not be established

- Whether the gateway's steps' times can add up to more than `gateway_ms` for any logged
  line (believed not; phase 1 checks recorded lines).
- The largest vote count and route count the Workflows tab allows, and so its widest flow.
- Whether the knowledge search encodes the question and the passages one after the other.
- `dagre-d3-es`'s and `elkjs`'s sizes and licences.
- What the five lessons designed today will record; their designs decide.
- How long a redraw of 40 boxes takes in the browser; phase 1 measures it.
