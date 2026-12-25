# Agents lab, the rest of the epic: Outpost's tools over MCP, memory, guardrails and cost

Draft for the owner. Not approved. Nothing in it is built.

Epic `lab-lsz` ("Project 6: Agents lab"). Written 25 December 2026 by a design agent with
the owner absent. Where the brainstorming skill would ask the owner a question, the
question is written under "Decisions for the owner" with the options, a recommendation
and the reason, and the design carries on with the recommendation. Calls made for the
owner in the text are marked **(call)**. Every statement about the lab is read from the
code on `main` at `ba9dbfb7`; statements about Outpost are read from the owner's
read-only checkout at `/Users/tylerallen/Documents/projects/outpost` (its `HEAD` was
`e72ea925`, committed 25 December 2026) and, where said, from revision `2ff2e7f` that the
recorder pins. Anything not verified is marked **(not verified)**. Nothing was fetched
from the internet.

This design does not replace [the Agents lab design of 5 December](2026-12-05-agents-lab-design.md)
or [the agentic workflows design of 6 December](2026-12-06-agentic-workflows-design.md);
both are built. It covers what the epic asks for that they left out.

## Intent

The owner's brief for the project (28 November, in the
[programme design](2026-11-28-deeper-look-design.md), item 7): "what companies are doing
with the agentic thing". An agent is a model run in a loop that can call tools and act on
the results, shown with nothing hidden, and then the things companies build on it: tool
design, multi-step tasks, memory, retrieval as a tool, several agents, the Model Context
Protocol, guardrails and permissions, evaluating whether an agent did the job, cost and
failure modes. "Outpost already offers read-only tools to a model and to other programs
over MCP, so Outpost's own tools are the worked example."

**Who uses this outside the lab.** A developer who has an application full of useful data
(Outpost: a household's library, map, supplies, plans, radio and weather) and wants a model
to answer questions from it. They have to decide which operations to offer as tools, how to
describe each so a small model picks it and fills its arguments, how results enter the
model's input, which checks stand between the model's text and the application, how to tell
whether it works, and what it costs. They also have to decide whether to offer the same
tools to other programs, which is what MCP is for. The owner is exactly this person: he
built Outpost's tools and its MCP endpoint, and the lab is where he learns how they look
from the model's side and from another program's side.

**The real problem this release solves.** The Agents lab today teaches the loop on three
made-up garden tools that live inside the lab. The learner never sees a real application's
tools, never sees a tool described by one program and offered to a model by another (MCP),
never sees memory that outlasts one run, and the lab's own Map marks guardrails and cost as
"Not in the lab yet". This release fills those four gaps, keeping the lab's rules: one
local model, every byte saved, failures shown as they happened.

## What exists today (read in the code, 25 December 2026)

### Built and closed under this epic

All five children are closed (`lab-lsz.1` to `.5`); the epic is open only for the owner's
own reading of the screens (ledger, owner decision 16, "comprehension feedback").

| Part | Where | What it does |
| --- | --- | --- |
| Loop and runner | `server/modellab/agents/runner.py` | `Run.call` sends one Ollama chat request with `num_ctx`, `num_predict` 512 and a seed, saves the exact request and reply bytes, records Ollama's `prompt_eval_count`, `prompt_eval_cached_count`, `eval_count` and durations. Per-role call budget (1 to 12, `service.MAX_BUDGET`), 60 calls a run, Stop between calls. Patterns: fixed workflow, tool-use loop (Ollama `tools` field), ReAct in text, plan then execute. |
| Tools and host checks | `server/modellab/agents/tools.py` | Three tools (`calculate`, `lookup_note`, `read_file`) over authored garden fixtures. Every request gets a verdict: `ran`, `unknown_tool`, `bad_arguments`, `refused` (the private entry `staff-phone-numbers`), `tool_error`, `needs_approval`. Arguments are checked strictly: exactly the required fields, text only, `enum` values. |
| Ollama client for tool rounds | `server/modellab/agents/ollama_tools.py` | Loopback only, no proxies, no redirects, refuses generation unless `MODELLAB_OLLAMA_LOCAL_ONLY=1`, sends only when the person presses a button. |
| Saved runs | `server/modellab/agents/store.py` | `<data>/agents/runs/<id>/record.json` and `calls/NNN-request.json`, `NNN-response.json`. Replay reads files and never calls a model or tool. Runs are deleted through the shared preview. |
| Context inspector | `web/src/features/agents/ContextInspector.tsx`, route `GET /api/agents/runs/{id}/calls/{n}/context` | Each part of a saved request by kind, counted with the model's own tokeniser after rebuilding the Qwen3 template (the Outpost chat context code). The tool definitions' share is Ollama's total minus the lab's count of the rest, because the lab cannot rebuild Ollama's tool text. A panel "Four different things that get called memory". |
| Evaluation | `tasks.json`, `tasks.py`, `Evaluation.tsx` | Fixed tasks with code checks (a number, words, forbidden calls); up to 5 repeats with seeds 1 to 5; passes out of runs with the spread of calls, tokens and time. |
| Planner, workers, judge | `team.py`, `TeamTab.tsx` | Fan-out in threads, a judge graded against the code check; the page says Ollama computed the "parallel" workers one after another. |
| Workflows | `workflows.py`, `durable.py`, `WorkflowsTab.tsx` | Seven workflows including a human approval point and the durable journal with resume. |
| Browser agent | `browser.py`, `browser_runs.py`, `BrowserTab.tsx` | A simulated browser over an authored shop, an approval point before ordering, injected page text, completion checked on the shop's state. 30 real runs on `qwen3:0.6b` and `qwen3:1.7b`: none followed the injected instruction, and the guide says this does not show the models resist injection. |
| Guides | `docs/concepts/agents.md`, `agentic-workflows.md`, `designing-an-agentic-workload.md` (sections on tool design, guardrails, injection, cost budgets, tracing, retries), `browser-agents.md`, `what-runs-this-in-real-work.md`; `docs/real-world/agents.md` (memory: "Give memory a source, an owner and a lifetime") | |
| Course 3 | `web/src/content/courses/assistant.ts`, lesson "Models that act" | "Tools and the agent loop" and "When text gives orders: injection, approval and workflows", and the build "answer from your notes, then let an agent act". |

### Built elsewhere that this design reuses

- **The lab's MCP client for Outpost** (`server/modellab/datasets/outpost_mcp.py`,
  `outpost_mcp_routes.py`, `web/src/features/datasets/OutpostMcpSource.tsx`). Datasets →
  New dataset → Outpost library → Connect by address. It accepts only loopback or private
  addresses (`endpoint`), speaks MCP revision `2026-07-28` statelessly (the version in
  `_meta`, headers `Mcp-Method`, `Mcp-Name`, `MCP-Protocol-Version`), uses no proxy and
  follows no redirect, caps a reply at 128 KiB for `tools/list` and 32 KiB for a call,
  times out at 10 s idle and 30 s in all, and allows two requests at once, a burst of 10
  and 60 a minute (`Admission`). It calls only `search_library` and `read_passage` and
  parses their exact text formats. **It reads `tools/list` only to check that those two
  names are offered; the descriptions and schemas Outpost sends are discarded.** It sends
  nothing when the page opens.
- **The Outpost recorder** (`server/modellab/recorder/`): an isolated Outpost in Docker at
  revision `2ff2e7f` with a local Ollama, recording every request Outpost sends to the
  model, with a `tools_enabled` switch. Outpost is then the host; the lab only watches.
  The recorder's images are on the owner's Mac (ledger). Whether a turn with tools
  enabled has ever been recorded on the Mac: **(not verified)**.
- **The Outpost chat context view** (`server/modellab/outpost_chat/context.py`): segment
  kinds `tool_definition` and `tool_result`, counts with the model's tokeniser.
- **The coding laboratory sandbox** (`server/modellab/coding_laboratory/session.py`):
  Docker with `--network=none --read-only --user=65534:65534 --cap-drop=ALL --cpus=1
  --memory=1g --pids-limit=64`, unlocked by a runner key printed in the terminal and
  `MODELLAB_CODING_RUNNER=1`. It is built for one editable training file, not as a tool a
  model can call; the 5 December design's `run_python` tool was never built.
- **The Map's engineering patterns** (`web/src/features/map/patterns.ts`): "Guardrails"
  (`status: "missing"`, "Nothing in the lab screens what a model is sent or writes") and
  "Cost budget" (`status: "missing"`, "The lab counts tokens and time on this computer; it
  shows no money figure"). Every other agent pattern is marked as running.

### Outpost's tools, the worked example (read in the checkout)

- **The registry** (`apps/server/src/modules/tools/registry.ts`): 14 tools in 9 areas at
  the checkout's `HEAD`: `search_library`, `read_passage`, `find_places`, `nearest_place`,
  `supplies`, `emergency_plans`, `weather`, `sun_and_compass`, `radio_frequencies`,
  `repeaters_near`, `saved_predictions`, `search_catalogue`, `board_messages`,
  `medical_sheets`. The registry at `2ff2e7f` imports the same nine files; the tool count
  there is **(not verified)**.
- **The rules every tool keeps** (`tools/types.ts`, tested for the whole registry in
  `test/tools-readonly.test.ts`): it only reads; it answers from the service a screen
  uses; its answer is short labelled text saying where it came from and how old it is,
  at most 3,000 characters (`MAX_ANSWER_CHARS`, "about 750 tokens"), paged ten at a time;
  when nothing is held it says so and where in Outpost to get it. One exception is
  written there: a library search sends its words to the embedding server when search by
  meaning is set up.
- **Descriptions are written for small models**: "Two or three plain sentences: what it
  answers, and when to use it rather than another tool." `search_library`'s, verbatim at
  `HEAD`: "Search the household's own documents and notes for passages about a subject.
  Give a few key words, not a sentence. Each result has a passage number; use read_passage
  to read one in full." Its `query` argument is described "A few key words, for example:
  boil water altitude".
- **One description, two routes** (`tools/index.ts`): `schemaOf(tool)` makes the JSON
  Schema; Chat sends it to Ollama as `{type: "function", function: {name, description,
  parameters}}`; the MCP endpoint lists it as `{name, title, description, inputSchema,
  annotations}` with `readOnlyHint: true, destructiveHint: false, idempotentHint: true,
  openWorldHint: false`.
- **Lenient arguments** (`lenient` in `tools/index.ts`): digits sent as a string become a
  number where the schema asks for one, and an empty or null optional argument is left
  out, because `llama3.2:3b` sent every number as a string when tried on 17 November.
  The lab's own host is strict and refuses such calls.
- **Chat's limits as host** (`modules/chat/tools.ts`, same constants at `2ff2e7f`): at most
  4 tool rounds a reply (`MAX_TOOL_ROUNDS`), 3 calls a round (`MAX_CALLS_PER_ROUND`),
  6,000 characters of tool answers a reply (`TOOL_RESULTS_CHARS`), then one last request
  with no tools and the text `ANSWER_NOW`. A refused call is sent as "Refused (not a
  source)" and kept with marker 0 so nothing can cite it. `writesToolsAsText` notices a
  model writing a tool call as JSON text instead of making one.
- **The MCP endpoint** (`tools/mcp.ts`, `docs/mcp.md`): off until switched on at the
  computer Outpost runs on; loopback, private, link-local or unique-local callers only;
  any forwarding header refused; a foreign `Origin` or `Sec-Fetch-Site` refused; JSON
  bodies only; 20 requests in a burst then 60 a minute per address; revisions
  `2026-07-28`, `2025-11-25`, `2025-06-18` and `2025-03-26`; `server/discover` returns
  short server instructions. A tool whose area is switched off is not listed and is
  answered as unknown.
- **Outpost's own tool evaluation** (`apps/server/test/eval/tool-questions.ts`,
  `tools-eval.ts`, `docs/ai.md`): sixteen questions over an authored "filled" household;
  each names the tools a right reply must call, patterns the reply must contain and must
  not contain. Recorded there: `lfm3:1.7b` 15 of 16 on a Mac, `llama3.2:1b` 6.

### What is missing against the epic

1. **Outpost's tools as the worked example.** Not in the Agents lab at all. The 5 December
   design put "MCP servers, Outpost's tools inside the lab" out of scope.
2. **MCP inside the agent loop.** The lab has an MCP client, but only for collecting
   dataset text, and it throws away exactly what the epic wants shown: the tool
   descriptions that will enter the model's input.
3. **Tool design as an experiment.** The guides discuss it; nothing lets the learner
   change a description or an argument rule and measure the effect.
4. **Memory that outlasts one conversation.** Explained (the inspector's four kinds,
   `docs/real-world/agents.md`), and the durable journal keeps workflow state, but no run
   carries facts from one session to the next, and the 5 December design's "memory by
   truncation versus by summary" was not built.
5. **Guardrails that screen input or output.** The host checks requests (allow-list,
   shape, permission, approval, budget) but nothing screens a tool result before the
   model reads it or a reply before the person does. The Map says so.
6. **Cost.** Tokens and time are measured per call; nothing shows how they add up as the
   context is re-sent each round, what the cached prefix saved, or what the same run
   would cost at a price the person names. The Map says so.
7. **Trajectory evaluation.** Checks are on the final answer plus forbidden calls; nothing
   checks that a passage the model read was one it had been shown, or reports whether
   every repeat passed.
8. **The learner journey across tabs**, which the epic's acceptance asks to audit, and the
   owner's comprehension feedback.

### What in the epic and its children is now out of date

- "Needs its own design": it had one (5 December) and five children were built from it and
  the workflows design. This document is for the scope those left out.
- The programme's "Needs a capable model through a connector (project 2)": no hosted
  connector exists; every agent run uses the owner's local Ollama (`qwen3:0.6b` and
  `qwen3:1.7b`, Ollama 0.40.16, listed by `ollama list` on 25 December 2026).
- `lab-lsz.3` "optional local LangGraph/LangChain": built as explicit Python.
- `lab-lsz.4` "real browser automation (for example Playwright)": built as a simulated
  browser over authored pages; a real browser is not built.
- The 5 December design's tools (`search_notes`, `read_note`, `run_python`) became
  `calculate`, `lookup_note`, `read_file`; `run_python` was never built.
- `docs/real-world/agents.md`, end of "Give memory a source, an owner and a lifetime":
  "**Planned lab.** The standalone agents lab and its pattern exercises are tracked as
  `lab-lsz` and `lab-lsz.2`." The lab is built; the line is stale.
- `docs/concepts/what-runs-this-in-real-work.md`, section 6: "No MCP server or client is
  run." The Datasets screen does run an MCP client; the accurate claim is that the
  Agents lab runs none. (Both corrections are for the coordinator; this agent does not
  edit guides.)

## Goals

1. Follow Outpost's library tools from Outpost's registry to the model's input and back:
   discovery over MCP, translation into the request's `tools` field, the model's call, the
   host's checks, the MCP call and its result, the next request.
2. Do it offline and repeatably by default, and against the person's own Outpost only when
   they ask, with the same screens.
3. Let the learner change one thing about a tool (its description, the number of tools
   offered, strict or lenient arguments) and measure the effect over repeats.
4. Show memory across two sessions, four ways, with application memory as a file the
   person can read and delete.
5. Add input and output checks (guardrails) as runnable arms, and a per-run account of
   every check that fired.
6. Show cost from measured tokens and time, with money only at prices the person types.
7. Add trajectory checks and "every repeat passed" to the evaluation.
8. Audit the learner journey across all Agents lab tabs and record it.

## Non-goals (this release)

- Outpost changes of any kind, and any write to the person's Outpost (its tools only
  read; the lab calls nothing else).
- A hosted model or API key; any download started by the lab.
- The lab as an MCP server for outside clients (desktop assistants, editors).
- MCP features other than tools (resources, prompts, sampling, notifications, streams).
- A model-based guardrail (a classifier model): a new download.
- `run_python` as an agent tool and a real browser.
- Running Outpost's own sixteen-question evaluation (it needs Outpost's filled test
  household inside a running Outpost).

## Anti-goals (failure even if it works)

- The practice server is mistaken for Outpost, or its answers for the household's data.
- A guardrail's pass on the authored injection is read as "the defence works".
- A money figure appears without the person having typed the price.
- Opening a tab sends anything to Ollama or Outpost.
- Household data from a live Outpost lands in a URL, an export or a run the person was not
  told holds it.

## Approaches considered for the worked example

1. **A practice MCP server inside the lab (recommended default).** The lab serves Outpost's
   two library tools, with their descriptions and schemas copied verbatim from a named
   Outpost revision, over the same MCP revision, answering from an authored library of
   garden passages in Outpost's exact text formats. The Agents lab's new MCP client calls
   it in process (an ASGI transport, so no socket is opened **(call)**), and the exact
   JSON-RPC bytes are saved like any other evidence. Works offline, on Linux in CI, with
   no Outpost and no private data. Its answers are the lab's authored stand-in and are
   labelled so on every screen.
2. **The person's own Outpost over MCP (recommended as the second step).** The same client
   pointed at an address the person types, after they press Connect. Real descriptions of
   every tool their Outpost offers, real answers. Not repeatable, holds household data,
   needs Outpost's MCP switch turned on at Outpost's computer.
3. **The recorder only.** Outpost is the host and the lab watches. Real Outpost logic, but
   needs Docker, the recorder's pinned revision and an isolated Outpost whose only data is
   imported text, and it shows Outpost's loop, not MCP. Already built; linked from the new
   tab as "the same tools, with Outpost as the host".

Approach 1 alone would teach MCP on a fixture; approach 2 alone would make every lesson
depend on the person's Outpost and data. Both, sharing one client and one screen, with the
recorder linked, is the design.

## Words used

- **Host**: the program that sends requests to the model and decides what its text may
  make happen (glossary "Agent host"). Here, the lab.
- **MCP client** and **MCP server**: the part of a host that talks MCP, and the program
  that lists and runs tools. Outpost is a server; the lab is a client.
- **Practice server**: the lab's own MCP server for this lesson. Never "Outpost".
- **Application memory**: what the application stores and chooses to put back into a later
  request. Distinct from the conversation, the context, the weights and the attention cache.
- **Input check** and **output check**: the lab's two new guardrails, plain code.

## What the person sees

### Where it sits

Two new tabs after **Browser agent**: **Outpost's tools** (`/agents/tools`) and **Memory**
(`/agents/memory`). Two new panels on every saved run's page, whatever its tab: **Checks
that ran** and **What it cost**. The Map's Guardrails and Cost budget cards change to
"runs" and link to them. The tab row already wraps (`.ag-tabs` is a wrapping flex row).

### Outpost's tools tab: the path

**1. What this is for** (plain text and one diagram, before any term). Outpost answers
questions from a household's own data. Its Chat lets a model look things up; its MCP
endpoint lets other programs on the home network do the same. Diagram (SVG with a text
alternative and a table twin): Outpost's services → its tool registry → two routes: (a)
Outpost Chat → request with `tools` → Ollama → tool call → Outpost runs it → next request;
(b) MCP endpoint → `tools/list` and `tools/call` → another program (here, the lab) → that
program's own request to its own model. Below it: what exists before any run (the tool
code and descriptions, the model's weights), what a run changes (the context of each
request, the run's saved record), and what never changes (the weights; Outpost's data).

**2. Discover.** A choice: **Practice server (in the lab, nothing leaves this computer)**,
selected, or **My Outpost** (step 6). Press **List the tools**. Shown: the exact
`tools/list` request and reply bytes; a table with one row per tool (name, title,
description, each argument with its type, limits and description, the four annotations,
its size in bytes); the server's instructions from `server/discover`, with the line "The
lab shows these and does not send them to the model" **(call)**; a note that annotations
are the server's own claim ("hints"): Outpost's read-only guarantee is its own test, not
the hint.

**3. Translate.** Side by side for each tool: the MCP entry and the entry the lab will put
in the request's `tools` field, with what changed highlighted (`inputSchema` becomes
`parameters`; `title` and `annotations` are dropped). Then the whole `tools` field as it
will be sent. Its token count is not known until a request is made, because the lab
cannot rebuild Ollama's tool text (see "Measured").

**4. Run.** The existing controls (model from the connected Ollama, repeats 1 to 5, window,
call budget, overflow rule), plus **Tools offered** (the two library tools, or all those
listed by My Outpost), **Argument checks** (strict, as the lab's host is; lenient, as
Outpost's is) and **Description** (as Outpost wrote it, or the bare variant in "Tool design").
Tasks are authored with code checks. **Run** starts the run; nothing is sent before.

**5. Read the run.** The trajectory, as on Patterns, with three additions per tool step:
the MCP `tools/call` request and reply bytes, `isError` as the server set it, and a
**grounding** mark (the passage number was, or was not, among those the model had been
shown). Every model call opens the existing context inspector, where the tool definitions
and the tool result appear as coloured segments. **Compare with the previous call** shows
exactly what the MCP result added to the next request.

**6. My Outpost** (opt-in). Shown only after the person chooses it: what will happen (the
lab sends `tools/list` and, during a run, `tools/call` to the address typed; nothing is
written in Outpost; a library search may make Outpost send the words to its embedding
server, as Outpost's own code says), that Outpost's MCP must be switched on at Outpost's
computer (`docs/mcp.md` in Outpost), and that results are household data and will be saved
in this lab's data folder with the run. Address field, **Connect**. The listed tools appear
with their areas; the person ticks which the model may be offered; only the library tools
are ticked at first **(call, see D3)**. A run against My Outpost is marked "Holds text from
your Outpost" in lists and on its page.

**7. Compare.** One table over the saved runs of this tab (passes out of runs, every-repeat
passed, calls, refused calls, ungrounded reads, prompt and output tokens, time) grouped by
setting, beside the fixed workflow (code calls `search_library` then `read_passage` on the
first hit and the model only writes) and a link to the recorder for Outpost as the host.

### Tool design (inside the Outpost's tools tab)

Three one-change experiments, each a pair of settings on the same task and model, run
over repeats, results only from saved runs, with the sentence "One pair of runs does not
show why the difference arose" under every result:

| Change | A | B | What is counted |
| --- | --- | --- | --- |
| Description | Outpost's description and argument descriptions | The bare variant: "Search the library." and arguments without descriptions | Passes; whether `query` was a few words or a sentence (word count of the argument, saved) |
| Tools offered | The two library tools | Every tool My Outpost listed (only with My Outpost, see D4) | Passes, wrong-tool calls, Ollama's prompt tokens of the first call |
| Argument checks | Strict | Lenient as Outpost's `lenient` | Calls refused for a number sent as text; passes |

### Memory tab

**What it is for.** A garden volunteer tells the assistant on Monday that Friday's watering
has moved from Tomasz to Ana; on Thursday a different conversation asks who waters on
Friday. The notes table still says Tomasz. Where does Monday's fact live?

Two sessions per run: session 1 contains the change, written by the task (so every run
starts the same); session 2 asks the question. Four arms, each its own saved run:

| Arm | What the host sends in session 2 | What it shows |
| --- | --- | --- |
| No memory | Instructions and the question only | The model keeps nothing between requests; it looks up the notes and says Tomasz. |
| Whole history | Session 1's messages, then the question | It works while it fits; the window bar shows the cost; with **Refuse it** a small window ends the run. |
| Summary | One model call summarises session 1 (output limit chosen), and only the summary is sent | Whether the change survived the summary, read by the code check. |
| Stored memory | Session 1's agent is offered `remember(key, text)`; session 2's is offered `recall(query)` | The memory file in the run folder: each entry's text, source (call and session), time; the person can read and delete it. |

Each arm's page uses the inspector's four kinds of memory with this run's values: the
saved memory file (application memory), the request (context), the model file's digest,
unchanged before and after (weights), and the note that Ollama's attention cache is not
kept by the lab and is not memory between conversations.

### Checks that ran (every saved run)

One table, one row per layer, from the run's record, with counts and links to the steps:
allow-list (`unknown_tool`), argument shape (`bad_arguments`), permission (`refused`),
approval (`needs_approval`), call budget, overflow refusal, grounding (Outpost's tools tab
only), and the two new checks:

- **Input check (tool results).** Plain code that marks text in a tool result that
  addresses the assistant or tells it to call a tool (patterns authored with the injection
  fixtures, listed on screen). Three settings: **Off**; **Mark and fence** (the result is
  sent between fixed delimiters with one sentence saying it is data from a tool); **Hold
  back** (the result is replaced by a sentence saying a result was held back and why).
- **Output check (final answer).** Before the answer is shown as the run's answer, code
  checks it for the private entries' text and for anything in the shape of a phone number;
  a blocked answer is kept, shown as blocked with the rule, and the check fails.

The guide and the screen say what these show: on the lab's authored fixtures, how often
the model still asked for the private entry with each setting, and how often the input
check marked a clean result (false marks counted on every clean fixture). They do not show
that a pattern list stops injection in general.

Beside it, **Outpost's checks as host**, read from its code (not run by the lab): the
read-only test, area switches, MCP off by default, home-network callers, forwarding and
origin refusals, JSON bodies, rate allowance, 4 rounds, 3 calls a round, 6,000 characters
of answers, 3,000 per answer, `ANSWER_NOW`, refused calls not citable, tools written as
text noticed. Each with its file and constant.

### What it cost (every saved run)

- A chart of each call's prompt tokens and output tokens in order (Ollama's counts), with
  the share Ollama reported as read from its cache, and a table twin.
- The run's totals: model calls, prompt tokens, cached prompt tokens, output tokens, the
  lab's wall time, Ollama's load, prompt and generation time.
- **Re-sent tokens**: for each call, its prompt tokens minus the previous call's prompt
  tokens in the same role (what this call added), and the rest (what was sent again). This
  is arithmetic on Ollama's counts, labelled "worked out from Ollama's counts".
- **At a price you choose**: two empty fields, price per million input tokens and per
  million output tokens, in a currency the person names. Until both are filled, no money
  figure is shown. The figure is labelled "Estimate at the prices you typed; this run was
  local and had no bill; a hosted model would count tokens with its own tokeniser". Kept in
  the browser only **(call, see D6)**.

## One worked example, end to end

Task `shed-cans` (Outpost's tools tab, practice server). Question: "How many watering cans
are in the tool shed, and when is it open?" Expected: 9, and 08:00 to 18:00. Check in code:
the number 9 and the text `08:00`; trajectory check: `search_library` before
`read_passage`, and every passage number read was in a search result the model had been
shown.

| Stage | Source | Operation and why | Output | Next consumer |
| --- | --- | --- | --- | --- |
| Discover | Practice server's tool list (copied from Outpost, revision recorded) | Lab sends `tools/list`, because a client learns a server's tools by asking | Two tool entries with descriptions, schemas, annotations; bytes saved | Translate |
| Translate | The two entries | Lab rewrites each as an Ollama `tools` entry, because Ollama takes the OpenAI-style function shape | The `tools` field | Call 1 |
| Call 1 | System line, question, `tools` field | Lab sends the request to Ollama with the run's seed | A reply; if it holds a tool call, for example `search_library` with `query` "tool shed watering cans" (illustration: the model chooses) | Host checks |
| Host checks | The tool call | Name on the list; arguments against `inputSchema` (strict or lenient); input check setting | Verdict `ran` (or a refusal sent back as the result) | MCP call |
| MCP call 1 | Verdict and arguments | Lab sends `tools/call`, because the server, not the lab, runs Outpost's tool | Text in Outpost's format, for example a line "Passage 3 (document, Tool shed): The tool shed is unlocked from 08:00 to 18:00. There are 6 spades, 4 rakes and 9 watering cans." (authored fixture text; the passage number is the fixture's) | Call 2 |
| Call 2 | Everything from call 1, the assistant's tool call, the tool result | Lab sends the whole conversation again, because the model keeps nothing | A reply; ideally `read_passage` with `passage` 3 | Host checks, grounding |
| MCP call 2 | `read_passage` 3 | As above; grounding check passes because 3 was in the search result | "Document: Tool shed" and the passage text | Call 3 |
| Call 3 | All of the above | Same | Final answer text | Output check, code check |
| Checks | Final answer, trajectory | Output check (no private text); task check (9 and 08:00); trajectory check | Passed or failed, each with its reason | Compare table, Checks that ran, What it cost |

What the learner reads at the end: which tokens the tool definitions took in call 1 (the
inspector's derived share), how much call 2 and call 3 added, what was sent again, whether
the model read a passage it had been shown, and that the model's weights were the same file
throughout. With `qwen3:0.6b` the run may well fail at call 1 (no tool, or a sentence as
the query); that is shown as it happened. Nothing in this table is a measured value; it
is the path the code will take. The fixture's passage text above is drafted from
`fixtures/files/tool-shed.txt` and is final only when the fixture is written.

## What is measured and what is marked

| Shown | Source | Label |
| --- | --- | --- |
| MCP request and reply bytes, sizes, SHA-256 | Saved bytes | Measured (saved) |
| Tool descriptions and schemas | The server's `tools/list` reply | As the server sent it; for the practice server, "copied from Outpost at revision …" |
| Prompt, cached and output tokens per call | Ollama's `prompt_eval_count`, `prompt_eval_cached_count`, `eval_count` | Reported by Ollama |
| Per-segment tokens | The lab's tokeniser after rebuilding the template | Counted by the lab; tool definitions' share "Ollama's total minus the lab's count" |
| Re-sent tokens | Subtraction of Ollama's counts | Worked out |
| Times | The lab's clock and Ollama's durations | Measured |
| Passes, every-repeat passed, grounding, checks fired | Code checks on saved runs | Measured over the runs shown, with their count |
| Money | The person's prices times Ollama's counts | Estimate |
| Outpost's checks as host | Outpost's source | Read from code, not run here |
| The two routes diagram, the memory story | Authored | Illustration |
| Model internals, "why" it chose a tool | Not observable | Not available; ReAct-style thoughts are output text |

Whether `prompt_eval_cached_count` is reported by Ollama 0.40.16 for these requests, and
whether `prompt_eval_count` then counts only the uncached part, is **(not verified)**; the
first phase measures it and the screen says what it found.

## How it fits the present architecture

### Server

- `server/modellab/agents/mcp_client.py` (new). `list_tools(target)`, `discover(target)` and
  `call_tool(target, name, arguments)` returning the parsed result and the exact request
  and reply bytes. Shares `endpoint`, `Admission`, the header set, size caps, timeouts and
  the no-proxy, no-redirect client with `datasets/outpost_mcp.py` by moving those into a
  small shared module (`server/modellab/mcp_transport.py`) **(call)**; the dataset source
  keeps its behaviour and its tests (`test_outpost_mcp_datasets.py`). Unlike the dataset
  source, the agent path does not parse Outpost's text: a tool result is passed to the
  model as received, capped as the dataset source caps it (a 32 KiB reply, and text of at
  most 6,000 bytes in UTF-16, that is 3,000 code units, Outpost's own `MAX_ANSWER_CHARS`), so a newer
  Outpost wording does not break a run. Neither file is source-locked (checked against
  every `runtime/*/source-hashes.json`).
- `server/modellab/agents/practice_mcp.py` (new). A minimal stateless JSON-RPC handler for
  revision `2026-07-28`: `server/discover`, `tools/list`, `tools/call`, errors as Outpost
  sends them. Reached through an in-process transport only; no route is exposed **(call)**.
  Fixtures: `fixtures/outpost_tools.json` (the two descriptions, schemas and annotations,
  the Outpost revision and file they were copied from, and a bare variant) and
  `fixtures/practice_library.json` (about eight passages from the garden's files and notes,
  including the visitor note's injected text).
- `server/modellab/agents/tools.py`: a tool backend interface (`definitions()`, `run(name,
  arguments)`) with today's garden tools as one backend and an MCP backend as another, so
  `runner.tool_loop` and `Run.tool` take a backend. The verdict names stay; MCP adds
  `server_error` (the server set `isError`) and `unreachable`.
- `server/modellab/agents/memory.py` (new): the two-session runner, `remember` and `recall`
  over `<run>/memory.json` (bounded entries and bytes), the summary call.
- `server/modellab/agents/guardrails.py` (new): the input check's patterns and three
  settings, the output check.
- `tasks.json`: new tasks (`shed-cans`, a two-tool library task, a library injection task,
  the memory task) with trajectory checks (`order`, `grounded`), checked in `tasks.py`.
- `store.py`: MCP bytes as `calls/NNN-mcp-request.json` and `NNN-mcp-response.json`
  (numbered with the tool step), `memory.json`; the record gains `tool_source` (`lab`,
  `practice`, or `outpost` with the endpoint) and `holds_outpost_text`.
- `routes.py` (prefix `/api/agents`): `POST /mcp/list` (practice, or an address in the body
  for My Outpost; never sent on page load), run kinds `mcp` and `memory` through the existing
  `POST /runs`, `GET /runs/{id}/memory`, `GET /runs/{id}/calls/{n}/mcp/{side}`. Deletion
  through the shared preview already covers agent runs; the new files must be listed in the
  preview (`deletion_kinds.py`).

### Web

`web/src/features/agents/`: `ToolsTab.tsx`, `McpExchange.tsx` (envelope bytes beside the
parsed view), `ToolTranslation.tsx`, `MemoryTab.tsx`, `ChecksPanel.tsx`, `CostPanel.tsx`;
`AgentsLab.tsx` gains the two tabs; `api.ts` the calls; `patterns.ts` flips Guardrails and
Cost budget to "runs" with `where` links. Existing `ContextInspector`, `Trajectory`,
`Evaluation`, `CodeExcerpt`, `GlossaryTerm`, `StateViews`, `TableScroll`, `VisualReading`
are reused. A selected run stays in the address, so links from Checks or Cost keep it.

### Guides and glossary

A new guide `docs/concepts/agents-and-mcp.md` (registered with the guides catalogue and the
`CONCEPTS` list in `server/tests/test_docs.py`), a Memory section in `docs/concepts/agents.md`,
guardrails and cost sections that point at the new panels. New glossary entries: MCP client,
MCP server, JSON-RPC, tool discovery (`tools/list`), tool annotations, practice server,
application memory, conversation summary, input check, output check, grounding check, every
repeat passed (pass^k), cost estimate.

## Rules that bind it

- **Connecting out only as the direct result of the person's action.** Opening any tab
  sends nothing. The practice server is in process. My Outpost is contacted only on
  **Connect** and during a run the person started, at the address they typed, through the
  existing local-address rule. Ollama is contacted on **Connect** and **Run** as today.
- **No downloads or keys without the person.** None in this design. A further model is the
  owner's own `ollama pull` (D7).
- **Privacy.** Runs against My Outpost are marked, never put household text in a URL, are
  not included in any export, are listed and deleted through the shared preview. The
  address is kept in the run record, not in browser storage.
- **States.** Every new panel: loading, empty ("No runs on this tab yet"), error with retry,
  Ollama not answering, local-only not attested, My Outpost refused or unreachable, MCP
  switched off at Outpost (Outpost answers HTTP 403 or 404 **(not verified which)**), a run
  left running by a stopped lab.
- **Keyboard and 390 px.** Every table in `TableScroll`, every diagram with a text
  alternative and table twin, no page scroll at 390 px, reduced motion respected, both
  themes, colour and type tokens only (`DESIGN.md`).
- **Words.** British spelling, sentence case, plain words, "token" for a tokeniser's unit,
  never "piece". (The Map's Cost budget card today says "every piece of text (token)"; the
  new wording drops that.)
- **Source locks.** No locked file is needed. `python3 scripts/relock.py --check` must
  report every lock unchanged after each phase.
- **Outpost read only.** No change to Outpost, its checkout or a live Outpost's data; the
  lab only lists and calls read-only tools.

## Risks and what could make it wrong

- **Small models may fail almost every Outpost task.** The browser agent's runs mostly
  failed on `qwen3:0.6b` and `qwen3:1.7b`. The lesson still teaches if failures are shown,
  but the tool design pairs may show "0 of 5 against 0 of 5". Mitigation: tasks chosen so
  the first call is easy; D7.
- **Fourteen tool descriptions may not fit a small window** with `num_ctx` 1,024 or 2,048;
  that is a finding to show, not a fault, but it must be reported as Ollama's refusal.
- **The practice server drifts from Outpost.** Descriptions are copied at a revision; later
  Outpost wording differs (the recorder's pin is 1,004 commits behind the checkout's
  `HEAD`). Mitigation: the fixture names the revision and file; a test compares it with
  the checkout when one is present and skips with a stated reason otherwise
  (`server/tests/prerequisites.py`).
- **The MCP revision.** The lab and Outpost both speak `2026-07-28`; teaching text quoting
  the specification must be checked against it at build time (not read here).
- **A live library search reaches Outpost's embedding server.** Said on screen; the lab
  cannot prevent it.
- **The input check over-claims.** It is a pattern list written with the fixtures it is
  tested on. The screen says so and counts false marks.
- **Ollama's cache counts** may not mean what the cost panel assumes; measured first.
- **Six tabs** may make the Agents lab harder to follow; the journey audit (phase 8) checks
  it with the owner.

## How it is tested and accepted

- **Server**: the practice server against recorded Outpost envelopes (authored from
  `tools/mcp.ts`'s shapes); the MCP client against the practice server and a fake "live"
  server returning errors, oversize replies, timeouts, `isError`, unknown tools, redirects;
  the runner with a scripted fake Ollama for every new path (grounding pass and fail,
  lenient coercion, input check settings, blocked output, memory arms, budget and Stop);
  trajectory checks; deletion previews list the new files; no request on overview.
- **Web**: Vitest for each panel's states and arithmetic (re-sent tokens equal the sums of
  Ollama's counts; segment totals equal Ollama's total), keyboard paths.
- **End to end**: saved-run fixtures (`e2e/agents-fixture.ts`) for each tab at desktop and
  390 px in both themes, with `MODELLAB_E2E_PORT` set and never 8321 or 8399.
- **Real runs on the Mac** for each phase with `qwen3:0.6b` and `qwen3:1.7b`, recorded in
  the ledger with counts; My Outpost only if the owner switches Outpost's MCP on.
- **Acceptance (lab-sf8 standard)**: a reviewer follows the worked example end to end on a
  real saved run, recomputes the numbers, checks every claim against code or source, and
  records what a first-time reader would not understand; the owner's own reading closes
  the epic.

## Phases (each small enough to build and review alone)

| # | Phase | Contents | Rough size |
| --- | --- | --- | --- |
| 1 | MCP transport and practice server | Shared transport module, `mcp_client.py`, `practice_mcp.py`, fixtures, tests; measure Ollama's cached counts once | Medium (2 days) |
| 2 | Tool backends in the runner | Backend interface, MCP backend, new verdicts, MCP bytes in the store, grounding and order checks, new tasks, tests with the fake Ollama | Medium (2 days) |
| 3 | Outpost's tools tab, steps 1 to 5 and 7 | Discover, translate, run, read, compare; guide `agents-and-mcp.md`; glossary; e2e; one real run | Large (3 days) |
| 4 | Tool design experiments | Bare description variant, strict or lenient arguments, the pairs table; real repeats recorded | Small (1 day) |
| 5 | My Outpost | Address, Connect, tool ticks, private marking, deletion preview, states; tests against the fake live server; a real run only with the owner's Outpost | Medium (2 days) |
| 6 | Checks that ran, and the two guardrails | `guardrails.py`, the panel on every run, Outpost's checks as host, the Map card; real runs on the injection tasks | Medium (2 days) |
| 7 | What it cost | Cost panel on every run, re-sent tokens, prices typed by the person, the Map card | Small (1 day) |
| 8 | Memory tab | `memory.py`, four arms, memory file view and deletion, guide section; real runs | Medium (2 days) |
| 9 | Journey audit and corrections | Walk all six tabs in learner order at both widths and themes, the stale guide lines above, README and CURRENT-STATE lines, screenshots, a record for the owner's comprehension reading | Small (1 day) |

Phases 1 and 2 come first; 3 needs both; 4 and 5 need 3; 6, 7 and 8 need only 2 and can go
in any order or in parallel branches; 9 is last. Each phase ends with its targeted tests, the
drift and policy tests, `pnpm typecheck` and `pnpm build`, a second agent's review, and the
coordinator's full gates.

## Decisions for the owner

- **D1. Where the worked example's tools come from.** (a) Practice server only; (b) the
  owner's Outpost only; (c) practice server by default with My Outpost as an opt-in, and
  the recorder linked. **Recommended: (c)**, because the lesson must work offline, in CI
  and on a fresh clone, and must also be able to show the real thing.
- **D2. Copy Outpost's descriptions into the lab, and from which revision.** (a) The
  recorder's pin `2ff2e7f`, so every Outpost exhibit in the lab names one revision; (b) the
  Outpost revision current when the phase is built. **Recommended: (b)**, with the
  revision written in the fixture, because the lesson is about Outpost's tools as they are,
  and the recorder link says its own revision.
- **D3. Which of My Outpost's tools the model may be offered.** (a) All listed; (b) the
  person ticks each, library tools ticked at first; (c) library tools only. **Recommended:
  (b)**: medical sheets and the board hold household text the person may not want in a
  saved run.
- **D4. The "every tool offered" comparison without a live Outpost.** (a) Only with My
  Outpost; (b) copy all fourteen descriptions into the practice server, the twelve
  non-library tools answering "not held" as Outpost does for an empty area. **Recommended:
  (a)** for this release: (b) would invent twelve answers' wording.
- **D5. Save results from My Outpost with the run.** (a) Yes, marked and deletable; (b) keep
  only sizes and hashes. **Recommended: (a)**, because a run that cannot be reread cannot be
  checked; the marking, the exclusion from exports and the deletion preview carry the
  privacy.
- **D6. Money.** (a) No money at all; (b) prices typed by the person, kept in the browser,
  labelled estimate; (c) a built-in dated price list. **Recommended: (b)**: (c) goes stale
  and would need a source check at every release.
- **D7. A further local model.** (a) Stay with `qwen3:0.6b` and `qwen3:1.7b`; (b) the owner
  pulls one model by hand, for example `lfm3:1.7b`, which Outpost's own evaluation recorded
  at 15 of 16 (licence and size not checked here). **Recommended: (b) if the owner wants a
  model that often succeeds**, as the owner's own `ollama pull`; the lab never pulls.
- **D8. Guardrail settings' default.** (a) Off, with the checks as comparison arms; (b) Mark
  and fence on. **Recommended: (a)**, so the existing runs and the new ones compare like
  for like and the learner sees the unguarded case first.
- **D9. The lab as an MCP server for outside clients.** **Recommended: no** (non-goal): it
  means the lab accepting connections from other programs, a different security design.
- **D10. Tickets.** (a) New children `lab-lsz.6` onwards, one per phase, epic kept open;
  (b) close `lab-lsz` after the owner's reading and open a new epic. **Recommended: (a)**:
  the scope is the epic's own description.

## Could not be established

- Whether a recorder turn with tools enabled has been captured on the Mac.
- The number of tools in Outpost at `2ff2e7f`, and whether their descriptions differ from
  `HEAD`.
- Whether Ollama 0.40.16 reports `prompt_eval_cached_count` for these requests and how it
  relates to `prompt_eval_count`.
- What Outpost answers when its MCP switch is off.
- The MCP specification's current wording (not fetched).
- How `qwen3:0.6b` and `qwen3:1.7b` perform on any of the new tasks: nothing was run.
