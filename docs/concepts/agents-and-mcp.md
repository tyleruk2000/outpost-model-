# Agents and MCP: a tool server, a client, and code mode

The Model Context Protocol (MCP) is a shared way for a program to list the tools another
program offers and to call them. This guide goes with **Agents lab → MCP and code mode**
(`/agents/mcp`) and the **MCP server for other programs** card in **Settings**. Everything
below about the lab says what its code does; the results are real runs on this Mac, stated
with the models, the settings and the date, and every figure is copied from those saved runs.

## Who uses this, and why

Two people, on the two sides of the protocol.

- **A developer who owns an application with useful records** wants other programs (a
  desktop assistant, an editor, a hosted agent) to read them. They write an **MCP server**
  and decide which operations to offer, how to describe them so a model can use them, and
  who may call it. The lab is such an application: its MCP server serves the names,
  settings and recorded losses of its runs and the counts of its datasets.
- **A developer writing an agent** that uses someone else's MCP server. Their program, the
  **MCP client**, asks the server for its tools, offers them to a model, and chooses how the
  model calls them: one tool request per model call (the tool loop), or **code mode**, where
  the model writes one short program against the tools and a sandbox runs it.

```mermaid
flowchart LR
  accTitle: The lab's two sides of MCP
  accDescr: The lab's records go to its MCP server. A client sends tools/list and tools/call to the server. In the tool loop the client puts the tools into the model's request and runs each tool the model asks for. In code mode the client turns the tools into a typed interface, the model writes a program, and the lab's interpreter runs it, calling the tools; only what the program printed goes back to the model.
  R[Records: runs and datasets] --> S[MCP server]
  C[MCP client] -- "tools/list, tools/call" --> S
  C --> L[Tool loop: tools field in the request]
  C --> K[Code mode: typed interface in the instructions]
  L --> M[Model]
  K --> M
  M -- "a tool request" --> C
  M -- "a program" --> I[The lab's interpreter]
  I -- "each tool call" --> C
  I -- "what it printed" --> M
```

A drawing of what the lab's code does, not measured data. What exists before a run: the
server's code, its tool descriptions and the model's weights. What a run changes: each
request's context and the saved record. What never changes: the weights and the records
served (every tool only reads).

## One worked example, on a real run

Task `loss-drop` ("By how much did the validation loss of `run-b` fall from its first
evaluation to its last?", answer 0.4), **Code mode**, qwen3:1.7b, practice records, seed 3,
window 4096, call budget 6, overflow refuse. Run `a620b87bec4e43b786a4f6cc6bb7938b`,
26 December 2026 (the third set of runs of that day, below). Counts are counted by the lab,
tokens reported by Ollama, times measured on this computer while it was very busy with other
work (below), so they are not comparable with earlier runs' times.

| Stage | What happened in this run |
|---|---|
| Discover | MCP exchange 1: the client sent `tools/list` (170 bytes) and the practice server answered with four tools (8,473 bytes). |
| Translate | The lab wrote the four tools as a typed interface: 40 lines, 2,690 characters, put in the system message with the rules of the lab's interpreter. |
| Model call 1 | Ollama reported 1,130 prompt tokens and 82 output tokens. The reply held a program that defined a function, `def main():`, whose body called `get_run("run-b")` and printed `round(last_evaluation - first_evaluation)`. Nothing in the program called `main()`. After the program the reply already gave an answer: "decreased by 0.0012". |
| The interpreter | Did not run it: every statement at the program's top level was a `def`, so nothing could run. The step ended as not run because its functions were never called (0 steps, no tool call). What went back to the model was "The program's functions were never called: the program defines `main()` but never calls it, so nothing ran and nothing was printed. Call `main()` at the top level, or write its statements at the top level, outside any function." |
| Model call 2 | 1,270 prompt tokens, 3 output tokens. The reply was `main()` as plain text, with no fenced block, so by the extraction rule it was the final answer. |
| Check | Failed: the answer does not contain 0.4, and the server never answered `get_run(run_id=run-b)`. The run's totals: 2 model calls, 0 MCP calls, 2,400 prompt tokens, 85 output tokens, 2,046.3 ms. |

The fewest model calls this task allows is 2 for either method (worked out from the task:
one call that asks, one that answers). The model was told what was wrong and replied with the
call it was told to make, but outside a program, so nothing ran. Seeds 4 and 5 of the same row
did the same. In the second set of runs that day, before such a program was reported, seed 3's
program had the same shape: it ran in 1 step (the `def` itself), printed nothing, and the model
answered with a number it had not read (0.0033). Seed 2 of this row, whose first program called
`main()` itself, passed.

Beside it, the tab's tests use authored runs made with a scripted stand-in for Ollama
(`web/src/features/agents/mcpFixture.json`; scripted, not a model's output, and its token
counts of 100 read and 10 written per call are not a model's). There, on `best-run`, the
tool loop took 3 model calls and code mode 2, each with 5 MCP calls: the design's worked
example, run through the lab's real code with replies written by hand. No real model in the
runs below did that.

## The server side: the lab's MCP server

`server/modellab/mcp_server/`. The protocol handler (`protocol.py`) is one function from a
request's method, headers and body to a reply, given a source of records. The `/mcp` route
(`endpoint.py`) wraps it for other programs; the Agents tab calls the same function inside
the lab's process, so the lesson and the real endpoint are one piece of code.

- **Four tools, all read-only** (`tools.py`): `list_runs`, `get_run`, `list_datasets`,
  `get_dataset`. Each answer is **structured content** that matches the tool's **output
  schema**, and the same JSON as text. `list_runs` gives no losses, so comparing runs needs
  one `get_run` per run.
- **What is never returned** (`records.py`): dataset text or previews, file paths, source
  folders and addresses, labels or Hub ids, word and character counters, error messages,
  generated samples, and the name of a private dataset (it is listed with `name: null`). A
  test serialises every answer over records full of marker strings and finds none of them.
- **Off until switched on** in Settings. When on: programs on this computer may call it; in
  network mode, also other computers that send the access token as `Authorization: Bearer`;
  in network mode without a token, only this computer. Any `Origin` header, a
  `Sec-Fetch-Site` other than `none`, a forwarding header or a body that is not
  `application/json` is refused. A body may be at most 16,384 bytes and a reply 65,536;
  each address may send 20 requests in a burst and then 60 a minute, and at most 4 are
  answered at the same time.
- **Revisions.** `2026-07-28`, stateless (the version and the client's capabilities travel
  in each request's `_meta`), and `2025-11-25` through `initialize`, with no session.
- **Two kinds of error.** A protocol error is a JSON-RPC error (an unknown method, a wrong
  header); a tool execution error is an answer with `isError: true` (no run has that id).
- **The log.** The card lists the last 100 calls since the lab started, answered or
  refused and why, kept in memory only.

What the server does not enforce, as the card says: a tool call that is running cannot be
stopped; any program on this computer can switch the server on (through the lab's API or by
editing `settings.json`), and in network mode without a token so can other computers;
refusals are not rate-limited, so a flood of refused requests can push older entries out of
the log; all programs on this computer share one rate allowance; and in a container,
programs on the host arrive from the bridge address and are refused.

On 26 December 2026, with the switch on in a lab started for these runs, one `tools/list`
sent with `curl` from the same computer was answered with status 200 and 8,447 bytes: the
four tools. The log listed it as from "this computer", answered, beside the Agents tab's own
calls to the same server.

## The client side: the Agents tab

`server/modellab/agents/mcp_client.py`, `mcp_tools.py`, `mcp_runs.py`. The tab's client
reaches the handler in process; it never opens a network connection. It talks to the
**practice records** (authored runs and datasets in
`server/modellab/agents/fixtures/practice_records.json`, served as a server named
`model-lab-practice`; they are not your runs) or, while the switch is on, **This lab's
records**.

1. **Tool discovery.** Exchange 1 of every run is `tools/list`; the tab shows the exact
   request and reply bytes.
2. **Translation.** For the tool loop, each tool's `inputSchema` becomes the `parameters` of
   an entry in the model's tools field; `title`, `annotations` and `outputSchema` are not
   sent. For code mode, the tools become a **typed interface**: function signatures with
   docstrings, written from that run's own `tools/list` reply.
3. **Each call** is a `tools/call` exchange, saved byte for byte, after the same host checks
   as the garden tools (the tool exists, the arguments fit its schema).

## Code mode and the lab's interpreter

In code mode the model is sent no tools field. Its system message holds the typed interface
and the rules of the subset; it writes one program in a fenced block; the lab runs it; what
the program printed is sent back. A refused or failed program is sent back too, and so is a
program that only defines functions and calls none, and the model may write another within the
call budget. The rule for which part of a reply is the program
is shown on the tab from `server/modellab/agents/code_mode/pattern.py`.

The program runs in the lab's own interpreter for a small part of Python, in a separate
process with step, size, time and tool-call limits. It can use only the tools it was offered
and a few built-ins; nothing at the operating-system level stops it reading files, so that
rests on the interpreter offering no way to name one. Model text is never given to `exec`,
`eval` or `compile`; the child reads it with `ast.parse` and walks the tree
(`server/modellab/agents/code_mode/interpreter.py`).

- **Limits:** a program of at most 4,000 characters and 2,000 parse-tree nodes; 20,000
  steps; 20 tool calls; strings of 10,000 characters and lists of 1,000 items; integers
  below 10^18; 4,000 characters printed; 10 seconds for the whole program, tool calls
  included. The child process is held to 5 seconds of CPU time, and on Linux to 512 MiB;
  macOS enforces no memory limit. There the count of items a program makes is what bounds
  its memory: the most a child process held, over the hungriest programs found, was 83 MiB
  at its peak (resident memory, measured on this Mac on 26 December 2026, with functions).
- **Functions:** a program may define functions with `def` at its top level, with plain
  parameters and `return`, and call them, also from one another. A program whose top level
  holds only `def` statements (and perhaps `pass` or a docstring) is not run, because nothing
  in it could run; the model is told that its functions were defined but never called, as it
  is told of a refusal, and the step is counted apart from refusals. A program that calls one
  of its functions, or does anything else at its top level, runs as usual even if it prints
  nothing. A function's own names last
  for one call; any other name is read from the top level when it runs, as in Python. Calls
  may go 20 deep, one inside another, and their bodies 200 parse-tree levels deep in all;
  every step inside a function counts against the step limit and the clock. A `def` inside
  another block, a default value, `*` or `**` parameters, a decorator, a function named as a
  tool or a built-in, and a function used as a value are refused.
- **What it is not:** it is not Python itself (no imports, `class`, `while`, `try` or
  `with`, and only the methods listed on the tab), not an isolate and not a container. A tool
  call still running when Stop is pressed finishes in the background and its result is thrown
  away.

## The comparison: two small models, three tasks

Each task by both methods, qwen3:0.6b (digest `7df6b6e0…`) and qwen3:1.7b (`8f68893c…`),
5 repeats (seeds 1 to 5), window 4096, call budget 6, overflow refuse, practice records.
Apple M2 Max, 32 GB, Ollama 0.40.16, 26 December 2026. These are the third set of 60 runs of
that day; each set was made after a change, so read the three together with what changed:

- **First set** (in the repository's history at commit `d72bfb96`): the interpreter refused
  `def`, and code mode's paragraph on the subset said there was no `def`; the list tools'
  descriptions said "(at most 50)".
- **Second set** (commit `697655a4`): the interpreter accepted `def` and `return`, and the
  paragraph on the subset said so; the list tools' descriptions became "Returns up to 50 runs.
  Takes no arguments." (and the same for datasets). The descriptions are in both methods'
  requests, so both changed.
- **Third set, these runs:** code mode only. The first paragraph of its rules said a program
  "can call only the functions below and the built-ins listed"; it now says "the functions
  below, the built-ins listed and the functions it defines". A program that only defines
  functions and calls none is no longer run and counted as run: the model is told, as of a
  refusal. The tool loop's requests did not change.

The machine was far busier than for the second set (one-minute load average 66 to 108 on
12 cores, against 3.8 to 6.4), which makes the wall times slower and not comparable with the
second set's. Each cell is the median, with the range over the five runs when they differ.
Passes, model calls and MCP calls are counted by the lab; tokens are reported by Ollama; wall
time is measured on this computer. Copied from `GET /api/agents/mcp/compare`; the run ids are
in `web/src/features/agents/mcpEvidence.json`.

| Task | Method | Model | Passed | Model calls | MCP calls | Prompt tokens | Output tokens | Wall time, ms |
|---|---|---|---|---|---|---|---|---|
| `one-dataset` | Tool calls | qwen3:0.6b | 0 of 5 | 1 | 0 | 470 | 24 (5 to 69) | 341.1 (196.5 to 2,676.9) |
| `one-dataset` | Code mode | qwen3:0.6b | 0 of 5 | 6 (3 to 6) | 2 (1 to 6) | 7,799 (3,732 to 8,790) | 198 (108 to 552) | 5,201.2 (2,917.5 to 13,181.5) |
| `one-dataset` | Tool calls | qwen3:1.7b | 5 of 5 | 3 (2 to 3) | 2 (1 to 2) | 1,742 (1,204 to 1,754) | 84 (73 to 90) | 1,588.3 (1,496.0 to 3,641.5) |
| `one-dataset` | Code mode | qwen3:1.7b | 0 of 5 | 3 (3 to 6) | 2 (2 to 9) | 3,568 (3,544 to 7,822) | 84 (59 to 128) | 1,897.4 (1,533.1 to 4,486.4) |
| `best-run` | Tool calls | qwen3:0.6b | 0 of 5 | 1 | 0 | 479 | 39 (32 to 82) | 725.6 (499.3 to 1,553.1) |
| `best-run` | Code mode | qwen3:0.6b | 0 of 5 | 6 (2 to 6) | 0 (0 to 6) | 8,919 (2,325 to 12,268) | 541 (120 to 812) | 9,669.3 (2,708.5 to 18,394.1) |
| `best-run` | Tool calls | qwen3:1.7b | 0 of 5 | 2 | 1 | 1,355 (1,348 to 1,370) | 79 (71 to 106) | 1,800.4 (1,728.6 to 2,212.4) |
| `best-run` | Code mode | qwen3:1.7b | 0 of 5 | 6 (2 to 6) | 3 (1 to 3) | 8,049 (2,337 to 8,064) | 200 (55 to 206) | 4,304.9 (1,070.5 to 5,480.6) |
| `loss-drop` | Tool calls | qwen3:0.6b | 0 of 5 | 1 | 0 | 475 | 26 (13 to 35) | 566.2 (162.3 to 676.7) |
| `loss-drop` | Code mode | qwen3:0.6b | 0 of 5 | 3 (3 to 4) | 2 (0 to 2) | 3,876 (3,756 to 5,132) | 294 (207 to 750) | 5,327.4 (4,090.5 to 14,272.8) |
| `loss-drop` | Tool calls | qwen3:1.7b | 0 of 5 | 1 | 0 | 475 | 23 (15 to 25) | 510.5 (206.7 to 573.0) |
| `loss-drop` | Code mode | qwen3:1.7b | 1 of 5 | 2 (2 to 6) | 0 (0 to 6) | 2,400 (2,351 to 7,481) | 85 (74 to 203) | 1,994.7 (1,525.7 to 4,835.7) |

**What five runs can say.** Each count above is five runs of one task at seeds 1 to 5. The comparison table on the page gives each its 95% interval (Wilson) over those seeds: 0 of 5 is 0 to 0.43, 1 of 5 is 0.04 to 0.62 and 5 of 5 is 0.57 to 1.00. Such an interval is for that one task at those settings and says nothing about other tasks. The lab's shared rule (see [Is it better?](evaluation.md#the-rule-for-when-no-interval-is-shown)) shows no interval below 5 runs or for the same request repeated. Tool calls' 5 of 5 against code mode's 0 of 5 on `one-dataset` with qwen3:1.7b, paired over the same seeds, gives McNemar's exact p of 0.0625 against a paired interval that excludes zero: the edge of what five runs can show, not a finding that one method does better in general.

The fewest model calls each task allows (worked out from the task, not from any run):
`one-dataset` 2 by either method; `best-run` 3 by tool calls when one reply may ask for
several tools (4 to 6 when it asks for one at a time) and 2 by code mode; `loss-drop` 2 by
either method.

What the code-mode programs did, counted from the saved runs:

| Task | Model | Runs | Programs tried | Ran to the end | Refused | Functions never called | Stopped by a limit | Failed while running | Runs with no program |
|---|---|---|---|---|---|---|---|---|---|
| `one-dataset` | qwen3:0.6b | 5 | 25 | 8 | 5 | 0 | 0 | 12 | 0 |
| `one-dataset` | qwen3:1.7b | 5 | 14 | 4 | 1 | 0 | 0 | 9 | 0 |
| `best-run` | qwen3:0.6b | 5 | 21 | 1 | 14 | 0 | 0 | 6 | 0 |
| `best-run` | qwen3:1.7b | 5 | 21 | 1 | 12 | 0 | 0 | 8 | 0 |
| `loss-drop` | qwen3:0.6b | 5 | 11 | 5 | 5 | 0 | 0 | 1 | 0 |
| `loss-drop` | qwen3:1.7b | 5 | 10 | 4 | 0 | 3 | 0 | 3 | 0 |

The passes of the three sets side by side (each counted by the lab from its own saved runs):

| Task | Method | Model | First set | Second set | Third set (these runs) |
|---|---|---|---|---|---|
| `one-dataset` | Tool calls | qwen3:0.6b | 0 of 5 | 0 of 5 | 0 of 5 |
| `one-dataset` | Code mode | qwen3:0.6b | 0 of 5 | 0 of 5 | 0 of 5 |
| `one-dataset` | Tool calls | qwen3:1.7b | 4 of 5 | 5 of 5 | 5 of 5 |
| `one-dataset` | Code mode | qwen3:1.7b | 0 of 5 | 0 of 5 | 0 of 5 |
| `best-run` | Tool calls | qwen3:0.6b | 0 of 5 | 0 of 5 | 0 of 5 |
| `best-run` | Code mode | qwen3:0.6b | 0 of 5 | 0 of 5 | 0 of 5 |
| `best-run` | Tool calls | qwen3:1.7b | 0 of 5 | 0 of 5 | 0 of 5 |
| `best-run` | Code mode | qwen3:1.7b | 0 of 5 | 0 of 5 | 0 of 5 |
| `loss-drop` | Tool calls | qwen3:0.6b | 0 of 5 | 0 of 5 | 0 of 5 |
| `loss-drop` | Code mode | qwen3:0.6b | 0 of 5 | 0 of 5 | 0 of 5 |
| `loss-drop` | Tool calls | qwen3:1.7b | 0 of 5 | 0 of 5 | 0 of 5 |
| `loss-drop` | Code mode | qwen3:1.7b | 2 of 5 | 0 of 5 | 1 of 5 |

What the saved runs show, read from their steps:

- **Six passes out of 60 runs.** qwen3:1.7b passed `one-dataset` by tool calls 5 times out
  of 5, and `loss-drop` by code mode once (seed 2, whose program defined `main()`, called it
  and printed the difference; the answer said 0.4). Nothing else passed. On `best-run`, the
  one task where code mode can save model calls, no run of either method passed.
- **The tool-loop runs were the same as in the second set.** Their requests did not change,
  and all 30 tool-loop runs on the practice records made the same model calls, with the same
  token counts and the same answers, as there (only the wall times differ). So the code-mode
  rows' differences from the second set came with the two changes to code mode, not with
  Ollama answering the same request differently. Which of the two changes did what can be
  read only where a run shows it, as below.
- **The new ending, three times.** Three of qwen3:1.7b's five code-mode runs of `loss-drop`
  (seeds 3, 4 and 5) again wrote `def main():` and never called it. None of the three was run,
  and the model was told so; each time it replied `main()` as plain text, outside a fenced
  block, which the run took as its final answer, and failed. In the second set the same seeds'
  programs ran in 1 step, printed nothing, and the answers gave numbers the model had not read.
  The message did not lead to a working program in these runs; it put the failure on the
  record instead of an invented number.
- **The first programs changed with the rules' sentence.** It is the only part of code mode's
  first request that differs from the second set's, and every first program of that row
  differed from the second set's. Seed 2's now called `main()` and passed. Five runs cannot
  show whether the sentence makes such a call more likely. Over all 30 code-mode runs on the
  practice records, 28 first replies differed from the second set's and 2 were the same
  (`best-run`, qwen3:1.7b, seeds 1 and 5). A model run with a fixed seed can reply differently
  when any part of its request changes, whatever the change means, so a different reply shows
  that the request changed, not what the sentence's words did.
- **Refusals** were 37 in all: a generator expression 15 times (9 by qwen3:1.7b on
  `best-run`), the name `next` 6, a function named after a tool 7 (`def get_dataset` 4,
  `def get_run` 3), `import` 4, a conditional expression 2, the method `.format()` 2 and text
  that is not Python once. qwen3:1.7b had 12 programs refused on `best-run`, against 3 in the
  second set.
- **Failures while running** were 39: a tool error from passing a name where an id goes 30
  times (`get_dataset("Recipe cards")`, `get_dataset("recipe_cards")`, `get_run("Garden
  notes")`), an id that was not a string 5, a key the result does not have 3 and `.get()` on a
  list once. Four of qwen3:1.7b's five code-mode runs of `one-dataset` called
  `get_dataset("Recipe cards")`, were told no dataset has that id, then ran `list_datasets()`
  without printing it and answered that no such dataset exists.
- **No run wrote no program, and no program hit a limit.** Eleven code-mode runs spent the
  whole call budget on programs that were refused or failed: six of qwen3:0.6b (three each on
  `one-dataset` and `best-run`) and five of qwen3:1.7b (three on `best-run`, one each on
  `one-dataset` and `loss-drop`).
- **No model sent a `limit` argument,** and in the tool loop the models mostly asked for no
  tool at all, as in the second set: no tool-loop run of qwen3:0.6b, and none of qwen3:1.7b on
  `loss-drop`, sent an MCP call. On `best-run` all five qwen3:1.7b tool-loop runs asked for
  `list_runs` once and answered with a loss they had not read: `list_runs` gives no losses.
- **Code mode's requests were longer.** Its system message carries the typed interface and
  the rules: its first calls read 1,125 to 1,134 prompt tokens, the tool loop's 470 to 479
  (Ollama's counts in these runs).

How far these numbers go. Each row is repeats of one method on one task, with one model and
the same settings. A difference between two rows shows what happened in these saved runs, not
why it arose, and not what another model, task or number of repeats would show. With 5 runs a
side, take the passes seen (5 of 10 runs on `one-dataset` with qwen3:1.7b) and suppose each
pass were equally likely to have landed on either side, as it would be between two equally
good methods with independent runs. Then a split of 5 of 5 against 0 of 5, one way or the
other, would come about one time in 126 (worked out under that supposition, not measured).
These runs are not independent: the five repeats used the same prompt and often wrote the
same reply, as the identical programs above show. So the real chance of such a split is
higher than that figure. With ten of the twelve rows at 0 of 5, the table still shows that
these two small models seldom got either method right on these tasks; it shows almost
nothing about the methods themselves, and not that one is better. Between the three sets the
code-mode rows moved by at most two passes in five, each time after a different change, so
the three tables do not show what any one change did either. What each method does, call by
call, is shown by the scripted runs above, not by these.

**This lab's records.** With the switch on in the same lab, a dataset named "Recipe cards"
was made from the built-in sample in that lab's own data folder (17,802 training
characters), and `one-dataset` was run once by each method on qwen3:1.7b, seed 1, source
"This lab's records". The tool loop passed: it asked for `list_datasets` and answered
17,802 (2 model calls, 1 MCP call, 1,072 prompt and 72 output tokens, 1,518.1 ms). Code mode
failed: its first program defined a function named `get_dataset` and was refused, and the
five after it called `get_dataset("recipe_cards")` or `get_run("recipe_cards")` and failed,
until the call budget was spent (6 model calls, 9 MCP calls, 7,822 prompt and 128 output
tokens, 3,018.8 ms). The call log listed those MCP calls as from the Agents tab.

## Real world

The lab's version is small on purpose. The two quotations below were found character for
character on their pages, read 26 December 2026. The other points are in the lab's own
words, from pages its design read on 26 December 2026 through a tool that summarises; they
have not been checked word for word.

- **Annotations are claims.** The MCP specification's page on tools
  (<https://modelcontextprotocol.io/specification/2026-07-28/server/tools>, read 26 December
  2026): "For trust & safety and security, clients MUST consider tool annotations to be
  untrusted unless they come from trusted servers." The lab's client does not rely on them;
  its host checks each call itself.
- **Code mode.** Cloudflare's blog post of 26 September 2025 by Kenton Varda and Sunil Pai
  (<https://blog.cloudflare.com/code-mode/>, read 26 December 2026): "Convert the MCP tools
  into a TypeScript API, and then ask an LLM to write code that calls that API". The post
  says agents handled many more tools, and more complex ones, this way. The lab tests nothing
  about many tools: it shows only its own three tasks, four tools and two small models.
- **HTTP transport** (<https://modelcontextprotocol.io/specification/2026-07-28/basic/transports/streamable-http>):
  servers must check the `Origin` header to prevent DNS rebinding, should listen only on
  localhost when run locally and should authenticate connections; this revision dropped
  protocol-level sessions. Not checked word for word.
- **Authorisation** (<https://modelcontextprotocol.io/specification/2026-07-28/basic/authorization>):
  optional; when an HTTP server supports it, it is OAuth 2.1. The lab's access token is a
  fixed bearer token, not MCP authorisation. Not checked word for word.
- **What a real platform adds** (from Cloudflare's documentation,
  <https://developers.cloudflare.com/agents/api-reference/codemode/>, not run here and not
  checked word for word): a separate isolate per program with memory and CPU limits enforced
  by the runtime, TypeScript, credentials held by the host outside the sandbox, sign-in for
  many users, and a policy for the network. The lab has a parse-tree walker over a Python
  subset in one child process.

## See it

1. **Settings → MCP server for other programs.** What it serves and never serves, the
   switch, who may call it, the address, how to connect a program, and the calls since the
   lab started.
2. **Agents lab → MCP and code mode → Choose the server.** Practice records, or this lab's
   records while the switch is on. Choosing sends nothing.
3. **Discover the tools, and what they become.** **List the tools** shows the exact
   `tools/list` bytes, the four tools, and each tool three ways: as the server listed it, as
   the tool loop's tools entry, and as a code-mode signature.
4. **Run a task.** Choose a task, a method (or both), a model, repeats, the window and the
   budget. Nothing is sent before **Run**.
5. **The run, step by step.** Each `tools/call` with its bytes and the host's verdict; for
   code mode, the program with line numbers, any refusal where it happened in the
   interpreter's own words, the calls it made and what it printed. **Inspect context** shows
   the tools field or the typed interface in each request.
6. **Compare the two methods.** The table above, made from the saved runs on this tab, with
   the fewest calls worked out and the route's caveat.

## Read it

- [`server/modellab/mcp_server/protocol.py`](../../server/modellab/mcp_server/protocol.py), excerpt `mcp_handle`: one MCP request answered without a network.
- [`server/modellab/mcp_server/records.py`](../../server/modellab/mcp_server/records.py), excerpt `mcp_records_projection`: what of a run or dataset a tool may return.
- [`server/modellab/agents/code_mode/interpreter.py`](../../server/modellab/agents/code_mode/interpreter.py), excerpt `code_mode_walk`: the lab's interpreter walking a program's parse tree.
- [`server/modellab/agents/code_mode/pattern.py`](../../server/modellab/agents/code_mode/pattern.py), excerpt `code_mode_loop`: a program for each round, run in the lab's interpreter.

## Common misunderstandings

- **"MCP makes a tool safe."** The protocol says how tools are listed and called. Deciding
  what a tool may return, and who may call it, is the server's code; checking each call is
  the host's.
- **"The annotations say it is read-only, so it is."** They are the server's own words about
  itself. The lab's tools are read-only because their code only reads.
- **"Code mode always uses fewer tokens."** In these runs every code-mode row's median prompt
  tokens was higher than the tool-loop row's beside it, and its first request alone was more
  than twice as long.
- **"The program runs in Python."** It runs in the lab's interpreter for a small part of
  Python. An import, a `class` or a `while` is refused before anything runs.
- **"The practice records are my runs."** They are authored, served under another server
  name. Only **This lab's records** reads the lab's data folder, and only while the switch is
  on.
