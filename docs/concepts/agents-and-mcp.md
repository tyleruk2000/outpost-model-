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
evaluation to its last?", answer 0.4), **Code mode**, qwen3:1.7b, practice records, seed 2,
window 4096, call budget 6, overflow refuse. Run `2f371d3c96a142e09e20bcfe9a2f97de`,
26 December 2026. Counts are counted by the lab, tokens reported by Ollama, times measured
on this computer.

| Stage | What happened in this run |
|---|---|
| Discover | MCP exchange 1: the client sent `tools/list` (170 bytes) and the practice server answered with four tools (8,338 bytes). |
| Translate | The lab wrote the four tools as a typed interface: 40 lines, 2,555 characters, put in the system message with the rules of the lab's interpreter. |
| Model call 1 | Ollama reported 1,078 prompt tokens and 59 output tokens. The reply held a program that began `def main():`. |
| The interpreter | Refused before running: "line 1: `def` is outside the lab's interpreter. Programs cannot define functions; write the steps one after another." That message went back to the model as the program's result. |
| Model call 2 | 1,177 prompt tokens, 38 output tokens. The reply held one line: `print(get_run("run-b")["evaluations"][0]["val_loss"] - get_run("run-b")["evaluations"][-1]["val_loss"])`. |
| The interpreter | Ran it: 20 steps, two `get_run` calls (MCP exchanges 2 and 3, 218 bytes sent and 1,530 received each), printed `0.3999999999999999`. |
| Model call 3 | 1,246 prompt tokens, 14 output tokens. Answer: "The validation loss of run-b decreased by 0.4." |
| Check | Passed: the answer contains 0.4 and the server answered `get_run(run_id=run-b)`. The run's totals: 3 model calls, 2 MCP calls, 3,501 prompt tokens, 111 output tokens, 1,133.2 ms. |

The fewest model calls this task allows is 2 for either method (worked out from the task:
one call that asks, one that answers). This run used 3 because its first program was refused.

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
sent with `curl` from the same computer was answered with status 200 and 8,312 bytes: the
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
the program printed is sent back. A refused or failed program is sent back too, and the model
may write another within the call budget. The rule for which part of a reply is the program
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
  macOS enforces no memory limit.
- **What it is not:** it is not Python itself (no imports, `def`, `class`, `while`, `try` or
  `with`, and only the methods listed on the tab), not an isolate and not a container. A tool
  call still running when Stop is pressed finishes in the background and its result is thrown
  away.

## The comparison: two small models, three tasks

Each task by both methods, qwen3:0.6b (digest `7df6b6e0…`) and qwen3:1.7b (`8f68893c…`),
5 repeats (seeds 1 to 5), window 4096, call budget 6, overflow refuse, practice records.
Apple M2 Max, 32 GB, Ollama 0.40.16, 26 December 2026. The machine was busy with other work
(one-minute load average 9.9 to 14.8 on 12 cores), which affects the wall times. Each cell
is the median, with the range over the five runs when they differ. Passes, model calls and
MCP calls are counted by the lab; tokens are reported by Ollama; wall time is measured on
this computer. Copied from `GET /api/agents/mcp/compare`; the run ids are in
`web/src/features/agents/mcpEvidence.json`.

| Task | Method | Model | Passed | Model calls | MCP calls | Prompt tokens | Output tokens | Wall time, ms |
|---|---|---|---|---|---|---|---|---|
| `one-dataset` | Tool calls | qwen3:0.6b | 0 of 5 | 2 (1 to 2) | 1 (0 to 1) | 936 (441 to 936) | 45 (29 to 54) | 236.8 (224.7 to 1,016.0) |
| `one-dataset` | Code mode | qwen3:0.6b | 0 of 5 | 3 (2 to 6) | 1 (1 to 2) | 3,437 (2,187 to 8,579) | 116 (38 to 511) | 790.8 (266.6 to 2,971.5) |
| `one-dataset` | Tool calls | qwen3:1.7b | 4 of 5 | 3 (2 to 3) | 2 (0 to 2) | 1,653 (933 to 1,653) | 83 (83 to 88) | 1,052.1 (837.2 to 1,678.0) |
| `one-dataset` | Code mode | qwen3:1.7b | 0 of 5 | 3 | 2 | 3,431 (3,431 to 3,439) | 98 (98 to 102) | 1,237.8 (1,214.8 to 1,851.4) |
| `best-run` | Tool calls | qwen3:0.6b | 0 of 5 | 1 | 0 | 450 | 33 (13 to 51) | 144.1 (88.0 to 226.4) |
| `best-run` | Code mode | qwen3:0.6b | 0 of 5 | 6 (2 to 6) | 1 (0 to 8) | 8,692 (2,243 to 11,162) | 646 (90 to 778) | 3,905.8 (658.0 to 5,177.5) |
| `best-run` | Tool calls | qwen3:1.7b | 0 of 5 | 1 (1 to 2) | 0 | 450 (450 to 967) | 80 (31 to 109) | 638.3 (238.3 to 1,362.5) |
| `best-run` | Code mode | qwen3:1.7b | 0 of 5 | 3 (2 to 3) | 2 | 3,462 (2,204 to 3,828) | 77 (45 to 124) | 1,189.7 (511.7 to 1,714.0) |
| `loss-drop` | Tool calls | qwen3:0.6b | 0 of 5 | 1 | 0 | 446 | 24 (13 to 32) | 143.3 (95.4 to 252.7) |
| `loss-drop` | Code mode | qwen3:0.6b | 0 of 5 | 2 (2 to 4) | 1 (0 to 2) | 2,291 (2,181 to 4,846) | 113 (62 to 161) | 789.2 (573.5 to 1,470.9) |
| `loss-drop` | Tool calls | qwen3:1.7b | 0 of 5 | 1 | 0 | 446 | 17 | 156.4 (118.9 to 204.7) |
| `loss-drop` | Code mode | qwen3:1.7b | 2 of 5 | 3 (2 to 5) | 2 (2 to 8) | 3,501 (2,212 to 6,184) | 111 (60 to 196) | 1,133.2 (548.6 to 2,207.0) |

The fewest model calls each task allows (worked out from the task, not from any run):
`one-dataset` 2 by either method; `best-run` 3 by tool calls when one reply may ask for
several tools (4 to 6 when it asks for one at a time) and 2 by code mode; `loss-drop` 2 by
either method.

What the code-mode programs did, counted from the saved runs:

| Task | Model | Runs | Programs tried | Ran to the end | Refused | Stopped by a limit | Failed while running | Runs with no program |
|---|---|---|---|---|---|---|---|---|
| `one-dataset` | qwen3:0.6b | 5 | 13 | 3 | 6 | 0 | 4 | 0 |
| `one-dataset` | qwen3:1.7b | 5 | 10 | 5 | 0 | 0 | 5 | 0 |
| `best-run` | qwen3:0.6b | 5 | 22 | 0 | 15 | 0 | 7 | 0 |
| `best-run` | qwen3:1.7b | 5 | 8 | 5 | 0 | 0 | 3 | 0 |
| `loss-drop` | qwen3:0.6b | 5 | 8 | 4 | 4 | 0 | 0 | 0 |
| `loss-drop` | qwen3:1.7b | 5 | 10 | 6 | 3 | 0 | 1 | 0 |

What the saved runs show, read from their steps:

- **Six passes out of 60 runs.** qwen3:1.7b passed `one-dataset` by tool calls 4 times out
  of 5 and `loss-drop` by code mode 2 times out of 5; nothing else passed. On `best-run`,
  the one task where code mode can save model calls, no run of either method passed.
- **In the tool loop the models mostly asked for no tool at all.** No tool-loop run of
  `best-run` or `loss-drop` sent an MCP call. Most answered on their first call, often saying
  they needed more information; two qwen3:1.7b runs of `best-run` asked for `list_runs` with
  an argument it does not take (`{"limit": 50}` and `{"dataset_id": "Garden notes"}`), were
  refused by the host, and then answered. The `limit` was the model's: the lab sent none, the
  tool's schema has no properties, and its description says it lists "at most 50" runs. qwen3:1.7b's one failure on `one-dataset` asked for
  `list_datasets` with `{"limit": 50}`, was refused, and answered without the count. Its four
  passes first asked for `get_dataset` with the name "Recipe cards" as the id, were told no
  dataset has that id, then asked for `list_datasets`.
- **The requests were not the cause, as far as the saved bytes show.** Every tool-loop request
  carried the four tools in Ollama's `tools` field, with `think: false` and the same loop code
  as the Patterns tab, where qwen3:1.7b does ask for tools; the question named what to find,
  and each tool's schema says which arguments it takes, if any. No reply held a tool request
  written as text that the lab did not read, and none was cut short by the output limit.
- **In code mode the most common refusals** were an `import` (11 of qwen3:0.6b's programs),
  a method outside the subset (`.index()`, 5), `def` (5 across both models) and a name never
  bound. The most common failure while running was a tool error from passing a name where an
  id goes: `get_dataset("Recipe cards")` or `get_run("Garden notes")` (the server answered
  that no dataset or run has that id).
  All five qwen3:1.7b code-mode runs of `one-dataset` wrote the same two programs; the second,
  `list_datasets()`, ran but printed nothing, so the model never saw the count.
- **No run wrote no program, and no program hit a limit.** Three qwen3:0.6b runs of
  `best-run` spent the whole call budget on programs that were refused or failed.
- **Code mode's requests were longer.** Its system message carries the typed interface and
  the rules: its first calls read 1,073 to 1,082 prompt tokens, the tool loop's 441 to 450
  (Ollama's counts in these runs).

How far these numbers go. Each row is repeats of one method on one task, with one model and
the same settings. A difference between two rows shows what happened in these saved runs, not
why it arose, and not what another model, task or number of repeats would show. With 5 runs a
side, take the passes seen (4 of 10 runs, or 2 of 10) and suppose each pass were equally
likely to have landed on either side, as it would be between two equally good methods with
independent runs. Then a split of 4 of 5 against 0 of 5, one way or the other, would come
about one time in twenty, and 2 of 5 against 0 of 5 about four times in ten (worked out
under that supposition, not measured). These runs are not independent: the five repeats
used the same prompt and often wrote the same reply. Sent again to the same Ollama on
26 December 2026 by the lab's review, the saved first request of the `loss-drop` tool loop
on qwen3:1.7b drew the same reply on all five seeds ("I cannot determine the answer without
additional information about the validation loss of run-b."). So the real chance of such
splits is higher than those figures. With ten of the twelve rows at 0 of 5, the table shows
that these two small models seldom got either method right on these tasks; it shows almost
nothing about the methods themselves, and not that one is better. What each method does,
call by call, is shown by the scripted runs above, not by these.

**This lab's records.** With the switch on in the same lab, a dataset named "Recipe cards"
was made from the built-in sample in that lab's own data folder (17,802 training
characters), and `one-dataset` was run once by each method on qwen3:1.7b, seed 1, source
"This lab's records". Both failed, as the same seed did on the practice records: the tool
loop sent `list_datasets` with `{"limit": 50}` and was refused (2 model calls, 0 MCP calls,
933 prompt and 88 output tokens, 971.8 ms); code mode called `get_dataset("Recipe cards")`,
then `list_datasets()` without printing it (3 model calls, 2 MCP calls, 3,431 prompt and 98
output tokens, 937.2 ms). The call log listed those MCP calls as from the Agents tab.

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
  Python. An import, `def` or `while` is refused before anything runs.
- **"The practice records are my runs."** They are authored, served under another server
  name. Only **This lab's records** reads the lab's data folder, and only while the switch is
  on.
