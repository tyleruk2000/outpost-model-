# Agents lab: MCP on both sides, and tool calls against code mode

Draft for the owner, ticket `lab-lsz.7` (epic `lab-lsz`). Written 26 December 2026 by a
design agent with the owner away; he has authorised it to be built to completion. Calls
made for him are marked **(call)** and listed under "Decisions for the owner" with the
options and the reason. Statements about the lab are read from `main` at `23cba846`;
statements about Outpost from the owner's read-only checkout (`HEAD` `0bcfee3c`, 26
December 2026). Specification and provider claims were read on 26 December 2026 at the
URLs given; anything not read is marked **(not verified)**.

**What this supersedes.** It replaces phases 1 to 3 and decision D9 of the unapproved
[25 December draft](2026-12-25-agents-lab-design.md) ("the lab as an MCP server: no"),
which stays unedited. That draft's phases 4 to 9 (tool design experiments, My Outpost,
guardrails, cost, memory, journey audit) are not part of this ticket.

## Intent

The owner's words (26 December, through the coordinator): "MCP, both sides: the lab serves
its runs and datasets as an MCP server, and the agent lesson consumes one, with a tool-calls
versus code-mode comparison run in your existing sandbox."

**Who uses this outside the lab.** Two people. (1) A developer who owns an application with
useful records and wants other programs (a desktop assistant, an editor, a hosted agent) to
read them: they write an MCP server and must decide which operations to offer, how to
describe them for a model, and who may call it. Cloudflare hosts such servers remotely. (2)
A developer writing an agent that uses someone else's MCP server: they discover its tools,
offer them to a model, and choose how the model calls them: one tool call per model round,
or "code mode", where the model writes one short program against the tools as a typed
interface and a sandbox runs it. The owner wants to explain both from having built and
measured them.

**The problem this solves.** Today the Agents lab offers three garden tools written into the
request by hand; the lab's only MCP code is a client that collects dataset text from Outpost
and discards the tool descriptions. Nobody can see a server's side, a real `tools/list`
entering a model's request, or measure what code mode saves and costs.

## What exists today (read on `main` at `23cba846`)

| Part | Where | What it does, and what matters here |
| --- | --- | --- |
| Agent runner | `server/modellab/agents/runner.py` | `Run.call` saves exact request and reply bytes, Ollama's `prompt_eval_count`, `eval_count` and durations; `tool_loop` calls `tools.definitions()` and `Run.tool`, which calls `tools.run_tool`. Several tool calls in one reply are run in order. |
| Tools and host checks | `server/modellab/agents/tools.py` | Three fixed tools; verdicts `ran`, `unknown_tool`, `bad_arguments`, `refused`, `tool_error`, `needs_approval`. `calculate` already walks Python's parse tree and never uses `eval`. |
| Runs and routes | `agents/service.py`, `agents/routes.py`, `agents/store.py` | One batch at a time; `StartRequest.kind` is `pattern`, `team`, `workflow`, `browser`; runs under `<data>/agents/runs/<id>/` with `calls/NNN-request.json`. Deleted through the shared preview (`deletion_kinds.py`, one kind for every agent run). |
| Context inspector | `ContextInspector.tsx`, `outpost_chat/context.py` | Splits a saved request into parts; tool definitions' share is Ollama's total minus the lab's count. |
| Lab's MCP client | `server/modellab/datasets/outpost_mcp.py` | Revision `2026-07-28`, stateless (`_meta` version, headers `Mcp-Method`, `Mcp-Name`, `MCP-Protocol-Version`). Accepts only the tools `search_library` and `read_passage` and a server whose `serverInfo.name` is `outpost`, so **it cannot be reused as a general client**. |
| Settings switch precedent | `server/modellab/settings.py`, `openai/routes.py`, `SettingsScreen.tsx` | `openai_api` (default off) in `<data>/settings.json`, read on every request; the page shows a `role="switch"` checkbox, the address, and how to connect Outpost. `settings.py` says the switch "is not a security boundary"; the Host and Origin checks are. The data reset deletes `settings.json` (`reset_data.py`), so it turns switches off. |
| Host and Origin checks | `server/modellab/hosts.py` | Every request's `Host` must be one of the lab's names; an `Origin` must be the lab's own origin; `Sec-Fetch-Site: cross-site` or `same-site` is refused on `/api` and `/v1`. |
| Network mode and token | `server/modellab/access.py`, `config.Network` | In network mode `AccessMiddleware` requires a bearer token or the sign-in cookie on `/api` and `/v1` only; loopback peers pass without one. With `require_access_token` false, `app.state.access` is `None` and nothing is checked. **A new `/mcp` path would be outside both checks.** |
| Records to serve | `training/runs.py` `RunInfo`, `training/routes.py` `/api/runs/{id}/losses`; `datasets/store.py` `DatasetInfo` | Runs: kind, status, step, total steps, config, checkpoints, last losses, evaluations with `sample` (model-written text). Datasets: name, `preview` (text), `files` (paths), `sources` (folders, URLs), `stats` (word and character counters, which reveal the text), `private`. |
| Privacy rules | `datasets/provenance.py`, `docs/architecture.md` | A dataset may be marked private; a run records `config.trained_on.dataset_private`; chat with such a run needs `confirm_private`; private exports need acknowledgement. |
| Coding laboratory sandbox | `server/modellab/coding_laboratory/session.py` | Docker image `modellab-coding:1`, `--network=none --read-only`, unlocked by a runner key and `MODELLAB_CODING_RUNNER=1`; built for one editable training file. The image is recorded as absent on the Mac; CI has none. |
| Child processes | `server/modellab/child_exchange.py` | One bounded request and one reply, then the child's process group is killed. One exchange only: a program that calls tools mid-run needs more than that. |
| Outpost's MCP endpoint | `outpost/apps/server/src/modules/tools/mcp.ts`, `docs/mcp.md` | The model to follow: off until switched on; loopback or home addresses; forwarding headers refused; foreign `Origin` and `Sec-Fetch-Site` refused; `application/json` only; 256 KiB body; 20 a burst then 60 a minute per address; 405 for GET; dual era (`2026-07-28` by `_meta`, and earlier revisions by `initialize`); `server/discover`. |

No file this design edits is named in any `runtime/*/source-hashes.json` (checked for every
file in "Architecture"; the coding laboratory's `runtime/coding-laboratory/` has no lock file).

## Goals

1. **Server side.** The lab answers MCP at `/mcp` with four read-only tools over its runs and
   datasets, off by default, with a designed and tested security boundary and a visible log.
2. **Client side.** A new Agents lab tab where an agent discovers the tools, the learner sees
   the translation into the model's request, runs a task, and reads every MCP exchange.
3. **Comparison.** The same authored tasks by tool calls and by code mode, over repeats,
   compared on model calls, prompt and output tokens, time and passes.
4. Works offline, in CI and on a fresh Linux clone; nothing needs Docker, Outpost or a model
   except a real run.

## Non-goals

- Pointing the agent at Outpost or any other server, the draft's shared transport module,
  tool design experiments, guardrails, cost in money, memory (draft phases 4 to 9).
- MCP resources, prompts, sampling, elicitation, subscriptions, streams, sessions, OAuth.
- Any tool that writes, starts, deletes or changes anything.
- The lab starting, configuring or contacting an MCP client.
- Real Python, imports or a Docker container for code mode.

## Anti-goals (failure even if it works)

- A tool returns dataset text, a file path, a source address, a generated sample or anything
  derived from a private dataset beyond counts.
- A web page, or a machine on the network without the token, reads the lab through `/mcp`.
- Code mode runs model text with `exec` or `eval`, or the page calls the interpreter "Python"
  or "an isolate".
- Practice records are taken for the person's own runs.
- Opening a tab sends anything to Ollama.

## Approaches considered

**Server.** (a) A route that calls the existing JSON routes and filters them; (b) a separate
server process; (c) **one protocol handler, a pure function from request bytes and headers to
reply bytes, given a records source; the `/mcp` route wraps it and the Agents tab calls it in
process** (recommended). (c) lets the learner read one handler serving both the real endpoint
and the lesson, keeps no second process, and makes the practice records a second source of
the same shape.

**Where code mode's program runs** **(call)**. (a) The coding laboratory's Docker runner:
real isolation, but the image is absent on the Mac and in CI, it runs real Python (it could
import modules and read the container's files, so "only the bindings" would not hold), and
tool calls would need a bridge across `--network=none`. (b) `exec` in a restricted
namespace: refused; Python has no safe restricted `exec`. (c) **The lab's own interpreter
for a stated subset of Python, walking the parse tree, in a child process with step, time,
size and call limits** (recommended, and the only one): the program can name nothing the host
did not hand it, which is how an isolate's rule is taught truthfully, and it runs on any
machine. Docker is not used even where present; adding it later is D4.

**The agent's MCP client.** The dataset client is Outpost-only (above). A small general
client (`agents/mcp_client.py`) over an `httpx.Client` whose transport is always in process
(`httpx.MockTransport` calling the handler) **(call)**. It never opens a socket in this
ticket, so the draft's shared transport module is not needed.

## Words used

Host (glossary "Agent host"), MCP server, MCP client, tool discovery (`tools/list`),
structured content and output schema, protocol error and tool execution error, **practice
records** (the authored runs and datasets the practice server serves; never "your runs"),
**code mode**, **typed interface** (the function signatures with docstrings the model is
given), **bindings** (the only names a program can use), **the lab's interpreter** (never
"Python" alone, never "isolate").

## What the person sees

### A. The MCP server, on Settings

A new card **MCP server for other programs** below the chat API card (the lab's switches
live on Settings). In order:

1. One paragraph: what it is for ("lets a program on this computer that speaks MCP read the
   names, settings and recorded losses of your runs and the counts of your datasets"), and
   what it never gives: dataset text, file paths, source addresses, generated samples, or the
   name of a private dataset.
2. The warning, as Outpost's: whatever program you connect may send the answers to a model
   in the cloud.
3. The switch **MCP server off / on** (`role="switch"`), default off.
4. Who may call it: on loopback, programs on this computer; in network mode, also other
   machines that send the access token as `Authorization: Bearer`; nothing else.
5. The address (`http://127.0.0.1:<port>/mcp`, the port from the page as for the chat API).
6. **How to connect a program** (closed `details`): a `curl` example for `tools/list`, the
   command `claude mcp add --transport http model-lab <address>` (from Outpost's
   `docs/mcp.md`, read 17 November 2026; the header option for network mode is **(not
   verified)**), and what the person will see: four tools, each answer as JSON text. The lab
   never runs these.
7. **Calls since the lab started**: a table of the last 100 calls (time, from: this computer /
   network / the Agents tab, method, tool, arguments, result: answered, refused and why, bytes,
   milliseconds). Empty state "No program has called the MCP server since the lab started".
   Refusals are listed too (switched off, not allowed, rate limit, bad request), so a probe is
   visible. Kept in memory only **(call)**.

### B and C. The Agents lab tab **MCP and code mode** (`/agents/mcp`)

1. **What this is for** (before any term). Two developers (above), one diagram (SVG with a
   text alternative and table twin, labelled "a drawing of what the lab's code does"): the
   lab's records → the MCP server (`/mcp`) → `tools/list` and `tools/call` → an MCP client
   (here, this tab) → the model's request → the model → back. Beside it, the same chain with
   code mode: the client turns the tool list into a typed interface; the model writes a
   program; the lab's interpreter runs it, calling the tools; only the printed result goes
   back to the model. Below: what exists before a run (server code, tool descriptions, the
   model's weights), what a run changes (each request's context, the saved record), what
   never changes (weights, the records served).
2. **Choose the server.** **Practice records** (default; authored, nothing leaves the lab,
   "these are not your runs"), or **This lab's records**, enabled only while the MCP switch
   is on, with the switch's state and a link to Settings. Changing the choice sends nothing.
3. **Discover.** **List the tools** sends `tools/list` through the in-process handler and
   shows the exact request and reply bytes (`McpExchange`), then a table: name, title,
   description, each argument with type and description, the output schema, annotations,
   size in bytes. A note: annotations are the server's claim; the spec says clients "MUST
   consider tool annotations to be untrusted unless they come from trusted servers".
4. **Translate.** For each tool, three columns: the MCP entry; the Ollama `tools` entry the
   tool loop sends (`inputSchema` becomes `parameters`; `title`, `annotations` and
   `outputSchema` dropped, highlighted); the code-mode signature with its docstring. Then the
   whole `tools` field and the whole typed interface as they will be sent.
5. **Run.** Task (three, below), method (**Tool calls**, **Code mode**, or **Both**, which
   queues one batch of each), model from the connected Ollama, repeats 1 to 5, window, call
   budget. **Run** starts; nothing is sent before.
6. **Read the run.** The existing trajectory with, at each tool step, the `tools/call`
   request and reply bytes, `isError`, and the host's verdict. For code mode: the model's
   reply, the program extracted from it (line numbers), each tool call the program made in
   order with its MCP bytes, the printed output, and any refusal shown where it happened
   ("line 3: attribute access `os.path` is outside the lab's interpreter"). Every model call
   opens the context inspector: tool definitions (tool loop) or the typed interface (in the
   system message, code mode) and each result entering the next request.
7. **Compare.** One table over saved runs of this tab, grouped by task and method: passes out
   of runs, model calls (median and range), prompt tokens, output tokens, wall time, MCP
   calls, refusals; beside it **the fewest model calls the task allows** for each method,
   worked out from the task design and labelled so. Under it: "Repeats on one small model;
   this does not show why a difference arose." (Corrected 26 December 2026, phase 5 review:
   a row holds only runs whose task, method, model, digest, source and every setting but the
   seed match, and the words are "Each row is repeats of one method on one task, with one
   model and the same settings. A difference between two rows shows what happened in these
   saved runs, not why it arose, and not what another model, task or number of repeats would
   show.")
8. **What the sandbox is and is not.** It is the lab's own interpreter for a small subset of
   Python's syntax, in a child process, with the limits listed (and their numbers). It can
   call only the functions in the typed interface and a short list of built-ins. It is not
   Python, not a V8 isolate, not a container; on macOS the memory limit is not enforced by
   the operating system (below). Then **What a real platform adds** (Real world, below).

### Tasks (authored practice records, code-checked)

| Task | Question | Answer | Tools a right run needs | Fewest model calls (worked out) |
| --- | --- | --- | --- | --- |
| `one-dataset` | How many training characters does the dataset named "Recipe cards" hold? | 30900 | `list_datasets` | Tool calls 2; code mode 2 |
| `best-run` | Of the runs trained on "Garden notes", which has the lowest final validation loss, and what is it? | `run-a`, 2.31 | `list_datasets`, `list_runs`, `get_run` × 3 | Tool calls 3 with parallel calls, 4 to 6 without; code mode 2 |
| `loss-drop` | By how much did the validation loss of `run-b` fall from its first evaluation to its last? | 0.4 | `get_run` | Tool calls 2; code mode 2 |

`best-run` is where code mode can save rounds; `one-dataset` and `loss-drop` are where it
cannot, and code mode's longer system message costs prompt tokens. A refusal or program error
is sent back as the program's result; the model may write another program within the call
budget **(call)**.

## One worked example, end to end

Task `best-run`, code mode, practice records. All numbers below are the fixture's authored
values or worked out from the task; none is measured.

| Stage | Input | Operation and why | Output | Next |
| --- | --- | --- | --- | --- |
| Discover | Practice server | Client sends `tools/list` (stateless: version and capabilities in `_meta`) because a client learns tools by asking | Four entries with input and output schemas; bytes saved | Translate |
| Translate | The four entries | `typed_interface` writes `def get_run(run_id: str) -> dict:` with the description as docstring and the output schema as a "Returns" block | About 40 lines of text (counted when built) | Call 1 |
| Call 1 | System message (rules, typed interface), the question | Sent to Ollama with no `tools` field and the run's seed | A reply holding one fenced program (below; illustration) | Extract |
| Extract | Reply text | The first fenced Python block is taken; a first reply with none ends the run `no_program` (corrected 26 December 2026: the rule is `pattern.EXTRACTION`) | The program | Interpreter |
| Interpreter | Program, bindings for four tools | Child process parses and walks it; each tool call goes to the parent, which sends `tools/call` | 5 MCP calls: `list_datasets`, `list_runs`, `get_run` for `run-a`, `run-b`, `run-c`; printed `('run-a', 2.31)` | Call 2 |
| Call 2 | Call 1's messages, the reply, "Program output: ('run-a', 2.31)" | Sent again in full, because the model keeps nothing | Final answer, for example "run-a, with 2.31" | Check |
| Check | Answer | Contains `run-a` and 2.31 | Passed or failed with reasons | Compare |

```python
ds = [d for d in list_datasets() if d["name"] == "Garden notes"][0]
best = None
for r in list_runs():
    if r["dataset_id"] == ds["id"]:
        last = get_run(r["id"])["evaluations"][-1]["val_loss"]
        if best is None or last < best[1]:
            best = (r["id"], last)
print(best)
```

In the tool loop the same task needs at least three model calls, and the three `get_run`
results (each with its evaluations) are re-sent in every later request; in code mode they
never enter the model's input. Whether that saves prompt tokens overall on `qwen3:0.6b` once
the longer system message is counted is what the real runs measure. Small models may write
code outside the subset (an import, `.sort(key=...)`); that is a recorded failure.

## The server: tools, privacy and threat model

### Tools (four, read-only)

| Tool | Arguments | Returns (structured, and the same as compact JSON text) |
| --- | --- | --- |
| `list_runs` | none | Up to 50 newest: `id`, `kind`, `status`, `step`, `total_steps`, `created_at`, `dataset_id`, `trained_on_private` |
| `get_run` | `run_id` | The above, the allow-listed settings (below), `checkpoints` (count), `evaluations` (`step`, `train_loss`, `val_loss`; at most 100, evenly thinned), `last_step_loss`, `error_code` |
| `list_datasets` | none | Up to 50 newest: `id`, `name` (or `null` and `private: true`), `status`, `train_chars`, `val_chars`, `files` (count), `created_at` |
| `get_dataset` | `dataset_id` | The above, `source_types` (for example `["folder", "url"]`, no paths or addresses), `chars`, `words`, `lines`, `split_rows`, `cleaning` (counts per step) |

Descriptions are two or three plain sentences each, written for small models in Outpost's
manner, for example `get_run`: "Read one training run's settings and its recorded validation
losses, by its id. Use list_runs first to find ids." `list_runs` deliberately gives no losses,
so comparing runs needs `get_run` per run **(call)**. Run settings are an allow-list of
numbers and ids, each included only when the run's `config` has it (`n_layer`, `n_head`,
`n_embd`, `block_size`, `batch_size`, `learning_rate`, `warmup_steps`, `steps`, `seed`,
`device`, `tokeniser_id`, `dataset_id`; names from `kinds/gpt_kind.py` fields) **(call)**;
anything else in `config` is left out. Each result also carries `outputSchema`
conformant `structuredContent` and its JSON as the text block, as the spec says a tool "SHOULD
also return the serialized JSON in a TextContent block" **(call)**: code mode uses the
structure, the tool loop the text.

**Privacy (call: metadata and counts only).** Never returned: dataset `preview`, `files`
paths, `source_dir`, source URLs, labels or Hub ids, `stats.words` and `stats.characters`
counters, error messages (they can hold paths), evaluation `sample` text, prompts, chat
records, agreements, any other lab store. A private dataset is listed with its id and counts
and `name: null`; a run trained on private data has `trained_on_private: true` and no dataset
name. The projection is code (`mcp_server/records.py`) with a test that serialises every
answer over a fixture full of marker strings and asserts none appears.

### Threat model and defences

| Threat | Defence | Where |
| --- | --- | --- |
| A web page in the person's browser posts to `/mcp` (CSRF, DNS rebinding) | `Host` must be the lab's (`TrustedHostMiddleware`); any `Origin` header refused 403, and `Sec-Fetch-Site` other than `none` refused **(call: stricter than Outpost, which allows same-origin; no lab page calls `/mcp`)**; `Content-Type` must be `application/json` (a page cannot send it without a preflight); no CORS headers | `hosts.py` (unchanged), `mcp_server/endpoint.py` |
| Another machine reads the records | Off by default; when on, loopback only unless the lab is in network mode; in network mode `/mcp` is under `AccessMiddleware` with bearer token only (no cookie); network mode with the token switched off (`require_access_token` false) refuses every non-loopback caller **(call)** | `access.py` (one condition), `endpoint.py` |
| A proxy hides the caller | Any `Forwarded`, `X-Forwarded-For`, `X-Real-IP`, `X-Forwarded-Host` refused 403 | `endpoint.py` |
| Flooding | Body at most 16 KiB, read as it arrives **(call)**; per-address 20 a burst then 60 a minute, `429` with `Retry-After` (Outpost's numbers); 4 at once | `endpoint.py`, `mcp_server/limits.py` |
| A tool leaks text | Allow-list projection; size cap 64 KiB per reply; the marker test | `records.py` |
| A tool writes | The source interface has only read methods; records are read with the stores' read-only paths (`RunStore.list(read_only=True)`, `read_dataset`); a test runs every tool and compares the data folder's file list and times before and after | `records.py`, tests |
| The switch is changed by a program on this computer | As for the chat API, the switch records what the person wants and is not a boundary: anything on this computer can already read the data folder. Every change and call is in the log | `settings.py` doc, Settings card |
| Bad JSON-RPC | Parse error, batch, missing id, wrong params, unknown method answered with JSON-RPC errors and codes as Outpost's; header mismatch `-32020`; unsupported version 400 with `supported`; GET, PUT, PATCH, DELETE 405 | `mcp_server/protocol.py` |

**Revisions (call).** `2026-07-28` (stateless, `_meta`, mirrored headers), and `2025-11-25`
by `initialize` with no session id, as Outpost's "dual era", so a client that has not moved to
the newer revision can connect. The coordinator asked for the client's revision only; the
second one is why a person can point a real client at it.

## What is measured and how it is labelled

| Shown | Source | Label |
| --- | --- | --- |
| MCP request and reply bytes, sizes, SHA-256 | Saved bytes | Measured (saved) |
| Tool list, schemas, descriptions | The server's reply | As the server sent it; practice records "authored" |
| Model calls, MCP calls | The saved run's model calls and `tools/call` exchanges | Counted by the lab (corrected 26 December 2026: these were listed with the tokens) |
| Prompt tokens, output tokens | Ollama's `prompt_eval_count`, `eval_count` | Reported by Ollama |
| Wall time | The lab's clock | Measured on this computer |
| Interpreter steps, tool calls, refusals | Interpreter's record | Counted by the lab |
| Passes | Code check on saved runs | Measured over the runs shown, with their count |
| Fewest model calls per method | Task design | Worked out |
| Diagrams, example program, worked example | Authored | Illustration |
| Why a model wrote what it wrote | Not observable | Not available |
| Cloudflare's platform behaviour | Its documentation, dated | Read, not run here |

## Real world (guide section, sourced)

All read 26 December 2026.

- **MCP over HTTP.** Streamable HTTP, 2026-07-28
  (<https://modelcontextprotocol.io/specification/2026-07-28/basic/transports/streamable-http>):
  "Servers **MUST** validate the `Origin` header on all incoming connections to prevent DNS
  rebinding attacks"; "When running locally, servers **SHOULD** bind only to localhost";
  "Servers **SHOULD** implement proper authentication for all connections"; the revision
  removed "the GET stream endpoint" and "protocol-level sessions"; a header that does not
  match the body is rejected "with a `400 Bad Request` HTTP status and JSON-RPC error code
  `-32020`".
- **Tools** (<https://modelcontextprotocol.io/specification/2026-07-28/server/tools>):
  structured content, output schema, the two kinds of error ("Protocol Errors" and "Tool
  Execution Errors"), and that servers "MUST ... Rate limit tool invocations".
- **Remote servers and authorisation**
  (<https://modelcontextprotocol.io/specification/2026-07-28/basic/authorization>):
  "Authorization is **OPTIONAL** for MCP implementations"; when supported over HTTP it is OAuth
  2.1 with "OAuth 2.0 Protected Resource Metadata (RFC9728)", a `401` with `WWW-Authenticate`,
  and `Authorization: Bearer` on every request. The lab's access token is a fixed bearer
  token, not MCP authorisation; the guide says so. Cloudflare's remote server guide
  (<https://developers.cloudflare.com/agents/guides/remote-mcp-server/>): "MCP clients find
  the authorization server from your MCP server's `401` response, sign the user in, and retry
  with a token."
- **Code mode.** Cloudflare's blog, 26 September 2025, Kenton Varda and Sunil Pai
  (<https://blog.cloudflare.com/code-mode/>): "Convert the MCP tools into a TypeScript API, and
  then ask an LLM to write code that calls that API"; "The sandbox is totally isolated from the
  Internet. Its only access to the outside world is through the TypeScript APIs representing
  its connected MCP servers"; "LLMs have seen a lot of code. They have not seen a lot of 'tool
  calls'". The API reference (<https://developers.cloudflare.com/agents/api-reference/codemode/>,
  modified 22 July 2026): a "Worker Loader binding used to create isolated Workers";
  `globalOutbound` "`null` blocks access"; `DynamicWorkerExecutor` timeout default `60000` ms.
- **What a real platform adds** (said as such): a V8 isolate per program with memory and CPU
  limits enforced by the runtime, TypeScript, credentials held by the host outside the
  sandbox, OAuth, many tenants, and network policy. The lab has a parse-tree walker over a
  Python subset in one child process. The claim "code mode uses fewer tokens" is the
  blog's; the lab shows only its own three tasks on one small model.

## Architecture, file by file

### Server

- `server/modellab/mcp_server/` (new package).
  - `tools.py`: the four definitions (name, title, description, `inputSchema`,
    `outputSchema`, annotations `readOnlyHint: true, destructiveHint: false, idempotentHint:
    true, openWorldHint: false`), server info `{"name": "model-lab", ...}`, instructions.
  - `records.py`: `Records` protocol (`runs()`, `run(id)`, `datasets()`, `dataset(id)`
    returning projected dicts), `LabRecords(data_dir)`, `PracticeRecords()`.
  - `protocol.py`: `handle(method, headers, body, records) -> Reply(status, headers, body)`,
    pure, both revisions; JSON-RPC error codes as Outpost's.
  - `endpoint.py`: the `/mcp` router (POST; 405 otherwise), admission checks (switch,
    peer, forwarding, Origin, Sec-Fetch-Site, content type, size), the call log.
  - `limits.py`: per-address token bucket and concurrency.
  - `calls.py`: the in-memory log (deque of 100) and `GET /api/mcp-server` (state, address
    facts, log).
- `server/modellab/agents/fixtures/practice_records.json` (new): five runs, three datasets
  (one private), authored values above.
- `server/modellab/settings.py`: `DEFAULTS["mcp_server"] = False`, `SettingsUpdate.mcp_server`.
- `server/modellab/access.py`: `AccessMiddleware` covers `/mcp` (bearer only).
- `server/modellab/app.py`: include `mcp_server.endpoint.router` and `calls.router` before the
  web page fallback; `reset_data.py`: the `settings.json` description names the MCP switch.
- `server/modellab/agents/mcp_client.py` (new): `McpClient(transport)`, `list_tools()`,
  `call_tool(name, arguments)` → parsed result plus exact request and reply bytes; refuses to
  build without an in-process transport.
- `server/modellab/agents/tools.py`: a `Backend` protocol (`definitions()`, `run(name,
  arguments)`); `GardenTools` wraps today's functions unchanged; `McpTools(client)` adds
  verdicts `server_error` (`isError` true) and `protocol_error` (a JSON-RPC error or a
  refusal such as "switched off").
- `server/modellab/agents/runner.py`: `tool_loop` and `Run.tool` take a backend (default
  `GardenTools`), so the excerpt `agents_tool_loop` changes by one name.
- `server/modellab/agents/code_mode/` (new): `interface.py` (typed interface text from a
  tool list), `interpreter.py` (the walker), `child.py` (the child's entry), `host.py` (the
  parent side, line protocol, limits, kill), `pattern.py` (the code-mode loop).
- `server/modellab/agents/mcp_runs.py` (new): tasks (`mcp_tasks.json`), sources, the two
  methods, the batch body; `service.py` gains a `kind == "mcp"` branch; `routes.py`
  `StartRequest` gains `kind "mcp"`, patterns `tool_loop` and `code_mode`, `source`
  (`practice` or `lab`).
- `server/modellab/agents/mcp_routes.py` (new, prefix `/api/agents/mcp`): `POST /list`
  (`{source}`; returns bytes and parsed list), overview data (tasks, interface preview,
  limits), `GET /runs/{id}/mcp/{n}/{side}`.
- `server/modellab/agents/store.py`: `save_mcp`, `load_mcp` (`calls/NNN-mcp-request.json`,
  numbered per MCP exchange, SHA-256 in the record).
- `server/modellab/source/excerpts.py`: excerpts `mcp_handle`, `mcp_records_projection`,
  `code_mode_walk`, `code_mode_loop`.

### The interpreter (`code_mode/interpreter.py`)

Accepted: assignments to names, tuple unpacking, `+=` and the like; `for` over lists, tuples,
`range`, dict keys and `.items()`; `if`/`elif`/`else`; `break`, `continue`, `pass`; list
comprehensions with one `for` and an optional `if`; literals (numbers, strings, `True`,
`False`, `None`, lists, tuples, dicts); arithmetic `+ - * / // %`, comparisons, `and`,
`or`, `not`, `in`, `is None`; subscripts and slices; f-strings with simple format specs;
calls to the offered tools (keyword or positional) and to `print`, `len`, `min`, `max`,
`sum`, `sorted`, `round`, `abs`, `str`, `int`, `float`, `range`, `enumerate`, `list`, `dict`;
`lambda` only as `key=` to `sorted`, `min`, `max`; the methods `get`, `items`, `keys`,
`values`, `append`, `join`, `lower`, `upper`, `startswith`, `split`. Everything else is a
refusal naming the construct and line: imports, `def`, `class`, `while`, `try`, `with`,
attribute access beyond the methods, names not bound, any name with `__`, `exec`, `eval`,
`open`, `getattr`. **(call)** Changed by the owner on 26 December 2026: `def` at the top
level with plain parameters, `return` and calls to those functions are accepted, calls at
most 20 deep and their bodies at most 200 parse-tree levels in all (`interpreter.py`).
Changed by the owner the same evening (lab-559): a program whose top level holds only `def`
statements (and perhaps `pass` or a docstring) is not run; its step ends `not_called`,
counted apart from refusals, and the model is told that its functions were defined but
never called, as it is told of a refusal. The rules' first paragraph names the program's
own functions among what it can call.

Limits **(call)**: program 4,000 characters and 2,000 parse-tree nodes; 20,000 steps; 20
tool calls; strings 10,000 characters, lists 1,000 items, integers below 10^18; printed
output 4,000 characters; 10 s wall time for the whole program including tool calls; in the
child, `RLIMIT_CPU` 5 s and, on Linux, `RLIMIT_AS` 512 MiB (macOS does not enforce
`RLIMIT_AS`; the page says so). The child is started with `python -I`, the lab environment
from `child_exchange.lab_environment`, imports only `ast`, `json`, `sys`, `resource`, and
talks JSON lines on its pipes: it sends `{"call": ...}` and waits for the parent's result,
then ends with `done`, `refused` or `error`. The parent caps each line at 64 KiB and kills the
child's process group at the end, on a deadline, or on Stop (`child_exchange.signal_group`,
`reap`).

### Web

- `web/src/features/agents/McpTab.tsx` (new) and parts: `McpExchange.tsx` (bytes beside the
  parsed view), `ToolTranslation.tsx`, `CodeModeRun.tsx` (program, calls, refusals,
  output), `McpCompare.tsx`, `mcpApi.ts`, `mcp.css`, `mcpEvidence.json` (last phase).
- `AgentsLab.tsx`: one tab link and one branch (shared with `lab-lsz.6`).
- `web/src/features/settings/McpServerCard.tsx` (new), one line in `SettingsScreen.tsx`,
  `web/src/api/types/settings.ts` (`mcp_server`), `content/controls/registry/settings.json`
  (`settings.mcp_server.switch`), `web/src/api/types/sources.ts` (new excerpt names),
  `content/explain/contexts.ts` (their explanations).
- `web/src/features/map/patterns.ts`: two cards, "Tool server over MCP" and "Code mode",
  `status: "runs"`.

### Files shared with `lab-lsz.6`

`AgentsLab.tsx`, `agents/routes.py` (`StartRequest` literals), `agents/service.py` (one
branch), `agents/store.py`, `docs/glossary.md`, `app.py` router list,
`source/excerpts.py`, `web/src/api/types/sources.ts`. Everything else is new files.

## States, keyboard and 390 px

Every new panel has loading, empty ("No runs on this tab yet", "No calls since the lab
started"), and error with retry; plus: Ollama not answering; local-only not attested; "This
lab's records" while the switch is off (disabled with the reason, not hidden); the server
refused (shown as the run's `protocol_error`); a run left running by a stopped lab. Keyboard:
tabs, switch, method choice and every disclosure reachable and operable; the program is
focusable text, not an editor. Tables in `TableScroll`, diagrams with text alternative and
table twin, no page scroll at 390 px, both themes, reduced motion, colour and type tokens
only.

## Rules that bind it

- Connecting out only on a person's action: no socket is opened by the client (in process);
  Ollama only on Connect and Run; the lab never contacts an MCP client.
- Nothing is written by any tool; the only new files are agent runs (deletable through the
  existing preview) and the setting.
- British spelling, sentence case, plain words; new terms in `docs/glossary.md`.
- Source locks: none touched; `python scripts/relock.py --check` unchanged after each phase.
- Tests skip with a stated reason where a machine lacks something; nothing here needs more
  than Python, Node and the scripted fake Ollama, except the last phase's real runs.

## Risks

- **Small models fail code mode often** (fences, imports, attribute access). Shown, counted
  as refusals; the comparison may read "0 of 5" for code mode. That is a finding.
- **The interpreter is the security boundary for model text.** Mitigated by the child process,
  limits, no `exec`, a refusal test per construct, and a hostile-program test file.
- **The subset differs from what a model expects of Python.** The system message lists it.
- **`/mcp` widens the lab's surface.** Off by default, loopback first, the access rule in
  network mode, and tests for each row of the threat model.
- **Revision drift.** If clients move past `2026-07-28`, they get the `supported` list.
- **Token counts.** Code mode's longer system message may outweigh what it saves on short
  tasks; that is the point of the comparison, not a fault.
- **Two agents add a tab at once.** Kept to one line each in shared files.

## Testing and acceptance

- Server: protocol against authored envelopes (both revisions, every error); each threat row
  as a test through the real app (`lab.client`, and network-mode apps from the existing
  fixtures); privacy marker test; no-write test; interpreter accept and refuse per construct
  and each limit; child killed on deadline and Stop; MCP client against the handler; runner
  paths with the scripted fake Ollama (tool loop pass and fail, code mode pass, refusal then
  retry, invalid output, budget, Stop); no Ollama request on overview or list.
- Web: Vitest for each panel's states, the translation's highlighted differences, the
  comparison arithmetic (sums and medians from saved records), keyboard paths.
- End to end: `e2e/agents-mcp.spec.ts` on saved-run fixtures and the Settings card, desktop
  and 390 px, both themes, `MODELLAB_E2E_PORT` set and never 8321 or 8399.
- Real runs on the Mac: each task, both methods, `qwen3:0.6b` and `qwen3:1.7b`, 5 repeats,
  saved to `mcpEvidence.json` and recorded in the ledger.
- Acceptance (lab-sf8): a reviewer follows the worked example on a real saved run, recomputes
  the comparison table from the records, checks each claim against code or the sources above,
  probes `/mcp` from a page and from a non-loopback address, and records what a first-time
  reader would not understand.

## Decisions for the owner

- **D1. Where code mode's program runs.** (a) Docker runner; (b) the lab's interpreter; (c)
  both. **Chosen (b)**: runs everywhere, and "only the bindings" holds by construction.
- **D2. Privacy of served records.** (a) Metadata and counts only, private names withheld; (b)
  also private names; (c) also previews and samples. **Chosen (a)**.
- **D3. Revisions served.** (a) `2026-07-28` only; (b) also `2025-11-25` by `initialize`,
  stateless. **Chosen (b)**, so current clients connect.
- **D4. Docker later.** Offer the coding runner as a second sandbox where its image exists.
  **Chosen: not now.**
- **D5. Where the switch lives.** (a) Settings, beside the chat API; (b) the Agents tab.
  **Chosen (a)**; the tab shows its state and links there.
- **D6. Call log.** (a) In memory, last 100, cleared at restart; (b) a file in the data folder.
  **Chosen (a)**: nothing new to delete or reset.
- **D7. Origin.** (a) Refuse any `Origin`; (b) allow the lab's own origin, as Outpost does.
  **Chosen (a)**: no lab page calls `/mcp`; browser-based MCP clients are refused.
- **D8. Network mode without a token.** (a) Refuse non-loopback callers; (b) allow them.
  **Chosen (a)**.
- **D9. `list_runs` without losses**, so comparing needs `get_run` per run. **Chosen**; the
  alternative makes `best-run` a one-call task and removes the dependent case.
- **D10. A failed program may be rewritten** within the call budget. **Chosen**; the
  alternative (one program only) understates what an agent host does.
- **D11. The interpreter's subset and limits** as listed. **Chosen**; widen after the real runs
  if a common construct is refused often.
- **D12. Results as JSON text** for the tool loop (the spec's SHOULD), not Outpost-style
  labelled prose. **Chosen**; prose would favour neither method fairly.
- **D13. The agent's client never opens a socket**; the draft's shared transport module is
  dropped. **Chosen.**

## What could not be established

- Which MCP revision current desktop clients (Claude Code, VS Code) send on 26 December 2026,
  and the exact option for sending a bearer header from Claude Code **(not verified)**.
- How `qwen3:0.6b` and `qwen3:1.7b` do on any task: nothing was run.
- The typed interface's token count, which is known only once it is written and sent.
- Whether a Docker-mode lab sees a host-side client as loopback (Docker's port mapping usually
  presents the gateway address) **(not verified)**; the guide tells such users to send the token.
- Cloudflare's own measurements of code mode were not reproduced; only quoted.
