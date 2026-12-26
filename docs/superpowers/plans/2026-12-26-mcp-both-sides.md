# MCP on both sides, and tool calls against code mode: implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking. In this repository `superpowers:<name>` means `.agents/skills/<name>/SKILL.md`.

**Goal:** The lab serves its runs and datasets as a read-only MCP server at `/mcp`, off by default; a new Agents lab tab discovers and calls an MCP server (practice records in process, or the lab's own when switched on); and the same tasks are compared by tool calls and by code mode run in the lab's own interpreter.

**Architecture:** One pure MCP protocol handler (`server/modellab/mcp_server/protocol.py`) given a records source serves both the HTTP route and the Agents tab, which calls it through `httpx.MockTransport` so no socket is opened. The agent runner gains a tool backend interface; code mode is a new pattern whose program runs in a child process that walks the parse tree of a Python subset and asks the parent for each tool call.

**Tech Stack:** Python 3.13, FastAPI, httpx, pytest (scripted fake Ollama in `server/tests/fakes/ollama.py` and `server/tests/test_agents.py`); React, TanStack Query, Vitest; Playwright.

**Spec:** `docs/superpowers/specs/2026-12-26-mcp-both-sides-design.md` (read it first; this plan does not repeat its reasons).

## Global constraints

- Work in your worktree; never push, never touch ports 8321 or 8399 or the owner's `data/`.
- No file named in `runtime/*/source-hashes.json` is edited; `python scripts/relock.py --check` reports every lock unchanged at the end of each phase.
- MCP revisions served: `2026-07-28` (stateless, `_meta`) and `2025-11-25` (by `initialize`, no session id). Server info name `model-lab`.
- `/mcp` limits: body 16,384 bytes; 20 requests a burst then 60 a minute per address (`429`, `Retry-After`); 4 at once; reply at most 65,536 bytes; lists at most 50 entries; evaluations at most 100.
- Interpreter limits: program 4,000 characters, 2,000 parse-tree nodes, 20,000 steps, 20 tool calls, strings 10,000 characters, lists 1,000 items, integers below 10**18, printed output 4,000 characters, 10 s wall, child `RLIMIT_CPU` 5 s, Linux `RLIMIT_AS` 512 MiB, protocol lines 65,536 bytes.
- Never `exec`, `eval` or `compile` of model text anywhere; `ast.parse` of model text only inside the child.
- Nothing contacts Ollama except Connect and Run; nothing opens a socket for MCP from the client side.
- Tools never return dataset text, `preview`, file paths, `source_dir`, source URLs, labels or Hub ids, word or character counters, error messages, evaluation `sample`, or a private dataset's name.
- Text: British spelling, sentence case, plain words; every new term in `docs/glossary.md`; tokens only (`DESIGN.md`); loading, empty and error states; keyboard; no page scroll at 390 px.
- Tests needing a machine-only prerequisite skip with a reason (`server/tests/prerequisites.py`).
- Commit with explicit paths, tests green, message ending with the attribution lines the coordinator gives.
- Run targeted tests only (`uv run --offline pytest <files>`, `pnpm vitest run <files>`, `pnpm typecheck`); the coordinator runs the full gates after each merge.

## Review focus

1. **A browser page or a network peer reaching `/mcp`.** Expect: any `Origin`, `Sec-Fetch-Site` other than `none`, a forwarding header, a non-JSON content type, or a non-loopback peer without the token (or in network mode with the token switched off) is refused before the switch is read and before the body is parsed. Pinned in phase 2, `test_mcp_endpoint.py`.
2. **Private data leaking through an innocent field** (a dataset name, an error message holding a path, a run config key holding a prompt). Expect: the marker test finds no marker in any answer. Pinned in phase 1, `test_mcp_records.py::test_no_answer_holds_private_or_text_fields`.
3. **A hostile or runaway program** (deep nesting, `"a" * 10**9`, `range(10**12)`, an endless comprehension, a dunder walk such as `().__class__`). Expect: a refusal or a limit stop, recorded, and the child gone. Pinned in phase 3, `test_code_mode_interpreter.py` and `test_code_mode_host.py`.
4. **Stop pressed while a program is mid-run or waiting on a tool.** Expect: the child is killed within a second, the run ends `stopped`, no further MCP call is sent. Pinned in phase 5, `test_agents_code_mode.py::test_stop_kills_the_program`.
5. **The switch turned off between Discover and Run** on "This lab's records". Expect: the run's tool steps are `protocol_error` with the server's words, the run ends without a crash, and the call log lists the refusals. Pinned in phase 4, `test_agents_mcp.py::test_switch_off_mid_run`.

## Phases, dependencies and parallel work

| # | Phase | Needs | Can run beside |
| --- | --- | --- | --- |
| 1 | MCP server core: tools, records projection, protocol handler | — | 3 |
| 2 | `/mcp` endpoint, the switch, security, call log, Settings card | 1 | 3, 4 |
| 3 | The lab's interpreter and its child process | — | 1, 2, 4 |
| 4 | Agent MCP client, tool backends, MCP bytes, tool-loop runs | 1 | 2, 3 |
| 5 | Code-mode pattern and the comparison (server) | 3, 4 | — |
| 6 | The Agents lab tab | 4, 5 (steps 1 to 4 of the tab need only 4) | — |
| 7 | Real runs on the Mac, evidence, guide, glossary, docs, Map | 2, 6 | — |

Each phase ends with its targeted tests green, `pnpm typecheck` where web changed, `python scripts/relock.py --check`, a second agent's review, and the coordinator's full gates on `main`.

---

## Phase 1: MCP server core

**Files:**
- Create: `server/modellab/mcp_server/__init__.py`, `tools.py`, `records.py`, `protocol.py`
- Create: `server/modellab/agents/fixtures/practice_records.json`
- Create: `server/tests/test_mcp_records.py`, `server/tests/test_mcp_protocol.py`

**Interfaces:**
- Produces:
  - `mcp_server.tools.DEFINITIONS: list[dict]` (four entries: `name`, `title`, `description`, `inputSchema`, `outputSchema`, `annotations`), `SERVER_INFO = {"name": "model-lab", "title": "Model lab", "version": <lab version>}`, `INSTRUCTIONS: str`, `VERSIONS = ("2026-07-28", "2025-11-25")`.
  - `mcp_server.records.Records` (Protocol): `runs() -> list[dict]`, `run(run_id: str) -> dict | None`, `datasets() -> list[dict]`, `dataset(dataset_id: str) -> dict | None`; `LabRecords(data_dir: Path)`, `PracticeRecords()`.
  - `mcp_server.protocol.Reply` (dataclass: `status: int`, `headers: dict[str, str]`, `body: bytes`); `handle(method: str, headers: Mapping[str, str], body: bytes, records: Records) -> Reply`; `call_tool(name: str, arguments: dict, records: Records) -> dict` (the MCP result object).

- [ ] **Step 1: Write the fixture.** `practice_records.json` holds five runs and three datasets with the spec's authored values: `ds-garden` "Garden notes" (train 48210, val 5360, 12 files), `ds-recipes` "Recipe cards" (train 30900, val 3400, 40 files), `ds-diary` private (train 12000, val 1300, 3 files); `run-a` (ds-garden, evaluations val 2.91, 2.47, 2.31 at 200, 400, 600), `run-b` (ds-garden, 2.84, 2.52, 2.44), `run-c` (ds-garden, failed at 250, one evaluation 2.95), `run-d` (ds-recipes, 2.40, 2.12), `run-e` (ds-diary, 2.60). Top-level `"note": "Authored practice records for the Agents lab. Not anyone's runs."`.

- [ ] **Step 2: Write the failing records tests** in `test_mcp_records.py`:

```python
def test_practice_records_answer_the_three_tasks():
    r = PracticeRecords()
    assert [d["id"] for d in r.datasets()] == ["ds-diary", "ds-recipes", "ds-garden"]  # newest first
    assert next(d for d in r.datasets() if d["id"] == "ds-diary")["name"] is None
    assert r.dataset("ds-recipes")["train_chars"] == 30900
    assert "val_loss" not in json.dumps(r.runs())          # list_runs carries no losses (spec D9)
    assert r.run("run-a")["evaluations"][-1]["val_loss"] == 2.31

def test_no_answer_holds_private_or_text_fields(lab):
    # A dataset and a run made through the lab's own stores, every text field set to a marker.
    ...  # make a private dataset whose name, preview, file path, source_dir and text contain "MARKER-"
    ...  # make a run whose config has a prompt-like key and an evaluation sample containing "MARKER-"
    r = LabRecords(lab.data_dir)
    every = json.dumps([r.runs(), r.datasets(), *map(r.run, ids), *map(r.dataset, dataset_ids)])
    assert "MARKER-" not in every
    assert all(set(d) <= DATASET_FIELDS for d in r.datasets())

def test_reading_records_writes_nothing(lab):
    before = snapshot(lab.data_dir)          # every path with its size and mtime_ns
    r = LabRecords(lab.data_dir); r.runs(); r.datasets(); [r.run(i) for i in run_ids]
    assert snapshot(lab.data_dir) == before
```

Build the dataset and run with the helpers `server/tests/test_openai_api.py` and `server/tests/test_datasets*.py` already use; name them in a comment.

- [ ] **Step 3: Run and see them fail.** `cd server && uv run --offline pytest tests/test_mcp_records.py -q` → FAIL (`ModuleNotFoundError: modellab.mcp_server`).

- [ ] **Step 4: Implement `records.py`.** `LabRecords` reads with `RunStore.list(read_only=True)`, `RunStore.read_metrics`, `list_datasets` and `read_dataset`; projects through two allow-lists (`RUN_FIELDS`, `DATASET_FIELDS`, `SETTING_KEYS` from the spec). Private: `info.private` gives `name: None`; a run's `trained_on_private` from `config["trained_on"]["dataset_private"]`. `error_code` only, never `error.message`. Thinning of evaluations: evenly spaced indices keeping first and last. A record that cannot be read is skipped in lists and is `None` for one id.

- [ ] **Step 5: Write the failing protocol tests** in `test_mcp_protocol.py`, using `PracticeRecords()` and helpers `modern(method, params=None, name=None)` and `legacy(method, params=None)` that build headers and body:

```python
def test_tools_list_modern():
    reply = handle("POST", *modern("tools/list"), PracticeRecords())
    body = json.loads(reply.body)
    assert reply.status == 200 and reply.headers["content-type"].startswith("application/json")
    assert body["result"]["resultType"] == "complete"
    assert body["result"]["_meta"]["io.modelcontextprotocol/serverInfo"]["name"] == "model-lab"
    assert [t["name"] for t in body["result"]["tools"]] == ["list_runs", "get_run", "list_datasets", "get_dataset"]

def test_tools_call_gives_structured_content_and_the_same_json_as_text():
    body = call(modern("tools/call", {"name": "get_dataset", "arguments": {"dataset_id": "ds-recipes"}}, name="get_dataset"))
    result = body["result"]
    assert result["isError"] is False
    assert json.loads(result["content"][0]["text"]) == result["structuredContent"]

def test_errors():
    assert status_code(modern("tools/list", header_version="2025-11-25")) == (400, -32020)   # header mismatch
    assert status_code(modern("nope/nope")) == (404, -32601)
    assert status_code(raw(b"not json")) == (400, -32700)
    assert status_code(raw(b"[]")) == (400, -32600)                                           # batch
    assert status_code(modern("tools/call", {"name": "drop_tables", "arguments": {}}, name="drop_tables")) == (200, -32602)
    unknown_id = call(modern("tools/call", {"name": "get_run", "arguments": {"run_id": "run-z"}}, name="get_run"))
    assert unknown_id["result"]["isError"] is True                                           # tool execution error
    assert handle("GET", {}, b"", PracticeRecords()).status == 405

def test_legacy_initialize_is_stateless():
    reply = handle("POST", *legacy("initialize", {"protocolVersion": "2025-11-25", "capabilities": {}, "clientInfo": {"name": "t", "version": "1"}}), PracticeRecords())
    assert json.loads(reply.body)["result"]["protocolVersion"] == "2025-11-25"
    assert "mcp-session-id" not in {k.lower() for k in reply.headers}
    assert call(legacy("tools/list"))["result"]["tools"]
```

Also: a notification answers 202 with no body; arguments that are not an object give `-32602`; extra or missing arguments give `isError: true` with the reason; an unsupported `_meta` version gives 400 with `error.data.supported == ["2026-07-28", "2025-11-25"]`; `Mcp-Name` in the base64 sentinel form is decoded; every reply carries `Cache-Control: no-store`; a reply over 65,536 bytes is a tool execution error saying so.

- [ ] **Step 6: Implement `tools.py` and `protocol.py`.** Follow Outpost's `apps/server/src/modules/tools/mcp.ts` structure (read it; do not copy its Outpost wording). `handle` never raises: an unexpected exception is `-32603` with a fixed message. Tag `handle` with `# [excerpt: mcp_handle]` and the projection function with `# [excerpt: mcp_records_projection]`; register both in `server/modellab/source/excerpts.py` and `web/src/api/types/sources.ts` with one-line titles.

- [ ] **Step 7: Run.** `cd server && uv run --offline pytest tests/test_mcp_records.py tests/test_mcp_protocol.py tests/test_source.py -q` → PASS. `python scripts/relock.py --check` → unchanged.

- [ ] **Step 8: Commit** the files above.

**Acceptance:** both revisions answer `tools/list` and `tools/call`; the marker and no-write tests pass; no route exists yet.

---

## Phase 2: the `/mcp` endpoint, the switch and the Settings card

**Files:**
- Create: `server/modellab/mcp_server/endpoint.py`, `limits.py`, `calls.py`
- Modify: `server/modellab/settings.py` (`DEFAULTS`, `SettingsUpdate`, module docstring), `server/modellab/access.py` (`AccessMiddleware.__call__` path test), `server/modellab/app.py` (`_include_routers`: the two routers before `openai_routes.router`), `server/modellab/reset_data.py` (the `settings.json` description)
- Create: `web/src/features/settings/McpServerCard.tsx`, `McpServerCard.test.tsx`
- Modify: `web/src/features/settings/SettingsScreen.tsx` (one line), `web/src/api/types/settings.ts`, `web/src/content/controls/registry/settings.json`, `web/src/content/controls/settings.ts` if it lists ids
- Test: `server/tests/test_mcp_endpoint.py`; neighbours `test_settings.py`, `test_access.py`, `test_hosts.py`, `test_reset_data*.py`

**Interfaces:**
- Consumes: `protocol.handle`, `records.LabRecords`.
- Produces: `POST /mcp`; `GET /api/mcp-server` → `{"enabled": bool, "network": bool, "token_required": bool, "calls": [Call]}` where `Call = {"at", "from": "this computer"|"network"|"agents tab", "method", "tool", "arguments", "outcome": "answered"|"refused"|"error", "reason", "status", "bytes", "ms"}`; `calls.record(call: dict) -> None` (phase 4 records the Agents tab's calls); setting `mcp_server`.

- [ ] **Step 1: Write the failing endpoint tests** in `test_mcp_endpoint.py`, with `lab` from `conftest.py` and `network`/`remote` from `test_access.py` (move those two helpers into a shared test module if needed, without changing `test_access.py`'s behaviour):

```python
def test_off_by_default(lab):
    r = lab.client.post("/mcp", content=LIST_BODY, headers=MODERN_HEADERS)
    assert r.status_code == 403 and "switched off" in r.json()["error"]["message"]
    assert "id" not in r.json()

def test_on_answers_loopback(lab):
    lab.client.put("/api/settings", json={"mcp_server": True})
    assert lab.client.post("/mcp", content=LIST_BODY, headers=MODERN_HEADERS).json()["result"]["tools"]

@pytest.mark.parametrize("extra", [{"Origin": "http://127.0.0.1:8000"}, {"Origin": "null"}, {"Sec-Fetch-Site": "same-origin"},
                                   {"Sec-Fetch-Site": "cross-site"}, {"X-Forwarded-For": "10.0.0.2"}, {"Forwarded": "for=1.2.3.4"}])
def test_browser_and_proxy_requests_refused(lab, extra): ...        # 403, switch on
def test_json_only(lab): ...                                         # text/plain gives 415
def test_body_limit(lab): ...                                        # 16,385 bytes gives 413, without Content-Length too
def test_rate_limit(lab): ...                                        # 21st request in a burst gives 429 with Retry-After
def test_get_is_405(lab): ...
def test_network_mode_needs_the_token(network, monkeypatch): ...     # remote peer: 401 without Bearer, 200 with it; cookie refused
def test_network_mode_without_token_refuses_remote(network, monkeypatch): ...  # MODELLAB_REQUIRE_ACCESS_TOKEN off: remote 403, loopback 200
def test_every_call_and_refusal_is_logged(lab): ...                  # GET /api/mcp-server lists both, newest first, at most 100
def test_reset_turns_it_off(lab): ...                                # after the data reset, GET /api/settings has mcp_server False
def test_settings_refuses_non_boolean(lab): ...                      # {"mcp_server": "yes"} gives 422
```

`MODELLAB_REQUIRE_ACCESS_TOKEN=0` (read in `config.network_settings`) sets `require_access_token` false.

- [ ] **Step 2: Run, see them fail** (`404` on `/mcp`).

- [ ] **Step 3: Implement.** Order of checks in `endpoint.py`, before reading the body: forwarding headers; `Origin` present; `Sec-Fetch-Site` not `none` when present; peer (loopback always; non-loopback only when `app.state.network.enabled` and `app.state.access is not None`, the token having been checked by `AccessMiddleware`); the switch (`read_settings(...)["mcp_server"]`, read every request); rate and concurrency; content type; then the body read in chunks to 16,384 bytes. Refusals are JSON-RPC errors with no `id`, code `-32600`, the message in plain words. In `access.py`, add `"/mcp"` to the paths `AccessMiddleware` checks, bearer only (the cookie branch stays `/api` only); add a comment saying why.

- [ ] **Step 4: Run the server tests** listed above → PASS.

- [ ] **Step 5: Write the failing card test** `McpServerCard.test.tsx`: loading, error with retry, off state with the warning and the switch unchecked, toggling sends `PUT /api/settings {mcp_server: true}`, the address shows the page's port and `/mcp`, the empty log text "No program has called the MCP server since the lab started", a log row for a refusal shows its reason, the "How to connect a program" disclosure holds the `curl` example and the `claude mcp add` line and says the lab never runs them.

- [ ] **Step 6: Implement `McpServerCard.tsx`** with the existing `Explained`, `Loading`, `ErrorState`, `TableScroll` components and the chat API card's markup; refetch the log every 5 s only while the card is on screen and the switch is on. Add `settings.mcp_server.switch` to the controls registry.

- [ ] **Step 7: Run.** `cd web && pnpm vitest run src/features/settings && pnpm typecheck` → PASS.

- [ ] **Step 8: Commit.**

**Acceptance:** with the switch off `/mcp` refuses everything; every threat row in the spec has a passing test; the Settings card shows state, address and log at 390 px without page scroll (checked in phase 6's e2e spec).

---

## Phase 3: the lab's interpreter and its child process

**Files:**
- Create: `server/modellab/agents/code_mode/__init__.py`, `interface.py`, `interpreter.py`, `child.py`, `host.py`
- Test: `server/tests/test_code_mode_interpreter.py`, `server/tests/test_code_mode_host.py`, `server/tests/test_code_mode_interface.py`

**Interfaces:**
- Produces:
  - `interface.typed_interface(tools: list[dict]) -> str` (Python-style `def` lines with docstrings from `description`, argument descriptions and a "Returns" block rendered from `outputSchema`; `...` bodies).
  - `interpreter.Refused(Exception)` with `line: int`, `column: int`, `construct: str`, `message: str`; `interpreter.LimitReached(Exception)` with `limit: str`; `interpreter.ProgramError(Exception)` (a runtime error such as a missing key, with `line`).
  - `interpreter.run(source: str, tools: dict[str, Callable[..., object]], limits: Limits) -> Outcome` where `Outcome = {"printed": str, "steps": int, "calls": int}`; `Limits` dataclass with the global constraint values as defaults.
  - `host.run_program(source: str, tool_names: list[str], call: Callable[[str, dict], dict], stop: threading.Event, limits: Limits) -> ProgramRun` where `ProgramRun = {"state": "done"|"refused"|"limit"|"error"|"stopped"|"crashed", "printed": str, "steps": int, "calls": [{"name", "arguments", "result_bytes", "at_ms"}], "refusal": {...} | None, "wall_ms": float}`.

- [ ] **Step 1: Write the failing interpreter tests.** Accepted programs, each with its printed output asserted: the spec's worked-example program against stub tools returning the practice values prints `('run-a', 2.31)`; f-strings `f"{x:.2f}"`; `sorted(rows, key=lambda r: r["v"])`; `for k, v in d.items()`; list comprehension with `if`; `round(2.84 - 2.44, 2)` prints `0.4`. Refused, each asserting `construct` and `line`:

```python
REFUSED = {
    "import os": "import", "from os import path": "import", "def f():\n    pass": "def", "class A: pass": "class",
    "while True:\n    pass": "while", "x = ().__class__": "attribute", "open('x')": "name open",
    "exec('1')": "name exec", "eval('1')": "name eval", "getattr(1, 'x')": "name getattr",
    "__builtins__": "name __builtins__", "x = [1].sort()": "method sort", "try:\n    pass\nexcept: pass": "try",
    "with x: pass": "with", "lambda: 1": "lambda", "global x": "global", "x = yield": "yield",
}
```

Limits, each asserting `limit`: `"a" * 10001` (string size), `list(range(1001))` (list size), `10**19` (integer size), `for i in range(10**6): pass` (steps), 21 tool calls (calls), `print("x" * 5000)` (output), a program of 4,001 characters (program size), `"[" * 3000 + "]" * 3000` (nodes; checked before walking). A name or attribute containing `__` is refused; a string value such as `"__x"` is allowed (test both).

- [ ] **Step 2: Run, see them fail.**

- [ ] **Step 3: Implement `interpreter.py`** as a class walking `ast` nodes with an explicit dispatch table from node type to method; anything not in the table is `Refused`. Each node visit counts one step. Values are only `int`, `float`, `str`, `bool`, `None`, `list`, `tuple`, `dict` and the lambda object it makes itself; tool results are deep-copied from JSON so no host object reaches the program. Size checks after every operation that makes a value. Tag the dispatch with `# [excerpt: code_mode_walk]` and register it.

- [ ] **Step 4: Write the failing host tests** in `test_code_mode_host.py`: a program calling two stub tools returns `state == "done"` with both calls recorded in order; a refused program returns `state == "refused"` and makes no call; `stop.set()` while the child waits on a tool returns `"stopped"` within 1 s and the child's process is gone (`os.kill(pid, 0)` raises); a child that prints a line over 65,536 bytes is `"crashed"`; a program sleeping on a slow stub tool past 10 s is `"limit"` with `wall`; the child is started with `-I` and an environment equal to `child_exchange.lab_environment()` (assert on the `Popen` arguments by monkeypatching); on Linux the child's `RLIMIT_AS` is set (skip with a stated reason elsewhere, `prerequisites.py` style).

- [ ] **Step 5: Implement `child.py` and `host.py`.** The child reads one JSON line (`{"source", "tools", "limits"}`), sets `resource` limits, runs the interpreter with tool functions that write `{"call": {"name", "arguments"}}` and block on a `{"result": value}` or `{"error": text}` line, and ends with one `done`, `refused`, `limit` or `error` line. The host starts it with `child_exchange.module_program("modellab.agents.code_mode.child")` and `start_new_session=True`, uses `selectors` with deadlines as `child_exchange._pump` does, and always ends with `child_exchange.signal_group` and `reap`.

- [ ] **Step 6: Write and pass `test_code_mode_interface.py`**: for phase 1's `DEFINITIONS`, the text has `def list_runs() -> list:`, `def get_run(run_id: str) -> dict:`, each description verbatim in a docstring, and no tool not listed.

- [ ] **Step 7: Run.** `cd server && uv run --offline pytest tests/test_code_mode_*.py tests/test_source.py -q` → PASS (Linux and Mac).

- [ ] **Step 8: Commit.**

**Acceptance:** every construct outside the subset is refused with its line; every limit stops the program; the child never outlives the call; `grep -rn "exec(\|eval(\|compile(" server/modellab/agents/code_mode` finds nothing.

---

## Phase 4: the agent's MCP client, tool backends and tool-loop runs

**Files:**
- Create: `server/modellab/agents/mcp_client.py`, `server/modellab/agents/mcp_runs.py`, `server/modellab/agents/mcp_tasks.json`, `server/modellab/agents/mcp_routes.py`
- Modify: `server/modellab/agents/tools.py` (`Backend`, `GardenTools`, `McpTools`, new verdicts), `runner.py` (`tool_loop(run, question, role, system, backend=GARDEN)`, `Run.tool(..., backend=GARDEN)`), `store.py` (`save_mcp`, `load_mcp`), `service.py` (`kind == "mcp"` branch, `summary` fields `source`, `method`), `routes.py` (`StartRequest`: `kind` adds `"mcp"`, `pattern` adds `"code_mode"`, new `source: Literal["practice", "lab"] = "practice"`), `app.py` (include `mcp_routes.router`), `deletion_kinds.py` (`_agent_run_name` word for `mcp`)
- Modify: `web/src/content/explain/contexts.ts` if `agents_tool_loop`'s explanation names `tools.definitions()`
- Test: `server/tests/test_agents_mcp.py`; neighbours `test_agents.py`, `test_deletion_agent_runs.py`, `test_courses_agents.py`

**Interfaces:**
- Consumes: `protocol.handle`, `PracticeRecords`, `LabRecords`, `calls.record`, the `mcp_server` setting.
- Produces:
  - `mcp_client.McpClient(transport: httpx.BaseTransport)`; `list_tools() -> Exchange`, `call_tool(name: str, arguments: dict) -> Exchange` with `Exchange = {"request": bytes, "response": bytes, "status": int, "result": dict | None, "error": dict | None}`; `McpClient.in_process(source: Literal["practice", "lab"], data_dir: Path, app_state) -> McpClient` (a `MockTransport` that applies the endpoint's switch check for `lab`, records each call with `from: "agents tab"`, and calls `handle`). Building `McpClient` with any transport other than the in-process one raises `ValueError` (this ticket opens no socket).
  - `tools.Backend` (Protocol): `definitions() -> list[dict]` (Ollama shape), `run(name, arguments) -> dict` (the outcome dict `run_tool` returns today, plus `mcp: int | None`, the exchange number); `GARDEN: Backend`; `McpTools(client, run_id, data_dir)`; verdicts `server_error`, `protocol_error` added to `VERDICTS`.
  - `store.save_mcp(data_dir, run_id, number, request, response)`, `store.load_mcp(data_dir, run_id, number, side) -> bytes`.
  - `POST /api/agents/mcp/list` body `{"source"}` → `{"request", "response"(text), "tools", "ollama_tools", "interface"}`; `GET /api/agents/mcp` → `{"tasks", "limits", "sources": {"practice": true, "lab": <switch>}}`; `GET /api/agents/runs/{id}/mcp/{n}/{side}`.

- [ ] **Step 1: Write the failing tests** in `test_agents_mcp.py` (the `agents` fixture and `reply` helper from `test_agents.py`; import them):

```python
def test_client_opens_no_socket():
    with pytest.raises(ValueError):
        McpClient(httpx.HTTPTransport())

def test_list_route_sends_nothing_to_ollama(agents):
    lab, fake = agents
    body = lab.client.post("/api/agents/mcp/list", json={"source": "practice"}).json()
    assert [t["function"]["name"] for t in body["ollama_tools"]] == ["list_runs", "get_run", "list_datasets", "get_dataset"]
    assert "outputSchema" not in json.dumps(body["ollama_tools"]) and fake.requests == []

def test_lab_source_refused_while_switched_off(agents): ...           # 403-shaped LabError naming Settings
def test_tool_loop_over_practice_records_passes(agents):
    # script: list_datasets; then answer "30900"
    active, [run] = start(lab, kind="mcp", task_id="one-dataset", pattern="tool_loop")
    assert run["check"]["passed"] and run["settings"]["source"] == "practice"
    step = next(s for s in run["steps"] if s["kind"] == "tool")
    raw = lab.client.get(f"/api/agents/runs/{run['id']}/mcp/{step['mcp']}/request").content
    assert json.loads(raw)["method"] == "tools/call" and step["verdict"] == "ran"

def test_unknown_tool_and_bad_arguments_are_refused_by_the_host_before_any_mcp_call(agents): ...
def test_server_is_error_becomes_server_error(agents): ...           # get_run run-z
def test_switch_off_mid_run(agents): ...                              # Review focus 5
def test_mcp_bytes_are_checked_against_their_hash(agents): ...        # a changed file gives agents_damaged
def test_garden_tool_loop_unchanged(agents): ...                      # an existing test_agents.py run passes with the same saved bytes
```

`mcp_tasks.json` holds the spec's three tasks with checks in the existing `tasks.check` rule shape (`number`, `text`).

- [ ] **Step 2: Run, see them fail.**

- [ ] **Step 3: Implement** in this order: `store` functions; `mcp_client`; `tools.Backend` with `GardenTools` delegating to the unchanged `run_tool` and `definitions` (no behaviour change: `test_agents.py` must pass untouched); `McpTools` (host checks against the listed `inputSchema` strictly, as `run_tool` does, then `call_tool`, saving bytes and setting `mcp`); runner backend parameter; `mcp_runs.py` (task lookup, listing tools once per run as exchange 1 and saving it, then `tool_loop` with the MCP system line "You answer questions about a model lab's training runs and datasets. Use the tools; never guess a number. When you know the answer, reply in one or two sentences."); `service.start` branch; routes.

- [ ] **Step 4: Run.** `cd server && uv run --offline pytest tests/test_agents_mcp.py tests/test_agents.py tests/test_deletion_agent_runs.py tests/test_courses_agents.py tests/test_mcp_*.py -q` → PASS.

- [ ] **Step 5: Commit.**

**Acceptance:** a tool-loop run over practice records is saved with every MCP exchange's bytes; garden runs are byte-for-byte unchanged; nothing reaches Ollama from the list route.

---

## Phase 5: the code-mode pattern and the comparison

**Files:**
- Create: `server/modellab/agents/code_mode/pattern.py`
- Modify: `server/modellab/agents/mcp_runs.py` (method `code_mode`; `both` queues two batches one after another), `server/modellab/agents/runner.py` (`END_REASONS` adds `program_failed` only if a run can end that way; see step 3), `server/modellab/agents/service.py` (`summary` adds `mcp_calls`, `program_states`)
- Test: `server/tests/test_agents_code_mode.py`

**Interfaces:**
- Consumes: `typed_interface`, `host.run_program`, `McpTools`, `Run.call`.
- Produces: `pattern.code_mode(run: Run, task: dict, client: McpClient) -> str`; run record step kinds `program` (`{"call", "source", "state", "printed", "refusal", "calls": [mcp numbers], "steps", "wall_ms"}`); `PATTERNS["code_mode"]` title "Code mode" and short line "The model writes one short program against the tools; the lab's interpreter runs it and sends back what it printed."; `GET /api/agents/mcp/compare` → rows `{task_id, method, model, runs, passed, model_calls: {median, min, max}, prompt_tokens: {...}, output_tokens: {...}, wall_ms: {...}, mcp_calls: {...}, refusals}` and `fewest_calls: {task_id: {tool_loop, code_mode}}` from `mcp_tasks.json`.

- [ ] **Step 1: Write the failing tests** with the scripted fake Ollama:

```python
PROGRAM = "```python\n" + WORKED_EXAMPLE + "\n```"
def test_code_mode_worked_example(agents):
    # script: call 1 returns PROGRAM; call 2 returns "run-a, with 2.31"
    _, [run] = start(lab, kind="mcp", task_id="best-run", pattern="code_mode")
    program = next(s for s in run["steps"] if s["kind"] == "program")
    assert program["state"] == "done" and program["printed"] == "('run-a', 2.31)\n"
    assert len(program["calls"]) == 5 and run["totals"]["model_calls"] == 2 and run["check"]["passed"]
    second = json.loads(lab.client.get(f"/api/agents/runs/{run['id']}/calls/2/request").content)
    assert second["messages"][-1]["content"].startswith("Program output:") and "tools" not in second
    assert "evaluations" not in json.dumps(second["messages"])        # tool results never entered the model's input

def test_refusal_is_sent_back_and_the_model_may_rewrite(agents): ...  # call 1 imports os; call 2 a valid program; call 3 the answer
def test_no_fenced_block_is_invalid_output(agents): ...
def test_budget_ends_a_run_of_bad_programs(agents): ...
def test_stop_kills_the_program(agents): ...                           # Review focus 4
def test_compare_rows_add_up(agents): ...                              # medians and sums equal those of the saved records
def test_both_queues_one_batch_of_each(agents): ...
```

- [ ] **Step 2: Run, see them fail.**

- [ ] **Step 3: Implement `pattern.code_mode`**: system message = fixed rules (one fenced `python` block; only the functions below and the listed built-ins; print what the answer needs) + the subset in one paragraph + `typed_interface`; loop: `Run.call` with no tools, extract the first fenced block (none: `Ended("invalid_output", ...)`), `run_program` with `call` = `McpTools.run` returning structured content, append a `program` step, send "Program output:\n<printed>" or "The program was refused: <message>" / "The program stopped: <limit>" as the next user message; a reply with no fenced block after a program has run is the final answer. Stop is passed to `run_program`. Tag the loop `# [excerpt: code_mode_loop]` and register it.

- [ ] **Step 4: Run.** `cd server && uv run --offline pytest tests/test_agents_code_mode.py tests/test_agents_mcp.py tests/test_agents.py tests/test_code_mode_*.py -q` → PASS.

- [ ] **Step 5: Commit.**

**Acceptance:** the worked example passes end to end with two model calls and five MCP calls; a refused program is a saved step shown as it happened; comparison numbers are recomputable from records.

---

## Phase 6: the Agents lab tab

**Files:**
- Create: `web/src/features/agents/McpTab.tsx`, `McpTab.test.tsx`, `McpExchange.tsx`, `ToolTranslation.tsx`, `CodeModeRun.tsx`, `McpCompare.tsx`, `McpCompare.test.tsx`, `mcpApi.ts`, `mcp.css`, `McpDiagram.tsx`
- Modify: `web/src/features/agents/AgentsLab.tsx` (tab link "MCP and code mode" to `/agents/mcp` and one branch), `web/src/features/agents/Trajectory.tsx` (render `program` steps through `CodeModeRun`, and the MCP bytes link on tool steps with `mcp`), `web/src/features/agents/ContextInspector.tsx` only if the typed interface needs its own label (prefer a label from the server's `label_parts`)
- Create: `e2e/agents-mcp.spec.ts`; Modify: `e2e/agents-fixture.ts` (saved MCP and code-mode runs, authored from phase 5's test records; marked as authored, replaced by real ones in phase 7)
- Test: the files above; neighbours `AgentsLab.test.tsx`, `WorkflowsTab.test.tsx`

**Interfaces:**
- Consumes: phase 4 and 5 routes; `useOverview`, `ConnectPanel`, `Trajectory`, `ContextInspector`, `GlossaryTerm`, `StateViews`, `TableScroll`, `CodeExcerpt`.
- Produces: `McpTab({overview, connection, model})`, route `/agents/mcp` with `?run=<id>` kept in the address.

- [ ] **Step 1: Write the failing Vitest tests:** the tab sends no request on open other than `GET /api/agents` and `GET /api/agents/mcp`; "This lab's records" is disabled with the reason and a link to Settings while the switch is off; **List the tools** shows request and reply bytes and four rows; the translation marks `inputSchema` → `parameters` and the dropped fields; a saved code-mode run shows the program with line numbers, five calls, the printed output, and a refusal with its line; the compare table's cells equal sums and medians of the fixture records, and shows "fewest model calls (worked out)"; the sandbox section says "not Python", "not an isolate", and the macOS memory note; empty, loading and error states for each panel; keyboard: every control reachable by Tab, disclosures by Enter and Space.

- [ ] **Step 2: Run, see them fail.** `cd web && pnpm vitest run src/features/agents/McpTab.test.tsx src/features/agents/McpCompare.test.tsx`.

- [ ] **Step 3: Implement** in the spec's order (sections 1 to 8). Styles in `mcp.css` with tokens only. The diagram is SVG with `<title>`, a text alternative and a table twin, labelled "a drawing of what the lab's code does, not measured data".

- [ ] **Step 4: Write `e2e/agents-mcp.spec.ts`:** the tab and the Settings card at 1280 px and 390 px, light and dark: no page scroll at 390 px; a saved code-mode run opens from the address; Discover on practice records shows four tools; the Settings switch toggles and the log shows a refusal made by a `request.post` to `/mcp` with an `Origin` header (the spec's server under test only; never a real client).

- [ ] **Step 5: Run.** `cd web && pnpm vitest run src/features/agents src/features/settings && pnpm typecheck && pnpm build`; then `MODELLAB_E2E_PORT=<port from the coordinator> pnpm --dir e2e exec playwright test agents-mcp.spec.ts --trace off` → PASS.

- [ ] **Step 6: Commit.**

**Acceptance:** the learner can follow discover, translate, run, read and compare on saved runs with nothing sent until a button is pressed; states, keyboard, both themes and 390 px pass.

---

## Phase 7: real runs, evidence and documents

**Files:**
- Create: `web/src/features/agents/mcpEvidence.json`, `docs/concepts/agents-and-mcp.md`
- Modify: `docs/concepts/README.md` (link), `server/tests/test_docs.py` (`CONCEPTS` adds `agents-and-mcp`), the guides catalogue `web/src/features/guides/guideCatalogue.json` (follow how `browser-agents.md` was added), `docs/glossary.md`, `docs/CURRENT-STATE.md`, `README.md` (the Agents lab row and the lab's list of what connects where), `docs/concepts/what-runs-this-in-real-work.md` section 6 ("The Agents lab runs no MCP server or client" becomes what is now true), `docs/real-world/agents.md` (only if the "Planned lab" line for `lab-lsz` is still there; it was not found on 26 December), `docs/architecture.md` (the `/mcp` endpoint and `/api/mcp-server` in the routes list), `web/src/features/map/patterns.ts` (two cards), `e2e/agents-fixture.ts` (real records in place of authored ones)
- Test: `server/tests/test_docs.py`, the glossary test (`grep -rn glossary web/src/content/*.test.ts server/tests/test_docs.py` to find it), `web/src/features/map` tests

- [ ] **Step 1: Real runs on the Mac** (the owner's Ollama, `MODELLAB_OLLAMA_LOCAL_ONLY=1`, a lab started by you on a spare port with its own data folder, never 8321 or 8399): each of the three tasks, both methods, `qwen3:0.6b` and `qwen3:1.7b`, 5 repeats, window 4096, budget 6, overflow refuse. Then one run on "This lab's records" with the switch on in that lab. Then, with the switch on, `curl` `tools/list` from the same machine and record the reply size. Write `mcpEvidence.json` in the shape of `durableEvidence.json`: the date, Ollama's version, model digests, each run's summary and the compare rows, every run id. Record counts in the ledger row the coordinator writes (you do not edit the ledger).

- [ ] **Step 2: Write `docs/concepts/agents-and-mcp.md`** in the lab-sf8 order: who uses this and why; the worked example with the real run's numbers (measured, labelled) beside the authored fixture values (labelled); both sides of MCP with file paths; code mode, the interpreter's subset and limits, what it is and is not; the comparison with the real table and "one small model, three tasks"; **Real world** from the spec's sourced quotes, each with its URL and "read 26 December 2026"; where to see it and how to read it (as `test_docs.py` requires).

- [ ] **Step 3: Glossary.** Add entries, each a plain definition and where in the lab it appears: MCP server, MCP client, JSON-RPC, tool discovery, structured content, output schema, protocol error, tool execution error, practice records, code mode, typed interface, bindings, the lab's interpreter, isolate, stateless MCP. Extend the existing "MCP (Model Context Protocol)" entry to point at the tab and `/mcp`.

- [ ] **Step 4: Map cards** in `patterns.ts`, `status: "runs"`: "Tool server over MCP" (`where` Settings and `/agents/mcp`, `measures` "every call to `/mcp` since the lab started, with its outcome", `code` `server/modellab/mcp_server/protocol.py`) and "Code mode" (`where` `/agents/mcp`, `measures` model calls, tokens, time and passes against the tool loop on three tasks, `code` `server/modellab/agents/code_mode/interpreter.py`, `scale` "The lab's own interpreter for a Python subset in a child process; a platform such as Cloudflare's runs programs in V8 isolates").

- [ ] **Step 5: `CURRENT-STATE.md`, `README.md`, `architecture.md`, the stale line(s).** Say only what was built and measured.

- [ ] **Step 6: Run.** `cd server && uv run --offline pytest tests/test_docs.py -q`; `cd web && pnpm vitest run src/content src/features/map src/features/agents && pnpm typecheck && pnpm build`; the e2e spec as in phase 6; `python scripts/relock.py --check`.

- [ ] **Step 7: Commit.**

**Acceptance:** the evidence file and guide numbers agree with the saved runs; every claim about MCP or Cloudflare carries its URL and date; a reviewer can follow the worked example on a real run and recompute the comparison table.

---

## Self-review (done when this plan was written)

- **Spec coverage:** server tools, privacy, threat model (phases 1 and 2); client, tab steps 1 to 8 (phases 4 and 6); comparison and sandbox (phases 3, 5, 6); real world, glossary, docs, Map, evidence (phase 7). Docker runner (D4) and Outpost as a target are not built, as the spec says.
- **Names used across phases:** `handle`, `Reply`, `Records`, `LabRecords`, `PracticeRecords`, `call_tool`, `calls.record`, `McpClient.in_process`, `Exchange`, `Backend`, `GARDEN`, `McpTools`, `typed_interface`, `run_program`, `ProgramRun`, `code_mode`, `save_mcp`, `load_mcp`: each defined once, in the phase that produces it.
- **Shared files with `lab-lsz.6`:** `AgentsLab.tsx`, `agents/routes.py`, `agents/service.py`, `agents/store.py`, `app.py`, `docs/glossary.md`, `source/excerpts.py`, `web/src/api/types/sources.ts`; each change here is one line or one block, to merge simply.
