# An agent that sleeps: implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A new Agents lab tab where one named agent keeps its state in a folder, sleeps with no process, wakes on a message or a timer it set, handles its mailbox one message at a time, and carries on after a real process death without resending a finished model call or repeating a side effect, with every wake measured.

**Architecture:** The turn logic is plain Python run in process for unit tests (phase 1). Each wake is a child process started through `server/modellab/child_exchange.py`; the child reads the actor's folder, runs its turns with every step journalled, writes back and exits (phase 2). A new web tab reads the folder and the wakes through new routes (phase 3). Real runs on the Mac, the guide and the sourced comparison close it (phase 4).

**Tech Stack:** Python 3.13 (FastAPI, httpx, pytest), React and TypeScript (Vitest, Playwright), the local Ollama.

**Spec:** `docs/superpowers/specs/2026-12-26-agent-as-an-actor-design.md`. Read it first; this plan does not repeat its reasons.

## Global constraints

- No file named in any `runtime/*/source-hashes.json` is edited; `python scripts/relock.py --check` reports every lock unchanged at the end of each phase.
- Nothing connects out except Ollama on **Send and wake**, **Deliver due timers** and **Wake to carry on**; a lab start fires no timer; opening the tab, creating an actor and leaving a message send nothing.
- Tests pass on Linux under Python 3.13 and on the Mac; a test needing the real Ollama uses `needs_local_ollama_qwen3` from `server/tests/prerequisites.py`.
- Actor name `^[a-z][a-z0-9-]{1,31}$`; at most 8 actors; message at most 500 characters; mailbox at most 32 waiting; memory at most 32 entries, key `^[a-z0-9-]{1,40}$`, text at most 200 characters; timers at most 16; `minutes` one of `"1"`, `"2"`, `"5"`, `"15"`, `"60"`; board at most 16 KiB; conversation at most 64 KiB; journal at most 40 entries and 128 KiB; at most 4 messages a wake; 6 conversation messages sent; per-turn model call budget 6; `num_ctx` 4096; `think` false; seed = the turn's number; wake deadline 900 s; child reply at most 64 KiB.
- Crash points: `None`, `"call:1"`, `"call:2"`, `"effect_key"`, `"effect_done"`; the effect points apply to the first `post_to_board` in the wake, and every point only on a turn's first attempt.
- Teaching text: British spelling, sentence case, plain words, only measured or coded claims; every new term in `docs/glossary.md`; provider claims quoted exactly with URL and "read 26 December 2026" (or the date phase 4 re-reads them).
- Screens: loading, empty and error states, keyboard, no page scroll at 390 px, both themes, colour and type tokens only.
- End-to-end runs set `MODELLAB_E2E_PORT` (never 8321 or 8399). Builders run targeted tests only; the coordinator runs the full gates after each merge.
- Commits: small, explicit paths, tests green, the attribution lines the session gives.

## Review focus

1. **A kill while Ollama is answering** (Stop the process now during call 2, not at a chosen point): the next wake must send call 2 again and count it as *sent*, never *replayed*, because it has no journal entry. Test in task 2.3.
2. **A message sent during a wake after the child's last mailbox read**: it must stay in the mailbox, be listed as waiting when the wake ends, and be handled on the next press, never lost or handled twice. Test in task 2.3.
3. **A lab that stopped while a wake ran**: `wakes.json` has a wake with no end and no process; after a restart it is shown as `ended_with_lab`, and Wake to carry on works; if an orphan child still holds the lock, the wake is refused with `actor_locked`. Tests in task 2.3.
4. **Turn runs leaking into other tabs**: turns are saved as agents runs with `kind: "actor"`; Patterns, Team, Workflows, Browser and the courses check (`courses/checks_assistant.py`) must ignore them. Tests in tasks 2.4 and 3.1.
5. **A hand-edited or damaged state file** (`memory.json` not JSON, too large, a key of the wrong shape): reading state shows the file as damaged, a wake refuses with `actor_state_damaged` before any call, and deletion still works. Tests in tasks 1.1 and 2.4.

---

## Phase 1: the actor's state and the journalled turn, in process

One builder, one reviewer. Leaves `main` with new unused modules and green tests. No route, no web.

### Task 1.1: the state folder

**Files:**
- Create: `server/modellab/agents/actor_state.py`
- Test: `server/tests/test_agents_actor.py`

**Interfaces:**
- Produces: `NAME: re.Pattern`; `class StateDamaged(LabError)` with code `actor_state_damaged` and the file's name in the message; `FILES: tuple[str, ...]` = `("actor.json", "conversation.json", "memory.json", "timers.json", "deliveries.json", "board.txt", "turns.json", "wakes.json")`; `create(data_dir, name, model: dict, now: str) -> dict`; `names(data_dir) -> list[str]`; `read(data_dir, name, file) -> object` (parsed JSON, or `list[str]` lines for `board.txt`; missing file gives its empty value); `write(data_dir, name, file, value) -> None` (whole-file replacement, `durable=True, strict=True`, bounds checked, `LabError` `actor_full` with status 413 when over); `post(data_dir, name, message: dict) -> str` (next `mailbox/NNNNNN.json`, returns its id); `pending(data_dir, name) -> list[dict]` (mailbox messages whose id is not in `turns.json` with state `handled` or `discarded`, oldest first); `due(data_dir, name, now: datetime) -> list[dict]` (timers with `due_at <= now` and not in `deliveries.json`); `sizes(data_dir, name) -> dict[str, int]` (bytes of every file, including each `mailbox/*` file and excluding `.lock`, plus `"total"`).

- [ ] **Step 1: Write the failing tests**

`test_create_makes_one_folder_and_refuses_a_bad_name_or_a_ninth_actor`: `create` for `greenhouse-keeper` makes `agents/actors/greenhouse-keeper/actor.json` holding `name`, `model`, `created_at`; `"Greenhouse"`, `"a"`, `"-x"`, a 33-character name raise `LabError` with status 422; creating 8 then a 9th raises `actor_limit` (409); creating a name twice raises `actor_exists` (409).
`test_mailbox_is_ordered_and_pending_ignores_handled_messages`: three `post` calls give ids `000001` to `000003`; writing `turns.json` with `000001` handled leaves `pending` as `["000002", "000003"]`; a 33rd waiting message raises `actor_full`.
`test_bounds_on_memory_timers_board_and_conversation`: 33 memory entries, a key `"Bad Key"`, a 201-character text, 17 timers, a board over 16 KiB each raise `actor_full` (413) or `LabError` 422 for shape, and the file is unchanged after.
`test_a_damaged_file_is_named`: `memory.json` holding `not json`, or a list instead of an object, makes `read` raise `StateDamaged` whose message names `memory.json`.
`test_due_and_sizes`: a timer due at `t` is in `due(t)` and not in `due(t - 1 s)`; once its id is in `deliveries.json` it is not due; `sizes` equals the sum of the files' byte lengths on disk.

- [ ] **Step 2: Run, expect failures** — `cd server && uv run --offline pytest tests/test_agents_actor.py -q` → errors importing `actor_state`.
- [ ] **Step 3: Implement `actor_state.py`** with `store.folder(data_dir, "actors", name, create=...)`; JSON written compact, UTF-8; times are `store.now()` strings.
- [ ] **Step 4: Run, expect pass.**
- [ ] **Step 5: Commit** `server/modellab/agents/actor_state.py server/tests/test_agents_actor.py`.

### Task 1.2: the turn journal

**Files:**
- Create: `server/modellab/agents/actor_journal.py`
- Test: `server/tests/test_agents_actor.py`

**Interfaces:**
- Consumes: `durable._sha`, `durable._sealed`, `store.folder`, `store.check_id`.
- Produces: `class TurnJournal` with `load(data_dir, run_id) -> TurnJournal` (missing file is empty; raises `durable.damaged()` on a bad seal, a wrong `run`, version other than 1, more than 40 entries or 128 KiB, or a malformed entry); `find(step: str) -> dict | None`; `put(entry: dict) -> None` (seals, replaces that step's entry, rewrites the whole file); attribute `replayed: list[str]`. Entry shapes: `{"step": "c<k>", "kind": "call", "inputs_sha256", "message": {...}, "usage": {...}, "call_n": int, "at"}` and `{"step": "t<k>", "kind": "tool", "inputs_sha256", "verdict", "content", "key": str | None, "state": "intent" | "done" | None, "at"}`.

- [ ] **Step 1: Write the failing tests** `test_turn_journal_round_trips_and_refuses_damage`: put `c1` then `t1`, reload, `find("c1")["message"]` equal; editing one character of the file makes `load` raise `agents_journal_damaged`; 41 entries raise `agents_journal_large`.
- [ ] **Step 2: Run, expect failure.**
- [ ] **Step 3: Implement**, mirroring `durable.Journal.put` and `load`.
- [ ] **Step 4: Run, expect pass.**
- [ ] **Step 5: Commit** `server/modellab/agents/actor_journal.py server/tests/test_agents_actor.py`.

### Task 1.3: the turn and the wake, in process

**Files:**
- Create: `server/modellab/agents/actor_turn.py`, `server/modellab/agents/fixtures/actor_example.json`
- Test: `server/tests/test_agents_actor.py`

**Interfaces:**
- Consumes: `runner.Run`, `runner.native_calls`, `runner.Ended`, `tools.lookup_note`, `tools.calculate`, `tools.notes`, `actor_state`, `actor_journal.TurnJournal`.
- Produces:
  - `TOOLS: list[dict]` (Ollama `tools` entries for `lookup_note`, `calculate`, `remember`, `set_timer`, `post_to_board`; `lookup_note` and `calculate` copied from `tools.definitions()`);
  - `EFFECTS = ("remember", "set_timer", "post_to_board")`;
  - `check_tool(name, arguments) -> dict | None` (a refusal outcome in the `tools.run_tool` shape, or None when allowed; private notes refused as there);
  - `crash(point: str) -> None` (module-level; the worker replaces nothing: it calls `os.kill(os.getpid(), signal.SIGKILL)`; tests monkeypatch it to raise `Crashed(point)`);
  - `class Crashed(BaseException)`;
  - `run_turn(data_dir, name, message: dict, client, *, crash_at: str | None, state: WakeState) -> dict` returning the turn entry `{"message": id, "run_id", "attempt", "state": "handled" | "failed", "sent": int, "replayed": int, "ended": str}`;
  - `handle_wake(data_dir, name, client, *, crash_at: str | None, clock=perf_counter, cpu=time.process_time) -> dict` (the report: `{"version": 1, "turns": [...], "measures": {"first_request_ms", "first_request_cpu_s", "end_cpu_s", "wall_ms", "maxrss_bytes", "state_bytes_start"}, "outcome": "slept" | "failed", "error": dict | None}`);
  - `check_example(data_dir, name) -> dict` (`{"passed": bool, "checks": [{"name", "passed", "detail"}]}` from `actor_example.json`).
- Turn rules: a message is a turn; its run is `agents/runs/<id>/` with `kind: "actor"`, `pattern: "actor_turn"`, `task: {"id": "actor", "question": text}`, `actor: {"name", "message", "turn"}`, settings from Global constraints; a turn already in `turns.json` as `open` reuses its run id (attempt + 1) and loads its journal. Each model call: inputs SHA-256 of `{step, model, messages, tools, options}`; found with the same SHA → replayed (no `Run.call`); found with another SHA → turn `failed` with `journal_changed`. Each tool step journalled the same way; an effect records `intent` with key `<name>/<turn>/t<k>`, calls `crash("effect_key")` if chosen, applies (the target file holds the key: memory entry `set_by`, timer `id`, board line suffix `  [key …]`; an existing key means nothing is written), calls `crash("effect_done")` if chosen, then records `done`. After each call's entry, `crash("call:<k>")` if chosen. A finished turn appends the person's text and the final reply to `conversation.json` and marks the message `handled` in `turns.json`. The system text names the garden, today's date (UTC) and every memory entry as `key: text`.

- [ ] **Step 1: Write the failing tests** (scripted `FakeOllama` from `test_agents.py`, `reply`, an `httpx.MockTransport` client; `actor_turn.crash` monkeypatched to raise `Crashed`):
  - `test_the_worked_example_passes_its_check`: wake 1 script replies with `remember` + `set_timer("2", …)` then text; timers due with a clock 3 minutes on; deliver by `post`ing a `{"kind": "timer", …}` message; wake 2 script replies `lookup_note` ×2, `calculate("48 * 0.5")`, `post_to_board("Water greenhouse A's 48 tomato plants: 24 litres today.")`, text. Assert `check_example(...)["passed"]`, `board.txt` has one line, `len(fake.chats) == 6`.
  - `test_each_crash_point_then_a_second_wake_sends_no_finished_call_again` (parametrised over the four points): first wake raises `Crashed`; second `handle_wake(crash_at=None)` finishes; total chats equal the uncrashed count; exactly one board line; the turn's attempt is 2 and `replayed + sent` equals its calls.
  - `test_a_changed_input_refuses_replay`: edit `memory.json` between the crash and the second wake so call 1's system text differs; the turn ends `failed` with `journal_changed` and no chat is sent.
  - `test_the_next_wake_reads_only_the_files`: after a wake, write a memory entry `shed-key` directly to `memory.json`; the next wake's first request (from `fake.chats[-…]`) holds `shed-key`.
  - `test_refused_tools_are_recorded`: `set_timer` with `minutes` 2 (a number) and `"3"` give `bad_arguments`; `lookup_note("staff-phone-numbers")` gives `refused`; nothing is written.
  - `test_a_wake_handles_at_most_four_messages_in_order`: six pending; one wake handles the first four in id order; two remain pending.
  - `test_a_damaged_file_stops_the_wake_before_any_call`: `memory.json` not JSON; report `outcome == "failed"`, error code `actor_state_damaged`, `fake.chats == []`.
- [ ] **Step 2: Run, expect failures.**
- [ ] **Step 3: Implement `actor_turn.py` and the fixture.** `actor_example.json`: `{"message": "...", "timer_note_contains": "water", "board": {"contains": ["24", "greenhouse a"], "lines_in_wake": 1}, "memory_contains": "tomato", "timers_set": 1}`. Mark `[excerpt: actor_turn_effect]` around the effect code and `[excerpt: actor_wake]` around `handle_wake`, and register both names where `durable_effect` is registered (`server/modellab/source/excerpts.py`, `web/src/api/types/sources.ts`, and `web/src/content/explain/contexts.ts` if it lists names).
- [ ] **Step 4: Run** `cd server && uv run --offline pytest tests/test_agents_actor.py tests/test_agents_durable.py tests/test_agents.py -q` → pass.
- [ ] **Step 5: Commit** the three paths and any excerpt registry file.

**Phase 1 acceptance:** the tests above pass; `relock.py --check` unchanged; nothing else imports the new modules yet.

---

## Phase 2: the child process, the host and the routes

Needs phase 1. One builder, one reviewer.

### Task 2.1: the exit status from the child helper

**Files:**
- Modify: `server/modellab/child_exchange.py` (`exchange` signature and docstring; the module docstring's list of callers)
- Test: `server/tests/test_child_exchange.py`

**Interfaces:**
- Produces: `exchange(..., on_exit: Callable[[int], None] | None = None)`, called once with `child.returncode` after `reap`, on every path where the child was started (including a stop or a timeout), before any error is raised.

- [ ] **Step 1: Failing tests** `test_on_exit_reports_a_clean_exit_a_failure_and_a_signal`: a child `sys.exit(0)` → `[0]`; `sys.exit(3)` → `[3]` and the `EXIT` error; a child that `os.kill(os.getpid(), signal.SIGKILL)` after reading input → `[-9]` and `EXIT`; a `check_stop` that raises after the child is running → a negative value and the caller's exception.
- [ ] **Step 2: Run** `uv run --offline pytest tests/test_child_exchange.py tests/test_child_exchange_callers.py -q` → the new test fails, the others pass.
- [ ] **Step 3: Implement**; existing callers pass nothing.
- [ ] **Step 4: Run again** → all pass.
- [ ] **Step 5: Commit.**

### Task 2.2: the worker

**Files:**
- Create: `server/modellab/agents/actor_worker.py`
- Test: `server/tests/test_agents_actor_process.py`, helper `server/tests/ollama_loopback.py`

**Interfaces:**
- Consumes: `actor_turn.handle_wake`, `AgentOllama`.
- Produces: protocol: input is a 4-byte big-endian length and a JSON request `{"version": 1, "data_dir": str, "actor": str, "crash_at": str | None, "parent": int}`; the worker writes `READY = b"actor-ready\n"` after its imports; it then takes `fcntl.flock(LOCK_EX | LOCK_NB)` on `agents/actors/<name>/.lock` (held: report `outcome: "locked"`); between steps, `os.getppid() != request["parent"]` ends it with `outcome: "orphaned"`; the output is one JSON report (`handle_wake`'s, plus `"ready_cpu_s"`). `ollama_loopback.serve(fake) -> (url, stop)` runs a `ThreadingHTTPServer` on `127.0.0.1:0` that turns each HTTP request into an `httpx.Request` for `fake` and writes its response.

- [ ] **Step 1: Failing test** `test_the_worker_runs_one_wake_against_a_loopback_fake`: start the worker with `child_exchange.exchange` (env = `lab_environment()` + `MODELLAB_OLLAMA_URL` = the loopback URL + `MODELLAB_OLLAMA_LOCAL_ONLY=1`), message 1 pending; report `outcome == "slept"`, one turn handled, `measures` all present and non-negative.
- [ ] **Step 2: Run, expect failure. Step 3: Implement. Step 4: Run, expect pass. Step 5: Commit.**

### Task 2.3: the host

**Files:**
- Create: `server/modellab/agents/actor_host.py`
- Modify: `server/modellab/app.py` (`app.state.actors = ActorHost(data_dir, app.state.agents)` after `app.state.agents`; `await stop_owned(app.state.actors.shutdown)` in `stop_services`)
- Test: `server/tests/test_agents_actor_process.py`

**Interfaces:**
- Consumes: `child_exchange.exchange(on_exit=…)`, `actor_state`, `AgentsLab._lock`, `AgentsLab._active`, `AgentsLab.client`, `ollama_tools.local_only`.
- Produces: `class ActorHost(data_dir, lab, *, now=lambda: datetime.now(UTC), program=None, env=None)` (the last two for tests) with `actors() -> list[dict]`, `create(name, model, digest) -> dict` (no Ollama contact), `state(name) -> dict`, `file(name, file) -> bytes`, `send(name, text, *, wake: bool, crash_at) -> dict`, `deliver(name, *, crash_at) -> dict`, `wake(name, *, crash_at) -> dict`, `stop(name) -> dict`, `discard(name) -> dict`, `shutdown() -> None`, and `held() -> dict | None` (the running wake's `{"name", "pid", "started_at"}`, None when asleep). A wake: `local_only()`; model and digest checked against `lab.client.models()` as `AgentsLab.resume` does; refuse with `agents_busy` if `lab._active` is running; set `lab._active` with `kind: "actor"`, `current` = the open turn's run id; append an open wake to `wakes.json`; thread `agents-actor`; `exchange` with deadline 900 s, startup 30 s, `on_ready` records cold start; on return or error close the wake with `outcome` (`slept`, `crashed` for a negative exit status from a chosen point, `stopped` after `stop`, `locked`, `orphaned`, `failed`), `exit_status`, `signal`, `cold_start_ms`, `wall_ms`, the report; then set `lab._active` complete and `held()` to None. `state()` gives `{"actor", "state": "asleep" | "awake" | "crashed" | "damaged", "held", "files": [{"name", "bytes", "sha256", "damaged"}], "mailbox": [...], "pending", "timers": [... with "status" "waiting" | "due" | "delivered" and "late_s"], "turns", "wakes", "totals": {"wakes", "awake_s", "asleep_s", "cpu_s", "calls_sent", "calls_replayed", "prompt_tokens", "output_tokens"}}`; a wake with no end and no live process is shown `ended_with_lab`.

- [ ] **Step 1: Failing tests** (real child, loopback fake; the fake counts chats):
  - `test_a_chosen_crash_kills_the_process_and_the_next_wake_carries_on` (each point): first wake `outcome == "crashed"`, `signal == 9`; `held()` is None; second wake handles the message; chats equal the uncrashed count; one board line.
  - `test_stop_the_process_now_during_a_model_call_resends_that_call` (review focus 1): the fake blocks on call 2 until `stop`; outcome `stopped`, signal 15 or 9; next wake: call 2 counted `sent`, calls 1 counted `replayed`.
  - `test_a_message_left_during_a_wake_waits_for_the_next` (review focus 2): send a message while the fake blocks on the last call of the last pending turn, after the child has read the mailbox; after the wake it is in `pending`; the next wake handles it once.
  - `test_timers_survive_a_new_host_and_fire_nothing`: set a timer in wake 1; a new `ActorHost` on the same folder with `now` 3 minutes on lists it `due`; no chat is sent until `deliver`.
  - `test_a_wake_left_by_a_stopped_lab_and_an_orphan_lock` (review focus 3): write an open wake to `wakes.json` → `ended_with_lab`; hold the `.lock` with `flock` in the test → `wake` gives outcome `locked` and no chat.
  - `test_asleep_holds_nothing`: after a wake, `held()` is None, `lab._active["state"] == "complete"`, and the recorded pid was collected (`child.returncode` set through `on_exit`); then edit `memory.json` on disk and assert the next wake's first request holds the edit.
  - `test_nothing_is_sent_by_create_send_without_wake_or_reading`: fake records zero requests of any kind.
- [ ] **Step 2: Run** `uv run --offline pytest tests/test_agents_actor_process.py -q` → fail. **Step 3: Implement. Step 4: Run** the same plus `tests/test_agents_durable.py tests/test_agents.py` → pass. **Step 5: Commit.**

### Task 2.4: routes, deletion, reset text, and the web test fixture

**Files:**
- Create: `server/modellab/agents/actor_routes.py`; `server/tests/test_deletion_agent_actor.py`; `web/src/features/agents/actorFixture.json`
- Modify: `server/modellab/app.py` (include `actor_routes.router` next to `agents_routes.router`); `server/modellab/deletion_kinds.py` (kind `agent-actor`); `server/modellab/reset_data.py` (the `"agents"` description adds "named agents' state folders"); `server/modellab/courses/checks_assistant.py` only if it would count a `kind: "actor"` run
- Test: `server/tests/test_agents_actor_process.py`, `server/tests/test_deletion_agent_runs.py` (unchanged, must pass)

**Interfaces:**
- Produces routes (all under `/api/agents/actors`): `GET ""` → `{"actors": [...], "limits": {...}, "crash_points": [...], "example": actor_example.json}`; `POST ""` `{name, model, digest}` → 201 state; `GET "/{name}"` → `state()`; `GET "/{name}/files/{file}"` (file in `FILES` or `mailbox-NNNNNN`) → bytes as `text/plain; charset=utf-8`; `POST "/{name}/messages"` `{text, wake, crash_at}` → 201 (no wake) or 202; `POST "/{name}/deliver"` `{crash_at}` → 202; `POST "/{name}/wake"` `{crash_at}` → 202; `DELETE "/{name}/process"` → 200; `POST "/{name}/discard"` → 200; `GET "/{name}/check"` → `check_example`. Pydantic models `extra="forbid"`. Deletion `GET/POST /api/deletions/agent-actor/{name}` lists the folder and every turn run named in `turns.json`, blocked while that actor is awake.
- [ ] **Step 1: Failing tests**: each route's reply shape and status; `GET /api/agents` still lists turn runs, and `test_courses_agents.py` passes with an actor turn saved (review focus 4); a damaged `memory.json` shows `damaged: true` in `files` and the actor can still be deleted (review focus 5); the deletion preview lists `agents/actors/<name>` and each `agents/runs/<id>`; a test writes `actorFixture.json` from a real `ActorHost` run against the fake when `MODELLAB_WRITE_ACTOR_FIXTURE=1` and otherwise checks the saved fixture has the same keys as the current `state()` reply.
- [ ] **Step 2: Run** `uv run --offline pytest tests/test_agents_actor_process.py tests/test_deletion_agent_actor.py tests/test_deletion_agent_runs.py tests/test_courses_agents.py tests/test_reset_data.py -q` → fail. **Step 3: Implement; generate the fixture once.** **Step 4: Run** → pass. **Step 5: Commit.**

**Phase 2 acceptance:** all phase 1 and 2 tests pass on the Mac; a reviewer runs `tests/test_agents_actor_process.py` under Linux (`scripts/server-tests-py313.sh` or a Linux container if available, otherwise GitHub's run after merge); `relock.py --check` unchanged.

---

## Phase 3: the tab

Needs phase 2 merged (route shapes and `actorFixture.json`). One builder, one reviewer. Can start the static parts (sections 1 and 8) as soon as task 2.4's Interfaces are fixed.

### Task 3.1: data and state components

**Files:**
- Create: `web/src/features/agents/actorApi.ts`, `ActorState.tsx`, `ActorWakes.tsx`, `ActorState.test.tsx`, `ActorWakes.test.tsx`
- Modify: `web/src/features/agents/agents.css` (rules prefixed `ag-actor-`, tokens only)

**Interfaces:**
- Produces: `useActors()`, `useActor(name)` (polls every 1 s while `state === "awake"`, otherwise not), `createActor`, `sendMessage`, `deliverTimers`, `wakeActor`, `stopProcess`, `discardTurn`, `actorFile(name, file)`; types `ActorSummary`, `ActorView`, `Wake`, `TurnEntry` matching task 2.4. `<ActorState view>`: the process line ("Held by a process: none" or "Process N, awake for X s"), the file table (name, bytes, short SHA-256, Show content), the sentence "The lab's server keeps nothing of this agent between wakes; the next wake reads these files." `<ActorWakes view>`: one row per wake (outcome, how it ended, cold start, time to wake, wall, processor, peak memory, calls sent and replayed, tokens), totals, the asleep and awake bar with a table twin, and the GB-s line "Duration as a Durable Object would count it: 0.125 GB × N s = M GB-s (worked out from the 128 MB Cloudflare's pricing page states; not a bill)".
- [ ] **Step 1: Failing tests** against `actorFixture.json`: every figure is labelled measured, worked out, reported by Ollama or unavailable; a crashed wake shows "not known: the process was killed before it could report" for processor time and memory; asleep seconds equal the gaps between wakes; GB-s equals `0.125 × awake_s` to 3 decimals; loading, empty and error states.
- [ ] **Step 2:** `cd web && pnpm vitest run src/features/agents/ActorState.test.tsx src/features/agents/ActorWakes.test.tsx` → fail. **Step 3: Implement. Step 4:** run again and `pnpm typecheck` → pass. **Step 5: Commit.**

### Task 3.2: the tab, the comparison table and the glossary

**Files:**
- Create: `web/src/features/agents/ActorTab.tsx`, `ActorElsewhere.tsx`, `actorSources.ts`, `ActorTab.test.tsx`, `e2e/agents-actor.spec.ts`
- Modify: `web/src/features/agents/AgentsLab.tsx` (link "An agent that sleeps" to `/agents/actor` after Browser agent; `pathname.startsWith("/agents/actor")` branch; add it to the "shown once" condition); the router file that lists `/agents/*` routes if it enumerates them (`grep -rn '"/agents/browser"' web/src`); `docs/glossary.md` (Actor, Wake, Mailbox, Timer (in an agent), Cold start, Hibernation, Processor time, Wall time, GB-second; link Durable execution and Idempotency key if present)
- Test: `web/src/features/agents/AgentsLab.test.tsx` (unchanged tabs still render)

**Interfaces:**
- Consumes: task 3.1, `ConnectPanel`, `ContextInspector`, `Trajectory`, `CodeExcerpt` (`actor_turn_effect`, `actor_wake`).
- Produces: `actorSources.ts` exports `SOURCES: {id, label, href, read: "26 December 2026", quote: string, verified: boolean}[]` with the spec's quotations, `verified: false` until phase 4; `ActorElsewhere` shows an unverified quote with "(quotation to be checked against the page)" and never shows it as fact.
- Page sections exactly as the spec's "What the person sees" 1 to 8. Buttons: **Create**, **Leave it in the mailbox**, **Send and wake**, **Deliver due timers**, **Wake to carry on**, **Stop the process now**, **Discard the unfinished turn**; the Send and wake, Deliver and Wake buttons are disabled with a reason until Connect has a model; the timer line "Timers do not wake the agent by themselves here: the lab contacts Ollama only when you press a button. On Cloudflare the platform wakes the object at the alarm time."
- [ ] **Step 1: Failing tests**: opening the tab makes no POST; creating posts once to `/api/agents/actors`; Leave it in the mailbox posts `wake: false`; the crash choice is sent; a crashed actor shows its signal and Wake to carry on; every control reachable by Tab in order; no other tab lists `kind: "actor"` runs (review focus 4). E2E: seeded actor via `page.route` from `actorFixture.json` (model on `e2e/agents-fixture.ts`), desktop and 390 px, both themes, `document.scrollingElement.scrollWidth <= 390`, zero non-GET requests on opening.
- [ ] **Step 2:** `pnpm vitest run src/features/agents/` and `MODELLAB_E2E_PORT=<given> pnpm --dir e2e exec playwright test agents-actor.spec.ts --trace off` → fail. **Step 3: Implement.** **Step 4:** both pass, `pnpm typecheck`, `pnpm build`, `cd server && uv run --offline pytest tests/test_docs.py -q`. **Step 5: Commit.**

**Phase 3 acceptance:** a reviewer walks the worked example on the fixture by keyboard at 390 px in both themes; no page scroll; every figure has its label.

---

## Phase 4: real runs on the Mac, evidence, guide and the sourced comparison

Needs phase 3. One builder on the owner's Mac (Ollama with `qwen3:0.6b` and `qwen3:1.7b`), one reviewer. Use a lab started by the builder on a spare port with its own data folder, never 8321 or 8399 and never the owner's `data/`.

### Task 4.1: confirm every quotation

**Files:** Modify `web/src/features/agents/actorSources.ts`, the spec's quotation lines only if a page's words differ.
- [ ] Re-read each URL in `actorSources.ts` (fetch only those pages, send nothing about the owner or the project); replace each quote with the page's exact words or drop it; set `verified: true` and `read` to the date read. Confirm or drop: the 128 MB figure (the GB-s line depends on it: if it is gone, remove the GB-s line and its test), "Pending I/O operations keep an object in memory", the lifecycle timings, Agents SDK schedules, Temporal timers.
- [ ] `pnpm vitest run src/features/agents/` → pass. Commit.

### Task 4.2: real runs and the evidence file

**Files:** Create `web/src/features/agents/actorEvidence.json`; modify `ActorTab.tsx` to show "Recorded on the Mac" from it when no actor exists; test `ActorTab.test.tsx`.
- [ ] With `MODELLAB_OLLAMA_LOCAL_ONLY=1`, run the worked example on `qwen3:1.7b`: wake 1, wait for the timer, deliver with **Crash at: after the line is written**, wake to carry on, check. Repeat once on `qwen3:0.6b`. Once each, crash at `call:1` and use Stop the process now during a call. Restart that lab with a timer waiting and confirm it is listed due and nothing is sent.
- [ ] Measure whether Ollama keeps generating after a kill: `curl -s http://127.0.0.1:11434/api/ps` immediately after Stop the process now, and the next call's `load_duration`; write what was seen into the evidence's `about`.
- [ ] Export the actor's `state()` replies and its turn records into `actorEvidence.json` with `about`: date, models and digests, Ollama version, machine, and "real runs".
- [ ] Test that the evidence's figures render with their labels and its check result shows. `pnpm vitest run src/features/agents/` → pass. Commit.

### Task 4.3: guide, glossary, current state, README, Map card

**Files:**
- Create: `docs/concepts/agents-that-sleep.md` (who it is for; the example with the recorded numbers; what asleep holds; the crash and what may be claimed; the measures; the billing difference with the quotations; what a real platform adds; how to repeat it)
- Modify: the guides catalogue and the `CONCEPTS` list in `server/tests/test_docs.py`; `docs/glossary.md` (any term the guide adds); `docs/CURRENT-STATE.md`; `README.md` (one line under the Agents lab); `web/src/features/map/patterns.ts` (card `stateful-agent`, "Agent that sleeps", fields as `durable-execution`, `where` `/agents/actor`, `outside` the Agents overview quotation, and the `durable-execution` card's `scale` gains "Timers and a real crash: An agent that sleeps"); `docs/concepts/agentic-workflows.md` durable section (one link); `server/modellab/agents/durable.py` docstring line "timers that survive a restart" left as is (still true of that workflow)
- Test: `server/tests/test_docs.py`, `web/src/features/map/*.test.tsx`
- [ ] Write, then run `cd server && uv run --offline pytest tests/test_docs.py -q` and `cd web && pnpm vitest run src/features/map src/features/agents && pnpm typecheck && pnpm build` → pass. `python scripts/relock.py --check` → unchanged. Commit.

**Phase 4 acceptance (lab-sf8):** a reviewer follows the guide on the recorded actor, recomputes cold start, awake and asleep, processor share and GB-s from `actorEvidence.json`, checks every quotation against its page, and lists what a first-time reader would not understand. The coordinator records the real runs and the review in the ledger and runs the full gates.

---

## Dependencies and parallel work

1 → 2 → 3 → 4. Task 2.1 can be built alongside phase 1 (it touches only `child_exchange.py`). Phase 3's sections 1 and 8 (`ActorElsewhere.tsx`, `actorSources.ts`) can be built alongside phase 2 once task 2.4's route shapes are agreed. `lab-lsz.7` touches `AgentsLab.tsx`, `app.py`, `docs/glossary.md` and `patterns.ts`; whichever merges second resolves those few lines by hand.
