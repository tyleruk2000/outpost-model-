# Agents lab: an agent that sleeps (one stateful agent as an actor)

Design for ticket `lab-lsz.6` (epic `lab-lsz`). Written 26 December 2026 by a design agent
with the owner away; the owner has authorised it to be built to completion. Where the
brainstorming skill would ask him a question, the call is made, marked **(call)**, and
listed under "Decisions for the owner" with the options and the reason. Every statement
about the lab is read from the code on `main` at `23cba846`. Provider claims were read
from public documentation on 26 December 2026 through a fetch tool that returns a
summary with quotations; the Orleans page came back as the page's own text, the others
as quotations picked out by the tool. Each is marked **(quoted by the fetch tool,
confirm verbatim)** and phase 4 of the plan re-reads every one before it reaches a page.
Phase 4 (26 December 2026) fetched each page in `actorSources.ts` as served and found every
quotation shown on the page character for character; where this design quotes part of a
sentence, the page quotes the whole sentence. The lifecycle, alarms and Agents SDK
scheduling pages were not among those fetched, so their quotations below stay unconfirmed
and are not shown on the page.

## Intent

The owner's words (26 December 2026): "A stateful-agent lesson in the Agents lab: one
agent as an actor with durable state, sleep and wake, and resumption after a crash,
measured." He hopes to work at Cloudflare, whose agents platform gives each agent its own
small stateful object. He wants to understand and explain that shape from having built
and measured it, and the lesson stays general: the same shape is the actor model,
Orleans' virtual actors and Temporal's durable execution.

**Who uses this outside the lab.** A developer building an assistant that lives longer
than one request: a garden helper that remembers what was planted and reminds people to
water it, a support agent that follows one customer's case for a week, a coding agent
that waits hours for a review. Each instance needs a name it can be found by, its own
stored state, a rule that it handles one thing at a time, a way to wait without costing
anything, a way to wake on a message or a timer it set itself, and a way to carry on
after the machine running it dies without sending the same email twice. The questions
they face are the lesson's: what must be on disk, what a wake costs, what "asleep"
actually holds, which steps can be replayed and which must be keyed, and what they pay
for while the agent waits on a model.

**The real problem this solves in the lab.** The lab's agents today live for one run.
The durable steps workflow (`durable.py`) shows a journal and a resume, but inside the
lab's own process, with no identity, no state between runs, no timers and no sleep; its
own docstring lists "timers that survive a restart" as something a real engine adds and
it does not. This lesson builds those.

## What exists today (read in the code)

| Part | Where | What this lesson takes from it |
| --- | --- | --- |
| Run, model call, tool check | `server/modellab/agents/runner.py` | `Run` (record, `call` with per-role budget, exact bytes saved, Ollama's counts and durations); `native_calls`; the strict host check style. |
| Garden tools | `agents/tools.py`, `fixtures/notes.json` | `lookup_note` and `calculate` as plain functions; the verdict names (`ran`, `unknown_tool`, `bad_arguments`, `refused`, `tool_error`); arguments are text only and checked strictly. |
| Durable journal | `agents/durable.py` | `_sha`, `_sealed`, the whole-file replacement write (`target.write(..., durable=True, strict=True)`), inputs SHA-256 checked before a replay, the effect protocol (key recorded, write checks the key, journal marks done). Its `Journal` is fixed to three named steps and 8 entries, so it is not reused as a class. |
| Resume and left running | `agents/service.py` `resume`, `_left_running` | One run at a time under `AgentsLab._lock` and `_active`; a run saved as `running` that no thread owns is shown as left running. |
| Saved runs | `agents/store.py` | `agents/runs/<id>/record.json` and `calls/NNN-request.json`, `NNN-response.json`; `store.folder` under `agents/`; `total_bytes` already counts everything under `agents/`. |
| Ollama client | `agents/ollama_tools.py`, `knowledge/ollama_transport.py` | `AgentOllama.chat`; `MODELLAB_OLLAMA_URL` (numeric loopback, any port) and `MODELLAB_OLLAMA_LOCAL_ONLY=1` read from the environment at call time, so a child process can be given both. |
| Child process helper | `server/modellab/child_exchange.py` (not source-locked; used by `inspect/model_debugger_process.py`, `model_projections_process.py`) | `exchange`: one bounded request in, one bounded reply out, a `ready` handshake with its own startup deadline, `check_stop` polled every 50 ms, and on every path the whole process group is signalled (SIGTERM, then SIGKILL after 0.25 s) and collected. It does not tell the caller the exit status or signal (`errors(EXIT)` only). |
| Context inspector, trajectory | `web/src/features/agents/ContextInspector.tsx`, `Trajectory.tsx`, route `GET /api/agents/runs/{id}/calls/{n}/context` | Work for any saved run with calls. |
| Workflows tab, durable evidence | `WorkflowsTab.tsx`, `durableEvidence.json` | `durableEvidence.json` was made by the server's own code against the tests' **scripted fake Ollama** on 6 December 2026 (its `about` says "not a real model's output"); it is not a record of real runs. This lesson's evidence file is from real runs (phase 4), and its test fixture separately from the fake. |
| Deletion, reset, storage | `deletion_kinds.py` (`agent-run` kind), `reset_data.py` (`agents-` thread prefix makes reset refuse while busy), `storage_routes.py` | A new kind for an actor; the thread is named `agents-actor` so reset refuses while a wake runs. |
| Map card | `web/src/features/map/patterns.ts`, `durable-execution` | Its `scale` says "no timers"; a new card for this lesson. |
| Fakes | `server/tests/fakes/ollama.py`, `test_agents.py` `FakeOllama`, `reply` | In-process through `httpx.MockTransport`; a child process cannot use it, so the process tests need the same fake behind a loopback HTTP server. |

No file in `server/modellab/agents/` or `child_exchange.py` is named in any
`runtime/*/source-hashes.json` (checked 26 December 2026). The four sandboxed supervisors
are not touched or copied.

## Goals

1. One named agent (an *actor*) whose whole state is a folder of small files the person
   can read: identity, conversation, a key-value memory, timers, a mailbox and a
   noticeboard it writes to.
2. Asleep means no process holds it and the lab's server keeps nothing of it; the page
   shows the process (or its absence) and the files.
3. It wakes on a message the person sends or on a timer it set itself; timers survive a
   lab restart; it handles its mailbox strictly one message at a time, then sleeps.
4. A turn interrupted by a **real process death** carries on at the next wake without
   sending a finished model call again and without repeating a side effect.
5. Measured per wake and in total: start-up and time to wake, state size, time awake
   against asleep, processor time against wall time, peak memory, model calls sent
   against replayed, Ollama's counts and durations.
6. One garden example end to end with a code check, and a real-world section mapping it
   onto Durable Objects and the Agents SDK, the actor model and Orleans, and Temporal.

## Non-goals

Anything deployed to Cloudflare; WebSockets or live connections; several actors talking
to each other; the 25 December draft's memory arms, guardrails and cost phases; MCP
(`lab-lsz.7`); retries with back-off; code versioning; a scheduler that runs without the
person; money figures.

## Anti-goals (failure even if it works)

- The page says an asleep agent is "in memory somewhere" or a wake is free, or implies
  the lab's timings are Cloudflare's.
- A timer contacts Ollama without the person pressing a button.
- A crash shown is a simulation dressed as a real one, or a real one is called a
  simulation.
- Cloudflare's billing is described wrongly (see "A correction to the brief").
- A resumed turn writes the noticeboard line twice, or a replayed call is counted as sent.

## A correction to the brief

The brief says Cloudflare's agents are "billed for processor time rather than wall time".
Cloudflare's documentation, read 26 December 2026 **(quoted by the fetch tool, confirm
verbatim)**, says the opposite for Durable Objects and the stated thing for Workers:

- Durable Objects pricing (<https://developers.cloudflare.com/durable-objects/platform/pricing/>):
  "Durable Objects are billed for compute duration (wall-clock time)"; "Duration billing
  charges for the 128 MB of memory your Durable Object is allocated, regardless of actual
  usage"; "Durable Objects that are idle and eligible for hibernation are not billed for
  duration"; "Pending I/O operations keep an object in memory for up to 15 minutes each.
  The object incurs duration charges during that time."
- Workers limits (<https://developers.cloudflare.com/workers/platform/limits/>): "CPU time
  measures how long the CPU spends executing your Worker code." "Waiting on network
  requests (such as fetch() calls, KV reads, or database queries) does not count toward
  CPU time."
- The Agents overview (<https://developers.cloudflare.com/agents/>): "Each agent is a
  Durable Object".

So the lesson's processor-against-wall measurement teaches exactly the difference: an
agent waiting on a model uses little processor time, which a processor-time model would
barely charge, but a Durable Object waiting on that same model call is in memory and,
by the page quoted, billed for duration. Whether the Agents SDK changes this for model
calls is **(not verified)**; the page says only what the quotations say.

## Approaches considered for the crash

1. **The wake runs in a child process; the crash is a real death (chosen) (call).** The
   lab's server starts one child per wake through `child_exchange.exchange`
   (`python -B -P -m modellab.agents.actor_worker`, the lab's minimal environment plus the
   two Ollama variables). The child reads the actor's folder, handles its mailbox, writes
   everything to disk, and exits: that exit is "going to sleep". A crash at a chosen point
   is the child sending itself SIGKILL (`os.kill(os.getpid(), signal.SIGKILL)`), so no
   Python cleanup, `finally` or flush runs; **Stop the process now** is the parent raising
   from `check_stop`, which makes `exchange` signal the group with SIGTERM then SIGKILL.
   Both are deaths of a real operating-system process, testable on Linux and the Mac
   because they need only `os.kill` and the helper already used by two callers. It needs
   no locked file. It also makes "asleep" literal: there is no process.
2. **In process, as `durable.py` does.** Simpler, but "asleep" would be a thread that
   ended and objects dropped inside the same server, and the crash an exception. The page
   could not say a process died.
3. **Kill the lab itself.** Most like a machine dying, but it would stop every other lab
   screen, cannot run under the end-to-end harness's rules, and the owner's lab on 8321
   must never be touched.

What the page may claim with approach 1: "The wake ran in its own process (process id
N). Crash at the chosen point: that process sent itself SIGKILL, the operating system
ended it at once, and nothing it held in memory was saved. The next wake is a new process
that read only the files." It may not claim the lab survived a machine failure, a power
cut or a disk losing writes: the lab's own server kept running, and the files were
written with `durable=True` (flushed and synced by `safefs`), which the lab does not test
against power loss.

## Words used

- **Actor**: one named agent with its own state and a mailbox, handling one message at a
  time. The page's plain name: "an agent that sleeps".
- **Wake**: one child process's life: read the folder, handle the mailbox, exit.
- **Turn**: handling one message: the model calls and tool steps until a reply.
- **Mailbox**: messages waiting for the actor, kept as files, handled in order.
- **Timer**: a time the actor asked to be woken, with a note; *due* once that time has
  passed; *delivered* when the person delivers it.
- **Journal**, **replayed**, **idempotency key**: as on the durable steps workflow.
- **Cold start**: the time to start a new process and import the lab's code, before any
  state is read.

## What the person sees

A new tab after Browser agent: **An agent that sleeps** (`/agents/actor`) **(call)**.
`AgentsLab.tsx` gains one link and one branch; everything else is in new files.

**1. What this is for** (text and one diagram before any term). A garden helper you
message on Monday and that reminds you on Tuesday is not one long run: most of the time
it is waiting. Platforms that run millions of such agents keep each one as a small named
object: its state on disk, nothing in memory while it waits, woken by a message or its
own timer. Diagram (SVG, text alternative, table twin), labelled illustration: the
actor's folder → a wake (new process reads the folder) → turns, one message at a time →
writes back → process exits (asleep) → a timer due or a message → the next wake.

**2. Create an actor.** A name (default `greenhouse-keeper`; lower-case letters, digits
and hyphens, 2 to 32 characters), the model from the Connect panel, **Create**. It makes
the folder and `actor.json`; nothing is sent to Ollama. Up to 8 actors **(call)**; a list
shows each with its state: asleep, awake (process N), crashed mid-turn, timer due.

**3. The state folder** (always visible for the selected actor). Every file with its size
in bytes, its SHA-256 (short) and its content, read on request from disk: `actor.json`,
`conversation.json`, `memory.json`, `timers.json`, `deliveries.json`, `mailbox/`,
`board.txt`, `turns.json`, `wakes.json`, and the open turn's `journal.json` if one is
unfinished. Above it: **Held by a process: none** (asleep) or **Process N, awake for
3.2 s** (live). Below it: "The lab's server keeps nothing of this agent between wakes;
the next wake reads these files." (tested, see "How it is tested").

**4. Send a message.** A text field (at most 500 characters), a **Crash at** choice
(none; after model call 1; after model call 2; after the noticeboard key is recorded,
before the line is written; after the line is written, before the journal records it)
**(call)**, and two buttons: **Leave it in the mailbox** (writes a mailbox file only;
nothing is sent) and **Send and wake** (writes it, then starts a wake, which contacts
Ollama). While awake: the live mailbox, the turn in progress (its journal entries as
they are written), **Stop the process now**, and the existing **Context** and
**Trajectory** views for each model call.

**5. Timers.** The actor's timers from `timers.json`: note, set at, due at, and state
(waiting; due for N min; delivered at T, N min after it was due). **Deliver due timers**
puts one mailbox message per due timer, oldest first, and wakes the actor. A line says
which: "Timers do not wake the agent by themselves here: the lab contacts Ollama only
when you press a button. On Cloudflare the platform wakes the object at the alarm time."
After a lab restart the same timers are listed, unchanged, as due or waiting.

**6. After a crash.** The actor shows **Crashed mid-turn**: the wake's process id, how it
ended ("ended by signal 9 (SIGKILL) at the point you chose" or "ended by signal 15 when
you pressed Stop"), the unfinished turn's journal, and the message still in the mailbox.
**Wake to carry on** starts a new process; that turn's attempt 2 shows each step as
**replayed** (from the journal) or **ran**, and the noticeboard line with its key, once.

**7. Measured.** Per wake and totals (see the next section), then **The same shape
elsewhere** (step 8).

**8. The same shape elsewhere.** A table, one row per idea (identity, own storage, one
message at a time, asleep, wake on message, wake on timer, crash and carry on, billing),
with columns: this lab (what the code does), Durable Objects and the Agents SDK, actors
and Orleans, Temporal. Each provider cell is a dated quotation with its link, or **not
stated in the pages read**. Then "What a real platform adds that this does not":
placement near the caller and moving between machines, storage replicated beyond one
disk, alarms retried with back-off ("Retries are performed using exponential backoff
starting at a 2 second delay", Durable Objects alarms page, quoted by the fetch tool),
at-least-once alarm delivery while nobody watches, live connections that survive
hibernation, many objects calling each other, and versioning of the code while instances
are asleep.

## One worked example, end to end

Actor `greenhouse-keeper`, model `qwen3:1.7b` (the 0.6b may well fail; shown as it
happens). Tools offered: `lookup_note` and `calculate` (the existing functions),
`remember(key, text)`, `set_timer(minutes, note)` with `minutes` one of `1`, `2`, `5`,
`15`, `60`, and `post_to_board(text)`. Code check on the outcome (`fixtures/actor_example.json`):
after wake 2, `board.txt` holds exactly one line written in wake 2, containing `24` and
`greenhouse a` (case ignored); `memory.json` has an entry whose text contains `tomato`;
exactly one timer was set in wake 1 and it is delivered once.

| Stage | Source | Operation and why | Output | Next consumer |
| --- | --- | --- | --- | --- |
| Create | Person types the name | Server makes `agents/actors/greenhouse-keeper/` and `actor.json` (name, model, digest, created) | A folder of about 300 bytes (illustration) | Mailbox |
| Message 1 | "Greenhouse A's tomatoes were just planted. Use remember to keep that. Then use set_timer for 2 minutes with a note saying what to do: look up greenhouse A and water-per-plant, work out the litres with calculate, and post them on the noticeboard." (until lab-05p: "Greenhouse A's tomatoes were just planted. Remember that, and remind me in 2 minutes to water them.") | Send and wake: mailbox file `000001.json`, then a child process | Wake 1 starts; cold start measured | Wake 1 |
| Wake 1, turn 1 | Folder | Child reads files, builds call 1: system text with the memory (empty), the last 6 conversation messages (none), the message, the tools; time to wake measured | `remember("greenhouse-a", "tomatoes planted 26 December")` and `set_timer("2", "water the tomatoes in greenhouse A")` (illustration: the model chooses) | Host checks, effects |
| Effects | The two tool requests | Strict check; each effect journalled with key `greenhouse-keeper/1/t1` and `/t2`, applied, marked done | `memory.json` 1 entry; `timers.json` 1 timer due 2 min later | Call 2 |
| Call 2, reply | Whole conversation | Model writes a reply; turn ends; conversation appended; `turns.json` marks message 1 handled | Reply text | Sleep |
| Sleep | Empty mailbox | Child writes its report and exits | No process; `wakes.json` gains wake 1's measurements | Timer |
| Timer due | Clock passes due time | Nothing happens by itself; page shows "due for N s" | | Person |
| Deliver | Person presses Deliver due timers | Mailbox file `000002.json` of kind `timer`; `deliveries.json`; wake 2 with **Crash at: after the line is written** | Wake 2 starts | Turn 2 |
| Turn 2 | Folder, timer message | Calls and tools: `lookup_note("greenhouse-a")` → "Greenhouse A has 48 tomato plants."; `lookup_note("water-per-plant")` → "Each plant needs 0.5 litres of water a day."; `calculate("48 * 0.5")` → 24; `post_to_board("Water greenhouse A's 48 tomato plants: 24 litres today.")` (fixture values; the model's words are illustration) | Key recorded, line written with `[key greenhouse-keeper/2/t4]`, then SIGKILL | Crash |
| Crash | Chosen point | Process ends at once; the journal has no "done" for the board step | Actor shows Crashed mid-turn; message 2 still unhandled | Person |
| Wake 3 | Person presses Wake to carry on | New process; turn 2 attempt 2 replays each journalled call and tool result; board step finds its key in `board.txt` and writes nothing; remaining call sent | One board line; calls replayed 4, sent 1 (illustration of counts) | Code check |
| Check | Files | `actor_example.json` rule run on the folder | Passed or failed with the reason | Measured table |

Nothing in this table is a measured value; it is the path the code takes, with the
fixture's notes. Phase 4 records one real run of it.

## One tool per reply (lab-05p, owner's decision, 26 December 2026)

**Why.** In phase 4 and in nine later wordings of the example, `qwen3:1.7b` asked for every
tool in one reply, so `calculate` was asked for before the model had seen what
`lookup_note` returned: it wrote placeholder names or made-up numbers into the
expression. The owner decided that each tool result must reach the model before its next
call. This changes the actor lesson's loop only (`actor_turn._loop`). The tool-calls
lesson, the team, the workflows, the browser agent and the MCP lesson run
`runner.tool_loop`, `mcp_runs` and their own loops, which this does not touch; the actor
loop shares only `runner.native_calls` (reading `tool_calls`) and `Run.call`, both
unchanged. Their behaviour and their recorded evidence stay as they are.

**The rule.** A reply with one tool request is handled as before. A reply with several:

1. The **first** request, in the order the reply lists them, is checked and run (or
   refused) exactly as a lone request is, as tool step `t<k>`, journalled and keyed as
   before. Only run steps take a `t` number, so effect keys keep their shape.
2. Every **other** request is not checked and not run. Each still gets its own tool
   message in the next request, in order, so the model's reply (kept whole, every
   `tool_calls` entry as it wrote them) is followed by one result per request: the first's
   real result, then for each of the others `{"ok": false, "error": "Not run: only one
   tool runs per reply. ..."}` naming how many it asked for and the first one, saying
   whether it ran or was refused (reviewer's fix, lab-05p), and telling
   it to ask again in its next reply, now that it has seen that result. Nothing is dropped
   silently.
3. **The journal** records the split on the call's own entry (`c<k>`), which is written
   with the reply before any tool runs: `requests` (how many the reply asked for) and
   `not_run` (each one not run: its place in the reply, its tool name and arguments).
   The not-run results are a fixed function of the reply, so a replayed call rebuilds
   them identically and they need no entries of their own; the journal still holds at
   most two entries per call.
4. **The turn's record** gains one tool step per request not run, verdict `not_run`,
   step `c<k>.r<i>` (request *i* of call *k*), so the trajectory shows it in place; it is
   not counted as refused, and `totals.not_run` counts them.
5. **The step limit.** The budget still counts model calls per turn, replayed or sent.
   With one tool a reply, a turn using *n* tools needs at least *n* + 1 calls: the
   example's timer turn needs 5 (two look-ups, the sum, the post, the reply), where one
   reply could ask for all of them before. **(call)** `BUDGET` is raised from 6 to 8 so
   that turn keeps three calls to spare. At most 8 calls and 8 tool steps make 16
   journal entries, inside the limit of 40.
6. **Crash, restart and timers.** Nothing new: a SIGKILL after call *k* is journalled and
   before its tool step finishes leaves `c<k>` with its split; attempt 2 replays `c<k>`,
   rebuilds the same not-run results, and runs (or, for an effect whose key is already
   in its file, skips) only the first request's step, as before. The crash points keep
   their meaning (`call:1`, `call:2`; the effect points apply to the first board post of
   the wake). `set_timer` is one tool among the others, so a timer is set only when it is
   the first request of a reply; timers, delivery and restart are unchanged.
7. **The hidden system text** gains one sentence, true of the code: "Only one tool runs
   per reply: ask for one, read its result, then ask for the next." The code check is
   unchanged. An open turn journalled before this change will not replay (its call
   inputs differ) and ends `journal_changed`, as any changed input does.
8. Each turn's record says which rule it ran under: `settings.tools_per_reply: 1`.

**The worked example's wording, changed once (allowed by the owner for this change).**
The message becomes the owner's proposed wording, which names the timer's note so the
timer turn asks for the look-ups, the sum and the board line; and the calculator's
example expression, offered to this lesson's model only, becomes `(3 + 4) * 2` instead
of the garden's own numbers `(48 + 36) * 0.5`, which the model copied. The tool-calls
lesson's calculator description is unchanged.

**Measured after the change (26 December 2026, five runs a model):** `qwen3:1.7b` passed
1 of 5 and `qwen3:0.6b` 0 of 5; what the runs show is in the guide
(`docs/concepts/agents-that-sleep.md`) and `actorEvidence.json`.

## What is measured and how it is labelled

| Shown | How | Label |
| --- | --- | --- |
| Cold start | Parent: `perf_counter` from just before `Popen` to the `ready` bytes (`on_ready`) | Measured |
| Time to wake | Child: from just after `ready` to the first request body built (files read, parsed, prompt assembled) | Measured |
| State size | Server: bytes of each file in the folder, and their sum, at each wake's start and end (child reports start; server reads end) | Measured |
| Awake and asleep | `wakes.json`: each wake's start and end (UTC, parent's clock); asleep is the gaps since creation | Worked out from measured times |
| Processor and wall time | Child: `time.process_time()` and `perf_counter()` at ready, after the first request, at the end; parent: wall time of the whole wake | Measured; the child's processor time does not include Ollama's work, which runs in Ollama's own process (said on screen) |
| Peak memory | Child: `resource.getrusage(RUSAGE_SELF).ru_maxrss`, read as kilobytes on Linux and bytes on macOS, shown in MiB | Measured |
| Killed wake | No report: processor time and memory "not known: the process was killed before it could report" | Unavailable |
| Calls sent and replayed | Journal entries per turn attempt | Measured (counted) |
| Tokens and durations | Ollama's `prompt_eval_count`, `eval_count`, `total_duration`, `load_duration`, `prompt_eval_duration`, `eval_duration` per call | Reported by Ollama |
| Duration as a Durable Object would count it | Awake seconds × 128 MB / 1 GB, as the pricing page's own examples work it out ("1,000,000 seconds * 128 MB / 1 GB = 128,000 GB-s.", so 0.128 GB, not 0.125; corrected in phase 4 after reading the page word for word on 26 December 2026), in GB-s, beside processor seconds | Worked out from a quoted figure; not a bill, no money; Python's start is not an isolate's **(call)** |
| Due-to-delivered lateness | `deliveries.json` time minus due time | Measured |
| The diagrams and the provider rows | Authored and quoted | Illustration; quotation with date |

## How it fits the architecture

### Server (all new files unless named)

- `agents/actor_state.py`: the folder `agents/actors/<name>/` through `store.folder`;
  name rule `^[a-z][a-z0-9-]{1,31}$`; read and write each file with bounds (conversation
  64 KiB, memory 32 entries of at most 200 characters with keys `^[a-z0-9-]{1,40}$`,
  timers 16, mailbox 32 waiting, board 16 KiB); `sizes()`; `pending()` (mailbox files
  with no handled entry in `turns.json`, in order); `due(now)`. **One writer per file
  (call)**: the server writes `actor.json`, `mailbox/NNNNNN.json`, `deliveries.json`,
  `wakes.json`; the child writes `conversation.json`, `memory.json`, `timers.json`,
  `board.txt`, `turns.json` and the turn runs. Every write replaces the whole file.
- `agents/actor_journal.py`: a turn's journal in the turn run's folder (`journal.json`),
  reusing `durable._sha` and `durable._sealed`; entries `call` (step `c1`…, inputs
  SHA-256, the reply message, usage) and `tool` (step `t1`…, inputs SHA-256, verdict,
  content, and for an effect its key and `intent` or `done`); at most 40 entries, 128 KiB.
- `agents/actor_turn.py`: the turn: system text (garden helper, today's date, the memory
  entries), last 6 conversation messages **(call)**, the message; the tool loop through
  `Run.call` with every call and tool step journalled and replayed on attempt 2 or later;
  host checks for the five tools in the `tools.run_tool` style; effects with key
  `<actor>/<turn>/<step>` checked in the target file; crash points; `handle_wake(request,
  client) -> report` that drains up to 4 messages **(call)**. Each turn is an agents run
  (`kind: "actor"`, `pattern: "actor_turn"`) in `agents/runs/<id>/`, so the trajectory,
  context inspector, raw bytes and run deletion work unchanged **(call)**.
- `agents/actor_worker.py`: the child's `main`: read one length-prefixed JSON request
  from standard input, write `ready`, take an exclusive `fcntl.flock` on the actor's
  `.lock` file (so an orphan from a killed lab and a new wake can never run together),
  check `os.getppid()` between steps and exit if the lab that started it has gone, run
  `handle_wake`, write one JSON report. A crash point calls `os.kill(os.getpid(), SIGKILL)`.
- `agents/actor_host.py`: `ActorHost(data_dir, lab: AgentsLab, now=...)`: create, list,
  read state, send, deliver, wake, stop; one wake at a time across the whole agents lab
  by taking `lab._lock` and setting `lab._active` (kind `actor`) as `resume` does, so the
  existing busy refusal and the run deletion lock apply; a thread named `agents-actor`
  that calls `child_exchange.exchange` with a 15-minute deadline **(call)**; wakes
  recorded in `wakes.json` with process id, outcome (`slept`, `crashed`, `stopped`,
  `failed`), exit status or signal, cold start, the child's report; after a wake, if the
  mailbox still has messages that arrived during it, nothing starts by itself (the page
  shows them waiting) **(call)**. `shutdown()` stops a running wake.
- `child_exchange.py` (shared, unlocked): an optional `on_exit(returncode)` called once
  the child is collected, so the host can say "signal 9". Existing callers unchanged.
- `agents/actor_routes.py`: its own `APIRouter(prefix="/api/agents/actors")`; registered
  in `app.py` beside `agents_routes.router`. Routes in the plan.
- `agents/fixtures/actor_example.json`: the example's message, timer note and check.
- Shared files touched: `app.py` (state, router, `stop_services`), `child_exchange.py`,
  `deletion_kinds.py` (kind `agent-actor`: the folder plus its turn runs), `reset_data.py`
  (the agents description names actors), `docs/glossary.md`. `service.py` and
  `routes.py` are not edited, which keeps clear of `lab-lsz.7`.

### Web

`web/src/features/agents/`: `ActorTab.tsx` (steps 1 to 8), `ActorState.tsx` (the folder
and the process line), `ActorWakes.tsx` (wakes, turns and the measured tables),
`ActorElsewhere.tsx` (the comparison table, quotations in `actorSources.ts` with URL and
read date), `actorApi.ts` (queries and mutations), `actorEvidence.json` (phase 4) and a
test fixture `actorFixture.json` made by the server code against the fake (phase 2).
Reused: `ContextInspector`, `Trajectory`, `ConnectPanel`, `GlossaryTerm`, `StateViews`,
`TableScroll`, `CodeExcerpt` (new excerpts `actor_turn_effect`, `actor_wake`). Shared:
`AgentsLab.tsx` (one tab link, one branch), `agents.css` (a few `ag-actor-` rules with
tokens), `web/src/features/map/patterns.ts` (one card).

## States, keyboard, 390 px

Loading, empty ("No actors yet: create one"), error with retry for every query; Ollama
not answering, local-only not attested, model missing or changed (as `resume` refuses);
busy (another agents run going); wake failed to start; crashed mid-turn; journal damaged
(the turn cannot carry on: say so, offer **Discard the unfinished turn**, which marks its
message failed and keeps the files); a mailbox or memory full; an actor left awake by a
lab that stopped (a wake in `wakes.json` with no end and no process: shown as "ended when
the lab stopped", and its unfinished turn resumes on the next wake). Every control
reachable by keyboard in reading order, live regions for state changes, every table in
`TableScroll`, no page scroll at 390 px, both themes, colour and type tokens only,
reduced motion respected.

## Rules that bind it

- **Connecting out.** Creating, reading state, leaving a message and opening the tab send
  nothing. Ollama is contacted only by Send and wake, Deliver due timers, and Wake to
  carry on, each a button press; a lab start fires no timer.
- **Source locks.** None needed; `python scripts/relock.py --check` unchanged after every
  phase. The supervisors and `examples/` are untouched.
- **Fresh clone on Linux.** Process tests need only Python and `os.kill`; the real-Ollama
  test skips with a stated reason through `server/tests/prerequisites.py`.
- **Teaching text.** British spelling, sentence case, plain words; only measured or
  coded claims; new terms in `docs/glossary.md`; provider claims quoted with URL and date.
- **Ports.** End-to-end runs set `MODELLAB_E2E_PORT`, never 8321 or 8399.

## Risks

- **A killed child leaves Ollama working.** When the child dies mid-call, whether Ollama
  stops generating on the closed connection is **(not verified)**; phase 4 measures it
  (Ollama's `/api/ps` and the next call's load time) and the page says what was found.
- **Orphans.** If the lab itself is killed, the child (its own session) keeps running:
  the `getppid` check ends it at the next step, the `flock` stops a new wake overlapping
  it, and the page shows "waiting for the earlier process to finish" if the lock is held.
- **Small models.** `qwen3:0.6b` may not call `set_timer` or may send `minutes` outside
  the list; the strict check refuses it and the page shows it. The example names 1.7b.
- **Clock changes.** Due times use the wall clock (UTC); a clock moved back delays a
  timer; said in the guide.
- **Time to wake is mostly Python.** Cold start (interpreter and imports) will dwarf
  reading a few kilobytes; that is a finding to show, with the line that an isolate
  starts differently and the lab did not measure one.
- **Shared files with `lab-lsz.7`.** `AgentsLab.tsx`, `app.py`, `glossary.md` and
  `patterns.ts` will both change; each edit is a few lines and merges by hand.

## How it is tested and accepted

- **Server, in process** (`test_agents_actor.py`): state rules and bounds; one-writer
  rule; the turn with the scripted fake for the worked example; every crash point as an
  in-process stand-in (the turn code calls a `crash` function the test replaces) then
  attempt 2: no call sent twice (`len(fake.chats)`), one board line, one timer, journal
  inputs changed refuses replay; memory edited on disk between wakes is what the next
  wake's request holds (the "keeps nothing" claim).
- **Server, real process** (`test_agents_actor_process.py`): the fake behind a loopback
  `ThreadingHTTPServer`, the child started by the real `ActorHost`; SIGKILL at each
  point, then a new wake carries on; Stop the process now ends it with SIGTERM or
  SIGKILL and the outcome says which; timers persist across a new `ActorHost` on the
  same folder (a restart) and fire nothing; two messages during one wake are handled in
  order without overlap; the `flock` refuses a second wake; `child_exchange` callers
  pinned as `test_child_exchange_callers.py` does.
- **Web**: Vitest for each component's states and arithmetic (asleep sums, GB-s, replay
  counts) against `actorFixture.json`; keyboard paths.
- **End to end** (`e2e/agents-actor.spec.ts`): a seeded actor folder and turn runs, at
  desktop and 390 px in both themes, no request to Ollama on opening.
- **Real runs on the Mac** (phase 4): the worked example on `qwen3:1.7b` and `qwen3:0.6b`,
  each crash point once, a lab restart with a timer waiting; recorded in the ledger and
  `actorEvidence.json`.
- **Acceptance (lab-sf8)**: a reviewer follows the example on a real saved actor,
  recomputes every figure from the files, checks every quotation against its page, and
  records what a first-time reader would not understand.

## Decisions for the owner

1. **Real process death (call).** (a) child process per wake, killed for real; (b) in
   process as `durable.py`. Chose (a): it makes "asleep" and "crash" literal and needs no
   locked file. Cost: a new worker module and process tests.
2. **Timers do not fire by themselves (call).** (a) Deliver due timers is a button;
   (b) fire due timers at lab start or while the tab is open, after an opt-in switch.
   Chose (a): the lab's rule is to connect out only as the direct result of the person's
   action. (b) would need you to relax that rule for this one tab.
3. **Each turn is a saved agents run (call).** Reuses the inspector, trajectory and
   deletion; the alternative is the actor's own call files and new viewers.
4. **No resume-without-journal copy here (call).** The Workflows tab already shows the
   repeated write; this tab links there.
5. **One wake at a time across the agents lab, up to 4 messages a wake, 15-minute
   deadline, 8 actors, last 6 messages sent, memory in the system text (calls).** Small
   numbers so a small model's context and the page stay readable.
6. **Messages arriving during a wake are handled in that wake; any left when it ends wait
   for the next press (call).** Alternative: start the next wake by itself, which would
   contact Ollama without a press.
7. **The GB-s line (call).** (a) show "duration as a Durable Object would count it"
   worked out from the quoted 128 MB, no money; (b) leave it out. Chose (a) because it is
   the billing point the lesson exists for; drop it if it reads as a price.
8. **`child_exchange.on_exit` (call).** A small change to a shared unlocked helper to
   report the exit signal; the alternative is the host calling `subprocess` itself and
   duplicating the reaping code.
9. **Tab name and path (call).** "An agent that sleeps", `/agents/actor`.

## What could not be established

- Every provider quotation came through a summarising fetch tool (Orleans excepted) and
  must be confirmed verbatim in phase 4: Durable Objects pricing, lifecycle ("after 10
  seconds of inactivity", "70-140 seconds", "the constructor() will run again"), alarms,
  the Agents overview and scheduling ("Schedules are stored in SQLite and run from the
  Lifecycle's job queue, so they survive restarts and evictions"), Workers limits,
  Temporal timers ("Workers consume no additional resources while waiting for a Timer to
  fire", <https://docs.temporal.io/workflow-execution/timers-delays>).
- Whether the Agents SDK's schedules are built on Durable Object alarms: not stated on
  the page read.
- How an Agents SDK agent waiting on a model call is billed in practice.
- Whether Ollama stops generating when the child dies mid-call.
- Cold start, time to wake and processor share on the Mac: nothing was run.
- How `qwen3:0.6b` and `qwen3:1.7b` do on the example.

Orleans, read as the page's own text (<https://learn.microsoft.com/en-us/dotnet/orleans/overview>,
26 December 2026): "Actors are purely logical entities that *always* exist, virtually."
"The Orleans runtime automatically instantiates grains on demand. Grains not used for a
while are automatically removed from memory to free up resources." "Reminders are a
durable scheduling mechanism for grains."
