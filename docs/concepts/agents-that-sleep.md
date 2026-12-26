# Agents that sleep: one agent as a folder, woken by a message or its own timer

Some assistants live much longer than one request. A garden helper is told on Monday that
the tomatoes were planted and reminds someone on Tuesday to water them. A support agent
follows one customer's case for a week. A coding agent waits hours for a review. Most of
their life is waiting. Each needs a name it can be found by, its own stored state, a rule
that it handles one thing at a time, a way to wait that holds nothing in memory, a way to
wake on a message or on a timer it set itself, and a way to carry on after the machine
running it dies without doing the same thing twice.

This guide is for anyone who wants to see that shape built small and measured: what has to
be on disk, what a wake costs, what "asleep" actually holds, which steps can be replayed
and which must carry a key, and what a platform would bill while the agent waits on a
model. It goes with **Agents lab → An agent that sleeps** (`/agents/actor`). Everything
below about the lab says what its code does; the results are real runs on the owner's Mac
on 26 December 2026, copied from the file the page shows them from,
`web/src/features/agents/actorEvidence.json`.

## The idea

```mermaid
flowchart LR
  accTitle: An agent that sleeps
  accDescr: The agent is a folder of files and no process. A message or a delivered timer starts a wake, a new process that reads the folder, handles the mailbox one message at a time, writes everything back and exits. Then it is asleep again until the next message or timer.
  F[The agent's folder, no process] -- "a message, or a timer delivered" --> W[A wake: a new process reads the folder]
  W --> T[Turns, one message at a time]
  T --> B[Everything written back to the folder]
  B --> X[The process exits: asleep]
  X --> F
```

1. **The agent is a folder.** Making one writes `agents/actors/<name>/actor.json` in the
   lab's data folder: its name, the model chosen under Connect and that model's digest.
   Nothing is sent to Ollama.
2. **A wake is a process.** Pressing **Send and wake** writes the message to the mailbox
   and starts a new Python process. It reads the folder, handles the waiting messages
   oldest first (at most 4 a wake), writes every change back, and exits.
3. **A turn is one message**: the model calls and tool steps until the model replies
   without asking for a tool. Each step is written to the turn's journal as it finishes.
4. **Asleep** is the time between wakes: no process exists for the agent.
5. **A timer** is a time the agent asked to be woken, set with its `set_timer` tool. The
   lab does not deliver it by itself: once it is due, **Deliver due timers** puts it in the
   mailbox as a message and wakes the agent. This keeps the lab's rule that it contacts
   Ollama only when a person presses a button.

## What is in the folder, and who writes it

| File | What it holds | Written by |
| --- | --- | --- |
| `actor.json` | Name, model and digest, when it was made | The lab's server |
| `mailbox/000001.json`, … | One message each, in order; a delivered timer is a message too | The lab's server |
| `deliveries.json` | Which timer was delivered as which message, and when | The lab's server |
| `wakes.json` | Each wake: start, end, process id, how it ended, its measurements | The lab's server |
| `conversation.json` | The person's messages and the agent's replies | The wake's process |
| `memory.json` | Up to 32 short facts the agent kept with `remember` | The wake's process |
| `timers.json` | Timers set with `set_timer` (1, 2, 5, 15 or 60 minutes) | The wake's process |
| `board.txt` | The garden noticeboard, one line per `post_to_board`, each with its key | The wake's process |
| `turns.json` | Each turn: which message, its run, its attempt, handled or not | The wake's process |

Each turn is also saved as an agents run in `agents/runs/<id>/`, with its exact requests
and replies and its `journal.json`, so the run page and the context view work for it. Every
write replaces a whole file. The lab's server changes the process's files only to discard
or settle an unfinished turn, and only while holding the agent's lock.

## What asleep holds

Asleep means no process exists for the agent and the lab's server holds nothing of it
beyond its files. That is tested, not assumed, in
`server/tests/test_agents_actor_process.py`:
`test_a_wake_from_the_host_runs_in_its_own_process_and_holds_nothing_after` checks that the
wake ran in a process of its own and that its process group is gone afterwards, and
`test_asleep_holds_nothing_and_the_next_wake_reads_an_edit_made_on_disk` checks that the
lab's server holds nothing of the agent between wakes, then edits `memory.json` on disk and
checks that the next wake's first request to the model holds the edit. The next wake knows
only what the files say.

Two processes can never hold one agent on one computer: each wake takes an exclusive file
lock (`flock`) on the agent's `.lock` file before it reads anything. That is shown on one
machine only. If the lab itself is killed while a wake runs, the wake's process finds its
parent gone (it checks every 50 ms) and ends itself, so it can go on writing for up to about
50 ms after the lab dies; the lock is what stops a new wake overlapping it in the meantime.

## The worked example, as it ran

The message: "Greenhouse A's tomatoes were just planted. Remember that, and remind me in 2
minutes to water them." The example expects the agent to `remember` the planting and set a
2-minute timer; when the timer is delivered, to look up greenhouse A (48 tomato plants) and
the water per plant (0.5 litres), work out 48 × 0.5 = 24 with the calculator, and post one
line to the noticeboard. A code check (`GET …/check`, the rule in
`server/modellab/agents/fixtures/actor_example.json`) then reads the files: a memory entry
containing "tomato", one timer set and delivered once, and one board line written while
handling the timer containing "24" and "greenhouse a".

The message itself asks only for the memory and the reminder. It does not ask for the
look-up, the sum or the board line: the example expects the agent to decide on those when
the reminder comes, from "water them" and the tools it has. Both small models tried on the Mac failed it.
Failing looks like the rows below: a tool not used, a reminder repeated back instead of acted
on, and the code check listing what is missing.

Neither model passed. Shown as it happened; the prompt was not changed to make it pass.

| Model | Message 1 | The timer, delivered | Code check |
| --- | --- | --- | --- |
| qwen3:1.7b | Set the 2-minute timer (`set_timer("2", "Remind me to water Greenhouse A's tomatoes")`); did not use `remember`. Replied "The timer is set for 2 minutes to remind you to water Greenhouse A's tomatoes." | Used no tool. Replied "The timer is due, and the note is "Remind me to water Greenhouse A's tomatoes"." | Not passed: no memory entry, no board line; the timer passed |
| qwen3:0.6b | Used no tool. Replied "None of the requested functions have been called. To proceed, please provide the necessary information." | Nothing to deliver: **Deliver due timers** was refused with `actor_nothing_due` | Not passed on all three |

The 1.7b model's timer was due at 11:57:14.8 (UTC) and delivered 8.5 s later, when the
button was pressed. That wake was started with the crash point "after the line is written",
but the model posted nothing, so the point was never reached and the wake ended normally.

## A crash, and carrying on

To see a real crash on a real model, the 1.7b agent was then sent a message of its own:
"Look up greenhouse A and the water each plant needs, work out how many litres its tomato
plants need today, and post that on the noticeboard", with the crash point **after the line
is written, before the journal records it**.

In one reply the model asked for three tools at once: `lookup_note("greenhouse-a")`, which
gave "Greenhouse A has 48 tomato plants."; `calculate("(number-of-plants-in-greenhouse-a) *
(water-per-plant)")`, which the calculator refused because it is not arithmetic; and
`post_to_board("Greenhouse A's tomato plants need 10 litres of water today.")`. It guessed
10 litres. The lab recorded the board step's key in the journal, wrote the line, and the
process sent itself SIGKILL. Wake 3 is recorded as "ended by signal 9 (SIGKILL)" with the
crash point chosen; the journal held the model call and two tool steps as done and the
board step only as begun.

**Wake to carry on** started wake 4, a new process. Turn 3's attempt 2 replayed model call
1 and the two finished tool steps from the journal without sending anything, ran the board
step again, found its key already in `board.txt` and wrote nothing, then sent one model
call for the reply. The board holds the line once:

```text
Greenhouse A's tomato plants need 10 litres of water today.  [key greenhouse-keeper/3/t3]
```

The same happened with the crash point **after model call 1 is journalled** (wakes 8 and 9,
on "How many litres do greenhouse B's plants need today?"): attempt 2 replayed call 1 and
sent one call. That model's answer was wrong too: it asked the calculator for
`(20 * 10) / 2` and replied 100 litres for greenhouse B's 36 pepper plants (the notes give
18).

**What may be claimed.** The lab knows that a crash point was chosen and that SIGKILL
ended the process; the page says exactly that. It does not claim the process died at the
point as a fact it checked, and it does not claim to survive a machine failure or a power
cut: the lab's own server kept running, and the files are written whole and synced to disk,
which the lab has not tested against power loss.

## Stopping a wake during a model call, and what Ollama did

**Stop the process now** ends the wake's process group: SIGTERM, then SIGKILL to whatever
is left at most a quarter of a second later. A call that was being answered has no journal
entry, so the next wake sends it again and counts it as sent, not replayed. In the run,
turn 4 asked for forty winter jobs; the stop came 1.6 s into wake 5 (signal 15), and wake 6
sent the call again and counted it as sent: Ollama reports 504 tokens written and 6.28 s for the call.
The measurement below is wake 7: the same message sent again (turn 5) and stopped 2.15 s in;
that unfinished turn was then discarded.

Whether Ollama stops generating when the process waiting for it is killed was not known
before these runs. It was measured once, on Ollama 0.40.16, whose runner here has one slot:

| Seconds after sending | The runner's processor time so far |
| --- | --- |
| 0.54 | 20.78 s |
| 1.83 | 24.35 s |
| 2.15 (Stop the process now) | 25.22 s |
| 2.41 | 25.33 s |
| 5.03 | 25.34 s |

While the call ran, the runner's processor time (read with `ps -o cputime` about every
0.26 s) rose by about 0.7 s a reading; after the stop it rose by 0.11 s once and then by
0.01 s over the next 2.6 s. A one-token request straight to Ollama took 59.0 ms after the stop and 68.9 ms
before it; a generation still going would have held the one slot. Uninterrupted, the same
request took 6.76 s for 512 tokens. So in this run Ollama stopped within one reading of the
stop. It was not measured on another version, at another moment, or for a SIGKILL at a
chosen point.

## Timers and a restart

A timer is kept in `timers.json`, so it survives the lab stopping. In the run, the agent
set a 1-minute timer ("Close the greenhouse vents"); the lab was stopped, left stopped
past the due time, and started again on the same data folder. It listed the timer as due
(for 24.8 s), the wakes were still 10, and the lab's process had no connection open to
Ollama: starting the lab delivers nothing. The wall clock decides when a timer is due, so a
clock moved back delays it.

## What is measured, and whose each figure is

Over the 1.7b agent's life (10 wakes, 6 minutes 49 s from being made to the last read):

| Figure | How it is got | Label | In the run |
| --- | --- | --- | --- |
| Cold start | The lab's server: from just before starting the process to the process saying it is ready (Python started, the lab's code imported) | Measured | 196.4 to 291.4 ms |
| Time to wake | The process: from after it is ready and holds the lock to the first request built (files read, prompt put together) | Measured | 3.2 to 4.5 ms |
| Awake and asleep | Each wake's start and end in `wakes.json`, and the gaps between | Worked out | 18.138 s awake, 391.384 s asleep |
| Processor time | The process's own `time.process_time()` at its end; Ollama's work is in Ollama's process and is not in it | Measured | 1.397 s over the 6 wakes that reported |
| Processor ÷ wall time | That, divided by the server's wall time of those wakes (12.67 s) | Worked out | 11% |
| Peak memory | The process's `ru_maxrss` | Measured | 56.3 to 58.8 MiB |
| Model calls | Counted from the turns' journals and records | Counted | 10 sent, 2 replayed |
| Tokens | Ollama's `prompt_eval_count` and `eval_count` | Reported by Ollama | 9,596 read, 801 written |
| A killed wake | Writes no report | Not known | 4 wakes |

Two findings. Starting a Python process and importing the lab's code takes about 200 ms;
reading the agent's few kilobytes and building the first request takes about 4 ms, so a
wake's start is almost all the process starting. And the wake's own processor was busy for
about a ninth of its wall time: the rest was waiting for Ollama. All timings are of a busy
machine: other agents were running tests on it and also using Ollama, and the 1-minute load
average, saved with every step, was between 3.17 and 10.18 (10.77 during the stop
measurement).

## What waiting costs on a real platform

Cloudflare's agents are Durable Objects: "Each agent is a Durable Object, and routing sends
each request to the right one." (<https://developers.cloudflare.com/agents/>, read
26 December 2026). Their pricing page bills duration, not processor time: "Durable Objects
are billed for compute duration (wall-clock time) while the Durable Object is actively
running or is idle in memory but unable to hibernate." It counts allocated memory: "Duration
billing charges for the 128 MB of memory your Durable Object is allocated, regardless of
actual usage." And waiting on a request counts: "Pending I/O operations keep an object in
memory for up to 15 minutes each." Asleep is free: "Durable Objects that are idle and
eligible for hibernation are not billed for duration, even before the runtime has
hibernated them."
(<https://developers.cloudflare.com/durable-objects/platform/pricing/>, read 26 December 2026.)

Workers are the other way round: "Waiting on network requests (such as fetch() calls, KV
reads, or database queries) does not count toward CPU time."
(<https://developers.cloudflare.com/workers/platform/limits/>, read 26 December 2026.)

That is the difference the lab's processor-against-wall figure shows. The pricing page
works duration out in its own examples as seconds × 128 MB / 1 GB, 128 MB being the memory
it bills each object for whatever the object uses ("1,000,000 seconds * 128
MB / 1 GB = 128,000 GB-s."), which counts 128 MB as 0.128 GB. Worked out the same way from
the run, 18.138 s awake × 0.128 = 2.322 GB-s, beside 1.397 s of the process's own processor
time. That is not a bill and has no price, and the lab's awake time is how long a Python
process lived, which is not the same as the time an object is active or unable to
hibernate. How an Agents SDK agent waiting on a model call is billed in practice was not
checked.

Elsewhere the same shape has other names. Orleans: "Grains not used for a while are
automatically removed from memory to free up resources." and "Reminders are a durable
scheduling mechanism for grains."
(<https://learn.microsoft.com/en-us/dotnet/orleans/overview>, read 26 December 2026.)
Temporal: "Workers consume no additional resources while waiting for a Timer to fire, so a
single Worker can await millions of Timers concurrently."
(<https://docs.temporal.io/workflow-execution/timers-delays>, read 26 December 2026.) Each
quotation was found character for character in the page as served that day.

## What a real platform adds that the lab does not show

None of these is in the lab, and none was measured here:

- **Many machines.** The agent runs only on this computer and never moves between machines;
  a platform places objects and moves them.
- **A real scheduler for timers.** The lab's timers become due on the clock but are delivered
  only when a person presses a button; a platform wakes the object at the alarm time, while
  nobody watches, and retries a failed one.
- **Storage transactions.** The lab replaces small files one at a time on one disk, with no
  transaction across files and no copy anywhere else.
- **Eviction.** The lab's agent has no process between wakes, so there is nothing to evict;
  a platform keeps objects in memory while they are used and takes them out when they are
  idle or memory is needed, which the lab does not model.
- Live connections kept open while the agent sleeps, agents sending messages to each other,
  and changing the agent's code while it sleeps without breaking its earlier turns.

## See it

**Agents lab → An agent that sleeps**:

1. Read **Recorded on the owner's Mac**: the runs above, from `actorEvidence.json`, with
   each figure labelled. It is its own section and stays on the tab after you make an
   agent; the agents named in it are the recorded ones, not yours.
2. **Connect to local Ollama**, choose `qwen3:1.7b` (or another installed model), keep the
   name `greenhouse-keeper` and press **Create**. Nothing is sent.
3. Send the worked example's message with **Send and wake** and watch the state folder,
   the process line and the wake's measurements.
4. Wait for the timer, choose **Crash at: After the line is written, before the journal
   records it**, press **Deliver due timers**, then **Wake to carry on**, and read which steps
   were replayed and which were sent. If the model posts no line, as in both runs above, the crash point is
   never reached and the wake ends normally; a message of your own that asks for the line,
   like turn 3 above, reaches it.
5. Try **Stop the process now** during a long reply, and **Leave it in the mailbox** to see
   a message wait with no process at all.

## Read it

- [`server/modellab/agents/actor_turn.py`](../../server/modellab/agents/actor_turn.py), excerpt `actor_turn_effect`: a side effect made once, with its key in the file it changes.
- [`server/modellab/agents/actor_turn.py`](../../server/modellab/agents/actor_turn.py), excerpt `actor_wake`: one wake handling the mailbox one message at a time.

The rest is in `server/modellab/agents/`: `actor_state.py` (the folder and its bounds),
`actor_journal.py` (a turn's journal), `actor_worker.py` (the wake's process: the lock, the
parent check, the crash) and `actor_host.py` (starting a wake, Stop, the wakes' records and
totals).

## Repeat it

The runs above used a lab started for them on its own port and data folder, so the
owner's lab and data were not touched, with Ollama 0.40.16 on 127.0.0.1:11434 and the two
models already installed:

```sh
cd server
PORT=18461 MODELLAB_DATA=/tmp/actor-data MODELLAB_OLLAMA_LOCAL_ONLY=1 \
  MODELLAB_OLLAMA_URL=http://127.0.0.1:11434 uv run --offline python -m modellab
```

Then either use the page at `http://127.0.0.1:18461/agents/actor`, or the same routes the
page uses:

```sh
A=http://127.0.0.1:18461/api/agents/actors
curl -s -X POST $A -H 'content-type: application/json' \
  -d '{"name":"greenhouse-keeper","model":"qwen3:1.7b","digest":"<the model digest from ollama list>"}'
curl -s -X POST $A/greenhouse-keeper/messages -H 'content-type: application/json' \
  -d '{"text":"Greenhouse A'"'"'s tomatoes were just planted. Remember that, and remind me in 2 minutes to water them.","wake":true}'
curl -s $A/greenhouse-keeper            # the state: files, timers, wakes, totals
curl -s -X POST $A/greenhouse-keeper/deliver -H 'content-type: application/json' -d '{"crash_at":"effect_done"}'
curl -s -X POST $A/greenhouse-keeper/wake -H 'content-type: application/json' -d '{"crash_at":null}'
curl -s -X DELETE $A/greenhouse-keeper/process   # Stop the process now, while awake
curl -s $A/greenhouse-keeper/check
```

The digest is the long hexadecimal one Ollama reports for the model (`curl -s
http://127.0.0.1:11434/api/tags`). A small model's choices vary with the model and its
version, so a repeat may do better or worse than the runs above. The lab's own tests run
every crash point against a scripted fake Ollama in a real process:
`cd server && uv run pytest tests/test_agents_actor_process.py`.

## Sources

- Cloudflare, Durable Objects pricing: <https://developers.cloudflare.com/durable-objects/platform/pricing/> (read 26 December 2026).
- Cloudflare, Workers limits: <https://developers.cloudflare.com/workers/platform/limits/> (read 26 December 2026).
- Cloudflare, Agents: <https://developers.cloudflare.com/agents/> (read 26 December 2026).
- Microsoft, Orleans overview: <https://learn.microsoft.com/en-us/dotnet/orleans/overview> (read 26 December 2026).
- Temporal, Timers and delays: <https://docs.temporal.io/workflow-execution/timers-delays> (read 26 December 2026).
- The journal and the key are the same idea as the [durable steps workflow](agentic-workflows.md#durable-steps-a-journal-and-resume), which also shows what goes wrong when a run is resumed without its journal.
