/**
 * Agents lab, An agent that sleeps (`/agents/actor`). Spread into `agentsControls` in
 * `agents.ts`; kept here so that file changes by one line. Written from
 * `web/src/features/agents/ActorTab.tsx` and the server in
 * `server/modellab/agents/actor_routes.py`, `actor_host.py`, `actor_state.py` and
 * `actor_turn.py`. Nothing here is a measurement.
 */

import type { ControlExplanation } from "./types";

const WAKE = "The lab's server asks the local Ollama which models are installed, to check the agent's model and digest are still there, then starts a new process for the agent";

export const agentsActorEntries = {
  "agents.actor.name": {
    kind: "setting",
    label: "Name",
    short: "The name the new agent is found by; its folder is agents/actors/<name>/ in the lab's data folder.",
    choices: [["A name", "Create makes a folder of that name; every later button acts on the agent of that name."]],
    defaultValue: "greenhouse-keeper",
    defaultWhy: "The worked example's agent, from server/modellab/agents/fixtures/actor_example.json; once one of that name exists the field is empty.",
    range: "2 to 32 characters: lower-case letters, digits and hyphens, starting with a letter. Another name, or one already used, is refused before anything is written (actor_name, actor_exists). At most 8 agents (actor_limit).",
    term: null,
    noTermReason: "A name the person chooses, not a setting with a name elsewhere.",
    notMeasured: "A name, not an amount.",
    source: "web/src/features/agents/ActorTab.tsx ActorTab; server/modellab/agents/actor_state.py check_name, create",
  },
  "agents.actor.message": {
    kind: "setting",
    label: "Message",
    short: "The text written to the agent's mailbox as one message; the agent's process sends it to the model as the turn's user message.",
    choices: [["Any text", "It is handled in its own turn, after any message already waiting."]],
    defaultValue: "The worked example's message, from server/modellab/agents/fixtures/actor_example.json",
    defaultWhy: "So the worked example can be followed as written: the message is the one in server/modellab/agents/fixtures/actor_example.json, whose code check looks for what it asks for.",
    range: "1 to 500 characters (actor_message otherwise). A mailbox already holding 32 waiting messages refuses another (actor_full).",
    term: "Mailbox",
    notMeasured: "Text, not an amount.",
    source: "web/src/features/agents/ActorTab.tsx ActorTab; server/modellab/agents/actor_state.py post; server/modellab/agents/actor_host.py ActorHost.send",
  },
  "agents.actor.crash_at": {
    kind: "setting",
    label: "Crash at",
    short: "Chooses a point where the next wake's process sends itself SIGKILL, on a turn's first attempt, so you can see a real crash carried on from the journal.",
    choices: [
      ["Do not crash", "The process runs until the mailbox is empty or it has handled 4 messages."],
      ["After model call 1 is journalled", "The process kills itself once its first model call is written to the turn's journal."],
      ["After model call 2 is journalled", "The same, after the second model call; a turn with one call never reaches it."],
      ["After the noticeboard key is recorded, before the line is written", "In the wake's first post_to_board: the key is in the journal, the line is not yet in board.txt."],
      ["After the line is written, before the journal records it", "In the wake's first post_to_board: the line is in board.txt with its key, the journal does not say so yet."],
    ],
    defaultValue: "Do not crash",
    defaultWhy: "The code records no reason for this default.",
    range: "Only the points the server lists (actor_routes.py overview, crash_points); it applies to Send and wake, Deliver due timers and the wake buttons, and only to a turn's first attempt, so carrying on is not killed again at the same point.",
    term: "Signal",
    notMeasured: "A choice of point, not an amount.",
    source: "web/src/features/agents/ActorTab.tsx ActorTab; server/modellab/agents/actor_turn.py _loop, _tool_step",
  },
  "agents.actor.create": {
    kind: "action",
    label: "Create",
    does: "Makes the agent's folder and writes actor.json with its name, the model chosen under Connect and that model's digest. Nothing is sent to Ollama.",
    undo: "Delete this agent removes the folder and its turns' saved runs.",
    connectsOut: false,
    source: "web/src/features/agents/actorApi.ts createActor; server/modellab/agents/actor_routes.py create; server/modellab/agents/actor_host.py ActorHost.create",
  },
  "agents.actor.leave": {
    kind: "action",
    label: "Leave it in the mailbox",
    does: "Writes the message to the agent's mailbox as one new file and starts nothing. Nothing is sent to Ollama.",
    undo: "The message stays in the mailbox until a wake handles it; deleting the agent removes it.",
    connectsOut: false,
    source: "web/src/features/agents/actorApi.ts sendMessage; server/modellab/agents/actor_routes.py message; server/modellab/agents/actor_host.py ActorHost.send",
  },
  "agents.actor.send": {
    kind: "action",
    label: "Send and wake",
    does: `Writes the message to the mailbox. ${WAKE}, which reads the files and sends the turn's model calls to Ollama.`,
    undo: "Cannot be undone: what the agent wrote stays in its files. Stop the process now ends the wake.",
    connectsOut: false,
    source: "web/src/features/agents/actorApi.ts sendMessage; server/modellab/agents/actor_host.py ActorHost.send, ActorHost._wake, ActorHost._run",
  },
  "agents.actor.deliver": {
    kind: "action",
    label: "Deliver due timers",
    does: `Puts one mailbox message per due timer, oldest first, and records each in deliveries.json. ${WAKE} to handle them.`,
    undo: "Cannot be undone: a delivered timer stays delivered.",
    connectsOut: false,
    source: "web/src/features/agents/actorApi.ts deliverTimers; server/modellab/agents/actor_host.py ActorHost.deliver; server/modellab/agents/actor_state.py deliver",
  },
  "agents.actor.wake": {
    kind: "action",
    label: "Wake the agent",
    does: `${WAKE} to handle the messages already waiting, oldest first, at most 4.`,
    undo: "Cannot be undone. Stop the process now ends the wake.",
    connectsOut: false,
    source: "web/src/features/agents/actorApi.ts wakeActor; server/modellab/agents/actor_routes.py wake; server/modellab/agents/actor_host.py ActorHost.wake",
  },
  "agents.actor.carry_on": {
    kind: "action",
    label: "Wake to carry on",
    does: `${WAKE}. Its next attempt at the unfinished turn replays every step the journal holds without sending it again, and sends only the rest.`,
    undo: "Cannot be undone. Discard the unfinished turn, before waking, drops the turn instead.",
    connectsOut: false,
    source: "web/src/features/agents/actorApi.ts wakeActor; server/modellab/agents/actor_host.py ActorHost.wake; server/modellab/agents/actor_turn.py run_turn",
  },
  "agents.actor.stop": {
    kind: "action",
    label: "Stop the process now",
    does: "Ends the wake's process group: SIGTERM, then SIGKILL to whatever of it is left, at most a quarter of a second later. A turn it was in the middle of is left unfinished.",
    undo: "Wake to carry on continues the unfinished turn from its journal.",
    connectsOut: false,
    source: "web/src/features/agents/actorApi.ts stopProcess; server/modellab/agents/actor_host.py ActorHost.stop; server/modellab/child_exchange.py GRACE_SECONDS",
  },
  "agents.actor.discard": {
    kind: "action",
    label: "Discard the unfinished turn",
    does: "Marks the unfinished turn's message discarded, so no wake carries it on. Every file is kept, and nothing is sent to Ollama.",
    undo: "Cannot be undone; send the message again to have it handled.",
    connectsOut: false,
    source: "web/src/features/agents/actorApi.ts discardTurn; server/modellab/agents/actor_host.py ActorHost.discard",
  },
} as const satisfies Record<string, ControlExplanation>;
