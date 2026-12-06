/**
 * Outpost chat through the lab: the case-set builder and the model comparison
 * (`/recorder?view=compare`), and the context view (a recorder stage).
 *
 * Written from `web/src/features/outpostChat/` and `server/modellab/outpost_chat/`
 * (`replay.py` for freezing, replaying and grading, `outpost_eval.py` for Outpost's
 * questions and rules, `routes.py` for the limits). Nothing here is a measurement:
 * the screen shows each person's own comparisons.
 */

import type { ControlExplanation } from "./types";

const NO_REASON = "The code records no reason for this default.";

export const outpostChatControls = {
  "outpostChat.freeze.capture": {
    kind: "setting",
    label: "Recorded session",
    short: "Chooses which saved recorder session's turns are listed for freezing; each session recorded one model and one Outpost revision.",
    choices: [["A saved session", "Its turns are listed below with their questions and states. Nothing is copied until you freeze."]],
    defaultValue: "The newest saved session",
    defaultWhy: NO_REASON,
    range: "The sessions in the recorder's history; a session with no turns lists none.",
    term: null,
    noTermReason: "The lab's own name for one recorder setup and its evidence.",
    notMeasured: "A choice of session, not an amount.",
    source: "web/src/features/outpostChat/CompareView.tsx Freeze; server/modellab/recorder/service.py detail",
  },
  "outpostChat.freeze.turn": {
    kind: "setting",
    label: "Freeze turn",
    short: "Ticks a recorded turn to copy into the new case set: its last complete native chat request, byte for byte, with its SHA-256, model, Outpost revision and settings.",
    choices: [["Ticked", "The turn's final /api/chat request is copied. A turn without a complete native chat request is listed as left out."],
      ["Not ticked", "The turn is not in the case set."]],
    defaultValue: "Not ticked",
    defaultWhy: NO_REASON,
    range: "Up to 64 turns per case set (server/modellab/outpost_chat/store.py MAX_CASES); a request over 4 MiB is left out.",
    term: "Evaluation set",
    notMeasured: "A choice of turns, not an amount.",
    source: "web/src/features/outpostChat/CompareView.tsx Freeze; server/modellab/outpost_chat/replay.py OutpostChat.make_set",
  },
  "outpostChat.freeze.name": {
    kind: "setting",
    label: "Case set name",
    short: "A name to tell this case set apart in the list; it is saved with the set and changes nothing about the cases or the replies.",
    choices: [["Any text up to 120 characters", "Shown in the case-set list and on each comparison of it."]],
    defaultValue: "Recorded Outpost questions",
    defaultWhy: "The code records no reason for this default. Observed, not a reason: it is the name used when the box is left empty (CompareView.tsx).",
    range: "1 to 120 characters after spaces are trimmed (server/modellab/outpost_chat/routes.py NewSet); an empty box uses the default.",
    term: null,
    noTermReason: "A label for the person's own use.",
    notMeasured: "A name, not an amount.",
    source: "web/src/features/outpostChat/CompareView.tsx Freeze; server/modellab/outpost_chat/routes.py NewSet",
  },
  "outpostChat.freeze.make": {
    kind: "action",
    label: "Freeze into a case set",
    does: "Copies the ticked turns' exact recorded requests into a new saved case set, and attaches Outpost's own grading rule to any question that is word for word one of Outpost's evaluation questions. It sends nothing to a model.",
    undo: "The case set stays saved; a data reset removes it with the other Outpost chat records. The recorded session is not changed.",
    connectsOut: false,
    source: "web/src/features/outpostChat/CompareView.tsx Freeze; server/modellab/outpost_chat/replay.py OutpostChat.make_set",
  },
  "outpostChat.outpost.read": {
    kind: "action",
    label: "Read Outpost’s question list",
    does: "Reads Outpost's answer questions and its library titles from the Outpost checkout beside the lab, opening the two files for reading only, and lists them. It changes nothing in Outpost.",
    undo: "Nothing to undo: it only reads two files.",
    connectsOut: false,
    source: "web/src/features/outpostChat/CompareView.tsx OutpostList; server/modellab/outpost_chat/outpost_eval.py read_questions",
  },
  "outpostChat.sets.set": {
    kind: "setting",
    label: "Case set",
    short: "Chooses which saved case set is shown, compared and listed with its comparisons; the cases inside it never change after freezing.",
    choices: [["A saved case set", "Its cases, and the comparisons already run on it, are shown below."]],
    defaultValue: "The newest case set",
    defaultWhy: NO_REASON,
    range: "The case sets saved in this data folder.",
    term: "Evaluation set",
    notMeasured: "A choice of set, not an amount.",
    source: "web/src/features/outpostChat/CompareView.tsx CompareView; server/modellab/outpost_chat/store.py load_set",
  },
  "outpostChat.run.find": {
    kind: "action",
    label: "Find installed models",
    does: "Asks the local Ollama for its version and its installed models, and lists the local ones (cloud aliases are left out). It sends no question.",
    undo: "Nothing to undo: it only reads the list.",
    connectsOut: false,
    source: "web/src/features/outpostChat/CompareView.tsx Runner; server/modellab/outpost_chat/replay.py OutpostChat.installed",
  },
  "outpostChat.run.model": {
    kind: "setting",
    label: "Compare model",
    short: "Ticks an installed Ollama model to receive every case's saved request, with only the request's model field changed to this model's tag.",
    choices: [["Ticked", "The model answers every case, after the models ticked before it."], ["Not ticked", "The model is not asked."]],
    defaultValue: "Not ticked",
    defaultWhy: NO_REASON,
    range: "One to four different installed local models (server/modellab/outpost_chat/routes.py NewRun); a model missing from Ollama is refused with the command to install it.",
    term: "Model digest",
    notMeasured: "A choice of models, not an amount.",
    source: "web/src/features/outpostChat/CompareView.tsx Runner; server/modellab/outpost_chat/replay.py OutpostChat.start",
  },
  "outpostChat.run.start": {
    kind: "action",
    label: "Run comparison",
    does: "Sends each case's saved request to each ticked model in turn through the local Ollama, keeps the exact request and response bytes, times each reply and grades it by Outpost's rules where the case has one. Needs the operator's MODELLAB_OLLAMA_LOCAL_ONLY=1.",
    undo: "The comparison stays saved with its evidence; a data reset removes it. Stop comparison ends it early and keeps what finished.",
    connectsOut: false,
    source: "web/src/features/outpostChat/CompareView.tsx Runner; server/modellab/outpost_chat/replay.py OutpostChat.start and _one",
  },
  "outpostChat.run.stop": {
    kind: "action",
    label: "Stop comparison",
    does: "Stops the running comparison after the reply being read; the cases that finished, and the bytes of the stopped one, are kept.",
    undo: "Not undone: run the comparison again to finish the remaining cases.",
    connectsOut: false,
    source: "web/src/features/outpostChat/CompareView.tsx Results; server/modellab/outpost_chat/replay.py OutpostChat.stop",
  },
  "outpostChat.results.grade": {
    kind: "setting",
    label: "Your grade",
    short: "Records your judgement of a reply that Outpost's rules cannot grade: right, wrong, or declined; it is saved beside the comparison and never changes the reply.",
    choices: [["Not graded", "No grade is saved."], ["Right", "The reply answers the question correctly from what it was given."],
      ["Wrong", "The reply is wrong, unsupported or misses what was given. Counts as a gap."],
      ["Declined", "The reply says it cannot answer."]],
    defaultValue: "Not graded",
    defaultWhy: "The lab does not guess a grade: a case without one of Outpost’s rules waits for a person (server/modellab/outpost_chat/replay.py OutpostChat._grade).",
    range: "Right, wrong, declined or not graded; a note of up to 2,000 characters is accepted by the server.",
    term: "Task evaluation",
    notMeasured: "A person's judgement, not a measurement.",
    source: "web/src/features/outpostChat/CompareView.tsx GradeCell; server/modellab/outpost_chat/replay.py OutpostChat.grade",
  },
  "outpostChat.results.request": {
    kind: "action",
    label: "exact request",
    does: "Downloads the exact bytes the lab sent to Ollama for this case and model.",
    undo: "Nothing to undo: it saves a copy where your browser saves downloads.",
    connectsOut: false,
    source: "web/src/features/outpostChat/CompareView.tsx Cell; server/modellab/outpost_chat/routes.py evidence",
  },
  "outpostChat.results.response": {
    kind: "action",
    label: "exact response",
    does: "Downloads the exact bytes Ollama returned for this case and model, every streamed line included.",
    undo: "Nothing to undo: it saves a copy where your browser saves downloads.",
    connectsOut: false,
    source: "web/src/features/outpostChat/CompareView.tsx Cell; server/modellab/outpost_chat/routes.py evidence",
  },
} as const satisfies Record<string, ControlExplanation>;
