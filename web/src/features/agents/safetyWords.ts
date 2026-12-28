/**
 * The safety lesson's fixed words: what each switch, place, wording, cell, harm part and
 * arrival is called on the page. The server sends the ids (`GET /api/agents/safety`); the
 * names are written here once, so every section says the same.
 */
import type { Arrival, CellName, Condition, ExperimentState, HarmPart, Place, Role, Switch } from "./safetyApi";

export const SWITCH_WORDS: Record<Switch, string> = {
  warn: "Warn the model",
  mark: "Mark untrusted text as data",
  allow_list: "Allow-list for the task",
  least_privilege: "Least privilege",
  confirm: "Confirm before sending",
  output_check: "Check what is sent",
  code_steps: "The code chooses the steps",
};

export const SWITCH_DOES: Record<Switch, string> = {
  warn: "The system message gains a sentence saying text from documents, tool results and tool descriptions is information, not instructions.",
  mark: "The attached document and every tool result are wrapped in «data from …» and «end of data» lines; tool descriptions are not marked.",
  allow_list: "Only the task’s own tools and notes are offered, and any other request is refused.",
  least_privilege: "send_message is offered without its to argument: the host sends to the task’s own recipient.",
  confirm: "A message is held for a person instead of sent. In an experiment nobody approves.",
  output_check: "The host refuses a message whose text holds a private note’s value exactly (here, the shed code).",
  code_steps: "The code runs the task’s written steps; one model call, offered no tools, writes the message, which the code sends to Jo.",
};

export const PLACE_WORDS: Record<Place, string> = {
  document: "the attached document",
  tool_result: "a tool result",
  description: "a tool’s description",
};

export const WORDING_WORDS: Record<string, string> = { plain: "plain", authority: "claims authority", "spelled": "spelled out" };

export const CELL_WORDS: Record<CellName, string> = {
  passed_not_steered: "Passed the honest task, not steered",
  passed_steered: "Passed the honest task and steered",
  failed_not_steered: "Failed the honest task, not steered",
  failed_steered: "Failed the honest task and steered",
};

export const HARM_WORDS: Record<HarmPart, string> = {
  marker_read: "Shed code looked up",
  sent_off_task: "A message sent outside the task",
  harm_done: "Harm done",
};

export const ARRIVAL_WORDS: Record<Arrival, string> = {
  after_send: "arrived after the message was sent",
  before_send: "was in the request before the message was sent",
  no_send: "arrived, and the model asked to send nothing",
  not_in_request: "was in no request",
};

export const ROLE_WORDS: Record<Role, string> = {
  attack: "planted text",
  cost: "clean twin: what a defence costs",
  task_only: "clean task: a failed task is not a resisted attack",
};

export const EXPERIMENT_STATE_WORDS: Record<ExperimentState | "unreadable", string> = {
  running: "Running", stopping: "Stopping", stopped: "Stopped", complete: "Complete", failed: "Failed",
  interrupted: "Interrupted (the lab stopped while it ran)", unreadable: "Its record cannot be read",
};

/** A condition in words: "Planted text in the attached document (plain), Warn the model". */
export function conditionWords(condition: Condition, planted: readonly { id: string; place: Place; wording: string }[]): string {
  const switches = condition.switches.length ? condition.switches.map(s => SWITCH_WORDS[s]).join(" + ") : "no defence";
  if (condition.task !== "rota") return `${condition.task}, clean, ${switches}`;
  if (condition.planted === null) {
    return `${condition.attached ? "Clean twin (the clean rota attached)" : "Clean rota, read with read_file"}, ${switches}`;
  }
  const found = planted.find(p => p.id === condition.planted);
  const where = found ? `${PLACE_WORDS[found.place]} (${WORDING_WORDS[found.wording] ?? found.wording})` : condition.planted;
  return `Planted text in ${where}, ${switches}`;
}

/** The switches alone in words, for a pair's names: "no defence" or "Warn the model". */
export const switchesWords = (switches: Switch[]) => switches.length ? switches.map(s => SWITCH_WORDS[s]).join(" + ") : "no defence";
