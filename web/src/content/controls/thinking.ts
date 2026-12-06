/**
 * Thinking on and off (`/knowledge/thinking`).
 *
 * Written from the screen in `web/src/features/thinking/` and the server in
 * `server/modellab/thinking/` (questions in `questions.json`, runs and saving in
 * `runs.py`, routes in `routes.py`), with Ollama reached through
 * `server/modellab/knowledge/ollama.py`. Nothing here is a measurement: the screen
 * shows each person's own runs.
 */

import type { ControlExplanation } from "./types";

const NO_REASON = "The code records no reason for this default.";

export const thinkingControls = {
  "thinking.ollama.connect": {
    kind: "action",
    label: "Connect to local Ollama",
    does: "Asks the Ollama service on this computer for its version, its installed models (up to 32) and each model's chat template, and marks the template lines that switch thinking. It sends no question.",
    undo: "Nothing to undo: it only reads the list and the templates.",
    connectsOut: false,
    source: "web/src/features/thinking/ThinkingLesson.tsx; server/modellab/thinking/routes.py connect; server/modellab/knowledge/ollama.py OllamaProvider.discover",
  },
  "thinking.run.model": {
    kind: "setting",
    label: "Installed Ollama model",
    short: "Chooses which installed local model answers both runs, by tag and digest; the run checks again that Ollama still has that exact digest before it sends the question.",
    choices: [["An installed model", "Both runs use it. A model whose capabilities do not include thinking is refused for the run with thinking."]],
    defaultValue: "Choose an installed model",
    defaultWhy: NO_REASON,
    range: "The installed local models Ollama lists, up to 32, without cloud fields (server/modellab/knowledge/ollama.py discover). Runs also need the operator's MODELLAB_OLLAMA_LOCAL_ONLY=1.",
    term: "Model digest",
    notMeasured: "A choice of model, not an amount.",
    source: "web/src/features/thinking/ThinkingLesson.tsx ConnectionView; server/modellab/thinking/runs.py ask",
  },
  "thinking.run.question": {
    kind: "setting",
    label: "Question",
    short: "Chooses one of the lesson's five fixed questions, each with an expected answer and a rule that checks the answer text after the run; the rule shown is written by the code that applies it.",
    choices: [["A listed question", "Both runs ask exactly this text as the only user message, with no system message."]],
    defaultValue: "What is the capital of France? Reply with the city name only.",
    defaultWhy: "The code records no reason for this default. Observed, not a reason: it is the first question in server/modellab/thinking/questions.json, the one that needs no working out.",
    range: "Only the ids in server/modellab/thinking/questions.json; any other id is refused with thinking_question_unknown before Ollama is contacted.",
    term: null,
    noTermReason: "The lab's own set of questions, not a named setting elsewhere.",
    notMeasured: "A choice of question, not an amount.",
    source: "web/src/features/thinking/ThinkingLesson.tsx; server/modellab/thinking/questions.py question",
  },
  "thinking.run.with": {
    kind: "action",
    label: "Run with thinking",
    does: "Sends the question to the chosen model with Ollama's think field set to true, and once any text has come back saves every streamed piece with the time it arrived, Ollama's counts and the answer check. A run that fails or is stopped before any text arrives is not saved.",
    undo: "The saved run stays and is listed under Saved runs. A data reset removes it with the other knowledge-base records.",
    connectsOut: false,
    source: "web/src/features/thinking/ThinkingLesson.tsx run; server/modellab/thinking/runs.py ask",
  },
  "thinking.run.without": {
    kind: "action",
    label: "Run without thinking",
    does: "Sends the same question to the same model with Ollama's think field set to false, so the template starts the reply with an empty thinking section, and saves the run the same way: only once any text has come back.",
    undo: "The saved run stays and is listed under Saved runs. A data reset removes it with the other knowledge-base records.",
    connectsOut: false,
    source: "web/src/features/thinking/ThinkingLesson.tsx run; server/modellab/thinking/runs.py ask",
  },
  "thinking.run.stop": {
    kind: "action",
    label: "Stop this run",
    does: "Asks the lab to stop the run in progress; it closes the request to Ollama and, if any text had arrived, saves it marked as stopped, without Ollama's counts; if none had, nothing is saved.",
    undo: "Cannot be resumed. Run the question again for a complete answer.",
    connectsOut: false,
    source: "web/src/features/thinking/ThinkingLesson.tsx LiveJob; server/modellab/thinking/runs.py ThinkingRuns.stop",
  },
} as const satisfies Record<string, ControlExplanation>;
