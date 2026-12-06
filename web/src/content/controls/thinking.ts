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
    undo: "The saved run stays and is listed under Saved runs. Delete it on Storage (Thinking runs) after a preview, or with a data reset and the other knowledge-base records.",
    connectsOut: false,
    source: "web/src/features/thinking/ThinkingLesson.tsx run; server/modellab/thinking/runs.py ask",
  },
  "thinking.run.without": {
    kind: "action",
    label: "Run without thinking",
    does: "Sends the same question to the same model with Ollama's think field set to false, so the template starts the reply with an empty thinking section, and saves the run the same way: only once any text has come back.",
    undo: "The saved run stays and is listed under Saved runs. Delete it on Storage (Thinking runs) after a preview, or with a data reset and the other knowledge-base records.",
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
  "thinking.steps.seeds": {
    kind: "setting",
    label: "Seeds",
    short: "How many times the three models are trained, each time from different random starting weights, batch order and line order, so you can see how much the result changes by chance alone.",
    up: "More seeds show the spread between runs; each seed adds three more models, so the run takes that much longer.",
    down: "One seed is quickest, but one result cannot show whether a difference between the forms would hold on another try.",
    defaultValue: "1",
    defaultWhy: NO_REASON,
    range: "1 to 3 (server/modellab/thinking/steps.py MAX_SEEDS); anything else is refused with steps_settings before training starts. Seeds are numbered from 0.",
    term: "Seed",
    notMeasured: "A count of repeats, not an amount measured.",
    source: "web/src/features/thinking/StepsLesson.tsx TrainPanel; server/modellab/thinking/steps.py train_arm; server/modellab/thinking/steps_runs.py StepsRuns.start",
  },
  "thinking.steps.updates": {
    kind: "setting",
    label: "Updates per model",
    short: "How many training updates each of the three models takes; every update reads 32 windows of 64 characters, so all three read the same number of characters (the token budget).",
    up: "More updates give each model more practice and take longer; the eight held-back checks during training show when each form starts to get sums right.",
    down: "Fewer updates finish sooner, but may stop before a model has learned the sums, which is itself something to see.",
    defaultValue: "4,000",
    defaultWhy: "The code records no reason for this default. Observed, not a reason: the recorded result on the lab's Mac (steps_recorded.json) used 4,000 updates, so a run with the default can be compared with it.",
    range: "1,000, 2,000 or 4,000 (server/modellab/thinking/steps.py STEP_CHOICES); any other number is refused with steps_settings.",
    term: "Token budget",
    notMeasured: "A choice of length, not an amount measured.",
    source: "web/src/features/thinking/StepsLesson.tsx TrainPanel; server/modellab/thinking/steps.py train_arm",
  },
  "thinking.steps.train": {
    kind: "action",
    label: "Train the three models",
    does: "Trains a fresh Tiny GPT on each of the three training texts, for each seed, one after another on this computer's CPU, checking held-back answers eight times as it trains, then saves the results (not the models).",
    undo: "The saved run can be deleted on Storage, or by a data reset with the other knowledge-base records.",
    connectsOut: false,
    source: "web/src/features/thinking/StepsLesson.tsx TrainPanel; server/modellab/thinking/steps_runs.py StepsRuns.start",
  },
  "thinking.steps.stop": {
    kind: "action",
    label: "Stop training",
    does: "Stops the training at its next update. Nothing from a stopped run is saved.",
    undo: "Cannot be resumed. Train again to get a result.",
    connectsOut: false,
    source: "web/src/features/thinking/StepsLesson.tsx TrainPanel; server/modellab/thinking/steps_runs.py StepsRuns.stop",
  },
} as const satisfies Record<string, ControlExplanation>;
