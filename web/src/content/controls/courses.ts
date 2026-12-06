/**
 * Courses (`/courses`): the exercises' buttons and boxes, and the build's phrase box.
 *
 * Each entry was written from the code named in `source`. Nothing here is measured:
 * an answer is checked in the page, a do-it by the server's check, and the model's
 * continuation is generated live.
 */

import type { ControlExplanation } from "./types";

const NO_REASON = "The code records no reason for this default.";
const RECORD = "server/modellab/courses/routes.py record_step; server/modellab/courses/progress.py record";

export const coursesControls = {
  "courses.exercise.check": {
    kind: "action",
    label: "Check",
    does: "Checks your answer here and says why it is right or not, then saves the result to your course progress in the lab: done, or kept for review if it was wrong.",
    undo: "Answer again at any time; a right answer in Review takes it off the review list. Storage, Other saved records deletes a whole course's progress.",
    connectsOut: false,
    source: `web/src/features/courses/exercises/shared.tsx CheckButton; ${RECORD}`,
  },
  "courses.exercise.save_again": {
    kind: "action",
    label: "Save it again",
    does: "Sends the same result to the lab once more, after saving it failed. Your answer is not checked again.",
    undo: "As for Check: answer again, or delete the course's progress under Storage.",
    connectsOut: false,
    source: `web/src/features/courses/exercises/shared.tsx Feedback; ${RECORD}`,
  },
  "courses.exercise.answer": {
    kind: "setting",
    label: "Your answer",
    short: "The number or word you think answers the question. Check compares it with the answer, within the tolerance the question states.",
    choices: [
      ["A number", "Written as 12, 0.25, 1,024 or a fraction such as 1/300. Anything else is refused with a line saying what to type."],
      ["A word", "Compared without regard to capitals, with each spelling the question accepts."],
    ],
    defaultValue: "Empty",
    defaultWhy: NO_REASON,
    range: "Up to 40 characters. Check stays unavailable while the box is empty or, for a number, holds something that is not one.",
    term: null,
    noTermReason: "A box for your own answer to a lesson's question, not a setting of the lab.",
    notMeasured: "Your own answer, not an amount the lab uses.",
    source: "web/src/features/courses/exercises/Fill.tsx Fill; web/src/features/courses/compute.ts parseNumber",
  },
  "courses.predict.guess": {
    kind: "setting",
    label: "Your prediction",
    short: "What you expect before the lab runs the real thing: a next token, a word of your question, or a number. It is set beside what happened and is never marked wrong.",
    choices: [
      ["A next token", "Compared with your model's twenty likeliest next tokens, by exact text, then ignoring spaces and capitals, then as the start of your guess."],
      ["A word of your question", "Compared with the words your saved word search used, ignoring capitals, and set beside how much each counted."],
      ["A number", "Compared with the count the lab works out from your tokeniser, your run or the lab's chat."],
    ],
    defaultValue: "Empty",
    defaultWhy: NO_REASON,
    range: "Up to 40 characters. Once you press Run it and compare, the box is kept as you typed it.",
    term: null,
    noTermReason: "A box for your own guess, not a setting of the lab.",
    notMeasured: "Your own guess, not an amount the lab uses.",
    source: "web/src/features/courses/exercises/Predict.tsx Predict",
  },
  "courses.predict.reveal": {
    kind: "action",
    label: "Run it and compare",
    does: "Keeps your prediction, then asks your own tokeniser or your newest run on this computer for the real answer and shows the two together. Saves the step as done in your course progress.",
    undo: "Nothing in the lab changes: the model and tokeniser are only read. Open the step again to predict again.",
    connectsOut: false,
    source: "web/src/features/courses/exercises/Predict.tsx Revealed; server/modellab/inspect/routes.py inspect; server/modellab/tokenisers/routes.py",
  },
  "courses.doit.check": {
    kind: "action",
    label: "Check my lab",
    does: "Asks the lab whether it now holds what this step asks for, such as a dataset, a tokeniser of the asked size, a finished run, a saved search or an agent run that passed. If it does, the step is saved as done; the lab checks again before saving.",
    undo: "The check only reads. Storage, Other saved records deletes a course's progress.",
    connectsOut: false,
    source: "web/src/features/courses/exercises/DoIt.tsx DoIt; server/modellab/courses/routes.py check_step; server/modellab/courses/checks.py",
  },
  "courses.encode.text": {
    kind: "setting",
    label: "Text to cut into tokens",
    short: "Text your own tokeniser cuts into tokens a quarter of a second after you stop typing; each piece is shown with its ID.",
    up: "Longer text makes more tokens; up to 200 characters here, and the tokeniser's own page takes more.",
    down: "Empty text sends nothing and shows no tokens.",
    defaultValue: "The step's example text",
    defaultWhy: `${NO_REASON} Observed, not a reason: each step starts the box with words its question is about.`,
    range: "0 to 200 characters in this box. The server refuses tokeniser text over its byte limit (GET /api/limits), far beyond 200 characters.",
    term: "Tokeniser",
    notMeasured: "Your own text, not an amount.",
    source: "web/src/features/courses/widgets/Encode.tsx Encode; web/src/features/tokenisers/queries.ts encodeQuery; server/modellab/tokenisers/routes.py",
  },
  "courses.continue.phrase": {
    kind: "setting",
    label: "Your phrase",
    short: "The text your newest run continues: it is cut into tokens with the run's own tokeniser and the model adds up to 40 tokens after it.",
    up: "A longer phrase gives the model more to read; past its context length only the last tokens are read.",
    down: "A short phrase leaves the model little to go on, so what it writes depends more on the picks than on your words.",
    defaultValue: "Keep the water",
    defaultWhy: `${NO_REASON} Observed, not a reason: the words come from the built-in sample, so a model trained on it has seen them.`,
    range: "1 to 120 characters; Continue my phrase stays unavailable while it is empty. The server refuses text over its byte limit (GET /api/limits).",
    term: "Prompt",
    notMeasured: "Your own words, not an amount.",
    source: "web/src/features/courses/widgets/Continue.tsx Continue; server/modellab/chat/routes.py",
  },
  "courses.continue.run": {
    kind: "action",
    label: "Continue my phrase",
    does: "Asks your newest run, on this computer, to add up to 40 tokens after your phrase, once at each temperature the step shows. Nothing is saved; the step is marked done when it has answered.",
    undo: "Nothing to undo: no file is written. Press it again for another continuation.",
    connectsOut: false,
    source: "web/src/features/courses/widgets/Continue.tsx Continue; web/src/features/explore/queries.ts generate; server/modellab/chat/routes.py",
  },
  "courses.paste.copy": {
    kind: "action",
    label: "Copy the text",
    does: "Puts the lesson's authored text on this device's clipboard, so you can paste it into Datasets' Paste text source. Nothing is sent to the lab.",
    undo: "Nothing in the lab changes. Whatever was on the clipboard before is replaced.",
    connectsOut: false,
    source: "web/src/features/courses/widgets/PasteText.tsx PasteText",
  },
  "courses.ollama.look": {
    kind: "action",
    label: "Look for Ollama on this computer",
    does: "Asks the Ollama service on this computer (its loopback address) for its version and installed models, and whether each lists tool calling, so the step can say whether a model run is possible here. It sends no task and generates nothing.",
    undo: "Nothing to undo: it only reads the list.",
    connectsOut: false,
    source: "web/src/features/courses/widgets/Ollama.tsx OllamaCheck; server/modellab/agents/routes.py connect; server/modellab/agents/ollama_tools.py AgentOllama.models",
  },
} as const satisfies Record<string, ControlExplanation>;
