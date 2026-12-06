/**
 * Shared lesson controls (`features/learning`), drawn on Follow a training step
 * (`/learn/follow`), the tiny laboratory (`/tiny-laboratory`) and the microscope. All of
 * them work in the browser only: none sends anything to the server or saves anything.
 */

import type { ControlExplanation } from "./types";

const NO_REASON = "The code records no reason for this default.";

export const learningControls = {
  "learning.playback.seconds": {
    kind: "setting",
    label: "Time per lesson",
    short: "How long the page waits on each lesson before moving to the next one while lessons play. It only turns pages that are already open; nothing is computed or fetched.",
    up: "More time to read each lesson before it moves on.",
    down: "Lessons move on sooner, so there is less time to read each one.",
    defaultValue: "5 seconds",
    defaultWhy: `${NO_REASON}`,
    range: "2, 5, 10 or 20 seconds. Changing it, or moving to another lesson yourself, starts the wait again from zero. Playing stops on the last lesson.",
    term: null,
    noTermReason: "A reading pace for these pages, not a model or training setting.",
    notMeasured: "A reading pace you choose; there is nothing to measure.",
    source: "web/src/features/learning/ReadingPlayback.tsx ReadingPlayback",
  },
  "learning.playback.play": {
    kind: "action",
    label: "Play lessons",
    does: "Starts, or pauses, a timer in this page that moves to the next lesson after each Time per lesson. While lessons play the button shows as pressed. It stops by itself on the last lesson.",
    undo: "Press Play lessons again to pause, then go back to any lesson; nothing is saved.",
    connectsOut: false,
    source: "web/src/features/learning/ReadingPlayback.tsx ReadingPlayback",
  },
  "learning.playback.restart": {
    kind: "action",
    label: "Restart reading",
    does: "Stops playing and goes back to the first lesson.",
    undo: "Move to any lesson again; nothing is saved or lost.",
    connectsOut: false,
    source: "web/src/features/learning/ReadingPlayback.tsx ReadingPlayback",
  },
  "learning.stages.seconds": {
    kind: "setting",
    label: "Time per stage",
    short: "How long Follow one example waits on each stage before turning to the next while stages play. It only turns stages already open; nothing is computed or fetched.",
    up: "More time to read each stage before it moves on.",
    down: "Stages move on sooner, so there is less time to read each one.",
    defaultValue: "5 seconds",
    defaultWhy: `${NO_REASON}`,
    range: "2, 5, 10 or 20 seconds. Changing it, or moving to another stage yourself, starts the wait again from zero. Playing stops on the last stage.",
    term: null,
    noTermReason: "A reading pace for these pages, not a model or training setting.",
    notMeasured: "A reading pace you choose; there is nothing to measure.",
    source: "web/src/features/learning/ReadingPlayback.tsx ReadingPlayback",
  },
  "learning.stages.play": {
    kind: "action",
    label: "Play stages",
    does: "Starts, or pauses, a timer in this page that turns to the next stage after each Time per stage. While stages play the button shows as pressed. It stops by itself on the last stage.",
    undo: "Press Play stages again to pause, then go back to any stage; nothing is saved.",
    connectsOut: false,
    source: "web/src/features/learning/ReadingPlayback.tsx ReadingPlayback",
  },
  "learning.stages.restart": {
    kind: "action",
    label: "Restart reading",
    does: "Stops playing and goes back to stage 1.",
    undo: "Move to any stage again; nothing is saved or lost.",
    connectsOut: false,
    source: "web/src/features/learning/ReadingPlayback.tsx ReadingPlayback",
  },
  "learning.example.guess": {
    kind: "setting",
    label: "Your choice",
    short: "Your guess at the piece that follows the selected one in this training window. On reveal it is compared with the training target, which is the next piece of the same text.",
    choices: [
      ["Choose a piece", "No guess: revealing shows the answer without saying whether you matched it."],
      ["A piece", "On reveal the page says whether your choice matches the next piece. Changing it hides the answer again."],
    ],
    defaultValue: "Choose a piece",
    defaultWhy: `${NO_REASON} Observed, not a reason: with nothing chosen, the answer is not hinted at before you guess.`,
    range: "Only the different pieces that appear in this window, each once. The guess stays in this page; it is not saved and does not change the model.",
    term: "Target",
    notMeasured: "A guess for practice; nothing is recorded.",
    source: "web/src/features/learning/TrainingExample.tsx TrainingExample",
  },
} as const satisfies Record<string, ControlExplanation>;
