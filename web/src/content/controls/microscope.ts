/**
 * Model microscope (`/microscope`): choosing saved weights, playback, protection, and
 * the views (prompt inspector, architecture, saved tensors, training data and targets,
 * token frequencies, embedding maps, training debugger).
 *
 * Each entry was written from the web and server code named in `source`. Every
 * microscope request goes to the lab's own server; none connects out of the computer.
 * Nothing on this screen changes a saved model: the server opens saved files to read.
 */

import type { ControlExplanation } from "./types";

const NO_REASON = "The code records no reason for this default.";
const READ_ONLY = "Nothing to undo: it only reads. The saved model and its files are unchanged.";
const STOP_UNDO = "Nothing to undo: nothing was saved. Run the request again to get the result.";

export const microscopeControls = {
  // Choose saved weights (MicroscopeScreen.tsx ChooseModel, RecordedMicroscope.tsx).
  "microscope.choose.run": {
    kind: "setting",
    label: "Training run",
    short: "Chooses which training run's saved weights the microscope opens. Only GPT runs open here; an encoder run links to its own inspector.",
    choices: [
      ["Choose a training run", "Nothing is opened. The stages are listed without a saved model."],
      ["A GPT run", "Opens one of its saved steps (the newest by default) and checks that saved file before any view reads it."],
      ["An encoder run", "Not opened here: the page links to the embedding inspector for that run instead."],
    ],
    defaultValue: "Choose a training run",
    defaultWhy: `${NO_REASON} Observed, not a reason: the address names no run until you pick one.`,
    range: "Every run the lab lists. A run whose saved files are on disconnected storage, or with a saved-weights operation still pending, is listed but not opened; the page says why. A run named in the address that no longer exists shows \"Requested run unavailable\".",
    term: "Run",
    notMeasured: "A choice of run, not an amount.",
    source: "web/src/features/microscope/MicroscopeScreen.tsx ChooseModel, OffOrMissing; web/src/api/queries.ts readOnlyRunsQuery",
  },
  "microscope.choose.step": {
    kind: "setting",
    label: "Saved step",
    short: "Chooses which saved copy of the weights to read: the model as it was after that many training updates. Step 0 is the starting weights.",
    choices: [
      ["An early step", "Weights close to their random start: predictions are near guesses."],
      ["A later step", "Weights after more updates. Comparing steps shows what training changed."],
    ],
    defaultValue: "The newest save of the run",
    defaultWhy: `${NO_REASON} Observed, not a reason: when the address names no step, the code picks the last saved step and writes it into the address (web/src/features/microscope/MicroscopeScreen.tsx SavedMicroscope), so later saves do not move it.`,
    range: "Only the steps this run saved, as full checkpoints or as snapshots. A step in the address that is not saved shows \"Requested step unavailable\". The server checks the file and its tokeniser before anything is read; the fingerprint it returns (the revision) is kept, so a later read of a changed file is refused.",
    term: "Checkpoint",
    notMeasured: "A choice of save, not an amount.",
    source: "web/src/features/microscope/MicroscopeScreen.tsx ChooseModel; web/src/features/microscope/modelState.ts observeStep; server/modellab/inspect/model_state_routes.py model_state",
  },
  "microscope.choose.compare": {
    kind: "setting",
    label: "Compare with",
    short: "Opens a second saved step of the same run beside the first, so each view shows the two saves' readings side by side.",
    choices: [
      ["No comparison", "Each view reads only the saved step chosen above."],
      ["Another saved step", "Each view sends this save as a second source too. Requests read two files, so they take longer."],
    ],
    defaultValue: "No comparison",
    defaultWhy: `${NO_REASON} Observed, not a reason: with none, each read opens one saved file.`,
    range: "Other saved steps of the same run. Unavailable until a valid saved step is chosen and the run has at least two saves. A step in the address that is no longer saved shows \"Requested comparison unavailable\".",
    term: "Checkpoint",
    notMeasured: "A choice of save, not an amount.",
    source: "web/src/features/microscope/MicroscopeScreen.tsx ChooseModel, SelectedWorkspace (compare)",
  },
  "microscope.recorded.compare": {
    kind: "setting",
    label: "Compare with",
    short: "Adds a second save (B) of the recorded reply's run. Save A stays fixed to the weights that wrote the recorded reply.",
    choices: [
      ["No comparison", "Only save A, the one that produced the recorded reply, is read."],
      ["Another saved step", "B reads the same input IDs. Its prediction answers a new question; the recorded choice stays with A."],
    ],
    defaultValue: "No comparison",
    defaultWhy: `${NO_REASON} Observed, not a reason: the recorded reply names only save A.`,
    range: "Other saved steps of the original run. Choosing one forgets the revisions remembered for this recorded view and reads again. To change A, leave the recorded reply.",
    term: "Checkpoint",
    notMeasured: "A choice of save, not an amount.",
    source: "web/src/features/microscope/RecordedMicroscope.tsx Active (selectComparison)",
  },
  "microscope.saved.refresh": {
    kind: "action",
    label: "Refresh saved steps",
    does: "Asks the lab's server for the list of runs and their saved steps again, in case a save has appeared or gone.",
    undo: READ_ONLY,
    connectsOut: false,
    source: "web/src/features/microscope/MicroscopeScreen.tsx OffOrMissing; web/src/features/microscope/RecordedMicroscope.tsx (catalogue.refetch)",
  },
  "microscope.saved.retry": {
    kind: "action",
    label: "Try selected save again",
    does: "Asks the server to check the same saved step again. The server reads one saved model at a time, so this is offered while an earlier read is still finishing.",
    undo: READ_ONLY,
    connectsOut: false,
    source: "web/src/features/microscope/MicroscopeScreen.tsx ObservationError (retry); server/modellab/inspect/model_state_routes.py model_state",
  },
  "microscope.saved.reopen": {
    kind: "action",
    label: "Reopen step",
    does: "Forgets the fingerprint (revision) remembered for this saved step and has the server check its current file again, so the views read the file as it is now.",
    undo: "Nothing is changed on disk. If the file changed, the earlier version's readings cannot be brought back.",
    connectsOut: false,
    source: "web/src/features/microscope/MicroscopeScreen.tsx VerifiedWorkspace reopen, SavedMicroscope change; web/src/features/microscope/timeline/savedFrames.ts FrameHistory.open, reopenExtra",
  },
  "microscope.saved.verify": {
    kind: "action",
    label: "Verify saved state again",
    does: "Has the server open and check this saved step again: the file, its tokeniser and the architecture it describes. Pauses playback first.",
    undo: READ_ONLY,
    connectsOut: false,
    source: "web/src/features/microscope/SavedState.tsx SavedState; web/src/features/microscope/modelState.ts observeStep",
  },
  "microscope.protection.protect": {
    kind: "action",
    label: "Protect these saved steps",
    does: "Asks the server to keep the saved steps open here from being removed by the run's saved-file limit (checkpoint retention) while this tab is active. The protection lasts 90 seconds, renewed every 30 seconds while you use the page, and at most 10 minutes from pressing.",
    undo: "Press Release protection, or leave the page or let it lapse. Protection only delays removal; it changes no file.",
    connectsOut: false,
    source: "web/src/features/microscope/SavedSourceProtection.tsx protect; server/modellab/training/retention_browser.py acquire, renew (_LEASE_SECONDS, _ENGAGEMENT_SECONDS); server/modellab/training/checkpoint_retention.py plan_retention",
  },
  "microscope.protection.release": {
    kind: "action",
    label: "Release protection",
    does: "Stops the check or gives the protection back at once, so these saves follow the run's saved-file limit again.",
    undo: "Press Protect these saved steps again. A save removed in the meantime cannot be brought back.",
    connectsOut: false,
    source: "web/src/features/microscope/SavedSourceProtection.tsx discard; server/modellab/training/retention_browser.py release",
  },
  "microscope.playback.play": {
    kind: "action",
    label: "Play saved steps",
    does: "Moves through the saved steps in order, about one every 0.9 seconds once each is read, re-reading the open view at each save. Up to 120 saves per group. Press again to pause.",
    undo: "Pause stops at the save shown. Nothing is saved or changed.",
    connectsOut: false,
    source: "web/src/features/microscope/MicroscopeScreen.tsx pauseOrPlay; web/src/features/microscope/timeline/useSavedPlayback.ts (FRAME_MS); web/src/features/microscope/timeline/savedFrames.ts MAX_PLAYBACK_SAVES",
  },
  "microscope.playback.timeline": {
    kind: "setting",
    label: "Saved step timeline",
    short: "Moves the selected saved step along the run's saves, one save per notch. The open view reads the save you stop on.",
    up: "A later save: the weights after more training updates.",
    down: "An earlier save: the weights after fewer updates.",
    defaultValue: "The saved step chosen above",
    defaultWhy: "It shows the same save as the Saved step chooser (web/src/features/microscope/MicroscopeScreen.tsx, the comment above useImperativeHandle: both enter the same verified workspace).",
    range: "From the run's first save to its last, every save listed. Play moves through at most 120 of them at a time. Steps between two saves have no weights, so the timeline jumps over them and says which updates are missing.",
    term: "Checkpoint",
    notMeasured: "A position in the run, not an amount.",
    source: "web/src/features/microscope/timeline/SavedPlayback.tsx SavedPlayback; web/src/features/microscope/timeline/savedFrames.ts playbackSteps",
  },
} as const satisfies Record<string, ControlExplanation>;
