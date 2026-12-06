/**
 * Coding laboratory (`/coding-laboratory`, and the helper's own page): the Python
 * editor and the runner that executes it in a disposable Docker container. Written
 * from `web/src/features/coding-laboratory/CodingLaboratory.tsx`, the runner in
 * `server/modellab/coding_laboratory/` and the program inside the container,
 * `runtime/coding-laboratory/worker.py`.
 */

import type { ControlExplanation } from "./types";

const NO_REASON = "The code records no reason for this default.";
const CONTAINER = "Each run gets a new container from the local image modellab-coding:1 with no network, a read-only file system, 1 CPU, 1 GiB of memory, 64 processes and 32 MiB of temporary files (server/modellab/coding_laboratory/session.py container_arguments). It is closed after 3 minutes, paused time included, or after 128 KiB of output.";

export const codingLaboratoryControls = {
  "coding-laboratory.runner.key": {
    kind: "setting",
    label: "Local session key",
    short: "The key printed in the terminal when the runner started: \"Coding runner key\" when Model lab started it (MODELLAB_CODING_RUNNER=1), or \"Local session key\" when the coding helper runs on its own. Every runner command carries it, and the runner refuses commands whose key differs.",
    choices: [
      ["The printed key", "Unlock runner succeeds and the Run and Debug buttons appear."],
      ["Any other text", "Refused: in Model lab \"Enter the current runner key printed on the lab computer.\", on the helper's own page \"Enter the key printed by the local launcher.\" If a later command is refused (HTTP 403), the page forgets the key and asks again."],
    ],
    defaultValue: "Empty",
    defaultWhy: `${NO_REASON} Observed, not a reason: the page never fills the key in; it is only in the terminal on the lab's computer.`,
    range: "Spaces at either end are removed and an empty key cannot be sent. A new key is made at every start (secrets.token_urlsafe(32), 43 characters), so a key from an earlier start is refused. The runner also refuses any address it was not started for, whatever the key; by default only 127.0.0.1. Unlike the access token, refused keys are not counted or slowed down.",
    term: null,
    noTermReason: "The lab's own key for its runner. It is separate from the access token used for network mode.",
    notMeasured: "A secret to type, not an amount.",
    source: "web/src/features/coding-laboratory/CodingLaboratory.tsx unlock, control; server/modellab/coding_laboratory/bridge.py Bridge.admit; server/modellab/coding_laboratory/launcher.py launch_runner",
  },
  "coding-laboratory.runner.unlock": {
    kind: "action",
    label: "Unlock runner",
    does: "Sends the key to the lab's runner and, if it matches, shows the Run and Debug buttons. It runs no Python and starts no container.",
    undo: "Nothing to undo. Reloading the page forgets the key.",
    connectsOut: false,
    source: "web/src/features/coding-laboratory/CodingLaboratory.tsx unlock; server/modellab/coding_laboratory/bridge.py control",
  },
  "coding-laboratory.editor.download": {
    kind: "action",
    label: "Download Python file",
    does: "Saves the editor's current text as experiment.py through your browser's download. The file is made in this page; nothing is sent to the lab.",
    undo: "Delete the downloaded file. The editor is not changed.",
    connectsOut: false,
    source: "web/src/features/coding-laboratory/CodingLaboratory.tsx download",
  },
  "coding-laboratory.editor.bring_back": {
    kind: "action",
    label: "Bring back the previous text",
    does: "Puts back the editor text that the last opened file replaced. The text on screen is kept in its place, so pressing it again swaps back. It clears the breakpoints, the output and the paused values, as any edit does.",
    undo: "Press it again: the two texts swap back. Both are kept only while this page is open.",
    connectsOut: false,
    source: "web/src/features/coding-laboratory/CodingLaboratory.tsx CodingLaboratory (replaced)",
  },
  "coding-laboratory.editor.source": {
    kind: "setting",
    label: "Experiment Python source",
    short: "The Python program that Run Python and Debug Python send to the runner. Any edit clears the breakpoints, the paused line and the output.",
    choices: [
      ["Python of up to 32 KiB", "Sent as typed when you press Run Python or Debug Python; Python reports any error when it runs."],
      ["Longer source", "The runner refuses it (server/modellab/coding_laboratory/commands.py Run, at most 32,768 bytes)."],
    ],
    defaultValue: "The bundled tiny_model.py",
    defaultWhy: `${NO_REASON} Observed, not a reason: the walkthrough on this page (web/src/features/coding-laboratory/CodingLaboratory.tsx ExerciseWalkthrough) describes the bundled tiny_model.py.`,
    range: "Any text, edited in the page; it is not checked while you type. Run Python and Debug Python stay disabled while it holds only white space, and the runner refuses source over 32,768 bytes. Read-only while a run is open or a file is being opened.",
    term: null,
    noTermReason: "The program's source code has no special name in this lab.",
    notMeasured: "Text to run, not an amount.",
    source: "web/src/features/coding-laboratory/PythonEditor.tsx; web/src/features/coding-laboratory/CodingLaboratory.tsx edit; server/modellab/coding_laboratory/commands.py Run",
  },
  "coding-laboratory.editor.open": {
    kind: "setting",
    label: "Open Python file",
    short: "Reads a Python file from this computer into the editor, replacing all of its text. The file is read in the browser and is not sent anywhere until you run it.",
    choices: [
      ["A file of up to 32 KiB", "Replaces the editor's text and clears the breakpoints, the output and the paused values. The replaced text is kept on the page: Bring back the previous text puts it back while the page stays open."],
      ["A larger file", "Refused with \"Open a Python file of up to 32 KiB.\" The editor keeps its text."],
    ],
    defaultValue: "No file: the editor starts with the bundled tiny_model.py",
    defaultWhy: `${NO_REASON} Observed, not a reason: the walkthrough on this page (web/src/features/coding-laboratory/CodingLaboratory.tsx ExerciseWalkthrough) describes the bundled tiny_model.py.`,
    range: "The file chooser offers .py and plain-text files, but the page does not check the type: any file up to 32,768 bytes is read as text (the runner refuses longer source too, server/modellab/coding_laboratory/commands.py Run). Disabled while a run is open. The contents are not checked when opened; Python reports any error when it runs.",
    term: null,
    noTermReason: "Opening a file has no special name.",
    notMeasured: "A choice of file, not an amount.",
    source: "web/src/features/coding-laboratory/CodingLaboratory.tsx CodingLaboratory (the file input) and edit",
  },
  "coding-laboratory.editor.breakpoint_line": {
    kind: "setting",
    label: "Breakpoint line",
    short: "The line number that Toggle breakpoint adds or removes. Debug Python pauses before running a line with a breakpoint.",
    up: "A later line in the file.",
    down: "An earlier line, down to line 1.",
    defaultValue: "1",
    defaultWhy: `${NO_REASON}`,
    range: "A whole number from 1 to the number of lines in the editor, and at most 32 breakpoints; the page refuses anything else (\"Choose a line inside this file.\", \"Use up to 32 breakpoints.\"). A line with no Python statement (blank, a comment) is accepted here but makes Debug stop with \"Line N has no executable Python statement.\" Lines are counted as the runner counts them (Python's splitlines), so the empty line after a final line break is not a line and is refused here. Editing the code clears every breakpoint.",
    term: "Breakpoint",
    notMeasured: "A position in the file, not an amount.",
    source: "web/src/features/coding-laboratory/CodingLaboratory.tsx toggle; server/modellab/coding_laboratory/commands.py fields; runtime/coding-laboratory/worker.py main",
  },
  "coding-laboratory.editor.toggle_breakpoint": {
    kind: "action",
    label: "Toggle breakpoint",
    does: "Adds a breakpoint at Breakpoint line, or removes it if that line has one. Clicking a line number in the margin does the same.",
    undo: "Press it again on the same line. Breakpoints live in this page until you edit the code, which clears them.",
    connectsOut: false,
    source: "web/src/features/coding-laboratory/CodingLaboratory.tsx toggle",
  },
  "coding-laboratory.runner.run": {
    kind: "action",
    label: "Run Python",
    does: `Sends the editor's text to the lab, which runs it from start to end in a new container and shows what it printed. Breakpoints do not pause it, but they are still sent and checked: one on the empty line after a final line break makes the runner refuse the run (\"Check the session, source and breakpoints.\"). ${CONTAINER}`,
    undo: "Nothing is saved: the container and its files are removed when the run ends. Anything the code printed stays in Output until the next run.",
    connectsOut: false,
    source: "web/src/features/coding-laboratory/CodingLaboratory.tsx execute; server/modellab/coding_laboratory/helper.py command; server/modellab/coding_laboratory/session.py",
  },
  "coding-laboratory.runner.debug": {
    kind: "action",
    label: "Debug Python",
    does: `Runs the editor's text under Python's debugger (pdb) in a new container. It pauses before the first statement and at each breakpoint, and shows up to 32 of the paused function's variables whose names do not start with _ and whose values are Python numbers, text, True/False, None or PyTorch tensors (the first 16 cells of a tensor; text cut to 512 bytes). Lists, dictionaries, NumPy arrays and other objects are not shown. ${CONTAINER}`,
    undo: "Nothing is saved. Stop ends the run and removes the container.",
    connectsOut: false,
    source: "web/src/features/coding-laboratory/CodingLaboratory.tsx execute; runtime/coding-laboratory/worker.py LessonDebugger",
  },
  "coding-laboratory.runner.step_into": {
    kind: "action",
    label: "Step into",
    does: "Runs the highlighted line and pauses at the next line that runs in your file, inside a function it calls if that function is in your file (pdb's step). Code from other files, such as PyTorch, runs without pausing.",
    undo: "Python cannot run backwards. To see a line again, Stop and debug from the start.",
    connectsOut: false,
    source: "runtime/coding-laboratory/worker.py LessonDebugger.interaction; web/src/features/coding-laboratory/CodingLaboratory.tsx execute",
  },
  "coding-laboratory.runner.step_over": {
    kind: "action",
    label: "Step over",
    does: "Runs the highlighted line, including any function it calls, and pauses at the next line of the same function (pdb's next). If a breakpoint is reached inside a called function, it pauses there first. If the function ends, it pauses at the next line of your file that runs after it returns.",
    undo: "Python cannot run backwards. To see a line again, Stop and debug from the start.",
    connectsOut: false,
    source: "runtime/coding-laboratory/worker.py LessonDebugger.interaction; web/src/features/coding-laboratory/CodingLaboratory.tsx execute",
  },
  "coding-laboratory.runner.continue": {
    kind: "action",
    label: "Continue",
    does: "Runs on until the next breakpoint, or to the end of the file if there is none (pdb's continue).",
    undo: "Python cannot run backwards. To see a line again, Stop and debug from the start.",
    connectsOut: false,
    source: "runtime/coding-laboratory/worker.py LessonDebugger.interaction; web/src/features/coding-laboratory/CodingLaboratory.tsx execute",
  },
  "coding-laboratory.runner.stop": {
    kind: "action",
    label: "Stop",
    does: "Ends the open run: the lab stops its container and removes it with its working files. If a Run or step request for this run is still on its way and the runner answers \"Start a new session for this editor.\", the page tries again, waiting 0.15 seconds between tries, for up to 15 seconds; any other failure is shown at once with \"Stop was not confirmed. You can retry Stop.\"",
    undo: "Cannot be undone. The editor's text is kept, so you can run again from the start.",
    connectsOut: false,
    source: "web/src/features/coding-laboratory/CodingLaboratory.tsx stop; server/modellab/coding_laboratory/helper.py command; server/modellab/coding_laboratory/session.py Session.close",
  },
} as const satisfies Record<string, ControlExplanation>;
