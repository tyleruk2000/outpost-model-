import { accessRequired, sessionGeneration } from "../../api/accessSession";
import type { SavedObservation } from "../microscope/modelState";
import type { TargetData } from "../microscope/targets/targetsApi";
import type { CapturedStep, Probe } from "../microscope/debugger/debuggerApi";
import type { TensorCatalogue } from "../microscope/tensors/tensorApi";
import type { PromptObservation, PromptGeneration } from "../microscope/prompt/promptApi";

import type { ReadingMode } from "../learning/ReadingModes";

export const LESSON_TTL = 15 * 60 * 1000;
export type Lesson = Readonly<{
  observation: SavedObservation; targets: TargetData; expires: number; access: number;
  inputVersion?: number; readingMode?: ReadingMode; pinned?: { row: number; position: number; token: number; target: number; probability?: number; origin: string };
  stage: number; depth: "beginner" | "technical" | "developer";
  row: number; position: number; layer: number; head: number; consentScope?: string;
  capture?: CapturedStep; prompt?: PromptObservation; generation?: PromptGeneration;
  previousCapture?: CapturedStep; probeDraft?: Probe; catalogue?: TensorCatalogue;
}>;
type Changes = Partial<Omit<Lesson, "observation" | "targets" | "expires" | "access">>;
let current: Lesson | null = null;
let expiry: ReturnType<typeof setTimeout> | undefined;
const listeners = new Set<() => void>();
function notify() { for (const listener of listeners) listener(); }

/** The lesson has no persistent browser storage and never writes its source files. */
export function clearLesson() {
  clearTimeout(expiry); expiry = undefined;
  if (typeof window !== "undefined") window.removeEventListener("pagehide", clearLesson);
  if (current === null) return;
  current = null; notify();
}
export function readLesson(now = Date.now()): Lesson | null {
  return current && now < current.expires && !accessRequired() && current.access === sessionGeneration() ? current : null;
}
export function subscribeLesson(listener: () => void) {
  listeners.add(listener);
  return () => { listeners.delete(listener); };
}
export function createLesson(observation: SavedObservation, targets: TargetData, now = Date.now(), consentScope?: string) {
  const source = observation.selection;
  if (targets.source.run_id !== source.runId || targets.source.step !== source.step ||
      targets.source.revision !== source.revision || targets.tokeniser.sha256 !== observation.manifest.tokeniser.sha256 ||
      targets.dataset?.split_text_match === false || !targets.rows[0]?.inputs.length) {
    throw new Error("These training inputs do not match the selected saved model. Choose a verified training window.");
  }
  clearTimeout(expiry);
  current = Object.freeze({ observation, targets, expires: now + LESSON_TTL, access: sessionGeneration(),
    stage: 0, depth: "beginner", consentScope, row: 0, position: 0, layer: 0, head: 0 });
  expiry = setTimeout(clearLesson, LESSON_TTL);
  window.addEventListener("pagehide", clearLesson);
  notify();
  return current;
}
export function changeLesson(changes: Changes, now = Date.now()) {
  const value = readLesson(now);
  if (!value) { clearLesson(); return; }
  current = Object.freeze({ ...value, ...changes }); notify();
}

export function sameLesson(value: Lesson) {
  const active = readLesson();
  return active?.observation === value.observation && active.row === value.row && active.position === value.position
    && active.layer === value.layer && active.head === value.head && active.inputVersion === value.inputVersion;
}

/** Changing the chosen token keeps the previous recording explicitly separate. */
export function selectLessonInput(changes: { row?: number; position: number }) {
  const value = readLesson();
  if (!value) return;
  const row = value.targets.rows[changes.row ?? value.row];
  if (!row || !Number.isInteger(changes.position) || changes.position < 0 || changes.position >= row.inputs.length) return;
  if ((changes.row ?? value.row) === value.row && changes.position === value.position) return;
  changeLesson({ ...changes, inputVersion:(value.inputVersion ?? 0)+1, previousCapture: value.capture ?? value.previousCapture,
    capture: undefined, prompt: undefined, generation: changes.row !== undefined ? undefined : value.generation,
    probeDraft: undefined });
}
