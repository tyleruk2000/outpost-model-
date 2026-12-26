/**
 * What other parts of the app use from the microscope feature. Another feature imports
 * from here, never from a file inside this folder (`src/importBoundaries.test.ts`).
 */
export { OperationReadout } from "./architecture/OperationReadout";
export { PromptGenerate } from "./prompt/PromptGenerate";
export { PromptReadout } from "./prompt/PromptReadout";
export { MicroscopeSelectionContext, canReadSavedEvidence } from "./selection";
export type { MicroscopeSelection } from "./selection";
export { TensorPanel } from "./tensors/TensorPanel";
// Types only: an import of a type is erased from the build, so it moves no module between chunks.
export type { CaptureRecord, CapturedStep, Prediction, Probe } from "./debugger/debuggerApi";
export type { ModelManifest, SavedArchitecture, SavedObservation } from "./modelState";
export type { MicroscopeRoute } from "./paths";
export type { MatchedScore, Piece, PromptGeneration, PromptInput, PromptObservation, PromptRequest, PromptView } from "./prompt/promptApi";
export type { TargetData, TargetRow, TargetSelection } from "./targets/targetsApi";
export type { TensorCatalogue } from "./tensors/tensorApi";
