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
