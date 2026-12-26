/**
 * What other parts of the app use from the outpostChat feature. Another feature imports
 * from here, never from a file inside this folder (`src/importBoundaries.test.ts`).
 */
export { CompareView } from "./CompareView";
export { ContextView } from "./ContextView";
export type { ContextPart, PartKind } from "./types";
