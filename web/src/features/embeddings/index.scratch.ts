/**
 * The input evidence of an encoder run, for the runs screen. A narrow entry: it loads only
 * `scratchApi.ts`, so importing it moves no module between chunks of the build
 * (`src/importBoundaries.test.ts`, lab-9qy).
 */
export { inputEvidence } from "./scratchApi";
