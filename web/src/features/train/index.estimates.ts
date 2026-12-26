/**
 * A rough duration in words, for the runs and microscope screens. A narrow entry: it loads only
 * `estimateHelpers.ts`, so importing it moves no module between chunks of the build
 * (`src/importBoundaries.test.ts`, lab-9qy).
 */
export { roughDuration } from "./estimateHelpers";
