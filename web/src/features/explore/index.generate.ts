/**
 * Generating text from a saved step, for the course widgets. A narrow entry: it loads only
 * `queries.ts`, so importing it moves no module between chunks of the build
 * (`src/importBoundaries.test.ts`, lab-9qy).
 */
export { generate } from "./queries";
