/**
 * The scatter of token positions, for the run's timeline map. A narrow entry: it loads only
 * `VocabMap.tsx`, so importing it moves no module between chunks of the build
 * (`src/importBoundaries.test.ts`, lab-9qy).
 */
export { boundsOf, VocabScatter } from "./VocabMap";
