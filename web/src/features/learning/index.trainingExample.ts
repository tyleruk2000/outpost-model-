/**
 * A training example and the name of one of its pieces. A narrow entry: it loads only
 * `TrainingExample.tsx`, so importing it moves no module between chunks of the build
 * (`src/importBoundaries.test.ts`, lab-9qy). That chunk holds `TrainingExample.tsx` alone, as
 * before; the build names its file after this entry.
 */
export { pieceName, TrainingExample } from "./TrainingExample";
