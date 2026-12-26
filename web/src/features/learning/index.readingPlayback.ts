/**
 * The step-by-step reading control of a lesson. A narrow entry: it loads only
 * `ReadingPlayback.tsx`, so importing it moves no module between chunks of the build
 * (`src/importBoundaries.test.ts`, lab-9qy). That chunk holds `ReadingPlayback.tsx` alone, as
 * before; the build names its file after this entry.
 */
export { ReadingPlayback } from "./ReadingPlayback";
