/**
 * The phrase a training lesson keeps for its run, for the lesson's result. A narrow entry: it
 * loads only `lessonPhrase.ts`, so importing it moves no module between chunks of the build
 * (`src/importBoundaries.test.ts`, lab-9qy).
 */
export { readLessonPhrase } from "./lessonPhrase";
