/**
 * What other parts of the app use from the recorder feature. Another feature imports
 * from here, never from a file inside this folder (`src/importBoundaries.test.ts`).
 */
export { useDetail } from "./queries";
export type { RecorderStatus } from "./types";
