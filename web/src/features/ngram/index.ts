/**
 * What other parts of the app use from the ngram feature. Another feature imports
 * from here, never from a file inside this folder (`src/importBoundaries.test.ts`).
 */
export { modelQuery } from "./api";
export type { Evidence, Model } from "./api";
