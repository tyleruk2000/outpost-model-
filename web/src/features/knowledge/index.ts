/**
 * What other parts of the app use from the knowledge feature. Another feature imports
 * from here, never from a file inside this folder (`src/importBoundaries.test.ts`).
 */
export { knowledgeEncoderPath } from "./api";
export type { Catalogue, SearchReceipt, Snapshot } from "./types";
