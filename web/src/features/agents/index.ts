/**
 * What other parts of the app use from the agents feature. Another feature imports
 * from here, never from a file inside this folder (`src/importBoundaries.test.ts`).
 */
export { PageMock } from "./BrowserTab";
export { useRun } from "./api";
export type { BrowserRecord, Connection, Overview, PageView, RunSummary } from "./api";
export { itemsWords, pounds, productNames } from "./shopWords";
