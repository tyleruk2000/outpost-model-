/**
 * What other parts of the app use from the embeddings feature. Another feature imports
 * from here, never from a file inside this folder (`src/importBoundaries.test.ts`).
 */
export { FitSummary } from "./FitSummary";
export { EvidenceText, GradeLabel } from "./Grades";
export { MiniLMPreparation } from "./MiniLMPreparation";
export { MiniLMSetup } from "./MiniLMSetup";
export { SplitChart, passageTitle } from "./Passages";
export { catalogueKey, corpusApi, volatileReads } from "./api";
export type { Detail, Summary } from "./api";
export { prepareEvidencePath } from "./evidenceLinks";
export { isEncoderRun } from "./minilmApi";
export { evaluateEncoderPath, inspectEncoderPath } from "./scratchLinks";
