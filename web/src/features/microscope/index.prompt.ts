/**
 * Asking a saved model about a prompt and laying out its pieces, for other features. A narrow
 * entry: it loads only `prompt/promptApi.ts` and `prompt/promptPieces.ts`
 * (`src/importBoundaries.test.ts`, lab-ne4).
 */
export { generatePrompt, isStalePromptSource, observePrompt, scoreMatched } from "./prompt/promptApi";
export type { MatchedScore, PromptObservation, PromptRequest, PromptView } from "./prompt/promptApi";
export { describePiece, piecesForStrip } from "./prompt/promptPieces";
