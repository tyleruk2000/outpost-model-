/**
 * What other parts of the app use from the tokenisers feature. Another feature imports
 * from here, never from a file inside this folder (`src/importBoundaries.test.ts`).
 */
export { HighlightedText } from "./TokeniserOrigin";
// Types only: an import of a type is erased from the build, so it moves no module between chunks.
export type { EncodedOriginPick, InputSpan, RuleIndex, SourceExcerpt, SourcePage, SourceSplit } from "./tokeniserOriginModel";
