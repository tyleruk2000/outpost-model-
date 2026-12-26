/**
 * Whether a run trains an encoder, and the MiniLM requests, for the runs, explore, microscope and
 * train screens. A narrow entry: it loads only `minilmApi.ts`, so importing it moves no module
 * between chunks of the build (`src/importBoundaries.test.ts`, lab-9qy). `runs/savedComparison.ts`,
 * which is in the entry chunk, imports `minilmApi.ts` itself: through this entry the module left
 * the entry chunk for one of its own.
 */
export { isEncoderRun, miniLMApi, miniLMInput, miniLMSetupQuery } from "./minilmApi";
