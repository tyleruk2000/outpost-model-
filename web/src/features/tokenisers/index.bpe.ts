/**
 * Byte-pair encoding's bytes and chunks, for the tokeniser lesson. A narrow entry: it loads only
 * `bpe.ts`, so importing it moves no module between chunks of the build
 * (`src/importBoundaries.test.ts`, lab-9qy).
 */
export { BYTE_COUNT, bytesText, chunks, tokenBytes } from "./bpe";
