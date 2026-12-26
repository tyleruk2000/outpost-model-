/**
 * How a token's pieces are shown and where a piece came from, for the data viewer and the
 * microscope. A narrow entry: it loads only `tokeniserOriginModel.ts`, so importing it moves no
 * module between chunks of the build (`src/importBoundaries.test.ts`, lab-9qy).
 */
export { byteHex, displayPiece, documentLabel, pieceCaption, pieceIsPartial } from "./tokeniserOriginModel";
