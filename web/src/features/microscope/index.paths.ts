/**
 * The microscope's addresses, for other features that link to it. A narrow entry: it loads
 * only `paths.ts`, so importing it moves no module between chunks of the build
 * (`src/importBoundaries.test.ts`, lab-ne4).
 */
export { microscopePath, microscopeSearch, readMicroscopeRoute, readSavedModelFormat } from "./paths";
export type { MicroscopeRoute } from "./paths";
