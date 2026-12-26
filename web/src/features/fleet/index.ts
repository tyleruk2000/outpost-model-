/**
 * What other parts of the app use from the fleet feature. Another feature imports
 * from here, never from a file inside this folder (`src/importBoundaries.test.ts`).
 */
export { shown, when } from "./MachineCard";
export { machinesQuery } from "./api";
