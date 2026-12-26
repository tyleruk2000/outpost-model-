/**
 * A run's hardware, layer and timing panels, for the microscope's training measurements. A
 * narrow entry: it loads only `Hardware.tsx`, `LayerStats.tsx` and `WhereTimeGoes.tsx`, which
 * its one importer uses together (`src/importBoundaries.test.ts`, lab-ne4).
 */
export { Hardware } from "./Hardware";
export { LayerStats } from "./LayerStats";
export { WhereTimeGoes } from "./WhereTimeGoes";
