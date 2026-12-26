/**
 * What the follow lesson reads about one saved step: a captured step and its replay, the
 * next-token targets and the list of tensors. A narrow entry: it loads only
 * `debugger/debuggerApi.ts`, `debugger/CapturedReplay.tsx`, `targets/targetsApi.ts`,
 * `targets/TargetReadout.tsx` and `tensors/tensorApi.ts`, so importing it moves no module
 * between chunks of the build (`src/importBoundaries.test.ts`, lab-ne4).
 */
export { cancelCapture, readCapture, startCapture } from "./debugger/debuggerApi";
export { CapturedReplay, CaptureStageData } from "./debugger/CapturedReplay";
export { readTargets } from "./targets/targetsApi";
export type { TargetData, TargetSelection } from "./targets/targetsApi";
export { TargetReadout } from "./targets/TargetReadout";
export { readCatalogue } from "./tensors/tensorApi";
