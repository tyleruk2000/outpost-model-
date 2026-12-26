/**
 * The dependency direction of docs/architecture.md, "The web app's layers": features
 * use the shared layers (`api`, `components`, `content`, `app`); a shared layer never
 * uses a feature; and one feature uses another only through that feature's `index.ts`.
 *
 * Read from the source text by `test/importGraph.ts`. The cases below were left on
 * purpose, each with its reason (lab-hhq.15). A new case fails the first test, and a
 * listed case that no longer occurs fails the second, so take it off the list. A case
 * names the importing area and the imported file: another file in the same area that
 * imports the same file is covered by it and is not caught.
 */
import { dirname } from "node:path";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";
import { areaOf, importGraph, isFeature, isFeatureIndex, SHARED_LAYERS, type Edge } from "./test/importGraph";

const SRC = dirname(fileURLToPath(import.meta.url));

/** `<importing area> -> <imported file>`, grouped by why each was left. */
const LEFT: Record<string, readonly string[]> = {
  // The app shell (app/Layout.tsx) shows the access page, the lesson guard and the first-steps
  // strip, clears the follow lesson and the chat hand-off when access is required, and keeps a
  // chat hand-off only on its own page. The shell composes features, as the route table does.
  shell: [
    "app -> features/access/AccessPage.tsx",
    "app -> features/chat/chatHandoff.ts",
    "app -> features/follow/LessonGuard.tsx",
    "app -> features/follow/session.ts",
    "app -> features/start/JourneyStrip.tsx",
  ],
  // A shared layer's test that renders or checks a feature: the shell with real screens, the
  // chart width with the vocabulary map, the course content against the widget kinds and the Hub
  // lesson's excerpts against its recorded reply.
  sharedTests: [
    "app -> features/datasets/DatasetsScreen.tsx",
    "app -> features/map/layers.ts",
    "app -> features/runs/RunsScreen.tsx",
    "app -> features/start/StartScreen.tsx",
    "app -> features/tokenisers/TokenisersScreen.tsx",
    "components -> features/explore/VocabMap.tsx",
    "content -> features/courses/widgetKinds.ts",
    "content -> features/hubLesson/fixtures/status.json",
  ],
  // A feature's screen uses class names from another feature's stylesheet, so it imports that
  // stylesheet. Through an index, every importer of the index would load it.
  css: [
    "features/courses -> features/agents/agents.css",
    "features/fineTuning -> features/runs/runs.css",
    "features/follow -> features/microscope/debugger/debugger.css",
    "features/follow -> features/microscope/targets/targets.css",
    "features/microscope -> features/follow/follow.css",
    "features/microscope -> features/runs/runs.css",
    "features/recorder -> features/guides/guides.css",
    "features/runs -> features/microscope/architecture/architecture.css",
    "features/runs -> features/microscope/prompt/prompt.css",
    "features/runs -> features/train/trainingLesson.css",
    "features/train -> features/embeddings/corpus.css",
    "features/train -> features/embeddings/scratch.css",
  ],
  // A test reads another feature's recorded fixture. Fixtures are not part of a feature's index.
  fixtures: [
    "features/courses -> features/modelTree/treeFixture.json",
    "features/fleet -> features/runs/compareFixtures.ts",
    "features/runs -> features/microscope/architecture/architectureFixtures.ts",
    "features/runs -> features/train/fixtures/catalogue.json",
    "features/runs -> features/train/fixtures/kinds.json",
  ],
  // The guides' source viewer shows a file's text (a "?raw" glob), not its code.
  rawText: [
    "features/guides -> features/chat/portableReply.ts",
  ],
  // A lazy import names the module, so it stays its own chunk.
  dynamic: [
    "features/train -> features/tuning/ChatTuning.tsx",
  ],
  // Through the feature's index this import moved modules between chunks of the production build
  // (measured build by build, lab-hhq.15): an index loads every module it re-exports.
  chunks: [
    "features/chat -> features/explore/state.ts",
    "features/chat -> features/learning/TrainingExample.tsx",
    "features/chat -> features/microscope/modelState.ts",
    "features/chat -> features/microscope/prompt/promptApi.ts",
    "features/classic -> features/explore/state.ts",
    "features/courses -> features/explore/queries.ts",
    "features/datasets -> features/tokenisers/tokeniserOriginModel.ts",
    "features/embeddings -> features/runs/metrics.ts",
    "features/explore -> features/chat/ReplyPlayback.tsx",
    "features/explore -> features/chat/ReplyWalkthrough.tsx",
    "features/explore -> features/chat/chatHandoff.ts",
    "features/explore -> features/embeddings/minilmApi.ts",
    "features/explore -> features/microscope/paths.ts",
    "features/fineTuning -> features/microscope/modelState.ts",
    "features/fleet -> features/runs/RunCharts.tsx",
    "features/fleet -> features/runs/RunStatusWord.tsx",
    "features/fleet -> features/runs/metrics.ts",
    "features/follow -> features/explore/state.ts",
    "features/follow -> features/learning/ReadingPlayback.tsx",
    "features/follow -> features/learning/TrainingExample.tsx",
    "features/follow -> features/microscope/debugger/CapturedReplay.tsx",
    "features/follow -> features/microscope/debugger/debuggerApi.ts",
    "features/follow -> features/microscope/modelState.ts",
    "features/follow -> features/microscope/paths.ts",
    "features/follow -> features/microscope/prompt/promptApi.ts",
    "features/follow -> features/microscope/prompt/promptPieces.ts",
    "features/follow -> features/microscope/targets/TargetReadout.tsx",
    "features/follow -> features/microscope/targets/targetsApi.ts",
    "features/follow -> features/microscope/tensors/tensorApi.ts",
    "features/follow -> features/microscope/useSavedObservations.ts",
    "features/knowledge -> features/microscope/stepLabels.ts",
    "features/learn -> features/explore/state.ts",
    "features/learn -> features/guides/GuideMarkdown.tsx",
    "features/learn -> features/tokenisers/bpe.ts",
    "features/learn -> features/tokenisers/methodExample.ts",
    "features/map -> features/thinking/api.ts",
    "features/microscope -> features/chat/chatHandoff.ts",
    "features/microscope -> features/embeddings/minilmApi.ts",
    "features/microscope -> features/explore/state.ts",
    "features/microscope -> features/learning/TrainingExample.tsx",
    "features/microscope -> features/runs/Hardware.tsx",
    "features/microscope -> features/runs/LayerStats.tsx",
    "features/microscope -> features/runs/RemovedSaves.tsx",
    "features/microscope -> features/runs/RunCharts.tsx",
    "features/microscope -> features/runs/Scrubber.tsx",
    "features/microscope -> features/runs/WhereTimeGoes.tsx",
    "features/microscope -> features/runs/metrics.ts",
    "features/microscope -> features/tokenisers/tokeniserOriginModel.ts",
    "features/microscope -> features/train/estimateHelpers.ts",
    "features/ngram -> features/explore/state.ts",
    "features/outpostChat -> features/thinking/api.ts",
    "features/runs -> features/embeddings/minilmApi.ts",
    "features/runs -> features/embeddings/scratchApi.ts",
    "features/runs -> features/explore/VocabMap.tsx",
    "features/runs -> features/explore/state.ts",
    "features/runs -> features/fleet/SendRun.tsx",
    "features/runs -> features/fleet/SentRuns.tsx",
    "features/runs -> features/learning/TrainingExample.tsx",
    "features/runs -> features/microscope/metrics/RecentWork.tsx",
    "features/runs -> features/microscope/metrics/recentUpdates.ts",
    "features/runs -> features/microscope/modelState.ts",
    "features/runs -> features/microscope/paths.ts",
    "features/runs -> features/microscope/prompt/promptApi.ts",
    "features/runs -> features/microscope/prompt/promptPieces.ts",
    "features/runs -> features/microscope/timeline/savedFrames.ts",
    "features/runs -> features/train/estimateHelpers.ts",
    "features/runs -> features/train/form.ts",
    "features/runs -> features/train/lessonPhrase.ts",
    "features/runs -> features/train/queue.ts",
    "features/runs -> features/tuning/chatTuningPaths.ts",
    "features/start -> features/courses/api.ts",
    "features/start -> features/courses/progress.ts",
    "features/storage -> features/datasets/TemporaryUploads.tsx",
    "features/tiny -> features/learning/ReadingPlayback.tsx",
    "features/tiny -> features/learning/TrainingExample.tsx",
    "features/train -> features/embeddings/minilmApi.ts",
    "features/tuning -> features/runs/RunStatusWord.tsx",
  ],
  // A test renders or reads another feature's module that the feature's index does not export,
  // such as its screen.
  tests: [
    "features/chat -> features/explore/ExploreScreen.tsx",
    "features/datasets -> features/tokenisers/NewTokeniserForm.tsx",
    "features/datasets -> features/tokenisers/TokenisersScreen.tsx",
    "features/embeddings -> features/runs/CompareRuns.tsx",
    "features/fineTuning -> features/microscope/stepLabels.ts",
    "features/fineTuning -> features/train/TrainScreen.tsx",
    "features/fleet -> features/runs/RunList.tsx",
    "features/map -> features/guides/catalogue.ts",
    "features/microscope -> features/follow/FollowScreen.tsx",
    "features/outpostChat -> features/recorder/RecorderScreen.tsx",
    "features/storage -> features/chat/ChatScreen.tsx",
    "features/storage -> features/explore/ExploreScreen.tsx",
    "features/storage -> features/runs/OneStep.tsx",
    "features/storage -> features/runs/Timeline.tsx",
    "features/train -> features/runs/RunView.tsx",
    "features/tuning -> features/runs/RunsScreen.tsx",
    "features/tuning -> features/train/TrainScreen.tsx",
  ],
  // The record type ContextView has the same name as outpostChat's ContextView component, which
  // the index exports.
  sameName: [
    "features/agents -> features/outpostChat/types.ts",
  ],
};

/** A case the rules refuse, as `<importing area> -> <imported file>`; null when allowed. */
function refused(edge: Edge): string | null {
  const from = areaOf(edge.from), to = areaOf(edge.to);
  if (!isFeature(to) || from === to) return null;
  // The route table names each screen's module, so each screen stays its own chunk.
  if (edge.from === "app/routes.tsx") return null;
  // A mock names the very module it replaces.
  if (edge.kind === "mock") return null;
  if ((SHARED_LAYERS as readonly string[]).includes(from)) return `${from} -> ${edge.to}`;
  if (isFeature(from) && !isFeatureIndex(edge.to)) return `${from} -> ${edge.to}`;
  return null;
}

const edges = importGraph(SRC);
const found = new Set(edges.map(refused).filter((value): value is string => value !== null));
const listed = Object.values(LEFT).flat();

describe("import boundaries", () => {
  it("reads the import graph", () => {
    // A reader that silently found nothing would pass every rule.
    expect(edges.length).toBeGreaterThan(3000);
    expect(edges).toContainEqual(expect.objectContaining({ from: "api/client.ts", to: "api/accessSession.ts" }));
    expect(edges.some(edge => edge.kind === "dynamic" && edge.from === "app/routes.tsx")).toBe(true);
    expect(edges.some(edge => edge.kind === "mock")).toBe(true);
    expect(edges).toContainEqual(expect.objectContaining({ from: "features/guides/guideAssets.ts", to: "features/chat/portableReply.ts", kind: "glob" }));
    expect(edges).toContainEqual(expect.objectContaining({ from: "app/base.css", to: "app/breakpoints.css" }));
  });

  it("refuses a shared layer importing a feature, and a feature reaching inside another", () => {
    const edge = (from: string, to: string, kind: Edge["kind"] = "static"): Edge => ({ from, to, specifier: "", kind });
    expect(refused(edge("components/Example.tsx", "features/runs/RunView.tsx"))).toBe("components -> features/runs/RunView.tsx");
    expect(refused(edge("api/example.ts", "features/runs/index.ts"))).toBe("api -> features/runs/index.ts");
    expect(refused(edge("features/chat/Example.tsx", "features/runs/RunView.tsx"))).toBe("features/chat -> features/runs/RunView.tsx");
    expect(refused(edge("features/chat/Example.tsx", "features/runs/index.ts"))).toBeNull();
    expect(refused(edge("features/chat/Example.tsx", "features/chat/ChatView.tsx"))).toBeNull();
    expect(refused(edge("features/chat/Example.tsx", "components/Page.tsx"))).toBeNull();
    expect(refused(edge("app/routes.tsx", "features/runs/RunsScreen.tsx", "dynamic"))).toBeNull();
    expect(refused(edge("features/chat/Example.test.tsx", "features/guides/GuideDiagram.tsx", "mock"))).toBeNull();
  });

  it("finds no case the rules refuse that is not on the list", () => {
    expect([...found].filter(value => !listed.includes(value)).sort()).toEqual([]);
  });

  it("lists only cases that still occur, once each", () => {
    expect(listed.filter(value => !found.has(value)).sort()).toEqual([]);
    expect(listed.filter((value, index) => listed.indexOf(value) !== index)).toEqual([]);
  });
});
