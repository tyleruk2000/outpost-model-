/**
 * The dependency direction of docs/architecture.md, "The web app's layers": features
 * use the shared layers (`api`, `components`, `content`, `app`); a shared layer never
 * uses a feature; and one feature uses another only through that feature's `index.ts`.
 *
 * Read from the source text by `test/importGraph.ts`. The cases below were left on
 * purpose, each with its reason (lab-hhq.15). A case names the importing file and the
 * imported file (lab-ne4), so the list can only shrink: a new crossing import fails the
 * test even from a file next to a listed one, and a listed case that no longer occurs
 * fails it too, so take it off the list.
 */
import { dirname } from "node:path";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";
import { areaOf, importGraph, isFeature, isFeatureIndex, SHARED_LAYERS, type Edge } from "./test/importGraph";

const SRC = dirname(fileURLToPath(import.meta.url));

/** `<importing file> -> <imported file>`, grouped by why each was left. */
const LEFT: Record<string, readonly string[]> = {
  // The app shell (app/Layout.tsx) shows the access page, the lesson guard and the first-steps
  // strip, clears the follow lesson and the chat hand-off when access is required, and keeps a
  // chat hand-off only on its own page. The shell composes features, as the route table does.
  shell: [
    "app/Layout.tsx -> features/access/AccessPage.tsx",
    "app/Layout.tsx -> features/chat/chatHandoff.ts",
    "app/Layout.tsx -> features/follow/LessonGuard.tsx",
    "app/Layout.tsx -> features/follow/session.ts",
    "app/Layout.tsx -> features/start/JourneyStrip.tsx",
  ],
  // A shared layer's test that renders or checks a feature: the shell with real screens, the
  // chart width with the vocabulary map, the course content against the widget kinds and the Hub
  // lesson's excerpts against its recorded reply.
  sharedTests: [
    "app/App.test.tsx -> features/datasets/DatasetsScreen.tsx",
    "app/NestedRecovery.test.tsx -> features/datasets/DatasetsScreen.tsx",
    "app/App.test.tsx -> features/map/layers.ts",
    "app/NestedRecovery.test.tsx -> features/runs/RunsScreen.tsx",
    "app/App.test.tsx -> features/start/StartScreen.tsx",
    "app/NestedRecovery.test.tsx -> features/tokenisers/TokenisersScreen.tsx",
    "components/chartWidth.test.tsx -> features/explore/VocabMap.tsx",
    "content/courses/courses.test.ts -> features/courses/widgetKinds.ts",
    "content/hubLesson/excerpts.test.ts -> features/hubLesson/fixtures/status.json",
  ],
  // A feature's screen uses class names from another feature's stylesheet, so it imports that
  // stylesheet. Through an index, every importer of the index would load it.
  css: [
    "features/courses/widgets/AgentLoop.tsx -> features/agents/agents.css",
    "features/courses/widgets/AgentPage.tsx -> features/agents/agents.css",
    "features/courses/widgets/AgentTry.tsx -> features/agents/agents.css",
    "features/fineTuning/NativeFineTuningResult.tsx -> features/runs/runs.css",
    "features/follow/FollowScreen.tsx -> features/microscope/debugger/debugger.css",
    "features/follow/FollowScreen.tsx -> features/microscope/targets/targets.css",
    "features/microscope/SavedModelLesson.tsx -> features/follow/follow.css",
    "features/microscope/metrics/TrainingMeasurementsPanel.tsx -> features/runs/runs.css",
    "features/recorder/RecorderSetup.tsx -> features/guides/guides.css",
    "features/runs/ComparedPrompts.tsx -> features/microscope/architecture/architecture.css",
    "features/runs/ComparedPrompts.tsx -> features/microscope/prompt/prompt.css",
    "features/runs/TrainingLessonResult.tsx -> features/train/trainingLesson.css",
    "features/train/EmbeddingTrainForm.tsx -> features/embeddings/corpus.css",
    "features/train/EmbeddingTrainForm.tsx -> features/embeddings/scratch.css",
  ],
  // A test reads another feature's recorded fixture. Fixtures are not part of a feature's index.
  fixtures: [
    "features/courses/everyStepFakes.ts -> features/modelTree/treeFixture.json",
    "features/courses/treeRecording.ts -> features/modelTree/treeFixture.json",
    "features/fleet/SentRuns.test.tsx -> features/runs/compareFixtures.ts",
    "features/runs/CompareRuns.test.tsx -> features/microscope/architecture/architectureFixtures.ts",
    "features/runs/compareFixtures.ts -> features/train/fixtures/catalogue.json",
    "features/runs/Runs.test.tsx -> features/train/fixtures/kinds.json",
    "features/runs/compareFixtures.ts -> features/train/fixtures/kinds.json",
  ],
  // The guides' source viewer shows a file's text (a "?raw" glob), not its code.
  rawText: [
    "features/guides/guideAssets.ts -> features/chat/portableReply.ts",
  ],
  // A lazy import names the module, so it stays its own chunk.
  dynamic: [
    "features/train/TrainScreen.tsx -> features/tuning/ChatTuning.tsx",
  ],
  // Through the feature's index this import moved modules between chunks of the production build
  // (measured build by build, lab-hhq.15): an index loads every module it re-exports.
  chunks: [
    "features/chat/ChatScreen.tsx -> features/explore/state.ts",
    "features/chat/ChatView.tsx -> features/explore/state.ts",
    "features/chat/ReplyWalkthrough.tsx -> features/learning/TrainingExample.tsx",
    "features/chat/chatHandoff.test.ts -> features/microscope/modelState.ts",
    "features/chat/chatHandoff.ts -> features/microscope/modelState.ts",
    "features/chat/chatHandoff.ts -> features/microscope/prompt/promptApi.ts",
    "features/classic/ClustersTab.tsx -> features/explore/state.ts",
    "features/classic/FitForm.tsx -> features/explore/state.ts",
    "features/courses/exercises/contextReveals.tsx -> features/explore/queries.ts",
    "features/courses/widgets/Continue.tsx -> features/explore/queries.ts",
    "features/datasets/AllSavedText.tsx -> features/tokenisers/tokeniserOriginModel.ts",
    "features/datasets/DataViewer.tsx -> features/tokenisers/tokeniserOriginModel.ts",
    "features/datasets/DatasetTeaching.tsx -> features/tokenisers/tokeniserOriginModel.ts",
    "features/embeddings/EncoderRanks.tsx -> features/runs/metrics.ts",
    "features/explore/RecordedExplore.tsx -> features/chat/ReplyPlayback.tsx",
    "features/explore/RecordedExplore.tsx -> features/chat/ReplyWalkthrough.tsx",
    "features/explore/Explore.test.tsx -> features/chat/chatHandoff.ts",
    "features/explore/RecordedExplore.tsx -> features/chat/chatHandoff.ts",
    "features/explore/ExploreScreen.tsx -> features/embeddings/minilmApi.ts",
    "features/explore/Compare.tsx -> features/microscope/paths.ts",
    "features/explore/ExploreScreen.tsx -> features/microscope/paths.ts",
    "features/fineTuning/NativeFineTuning.tsx -> features/microscope/modelState.ts",
    "features/fineTuning/NativeFineTuningResult.tsx -> features/microscope/modelState.ts",
    "features/fineTuning/nativeApi.ts -> features/microscope/modelState.ts",
    "features/fleet/RemoteRun.tsx -> features/runs/RunCharts.tsx",
    "features/fleet/RemoteRun.tsx -> features/runs/RunStatusWord.tsx",
    "features/fleet/remoteRows.ts -> features/runs/metrics.ts",
    "features/follow/FollowScreen.tsx -> features/explore/state.ts",
    "features/follow/LessonGuard.tsx -> features/explore/state.ts",
    "features/follow/FollowScreen.tsx -> features/learning/ReadingPlayback.tsx",
    "features/follow/FollowScreen.tsx -> features/learning/TrainingExample.tsx",
    "features/follow/StageEvidence.tsx -> features/learning/TrainingExample.tsx",
    "features/follow/candidates.ts -> features/learning/TrainingExample.tsx",
    "features/follow/stagePayload.ts -> features/learning/TrainingExample.tsx",
    "features/follow/FollowScreen.tsx -> features/microscope/debugger/CapturedReplay.tsx",
    "features/follow/StageEvidence.tsx -> features/microscope/debugger/CapturedReplay.tsx",
    "features/follow/ArithmeticReadout.tsx -> features/microscope/debugger/debuggerApi.ts",
    "features/follow/FollowScreen.tsx -> features/microscope/debugger/debuggerApi.ts",
    "features/follow/PredictionReadout.tsx -> features/microscope/debugger/debuggerApi.ts",
    "features/follow/ProbeControls.tsx -> features/microscope/debugger/debuggerApi.ts",
    "features/follow/session.test.ts -> features/microscope/debugger/debuggerApi.ts",
    "features/follow/session.ts -> features/microscope/debugger/debuggerApi.ts",
    "features/follow/ArchitectureEvidence.tsx -> features/microscope/modelState.ts",
    "features/follow/FollowScreen.tsx -> features/microscope/modelState.ts",
    "features/follow/LessonGuard.test.tsx -> features/microscope/modelState.ts",
    "features/follow/session.test.ts -> features/microscope/modelState.ts",
    "features/follow/session.ts -> features/microscope/modelState.ts",
    "features/follow/FollowScreen.tsx -> features/microscope/paths.ts",
    "features/follow/FollowScreen.tsx -> features/microscope/prompt/promptApi.ts",
    "features/follow/PredictionReadout.tsx -> features/microscope/prompt/promptApi.ts",
    "features/follow/candidates.ts -> features/microscope/prompt/promptApi.ts",
    "features/follow/session.ts -> features/microscope/prompt/promptApi.ts",
    "features/follow/stagePayload.ts -> features/microscope/prompt/promptApi.ts",
    "features/follow/StageEvidence.tsx -> features/microscope/prompt/promptPieces.ts",
    "features/follow/StageEvidence.tsx -> features/microscope/targets/TargetReadout.tsx",
    "features/follow/FollowScreen.tsx -> features/microscope/targets/targetsApi.ts",
    "features/follow/LessonGuard.test.tsx -> features/microscope/targets/targetsApi.ts",
    "features/follow/StageEvidence.tsx -> features/microscope/targets/targetsApi.ts",
    "features/follow/inputs.ts -> features/microscope/targets/targetsApi.ts",
    "features/follow/session.test.ts -> features/microscope/targets/targetsApi.ts",
    "features/follow/session.ts -> features/microscope/targets/targetsApi.ts",
    "features/follow/FollowScreen.tsx -> features/microscope/tensors/tensorApi.ts",
    "features/follow/session.ts -> features/microscope/tensors/tensorApi.ts",
    "features/follow/candidates.ts -> features/microscope/useSavedObservations.ts",
    "features/knowledge/ModelPicker.tsx -> features/microscope/stepLabels.ts",
    "features/learn/CheckpointLesson.tsx -> features/explore/state.ts",
    "features/learn/LearningPath.tsx -> features/guides/GuideMarkdown.tsx",
    "features/learn/TokeniserLesson.tsx -> features/tokenisers/bpe.ts",
    "features/learn/TokeniserLessonReplay.tsx -> features/tokenisers/bpe.ts",
    "features/learn/TokeniserLessonSteps.tsx -> features/tokenisers/bpe.ts",
    "features/learn/TokeniserLessonTrace.tsx -> features/tokenisers/bpe.ts",
    "features/learn/tokeniserLessonOrigin.ts -> features/tokenisers/bpe.ts",
    "features/learn/TokeniserLesson.tsx -> features/tokenisers/methodExample.ts",
    "features/map/patternEvidence.ts -> features/thinking/api.ts",
    "features/microscope/MicroscopeChat.test.tsx -> features/chat/chatHandoff.ts",
    "features/microscope/MicroscopeScreen.tsx -> features/chat/chatHandoff.ts",
    "features/microscope/RecordedMicroscope.tsx -> features/chat/chatHandoff.ts",
    "features/microscope/architecture/ArchitecturePanel.tsx -> features/chat/chatHandoff.ts",
    "features/microscope/architecture/OperationPanel.tsx -> features/chat/chatHandoff.ts",
    "features/microscope/architecture/OperationReadout.tsx -> features/chat/chatHandoff.ts",
    "features/microscope/tensors/TensorPanel.tsx -> features/chat/chatHandoff.ts",
    "features/microscope/MicroscopeScreen.tsx -> features/embeddings/minilmApi.ts",
    "features/microscope/MicroscopeScreen.tsx -> features/explore/state.ts",
    "features/microscope/RecordedMicroscope.tsx -> features/explore/state.ts",
    "features/microscope/SavedModelLesson.tsx -> features/learning/TrainingExample.tsx",
    "features/microscope/metrics/TrainingMeasurementsPanel.tsx -> features/runs/Hardware.tsx",
    "features/microscope/metrics/TrainingMeasurementsPanel.tsx -> features/runs/LayerStats.tsx",
    "features/microscope/MicroscopeScreen.tsx -> features/runs/RemovedSaves.tsx",
    "features/microscope/metrics/TrainingMeasurementsPanel.tsx -> features/runs/RunCharts.tsx",
    "features/microscope/MicroscopeScreen.test.tsx -> features/runs/Scrubber.tsx",
    "features/microscope/timeline/useSavedPlayback.test.tsx -> features/runs/Scrubber.tsx",
    "features/microscope/timeline/useSavedPlayback.ts -> features/runs/Scrubber.tsx",
    "features/microscope/metrics/TrainingMeasurementsPanel.tsx -> features/runs/WhereTimeGoes.tsx",
    "features/microscope/metrics/TrainingMeasurementsPanel.tsx -> features/runs/metrics.ts",
    "features/microscope/metrics/recentUpdates.ts -> features/runs/metrics.ts",
    "features/microscope/tokenFrequencies/FrequencyReadout.tsx -> features/tokenisers/tokeniserOriginModel.ts",
    "features/microscope/metrics/RecentWork.tsx -> features/train/estimateHelpers.ts",
    "features/ngram/HeldBackScores.tsx -> features/explore/state.ts",
    "features/outpostChat/CompareView.tsx -> features/thinking/api.ts",
    "features/runs/CompareRuns.tsx -> features/embeddings/minilmApi.ts",
    "features/runs/Hardware.tsx -> features/embeddings/minilmApi.ts",
    "features/runs/OneStep.tsx -> features/embeddings/minilmApi.ts",
    "features/runs/RunList.tsx -> features/embeddings/minilmApi.ts",
    "features/runs/RunView.tsx -> features/embeddings/minilmApi.ts",
    "features/runs/SavedModelComparison.tsx -> features/embeddings/minilmApi.ts",
    "features/runs/Timeline.tsx -> features/embeddings/minilmApi.ts",
    "features/runs/WhereTimeGoes.tsx -> features/embeddings/minilmApi.ts",
    "features/runs/savedComparison.ts -> features/embeddings/minilmApi.ts",
    "features/runs/RunList.tsx -> features/embeddings/scratchApi.ts",
    "features/runs/RunView.tsx -> features/embeddings/scratchApi.ts",
    "features/runs/TimelineMap.tsx -> features/explore/VocabMap.tsx",
    "features/runs/RunView.tsx -> features/explore/state.ts",
    "features/runs/Timeline.tsx -> features/explore/state.ts",
    "features/runs/RunView.tsx -> features/fleet/SendRun.tsx",
    "features/runs/RunList.tsx -> features/fleet/SentRuns.tsx",
    "features/runs/TimelineChances.tsx -> features/learning/TrainingExample.tsx",
    "features/runs/TrainingLessonEvidence.tsx -> features/learning/TrainingExample.tsx",
    "features/runs/RunHeader.tsx -> features/microscope/metrics/RecentWork.tsx",
    "features/runs/RunHeader.tsx -> features/microscope/metrics/recentUpdates.ts",
    "features/runs/SavedModelComparison.tsx -> features/microscope/modelState.ts",
    "features/runs/savedComparison.ts -> features/microscope/modelState.ts",
    "features/runs/CheckpointList.tsx -> features/microscope/paths.ts",
    "features/runs/ComparedPrompts.tsx -> features/microscope/paths.ts",
    "features/runs/RunCharts.tsx -> features/microscope/paths.ts",
    "features/runs/RunView.tsx -> features/microscope/paths.ts",
    "features/runs/SavedModelComparison.tsx -> features/microscope/paths.ts",
    "features/runs/ComparedPrompts.tsx -> features/microscope/prompt/promptApi.ts",
    "features/runs/MatchedValidation.tsx -> features/microscope/prompt/promptApi.ts",
    "features/runs/ComparedPrompts.tsx -> features/microscope/prompt/promptPieces.ts",
    "features/runs/MatchedValidation.tsx -> features/microscope/prompt/promptPieces.ts",
    "features/runs/RemovedSaves.tsx -> features/microscope/timeline/savedFrames.ts",
    "features/runs/Hardware.tsx -> features/train/estimateHelpers.ts",
    "features/runs/RunHeader.tsx -> features/train/form.ts",
    "features/runs/RunList.tsx -> features/train/form.ts",
    "features/runs/Timeline.tsx -> features/train/form.ts",
    "features/runs/compareParts.tsx -> features/train/form.ts",
    "features/runs/TrainingLessonResult.tsx -> features/train/lessonPhrase.ts",
    "features/runs/ExperimentPage.tsx -> features/train/queue.ts",
    "features/runs/RunList.tsx -> features/train/queue.ts",
    "features/runs/RunList.tsx -> features/tuning/chatTuningPaths.ts",
    "features/runs/RunView.tsx -> features/tuning/chatTuningPaths.ts",
    "features/start/JourneyStrip.tsx -> features/courses/api.ts",
    "features/start/StartScreen.test.tsx -> features/courses/api.ts",
    "features/start/StartScreen.tsx -> features/courses/api.ts",
    "features/start/JourneyStrip.tsx -> features/courses/progress.ts",
    "features/start/StartScreen.test.tsx -> features/courses/progress.ts",
    "features/start/StartScreen.tsx -> features/courses/progress.ts",
    "features/storage/StorageScreen.tsx -> features/datasets/TemporaryUploads.tsx",
    "features/tiny/TinyCourse.tsx -> features/learning/ReadingPlayback.tsx",
    "features/tiny/TinyEvidence.tsx -> features/learning/TrainingExample.tsx",
    "features/tiny/TinyTeaching.tsx -> features/learning/TrainingExample.tsx",
    "features/train/MiniLMTrainForm.tsx -> features/embeddings/minilmApi.ts",
    "features/tuning/ChatTuning.tsx -> features/runs/RunStatusWord.tsx",
  ],
  // A test renders or reads another feature's module that the feature's index does not export,
  // such as its screen.
  tests: [
    "features/chat/Chat.test.tsx -> features/explore/ExploreScreen.tsx",
    "features/datasets/DatasetLifecycle.test.tsx -> features/tokenisers/NewTokeniserForm.tsx",
    "features/datasets/DataViewer.test.tsx -> features/tokenisers/TokenisersScreen.tsx",
    "features/embeddings/MiniLMViews.test.tsx -> features/runs/CompareRuns.tsx",
    "features/fineTuning/nativeStepLabels.test.ts -> features/microscope/stepLabels.ts",
    "features/fineTuning/NativeFineTuning.test.tsx -> features/train/TrainScreen.tsx",
    "features/fleet/SentRuns.test.tsx -> features/runs/RunList.tsx",
    "features/map/patterns.test.ts -> features/guides/catalogue.ts",
    "features/microscope/MicroscopeScreen.test.tsx -> features/follow/FollowScreen.tsx",
    "features/outpostChat/OutpostChat.test.tsx -> features/recorder/RecorderScreen.tsx",
    "features/storage/ArchivedViews.test.tsx -> features/chat/ChatScreen.tsx",
    "features/storage/ArchivedViews.test.tsx -> features/explore/ExploreScreen.tsx",
    "features/storage/ArchivedViews.test.tsx -> features/runs/OneStep.tsx",
    "features/storage/ArchivedViews.test.tsx -> features/runs/Timeline.tsx",
    "features/train/TrainingLesson.test.tsx -> features/runs/RunView.tsx",
    "features/tuning/ChatTuningLinks.test.tsx -> features/runs/RunsScreen.tsx",
    "features/tuning/ChatTuning.test.tsx -> features/train/TrainScreen.tsx",
  ],
  // The record type ContextView has the same name as outpostChat's ContextView component, which
  // the index exports.
  sameName: [
    "features/agents/api.ts -> features/outpostChat/types.ts",
  ],
};

/** A case the rules refuse, as `<importing file> -> <imported file>`; null when allowed. */
function refused(edge: Edge): string | null {
  const from = areaOf(edge.from), to = areaOf(edge.to);
  if (!isFeature(to) || from === to) return null;
  // The route table names each screen's module, so each screen stays its own chunk.
  if (edge.from === "app/routes.tsx") return null;
  // A mock names the very module it replaces.
  if (edge.kind === "mock") return null;
  if ((SHARED_LAYERS as readonly string[]).includes(from)) return `${edge.from} -> ${edge.to}`;
  if (isFeature(from) && !isFeatureIndex(edge.to)) return `${edge.from} -> ${edge.to}`;
  return null;
}

/** The graph's refused cases against the list: new ones, listed ones gone, and repeats. */
function compare(graph: readonly Edge[], list: readonly string[]) {
  const refusedCases = new Set(graph.map(refused).filter((value): value is string => value !== null));
  return {
    unlisted: [...refusedCases].filter(value => !list.includes(value)).sort(),
    gone: list.filter(value => !refusedCases.has(value)).sort(),
    repeated: list.filter((value, index) => list.indexOf(value) !== index),
  };
}

const edges = importGraph(SRC);
const listed = Object.values(LEFT).flat();
const result = compare(edges, listed);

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
    expect(refused(edge("components/Example.tsx", "features/runs/RunView.tsx"))).toBe("components/Example.tsx -> features/runs/RunView.tsx");
    expect(refused(edge("api/example.ts", "features/runs/index.ts"))).toBe("api/example.ts -> features/runs/index.ts");
    expect(refused(edge("features/chat/Example.tsx", "features/runs/RunView.tsx"))).toBe("features/chat/Example.tsx -> features/runs/RunView.tsx");
    expect(refused(edge("features/chat/Example.tsx", "features/runs/index.ts"))).toBeNull();
    expect(refused(edge("features/chat/Example.tsx", "features/chat/ChatView.tsx"))).toBeNull();
    expect(refused(edge("features/chat/Example.tsx", "components/Page.tsx"))).toBeNull();
    expect(refused(edge("app/routes.tsx", "features/runs/RunsScreen.tsx", "dynamic"))).toBeNull();
    expect(refused(edge("features/chat/Example.test.tsx", "features/guides/GuideDiagram.tsx", "mock"))).toBeNull();
  });

  it("catches a new case beside a listed one, and a listed case that no longer occurs", () => {
    // The test of the test: a small graph and list stand in for the real ones.
    const edge = (from: string, to: string): Edge => ({ from, to, specifier: "", kind: "static" });
    const list = ["features/chat/ChatView.tsx -> features/runs/RunView.tsx"];
    expect(compare([edge("features/chat/ChatView.tsx", "features/runs/RunView.tsx")], list))
      .toEqual({ unlisted: [], gone: [], repeated: [] });
    // Another file of the same feature importing the same file is a new case.
    expect(compare([
      edge("features/chat/ChatView.tsx", "features/runs/RunView.tsx"),
      edge("features/chat/ChatScreen.tsx", "features/runs/RunView.tsx"),
    ], list).unlisted).toEqual(["features/chat/ChatScreen.tsx -> features/runs/RunView.tsx"]);
    // The listed import went through the index instead: the case must come off the list.
    expect(compare([edge("features/chat/ChatView.tsx", "features/runs/index.ts")], list).gone).toEqual(list);
    expect(compare([], [...list, ...list]).repeated).toEqual(list);
  });

  it("finds no case the rules refuse that is not on the list", () => {
    expect(result.unlisted).toEqual([]);
  });

  it("lists only cases that still occur, once each", () => {
    expect(result.gone).toEqual([]);
    expect(result.repeated).toEqual([]);
  });
});
