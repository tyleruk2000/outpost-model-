/**
 * Every screen and its address. Each feature in `features/<name>/` registers its
 * screen here, in place of its placeholder; paths end in `/*` so a feature can have
 * pages of its own beneath it (such as `/runs/<id>`).
 */

import { replace, type RouteObject } from "react-router";
import { withoutUnknownParameters } from "../features/microscope/paths";
import { TokenisersScreen } from "../features/tokenisers/TokenisersScreen";
import { TrainScreen } from "../features/train/TrainScreen";
import { Loading } from "../components/StateViews";
import { Layout } from "./Layout";
import { NotFound, RouteError } from "./Placeholder";

export { navItems } from "./nav";

export const appRoutes: RouteObject[] = [
  {
    path: "/",
    element: <Layout />,
    children: [
      {
        errorElement: <RouteError />,
        children: [
          // An empty lab opens the start screen; otherwise Datasets, as before.
          {
            index: true,
            lazy: async () => ({ Component: (await import("../features/start/StartScreen")).FrontDoor }),
            HydrateFallback: () => <Loading label="Opening the lab" />,
          },
          {
            path: "start",
            lazy: async () => ({ Component: (await import("../features/start/StartScreen")).StartScreen }),
            HydrateFallback: () => <Loading label="Loading the start screen" />,
          },
          {
            path: "courses",
            lazy: async () => ({ Component: (await import("../features/courses/CoursesScreen")).CoursesScreen }),
            HydrateFallback: () => <Loading label="Loading courses" />,
          },
          {
            path: "courses/:courseId",
            lazy: async () => ({ Component: (await import("../features/courses/CoursesScreen")).CourseScreen }),
            HydrateFallback: () => <Loading label="Loading the course" />,
          },
          {
            path: "courses/:courseId/review",
            lazy: async () => ({ Component: (await import("../features/courses/ReviewScreen")).ReviewScreen }),
            HydrateFallback: () => <Loading label="Loading the review" />,
          },
          {
            path: "courses/:courseId/:lessonId",
            lazy: async () => ({ Component: (await import("../features/courses/LessonScreen")).LessonScreen }),
            HydrateFallback: () => <Loading label="Loading the lesson" />,
          },
          {
            path: "tiny-laboratory",
            lazy: async () => ({ Component: (await import("../features/tiny/TinyLaboratory")).default }),
            HydrateFallback: () => <Loading label="Loading the tiny laboratory" />,
          },
          {
            path: "agents/*",
            lazy: async () => ({ Component: (await import("../features/agents/AgentsLab")).AgentsLab }),
            HydrateFallback: () => <Loading label="Loading the agents lab" />,
          },
          {
            path: "coding-laboratory",
            lazy: async () => ({ Component: (await import("../features/coding-laboratory/CodingLaboratory")).CodingLaboratory }),
            HydrateFallback: () => <Loading label="Loading the coding laboratory" />,
          },
          {
            path: "learn/follow",
            lazy: async () => ({ Component: (await import("../features/follow/FollowScreen")).FollowScreen }),
            HydrateFallback: () => <Loading label="Loading the connected example" />,
          },
          {
            path: "learn",
            lazy: async () => ({ Component: (await import("../features/learn/LearningPath")).LearningPath }),
            HydrateFallback: () => <Loading label="Loading the learning path" />,
          },
          {
            path: "guides",
            lazy: async () => ({ Component: (await import("../features/guides/Guides")).Guides }),
            HydrateFallback: () => <Loading label="Loading guides" />,
          },
          {
            path: "guides/:slug",
            lazy: async () => ({ Component: (await import("../features/guides/GuideReader")).GuideReader }),
            HydrateFallback: () => <Loading label="Loading the guide" />,
          },
          {
            path: "guides/source/*",
            lazy: async () => ({ Component: (await import("../features/guides/GuideReader")).GuideSource }),
            HydrateFallback: () => <Loading label="Loading the source" />,
          },
          {
            path: "datasets/*",
            lazy: async () => ({ Component: (await import("../features/datasets/DatasetsScreen")).DatasetsScreen }),
            HydrateFallback: () => <Loading label="Loading datasets" />,
          },
          { path: "tokenisers/*", element: <TokenisersScreen /> },
          {
            path: "ngram/:modelId?",
            lazy: async () => ({ Component: (await import("../features/ngram/NgramLab")).NgramLab }),
            HydrateFallback: () => <Loading label="Loading the N-gram lab" />,
          },
          {
            path: "classic/:view?",
            lazy: async () => ({ Component: (await import("../features/classic/ClassicModels")).ClassicModels }),
            HydrateFallback: () => <Loading label="Loading Classic models" />,
          },
          {
            path: "model-tree",
            lazy: async () => ({ Component: (await import("../features/modelTree/ModelTree")).ModelTree }),
            HydrateFallback: () => <Loading label="Loading the model tree" />,
          },
          {
            path: "intervene",
            lazy: async () => ({ Component: (await import("../features/interventions/InterventionScreen")).InterventionScreen }),
            HydrateFallback: () => <Loading label="Loading Swap one activation" />,
          },
          {
            path: "inference",
            lazy: async () => ({ Component: (await import("../features/inference/InsideAReplyScreen")).InsideAReplyScreen }),
            HydrateFallback: () => <Loading label="Loading Inside a reply" />,
          },
          {
            path: "evaluation/*",
            lazy: async () => ({ Component: (await import("../features/evaluation/EvaluationScreen")).EvaluationScreen }),
            HydrateFallback: () => <Loading label="Loading the evaluation lab" />,
          },
          {
            path: "distil",
            lazy: async () => ({ Component: (await import("../features/distil/DistilScreen")).DistilScreen }),
            HydrateFallback: () => <Loading label="Loading the distillation lesson" />,
          },
          {
            path: "narrow",
            lazy: async () => ({ Component: (await import("../features/narrow/NarrowScreen")).NarrowScreen }),
            HydrateFallback: () => <Loading label="Loading the narrow-model lesson" />,
          },
          {
            path: "edge",
            lazy: async () => ({ Component: (await import("../features/edge/EdgeScreen")).EdgeScreen }),
            HydrateFallback: () => <Loading label="Loading Speed, size and quality" />,
          },
          {
            path: "hub-model/*",
            lazy: async () => ({ Component: (await import("../features/hubLesson/HubLesson")).HubLesson }),
            HydrateFallback: () => <Loading label="Loading the Hub lesson" />,
          },
          {
            path: "embeddings/inspect",
            lazy: async () => ({ Component: (await import("../features/embeddings/ScratchScreen")).EncoderInspect }),
            HydrateFallback: () => <Loading label="Loading encoder inspection" />,
          },
          {
            path: "embeddings/evaluate",
            lazy: async () => ({ Component: (await import("../features/embeddings/ScratchScreen")).EncoderEvaluate }),
            HydrateFallback: () => <Loading label="Loading encoder evaluation" />,
          },
          {
            path: "embeddings/:bundleId?",
            lazy: async () => ({ Component: (await import("../features/embeddings/CorpusScreen")).CorpusScreen }),
            HydrateFallback: () => <Loading label="Loading Embeddings" />,
          },
          {
            path: "knowledge/*",
            lazy: async () => ({ Component: (await import("../features/knowledge/KnowledgeScreen")).KnowledgeScreen }),
            HydrateFallback: () => <Loading label="Loading the knowledge-base lab" />,
          },
          { path: "train/*", element: <TrainScreen /> },
          // Runs, Explore and Chat load when first opened, keeping the first load small
          // (Explore is the largest screen).
          {
            path: "runs/*",
            lazy: async () => ({ Component: (await import("../features/runs/RunsScreen")).RunsScreen }),
            HydrateFallback: () => <Loading label="Loading Runs" />,
          },
          // A guided experiment's page; the runs feature draws it, with its comparison.
          {
            path: "experiments/:id",
            lazy: async () => ({ Component: (await import("../features/runs/ExperimentPage")).ExperimentPage }),
            HydrateFallback: () => <Loading label="Loading the experiment" />,
          },
          {
            path: "explore/*",
            lazy: async () => ({ Component: (await import("../features/explore/ExploreScreen")).ExploreScreen }),
            // Shown while the screen's code loads, when the app is first opened on it.
            HydrateFallback: () => <Loading label="Loading Explore" />,
          },
          {
            path: "microscope",
            // Before any render: an address holding other parameters (say a prompt, token IDs
            // or consent) is replaced, so they are never committed, pushed or kept in history.
            loader: ({ request }) => {
              const url = new URL(request.url);
              const kept = withoutUnknownParameters(url.searchParams);
              return kept ? replace(kept.size ? `${url.pathname}?${kept}` : url.pathname) : null;
            },
            // Ordinary moves within the microscope have nothing to remove and skip it.
            shouldRevalidate: ({ nextUrl }) => withoutUnknownParameters(nextUrl.searchParams) !== null,
            lazy: async () => ({ Component: (await import("../features/microscope/MicroscopeScreen")).MicroscopeScreen }),
            HydrateFallback: () => <Loading label="Loading the model microscope" />,
          },
          {
            path: "chat/*",
            lazy: async () => ({ Component: (await import("../features/chat/ChatScreen")).ChatScreen }),
            HydrateFallback: () => <Loading label="Loading Chat" />,
          },
          {
            path: "recorder",
            lazy: async () => ({ Component: (await import("../features/recorder/RecorderScreen")).RecorderScreen }),
            HydrateFallback: () => <Loading label="Loading the Outpost recorder" />,
          },
          {
            path: "downloads",
            lazy: async () => ({ Component: (await import("../features/downloads/DownloadsOverview")).DownloadsOverview }),
            HydrateFallback: () => <Loading label="Loading downloads" />,
          },
          {
            path: "downloads/:id",
            lazy: async () => ({ Component: (await import("../features/downloads/DownloadDetail")).DownloadDetail }),
            HydrateFallback: () => <Loading label="Loading the download" />,
          },
          {
            path: "storage",
            lazy: async () => ({ Component: (await import("../features/storage/StorageScreen")).StorageScreen }),
            HydrateFallback: () => <Loading label="Loading storage" />,
          },
          {
            path: "machines",
            lazy: async () => ({ Component: (await import("../features/fleet/Machines")).Machines }),
            HydrateFallback: () => <Loading label="Loading machines" />,
          },
          {
            path: "machines/:machine/runs/:run",
            lazy: async () => ({ Component: (await import("../features/fleet/RemoteRun")).RemoteRun }),
            HydrateFallback: () => <Loading label="Loading the copy" />,
          },
          {
            path: "map",
            lazy: async () => ({ Component: (await import("../features/map/MapScreen")).MapScreen }),
            HydrateFallback: () => <Loading label="Loading map" />,
          },
          {
            path: "resources",
            lazy: async () => ({ Component: (await import("../features/resources/Resources")).Resources }),
            HydrateFallback: () => <Loading label="Loading resources" />,
          },
          {
            path: "settings",
            lazy: async () => ({ Component: (await import("../features/settings/SettingsScreen")).SettingsScreen }),
            HydrateFallback: () => <Loading label="Loading settings" />,
          },
          { path: "*", element: <NotFound /> },
        ],
      },
    ],
  },
];
