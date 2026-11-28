/**
 * Every screen and its address. Each feature in `features/<name>/` registers its
 * screen here, in place of its placeholder; paths end in `/*` so a feature can have
 * pages of its own beneath it (such as `/runs/<id>`).
 */

import { Navigate, type RouteObject } from "react-router";
import { DatasetsScreen } from "../features/datasets/DatasetsScreen";
import { RunsScreen } from "../features/runs/RunsScreen";
import { TokenisersScreen } from "../features/tokenisers/TokenisersScreen";
import { TrainScreen } from "../features/train/TrainScreen";
import { Layout } from "./Layout";
import { NotFound, PlaceholderPage, RouteError } from "./Placeholder";

export { navItems } from "./nav";

export const appRoutes: RouteObject[] = [
  {
    path: "/",
    element: <Layout />,
    children: [
      {
        errorElement: <RouteError />,
        children: [
          { index: true, element: <Navigate to="/datasets" replace /> },
          { path: "datasets/*", element: <DatasetsScreen /> },
          { path: "tokenisers/*", element: <TokenisersScreen /> },
          { path: "train/*", element: <TrainScreen /> },
          { path: "runs/*", element: <RunsScreen /> },
          { path: "explore/*", element: <PlaceholderPage title="Explore" lede="One checkpoint opened up: a prompt followed through every layer." topic="the_model" /> },
          { path: "chat/*", element: <PlaceholderPage title="Chat" lede="A trained model continuing a conversation, one token at a time." /> },
          { path: "*", element: <NotFound /> },
        ],
      },
    ],
  },
];
