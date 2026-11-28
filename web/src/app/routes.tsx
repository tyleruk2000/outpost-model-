/**
 * Every screen and its address. Each feature in `features/<name>/` registers its
 * screen here, in place of its placeholder; paths end in `/*` so a feature can have
 * pages of its own beneath it (such as `/runs/<id>`).
 */

import { Navigate, type RouteObject } from "react-router";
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
          { path: "datasets/*", element: <PlaceholderPage title="Datasets" lede="Text gathered from a folder, split for training and validation." /> },
          { path: "tokenisers/*", element: <PlaceholderPage title="Tokenisers" lede="How text is cut into the tokens a model reads." /> },
          { path: "train/*", element: <PlaceholderPage title="Train" lede="A model's settings, and a training run started from them." /> },
          { path: "runs/*", element: <PlaceholderPage title="Runs" lede="Training runs, live as they train, and the checkpoints they save." /> },
          { path: "explore/*", element: <PlaceholderPage title="Explore" lede="One checkpoint opened up: a prompt followed through every layer." topic="the_model" /> },
          { path: "chat/*", element: <PlaceholderPage title="Chat" lede="A trained model continuing a conversation, one token at a time." /> },
          { path: "*", element: <NotFound /> },
        ],
      },
    ],
  },
];
