import { matchRoutes } from "react-router";

/** The six steps in making a model, followed by the shared tools and guides. */
type SectionAccent = "datasets" | "tokenisers" | "train" | "runs" | "explore" | "chat" | "recorder";

export interface NavItem {
  path: string;
  label: string;
  utility?: boolean;
  accent?: SectionAccent;
  relatedPaths?: readonly string[];
}

export const navItems: NavItem[] = [
  { path: "/datasets", label: "Datasets", accent: "datasets", relatedPaths: ["/datasets/:id"] },
  { path: "/tokenisers", label: "Tokenisers", accent: "tokenisers", relatedPaths: ["/tokenisers/:id"] },
  { path: "/train", label: "Train", accent: "train", relatedPaths: ["/train/*"] },
  {
    path: "/runs", label: "Runs", accent: "runs",
    relatedPaths: ["/runs/:id", "/runs/:id/one-step", "/runs/:id/timeline", "/experiments/:id"],
  },
  { path: "/explore", label: "Explore", accent: "explore", relatedPaths: ["/explore/*"] },
  { path: "/microscope", label: "Model microscope", utility: true },
  { path: "/chat", label: "Chat", accent: "chat", relatedPaths: ["/chat/*"] },
  { path: "/ngram", label: "N-gram lab", utility: true, relatedPaths: ["/ngram/:modelId"] },
  { path: "/classic", label: "Classic models", utility: true, relatedPaths: ["/classic/:view"] },
  { path: "/model-tree", label: "Model tree", utility: true },
  { path: "/embeddings", label: "Embeddings", utility: true, relatedPaths: ["/embeddings/:bundleId"] },
  { path: "/knowledge", label: "Knowledge-base lab", utility: true, relatedPaths: ["/knowledge/*"] },
  { path: "/agents", label: "Agents lab", utility: true, relatedPaths: ["/agents/*"] },
  { path: "/learn", label: "Learning path", utility: true, relatedPaths: ["/learn/*"] },
  { path: "/tiny-laboratory", label: "Tiny laboratory", utility: true },
  { path: "/coding-laboratory", label: "Coding laboratory", utility: true },
  { path: "/guides", label: "Guides", utility: true, relatedPaths: ["/guides/:slug", "/guides/source/*"] },
  { path: "/recorder", label: "Outpost recorder", utility: true, accent: "recorder" },
  { path: "/downloads", label: "Downloads and tasks", utility: true, relatedPaths: ["/downloads/:id"] },
  { path: "/storage", label: "Storage", utility: true },
  { path: "/map", label: "Map", utility: true },
  { path: "/resources", label: "Resources", utility: true },
  { path: "/settings", label: "Settings", utility: true },
];

// Match the screen's full path, including the detail routes owned by a feature.
const sectionRoutes = navItems.flatMap(item =>
  [item.path, ...(item.relatedPaths ?? [])].map(path => ({ path, item })),
);

export function currentNavItem(pathname: string): NavItem | undefined {
  return matchRoutes(sectionRoutes, pathname)?.[0]?.route.item;
}
