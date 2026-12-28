import { matchRoutes } from "react-router";

/**
 * The menu, grouped for someone learning: where to start, the six numbered steps of
 * making a model, the screens that look closer at one, what is built with models,
 * practice and reference, and the lab's own housekeeping.
 */
type SectionAccent = "datasets" | "tokenisers" | "train" | "runs" | "explore" | "chat" | "recorder";

export type NavGroupId = "start" | "make" | "closer" | "build" | "practise" | "lab";

export interface NavGroup {
  id: NavGroupId;
  title: string;
}

export const navGroups: readonly NavGroup[] = [
  { id: "start", title: "Start" },
  { id: "make", title: "Make a model, step by step" },
  { id: "closer", title: "Look closer" },
  { id: "build", title: "Build with models" },
  { id: "practise", title: "Practise and reference" },
  { id: "lab", title: "Lab" },
];

export interface NavItem {
  path: string;
  label: string;
  group: NavGroupId;
  /** Not one of the six numbered steps. */
  utility?: boolean;
  accent?: SectionAccent;
  relatedPaths?: readonly string[];
}

export const navItems: NavItem[] = [
  { path: "/start", label: "Start here", group: "start", utility: true },
  { path: "/courses", label: "Courses", group: "start", utility: true, relatedPaths: ["/courses/:courseId", "/courses/:courseId/*"] },
  { path: "/learn", label: "Learning path", group: "start", utility: true, relatedPaths: ["/learn/*"] },
  { path: "/tiny-laboratory", label: "Tiny laboratory", group: "start", utility: true },
  { path: "/guides", label: "Guides", group: "start", utility: true, relatedPaths: ["/guides/:slug", "/guides/source/*"] },
  { path: "/datasets", label: "Datasets", group: "make", accent: "datasets", relatedPaths: ["/datasets/:id"] },
  { path: "/tokenisers", label: "Tokenisers", group: "make", accent: "tokenisers", relatedPaths: ["/tokenisers/:id"] },
  // The menu opens Train on its short experiment, the learner's first run; the other
  // tabs, "A run of your own" at /train among them, are one tab away.
  { path: "/train/lesson", label: "Train", group: "make", accent: "train", relatedPaths: ["/train", "/train/*"] },
  {
    path: "/runs", label: "Runs", group: "make", accent: "runs",
    relatedPaths: ["/runs/:id", "/runs/:id/one-step", "/runs/:id/timeline", "/experiments/:id"],
  },
  { path: "/explore", label: "Explore", group: "make", accent: "explore", relatedPaths: ["/explore/*"] },
  { path: "/chat", label: "Chat", group: "make", accent: "chat", relatedPaths: ["/chat/*"] },
  { path: "/microscope", label: "Model microscope", group: "closer", utility: true },
  { path: "/intervene", label: "Swap one activation", group: "closer", utility: true },
  { path: "/inference", label: "Inside a reply", group: "closer", utility: true },
  { path: "/ngram", label: "N-gram lab", group: "closer", utility: true, relatedPaths: ["/ngram/:modelId"] },
  { path: "/classic", label: "Classic models", group: "closer", utility: true, relatedPaths: ["/classic/:view"] },
  { path: "/model-tree", label: "Model tree", group: "closer", utility: true },
  { path: "/evaluation", label: "Evaluation lab", group: "build", utility: true, relatedPaths: ["/evaluation/*"] },
  { path: "/distil", label: "Teach a small model", group: "build", utility: true },
  { path: "/narrow", label: "A narrow model for a search box", group: "build", utility: true },
  { path: "/hub-model", label: "Use a model from the Hub", group: "build", utility: true, relatedPaths: ["/hub-model/*"] },
  { path: "/embeddings", label: "Embeddings", group: "build", utility: true, relatedPaths: ["/embeddings/:bundleId"] },
  { path: "/knowledge", label: "Knowledge-base lab", group: "build", utility: true, relatedPaths: ["/knowledge/*"] },
  { path: "/agents", label: "Agents lab", group: "build", utility: true, relatedPaths: ["/agents/*"] },
  { path: "/edge", label: "Speed, size and quality", group: "build", utility: true },
  { path: "/recorder", label: "Outpost recorder", group: "build", utility: true, accent: "recorder" },
  { path: "/coding-laboratory", label: "Coding laboratory", group: "practise", utility: true },
  { path: "/map", label: "Map", group: "practise", utility: true },
  { path: "/resources", label: "Resources", group: "practise", utility: true },
  { path: "/downloads", label: "Downloads and tasks", group: "lab", utility: true, relatedPaths: ["/downloads/:id"] },
  { path: "/storage", label: "Storage", group: "lab", utility: true },
  { path: "/machines", label: "Machines", group: "lab", utility: true },
  { path: "/settings", label: "Settings", group: "lab", utility: true },
];

/** The number a step of "Make a model" shows (1 to 6), or undefined for any other screen. */
export function stepNumber(item: NavItem): number | undefined {
  if (item.utility) return undefined;
  return navItems.filter(entry => !entry.utility).indexOf(item) + 1;
}

// Match the screen's full path, including the detail routes owned by a feature.
const sectionRoutes = navItems.flatMap(item =>
  [item.path, ...(item.relatedPaths ?? [])].map(path => ({ path, item })),
);

export function currentNavItem(pathname: string): NavItem | undefined {
  return matchRoutes(sectionRoutes, pathname)?.[0]?.route.item;
}
