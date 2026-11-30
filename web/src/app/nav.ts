/** The six steps in making a model, followed by the shared tools and guides. */
export interface NavItem {
  path: string;
  label: string;
  utility?: boolean;
}

export const navItems: NavItem[] = [
  { path: "/datasets", label: "Datasets" },
  { path: "/tokenisers", label: "Tokenisers" },
  { path: "/train", label: "Train" },
  { path: "/runs", label: "Runs" },
  { path: "/explore", label: "Explore" },
  { path: "/chat", label: "Chat" },
  { path: "/learn", label: "Learning path", utility: true },
  { path: "/guides", label: "Guides", utility: true },
  { path: "/recorder", label: "Outpost recorder", utility: true },
  { path: "/downloads", label: "Downloads and tasks", utility: true },
  { path: "/storage", label: "Storage", utility: true },
  { path: "/map", label: "Map", utility: true },
  { path: "/resources", label: "Resources", utility: true },
  { path: "/settings", label: "Settings", utility: true },
];
