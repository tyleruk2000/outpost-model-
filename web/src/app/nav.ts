/** The six steps in making a model, followed by the background work shared by them. */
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
  { path: "/downloads", label: "Downloads and tasks", utility: true },
];
