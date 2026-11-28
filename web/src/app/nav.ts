/** The six places in the lab, in the order a first model is made. */
export interface NavItem {
  path: string;
  label: string;
}

export const navItems: NavItem[] = [
  { path: "/datasets", label: "Datasets" },
  { path: "/tokenisers", label: "Tokenisers" },
  { path: "/train", label: "Train" },
  { path: "/runs", label: "Runs" },
  { path: "/explore", label: "Explore" },
  { path: "/chat", label: "Chat" },
];
