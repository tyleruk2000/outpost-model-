import { render, screen } from "@testing-library/react";
import { MemoryRouter } from "react-router";
import { expect, it } from "vitest";
import { LearningGuide } from "./LearningGuide";

// The support pages' guides drew a row of their own words ("Source → Transfer → Local files").
// Each page below the guide shows the real thing: the transfers with their progress, the disk
// and the saved steps by size, a reply from the local chat API, and the tools by topic.
it.each(["downloads", "storage", "settings", "resources"] as const)("the %s guide draws no row of vocabulary boxes", topic => {
  render(<MemoryRouter><LearningGuide topic={topic} /></MemoryRouter>);
  expect(screen.queryByRole("figure", { name: "Follow the steps" })).not.toBeInTheDocument();
  // The guide itself stays: its title, its first action and its links.
  expect(screen.getByText("Try this first.")).toBeInTheDocument();
  expect(screen.getByRole("link", { name: "Start from zero: the learning path" })).toBeInTheDocument();
});
