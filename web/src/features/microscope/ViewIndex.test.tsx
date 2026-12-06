import { screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it } from "vitest";
import { renderWithApp } from "../../test/render";
import { MicroscopeViewIndex, VIEW_GROUPS } from "./ViewIndex";

const search = (view: string | undefined) => (view ? `run=abc&view=${view}` : "run=abc");

describe("MicroscopeViewIndex", () => {
  it("offers every view once, grouped by the question it answers, Model stages first", () => {
    const all = VIEW_GROUPS.flatMap((group) => group.views);
    expect(all).toEqual(["stages", "architecture", "tensors", "targets", "token-frequencies", "embeddings", "prompt", "metrics", "debugger"]);
    renderWithApp(<MicroscopeViewIndex view={undefined} searchFor={search} />);
    const nav = screen.getByRole("navigation", { name: "Microscope views" });
    const lists = within(nav).getAllByRole("list");
    ["Start here", "How is it built?", "What did it learn from?", "What has it learned?", "How did training go?"]
      .forEach((question, at) => expect(lists[at]).toHaveAccessibleName(question));
    expect(within(nav).getAllByRole("link").map((link) => link.getAttribute("aria-label"))).toEqual([
      "Model stages", "Architecture", "Saved tensors", "Training data and targets", "Token frequencies", "Embedding maps",
      "Prompt inspector", "Training measurements", "Training debugger",
    ]);
  });

  it("marks the view open, links each to its address and says in a line what each shows", () => {
    renderWithApp(<MicroscopeViewIndex view="architecture" searchFor={search} />);
    const architecture = screen.getByRole("link", { name: "Architecture" });
    expect(architecture).toHaveAttribute("aria-current", "page");
    expect(architecture).toHaveAttribute("href", "/?run=abc&view=architecture");
    expect(architecture).toHaveAccessibleDescription("Its layers and parts, with their sizes.");
    expect(screen.getByRole("link", { name: "Model stages" })).not.toHaveAttribute("aria-current");
  });

  it("folds into one button on a phone that names the view open, and folds again once one is chosen", async () => {
    renderWithApp(<MicroscopeViewIndex view="metrics" searchFor={search} />);
    const toggle = screen.getByRole("button", { name: "View 8 of 9: Training measurements" });
    expect(toggle).toHaveAttribute("aria-expanded", "false");
    await userEvent.click(toggle);
    expect(toggle).toHaveAttribute("aria-expanded", "true");
    await userEvent.click(screen.getByRole("link", { name: "Saved tensors" }));
    expect(toggle).toHaveAttribute("aria-expanded", "false");
  });
});
