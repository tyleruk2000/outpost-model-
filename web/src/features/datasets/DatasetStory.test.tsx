import { screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it } from "vitest";
import type { DatasetInfo } from "../../api/types";
import { renderWithApp } from "../../test/render";
import { DatasetStory } from "./DatasetStory";

const base: DatasetInfo = {
  id: "sample-id", name: "My text", source_dir: null, files: [{ path: "sample.txt", chars: 19779 }],
  skipped: [], train_chars: 17802, val_chars: 1977, created_at: "2026-11-29", preview: "Text",
};
const sample = { type: "sample", label: "Sample", files: 1, chars: 19779 };

describe("Dataset build story", () => {
  it("leads with the recorded workflow and keeps the source history available on demand", async () => {
    renderWithApp(<DatasetStory dataset={{ ...base, sources: [sample], cleaning: { steps: [] } }} />);
    const flow = within(screen.getByRole("figure", { name: "From source text to a training dataset" }));
    expect(flow.getByRole("list")).toHaveTextContent("1 saved file entry");
    // The last step names the saved amounts, not only the idea of a split.
    expect(flow.getByRole("list")).toHaveTextContent("17,802 practice and 1,977 held-back characters");
    const origin = screen.getByText(/comes from the lab’s built-in sample/);
    expect(origin).not.toBeVisible();
    const details = screen.getByText("Read the build history", { selector: "summary" });
    await userEvent.click(details);
    expect(origin).toBeVisible();
    expect(details).toHaveFocus();
  });

  it("identifies the built-in sample from its source record, not its name", () => {
    renderWithApp(<DatasetStory dataset={{ ...base, sources: [sample], cleaning: { steps: [] } }} />);
    expect(screen.getByText(/comes from the lab’s built-in sample/)).toBeInTheDocument();
    expect(screen.getByText(/No optional cleaning steps were applied/)).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "Read the saved text" })).toHaveAttribute("href", "/datasets/sample-id?view=data");
  });
  it("does not describe mixed sources as entirely built-in", () => {
    renderWithApp(<DatasetStory dataset={{ ...base, sources: [sample, { ...sample, type: "text", label: "Notes" }] }} />);
    expect(screen.getByText(/combines 2 recorded sources/)).toBeInTheDocument();
    expect(screen.queryByText(/comes from the lab’s built-in sample/)).not.toBeInTheDocument();
  });
  it("recognises imported sample provenance without claiming a fresh sample build", () => {
    renderWithApp(<DatasetStory dataset={{ ...base, sources: [{ ...sample, imported_from: "saved.zip" }] }} />);
    expect(screen.getByText(/includes text imported from a saved dataset/)).toBeInTheDocument();
    expect(screen.queryByText(/comes from the lab’s built-in sample/)).not.toBeInTheDocument();
  });
  it("does not invent origins, cleaning history or split sizes for legacy records", () => {
    renderWithApp(<DatasetStory dataset={{ ...base, name: "Built-in sample", train_chars: null, val_chars: null } as unknown as DatasetInfo} />);
    expect(screen.getByRole("list")).toHaveTextContent("Practice text and held-back text");
    expect(screen.getByText(/source history was not recorded/)).toBeInTheDocument();
    expect(screen.getByText(/Cleaning history was not recorded/)).toBeInTheDocument();
  });
  it("uses recorded cleaning labels when steps exist", () => {
    renderWithApp(<DatasetStory dataset={{ ...base, cleaning: { steps: [{ name: "trim", label: "Trim whitespace" }] } }} />);
    expect(screen.getByText(/Trim whitespace/)).toBeInTheDocument();
    expect(screen.queryByText(/No optional cleaning steps were applied/)).not.toBeInTheDocument();
  });
  it.each(["building", "failed"] as const)("does not present completed steps for %s data", (status) => {
    renderWithApp(<DatasetStory dataset={{ ...base, status }} />);
    expect(screen.queryByRole("heading", { name: "How this dataset got here" })).not.toBeInTheDocument();
    expect(screen.queryByRole("link", { name: "Read the saved text" })).not.toBeInTheDocument();
  });
});
