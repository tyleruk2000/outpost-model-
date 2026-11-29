import { screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import { renderWithApp } from "../test/render";
import { ExplainPanel } from "./ExplainPanel";

// The text's file cannot be fetched (the lab stopped, or a browser keeps the failed download).
vi.mock("../content/explain", async (importOriginal) => {
  const real = await importOriginal<typeof import("../content/explain")>();
  return {
    ...real,
    explainQuery: (topic: string) => ({
      queryKey: ["explain", topic],
      queryFn: () => Promise.reject(new Error("Failed to fetch dynamically imported module")),
      staleTime: Infinity,
    }),
  };
});

describe("ExplainPanel when the text cannot be loaded", () => {
  it("offers to try again, and after a second failure says to reload the page", async () => {
    renderWithApp(<ExplainPanel topic="the_model" />);
    expect(await screen.findByRole("alert")).toHaveTextContent("Failed to fetch dynamically imported module");
    expect(screen.queryByText(/reload the page/)).not.toBeInTheDocument();
    await userEvent.click(screen.getByRole("button", { name: "Try again" }));
    expect(await screen.findByText(/It failed again: reload the page/)).toBeInTheDocument();
  });
});
