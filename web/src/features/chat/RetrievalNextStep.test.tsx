import { screen, within } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { renderWithApp } from "../../test/render";
import { RetrievalNextStep } from "./RetrievalNextStep";

describe("RetrievalNextStep", () => {
  it("names what Chat cannot do, what retrieval adds, and links to the Knowledge-base lab", () => {
    renderWithApp(<RetrievalNextStep runId="2be5ecaaaaaa" kind="gpt" />);
    const next = screen.getByRole("region", { name: "Next step: let the model read your documents" });
    expect(next).toHaveTextContent("it cannot look anything up");
    expect(next).toHaveTextContent("Model only");
    expect(next).toHaveTextContent("Model with RAG");
    expect(within(next).getByRole("link", { name: "Open the Knowledge-base lab" })).toHaveAttribute("href", "/knowledge");
    // The model being chatted with can answer there too: its run is named.
    expect(next).toHaveTextContent("Answer model run");
    // The same eight characters the Answer model run list shows (knowledge/Teaching.tsx short).
    expect(next).toHaveTextContent("listed with 2be5ecaa under Answer model run");
  });

  it("does not offer the run where the Knowledge-base lab cannot use it", () => {
    renderWithApp(<RetrievalNextStep runId="2be5ecaaaaaa" kind="other-generator" />);
    const next = screen.getByRole("region", { name: "Next step: let the model read your documents" });
    expect(next).not.toHaveTextContent("Answer model run");
    expect(within(next).getByRole("link", { name: "Open the Knowledge-base lab" })).toBeInTheDocument();
  });
});
