import { screen, within } from "@testing-library/react";
import { Route, Routes } from "react-router";
import { beforeEach, expect, it } from "vitest";
import { fakeEventSource, fakeFetch } from "../../test/fakes";
import { renderWithApp } from "../../test/render";
import { HubLesson } from "./HubLesson";
import { lessonStatus } from "./statusFixture";

beforeEach(() => {
  fakeEventSource();
});

function mount() {
  const net = fakeFetch({ "/api/hub-lesson": { body: lessonStatus() } });
  renderWithApp(<Routes><Route path="/hub-model/*" element={<HubLesson />} /></Routes>, { path: "/hub-model/kinds" });
  return net;
}

it("lists each kind of model with what goes in and out, its model, size and licence, and whether the lab runs it", async () => {
  mount();
  const table = await screen.findByRole("table", { name: "Kinds of model, with a small open model for each. Recorded from the Hub on 20 December 2026." });
  const rows = within(table).getAllByRole("rowheader").map((cell) => cell.textContent);
  expect(rows).toEqual(["Text generation", "Sentence embeddings", "Image segmentation from a phrase", "Image classification",
    "Speech to text", "Segmentation from a click", "Gated example"]);
  const row = (kind: string) => within(table).getByRole("rowheader", { name: kind }).closest("tr")!;
  expect(row("Text generation")).toHaveTextContent("openai-community/gpt2 at 607a30d7");
  expect(row("Text generation")).toHaveTextContent("548.1 MB");
  expect(row("Text generation")).toHaveTextContent("MIT");
  expect(within(row("Text generation")).getByRole("link", { name: "Fine-tune a saved model" })).toHaveAttribute("href", "/train/fine-tune");
  expect(within(row("Sentence embeddings")).getByRole("link", { name: "Knowledge-base lab" })).toHaveAttribute("href", "/knowledge");
  expect(within(row("Image segmentation from a phrase")).getByRole("link", { name: "Run it here" })).toHaveAttribute("href", "/hub-model/run");
  for (const kind of ["Text generation", "Sentence embeddings", "Image segmentation from a phrase"]) expect(row(kind)).toHaveTextContent("In the lab");
  for (const kind of ["Image classification", "Speech to text", "Segmentation from a click", "Gated example"]) {
    expect(row(kind)).toHaveTextContent("Not in the lab yet");
    expect(within(row(kind)).queryByRole("link")).not.toBeInTheDocument();
  }
  expect(row("Gated example")).toHaveTextContent("3.44 GB");
  expect(row("Gated example")).toHaveTextContent("Not in the lab yet: gated, and needs transformers 5.0.0 or later");
  expect(within(table).getAllByRole("row").slice(1).every((tr) => !tr.textContent?.includes("Not recorded."))).toBe(true);
});

it("downloads nothing and offers no button that acts", async () => {
  const net = mount();
  await screen.findByRole("table", { name: /Kinds of model/ });
  expect(screen.getByText(/Nothing on this step downloads anything/)).toBeInTheDocument();
  expect(within(screen.getByRole("region", { name: "Other kinds of model" })).queryByRole("button")).not.toBeInTheDocument();
  expect(net.mock.calls.map(([input]) => String(input))).toEqual(["/api/hub-lesson"]);
});
