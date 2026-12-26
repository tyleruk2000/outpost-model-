import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter, Route, Routes } from "react-router";
import { expect, it } from "vitest";
import { Guides } from "./Guides";
import { GuideReader, GuideSource } from "./GuideReader";
import { readerPaths } from "./catalogue";
import { guideHref } from "../../content/guideSlugs";
import { expectEveryControlExplained } from "../../test/explained";

function open(path: string) {
  render(<MemoryRouter initialEntries={[path]}>
    <Routes>
      <Route path="/guides" element={<Guides />} />
      <Route path="/guides/:slug" element={<GuideReader />} />
      <Route path="/guides/source/*" element={<GuideSource />} />
    </Routes>
  </MemoryRouter>);
}

it("lists every reader document in the grouped contents", () => {
  open("/guides");
  // readerPaths are the files the glob in catalogue.ts bundled. The server's test_guides.py
  // checks that every reader Markdown file is listed in guideCatalogue.json, and
  // catalogue.test.ts checks that every listed path is among readerPaths.
  const files = readerPaths.map(path => guideHref(path)).sort();
  expect(files).toContain(guideHref("exercises/07_mlp/HINTS.md"));
  const contents = within(screen.getByRole("navigation", { name: "Guide contents" }));
  expect(contents.getAllByRole("heading", { level: 2 }).length).toBeGreaterThan(4);
  expect(contents.getAllByRole("link").map(link => link.getAttribute("href")).sort()).toEqual(files);
});

it("finds a guide by a phrase in its body and focuses the reader when opened", async () => {
  const user = userEvent.setup();
  open("/guides");
  const search = screen.getByRole("searchbox", { name: "Search guides" });
  expectEveryControlExplained();
  await user.type(search, "a7zzbq9uf");
  expect(screen.getByText("No guides found")).toBeVisible();
  await user.clear(search);
  await user.type(search, "MODELLAB_THREADS");
  const result = within(screen.getByRole("navigation", { name: "Guide contents" }));
  await user.click(result.getByRole("link", { name: "Model lab" }));
  expect(await screen.findByRole("heading", { name: "Model lab", level: 1 })).toHaveFocus();
});

it("follows a table-of-contents link to a focusable heading", async () => {
  const user = userEvent.setup();
  open(guideHref("README.md"));
  const onPage = within(screen.getByRole("navigation", { name: "On this page" }));
  await user.click(onPage.getByRole("link", { name: "Requirements" }));
  expect(screen.getByRole("heading", { name: "Requirements", level: 2 })).toHaveFocus();
});

it("opens known source and focuses the selected line", async () => {
  open("/guides/source/server/modellab/model/gpt.py#L8-L12");
  expect(await screen.findByRole("heading", { name: "gpt.py", level: 1 })).toBeVisible();
  expect(screen.getByText("server/modellab/model/gpt.py")).toBeVisible();
  expect(screen.getByText("Read this file from the Model lab checkout. Use the guide for instructions to run an example.")).toBeVisible();
  expect(document.getElementById("L8")).toHaveFocus();
  expect(document.getElementById("L12")).toHaveAttribute("data-selected", "true");
  expect(document.querySelector("#L8 .source-string")).toBeVisible();
  const summary = screen.getByText(/Read gpt.py/);
  expect(summary.closest("details")).toHaveAttribute("open");
  await userEvent.click(summary);
  expect(summary.closest("details")).not.toHaveAttribute("open");
});

it("focuses the selected line in the same commit that shows it, before the browser paints", async () => {
  // A MutationObserver callback runs as a microtask straight after React's commit, before
  // the browser paints and before any later task. Focus set in a passive effect would
  // land in a later task, after paint, and race whatever runs in between.
  let focusedWhenShown: Element | null | undefined;
  const observer = new MutationObserver(() => {
    if (focusedWhenShown === undefined && document.getElementById("L8")) focusedWhenShown = document.activeElement;
  });
  observer.observe(document.body, { childList: true, subtree: true });
  try {
    open("/guides/source/server/modellab/model/gpt.py#L8-L12");
    await screen.findByRole("heading", { name: "gpt.py", level: 1 });
  } finally {
    observer.disconnect();
  }
  expect(focusedWhenShown).toBe(document.getElementById("L8"));
});

it("explains an unknown source path and links back to Guides", () => {
  open("/guides/source/server/modellab/config.py");
  expect(screen.getByText("Source unavailable")).toBeVisible();
  expect(screen.queryByText(/Read this file from the Model lab checkout/)).not.toBeInTheDocument();
  expect(screen.getByRole("link", { name: "Guide contents" })).toHaveAttribute("href", "/guides");
});

it("points a newcomer to the learning path and the ordered concept guides before the full list", () => {
  open("/guides");
  const start = screen.getByText(/New to AI\?/);
  expect(within(start).getByRole("link", { name: "Learning path" })).toHaveAttribute("href", "/learn");
  expect(within(start).getByRole("link", { name: "Concept guides" })).toHaveAttribute("href", guideHref("docs/concepts/README.md"));
});
