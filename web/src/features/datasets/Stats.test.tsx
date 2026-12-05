import { onlineManager } from "@tanstack/react-query";
import { act, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { expect, it, vi } from "vitest";
import type { DatasetInfo } from "../../api/types";
import { fakeFetch } from "../../test/fakes";
import { renderWithApp } from "../../test/render";
import { expectEveryControlExplained } from "../../test/explained";
import { Stats } from "./Stats";

const sample: DatasetInfo = {
  id: "abc", name: "Notes", private: true, source_dir: null, created_at: "", preview: "",
  files: [{ path: "notes.md", chars: 24, source: 0, format: "md" }], skipped: [{ path: "bad.pdf", reason: "No text" }],
  train_chars: 22, val_chars: 2,
  sources: [{ type: "text", label: "My notes", files: 1, chars: 24 }],
  stats: { words: 4, chars: 24, lines: 1, distinct_chars: 10, word_fragments: false, top_chars: [[" ", 3]], top_words: [["café", 2]],
    by_source: [{ source: 0, chars: 24, share: 1 }], by_format: [{ format: "md", chars: 24, share: 1 }],
    line_lengths: { min: 24, max: 24, counts: [1] }, word_ranks: [[1, 2], [2, 1], [3, 1]] }
};

it("renders counts, measured shares, common words, rank and length plots, and the file outcomes", () => {
  renderWithApp(<Stats dataset={sample} />);
  expect(within(screen.getByRole("table", { name: "Sources" })).getByText("100%")).toBeVisible();
  expect(within(screen.getByRole("table", { name: "Formats" })).getByText("md")).toBeVisible();
  expect(screen.getByRole("list", { name: "Commonest words" })).toHaveTextContent("café");
  expect(screen.getByRole("img", { name: /Occurrences against rank/i })).toBeVisible();
  expect(screen.getByRole("img", { name: "Line lengths in characters" })).toBeVisible();
  expect(screen.getByRole("img", { name: "File lengths in characters" })).toBeVisible();
  expect(screen.getByRole("table", { name: "Skipped files" })).toHaveTextContent("No text");
});

it("reads tied counts in the cleaned files, with denominators and the plotted rank subset", () => {
  const stats = { ...sample.stats!, words: 9, top_words: [["café", 3], ["tea", 3]] as [string, number][],
    word_ranks: [[1, 3], [2, 3], [5, 1]] as [number, number][] };
  renderWithApp(<Stats dataset={{ ...sample, stats }} />);
  const words = within(screen.getByRole("region", { name: "Commonest words" }));
  expect(words.getByText(/café.*tea.*tie.*3 of the 9 counted words/)).toBeVisible();
  expect(words.getByText(/2 word forms.*cleaned files before splitting/)).toBeVisible();
  const ranks = within(screen.getByRole("region", { name: "Word frequency against rank" }));
  expect(ranks.getByText(/3 recorded ranks.*rank 5/)).toBeVisible();
  expect(ranks.getByText(/Ranks between dots can be absent/)).toBeVisible();
});

it("does not claim an exact word share for approximate counts", () => {
  renderWithApp(<Stats dataset={{ ...sample, stats: { ...sample.stats!, words_approximate: true } }} />);
  const words = within(screen.getByRole("region", { name: "Commonest words" }));
  expect(words.getByText(/café.*largest displayed count.*2/)).toBeVisible();
  expect(words.queryByText(/of the 4 counted words/)).toBeNull();
});

it("searches private text only on submit, continues a partial search, and shows the actual context", async () => {
  const calls = fakeFetch({ "POST /api/datasets/abc/search": init => {
    const body = JSON.parse(String(init?.body));
    expect(body.query).toBe("café");
    return { body: body.cursor ? { count: 1, next: null, matches: [
      { before: "A real ", match: "Café", after: " here.", position: 7, document: "notes.md" }
    ] } : { count: 0, matches: [], next: { file: 0, group: 1 } } };
  } });
  renderWithApp(<Stats dataset={sample} />);
  await userEvent.type(screen.getByRole("textbox", { name: "Word or phrase" }), "café");
  expect(calls).not.toHaveBeenCalled();
  await userEvent.click(screen.getByRole("button", { name: "Search text" }));
  expectEveryControlExplained();
  await userEvent.click(await screen.findByRole("button", { name: "Search next part" }));
  expect((await screen.findByText("Café", { selector: "mark" })).parentElement).toHaveTextContent("A real Café here.");
  expect(screen.queryByRole("button", { name: "Search next part" })).toBeNull();
  expect(screen.getByText(/surrounding text can be shorter at the start of a search part/i)).toBeVisible();
});

it("names missing measurements on an older dataset", () => {
  renderWithApp(<Stats dataset={{ ...sample, stats: null, sources: [] }} />);
  expect(screen.getByText("Characters", { selector: "dt" }).closest("div")).toHaveTextContent("24");
  expect(screen.getByText(/word, line and distinct character counts were not recorded/i)).toBeVisible();
  expect(screen.getByText(/line lengths were not recorded/i)).toBeVisible();
  expect(screen.getByRole("table", { name: "Files" })).toHaveTextContent("notes.md");
});

it("keeps the submitted split and phrase with the results, and shows a failed search with a retry", async () => {
  let tries = 0;
  fakeFetch({ "POST /api/datasets/abc/search": init => {
    expect(JSON.parse(String(init?.body))).toEqual({ query: "missing", split: "val" });
    return ++tries === 1 ? { status: 409, body: { error: { code: "search_busy", message: "Two searches are already reading text.", hint: "Try again in a moment." } } } :
      { body: { count: 0, matches: [], next: null, position_unit: "character" } };
  } });
  renderWithApp(<Stats dataset={sample} />);
  await userEvent.type(screen.getByRole("textbox", { name: "Word or phrase" }), "missing");
  await userEvent.selectOptions(screen.getByLabelText("Search in"), "val");
  await userEvent.click(screen.getByRole("button", { name: "Search text" }));
  expect(await screen.findByRole("alert")).toHaveTextContent("Try again in a moment");
  await userEvent.click(screen.getByRole("button", { name: "Try again" }));
  expect(await screen.findByRole("status")).toHaveTextContent("0 matches for missing in validation text. Search complete.");
});

it("shows zero characters when an older manifest records an empty dataset", () => {
  renderWithApp(<Stats dataset={{ ...sample, stats: null, files: [], train_chars: 0, val_chars: 0 }} />);
  expect(screen.getByText("Characters", { selector: "dt" }).closest("div")).toHaveTextContent("0");
});

it("says the original character total is unknown if the only surviving counts belong to non-empty splits", () => {
  renderWithApp(<Stats dataset={{ ...sample, stats: null, files: [] }} />);
  expect(screen.getByText("Characters", { selector: "dt" }).closest("div")).toHaveTextContent("Not recorded");
});

it("qualifies the total and ranks if a long unbroken word was counted in pieces", () => {
  renderWithApp(<Stats dataset={{ ...sample, stats: { ...sample.stats!, word_fragments: true } }} />);
  expect(screen.getByText(/word total.*counts.*ranks may include fragments/i)).toBeVisible();
  expect(screen.queryByText(/lower bounds/i)).toBeNull();
});

it("shows identical passages from identically named files independently", async () => {
  const match = { before: "A ", match: "café", after: " here.", position: 2, document: "notes.md" };
  fakeFetch({ "POST /api/datasets/abc/search": { body: { count: 2, matches: [match, match], next: null, position_unit: "character" } } });
  const errors = vi.spyOn(console, "error");
  try {
    renderWithApp(<Stats dataset={sample} />);
    await userEvent.type(screen.getByRole("textbox", { name: "Word or phrase" }), "café{Enter}");
    const list = await screen.findByRole("list", { name: "Matching passages" });
    expect(within(list).getAllByRole("listitem")).toHaveLength(2);
    expect(errors).not.toHaveBeenCalled();
  } finally {
    errors.mockRestore();
  }
});

it("omits inferred per-file splits when recorded totals alone fit the current rule", () => {
  const files = [{ path: "first.txt", chars: 100 }, { path: "second.txt", chars: 100 }];
  renderWithApp(<Stats dataset={{ ...sample, stats: null, files, train_chars: 182, val_chars: 22 }} />);
  const table = screen.getByRole("table", { name: "Files" });
  expect(within(table).queryByRole("columnheader", { name: /held back/i })).toBeNull();
  expect(within(table).queryByRole("columnheader", { name: /training/i })).toBeNull();
});

it("qualifies older counts when the manifest never recorded whether long words were split", () => {
  const { word_fragments: omitted, ...older } = sample.stats!;
  renderWithApp(<Stats dataset={{ ...sample, stats: { ...older, words_approximate: true } }} />);
  expect(screen.getByText(/did not record whether long words were counted in pieces/i)).toBeVisible();
  expect(screen.queryByText(/lower bounds/i)).toBeNull();
});

it("searches the local text immediately while the browser reports no internet connection", async () => {
  const fetch = fakeFetch({ "POST /api/datasets/abc/search": { body: { count: 0, matches: [], next: null, position_unit: "character" } } });
  renderWithApp(<Stats dataset={sample} />);
  act(() => onlineManager.setOnline(false));
  try {
    await userEvent.type(screen.getByRole("textbox", { name: "Word or phrase" }), "offline{Enter}");
    expect(fetch).toHaveBeenCalledTimes(1);
    expect(await screen.findByRole("status")).toHaveTextContent("Search complete.");
  } finally {
    act(() => onlineManager.setOnline(true));
  }
});
