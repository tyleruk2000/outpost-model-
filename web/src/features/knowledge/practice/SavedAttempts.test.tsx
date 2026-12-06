import { screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, expect, it, vi } from "vitest";
import { expectEveryControlExplained } from "../../../test/explained";
import { fakeFetch } from "../../../test/fakes";
import { renderWithApp } from "../../../test/render";
import { SavedAttempts, type SavedAttempt } from "./SavedAttempts";

afterEach(() => vi.unstubAllGlobals());

const id = "a".repeat(32);
const row: SavedAttempt = { id, kind: "search", case_id: "follow-up", question: "What does the relay do?",
  created_at: "2026-12-06T10:00:00+00:00", bytes: 4096, damaged: false };
const preview = { kind: "practice-attempt", id, noun: "practice attempt", files: 1, bytes: 4096, used_by: [], working: null, blocked: false,
  token: "1.t", expires_in: 600,
  items: [{ kind: "practice attempt", id, name: "Practice search for “What does the relay do?”", path: `knowledge_bases/practice/${id}.json`, files: 1, bytes: 4096, used_by: [] }] };

async function openList() {
  renderWithApp(<SavedAttempts />);
  await userEvent.click(screen.getByText("Saved attempts on this computer"));
}

it("reads nothing until opened, then lists each attempt with its size", async () => {
  const net = fakeFetch({ "/api/knowledge/practice/saved": { body: [row] } });
  renderWithApp(<SavedAttempts />);
  expect(net).not.toHaveBeenCalled();
  await userEvent.click(screen.getByText("Saved attempts on this computer"));
  expect(await screen.findByText("1 attempt takes 4.1 kB, measured now.")).toBeVisible();
  expect(screen.getByText("What does the relay do?")).toBeVisible();
  expect(screen.getByRole("link", { name: "Open this attempt" })).toHaveAttribute("href", `/knowledge/practice/saved/${id}`);
  expectEveryControlExplained();
});

it("deletes one attempt after its preview and says what went", async () => {
  let listed = [row];
  const sent: unknown[] = [];
  fakeFetch({
    "/api/knowledge/practice/saved": () => ({ body: listed }),
    [`/api/deletions/practice-attempt/${id}`]: { body: preview },
    [`POST /api/deletions/practice-attempt/${id}`]: init => { sent.push(JSON.parse(String(init?.body))); listed = []; return { body: { files: 1, bytes: 4096, deleted: preview.items } }; },
  });
  await openList();
  await userEvent.click(await screen.findByRole("button", { name: /^Delete: Passages found/ }));
  const question = await screen.findByRole("region", { name: "Delete this practice attempt?" });
  expect(within(question).getByText(`knowledge_bases/practice/${id}.json`)).toBeVisible();
  expectEveryControlExplained();
  await userEvent.click(within(question).getByRole("button", { name: "Delete what is listed" }));
  expect(sent).toEqual([{ token: "1.t" }]);
  const done = await screen.findByText(/^Deleted the practice attempt “Passages found/);
  await waitFor(() => expect(done).toHaveFocus());
  expect(await screen.findByText("No saved attempts")).toBeVisible();
});

it("shows a loading line while the list is read", async () => {
  vi.stubGlobal("fetch", vi.fn(() => new Promise(() => {})));
  await openList();
  expect(await screen.findByText("Listing the saved attempts…")).toBeVisible();
});

it("shows the error with Try again", async () => {
  fakeFetch({ "/api/knowledge/practice/saved": { status: 500, body: { error: { code: "boom", message: "The list could not be read.", hint: null } } } });
  await openList();
  expect(await screen.findByRole("alert")).toHaveTextContent("The list could not be read.");
  expect(screen.getByRole("button", { name: "Try again" })).toBeVisible();
});

it("says when nothing is saved", async () => {
  fakeFetch({ "/api/knowledge/practice/saved": { body: [] } });
  await openList();
  expect(await screen.findByText("No saved attempts")).toBeVisible();
});

it("lists a damaged attempt so it can still be deleted, without an Open link", async () => {
  fakeFetch({ "/api/knowledge/practice/saved": { body: [{ ...row, kind: null, question: null, created_at: null, damaged: true }] } });
  await openList();
  expect(await screen.findByText("A saved attempt that can no longer be read")).toBeVisible();
  expect(screen.queryByRole("link", { name: "Open this attempt" })).toBeNull();
  expect(screen.getByRole("button", { name: "Delete: A saved attempt that can no longer be read" })).toBeVisible();
});
