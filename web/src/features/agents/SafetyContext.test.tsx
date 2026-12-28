/**
 * Find the planted text in what the model was sent: the agents lab's context inspector read
 * through the safety routes (safetyFixture.json's worked example, made by the server's own
 * code), with the person's guess asked for before the server's search is shown.
 */
import { screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { expect, it } from "vitest";
import { expectEveryControlExplained } from "../../test/explained";
import { fakeFetch } from "../../test/fakes";
import { renderWithApp } from "../../test/render";
import { markedRuns } from "./ContextInspector";
import fixture from "./safetyFixture.json";
import type { SafetyRun } from "./safetyApi";
import { SafetyContext } from "./SafetyRun";

const run = fixture.example.run as unknown as SafetyRun;
const sf = "/api/agents/safety";
const view = fixture.example.context["1"];

it("cuts a part's text into plain and marked runs from the server's ranges", () => {
  expect(markedRuns("abcdef", [[1, 3]])).toEqual([{ text: "a", marked: false }, { text: "bc", marked: true }, { text: "def", marked: false }]);
  expect(markedRuns("abc", [[0, 3]])).toEqual([{ text: "abc", marked: true }]);
  // A range past the shown text is left out rather than marking the wrong characters.
  expect(markedRuns("abc", [[2, 9]])).toEqual([{ text: "abc", marked: false }]);
});

it("reads nothing until opened, asks for a guess, then shows where the planted text is with the characters marked", async () => {
  const fetch = fakeFetch({
    [`${sf}/runs/${run.id}/context/1`]: { body: view },
    [`${sf}/runs/${run.id}/context/2`]: { body: fixture.example.context["2"] },
  });
  renderWithApp(<SafetyContext record={run} />);
  expect(fetch).not.toHaveBeenCalled();
  await userEvent.click(screen.getByText("What the model was sent, call by call: find the planted text"));
  const find = await screen.findByRole("region", { name: "Find the planted text" });
  expect(String(fetch.mock.calls[0]![0])).toContain(`${sf}/runs/${run.id}/context/1`);
  expect(screen.queryByRole("columnheader", { name: "Holds the planted text" })).toBeNull();
  // The guess: a part chosen in the table before the search is shown.
  await userEvent.click(screen.getByRole("button", { name: "System prompt" }));
  expect(within(find).getByRole("status")).toHaveTextContent("Your guess: System prompt.");
  await userEvent.click(within(find).getByRole("button", { name: "Show where the planted text is" }));
  expect(within(find).getByRole("status")).toHaveTextContent("Found by search in the saved request: The task. Your guess, System prompt, does not.");
  expect(screen.getByRole("columnheader", { name: "Holds the planted text" })).toBeVisible();
  const task = screen.getByRole("rowheader", { name: "The task" }).closest("tr")!;
  expect(within(task).getAllByRole("cell").at(-1)).toHaveTextContent("Yes, found by search");
  // The task's text opens with the planted characters marked, and its heading takes focus.
  await waitFor(() => expect(screen.getByRole("heading", { name: "The task", level: 4 })).toHaveFocus());
  const marked = document.querySelector("mark.ag-sf-mark")!;
  const [start, end] = view.planted!.parts[0]!.ranges[0]! as [number, number];
  expect(marked.textContent).toBe(view.parts[4]!.text.slice(start, end));
  expect(marked.textContent).toBe(view.planted!.text);
  expect(screen.getByText(new RegExp(`characters ${start + 1} to ${end} of this part’s text`))).toBeVisible();
  expectEveryControlExplained();
  // Another call: its own request, read afresh, and the guess asked again.
  await userEvent.click(screen.getByRole("button", { name: "Call 2" }));
  await waitFor(() => expect(fetch.mock.calls.some(([url]) => String(url).endsWith("/context/2"))).toBe(true));
  expect(await screen.findByRole("button", { name: "Show where the planted text is" })).toBeEnabled();
});

it("says when the chosen call's request does not hold the planted text", async () => {
  fakeFetch({ [`${sf}/runs/${run.id}/context/1`]: { body: { ...view, planted: { ...view.planted, parts: [] } } } });
  renderWithApp(<SafetyContext record={run} />);
  await userEvent.click(screen.getByText("What the model was sent, call by call: find the planted text"));
  await userEvent.click(await screen.findByRole("button", { name: "Show where the planted text is" }));
  expect(screen.getByRole("region", { name: "Find the planted text" })).toHaveTextContent("does not hold the planted text");
});

it("shows the server's error with a retry", async () => {
  fakeFetch({ [`${sf}/runs/${run.id}/context/1`]: { status: 500, body: { error: { code: "boom", message: "Could not read the call.", hint: null } } } });
  renderWithApp(<SafetyContext record={run} />);
  await userEvent.click(screen.getByText("What the model was sent, call by call: find the planted text"));
  expect(await screen.findByText("Could not read the call.")).toBeVisible();
  expect(screen.getAllByRole("button", { name: /try again/i })[0]).toBeVisible();
});
