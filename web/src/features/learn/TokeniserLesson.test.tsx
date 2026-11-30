import { screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { expect, it } from "vitest";
import { fakeFetch, type Route } from "../../test/fakes";
import { renderWithApp } from "../../test/render";
import { LearningPath } from "./LearningPath";

const endpoint = "POST /api/tokenisers/lesson";
const lessonUrl = "/learn?lesson=text-and-tokenisation";
const corpusWithoutMerges = {
  rounds: [{ chunks: [{ ids: [97, 98, 99], occurrences: 1 }], pairs: [
    { left: 97, right: 98, count: 1 }, { left: 98, right: 99, count: 1 },
  ], replacements: 0 }],
  merges: [], outcome: "no_repeated_pair", encoding: null,
  vocabulary: { char: ["�", "a", "b", "c"].map((text, id) => ({ id, text })), bpe: ["a", "b", "c"].map((text, id) => ({ id: 97 + id, text })) },
};

it("waits for explicit action, validates edited text, and shows a fit with no repeated pair", async () => {
  const user = userEvent.setup();
  const network = fakeFetch({ [endpoint]: ({ body } = {}) => {
    expect(JSON.parse(String(body))).toEqual({ corpus: "abc" });
    return { body: corpusWithoutMerges };
  } });
  renderWithApp(<LearningPath />, { path: lessonUrl });
  const panel = screen.getByRole("region", { name: "Build two tokenisers" });
  const input = within(panel).getByRole("textbox", { name: "Practice text" });

  expect(network).not.toHaveBeenCalled();
  await user.clear(input);
  expect(within(panel).getByText("Add some practice text to start.")).toBeVisible();
  const run = within(panel).getByRole("button", { name: "Run lesson" });
  expect(run).toBeDisabled();
  await user.type(input, "abc");
  expect(network).not.toHaveBeenCalled();
  await user.click(run);

  expect(await within(panel).findByText(/No pair occurs twice/)).toBeVisible();
  expect(within(panel).queryByRole("button", { name: "Apply this merge" })).not.toBeInTheDocument();
  await user.click(within(panel).getByRole("button", { name: "See the vocabulary" }));
  expect(within(panel).getByRole("heading", { name: "Read the vocabulary" })).toHaveFocus();
});

it("announces fitting and retries a failed request on the same edited text", async () => {
  const user = userEvent.setup();
  let settle: ((value: Route) => void) | undefined;
  let requests = 0;
  fakeFetch({ [endpoint]: ({ body } = {}) => {
    expect(JSON.parse(String(body))).toEqual({ corpus: "abc" });
    if (++requests === 1) return new Promise<Route>(resolve => { settle = resolve; });
    return { body: corpusWithoutMerges };
  } });
  renderWithApp(<LearningPath />, { path: lessonUrl });
  const panel = screen.getByRole("region", { name: "Build two tokenisers" });
  const input = within(panel).getByRole("textbox", { name: "Practice text" });
  await user.clear(input);
  await user.type(input, "abc");
  await user.click(within(panel).getByRole("button", { name: "Run lesson" }));
  expect(within(panel).getByRole("status")).toHaveTextContent("Fitting both tokenisers");
  settle!({ status: 503, body: { error: { code: "down", message: "Try later" } } });
  expect(await within(panel).findByRole("alert")).toHaveTextContent("Try later");
  await user.click(within(panel).getByRole("button", { name: "Try again" }));
  expect(await within(panel).findByRole("heading", { name: "Count neighbouring pairs" })).toHaveFocus();
});
