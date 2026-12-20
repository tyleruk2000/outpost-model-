import { screen, within } from "@testing-library/react";
import { expect, it } from "vitest";
import { fakeFetch } from "../../test/fakes";
import { renderWithApp } from "../../test/render";
import { TrainingDiagrams } from "./TrainingDiagrams";

const stage = () => screen.getByRole("list", { name: "From text to next-token scores" });

it("shows the chosen character tokeniser's own IDs for c and a", async () => {
  fakeFetch({ "POST /api/tokenisers/tok123/encode": { body: { tokens: [{ id: 5, text: "c" }, { id: 4, text: "a" }], unknown: [] } } });
  renderWithApp(<TrainingDiagrams tokeniser={{ id: "tok123", type: "char" }} />);
  expect(await screen.findByText(/Your chosen tokeniser numbers/)).toHaveTextContent("Your chosen tokeniser numbers c as 5 and a as 4, so a run with it looks up rows 5 and 4.");
  expect(stage()).not.toHaveTextContent("These IDs are examples");
});

it("keeps illustrative IDs, and says so, for a tokeniser that does not split ca into two letters", async () => {
  const fetch = fakeFetch({});
  renderWithApp(<TrainingDiagrams tokeniser={{ id: "bpe1", type: "bpe" }} />);
  expect(stage()).toHaveTextContent("Here 7 stands for c and 3 for a. These IDs are examples.");
  expect(fetch).not.toHaveBeenCalled();
});

it("says what a nat is before the loss table shows penalties in nats, with a glossary link (lab-1tt)", async () => {
  renderWithApp(<TrainingDiagrams tokeniser={{ id: "bpe1", type: "bpe" }} />);
  const definition = screen.getByText(/minus the natural logarithm of the chance/);
  expect(definition).toHaveTextContent("A guess’s penalty is minus the natural logarithm of the chance it gave the target, written in nats: a chance of 50% costs 0.69 nats and a chance of 1% costs 4.61.");
  expect(await within(definition).findByRole("link", { name: "nats" })).toHaveAttribute("href", "/guides/glossary#nat-nats");
  const table = screen.getByRole("table", { name: "Two possible guesses for the same target, t" });
  expect(definition.compareDocumentPosition(table) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
});

it("keeps illustrative IDs when a letter is not in the vocabulary", async () => {
  fakeFetch({ "POST /api/tokenisers/tok9/encode": { body: { tokens: [{ id: 0, text: "c" }, { id: 4, text: "a" }], unknown: [0] } } });
  renderWithApp(<TrainingDiagrams tokeniser={{ id: "tok9", type: "char" }} />);
  await new Promise((resolve) => setTimeout(resolve, 20));
  expect(stage()).toHaveTextContent("These IDs are examples.");
});
