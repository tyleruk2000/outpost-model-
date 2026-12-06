import { screen } from "@testing-library/react";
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

it("keeps illustrative IDs when a letter is not in the vocabulary", async () => {
  fakeFetch({ "POST /api/tokenisers/tok9/encode": { body: { tokens: [{ id: 0, text: "c" }, { id: 4, text: "a" }], unknown: [0] } } });
  renderWithApp(<TrainingDiagrams tokeniser={{ id: "tok9", type: "char" }} />);
  await new Promise((resolve) => setTimeout(resolve, 20));
  expect(stage()).toHaveTextContent("These IDs are examples.");
});
