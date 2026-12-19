import { screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { expect, it } from "vitest";
import { loadExplain } from "../../content/explain";
import { fakeFetch } from "../../test/fakes";
import { renderWithApp } from "../../test/render";
import { Panel } from "./Panel";

it("shows a panel's several teaching texts as tabs after its own content, one at a time, by keyboard too", async () => {
  fakeFetch({});
  const [odds, temperature, topK] = await Promise.all(["next_token_odds", "temperature", "top_k"].map(topic => loadExplain(topic as never)));
  renderWithApp(<Panel section="odds" title="Next-token odds" lede="The odds." topics={["next_token_odds", "temperature", "top_k"]}>
    <p>The picture</p>
  </Panel>);
  const tabs = within(screen.getByRole("tablist", { name: "Teaching texts for this panel" }));
  const first = await tabs.findByRole("tab", { name: odds!.title });
  expect(first).toHaveAttribute("aria-selected", "true");
  expect(await screen.findByRole("complementary", { name: odds!.title })).toBeInTheDocument();
  expect(screen.queryByRole("complementary", { name: temperature!.title })).not.toBeInTheDocument();
  expect(screen.getByText("The picture").compareDocumentPosition(first) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
  first.focus();
  await userEvent.keyboard("{ArrowRight}");
  expect(await tabs.findByRole("tab", { name: temperature!.title, selected: true })).toHaveFocus();
  expect(await screen.findByRole("complementary", { name: temperature!.title })).toBeInTheDocument();
  expect(screen.queryByRole("complementary", { name: odds!.title })).not.toBeInTheDocument();
  await userEvent.keyboard("{End}");
  expect(await tabs.findByRole("tab", { name: topK!.title, selected: true })).toHaveFocus();
});
