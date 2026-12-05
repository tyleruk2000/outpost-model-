import { screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, expect, it, vi } from "vitest";
import example from "../../../../../server/modellab/knowledge/practice/example.json";
import inputs from "../../../../../server/modellab/knowledge/practice/inputs.json";
import { expectEveryControlExplained } from "../../../test/explained";
import { fakeFetch } from "../../../test/fakes";
import { renderWithApp } from "../../../test/render";
import { PracticeScreen } from "./PracticeScreen";

afterEach(() => vi.unstubAllGlobals());

it("explains the practice controls on the recorded example without running a model", async () => {
  const net = fakeFetch({
    "/api/knowledge/practice": { body: { fixture_id: inputs.fixture_id, input_sha256: example.input_sha256, cases: inputs.cases } },
    "/api/knowledge/practice/example": { body: example },
  });
  renderWithApp(<PracticeScreen />, { path: "/knowledge/practice" });
  expect(await screen.findByRole("combobox", { name: "Practice question" })).toBeVisible();
  await userEvent.click(screen.getByRole("button", { name: "Open recorded example" }));
  expect(await screen.findByText("Recorded public practice")).toBeVisible();
  await userEvent.click(screen.getByText("Try the same exercise with local tools"));
  expectEveryControlExplained();
  expect(screen.getByRole("combobox", { name: "Passages given to Qwen" })).toBeInTheDocument();
  expect(net.mock.calls.every(([, init]) => (init?.method ?? "GET") === "GET")).toBe(true);
});
