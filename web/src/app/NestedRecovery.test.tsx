import { screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { Route, Routes } from "react-router";
import { it, expect, vi } from "vitest";
import { DatasetsScreen } from "../features/datasets/DatasetsScreen";
import { TokenisersScreen } from "../features/tokenisers/TokenisersScreen";
import { RunsScreen } from "../features/runs/RunsScreen";
import { renderWithApp } from "../test/render";

vi.mock("../api/events", () => ({ useLiveEvents: () => undefined }));

it.each([
  ["datasets", DatasetsScreen], ["tokenisers", TokenisersScreen], ["runs", RunsScreen],
] as const)("recovers from an invalid nested %s address", async (feature, Screen) => {
  renderWithApp(<Routes><Route path={`/${feature}/*`} element={<Screen />} /></Routes>, {
    path: `/${feature}/missing/extra`,
  });
  expect(screen.getByRole("heading", { level: 1, name: "Not found" })).toBeVisible();
  const link = screen.getByRole("link", { name: `Back to ${feature}` });
  expect(link).toHaveAttribute("href", `/${feature}`);
  await userEvent.tab();
  expect(link).toHaveFocus();
});
