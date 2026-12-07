import { act, render, screen } from "@testing-library/react";
import { createMemoryRouter, matchRoutes, RouterProvider } from "react-router";
import { QueryClientProvider } from "@tanstack/react-query";
import { beforeAll, beforeEach, describe, expect, it, vi } from "vitest";
import { fakeEventSource, fakeFetch } from "../test/fakes";
import { layers } from "../features/map/layers";
import { testQueryClient } from "../test/render";
import { appRoutes, navItems } from "./routes";

function renderAt(path: string) {
  const router = createMemoryRouter(appRoutes, { initialEntries: [path] });
  render(
    <QueryClientProvider client={testQueryClient()}>
      <RouterProvider router={router} />
    </QueryClientProvider>,
  );
  return router;
}

describe("routes", () => {
  // "/" is a lazy route that sends a lab with a dataset on to another lazy route. Under Vitest
  // the first load of each screen transforms and evaluates its module graph in this worker,
  // which under a full parallel run was charged to the first test's one-second wait. Loading
  // both once here keeps that wait for what the screens themselves do.
  beforeAll(async () => {
    await import("../features/start/StartScreen");
    await import("../features/datasets/DatasetsScreen");
  });
  beforeEach(() => {
    fakeEventSource();
    fakeFetch({ "/api/system": { body: { device: "cpu", devices: ["cpu"], torch_version: "2", data_dir: "/d", threads: 2 } }, "/api/runs": { body: [] } });
  });

  it("opens the datasets screen first once the lab holds a dataset", async () => {
    fakeFetch({
      "/api/system": { body: { device: "cpu", devices: ["cpu"], torch_version: "2", data_dir: "/d", threads: 2 } }, "/api/runs": { body: [] },
      "/api/tokenisers": { body: [] },
      "/api/datasets": { body: [{ id: "aaaaaaaaaaaa", name: "Notes", files: [], skipped: [], preview: "", source_dir: null,
        train_chars: 1, val_chars: 1, created_at: "2026-12-06T10:00:00Z", status: "ready" }] },
    });
    const router = renderAt("/");
    expect(await screen.findByRole("heading", { level: 1, name: "Datasets" })).toBeInTheDocument();
    expect(router.state.location.pathname).toBe("/datasets");
  });

  it.each(navItems.map((item) => [item.label, item.path]))("has a page for %s", async (label, path) => {
    renderAt(path);
    // Let the lazy route imports finish before waiting for the heading.
    await act(() => vi.dynamicImportSettled());
    // The menu's Train opens its first tab, the short training experiment (changed on purpose).
    const title = path === "/train/lesson" ? "Watch training change a model" : label;
    expect(await screen.findByRole("heading", { level: 1, name: title })).toBeInTheDocument();
  });

  it("links each available Map destination to a registered screen", () => {
    for (const layer of layers) {
      for (const link of layer.links) {
        if (link.document) continue;
        const match = matchRoutes(appRoutes, link.href)?.at(-1);
        expect(match, link.label).toBeDefined();
        expect(match?.route.path, link.label).not.toBe("*");
      }
    }
  });

  it("says when a page does not exist", async () => {
    renderAt("/nowhere");
    expect(await screen.findByRole("heading", { name: "There is no page here" })).toBeInTheDocument();
  });
});
