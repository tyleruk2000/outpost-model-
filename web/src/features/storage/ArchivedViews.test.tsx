import { screen } from "@testing-library/react";
import { Route, Routes } from "react-router";
import { beforeEach, describe, expect, it } from "vitest";
import { fakeEventSource, fakeFetch } from "../../test/fakes";
import { renderWithApp } from "../../test/render";
import { ChatScreen } from "../chat/ChatScreen";
import { ExploreScreen } from "../explore/ExploreScreen";
import { OneStep } from "../runs/OneStep";
import { Timeline } from "../runs/Timeline";

const archived = { id: "ab12", kind: "gpt", config: {}, archived: true, archive_connected: false, checkpoints: [2], status: "finished" };

describe("Direct links to archived runs", () => {
  beforeEach(fakeEventSource);
  it.each([
    ["/explore", "/explore?run=ab12", <ExploreScreen />],
    ["/chat", "/chat?run=ab12", <ChatScreen />],
    ["/runs/:id/timeline", "/runs/ab12/timeline", <Timeline />],
  ] as const)("explains a disconnected archive at %s without opening weights", async (route, path, element) => {
    const requests = fakeFetch({ "/api/runs": { body: [archived] }, "/api/runs/ab12": { body: archived }, "/api/kinds": { body: [] } });
    renderWithApp(<Routes><Route path={route} element={element} /></Routes>, { path });
    expect(await screen.findByText("Archive not connected.")).toBeVisible();
    expect(screen.getByRole("link", { name: "Open Storage" })).toHaveAttribute("href", "/storage");
    expect(requests.mock.calls.some(([url]) => /inspect|generate|timeline|chat$/.test(String(url)))).toBe(false);
  });
  it("requires restoration for One step even with the archive connected", async () => {
    const requests = fakeFetch({ "/api/runs/ab12": { body: { ...archived, archive_connected: true } },
      "/api/kinds": { body: [{ id: "gpt", abilities: ["one_step"] }] } });
    renderWithApp(<Routes><Route path="/runs/:id/one-step" element={<OneStep />} /></Routes>, { path: "/runs/ab12/one-step?step=2" });
    expect(await screen.findByText(/Restore the run before continuing training or opening One step/)).toBeVisible();
    expect(screen.queryAllByRole("combobox")).toHaveLength(0);
    expect(requests.mock.calls.every(([, init]) => init?.method !== "POST")).toBe(true);
  });
});
