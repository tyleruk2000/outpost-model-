import { QueryClientProvider } from "@tanstack/react-query";
import { render, screen, waitFor, within } from "@testing-library/react";
import { MemoryRouter, Route as Path, Routes } from "react-router";
import { describe, expect, it } from "vitest";
import { fakeFetch, type Route } from "../../test/fakes";
import { renderWithApp, testQueryClient } from "../../test/render";
import { A, compareRun } from "../runs/compareFixtures";
import { RunList } from "../runs/RunList";
import { BIDI, machineView, MACHINE, REMOTE_RUN, remoteView, SCRIPT } from "./fleetFixtures";
import { SentRuns } from "./SentRuns";

function count(network: ReturnType<typeof fakeFetch>, prefix: string): number {
  return network.mock.calls.filter(([input]) => String(input).startsWith(prefix)).length;
}

function lab(routes: Record<string, Route | (() => Route | Promise<Route>)> = {}) {
  return fakeFetch({ "/api/runs": { body: [] }, "/api/kinds": { body: [] }, ...routes });
}

describe("Runs: sent to other machines", () => {
  it("with no machine added and nothing sent, the Runs screen is exactly as before", async () => {
    const network = lab();
    const { container } = renderWithApp(<RunList />);
    await screen.findByText("No runs yet");
    await screen.findByRole("heading", { name: "Illustrative example" });
    await waitFor(() => expect(network.mock.calls.some(([input]) => String(input) === "/api/fleet/runs")).toBe(true));
    // One request more than before, to this lab's own list; no machine and no other fleet list.
    expect(network.mock.calls.map(([input]) => String(input)).filter(path => path.startsWith("/api/fleet"))).toEqual(["/api/fleet/runs"]);
    expect(screen.queryByText(/sent to other machines/i)).toBeNull();
    // The one section is the learning guide the screen had before.
    expect([...container.querySelectorAll("section")].map(section => section.className)).toEqual(["learning-guide"]);
    expect(screen.getAllByRole("heading").map(heading => heading.textContent)).toEqual(["Runs", "4. Watch experiments and compare their results", "No runs yet", "One training step, repeated", "Illustrative example"]);
  });

  it("lists each copy from this lab's records alone, contacting no machine, with claims cleaned", async () => {
    const network = lab({
      "/api/fleet/runs": { body: [
        remoteView({ machine_name: SCRIPT, status: "<b>running</b>", step: 1e300, total_steps: 40 }),
        remoteView({ run_id: "abcdefabcdef", machine_name: BIDI, status: "finished", step: 40, settled: true, machine_removed: true }),
      ] },
      "/api/fleet/machines": { body: [machineView()] },
    });
    renderWithApp(<SentRuns />);
    const section = await screen.findByRole("region", { name: "Sent to other machines" });
    const links = await within(section).findAllByRole("link", { name: /^Copy of run/ });
    expect(links.map(link => link.getAttribute("href"))).toEqual([`/machines/${MACHINE}/runs/${REMOTE_RUN}`, `/machines/${MACHINE}/runs/abcdefabcdef`]);
    expect(section).toHaveTextContent("a step this lab cannot show");
    expect(section).toHaveTextContent("Status not one this lab knows");
    expect(section).toHaveTextContent("removed from this lab");
    expect(section.querySelector("img, b")).toBeNull();
    expect(section.textContent).not.toMatch(/[‮​]/);
    expect(network.mock.calls.every(([input]) => String(input).startsWith("/api/fleet/runs") || String(input).startsWith("/api/fleet/machines"))).toBe(true);
    expect(count(network, `/api/fleet/runs/`)).toBe(0);
  });

  it("with a machine but nothing sent, draws nothing: the section is absent when there are none", async () => {
    const network = lab({ "/api/fleet/machines": { body: [machineView()] } });
    const { container } = renderWithApp(<SentRuns />);
    await waitFor(() => expect(count(network, "/api/fleet/runs")).toBe(1));
    await waitFor(() => expect(container).toBeEmptyDOMElement());
  });

  it("draws nothing while loading, and says when the list cannot be read without breaking the Runs list", async () => {
    lab({ "/api/fleet/runs": () => new Promise<Route>(() => undefined) });
    const { container, unmount } = renderWithApp(<SentRuns />);
    await waitFor(() => expect(container).toBeEmptyDOMElement());
    unmount();
    lab({ "/api/runs": { body: [compareRun(A)] },
      "/api/fleet/runs": { status: 500, body: { error: { code: "unsafe_fleet_store", message: "The fleet folder is not safe.", hint: "Check it." } } } });
    renderWithApp(<RunList />);
    const section = await screen.findByRole("region", { name: "Sent to other machines" });
    expect(await within(section).findByRole("alert")).toHaveTextContent("The fleet folder is not safe.");
    expect(within(section).getByRole("button", { name: "Try again" })).toBeVisible();
    expect(screen.getAllByRole("link", { name: new RegExp(A) }).length).toBeGreaterThan(0);
  });

  it("a time past what a date can hold is said not known, never breaking the list", async () => {
    lab({ "/api/fleet/runs": { body: [remoteView({ heard_at: Number.MAX_SAFE_INTEGER })] } });
    renderWithApp(<SentRuns />);
    const section = await screen.findByRole("region", { name: "Sent to other machines" });
    expect(section).toHaveTextContent("not heard from yet");
  });

  it("after a copy was forgotten, says so once on Runs, with focus on it", async () => {
    lab();
    render(<QueryClientProvider client={testQueryClient()}>
      <MemoryRouter initialEntries={[{ pathname: "/runs", state: { forgottenCopy: "Forgot the copy of run fedcba987654 from Desk. The run on Desk was not stopped." } }]}>
        <Routes><Path path="/runs" element={<SentRuns />} /></Routes>
      </MemoryRouter>
    </QueryClientProvider>);
    const note = await screen.findByRole("status");
    expect(note).toHaveTextContent("The run on Desk was not stopped.");
    expect(note).toHaveFocus();
  });
});
