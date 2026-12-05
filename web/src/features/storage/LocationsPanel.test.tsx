import { screen, within, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { expect, it } from "vitest";
import { fakeFetch } from "../../test/fakes";
import { expectEveryControlExplained } from "../../test/explained";
import { renderWithApp } from "../../test/render";
import { LocationsPanel } from "./LocationsPanel";

const local = { id: "local", name: "Lab data folder", path: "/lab", connected: true, free_bytes: 1e9, total_bytes: 2e9, measuring: false, error: null, benchmark: null };
const disk = { ...local, id: "abc", name: "Office NAS", path: "/mnt/office", connected: false, free_bytes: null, total_bytes: null };
const result = { measured_at: "2026-11-29T09:00:00Z", bytes: 256000000, read_mb_s: 35, write_mb_s: 21, random_read_ms: 1.25, random_bytes: 4096, random_reads: 128 };

it("names saved tied throughput and shorter reads while labelling a disconnected folder's result as historical", async () => {
  fakeFetch({ "/api/storage/locations": { body: { locations: [{ ...local, benchmark: result },
    { ...disk, benchmark: { ...result, random_read_ms: 0.75 } }] } } });
  renderWithApp(<LocationsPanel />);
  expect(await screen.findByText(/Lab data folder.*Office NAS.*tie.*35 MB\/s/)).toBeVisible();
  expect(screen.getByText(/Office NAS.*shortest.*0.75 ms/)).toBeVisible();
  expect(screen.getByText(/A disconnected folder’s bar shows its last saved test/)).toBeVisible();
});

it("does not rank small reads from tests with different workloads", async () => {
  fakeFetch({ "/api/storage/locations": { body: { locations: [{ ...local, benchmark: result },
    { ...disk, benchmark: { ...result, random_bytes: 8192, random_read_ms: 0.75 } }] } } });
  renderWithApp(<LocationsPanel />);
  expect(await screen.findByText(/small-read tests used different workloads/)).toBeVisible();
  expect(screen.queryByText(/Office NAS.*shortest.*0.75 ms/)).toBeNull();
});

it("shows the measured figures only after a person starts a test and keeps offline disks listed", async () => {
  let measured = false;
  const requests = fakeFetch({ "/api/storage/locations": () => ({ body: { locations: [{ ...local, benchmark: measured ? result : null }, disk] } }),
    "POST /api/storage/locations/local/benchmark": () => { measured = true; return { body: { measuring: true } }; } });
  const user = userEvent.setup();
  renderWithApp(<LocationsPanel />);
  const button = await screen.findByRole("button", { name: "Test speed of Lab data folder" });
  expect(screen.getByRole("button", { name: "Test speed of Office NAS" })).toBeDisabled();
  expectEveryControlExplained();
  expect(requests.mock.calls.some(([,options]) => options?.method === "POST")).toBe(false);
  button.focus();
  await user.keyboard("{Enter}");
  const chart = await screen.findByRole("list", { name: "Sequential transfer speeds" });
  expect(within(chart).getByText("35 MB/s")).toBeVisible();
  expect(within(chart).getByText("21 MB/s")).toBeVisible();
  expect(screen.getByText("1.25 ms")).toBeVisible();
  expect(screen.getByText(/Disconnected/)).toBeVisible();
});

it("adds the entered server folder and allows forgetting the location", async () => {
  let added = false;
  const requests = fakeFetch({ "/api/storage/locations": () => ({ body: { locations: added ? [local, disk] : [local] } }),
    "POST /api/storage/locations": () => { added = true; return {body:disk}; },
    "DELETE /api/storage/locations/abc": () => { added = false; return {body:{deleted:true}}; } });
  const user = userEvent.setup();
  renderWithApp(<LocationsPanel />);
  await user.type(await screen.findByLabelText("Location name"), "Office NAS");
  await user.type(screen.getByLabelText("Folder on the server"), "/mnt/office");
  await user.click(screen.getByRole("button", {name:"Add location"}));
  await user.click(await screen.findByRole("button", {name:"Forget Office NAS"}));
  await waitFor(() => expect(screen.queryByRole("button", {name:"Forget Office NAS"})).toBeNull());
  expect(requests.mock.calls.some(([url,options]) => url === "/api/storage/locations" && options?.body === JSON.stringify({name:"Office NAS",path:"/mnt/office"}))).toBe(true);
});
