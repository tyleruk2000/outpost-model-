import { screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { Route, Routes } from "react-router";
import { expect, it } from "vitest";
import { expectEveryControlExplained } from "../../test/explained";
import { fakeFetch, type Routes as Replies } from "../../test/fakes";
import { renderWithApp } from "../../test/render";
import type { MistralRun, RemoteRunAdapters, RemoteRunExports, RemoteRunMistral } from "./api";
import exportsEmpty from "./fixtures/exports-empty.json";
import fresh from "./fixtures/fresh.json";
import mistralFresh from "./fixtures/mistral-fresh.json";
import { RunElsewhere } from "./RunElsewhere";

// mistral-fresh.json is GET /api/remote-run/mistral on a fresh lab, with the free disk and the
// paths fixed (server/tests/test_remote_run_mistral.py compares it with the route).
const mistral = mistralFresh as unknown as RemoteRunMistral;
const MISTRAL = "/api/remote-run/mistral";
const DOWNLOAD = "POST /api/remote-run/mistral/download";

function mount(routes: Replies = {}) {
  const net = fakeFetch({
    "/api/remote-run/adapters": { body: fresh as unknown as RemoteRunAdapters },
    "/api/remote-run/exports": { body: exportsEmpty as unknown as RemoteRunExports },
    [MISTRAL]: { body: mistral }, ...routes,
  });
  renderWithApp(<Routes><Route path="/train/run-elsewhere" element={<RunElsewhere />} /></Routes>, { path: "/train/run-elsewhere" });
  return net;
}

async function part() {
  return within((await screen.findByRole("heading", { name: "Mistral 7B on this computer" })).closest("section")!);
}

it("shows the loading state while the download's state is read", async () => {
  mount({ [MISTRAL]: () => new Promise(() => undefined) });
  expect(await (await part()).findByText("Reading Mistral's download…")).toBeInTheDocument();
});

it("shows the server's error with a retry", async () => {
  const user = userEvent.setup();
  const net = mount({ [MISTRAL]: { status: 500, body: { error: { code: "mistral_manifest_invalid", message: "The pinned file list could not be read.", hint: null } } } });
  const section = await part();
  expect(await section.findByText("The pinned file list could not be read.")).toBeVisible();
  const calls = net.mock.calls.length;
  await user.click(section.getByRole("button", { name: "Try again" }));
  await waitFor(() => expect(net.mock.calls.length).toBeGreaterThan(calls));
});

it("before the download, says what it fetches, from where, the disk it needs and that it sends no token", async () => {
  mount();
  const section = await part();
  const button = await section.findByRole("button", { name: "Download Mistral 7B (14.5 GB)" });
  expect(button).toBeEnabled();
  const text = button.closest("section")!;
  expect(text).toHaveTextContent("12 files of mistralai/Mistral-7B-Instruct-v0.2, 14.5 GB, from huggingface.co at revision f34bdf28, under the licence Apache-2.0.");
  expect(text).toHaveTextContent("Each file is asked for at its pinned address, with no token and no account; huggingface.co may pass the request on to another address, its file storage for the large files, which the lab follows only to a public https address.");
  // The download in GiB beside the disk's GiB, so the sum can be followed (state review, 28 December 2026).
  expect(text).toHaveTextContent("Disk: 60 GiB free now. The download takes 13.5 GiB (14.5 GB) and would leave 46.5 GiB; it must leave at least 25 GiB free.");
  expect(section.getByText("Not downloaded")).toBeVisible();
  // Nothing about Mistral training is stated as measured: the one probe stopped while loading.
  expect(text).toHaveTextContent("was stopped by that check while the model was loading, with 14.5 GB of the GPU's memory in use");
  expect(text).toHaveTextContent("So no Mistral update's time, loss or memory has been measured.");
  expect(section.getByText(mistral.commands.train)).toBeInTheDocument();
  expect(section.getByText("No Mistral runs yet")).toBeVisible();
  expectEveryControlExplained();
});

it("lists every pinned file with its size and SHA-256", async () => {
  const user = userEvent.setup();
  mount();
  const section = await part();
  await user.click(await section.findByText("The 12 files, each with its size and SHA-256"));
  const table = section.getByRole("table", { name: "The pinned Mistral files" });
  expect(within(table).getAllByRole("row")).toHaveLength(13);
  const first = mistral.files[0]!;
  expect(within(table).getByRole("rowheader", { name: first.name }).closest("tr")).toHaveTextContent(first.sha256);
});

it("downloads on the press, with the acknowledgement, and then shows the progress", async () => {
  const user = userEvent.setup();
  let state: RemoteRunMistral = mistral;
  const sent: unknown[] = [];
  mount({
    [MISTRAL]: () => ({ body: state }),
    [DOWNLOAD]: (init) => {
      sent.push(JSON.parse(String(init?.body)));
      state = { ...mistral, progress: { state: "downloading", downloads: ["d1"], error: null } };
      return { body: { downloads: ["d1"] } };
    },
  });
  const section = await part();
  await user.click(await section.findByRole("button", { name: "Download Mistral 7B (14.5 GB)" }));
  expect(await section.findByText("Downloading")).toBeVisible();
  expect(sent).toEqual([{ acknowledge: true }]);
  expect(section.getByRole("link", { name: "Downloads and tasks" })).toHaveAttribute("href", "/downloads");
  expect(section.queryByRole("button", { name: /Download Mistral/ })).not.toBeInTheDocument();
});

it("offers no download when there is not room, and says how much would be left", async () => {
  mount({ [MISTRAL]: { body: { ...mistral, free_bytes: 30 * 1024 ** 3, free_after_bytes: 30 * 1024 ** 3 - mistral.needed_bytes, room: false } } });
  const section = await part();
  expect(await section.findByRole("button", { name: "Download Mistral 7B (14.5 GB)" })).toBeDisabled();
  expect(section.getByRole("note")).toHaveTextContent("There is not room: this download must leave at least 25 GiB free, and it would leave 16.5 GiB. Free some space first.");
});

it("shows the server's refusal of the download", async () => {
  const user = userEvent.setup();
  mount({ [DOWNLOAD]: { status: 507, body: { error: { code: "mistral_disk_space", message: "There is not room for Mistral's files.", hint: "Free some space." } } } });
  const section = await part();
  await user.click(await section.findByRole("button", { name: "Download Mistral 7B (14.5 GB)" }));
  expect(await section.findByText("There is not room for Mistral's files.")).toBeVisible();
});

it("says when a download did not finish, and offers to try again", async () => {
  mount({ [MISTRAL]: { body: { ...mistral, progress: { state: "failed", downloads: ["d1"], error: "The file's SHA-256 did not match." } } } });
  const section = await part();
  expect(await section.findByText("The download did not finish")).toBeVisible();
  expect(section.getByRole("alert")).toHaveTextContent("The file's SHA-256 did not match.");
  expect(section.getByRole("button", { name: "Try again" })).toBeEnabled();
  expectEveryControlExplained();
});

it("says when the files are downloaded and checked, and when one changed after", async () => {
  mount({ [MISTRAL]: { body: { ...mistral, files_state: "ready" } } });
  const section = await part();
  expect(await section.findByText("Downloaded and checked")).toBeVisible();
  expect(section.getByText(mistral.folder)).toBeVisible();
  expect(section.queryByRole("button", { name: /Download Mistral/ })).not.toBeInTheDocument();
  // Once downloaded there is no "after the download" to work out.
  const text = section.getByText(/^Disk:/);
  expect(text).toHaveTextContent("Disk: 60 GiB free now. The downloaded files take 13.5 GiB (14.5 GB).");
  expect(text).not.toHaveTextContent("after the download");
});

it("says when a downloaded file changed, and where to delete them", async () => {
  mount({ [MISTRAL]: { body: { ...mistral, files_state: "changed" } } });
  const section = await part();
  expect(await section.findByText("A file changed after it was checked")).toBeVisible();
  expect(section.getByRole("link", { name: "Storage" })).toHaveAttribute("href", "/storage");
});

it("lists saved runs with their held-back loss before and after, and counts those it cannot read", async () => {
  const run: MistralRun = {
    id: "a".repeat(32), started_at: "2026-12-28T10:00:00Z", steps: [4, 8, 12], device: "mps", load_seconds: 40, seconds: 900,
    losses: [2.5, 2.1], update_seconds: [60, 58], held_back_loss_before: 2.345, held_back_loss_after: 1.234,
  };
  mount({ [MISTRAL]: { body: { ...mistral, files_state: "ready", runs: { runs: [run], total: 1, unreadable: 1 } } } });
  const section = await part();
  const item = await section.findByText(run.id);
  expect(item.closest("li")).toHaveTextContent(", started 28 December 2026 at 10:00 UTC · saved steps 4, 8, 12 · held-back loss 2.345 before, 1.234 after · 900 s in all");
  expect(section.getByText(/run folder is not listed: unfinished, or not of this recipe/)).toBeVisible();
  expect(section.getByRole("link", { name: "The guide to running an adapter elsewhere" })).toHaveAttribute("href", "/guides/run-an-adapter-elsewhere");
});
