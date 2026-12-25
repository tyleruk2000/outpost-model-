import { screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { Route, Routes, useLocation } from "react-router";
import { beforeEach, describe, expect, it } from "vitest";
import type { RunInfo } from "../../api/types";
import { fakeEventSource, fakeFetch } from "../../test/fakes";
import { expectEveryControlExplained } from "../../test/explained";
import { renderWithApp } from "../../test/render";
import { A, compareRun } from "./compareFixtures";
import { DeleteRun, describeSteps } from "./DeleteRun";
import { RunList } from "./RunList";

function Where() {
  return <p data-testid="where">{useLocation().pathname}</p>;
}

function renderDelete(run: RunInfo) {
  return renderWithApp(
    <>
      <Routes>
        <Route path="/runs/:id" element={<DeleteRun run={run} />} />
        <Route path="/runs" element={<RunList />} />
      </Routes>
      <Where />
    </>,
    { path: `/runs/${run.id}` },
  );
}

const refusal = (code: string, message: string, hint: string) => ({ status: 409, body: { error: { code, message, hint } } });

/** What the server lists for deleting the whole run (`/api/deletions/run/<id>`). */
const runPreview = (elsewhere: string[] = []) => ({
  kind: "run", id: A, noun: "run", items: [{ kind: "run", id: A, name: `GPT run ${A}`, path: `runs/${A}`, files: 9, bytes: 4_200_000, used_by: [] }],
  files: 9, bytes: 4_200_000, elsewhere, used_by: [], working: null, blocked: false, token: "1.run", expires_in: 600,
});

/** What the server lists for deleting the snapshots (`/api/deletions/run-snapshots/<id>`). */
const snapshotPreview = {
  kind: "run-snapshots", id: A, noun: "set of run snapshots",
  items: [{ kind: "snapshots", id: A, name: `Snapshots of run ${A} (steps 25, 50 and 75)`, path: `runs/${A}/snapshots`, files: 3, bytes: 1_293_000, used_by: [] }],
  files: 3, bytes: 1_293_000, elsewhere: [], used_by: [], working: null, blocked: false, token: "1.snap", expires_in: 600,
};

describe("Deleting a run", () => {
  beforeEach(() => fakeEventSource());

  it("previews what goes, measured by the server, then deletes exactly that and leaves the page", async () => {
    const sent: unknown[] = [];
    fakeFetch({
      [`/api/deletions/run/${A}`]: { body: runPreview() },
      [`POST /api/deletions/run/${A}`]: init => {
        sent.push(JSON.parse(String(init?.body)));
        return { body: { deleted: runPreview().items, files: 9, bytes: 4_200_000, elsewhere: [], finished: [] } };
      },
      "/api/runs": { body: [] },
    });
    renderDelete(compareRun(A));
    await userEvent.click(screen.getByRole("button", { name: "Delete this run" }));
    const question = await screen.findByRole("region", { name: "Delete this run?" });
    expect(question).toHaveFocus();
    expect(question).toHaveTextContent(`runs/${A}`);
    expect(question).toHaveTextContent("2 checkpoints, 3 snapshots, its metrics and samples");
    expect(question).toHaveTextContent("9 files, 4.2 MB");
    expect(question).toHaveTextContent("cannot be undone");
    expect(sent).toEqual([]);
    expectEveryControlExplained();
    await userEvent.click(within(question).getByRole("button", { name: "Delete the run" }));
    await waitFor(() => expect(screen.getByTestId("where")).toHaveTextContent("/runs"));
    expect(sent).toEqual([{ token: "1.run" }]);
    const notice = await screen.findByText(`Deleted run ${A}.`);
    expect(notice).toHaveFocus();
  });

  it("names the archive copy and a named location's files, as the server words them, under their own heading", async () => {
    fakeFetch({ [`/api/deletions/run/${A}`]: { body: runPreview(["Its checkpoints and snapshots on the named location “Shared disk”"]) } });
    renderDelete(compareRun(A, { checkpoint_location_connected: true, config: { checkpoint_location_id: "abc", checkpoint_location_name: "Shared disk" } }));
    await userEvent.click(screen.getByRole("button", { name: "Delete this run" }));
    const question = await screen.findByRole("region", { name: "Delete this run?" });
    expect(within(question).getByRole("list", { name: /^Also deleted, outside the lab's data folder/ }))
      .toHaveTextContent("Its checkpoints and snapshots on the named location “Shared disk”");
  });

  it("keeps the run when the person changes their mind, and gives focus back to the button", async () => {
    const fetch = fakeFetch({ [`/api/deletions/run/${A}`]: { body: runPreview() } });
    renderDelete(compareRun(A));
    const opener = screen.getByRole("button", { name: "Delete this run" });
    await userEvent.click(opener);
    await screen.findByRole("region", { name: "Delete this run?" });
    await userEvent.click(screen.getByRole("button", { name: "Keep it" }));
    expect(screen.queryByRole("region", { name: "Delete this run?" })).not.toBeInTheDocument();
    expect(opener).toHaveFocus();
    expect(fetch.mock.calls.some(([, init]) => init?.method === "POST")).toBe(false);
  });

  it("shows a refusal in the question, and stays on the page (the run started between the preview and the confirmation)", async () => {
    fakeFetch({
      [`/api/deletions/run/${A}`]: { body: runPreview() },
      [`POST /api/deletions/run/${A}`]: refusal("deletion_busy", "This run is still preparing or training, so its files are in use, so this run cannot be deleted now.",
        "Wait for that to finish, then preview the deletion again."),
    });
    renderDelete(compareRun(A, { status: "stopped" }));
    await userEvent.click(screen.getByRole("button", { name: "Delete this run" }));
    const question = await screen.findByRole("region", { name: "Delete this run?" });
    await userEvent.click(within(question).getByRole("button", { name: "Delete the run" }));
    const alert = await within(question).findByRole("alert");
    expect(alert).toHaveTextContent("so its files are in use");
    expect(alert).toHaveTextContent("preview the deletion again");
    expect(screen.getByTestId("where")).toHaveTextContent(`/runs/${A}`);
  });

  it("previews the snapshots with their measured size, deletes them and focuses what went", async () => {
    const sent: unknown[] = [];
    fakeFetch({
      [`/api/deletions/run-snapshots/${A}`]: { body: snapshotPreview },
      [`POST /api/deletions/run-snapshots/${A}`]: init => {
        sent.push(JSON.parse(String(init?.body)));
        return { body: { deleted: snapshotPreview.items, files: 3, bytes: 1_293_000, elsewhere: [], finished: [] } };
      },
      [`/api/runs/${A}`]: { body: compareRun(A, { snapshots: [], steps_available: [250, 500], disk_bytes: 2_907_000 }) },
      "/api/runs": { body: [] },
    });
    renderDelete(compareRun(A));
    await userEvent.click(screen.getByRole("button", { name: "Delete the snapshots" }));
    const question = await screen.findByRole("region", { name: "Delete the snapshots?" });
    expect(question).toHaveFocus();
    expect(question).toHaveTextContent("3 snapshots (steps 25, 50 and 75)");
    expect(question).toHaveTextContent("keeps its 2 checkpoints");
    expect(question).toHaveTextContent("3 files, 1.3 MB");
    await userEvent.click(within(question).getByRole("button", { name: "Delete 3 snapshots" }));
    const status = await screen.findByText("Deleted 3 snapshots (1.3 MB).");
    await waitFor(() => expect(status).toHaveFocus());
    expect(sent).toEqual([{ token: "1.snap" }]);
    expect(screen.getByTestId("where")).toHaveTextContent(`/runs/${A}`);
  });

  it("closes the snapshot question on Escape, returning focus to its button", async () => {
    fakeFetch({ [`/api/deletions/run-snapshots/${A}`]: { body: snapshotPreview } });
    renderDelete(compareRun(A));
    const opener = screen.getByRole("button", { name: "Delete the snapshots" });
    await userEvent.click(opener);
    expect(await screen.findByRole("region", { name: "Delete the snapshots?" })).toHaveFocus();
    await userEvent.keyboard("{Escape}");
    expect(screen.queryByRole("region", { name: "Delete the snapshots?" })).not.toBeInTheDocument();
    expect(opener).toHaveFocus();
  });

  it("shows the server's reason when the preview finds the run queued, and offers no delete", async () => {
    fakeFetch({ [`/api/deletions/run-snapshots/${A}`]: { body: { ...snapshotPreview, working: "This run is waiting in the queue to train", blocked: true } } });
    renderDelete(compareRun(A, { status: "stopped" }));
    await userEvent.click(screen.getByRole("button", { name: "Delete the snapshots" }));
    expect(await screen.findByText(/^This run is waiting in the queue to train, so this cannot be deleted now\./)).toBeVisible();
    expect(screen.getByRole("button", { name: "Delete 3 snapshots" })).toBeDisabled();
  });

  it("offers no snapshot delete for a run with none, or an archived run", () => {
    fakeFetch({});
    const { unmount } = renderDelete(compareRun(A, { snapshots: [] }));
    expect(screen.queryByRole("button", { name: "Delete the snapshots" })).not.toBeInTheDocument();
    unmount();
    renderDelete(compareRun(A, { archived: true }));
    expect(screen.queryByRole("button", { name: "Delete the snapshots" })).not.toBeInTheDocument();
  });

  it("lists a few snapshot steps in full and a long list by its ends", () => {
    expect(describeSteps([10, 20, 30, 40, 60, 70, 80, 90])).toBe("steps 10, 20, 30, 40, 60, 70, 80 and 90");
    expect(describeSteps(Array.from({ length: 13 }, (_, index) => (index + 1) * 10))).toBe("between step 10 and step 130");
  });

  it("says up front that a training or queued run must be stopped first", () => {
    fakeFetch({});
    const { unmount } = renderDelete(compareRun(A, { status: "running" }));
    const button = screen.getByRole("button", { name: "Delete this run" });
    expect(button).toBeDisabled();
    expect(button).toHaveAccessibleDescription(/stop it first/);
    expect(screen.getByRole("button", { name: "Delete the snapshots" })).toBeDisabled();
    unmount();
    renderDelete(compareRun(A, { status: "queued", queue_position: 1 }));
    expect(screen.getByRole("button", { name: "Delete this run" })).toHaveAccessibleDescription(/waiting in the queue/);
  });

  it("names a paused run before asking the person to stop it", () => {
    fakeFetch({});
    renderDelete(compareRun(A, { status: "paused" }));
    expect(screen.getByRole("button", { name: "Delete this run" })).toBeDisabled();
    expect(screen.getByRole("button", { name: "Delete this run" })).toHaveAccessibleDescription(/This run is paused.*stop it first/);
  });
});

it("disables snapshot and run deletion when the saved weights are disconnected", () => {
  fakeFetch({});
  renderDelete(compareRun(A, { checkpoint_location_connected: false }));
  expect(screen.getByRole("button", { name: "Delete the snapshots" })).toBeDisabled();
  expect(screen.getByRole("button", { name: "Delete this run" })).toBeDisabled();
});
