import { screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { Route, Routes, useLocation } from "react-router";
import { beforeEach, describe, expect, it } from "vitest";
import type { RunInfo } from "../../api/types";
import { fakeEventSource, fakeFetch } from "../../test/fakes";
import { expectEveryControlExplained } from "../../test/explained";
import { renderWithApp } from "../../test/render";
import { A, compareRun, kindList } from "./compareFixtures";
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

const estimate = { parameters: 107_840, device: "cpu", disk: { checkpoint_bytes: 2 * 1_300_000, snapshot_bytes: 18 * 431_000, total_bytes: 0, checkpoints: 2, snapshots: 18 } };

const refusal = (code: string, message: string, hint: string) => ({ status: 409, body: { error: { code, message, hint } } });

describe("Deleting a run", () => {
  beforeEach(() => fakeEventSource());

  it("asks first, naming what goes and its total file size, then deletes and leaves the page", async () => {
    const calls: string[] = [];
    fakeFetch({
      "/api/kinds": { body: kindList },
      "POST /api/kinds/gpt/estimate": { body: estimate },
      [`DELETE /api/runs/${A}`]: () => {
        calls.push("delete");
        return { body: { id: A, deleted: true } };
      },
      "/api/runs": { body: [] },
    });
    renderDelete(compareRun(A));
    await userEvent.click(screen.getByRole("button", { name: "Delete this run" }));
    const confirm = screen.getByRole("group", { name: "Delete this run?" });
    expect(confirm).toHaveTextContent(`runs/${A}/`);
    expect(confirm).toHaveTextContent("2 checkpoints, 3 snapshots, its metrics and samples");
    expect(confirm).toHaveTextContent("4.2 MB");
    expect(confirm).toHaveTextContent("File sizes total 4.2 MB");
    expect(confirm).toHaveTextContent("cannot be undone");
    expect(calls).toEqual([]);
    expectEveryControlExplained();
    await userEvent.click(within(confirm).getByRole("button", { name: "Delete the run" }));
    await waitFor(() => expect(screen.getByTestId("where")).toHaveTextContent("/runs"));
    expect(calls).toEqual(["delete"]);
    const notice = await screen.findByText(`Deleted run ${A}.`);
    expect(notice).toHaveFocus();
  });

  it("keeps the run when the person changes their mind", async () => {
    const fetch = fakeFetch({ "/api/kinds": { body: kindList }, "POST /api/kinds/gpt/estimate": { body: estimate } });
    renderDelete(compareRun(A));
    await userEvent.click(screen.getByRole("button", { name: "Delete this run" }));
    await userEvent.click(screen.getByRole("button", { name: "Keep it" }));
    expect(screen.queryByRole("group", { name: "Delete this run?" })).not.toBeInTheDocument();
    expect(fetch.mock.calls.some(([, init]) => init?.method === "DELETE")).toBe(false);
  });

  it("shows a refusal with its hint, and stays on the page (the run started between the click and the request)", async () => {
    fakeFetch({
      "/api/kinds": { body: kindList },
      "POST /api/kinds/gpt/estimate": { body: estimate },
      [`DELETE /api/runs/${A}`]: refusal("run_in_progress", `The run ${A} is still training, so its files are in use.`, "Stop it first, then delete it."),
    });
    renderDelete(compareRun(A, { status: "stopped" }));
    await userEvent.click(screen.getByRole("button", { name: "Delete this run" }));
    await userEvent.click(screen.getByRole("button", { name: "Delete the run" }));
    const alert = await screen.findByRole("alert");
    expect(alert).toHaveTextContent("is still training, so its files are in use.");
    expect(alert).toHaveTextContent("Stop it first, then delete it.");
    expect(screen.getByTestId("where")).toHaveTextContent(`/runs/${A}`);
  });

  it("shows the estimated snapshot size and the measured change in file sizes after deletion", async () => {
    fakeFetch({
      "/api/kinds": { body: kindList },
      "POST /api/kinds/gpt/estimate": { body: estimate },
      [`DELETE /api/runs/${A}/snapshots`]: { body: compareRun(A, { snapshots: [], steps_available: [250, 500], disk_bytes: 2_900_000 }) },
      "/api/runs": { body: [] },
    });
    renderDelete(compareRun(A));
    await userEvent.click(screen.getByRole("button", { name: "Delete the snapshots" }));
    const confirm = screen.getByRole("group", { name: "Delete the snapshots?" });
    expect(confirm).toHaveTextContent("3 snapshots (steps 25, 50 and 75)");
    expect(confirm).toHaveTextContent("keeps its 2 checkpoints");
    // 431,000 bytes a snapshot, from the model's size.
    await waitFor(() => expect(confirm).toHaveTextContent("about 1.3 MB"));
    await userEvent.click(within(confirm).getByRole("button", { name: "Delete 3 snapshots" }));
    expect(await screen.findByRole("status")).toHaveTextContent("Deleted 3 snapshots. Run files now total 1.3 MB less.");
    expect(screen.getByTestId("where")).toHaveTextContent(`/runs/${A}`);
  });

  it("shows a refusal to delete the snapshots of a run that has just been queued", async () => {
    fakeFetch({
      "/api/kinds": { body: kindList },
      "POST /api/kinds/gpt/estimate": { body: estimate },
      [`DELETE /api/runs/${A}/snapshots`]: refusal("run_queued", `The run ${A} is waiting in the queue to train.`, "Stop it to take it out of the queue, then delete it."),
    });
    renderDelete(compareRun(A, { status: "stopped" }));
    await userEvent.click(screen.getByRole("button", { name: "Delete the snapshots" }));
    await userEvent.click(screen.getByRole("button", { name: "Delete 3 snapshots" }));
    const alert = await screen.findByRole("alert");
    expect(alert).toHaveTextContent("waiting in the queue");
    expect(alert).toHaveTextContent("Stop it to take it out of the queue");
  });

  it("offers no snapshot delete for a run with none", () => {
    fakeFetch({ "/api/kinds": { body: kindList } });
    renderDelete(compareRun(A, { snapshots: [] }));
    expect(screen.queryByRole("button", { name: "Delete the snapshots" })).not.toBeInTheDocument();
  });

  it("lists a few snapshot steps in full and a long list by its ends", () => {
    expect(describeSteps([10, 20, 30, 40, 60, 70, 80, 90])).toBe("steps 10, 20, 30, 40, 60, 70, 80 and 90");
    expect(describeSteps(Array.from({ length: 13 }, (_, index) => (index + 1) * 10))).toBe("between step 10 and step 130");
  });

  it("says up front that a training or queued run must be stopped first", () => {
    fakeFetch({ "/api/kinds": { body: kindList } });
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

  it("moves focus into the question when it opens, and back to its button when kept", async () => {
    fakeFetch({ "/api/kinds": { body: kindList }, "POST /api/kinds/gpt/estimate": { body: estimate } });
    renderDelete(compareRun(A));
    const opener = screen.getByRole("button", { name: "Delete this run" });
    await userEvent.click(opener);
    expect(screen.getByRole("heading", { name: "Delete this run?" })).toHaveFocus();
    await userEvent.click(screen.getByRole("button", { name: "Keep it" }));
    expect(opener).toHaveFocus();
  });

  it("closes on Escape as Keep would, returning focus to the snapshot button", async () => {
    fakeFetch({ "/api/kinds": { body: kindList }, "POST /api/kinds/gpt/estimate": { body: estimate } });
    renderDelete(compareRun(A));
    const opener = screen.getByRole("button", { name: "Delete the snapshots" });
    await userEvent.click(opener);
    expect(screen.getByRole("heading", { name: "Delete the snapshots?" })).toHaveFocus();
    await userEvent.keyboard("{Escape}");
    expect(screen.queryByRole("group", { name: "Delete the snapshots?" })).not.toBeInTheDocument();
    expect(opener).toHaveFocus();
  });

  it("moves focus to what was deleted after a snapshot delete", async () => {
    fakeFetch({
      "/api/kinds": { body: kindList },
      "POST /api/kinds/gpt/estimate": { body: estimate },
      [`DELETE /api/runs/${A}/snapshots`]: { body: compareRun(A, { snapshots: [], disk_bytes: 2_900_000 }) },
      "/api/runs": { body: [] },
    });
    renderDelete(compareRun(A));
    await userEvent.click(screen.getByRole("button", { name: "Delete the snapshots" }));
    await userEvent.click(screen.getByRole("button", { name: "Delete 3 snapshots" }));
    const status = await screen.findByRole("status");
    await waitFor(() => expect(status).toHaveFocus());
    expect(status).toHaveTextContent("Deleted 3 snapshots. Run files now total 1.3 MB less.");
  });
});

it("names the external checkpoint disk before deleting a run", async () => {
  fakeFetch({});
  renderDelete(compareRun(A, {checkpoint_location_connected:true, config:{checkpoint_location_id:"abc", checkpoint_location_name:"Shared disk"}}));
  await userEvent.click(screen.getByRole("button", {name:"Delete this run"}));
  expect(screen.getByRole("group", {name:"Delete this run?"})).toHaveTextContent("Shared disk");
});

it("disables snapshot and run deletion when the saved weights are disconnected", () => {
  fakeFetch({});
  renderDelete(compareRun(A, {checkpoint_location_connected:false}));
  expect(screen.getByRole("button", {name:"Delete the snapshots"})).toBeDisabled();
  expect(screen.getByRole("button", {name:"Delete this run"})).toBeDisabled();
});
