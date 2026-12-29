import { act, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { expect, it, vi } from "vitest";
import { fakeFetch } from "../../test/fakes";
import { expectEveryControlExplained } from "../../test/explained";
import { renderWithApp } from "../../test/render";
import { ResetData } from "./ResetData";
import { RESET_IN_CONTAINER_COMMAND } from "./resetCommand";
import { reloadAfterReset } from "../../api/resetNavigation";
vi.mock("../../api/resetNavigation", () => ({ reloadAfterReset: vi.fn() }));

const preview = { token: "preview-token", data_dir: "/lab/data", entries: [{ path: "datasets", label: "Datasets and copied text" }], confirmation: "DELETE MODEL LAB DATA" };

it("shows the server's saved capture count, including zero", async () => {
  fakeFetch({ "/api/settings/reset-preview": { body: { ...preview, entries: [{ path: "captures", label: "Recorder evidence", count: 0 }] } } });
  renderWithApp(<ResetData />);
  await userEvent.click(screen.getByRole("button", { name: "Preview deletion" }));
  expect(await screen.findByText(/0 saved recorder sessions/)).toBeVisible();
});

function runFrameBeforeCommit() {
  // A frame can run while React still has the state update waiting to commit.
  vi.stubGlobal("requestAnimationFrame", (callback: FrameRequestCallback) => {
    queueMicrotask(() => callback(performance.now()));
    return 1;
  });
}

it("requires preview and exact typing; Enter in the text box never deletes", async () => {
  const user = userEvent.setup();
  const remove = vi.fn((_init?: RequestInit) => ({ status: 409, body: { error: { code: "reset_busy", message: "A task is running.", hint: "Stop it first." } } }));
  fakeFetch({ "/api/settings/reset-preview": { body: preview }, "POST /api/settings/reset": remove });
  renderWithApp(<ResetData />);
  expect(screen.queryByRole("textbox")).toBeNull();
  await user.click(screen.getByRole("button", { name: "Preview deletion" }));
  expect(await screen.findByText("/lab/data")).toBeVisible();
  expect(screen.getByText(/original source files/i)).toBeVisible();
  const input = screen.getByRole("textbox", { name: /^type DELETE MODEL LAB DATA to confirm$/i });
  const button = screen.getByRole("button", { name: "Permanently delete lab data" });
  expectEveryControlExplained();
  expect(button).toBeDisabled();
  await user.type(input, "DELETE MODEL LAB DATA{Enter}");
  expect(remove).not.toHaveBeenCalled();
  await user.click(button);
  expect(await screen.findByText("A task is running.")).toBeVisible();
  expect(screen.queryByRole("textbox")).toBeNull();
  expect(JSON.parse(String(remove.mock.calls[0]?.[0]?.body))).toEqual({ token: "preview-token", confirmation: "DELETE MODEL LAB DATA" });
});

it("cancels a preview without submitting", async () => {
  const user = userEvent.setup();
  runFrameBeforeCommit();
  const network = fakeFetch({ "/api/settings/reset-preview": { body: preview } });
  renderWithApp(<ResetData />);
  await user.click(screen.getByRole("button", { name: "Preview deletion" }));
  expect(await screen.findByRole("textbox")).toHaveFocus();
  await user.tab();
  expect(screen.getByRole("button", { name: "Help with Type DELETE MODEL LAB DATA to confirm" })).toHaveFocus();
  await user.tab();
  expect(screen.getByRole("button", { name: "Keep my data" })).toHaveFocus();
  await user.keyboard("{Enter}");
  expect(screen.queryByRole("textbox")).toBeNull();
  expect(screen.getByRole("button", { name: "Preview deletion" })).toHaveFocus();
  expect(network.mock.calls.filter(([, init]) => init?.method === "POST")).toHaveLength(0);
});

it("keeps deletion disabled while a request is pending and never retries automatically", async () => {
  const user = userEvent.setup();
  runFrameBeforeCommit();
  let finish!: (response: Response) => void;
  const fetcher = vi.fn((path: string) => path.endsWith("reset-preview")
    ? Promise.resolve(new Response(JSON.stringify(preview)))
    : new Promise<Response>(resolve => { finish = resolve; }));
  vi.stubGlobal("fetch", fetcher);
  renderWithApp(<ResetData />);
  await user.click(screen.getByRole("button", { name: "Preview deletion" }));
  await user.type(await screen.findByRole("textbox"), "DELETE MODEL LAB DATA");
  await user.dblClick(screen.getByRole("button", { name: "Permanently delete lab data" }));
  expect(screen.getByRole("button", { name: "Permanently delete lab data" })).toBeDisabled();
  expect(fetcher.mock.calls.filter(([path]) => path.endsWith("/reset"))).toHaveLength(1);
  await act(async () => finish(new Response(JSON.stringify({ error: { code: "reset_preview_changed", message: "Data changed.", hint: "Preview again." } }), { status: 409 })));
  await waitFor(() => expect(screen.queryByRole("textbox")).toBeNull());
  expect(screen.getByText("Data changed.")).toBeVisible();
  const previewAgain = screen.getByRole("button", { name: "Preview deletion" });
  expect(previewAgain).toBeEnabled();
  expect(previewAgain).toHaveFocus();
});

it("shows preview errors and an empty preview without allowing deletion", async () => {
  const user = userEvent.setup();
  let failed = true;
  fakeFetch({ "/api/settings/reset-preview": () => failed
    ? { status: 409, body: { error: { code: "reset_unsafe_path", message: "A folder is linked.", hint: "Inspect it first." } } }
    : { body: { ...preview, entries: [] } } });
  renderWithApp(<ResetData />);
  await user.click(screen.getByRole("button", { name: "Preview deletion" }));
  expect(await screen.findByText("A folder is linked.")).toBeVisible();
  failed = false;
  await user.click(screen.getByRole("button", { name: "Preview deletion" }));
  expect(await screen.findByText("There is no saved lab data to delete.")).toBeVisible();
  await user.type(screen.getByRole("textbox"), "DELETE MODEL LAB DATA");
  expect(screen.getByRole("button", { name: "Permanently delete lab data" })).toBeDisabled();
});

it("shows the refusal of another computer in the server's words, with no Try again and no second preview", async () => {
  const user = userEvent.setup();
  const refusal = { code: "reset_this_computer_only",
    message: "Lab data can be deleted from this computer only: the deletion includes the gateway's records, and the gateway answers this computer only. This request came from another computer on the network.",
    hint: "Delete lab data from the computer the lab runs on (at 127.0.0.1 or localhost). Nothing was deleted. The rest of Settings works from the network as before." };
  const calls = fakeFetch({ "/api/settings/reset-preview": { status: 403, body: { error: refusal } } });
  renderWithApp(<ResetData />);
  await user.click(screen.getByRole("button", { name: "Preview deletion" }));
  const alert = await screen.findByRole("alert");
  expect(alert).toHaveTextContent(refusal.message);
  expect(alert).toHaveTextContent(refusal.hint);
  expect(screen.queryByRole("button", { name: "Try again" })).toBeNull();
  expect(screen.queryByRole("textbox")).toBeNull();
  // Asking again from the same computer would be refused again.
  expect(screen.getByRole("button", { name: "Preview deletion" })).toBeDisabled();
  expect(calls.mock.calls.filter(([url]) => String(url).endsWith("/api/settings/reset-preview"))).toHaveLength(1);
});

it("in a container, shows the command that deletes lab data from inside it as code to copy", async () => {
  const user = userEvent.setup();
  const refusal = { code: "reset_this_computer_only",
    message: "Lab data can be deleted from this computer only: the deletion includes the gateway's records, and the gateway answers this computer only. This request came from another computer on the network.",
    hint: `This lab runs in a container, so lab data can be deleted only by a program inside the container. Nothing was deleted. To delete lab data, run this on the Docker host in the lab's folder (the one with compose.yaml); it shows what will be removed and asks you to type the confirmation before it deletes anything: ${RESET_IN_CONTAINER_COMMAND}` };
  fakeFetch({ "/api/settings/reset-preview": { status: 403, body: { error: refusal } } });
  renderWithApp(<ResetData />);
  await user.click(screen.getByRole("button", { name: "Preview deletion" }));
  const alert = await screen.findByRole("alert");
  // The server's words, whole and in order, with the command set apart as code.
  expect(alert).toHaveTextContent(refusal.hint);
  const command = within(alert).getByText(RESET_IN_CONTAINER_COMMAND);
  expect(command.tagName).toBe("CODE");
  expect(command).toHaveTextContent(/^docker compose exec lab python -m modellab\.delete_lab_data$/);
  // Nothing on the page runs it.
  expect(within(alert).queryByRole("button")).toBeNull();
  expect(screen.getByRole("button", { name: "Preview deletion" })).toBeDisabled();
});

it("drops cached deleted data and navigates only after successful deletion", async () => {
  const user = userEvent.setup();
  fakeFetch({ "/api/settings/reset-preview": { body: preview }, "POST /api/settings/reset": { body: { deleted: true } } });
  const { client } = renderWithApp(<ResetData />);
  client.setQueryData(["runs"], [{ id: "old-run" }]);
  await user.click(screen.getByRole("button", { name: "Preview deletion" }));
  await user.type(await screen.findByRole("textbox"), "DELETE MODEL LAB DATA");
  expect(reloadAfterReset).not.toHaveBeenCalled();
  await user.click(screen.getByRole("button", { name: "Permanently delete lab data" }));
  await waitFor(() => expect(reloadAfterReset).toHaveBeenCalledOnce());
  expect(client.getQueryData(["runs"])).toBeUndefined();
});
