import { screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, onTestFinished } from "vitest";
import { fakeFetch, type Route, type Routes } from "../../test/fakes";
import { expectEveryControlExplained } from "../../test/explained";
import { renderWithApp } from "../../test/render";
import { installFocusKeeper } from "../../components/focusKeeper";
import { RetentionPreview } from "./RetentionPreview";
import { ENROL_COMMAND, type Preview, type SavedFile } from "./retention";

const base = "/api/runs/r/retention";
const file = (format: SavedFile["format"], step: number, bytes: number, extra: Partial<SavedFile> = {}): SavedFile => ({
  format, step, bytes, byte_source: "measured", eligible: true, protected: [], would_remove: false, ...extra,
});
// The sizes of a disposable CPU run recorded in ticket lab-g3c.11.2 (0, 2 and 3 saved as 77,549, 66,355 and 199,264 bytes).
const files = [
  file("checkpoint", 0, 77_549, { protected: ["continuation_unverified", "initial"] }),
  file("snapshot", 2, 66_355),
  file("checkpoint", 3, 199_264, { protected: ["published", "latest_full", "continuation_unverified"] }),
];
const totals = (bytes: number) => ({ measured_bytes: bytes, recorded_bytes: 0, recorded_files: 0, unknown_files: 0, exact_bytes: bytes });
function view(policy?: { limit_bytes: number }, extra: Partial<Preview> = {}): Preview {
  const limited = policy ? { version: 1 as const, mode: "limit_bytes" as const, limit_bytes: policy.limit_bytes, keep_initial: true, keep_final: true } : undefined;
  const entries = files.map(entry => ({ ...entry, would_remove: Boolean(limited) && entry.format === "snapshot" }));
  return {
    placement: "settled", supports_policy: true, policy_status: "keep_all_default", recorded_policy: { version: 1, mode: "keep_all" },
    preview_policy: limited ?? { version: 1, mode: "keep_all" }, continuation: "unverified", interrupted_removal: null, enrolled: true,
    entries, totals: { held: totals(343_168), retained: totals(limited ? 276_813 : 343_168), removable: totals(limited ? 66_355 : 0) },
    protected_excess_bytes: limited ? 0 : null, estimate: null, ...extra,
  };
}
function show(routes: Routes = {}, runStatus = "stopped") {
  const requests = fakeFetch({
    [`POST ${base}/preview`]: init => ({ body: view(JSON.parse(String(init?.body)).policy) }),
    ...routes,
  });
  renderWithApp(<RetentionPreview runId="r" placementVersion="v" runStatus={runStatus} />);
  return requests;
}
const posts = (requests: ReturnType<typeof fakeFetch>) => requests.mock.calls
  .filter(([, init]) => init?.method === "POST").map(([address, init]) => [address, JSON.parse(String(init?.body))]);
async function openPanel() {
  const user = userEvent.setup();
  await user.click(screen.getByRole("button", { name: "Preview saved files" }));
  const panel = within(await screen.findByRole("region", { name: "Saved files and their limit" }));
  await panel.findByText(/343,168 bytes measured/);
  return { user, panel };
}

describe("Saved files and their limit", () => {
  it("says it is working while the server reads the files", async () => {
    show({ [`POST ${base}/preview`]: () => new Promise(() => {}) });
    await userEvent.setup().click(screen.getByRole("button", { name: "Preview saved files" }));
    expect(await screen.findByText("Working on this run’s saved files…")).toBeVisible();
  });

  it("shows the server's error when the files cannot be read", async () => {
    show({ [`POST ${base}/preview`]: { status: 409, body: { error: { code: "retention_inventory_unavailable",
      message: "The saved-file inventory cannot be verified.", hint: "Check the original storage and choose Preview again." } } } });
    await userEvent.setup().click(screen.getByRole("button", { name: "Preview saved files" }));
    expect(await screen.findByRole("alert")).toHaveTextContent("The saved-file inventory cannot be verified.");
  });

  it("says when the check's process did not start, and the check can be pressed again (lab-6id)", async () => {
    const message = "The process that checks continued training did not start: it could not be launched, ended before it was ready, or was not ready within 120 seconds. Nothing was checked, so every full checkpoint is kept.";
    const hint = "Close other programs, then check continued training again. If it still does not start, restart the lab.";
    show({ [`POST ${base}/check`]: { status: 503, body: { error: { code: "retention_continuation_not_started", message, hint } } } });
    const { user, panel } = await openPanel();
    await user.click(panel.getByRole("button", { name: "Check continued training" }));
    const alert = await panel.findByRole("alert");
    expect(alert).toHaveTextContent(message);
    expect(alert).toHaveTextContent(hint);
    expect(panel.queryByText(/Checked: the full checkpoint/)).toBeNull();
    expect(panel.getByRole("button", { name: "Check continued training" })).toBeEnabled();
  });

  it("says plainly when a run has no saved files", async () => {
    show({ [`POST ${base}/preview`]: { body: { ...view(), entries: [], totals: { held: totals(0), retained: totals(0), removable: totals(0) } } } });
    await userEvent.setup().click(screen.getByRole("button", { name: "Preview saved files" }));
    expect(await screen.findByText(/This run has no saved files yet/)).toBeVisible();
  });

  it("explains enrolment and offers no removal when the data folder is not enrolled", async () => {
    const requests = show({ [`POST ${base}/preview`]: { body: view(undefined, { enrolled: false }) } });
    const { panel } = await openPanel();
    expect(panel.getByText(/Removing files is switched off/)).toBeVisible();
    expect(panel.getByText(/Only the owner can do it, by hand, with the lab stopped/)).toBeVisible();
    expect(panel.getByText(ENROL_COMMAND)).toBeVisible();
    expect(panel.queryByRole("button", { name: "Review removal" })).toBeNull();
    expect(panel.queryByRole("button", { name: "Check continued training" })).toBeNull();
    expectEveryControlExplained();
    expect(posts(requests).map(([address]) => address)).toEqual([`${base}/preview`]);
  });

  it("gives the one true reason every file is kept when a limit cannot apply here", async () => {
    // The server's shape on an unenrolled lab (`training/retention/preview.py` `_as_preview`): every file "unsupported",
    // and so the newest save is not eligible either. The table names the cause, not its consequences.
    const unsupported = files.map(entry => ({ ...entry, eligible: false,
      protected: ["unsupported", "publication_unsettled", ...entry.protected] }));
    show({ [`POST ${base}/preview`]: { body: { ...view(undefined, { enrolled: false, supports_policy: false }), entries: unsupported } } });
    const { panel } = await openPanel();
    const table = within(panel.getByRole("region", { name: "Saved files" }));
    expect(table.getAllByRole("cell", { name: "No limit can apply to this run here, so every file is kept" })).toHaveLength(3);
    expect(table.queryByText(/newest save could not be confirmed/)).toBeNull();
    expect(panel.queryByRole("textbox", { name: "Proposed limit in bytes" })).toBeNull();
  });

  it("states that the starting save is always kept, offers no switch for it and always asks to keep it", async () => {
    const requests = show();
    const { user, panel } = await openPanel();
    expect(panel.queryByRole("checkbox", { name: /starting save/i })).toBeNull();
    expect(panel.getByText(/The starting save \(step 0, the model before its first training update\) is always kept/)).toBeVisible();
    await user.type(panel.getByRole("textbox", { name: "Proposed limit in bytes" }), "280000");
    await user.click(panel.getByRole("button", { name: "Preview this limit" }));
    await panel.findByText("Previewed limit 280,000 bytes.");
    const [, body] = posts(requests).at(-1)!;
    expect(body.policy).toEqual({ version: 1, mode: "limit_bytes", limit_bytes: 280_000, keep_initial: true, keep_final: true });
    const table = within(panel.getByRole("region", { name: "Saved files" }));
    expect(table.getByRole("cell", { name: /The starting save, which is always kept/ })).toBeVisible();
    expectEveryControlExplained();
  });

  it("says a recorded limit that asked to remove the starting save keeps it anyway", async () => {
    // A policy file from an earlier version of the lab, or written by hand.
    const recorded = { version: 1 as const, mode: "limit_bytes" as const, limit_bytes: 280_000, keep_initial: false, keep_final: true };
    show({ [`POST ${base}/preview`]: { body: view(undefined, { recorded_policy: recorded, policy_status: "recorded" }) } });
    const { panel } = await openPanel();
    expect(panel.getByText(/This run’s recorded limit asks to remove the starting save\. The lab keeps it anyway/)).toBeVisible();
  });

  it("previews, checks, names exactly what will go, then removes it and shows the measured result", async () => {
    const applied = { policy: { version: 1, mode: "limit_bytes", limit_bytes: 280_000, keep_initial: true, keep_final: true },
      removed: [{ format: "snapshot", step: 2, bytes: 66_355 }], removed_bytes: 66_355, not_removed: [], stopped: null };
    const requests = show({
      [`POST ${base}/check`]: { body: { check: "c".repeat(32), step: 3, expires_in_seconds: 60 } },
      [`POST ${base}/propose`]: init => ({ body: { preview: view(JSON.parse(String(init?.body)).policy), token: "t".repeat(32), expires_in_seconds: 60 } }),
      [`POST ${base}/apply`]: { body: applied },
    });
    const { user, panel } = await openPanel();
    // The picture names each saved file in step order.
    expect(panel.getByRole("img", { name: /Full checkpoint at step 0, 77,549 bytes, keep; Snapshot at step 2, 66,355 bytes, keep/ })).toBeVisible();
    await user.type(panel.getByRole("textbox", { name: "Proposed limit in bytes" }), "280000");
    await user.click(panel.getByRole("button", { name: "Preview this limit" }));
    expect(await panel.findByRole("img", { name: /Snapshot at step 2, 66,355 bytes, remove/ })).toBeVisible();
    expect(panel.getByRole("img", { name: "276,813 bytes kept and 66,355 bytes removed, against a limit of 280,000 bytes." })).toBeVisible();
    await user.click(panel.getByRole("button", { name: "Check continued training" }));
    expect(await panel.findByText(/Checked: the full checkpoint at step 3 passed\. Held for/)).toBeVisible();
    expectEveryControlExplained();
    await user.click(panel.getByRole("button", { name: "Review removal" }));
    const question = await panel.findByRole("heading", { name: "Remove 1 file, 66,355 bytes?" });
    await waitFor(() => expect(question).toHaveFocus());
    const confirm = within(panel.getByRole("group", { name: "Remove 1 file, 66,355 bytes?" }));
    expect(confirm.getByRole("listitem")).toHaveTextContent("Snapshot at step 2 · 66,355 bytes");
    expect(confirm.queryByText(/changed since your last preview/)).toBeNull();
    expectEveryControlExplained();
    await user.click(confirm.getByRole("button", { name: "Confirm and apply" }));
    const result = await panel.findByRole("heading", { name: "Removed 1 file, 66,355 bytes" });
    await waitFor(() => expect(result).toHaveFocus());
    expect(panel.getByText(/recorded limit is now 280,000 bytes/)).toBeVisible();
    const policy = { version: 1, mode: "limit_bytes", limit_bytes: 280_000, keep_initial: true, keep_final: true };
    await waitFor(() => expect(posts(requests)).toEqual([
      [`${base}/preview`, {}],
      [`${base}/preview`, { policy }],
      [`${base}/check`, { confirm_private: false }],
      [`${base}/propose`, { policy, check: "c".repeat(32) }],
      [`${base}/apply`, { token: "t".repeat(32) }],
      // Then the files are read again to show what is left.
      [`${base}/preview`, { check: "c".repeat(32) }],
    ]));
  });

  it.each([false, true])("keeps the keyboard focus when the check passes and when its hold lapses (focus keeper %s)", async (keeper) => {
    // The button the person pressed is replaced by the result, then comes back when the
    // hold lapses: the focus must follow it each time, not fall back to the page. With the
    // app's focus keeper (main.tsx), focus waits beside the disabled button, which still
    // counts as lost (found in review of lab-j04).
    const stop = keeper ? installFocusKeeper(document) : () => {};
    onTestFinished(stop);
    show({ [`POST ${base}/check`]: { body: { check: "c".repeat(32), step: 3, expires_in_seconds: 0.2 } } });
    const { user, panel } = await openPanel();
    await user.click(panel.getByRole("button", { name: "Check continued training" }));
    const note = await panel.findByText(/Checked: the full checkpoint at step 3 passed\./);
    await waitFor(() => expect(note).toHaveFocus());
    const again = await panel.findByRole("button", { name: "Check continued training" }, { timeout: 2000 });
    await waitFor(() => expect(again).toHaveFocus());
  });

  it("does not speak of files being removed when the question removes none", async () => {
    show({ [`POST ${base}/propose`]: () => ({ body: { preview: view({ limit_bytes: 1 }, {
      entries: files.map(entry => ({ ...entry, would_remove: false })) }), token: "t".repeat(32), expires_in_seconds: 60 } }) });
    const { user, panel } = await openPanel();
    await user.type(panel.getByRole("textbox", { name: "Proposed limit in bytes" }), "1");
    await user.click(panel.getByRole("button", { name: "Review removal" }));
    const confirm = within(await panel.findByRole("group", { name: "Record this limit? No file would be removed." }));
    expect(confirm.getByText(/is recorded for this run and no file is removed/)).toBeVisible();
    expect(confirm.queryByText(/Exactly these files are removed/)).toBeNull();
  });

  it("leaves the focus where the person moved it while the check ran", async () => {
    let pass: (value: Route) => void = () => {};
    show({ [`POST ${base}/check`]: () => new Promise<Route>(resolve => { pass = resolve; }) });
    const { user, panel } = await openPanel();
    await user.click(panel.getByRole("button", { name: "Check continued training" }));
    const limit = panel.getByRole("textbox", { name: "Proposed limit in bytes" });
    limit.focus();
    pass({ body: { check: "c".repeat(32), step: 3, expires_in_seconds: 60 } });
    expect(await panel.findByText(/Checked: the full checkpoint at step 3 passed\./)).toBeVisible();
    expect(limit).toHaveFocus();
  });

  it("says when the held list differs from the last preview, and Keep the files sends nothing", async () => {
    const requests = show({ [`POST ${base}/propose`]: () => ({ body: { preview: view({ limit_bytes: 1 }, {
      entries: files.map(entry => ({ ...entry, would_remove: true })) }), token: "t".repeat(32), expires_in_seconds: 60 } }) });
    const { user, panel } = await openPanel();
    await user.type(panel.getByRole("textbox", { name: "Proposed limit in bytes" }), "1");
    await user.click(panel.getByRole("button", { name: "Review removal" }));
    expect(await panel.findByText(/The files changed since your last preview/)).toBeVisible();
    expect(panel.getByRole("heading", { name: "Remove 3 files, 343,168 bytes?" })).toBeVisible();
    await user.keyboard("{Escape}");
    expect(panel.getByRole("button", { name: "Review removal" })).toHaveFocus();
    expect(posts(requests).some(([address]) => address === `${base}/apply`)).toBe(false);
  });

  it("names the files kept when a removal stops part-way, with the reason", async () => {
    show({
      [`POST ${base}/propose`]: { body: { preview: view({ limit_bytes: 1 }), token: "t".repeat(32), expires_in_seconds: 60 } },
      [`POST ${base}/apply`]: { body: { policy: { version: 1, mode: "limit_bytes", limit_bytes: 1, keep_initial: true, keep_final: true },
        removed: [], removed_bytes: 0, not_removed: [{ format: "snapshot", step: 2 }],
        stopped: { code: "retention_changed", message: "The approved saved-file retirement can no longer be verified.", hint: "Check the original storage and request a new preview." } } },
    });
    const { user, panel } = await openPanel();
    await user.type(panel.getByRole("textbox", { name: "Proposed limit in bytes" }), "1");
    await user.click(panel.getByRole("button", { name: "Review removal" }));
    await user.click(await panel.findByRole("button", { name: "Confirm and apply" }));
    expect(await panel.findByRole("heading", { name: "No files removed" })).toBeVisible();
    expect(panel.getByRole("alert")).toHaveTextContent("can no longer be verified");
    expect(panel.getByText("Snapshot at step 2")).toBeVisible();
  });

  it("keeps every full checkpoint of a finished run without offering the check", async () => {
    show({}, "finished");
    const { panel } = await openPanel();
    expect(panel.getByText(/This run is finished, so all of its full checkpoints are kept/)).toBeVisible();
    expect(panel.queryByRole("button", { name: "Check continued training" })).toBeNull();
    // Try-out of 29 December 2026: each full checkpoint's row said it was kept until the check
    // passed, a check this run can never take (the server refuses it, retention_run_finished).
    const table = within(panel.getByRole("table"));
    expect(table.queryByText(/until “Check continued training” has passed/)).toBeNull();
    expect(table.getAllByText(/The run is finished, so every full checkpoint is kept/)).toHaveLength(2);
  });

  it("turns a recorded limit off with a confirmation that removes nothing", async () => {
    const recorded = { version: 1 as const, mode: "limit_bytes" as const, limit_bytes: 280_000, keep_initial: true, keep_final: true };
    const requests = show({
      [`POST ${base}/preview`]: { body: view(undefined, { recorded_policy: recorded, policy_status: "recorded" }) },
      [`POST ${base}/propose`]: { body: { preview: view(undefined), token: "t".repeat(32), expires_in_seconds: 60 } },
      [`POST ${base}/apply`]: { body: { policy: { version: 1, mode: "keep_all" }, removed: [], removed_bytes: 0, not_removed: [], stopped: null } },
    });
    const { user, panel } = await openPanel();
    // The recorded limit fills the form.
    expect(panel.getByRole("textbox", { name: "Proposed limit in bytes" })).toHaveValue("280000");
    await user.click(panel.getByRole("button", { name: "Turn the limit off" }));
    expect(await panel.findByRole("heading", { name: "Turn the limit off and keep every saved file?" })).toBeVisible();
    await user.click(panel.getByRole("button", { name: "Confirm and apply" }));
    expect(await panel.findByText(/This run now keeps every saved file/)).toBeVisible();
    // Nothing was removed, so nothing was measured before removal.
    expect(panel.queryByText(/measured just before it was removed/)).toBeNull();
    expect(posts(requests)).toContainEqual([`${base}/propose`, { policy: { version: 1, mode: "keep_all" } }]);
  });

  it("says what a limit must be, read with the field, when the typed limit cannot be used", async () => {
    show();
    const { user, panel } = await openPanel();
    const field = panel.getByRole("textbox", { name: "Proposed limit in bytes" });
    expect(field).not.toHaveAttribute("aria-invalid");
    for (const typed of ["1,000,000", "1e6", "abc", "0", "-5", "1.5"]) {
      await user.clear(field);
      await user.type(field, typed);
      expect(field).toHaveAttribute("aria-invalid", "true");
      expect(field).toHaveAccessibleDescription(/Type a whole number of bytes above zero, in digits only/);
      expect(panel.getByRole("button", { name: "Preview this limit" })).toBeDisabled();
    }
    // Digits with a leading 0 are refused too, and the message says so rather than only "digits only".
    await user.clear(field);
    await user.type(field, "0100");
    expect(field).toHaveAccessibleDescription(/not starting with 0/);
    await user.clear(field);
    await user.type(field, "9999999999999999");
    expect(field).toHaveAccessibleDescription(/at most 9,007,199,254,740,991/);
    await user.clear(field);
    await user.type(field, "1000000");
    expect(field).not.toHaveAttribute("aria-invalid");
    expect(field).not.toHaveAccessibleDescription(/Type a whole number/);
    expect(panel.getByRole("button", { name: "Preview this limit" })).toBeEnabled();
  });

  it("says why each unprotected file is kept when Keep all is previewed", async () => {
    show();
    const { panel } = await openPanel();
    const table = within(panel.getByRole("region", { name: "Saved files" }));
    expect(table.queryByText("Fits within the limit")).toBeNull();
    expect(table.getByRole("cell", { name: "This preview keeps every saved file" })).toBeVisible();
  });

  it("gives a keep-all reason that stays true while a recorded limit is being turned off", async () => {
    const recorded = { version: 1 as const, mode: "limit_bytes" as const, limit_bytes: 280_000, keep_initial: true, keep_final: true };
    show({
      [`POST ${base}/preview`]: { body: view(undefined, { recorded_policy: recorded, policy_status: "recorded" }) },
      // The server's fresh preview for turning the limit off: Keep all previewed, the limit still recorded.
      [`POST ${base}/propose`]: { body: { preview: view(undefined, { recorded_policy: recorded, policy_status: "recorded" }),
        token: "t".repeat(32), expires_in_seconds: 60 } },
    });
    const { user, panel } = await openPanel();
    await user.click(panel.getByRole("button", { name: "Turn the limit off" }));
    await panel.findByRole("heading", { name: "Turn the limit off and keep every saved file?" });
    expect(panel.getByText("Recorded limit 280,000 bytes.")).toBeVisible();
    const table = within(panel.getByRole("region", { name: "Saved files" }));
    expect(table.queryByText(/No limit is recorded/)).toBeNull();
    expect(table.getByRole("cell", { name: "This preview keeps every saved file" })).toBeVisible();
  });

  it("names each cell by its column, so a phone can show a row as one block without the header", async () => {
    show();
    const { panel } = await openPanel();
    const table = within(panel.getByRole("region", { name: "Saved files" }));
    const row = table.getAllByRole("row")[1]!;
    expect(within(row).getAllByRole("cell").map(cell => cell.dataset.label)).toEqual(["Step", "Kind", "Would be", "Size", "Size is", "Why"]);
  });

  it("lists removed files in step order, as the question did", async () => {
    const policy = { version: 1, mode: "limit_bytes", limit_bytes: 1, keep_initial: true, keep_final: true };
    const several = [file("checkpoint", 0, 10, { protected: ["initial"] }), file("snapshot", 1, 20, { would_remove: true }),
      file("snapshot", 2, 30, { would_remove: true }), file("checkpoint", 3, 40, { protected: ["published"] })];
    show({
      [`POST ${base}/propose`]: { body: { preview: view({ limit_bytes: 1 }, { entries: several }), token: "t".repeat(32), expires_in_seconds: 60 } },
      // The server lists them in the order it removed them, newest first.
      [`POST ${base}/apply`]: { body: { policy, removed: [{ format: "snapshot", step: 2, bytes: 30 }, { format: "snapshot", step: 1, bytes: 20 }],
        removed_bytes: 50, not_removed: [], stopped: null } },
    });
    const { user, panel } = await openPanel();
    await user.type(panel.getByRole("textbox", { name: "Proposed limit in bytes" }), "1");
    await user.click(panel.getByRole("button", { name: "Review removal" }));
    const asked = within(await panel.findByRole("group", { name: "Remove 2 files, 50 bytes?" })).getAllByRole("listitem").map(item => item.textContent);
    await user.click(panel.getByRole("button", { name: "Confirm and apply" }));
    const result = within(await panel.findByRole("group", { name: "Removed 2 files, 50 bytes" }));
    expect(result.getAllByRole("listitem").map(item => item.textContent)).toEqual(asked);
    expect(asked).toEqual(["Snapshot at step 1 · 20 bytes", "Snapshot at step 2 · 30 bytes"]);
  });

  it("finishes an interrupted removal from its own button", async () => {
    const requests = show({
      [`POST ${base}/preview`]: { body: view(undefined, { interrupted_removal: "snapshot" }) },
      [`POST ${base}/settle`]: { body: { settled: false, restored: true } },
    });
    const { user, panel } = await openPanel();
    expect(panel.getByRole("heading", { name: "A removal was interrupted" })).toBeVisible();
    await user.click(panel.getByRole("button", { name: "Finish the interrupted removal" }));
    expect(await panel.findByRole("heading", { name: "The file was put back" })).toBeVisible();
    expect(posts(requests)).toContainEqual([`${base}/settle`, {}]);
  });

  it("finishes a save's unfinished record from its own button and says nothing is removed (lab-hhq.17)", async () => {
    const requests = show({
      [`POST ${base}/preview`]: { body: view(undefined, { placement: "moving", unfinished_records: [{ format: "checkpoint", step: 3 }] }) },
      [`POST ${base}/finish-records`]: { body: { finished: [{ format: "checkpoint", step: 3 }], left: [] } },
    });
    const { user, panel } = await openPanel();
    const note = panel.getByRole("group", { name: "A save's record was left unfinished" });
    expect(note).toHaveTextContent("Full checkpoint at step 3");
    expect(note).toHaveTextContent(/No saved file is removed, moved or changed/);
    await user.click(within(note).getByRole("button", { name: "Finish the save records" }));
    const done = await panel.findByRole("heading", { name: "The save records are finished" });
    expect(done).toHaveFocus();
    expect(posts(requests)).toContainEqual([`${base}/finish-records`, {}]);
    expectEveryControlExplained();
  });

  it("says which records it left when a save no longer matches its record", async () => {
    show({
      [`POST ${base}/preview`]: { body: view(undefined, { placement: "moving", unfinished_records: [{ format: "snapshot", step: 2 }] }) },
      [`POST ${base}/finish-records`]: { body: { finished: [], left: [{ format: "snapshot", step: 2 }] } },
    });
    const { user, panel } = await openPanel();
    await user.click(panel.getByRole("button", { name: "Finish the save records" }));
    const left = await panel.findByRole("heading", { name: "Some records were left as they were" });
    expect(left.parentElement).toHaveTextContent("Snapshot at step 2");
  });
});

describe("A file the lab has no record of writing", () => {
  it("says, as the guide does, that it is kept for good and why, including a file put back after an interrupted removal", async () => {
    const { decision } = await import("./retention");
    const why = decision(file("snapshot", 2, 66_355, { protected: ["unregistered"] })).why;
    expect(why).toMatch(/kept for good/);
    expect(why).toMatch(/no limit removes it/);
    expect(why).toMatch(/put back after an interrupted removal/);
    expect(why).toMatch(/change time/);
    expect(why).toMatch(/You can still delete the run/);
  });
});
