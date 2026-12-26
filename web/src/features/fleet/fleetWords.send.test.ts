import { describe, expect, it } from "vitest";
import { addressKindWords, stateWords } from "./fleetWords";

const named = { machineName: "Desk" };

describe("the words of a send and of a copy, from their codes", () => {
  it.each([
    ["fleet_send_changed", "Nothing was sent", "Look at what would be sent again"],
    ["fleet_address_changed", "Nothing more was sent", "Abandon this send"],
    ["fleet_export_changed", "Nothing was sent", "Abandon this send"],
    ["fleet_preview_expired", "Nothing was sent", "Look at what would be sent again"],
    ["fleet_data_needed", "Nothing was sent", "send the data"],
    ["private_dataset", "Nothing was sent", "Tick"],
    ["fleet_private_resend", "Nothing was sent again", "confirm the private data again"],
    ["fleet_data_lost", "lost the data", "Check Desk"],
    ["fleet_data_gone", "no longer holds", "Look at what would be sent again"],
    ["fleet_data_mismatch", "differs from the text here", "Look at what would be sent again"],
    ["fleet_dataset_failed", "could not build", "Look at what would be sent again"],
    ["fleet_kind_unsupported", "ordinary GPT run", "Train"],
    ["fleet_data_unrecorded", "before runs recorded", "Make a new run"],
    ["fleet_data_changed", "no longer exactly", "Make a new run"],
    ["fleet_device_unavailable", "did not report", "Choose"],
    ["fleet_send_busy", "already", "moment"],
    ["fleet_send_confirmed", "already", "Look at what would be sent again"],
    ["fleet_send_unknown", "no send", "Look at what would be sent again"],
    ["fleet_send_done", "queued", "Stop"],
    ["fleet_run_deleted", "deleted this run", "forget"],
    ["fleet_not_yours", "not one this lab sent", "forget"],
    ["fleet_remote_run_busy", "already", "moment"],
    ["fleet_remote_run_unknown", "no record", "Runs"],
    ["fleet_machine_removed", "removed", "forget"],
    ["disk_low", "disk", "Storage"],
  ])("%s says what happened and what to do", (code, what, next) => {
    const words = stateWords(code, {}, named);
    expect(words.title).not.toBe("Could not check");
    expect(words.what.toLowerCase()).toContain(what.toLowerCase());
    expect(words.next.toLowerCase()).toContain(next.toLowerCase());
  });

  it.each([
    ["fleet_run_too_large", "smaller run"],
    ["fleet_sent_runs_full", "delete runs sent to it"],
    ["fleet_tokenisers_full", "delete received tokenisers"],
    ["fleet_datasets_full", "delete received datasets"],
    ["fleet_wrong_machine", "remove this machine and add it again"],
  ])("a machine's %s refusal says what the person can do", (machineCode, next) => {
    const words = stateWords("fleet_refused", { machine_code: machineCode, machine_message: "m", machine_hint: "h" }, named);
    expect(words.next).toContain(next);
    expect(words.quote?.message).toBe("m");
  });

  it("the address that changed names both kinds", () => {
    const words = stateWords("fleet_address_changed", { kind: "other", confirmed: "private" }, named);
    expect(words.what).toContain("may cross the internet");
    expect(words.what).toContain("private network");
  });

  it.each(["fleet_send_changed", "fleet_export_changed"])("%s part-way through a confirmed send says nothing more was sent, not nothing", code => {
    // The dataset's name, size and private mark leave with its announcement, before the upload.
    const words = stateWords(code, {}, { ...named, afterConfirming: true });
    expect(words.what).toMatch(/^Nothing more was sent/);
    expect(words.what).not.toMatch(/Nothing was sent/);
  });

  it("a dataset too large to send names both sizes", () => {
    const words = stateWords("fleet_data_too_large", { bytes: 60_000_000, limit: 50_000_000 }, named);
    expect(words.what).toContain("60,000,000 bytes");
    expect(words.what).toContain("50,000,000");
    expect(words.next).toContain("Nothing was sent");
  });

  it("a send's refusal by the machine keeps its quote", () => {
    const words = stateWords("fleet_refused", { machine_code: "queue_full", machine_message: "The queue is full.", machine_hint: "" }, named);
    expect(words.quote?.message).toBe("The queue is full.");
  });
});

describe("what an address kind means for who can read the traffic", () => {
  it("names each kind and who can read", () => {
    expect(addressKindWords("loopback").title).toBe("This computer (loopback)");
    expect(addressKindWords("loopback").who).toContain("does not leave this computer");
    expect(addressKindWords("private").who).toContain("same network");
    expect(addressKindWords("other").who).toContain("internet");
    expect(addressKindWords("<script>").title).toBe("Not known");
  });
});
