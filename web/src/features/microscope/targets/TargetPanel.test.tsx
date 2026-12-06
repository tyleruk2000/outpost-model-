import { act, render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router";
import { describe, expect, it, vi } from "vitest";
import { fakeFetch, type Route } from "../../../test/fakes";
import { MicroscopeSelectionContext, type MicroscopeSelection } from "../selection";
import { TargetPanel } from "./TargetPanel";
import { expectEveryControlExplained } from "../../../test/explained";

const path = "/api/model-targets/read";
const revision = "1".repeat(64);
const pinned: MicroscopeSelection = { runId: "0123456789ab", step: 0, revision, confirmPrivate: true };
const baseRow = {
  batch_row: null, stream_start: null, column: 0, ids: [3, 5, 7], inputs: [3, 5], targets: [5, 7],
  pieces: [{ id: 3, text: "a", kind: "piece", bytes_hex: null }, { id: 5, text: "b", kind: "piece", bytes_hex: null },
    { id: 7, text: "c", kind: "piece", bytes_hex: null }],
  decoded_text: "abc",
};
const sample = {
  source: { run_id: pinned.runId, step: 0, revision, format: "checkpoint" },
  mode: "excerpt", split: "train", tokeniser: { id: "abcdef012345", type: "char", sha256: revision },
  dataset: { id: "012345abcdef", current_fingerprint: revision, recorded_fingerprint: revision,
    current_text_sha256: revision, recorded_text_sha256: revision, split_text_match: true, stream_ids_sha256: null },
  saved_shape: [8, 28], shown_shape: [1, 2], stream_tokens: null, rows: [baseRow],
  mask: { enabled: true, input_positions: 2, positions: [0, 1], visible_counts: [1, 2], cells: [[true, false], [true, true]] },
  excerpt: { kind: "prepared", text: "abc", start: 0, end: 3, split_chars: 3, origins: [], original: null, encoded_tokens: 3 },
  next_batch: { status: "not_requested", update: null, sampling: null, epoch: null, reason: null },
};

function view(selection = pinned, reopen = vi.fn(), onPrivateRefusal = vi.fn()) {
  return <MemoryRouter>
    <MicroscopeSelectionContext.Provider value={{ primary: selection }}>
      <TargetPanel onReopen={reopen} onPrivateRefusal={onPrivateRefusal} />
    </MicroscopeSelectionContext.Provider>
  </MemoryRouter>;
}

describe("training data and targets", () => {
  it("reads explicitly, steps through real piece positions by keyboard and shows exact IDs", async () => {
    const fetch = fakeFetch({ [`POST ${path}`]: { body: sample } });
    const user = userEvent.setup();
    render(view());
    expect(fetch).not.toHaveBeenCalled();
    await user.click(screen.getByRole("button", { name: "Read excerpt" }));
    expect(await screen.findByText("The current split matches the run’s recorded text hash.")).toBeVisible();
    expect(screen.getByText(/A character tokeniser gives one ID per character/)).toBeVisible();
    expect(screen.queryByText(/Byte-pair rules/)).not.toBeInTheDocument();
    const first = screen.getByRole("button", { name: "Prediction at position 1" });
    expect(first).toHaveAttribute("aria-pressed", "true");
    first.focus();
    await user.keyboard("{ArrowRight}");
    expect(screen.getByRole("button", { name: "Prediction at position 2" })).toHaveFocus();
    expect(screen.getByText("Position 2 can read input positions 1–2.")).toBeVisible();
    expect(screen.getByText(/Expected next piece for position 2/)).toHaveTextContent("c");
    await user.click(screen.getByText("Exact IDs and shapes"));
    expect(screen.getByRole("table", { name: "Exact input and target IDs" })).toBeVisible();
    await user.click(screen.getByText("Causal access matrix"));
    expect(screen.getByRole("table", { name: "Input access by prediction position" })).toBeVisible();
    expect(fetch).toHaveBeenCalledTimes(1);
    expect(JSON.parse(String(fetch.mock.calls[0]?.[1]?.body))).toMatchObject({
      source: { run_id: pinned.runId, step: 0, expected_revision: revision, confirm_private: true },
      selection: { mode: "excerpt", split: "train" },
    });
  });

  it("clears an in-flight read when step, revision or consent changes", async () => {
    let complete!: (value: Route) => void;
    const fetch = fakeFetch({ [`POST ${path}`]: () => new Promise(resolve => { complete = resolve; }) });
    const user = userEvent.setup();
    const panel = render(view());
    await user.click(screen.getByRole("button", { name: "Read excerpt" }));
    expect(screen.getByText("Checking recorded input files…")).toBeVisible();
    const signal = fetch.mock.calls[0]?.[1]?.signal;
    panel.rerender(view({ ...pinned, step: 2, revision: "2".repeat(64), confirmPrivate: false }));
    expect(signal?.aborted).toBe(true);
    await act(() => complete({ body: sample }));
    expect(screen.queryByText("The current split matches the run’s recorded text hash.")).not.toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Read excerpt" })).toBeEnabled();
  });

  it("offers a separate explicit read for changed private data", async () => {
    const fetch = fakeFetch({ [`POST ${path}`]: init =>
      JSON.parse(String(init?.body)).confirm_current_private ? { body: sample } : {
        status: 403, body: { error: { code: "private_target_dataset", message: "The current dataset has private text." } },
      },
    });
    render(view());
    const user = userEvent.setup();
    await user.click(screen.getByRole("button", { name: "Read excerpt" }));
    await screen.findByRole("button", { name: "Read the current private data" });
    expectEveryControlExplained();
    await user.click(await screen.findByRole("button", { name: "Read the current private data" }));
    expect(await screen.findByText("The current split matches the run’s recorded text hash.")).toBeVisible();
    expect(JSON.parse(String(fetch.mock.calls[1]?.[1]?.body)).confirm_current_private).toBe(true);
  });

  it("identifies an unavailable next batch and can switch to a selected stream window", async () => {
    const answer = { ...sample, mode: "next_batch", rows: [], shown_shape: [0, 0], excerpt: null,
      next_batch: { status: "unavailable", reason: "weights_only", update: null, sampling: null, epoch: null } };
    fakeFetch({ [`POST ${path}`]: { body: answer } });
    render(view());
    const user = userEvent.setup();
    await user.selectOptions(screen.getByRole("combobox", { name: "Data to inspect" }), "stream");
    await user.selectOptions(screen.getByRole("combobox", { name: "Read from the stream" }), "next_batch");
    expectEveryControlExplained();
    await user.click(screen.getByRole("button", { name: "Reproduce next batch" }));
    expect(await screen.findByText(/This weights-only snapshot has no saved batch generator/)).toBeVisible();
    await user.click(screen.getByRole("button", { name: "Select a stream window" }));
    expect(screen.queryByText(/This weights-only snapshot has no saved batch generator/)).not.toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Read stream window" })).toBeEnabled();
  });
});
