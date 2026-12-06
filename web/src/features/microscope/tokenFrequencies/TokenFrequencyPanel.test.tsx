import { act, render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router";
import { describe, expect, it, vi } from "vitest";
import { fakeFetch, type Routes } from "../../../test/fakes";
import { MicroscopeSelectionContext, type MicroscopeSelectionPair } from "../selection";
import { TokenFrequencyPanel } from "./TokenFrequencyPanel";
import { FrequencyReadout } from "./FrequencyReadout";
import type { FrequencyResult } from "./tokenFrequencyApi";
import { expectEveryControlExplained } from "../../../test/explained";

const base = "/api/model-token-frequencies";
const token = "c".repeat(32);
const runId = "ab".repeat(6);
const revision = "1".repeat(64);
const primary = { runId, step: 0, revision, confirmPrivate: true };
const requestSource = { run_id: runId, step: 0, expected_revision: revision, confirm_private: true };
const source = { run_id: runId, step: 0, revision, format: "checkpoint" };
const result = {
  source, split: "train", scope: "exact", observed_ids: 6,
  input: { dataset_id: "12".repeat(6), dataset_fingerprint: "2".repeat(64), text_sha256: "3".repeat(64), ids_sha256: "4".repeat(64) },
  vocabulary: { id: "34".repeat(6), type: "char", sha256: "5".repeat(64), unknown_id: 0, pieces: ["�", "b", "a", "z", "w", " "] },
  counts: [2, 0, 3, 1, 0, 0],
};

function setup(pair: MicroscopeSelectionPair | null = { primary }, routes: Routes = {}) {
  const fetch = fakeFetch({
    [`POST ${base}/start`]: { status: 202, body: { token, state: "running", phase: "verifying" } },
    [`POST ${base}/status`]: { body: { token, state: "ready" } },
    [`POST ${base}/result`]: { body: result },
    [`POST ${base}/cancel`]: { body: { token, state: "cancelled" } },
    ...routes,
  });
  const reopen = vi.fn();
  const refuse = vi.fn();
  const contents = (selection: MicroscopeSelectionPair | null) => <MemoryRouter>
    <MicroscopeSelectionContext.Provider value={selection}>
      <TokenFrequencyPanel onReopen={reopen} onPrivateRefusal={refuse} />
    </MicroscopeSelectionContext.Provider>
  </MemoryRouter>;
  const view = render(contents(pair));
  return { fetch, reopen, refuse, replace: (selection: MicroscopeSelectionPair | null) => view.rerender(contents(selection)) };
}

async function count(user: ReturnType<typeof userEvent.setup>) {
  await user.click(screen.getByRole("button", { name: "Count tokens" }));
}

describe("exact token frequencies", () => {
  it("waits for an explicit Count, then uses one complete result and selects the matching table ID", async () => {
    const user = userEvent.setup();
    const { fetch } = setup();
    await user.click(screen.getByText("Why count tokens?"));
    expect(fetch).not.toHaveBeenCalled();

    await count(user);
    const most = await screen.findByRole("region", { name: "Most common pieces" });
    expect(screen.getByText("6 stored token IDs")).toBeVisible();
    const first = within(most).getAllByRole("button")[0]!;
    expect(first).toHaveAccessibleName(/ID 2.*3 occurrences/i);
    first.focus();
    await user.keyboard("{Enter}");
    expect(screen.getByRole("heading", { name: "Selected vocabulary ID 2" })).toBeVisible();
    expect(screen.getByRole("button", { name: "Inspect vocabulary ID 2" })).toHaveAttribute("aria-pressed", "true");
    expect(screen.getByText("3 out of 6 stored IDs")).toBeVisible();
    const least = screen.getByRole("region", { name: "Least common observed pieces" });
    expect(within(least).getAllByRole("button")[0]).toHaveAccessibleName(/ID 3.*1 occurrence/i);
    expect(within(least).getAllByRole("button")).toHaveLength(3);
    expect(screen.getByText(/Both charts share one scale: a full bar is the most common piece, 3 occurrences\./))
      .toHaveTextContent("appear rarely in this split, so few training targets ask for them.");
    const fill = (region: HTMLElement) => region.querySelector<HTMLElement>(".token-frequency-bar__track > span")!.style.inlineSize;
    expect(fill(most)).toBe("100%");
    expect(fill(least)).not.toBe("100%");

    const table = screen.getByRole("table", { name: "Frozen vocabulary counts" });
    expect(within(table).getAllByRole("row")).toHaveLength(7);
    expectEveryControlExplained();
    await user.type(screen.getByRole("searchbox", { name: "Find by text or ID" }), "1");
    const rows = within(table).getAllByRole("row");
    expect(rows).toHaveLength(2);
    expect(within(rows[1]!).getByRole("button", { name: "Inspect vocabulary ID 1" })).toBeVisible();
    expect(within(rows[1]!).getByRole("cell", { name: "0" })).toBeVisible();
    expect(fetch.mock.calls.map(([path]) => path)).toEqual([`${base}/start`, `${base}/status`, `${base}/result`]);
    expect(JSON.parse(String(fetch.mock.calls[0]?.[1]?.body))).toEqual({ source: requestSource, split: "train", scope: "exact" });
    expect(JSON.parse(String(fetch.mock.calls[2]?.[1]?.body))).toEqual({ source: requestSource, split: "train", scope: "exact", token });
  });

  it("finds a piece whatever its capitals, as the tensor search does (lab-06k)", async () => {
    const user = userEvent.setup();
    setup({ primary }, { [`POST ${base}/result`]: { body: {
      ...result, vocabulary: { ...result.vocabulary, pieces: ["�", "The", "the", "z", "w", " "] } } } });
    await count(user);
    const table = await screen.findByRole("table", { name: "Frozen vocabulary counts" });
    await user.type(screen.getByRole("searchbox", { name: "Find by text or ID" }), "THE");
    const rows = within(table).getAllByRole("row");
    expect(rows).toHaveLength(3);
    expect(within(rows[1]!).getByRole("button", { name: "Inspect vocabulary ID 1" })).toBeVisible();
    expect(within(rows[2]!).getByRole("button", { name: "Inspect vocabulary ID 2" })).toBeVisible();
  });

  it("keeps every zero count when a verified split is empty", async () => {
    const user = userEvent.setup();
    setup({ primary }, { [`POST ${base}/result`]: {
      body: { ...result, observed_ids: 0, counts: result.counts.map(() => 0) },
    } });
    await count(user);
    expect(await screen.findByText("The verified split contains no token IDs.")).toBeVisible();
    const table = screen.getByRole("table", { name: "Frozen vocabulary counts" });
    expect(within(table).getAllByRole("row")).toHaveLength(7);
    expect(screen.queryByRole("region", { name: "Most common pieces" })).not.toBeInTheDocument();
    expect(within(table).getAllByRole("cell", { name: "No relative frequency" })).toHaveLength(6);
  });

  it("reads whole words as literal text and preserves the unknown entry", async () => {
    const user = userEvent.setup();
    setup({ primary }, { [`POST ${base}/result`]: {
      body: { ...result, observed_ids: 3, counts: [1, 2],
        vocabulary: { ...result.vocabulary, type: "word", pieces: ["�", "red"] } },
    } });
    await count(user);
    const most = await screen.findByRole("region", { name: "Most common pieces" });
    expect(within(most).getByRole("button", { name: /ID 1, red, 2 occurrences/ })).toBeVisible();
    await user.click(within(most).getByRole("button", { name: /ID 0, Unknown piece/ }));
    expect(screen.getByText(/uses this ID for a piece missing from its vocabulary/)).toBeVisible();
  });

  it("paginates frozen BPE IDs, preserves partial bytes and searches unused entries", async () => {
    const user = userEvent.setup();
    const pieces = Array.from({ length: 257 }, (_, id) => id === 256 ? btoa("a\xc3") : btoa(String.fromCharCode(id)));
    const counts = pieces.map((_, id) => id === 256 ? 2 : 0);
    setup({ primary }, { [`POST ${base}/result`]: {
      body: { ...result, observed_ids: 2, counts,
        vocabulary: { ...result.vocabulary, type: "bpe", unknown_id: null, pieces } },
    } });
    await count(user);
    await screen.findByText("257 frozen vocabulary entries", { exact: false });
    expect(screen.getByText("Page 1 of 13")).toBeVisible();
    await user.click(screen.getByRole("button", { name: "Next entries" }));
    expect(screen.getByText("Page 2 of 13")).toBeVisible();
    const most = screen.getByRole("region", { name: "Most common pieces" });
    await user.click(within(most).getByRole("button", { name: /ID 256/ }));
    expect(screen.getByText("Page 13 of 13")).toBeVisible();
    expect(screen.getByText("61 C3", { exact: false })).toBeVisible();
    expect(screen.getByText(/cannot be decoded as complete UTF-8/)).toBeVisible();
    const search = screen.getByRole("searchbox", { name: "Find by text or ID" });
    await user.type(search, "169");
    const table = screen.getByRole("table", { name: "Frozen vocabulary counts" });
    expect(within(table).getAllByRole("row")).toHaveLength(2);
    expect(within(table).getByRole("button", { name: "Inspect vocabulary ID 169" })).toBeVisible();
    expect(within(table).getByRole("cell", { name: "0" })).toBeVisible();
    await user.clear(search);
    await user.type(search, "255");
    await user.click(within(table).getByRole("button", { name: "Inspect vocabulary ID 255" }));
    expect(screen.getByText(/Some base bytes never occur in valid UTF-8/)).toBeVisible();
  });

  it("aborts polling and cancels the original ticket when the split changes", async () => {
    const user = userEvent.setup();
    let finish!: (reply: { body: unknown }) => void;
    let statusSignal: AbortSignal | null | undefined;
    const pending = new Promise<{ body: unknown }>(done => { finish = done; });
    const { fetch } = setup({ primary }, { [`POST ${base}/status`]: init => { statusSignal = init?.signal; return pending; } });
    await count(user);
    await vi.waitFor(() => expect(statusSignal?.aborted).toBe(false));
    await user.selectOptions(screen.getByRole("combobox", { name: "Dataset split" }), "val");
    expect(statusSignal?.aborted).toBe(true);
    const cancel = fetch.mock.calls.find(([path]) => path === `${base}/cancel`);
    expect(JSON.parse(String(cancel?.[1]?.body))).toEqual({ source: requestSource, split: "train", scope: "exact", token });
    await act(() => { finish({ body: { token, state: "ready" } }); });
    expect(screen.queryByRole("table", { name: "Frozen vocabulary counts" })).not.toBeInTheDocument();
    expect(fetch.mock.calls.some(([path]) => path === `${base}/result`)).toBe(false);
  });

  it("cancels a startup receipt that arrives after consent is revoked", async () => {
    const user = userEvent.setup();
    let finish!: (reply: { body: unknown }) => void;
    const pending = new Promise<{ body: unknown }>(done => { finish = done; });
    const { fetch, replace } = setup({ primary }, { [`POST ${base}/start`]: () => pending });
    await count(user);
    replace(null);
    await act(() => { finish({ body: { token, state: "running", phase: "verifying" } }); });
    expect(fetch.mock.calls.map(([path]) => path)).toEqual([`${base}/start`, `${base}/cancel`]);
  });

  it("keeps an invalid complete vector or unrelated saved revision out of the table", async () => {
    const user = userEvent.setup();
    const { reopen } = setup({ primary }, { [`POST ${base}/result`]: { body: { ...result, observed_ids: 7 } } });
    await count(user);
    await screen.findByRole("alert");
    expect(screen.queryByRole("table", { name: "Frozen vocabulary counts" })).not.toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Reopen step 0" }));
    expect(reopen).toHaveBeenCalledWith(0);
  });
});

it("does not call validation pieces training targets", () => {
  render(<FrequencyReadout result={{ ...result, split: "val" } as unknown as FrequencyResult} />);
  const note = screen.getByText(/Both charts share one scale/);
  expect(note).toHaveTextContent("appear rarely in this split.");
  expect(note).not.toHaveTextContent(/training targets/);
});
