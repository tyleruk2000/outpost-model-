import { act, fireEvent, render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router";
import { describe, expect, it, vi } from "vitest";
import { fakeFetch, type Routes } from "../../../test/fakes";
import { MicroscopeSelectionContext, type MicroscopeSelectionPair } from "../selection";
import { ArchitecturePanel } from "./ArchitecturePanel";
import { catalogueFixture, revision, runId } from "./architectureFixtures";

const endpoint = "POST /api/model-tensors/catalogue";
const primary = { runId, step: 0, revision, confirmPrivate: true };
const comparison = { ...primary, step: 3, revision: "c".repeat(64) };

function setup(selection: MicroscopeSelectionPair | null, routes: Routes = {}) {
  const onReopen = vi.fn();
  const onPrivateRefusal = vi.fn();
  const fetch = fakeFetch({ [endpoint]: { body: catalogueFixture() }, ...routes });
  const contents = (pair: MicroscopeSelectionPair | null) => <MemoryRouter>
    <MicroscopeSelectionContext.Provider value={pair}>
      <ArchitecturePanel onReopen={onReopen} onPrivateRefusal={onPrivateRefusal} />
    </MicroscopeSelectionContext.Provider>
  </MemoryRouter>;
  const view = render(contents(selection));
  return { ...view, fetch, onReopen, onPrivateRefusal, replace: (pair: MicroscopeSelectionPair | null) => view.rerender(contents(pair)) };
}

describe("architecture panel", () => {
  it("only reads the exact catalogue and links to the output table without starting a calculation", async () => {
    const user = userEvent.setup();
    const { fetch, replace } = setup(null);
    expect(fetch).not.toHaveBeenCalled();
    replace({ primary, comparison });

    const map = await screen.findByRole("region", { name: "Architecture map" });
    await user.click(within(map).getByRole("button", { name: "Inspect Vocabulary scores" }));
    const component = screen.getByText("Vocabulary scores", { selector: "summary" });
    expect(component).toHaveFocus();
    expect(component.parentElement).toHaveAttribute("open");
    const tensor = await screen.findByRole("link", { name: "Open tok_emb.weight in Saved tensors" });
    expect(tensor).toHaveAttribute("href", `/microscope?run=${runId}&step=0&compare=3&view=tensors&tensor=tok_emb.weight`);
    const alias = screen.getByText("head.weight", { selector: "summary code" });
    await user.click(alias);
    expect(within(tensor.closest("li")!).getByText(/Alias for/)).toBeVisible();
    expect(screen.getByRole("link", { name: "Calculate scores in Explore" })).toHaveAttribute("href", `/explore?run=${runId}&step=0&panel=odds`);
    expect(screen.getByRole("link", { name: "Inspect this component with a prompt" })).toHaveAttribute("href", `/microscope?run=${runId}&step=0&compare=3&panel=predictions&view=prompt`);
    expect(fetch).toHaveBeenCalledTimes(1);
    expect(JSON.parse(String(fetch.mock.calls[0]?.[1]?.body))).toEqual({
      primary: { run_id: runId, step: 0, expected_revision: revision, confirm_private: true },
    });
  });

  it("opens and closes layer disclosures independently", async () => {
    const user = userEvent.setup();
    setup({ primary });
    const map = await screen.findByRole("region", { name: "Architecture map" });
    const layerOne = within(map).getByRole("button", { name: "Inspect Layer 1" });
    const layerTwo = within(map).getByRole("button", { name: "Inspect Layer 2" });
    await user.click(layerOne);
    const first = screen.getByText("Layer 1", { selector: "summary" });
    await user.click(layerTwo);
    const second = screen.getByText("Layer 2", { selector: "summary" });
    expect(first.parentElement).toHaveAttribute("open");
    expect(second.parentElement).toHaveAttribute("open");
    await user.click(second);
    expect(first.parentElement).toHaveAttribute("open");
    expect(second.parentElement).not.toHaveAttribute("open");
  });

  it("keeps the exact link visible with each array's independent native disclosure", async () => {
    const user = userEvent.setup();
    setup({ primary });
    const map = await screen.findByRole("region", { name: "Architecture map" });
    await user.click(within(map).getByRole("button", { name: "Inspect Final normalisation" }));
    const arrays = await screen.findByRole("list", { name: "Saved arrays" });
    const weight = within(arrays).getByText("ln_f.weight", { selector: "summary code" });
    const bias = within(arrays).getByText("ln_f.bias", { selector: "summary code" });
    const weightDetails = weight.closest("details");
    const biasDetails = bias.closest("details");
    expect(weightDetails).not.toHaveAttribute("open");
    expect(biasDetails).not.toHaveAttribute("open");
    expect(within(arrays).getByRole("link", { name: "Open ln_f.weight in Saved tensors" })).toBeVisible();
    await user.click(weight);
    expect(weightDetails).toHaveAttribute("open");
    expect(biasDetails).not.toHaveAttribute("open");
    await user.click(bias);
    expect(biasDetails).toHaveAttribute("open");
    await user.click(bias);
    expect(biasDetails).not.toHaveAttribute("open");
    expect(weightDetails).toHaveAttribute("open");
  });

  it("returns focus to Expand map when activation leaves focus on the map", async () => {
    const { container } = setup({ primary });
    const map = await screen.findByRole("region", { name: "Architecture map" });
    const expand = screen.getByRole("button", { name: "Expand map" });
    const dialog = container.querySelector("dialog")!;
    // jsdom lacks native dialog methods. Keep the actual button, state and close event.
    Object.assign(dialog, {
      showModal() { dialog.open = true; },
      close() { dialog.open = false; dialog.dispatchEvent(new Event("close")); },
    });
    map.focus();
    fireEvent.click(expand);
    expect(dialog).toHaveAttribute("open");
    await act(() => dialog.close());
    expect(expand).toHaveFocus();
  });

  it("explains the parameter count and weight bytes beside their displayed values", async () => {
    const user = userEvent.setup();
    setup({ primary });
    const parameters = await screen.findByRole("button", { name: "Help with unique parameters" });
    parameters.focus();
    await user.keyboard("{Enter}");
    expect(screen.getByRole("region", { name: "About unique parameters" })).toHaveTextContent(/shared.*once/i);
    await user.keyboard("{Escape}");
    expect(parameters).toHaveFocus();
    expect(screen.queryByRole("region", { name: "About unique parameters" })).not.toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Help with weight data" }));
    expect(screen.getByRole("region", { name: "About weight data" })).toHaveTextContent(/four bytes per parameter/i);
    await user.click(screen.getByText("How to read this build"));
    expect(screen.getByRole("link", { name: "Inspect the architecture and saved numbers from the terminal" }))
      .toHaveAttribute("href", "/guides/inspect-model-numbers");
  });

  it("ignores a late catalogue after consent is revoked", async () => {
    let finish!: (res: { body: unknown }) => void;
    let sent: AbortSignal | null | undefined;
    const delayed = new Promise<{ body: unknown }>(done => { finish = done; });
    const { replace } = setup({ primary }, {
      [endpoint]: init => { sent = init?.signal; return delayed; },
    });
    await screen.findByRole("status");
    expect(sent?.aborted).toBe(false);
    replace(null);
    expect(sent?.aborted).toBe(true);
    await act(() => { finish({ body: catalogueFixture() }); });
    expect(screen.queryByRole("region", { name: "Architecture map" })).not.toBeInTheDocument();
  });

  it("offers an explicit reopen on a revision conflict", async () => {
    const user = userEvent.setup();
    const { onReopen } = setup({ primary }, { [endpoint]: {
      status: 409, body: { error: { code: "checkpoint_changed", message: "The saved step changed." } },
    } });
    await user.click(await screen.findByRole("button", { name: "Reopen step 0" }));
    expect(onReopen).toHaveBeenCalledWith(0);
    expect(screen.queryByRole("button", { name: "Try again" })).not.toBeInTheDocument();
  });
});
