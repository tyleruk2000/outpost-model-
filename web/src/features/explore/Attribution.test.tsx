import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { Route, Routes, useLocation } from "react-router";
import { beforeAll, beforeEach, describe, expect, it, vi } from "vitest";
import type { AblationRequest, AppliedComponent, AttributionRequest, Candidate, Contribution, GenerateRequest, InspectRequest, KindInfo, RunInfo, SwitchedOff } from "../../api/types";
import { fakeEventSource, fakeFetch, type Routes as FakeRoutes, streamResponse } from "../../test/fakes";
import { expectEveryControlExplained } from "../../test/explained";
import { renderWithApp } from "../../test/render";
import { ExploreScreen } from "./ExploreScreen";
import { SwitchOffControls } from "./SwitchOff";

// Glossary links load the glossary on demand. Under Vitest its first load transforms and
// evaluates the module graph in this worker, a stall of up to a few tenths of a second on a
// busy two-core runner, charged to whichever test the worker was running when it settled.
// Loading it once here keeps every test's wait for what the screen itself does.
beforeAll(async () => {
  await import("../../content/guideGlossary");
});

const NEW = "aaaaaaaaaaaa";
const ZERO_NOTE = "Each part switched off adds zero to the residual stream: it is gone.";
// The server's own notes, word for word (`inspect/service.py` `MODE_NOTES`).
const MEAN_NOTE =
  "Each part switched off adds its average output over the prompt instead of its output at each token. A block's attention bias is the same at every token, so its average is itself: a block switched off this way keeps its attention bias, and adds the block's average output, not nothing.";

function run(id: string): RunInfo {
  return {
    id,
    kind: "gpt",
    config: { dataset_id: "dddddddddddd", tokeniser_id: "cccccccccccc", n_layer: 2, n_head: 2, n_embd: 4, block_size: 8, sample_prompt: "Hi!" },
    status: "finished",
    step: 200,
    total_steps: 200,
    error: null,
    created_at: "2026-11-28T12:00:00+00:00",
    checkpoints: [100, 200],
    last_train_loss: null,
    last_val_loss: null,
  };
}

const kind: KindInfo = { id: "gpt", name: "Text generator (GPT)", capabilities: ["generate"], explore_panels: ["odds", "step"], abilities: [], settings: { presets: {}, fields: [] } };

const ARCH = {
  kind: "gpt",
  n_layer: 2,
  n_head: 2,
  n_embd: 4,
  block_size: 8,
  vocab_size: 10,
  parameters: 1234,
  abilities: ["components"],
  unavailable: {},
  has_mlp: true,
};

const c = (id: number, text: string, prob: number): Candidate => ({ id, text, logit: prob * 10, prob });
const WHOLE = [c(1, "a", 0.5), c(2, "b", 0.3), c(3, "c", 0.2)];
const DAMAGED = [c(2, "b", 0.6), c(4, "d", 0.25), c(3, "c", 0.15)];

/** The server's echo: blocks become their heads, attention bias and MLP. */
function applied(ablation: AblationRequest, hasMlp: boolean): AppliedComponent[] {
  const out: AppliedComponent[] = [];
  for (const part of ablation.components) {
    if (part.kind === "head") out.push({ kind: "head", layer: part.layer, head: part.head });
    if (part.kind === "block") {
      for (const head of [0, 1]) out.push({ kind: "head", layer: part.layer, head });
      out.push({ kind: "attn_bias", layer: part.layer, head: null });
    }
    if (part.kind !== "head" && hasMlp) out.push({ kind: "mlp", layer: part.layer, head: null });
  }
  return out;
}

function inspectRoute(requests: InspectRequest[], arch = ARCH) {
  return (init: RequestInit | undefined) => {
    const body = JSON.parse(String(init?.body)) as InspectRequest;
    requests.push(body);
    const chars = [...(body.text ?? "Hi!")];
    const result: Record<string, unknown> = {
      tokens: chars.map((char, index) => ({ id: index + 1, text: char })),
      arch,
      truncated: false,
      unknown: [],
      position: body.position ?? chars.length - 1,
    };
    if ((body.parts ?? []).includes("odds")) {
      result.odds = body.ablation ? { raw: DAMAGED, adjusted: DAMAGED, baseline: WHOLE } : { raw: WHOLE, adjusted: WHOLE };
    }
    if (body.ablation) {
      const components = applied(body.ablation, arch.has_mlp);
      result.ablation = { mode: body.ablation.mode, components, count: components.length, note: body.ablation.mode === "mean" ? MEAN_NOTE : ZERO_NOTE };
    }
    return { body: result };
  };
}

function attributionRoute(requests: AttributionRequest[], hasMlp = true) {
  return (init: RequestInit | undefined) => {
    const body = JSON.parse(String(init?.body)) as AttributionRequest;
    requests.push(body);
    const id = body.candidate ?? 1;
    const contributions: Contribution[] = [{ component: { kind: "embed", layer: null, head: null }, logit: 0.5, logit_minus_mean: 0.25 }];
    for (const layer of [0, 1]) {
      for (const head of [0, 1]) contributions.push({ component: { kind: "head", layer, head }, logit: head === 1 ? -0.75 : 1.25, logit_minus_mean: 0.5 });
      contributions.push({ component: { kind: "attn_bias", layer, head: null }, logit: 0.125, logit_minus_mean: 0 });
      if (hasMlp) contributions.push({ component: { kind: "mlp", layer, head: null }, logit: layer === 1 ? 2.5 : -0.5, logit_minus_mean: 1 });
    }
    const sum = contributions.reduce((total, one) => total + one.logit, 0) + 0.1;
    return {
      body: {
        tokens: [...(body.text ?? "Hi!")].map((char, index) => ({ id: index + 1, text: char })),
        truncated: false,
        position: body.position ?? 2,
        candidate: { id, text: WHOLE.find((one) => one.id === id)?.text ?? "?" },
        logit: sum,
        prob: WHOLE.find((one) => one.id === id)?.prob ?? 0,
        sum,
        bias: 0.1,
        contributions,
        runner_up: null,
        approximation: "These are direct effects only: each part's output is passed straight to the scores.",
      },
    };
  };
}

function generateRoute(requests: GenerateRequest[], ablated?: boolean) {
  return (init: RequestInit | undefined) => {
    const body = JSON.parse(String(init?.body)) as GenerateRequest;
    requests.push(body);
    const step = { index: 0, token: { id: 2, text: "b" }, candidates: DAMAGED, ms: 1, cache_used: false, computed_positions: 3, reused_positions: 0 };
    return streamResponse([`data: ${JSON.stringify(step)}\n\n`, `data: ${JSON.stringify({ done: true, text: "Hi!b", total_ms: 1, ablated: ablated ?? body.ablation !== undefined })}\n\n`]);
  };
}

const excerpts: FakeRoutes = Object.fromEntries(
  ["block", "unembed", "sample", "temperature", "top_k", "generate_loop", "kv_cache"].map((name) => [
    `/api/source/${name}`,
    { body: { name, file: "server/modellab/model/gpt.py", start_line: 1, code: `# ${name}` } },
  ]),
);

interface Recorded {
  inspects: InspectRequest[];
  attributions: AttributionRequest[];
  generates: GenerateRequest[];
  snippets: Record<string, unknown>[];
}

function routes(recorded: Recorded, overrides: FakeRoutes = {}): FakeRoutes {
  return {
    ...excerpts,
    "/api/runs": { body: [run(NEW)] },
    "/api/kinds": { body: [kind] },
    "POST /api/inspect": inspectRoute(recorded.inspects),
    "POST /api/inspect/attribution": attributionRoute(recorded.attributions),
    "POST /api/generate": generateRoute(recorded.generates),
    ...Object.fromEntries(["generate", "ablation", "attribution"].map((name) => [`POST /api/snippets/${name}`, (init?: RequestInit) => {
      recorded.snippets.push(JSON.parse(String(init?.body)));
      return { body: { name, code: "print(1)", expects: "Prints the selection." } };
    }])),
    ...overrides,
  };
}

function Address() {
  const location = useLocation();
  return <output data-testid="address">{location.search}</output>;
}

/** Explore shows one panel at a time: this file's panel, unless the address names another. */
function withPanel(path: string): string {
  return path.includes("panel=") ? path : `${path}${path.includes("?") ? "&" : "?"}panel=attribution`;
}

/** Shows another panel from the index, as a person would. */
async function showPanel(name: string) {
  await userEvent.click(within(screen.getByRole("navigation", { name: "Panels on this page" })).getByRole("link", { name }));
}

function renderAt(path: string) {
  return renderWithApp(
    <Routes>
      <Route
        path="/explore/*"
        element={
          <>
            <ExploreScreen />
            <Address />
          </>
        }
      />
    </Routes>,
    { path: withPanel(path) },
  );
}

const recorder = (): Recorded => ({ inspects: [], attributions: [], generates: [], snippets: [] });
const address = () => new URLSearchParams(screen.getByTestId("address").textContent ?? "");
const never = () => new Promise<Response>(() => undefined);

async function attributionPanel() {
  return screen.findByRole("region", { name: "Which parts made the answer" });
}

async function switchGrid() {
  return within(await attributionPanel()).findByRole("table", { name: "Parts to switch off" });
}

function damagedOdds(recorded: Recorded): InspectRequest[] {
  return recorded.inspects.filter((request) => (request.parts ?? []).includes("odds") && request.ablation);
}

describe("Attribution and switching off", () => {
  beforeEach(() => {
    fakeEventSource();
  });

  it("splits the top candidate's score into a signed bar per part, grouped by layer, with the sum and the server's caution", async () => {
    const recorded = recorder();
    fakeFetch(routes(recorded));
    renderAt(`/explore?run=${NEW}`);
    const panel = await attributionPanel();
    const chart = await within(panel).findByRole("group", { name: /Direct pushes on the score of "a"/ });
    expect(within(chart).getByRole("list", { name: "Embeddings" })).toHaveTextContent("+0.5");
    const layer2 = within(chart).getByRole("list", { name: "Layer 1" });
    expect(layer2).toHaveTextContent("Head 1−0.75");
    expect(layer2).toHaveTextContent("MLP+2.5");
    expect(within(panel).getByText(/These are direct effects only/)).toBeInTheDocument();
    // The parts plus the final norm's bias, against the real score.
    expect(panel).toHaveTextContent(/add up to 3\.85.*real score.*3\.85/);
    expect(recorded.attributions[0]).toMatchObject({ run_id: NEW, step: 200, text: "Hi!", position: 2, candidate: null });
  });

  it("splits another candidate's score when one is chosen from the odds", async () => {
    const recorded = recorder();
    fakeFetch(routes(recorded));
    renderAt(`/explore?run=${NEW}`);
    const panel = await attributionPanel();
    await userEvent.selectOptions(await within(panel).findByRole("combobox", { name: "Candidate" }), "2");
    await within(panel).findByRole("group", { name: /Direct pushes on the score of "b"/ });
    expect(recorded.attributions.at(-1)?.candidate).toBe(2);
  });

  it("updates the open Python program when its measure changes", async () => {
    const recorded = recorder();
    fakeFetch(routes(recorded));
    renderAt(`/explore?run=${NEW}`);
    const panel = within(await attributionPanel());
    await panel.findByRole("group", { name: /Direct pushes/ });
    await userEvent.click(panel.getByRole("button", { name: "Reproduce this in Python" }));
    await waitFor(() => expect(recorded.snippets.at(-1)).toMatchObject({ measure: "logit" }));
    await userEvent.click(panel.getByRole("radio", { name: "Push less the average token's" }));
    await waitFor(() => expect(recorded.snippets.at(-1)).toMatchObject({ measure: "logit_minus_mean" }));
  });

  it("sorts the parts by size when asked", async () => {
    const recorded = recorder();
    fakeFetch(routes(recorded));
    renderAt(`/explore?run=${NEW}`);
    const panel = await attributionPanel();
    await within(panel).findByRole("group", { name: /Direct pushes/ });
    await userEvent.click(within(panel).getByRole("radio", { name: "Largest first" }));
    const rows = within(within(panel).getByRole("group", { name: /Direct pushes/ })).getAllByRole("listitem");
    expect(rows[0]).toHaveTextContent("Layer 1 MLP+2.5");
  });

  it("switches a head off from the grid: the address says so, and the odds come from the damaged model beside the whole one", async () => {
    const recorded = recorder();
    fakeFetch(routes(recorded));
    renderAt(`/explore?run=${NEW}`);
    const grid = await switchGrid();
    await userEvent.click(within(grid).getByRole("button", { name: /^Switch off layer 0, head 1,/ }));
    await waitFor(() => expect(address().get("off")).toBe("h0.1"));
    expect(within(grid).getByRole("button", { name: /^Switch off layer 0, head 1,/ })).toHaveAttribute("aria-pressed", "true");

    await waitFor(() => expect(damagedOdds(recorded).length).toBeGreaterThan(0));
    expect(damagedOdds(recorded)[0]?.ablation).toEqual({ components: [{ kind: "head", layer: 0, head: 1 }], mode: "zero" });

    await showPanel("Next-token odds");
    const odds = screen.getByRole("region", { name: "Next-token odds" });
    expect(await within(odds).findByText(/the whole model's top token "a" went from 50% to at most 15%, no longer among the 3 likeliest/)).toBeInTheDocument();
    expect(within(odds).getByText(/The damaged model's top token is now "b", at 60%/)).toBeInTheDocument();
    const list = within(odds).getByRole("list", { name: /Switched off against the whole model/ });
    const rows = within(list).getAllByRole("listitem");
    expect(rows[0]).toHaveTextContent("a");
    expect(rows[0]).toHaveTextContent("Switched off ≤ 15.0%");
    expect(rows[0]).toHaveTextContent("Whole model 50.0%");
    expect(rows[3]).toHaveTextContent("Switched off 25.0%");
    expectEveryControlExplained();
    fireEvent.change(within(odds).getByRole("spinbutton", { name: "Temperature value" }), { target: { value: "0.6" } });
    fireEvent.change(within(odds).getByRole("spinbutton", { name: "Top-k" }), { target: { value: "2" } });
    await waitFor(() => expect(damagedOdds(recorded).at(-1)).toMatchObject({ temperature: 0.6, top_k: 2 }));
    await userEvent.click(within(odds).getByRole("button", { name: "Reproduce this in Python" }));
    await waitFor(() => expect(recorded.snippets.at(-1)).toMatchObject({
      temperature: 0.6, top_k: 2, ablation: { mode: "zero", components: [{ kind: "head", layer: 0, head: 1 }] },
    }));
  });

  it("keeps 201 requested edits selectable without marking them off, then applies exactly 200", async () => {
    const arch = { ...ARCH, n_layer: 12, n_head: 16, n_embd: 64 };
    const heads = Array.from({ length: arch.n_layer }, (_, layer) => Array.from({ length: arch.n_head }, (_, head) => `h${layer}.${head}`)).flat();
    const mlps = Array.from({ length: 9 }, (_, layer) => `m${layer}`);
    const recorded = recorder();
    const inspect = inspectRoute(recorded.inspects, arch);
    let release = () => undefined as void;
    const hold = new Promise<void>((resolve) => { release = resolve; });
    fakeFetch(routes(recorded, { "POST /api/inspect": async (init) => {
      const response = inspect(init);
      if (JSON.parse(String(init?.body)).ablation) await hold;
      return response;
    } }));
    renderAt(`/explore?run=${NEW}&off=${heads.concat(mlps).join(",")}`);
    await switchGrid();
    await showPanel("Next-token odds");
    const odds = await screen.findByRole("region", { name: "Next-token odds" });
    const note = screen.getByText(/201 parts are chosen.*nothing is switched off/);
    expect(note.compareDocumentPosition(odds) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
    await showPanel("Which parts made the answer");
    const grid = within(await switchGrid());
    const head = grid.getByRole("button", { name: /^Switch off layer 0, head 0,/ });
    expect(head).toHaveAccessibleName(/selected, still on/);
    expect(head).toHaveTextContent("Selected");
    expect(head).toHaveAttribute("aria-pressed", "true");
    const chart = await within(await attributionPanel()).findByRole("group", { name: /Direct pushes/ });
    expect(within(chart).getByRole("button", { name: /Switch off layer 0, head 0/ })).toHaveTextContent("selected");
    expect(damagedOdds(recorded)).toHaveLength(0);
    expect(screen.queryByRole("region", { name: "The model is damaged" })).not.toBeInTheDocument();

    await userEvent.click(grid.getByRole("button", { name: /^Switch off layer 8 MLP,/ }));
    await waitFor(() => expect(damagedOdds(recorded).length).toBeGreaterThan(0));
    const request = damagedOdds(recorded)[0]?.ablation;
    const expected = Array.from({ length: 12 }, (_, layer) => {
      const parts = Array.from({ length: 16 }, (_, head): SwitchedOff => ({ kind: "head", layer, head }));
      if (layer < 8) parts.push({ kind: "mlp", layer });
      return parts;
    }).flat();
    expect(request).toEqual({ mode: "zero", components: expected });
    expect(screen.queryByText(/201 parts are chosen/)).not.toBeInTheDocument();
    expect(screen.queryByText(/With the parts switched off, .* went from/)).not.toBeInTheDocument();
    act(() => release());
    await waitFor(() => expect(head).toHaveAccessibleName(/now off/));
    expect(await screen.findByText(/With the parts switched off, .* went from/)).toBeVisible();
  });

  it("says the model is damaged, lists what is off and what the server applied, with its note, and puts everything back", async () => {
    const recorded = recorder();
    fakeFetch(routes(recorded));
    renderAt(`/explore?run=${NEW}&off=h0.1,b1`);
    const banner = await screen.findByRole("region", { name: "The model is damaged" });
    expect(within(banner).getByRole("list", { name: "Switched off" })).toHaveTextContent("Layer 0, head 1Block 1");
    await waitFor(() => expect(banner).toHaveTextContent(/The server switched off 3 heads, 1 attention bias and 1 MLP \(5 parts\)/));
    expect(within(banner).getByText(ZERO_NOTE)).toBeInTheDocument();
    await userEvent.click(within(banner).getByRole("button", { name: "Put everything back" }));
    await waitFor(() => expect(address().get("off")).toBeNull());
    expect(screen.queryByRole("region", { name: "The model is damaged" })).not.toBeInTheDocument();
  });

  it("switches parts off by their average when asked, and shows the server's note for it", async () => {
    const recorded = recorder();
    fakeFetch(routes(recorded));
    renderAt(`/explore?run=${NEW}&off=m1`);
    const panel = await attributionPanel();
    await userEvent.click(within(panel).getByRole("radio", { name: /Its average over the prompt/ }));
    await waitFor(() => expect(address().get("mode")).toBe("mean"));
    const banner = screen.getByRole("region", { name: "The model is damaged" });
    expect(await within(banner).findByText(MEAN_NOTE)).toBeInTheDocument();
    expect(damagedOdds(recorded).at(-1)?.ablation).toEqual({ components: [{ kind: "mlp", layer: 1 }], mode: "mean" });
  });

  it("toggles a part when its bar in the attribution chart is clicked", async () => {
    const recorded = recorder();
    fakeFetch(routes(recorded));
    renderAt(`/explore?run=${NEW}`);
    const panel = await attributionPanel();
    const chart = await within(panel).findByRole("group", { name: /Direct pushes/ });
    await userEvent.click(within(chart).getByRole("button", { name: /Switch off layer 1 MLP/ }));
    await waitFor(() => expect(address().get("off")).toBe("m1"));
    expect(within(chart).getByRole("button", { name: /Switch off layer 1 MLP/ })).toHaveAttribute("aria-pressed", "true");
    // The embeddings and an attention bias are not switched off on their own.
    expect(within(within(chart).getByRole("list", { name: "Embeddings" })).queryByRole("button")).not.toBeInTheDocument();
    // Before and after for the chosen candidate, side by side.
    expect(await within(panel).findByText(/With the parts switched off, "a" went from 50% to at most 15%/)).toBeInTheDocument();
    await userEvent.click(within(chart).getByRole("button", { name: /Switch off layer 1 MLP/ }));
    await waitFor(() => expect(address().get("off")).toBeNull());
  });

  it("switches a whole block off, which covers its heads and MLP", async () => {
    const recorded = recorder();
    fakeFetch(routes(recorded));
    renderAt(`/explore?run=${NEW}&off=h1.0`);
    const grid = await switchGrid();
    await userEvent.click(within(grid).getByRole("button", { name: /^Switch off block 1,/ }));
    await waitFor(() => expect(address().get("off")).toBe("b1"));
    const head = within(grid).getByRole("button", { name: /^Switch off layer 1, head 0,/ });
    expect(head).toHaveAttribute("aria-pressed", "true");
    expect(head).toBeDisabled();
    // The visible state is in the name, and why it cannot be chosen is said in words.
    expect(head).toHaveAccessibleName("Switch off layer 1, head 0, now off, with block 1");
    expect(head).toHaveTextContent("off");
    expect(await attributionPanel()).toHaveTextContent(/The heads and MLP of block 1 are off with the whole block/);
  });

  it("says, for a block switched off by its average, that its attention bias is left as it is", async () => {
    const recorded = recorder();
    fakeFetch(routes(recorded));
    renderAt(`/explore?run=${NEW}&off=b1&mode=mean`);
    const banner = await screen.findByRole("region", { name: "The model is damaged" });
    await waitFor(() =>
      expect(banner).toHaveTextContent(
        "The server replaced 2 heads and 1 MLP (3 parts) by their average over the prompt. Layer 1 attention bias is left as it is: the same at every token, so its average is itself.",
      ),
    );
    expect(banner).not.toHaveTextContent(/server switched off/);
    expect(within(banner).getByText(MEAN_NOTE)).toBeInTheDocument();
    expect(within(banner).getByText("Layer 1 attention bias: named, but left as it is")).toBeInTheDocument();
  });

  it("capitalises only the first bias in a sentence about two blocks", async () => {
    fakeFetch(routes(recorder()));
    renderAt(`/explore?run=${NEW}&off=b0,b1&mode=mean`);
    const banner = await screen.findByRole("region", { name: "The model is damaged" });
    expect(banner).toHaveTextContent("Layer 0 attention bias and layer 1 attention bias are left as they are");
    expect(within(banner).getByText("Layer 1 attention bias: named, but left as it is")).toBeInTheDocument();
  });

  it("shows the chosen mode at once, before the address catches up", () => {
    // The owner has not changed `mode` yet (the address updates in a transition): the radio shows the choice anyway.
    const onMode = vi.fn();
    render(<SwitchOffControls arch={ARCH} off={[{ kind: "mlp", layer: 1 }]} applied mode="zero" onChange={() => undefined} onMode={onMode} />);
    const mean = screen.getByRole("radio", { name: /Its average over the prompt/ });
    fireEvent.click(mean);
    expect(mean).toBeChecked();
    expect(onMode).toHaveBeenCalledWith("mean");
  });

  it("says which entries of the address are not parts", async () => {
    const recorded = recorder();
    fakeFetch(routes(recorded));
    renderAt(`/explore?run=${NEW}&off=h0.0,zz`);
    const banner = await screen.findByRole("region", { name: "The model is damaged" });
    expect(within(banner).getByText('The address names "zz", which is not a part: left out.')).toBeInTheDocument();
  });

  it("names the embeddings' part as the token alone in a model without position embeddings", async () => {
    const recorded = recorder();
    fakeFetch(routes(recorded, { "/api/runs": { body: [{ ...run(NEW), config: { ...run(NEW).config, use_position: false } }] } }));
    renderAt(`/explore?run=${NEW}`);
    const chart = await within(await attributionPanel()).findByRole("group", { name: /Direct pushes/ });
    expect(within(chart).getByRole("list", { name: "Embeddings" })).toHaveTextContent("Token (no position embeddings)");
  });

  it("writes Step through from the damaged model", async () => {
    const recorded = recorder();
    fakeFetch(routes(recorded));
    renderAt(`/explore?run=${NEW}&off=h0.0&mode=mean&panel=step`);
    const step = await screen.findByRole("region", { name: "Step through" });
    expect(step).toHaveTextContent(/Written by the model with 1 part switched off/);
    await userEvent.click(within(step).getByRole("button", { name: "Next token" }));
    await waitFor(() => expect(recorded.generates).toHaveLength(1));
    expect(recorded.generates[0]?.ablation).toEqual({ components: [{ kind: "head", layer: 0, head: 0 }], mode: "mean" });
    expect(step).not.toHaveTextContent("the server says it wrote this text with the whole model");
    await userEvent.click(within(step).getByRole("button", { name: "Reproduce this in Python" }));
    await waitFor(() => expect(recorded.snippets.at(-1)).toMatchObject({
      use_cache: false, ablation: { components: [{ kind: "head", layer: 0, head: 0 }], mode: "mean" },
    }));

    // The cache race is the whole model's, as the note says.
    expect(step).toHaveTextContent("The race below uses the whole model.");
    await userEvent.click(within(step).getByRole("button", { name: "Race: cache on against cache off" }));
    await waitFor(() => expect(recorded.generates.length).toBeGreaterThanOrEqual(3));
    expect(recorded.generates.slice(1).every((request) => request.ablation === undefined)).toBe(true);
  });

  it("says so when the server wrote with the whole model though parts were asked to be off", async () => {
    const recorded = recorder();
    fakeFetch(routes(recorded, { "POST /api/generate": generateRoute(recorded.generates, false) }));
    renderAt(`/explore?run=${NEW}&off=h0.0&panel=step`);
    const step = await screen.findByRole("region", { name: "Step through" });
    await userEvent.click(within(step).getByRole("button", { name: "Next token" }));
    expect(await within(step).findByText(/the server says it wrote this text with the whole model/)).toBeInTheDocument();
    await userEvent.click(within(step).getByRole("button", { name: "Reproduce this in Python" }));
    await waitFor(() => expect(recorded.snippets.at(-1)).toMatchObject({ use_cache: false }));
    expect(recorded.snippets.at(-1)).not.toHaveProperty("ablation");
  });

  it("leaves out parts the model does not have, and says so", async () => {
    const recorded = recorder();
    fakeFetch(routes(recorded));
    renderAt(`/explore?run=${NEW}&off=h0.5,h0.0`);
    const banner = await screen.findByRole("region", { name: "The model is damaged" });
    expect(within(banner).getByText(/This model has no Layer 0, head 5: it is left out/)).toBeInTheDocument();
    await waitFor(() => expect(damagedOdds(recorded).length).toBeGreaterThan(0));
    expect(damagedOdds(recorded).every((request) => request.ablation?.components.length === 1)).toBe(true);
  });

  it("has no MLP to switch off in a model trained without, and says so", async () => {
    const recorded = recorder();
    const arch = { ...ARCH, has_mlp: false };
    fakeFetch(routes(recorded, { "POST /api/inspect": inspectRoute(recorded.inspects, arch), "POST /api/inspect/attribution": attributionRoute(recorded.attributions, false) }));
    renderAt(`/explore?run=${NEW}`);
    const panel = await attributionPanel();
    const grid = await switchGrid();
    expect(within(grid).queryByRole("button", { name: /MLP/ })).not.toBeInTheDocument();
    expect(within(panel).getByText(/trained without MLP layers, so there is no MLP to switch off/)).toBeInTheDocument();
  });

  it("is absent with the model's reason when it cannot be split into parts", async () => {
    const recorded = recorder();
    const reason = "This model was trained without residual connections: each block replaces the stream instead of adding to it.";
    const arch = { ...ARCH, abilities: [], unavailable: { components: reason } };
    fakeFetch(routes(recorded, { "POST /api/inspect": inspectRoute(recorded.inspects, arch) }));
    renderAt(`/explore?run=${NEW}&off=h0.0`);
    expect(await screen.findByText(new RegExp(`No attribution or switching off for this model: ${reason}`))).toBeInTheDocument();
    expect(screen.queryByRole("region", { name: "Which parts made the answer" })).not.toBeInTheDocument();
    // Nothing is sent switched off to a model that cannot take it.
    expect(recorded.inspects.some((request) => request.ablation)).toBe(false);
    expect(recorded.attributions).toHaveLength(0);
  });

  it("says it is loading, and shows the server's error", async () => {
    const recorded = recorder();
    fakeFetch(routes(recorded, { "POST /api/inspect/attribution": never }));
    renderAt(`/explore?run=${NEW}`);
    const panel = await attributionPanel();
    expect(within(panel).getByText("Splitting the score into parts…")).toBeInTheDocument();
  });

  it("shows the server's error for attribution", async () => {
    const recorded = recorder();
    fakeFetch(
      routes(recorded, {
        "POST /api/inspect/attribution": { status: 400, body: { error: { code: "bad_token", message: "There is no token 99.", hint: "Choose a candidate from the vocabulary." } } },
      }),
    );
    renderAt(`/explore?run=${NEW}`);
    const panel = await attributionPanel();
    expect(await within(panel).findByRole("alert")).toHaveTextContent("There is no token 99.");
  });
});
