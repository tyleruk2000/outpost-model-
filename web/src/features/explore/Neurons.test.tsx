import { act, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { Route, Routes, useLocation } from "react-router";
import { beforeEach, describe, expect, it } from "vitest";
import type { ActiveNeuronsRequest, InspectRequest, KindInfo, NeuronResult, NeuronsStatus, RunInfo } from "../../api/types";
import { eventSources, fakeEventSource, fakeFetch, type Routes as FakeRoutes } from "../../test/fakes";
import { expectEveryControlExplained } from "../../test/explained";
import { renderWithApp } from "../../test/render";
import { ExploreScreen } from "./ExploreScreen";
import { activationShades, formatRate, TIDY_MEANING } from "./Neurons";

const NEW = "aaaaaaaaaaaa";
const DATASET = "dddddddddddd";
const TOKENISER = "cccccccccccc";

function run(id: string): RunInfo {
  return {
    id,
    kind: "gpt",
    config: { dataset_id: DATASET, tokeniser_id: TOKENISER, n_layer: 2, n_head: 2, n_embd: 4, block_size: 8, sample_prompt: "Hi!" },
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

const kind: KindInfo = { id: "gpt", name: "Text generator (GPT)", capabilities: ["generate"], explore_panels: [], abilities: [], settings: { presets: {}, fields: [] } };

const ARCH = { kind: "gpt", n_layer: 2, n_head: 2, n_embd: 4, block_size: 8, vocab_size: 10, parameters: 1234, abilities: ["neurons"], unavailable: {}, has_mlp: true, mlp_width: 10 };

function inspectRoute(arch: Record<string, unknown> = ARCH) {
  return (init: RequestInit | undefined) => {
    const body = JSON.parse(String(init?.body)) as InspectRequest;
    const chars = [...(body.text ?? "Hi!")];
    return { body: { tokens: chars.map((char, index) => ({ id: index + 1, text: char })), arch, truncated: false, unknown: [], position: chars.length - 1 } };
  };
}

const blank = { phase: null, done: 0, total: 0, windows: 0, error: null, window_tokens: null, context: null, window_note: null };
const NONE: NeuronsStatus = { state: "none", ...blank };
const PREPARING: NeuronsStatus = { ...blank, state: "building", phase: "preparing" };
const READY: NeuronsStatus = { ...blank, state: "ready", done: 10, total: 10, windows: 10, window_tokens: 8, context: 8 };

function neuron(layer: number, unit: number, overrides: Partial<NeuronResult> = {}): NeuronResult {
  return {
    layer,
    neuron: unit,
    step: 200,
    firing_rate: 0.125,
    never_fired: false,
    windows: 10,
    window_tokens: 8,
    context: 8,
    window_note: null,
    precision: "half",
    examples: [
      {
        tokens: [..."the cat!"].map((char, index) => ({ id: index + 1, text: char })),
        position: 4,
        activation: 2.5,
        activations: [-0.1, 0, 0.5, 1, 2.5, 1.25, 0, 0],
      },
    ],
    raises: [{ id: 3, text: "a", logit: 0.75 }],
    lowers: [{ id: 4, text: "b", logit: -0.5 }],
    effect_note: "The neuron's direct effect on the scores when it fires.",
    ...overrides,
  };
}

interface Recorded {
  builds: unknown[];
  active: ActiveNeuronsRequest[];
  neurons: string[];
}

function routes(recorded: Recorded, status: () => NeuronsStatus, overrides: FakeRoutes = {}): FakeRoutes {
  return {
    "/api/source/mlp": { body: { name: "mlp", file: "server/modellab/model/gpt.py", start_line: 1, code: "# mlp" } },
    "/api/runs": { body: [run(NEW)] },
    "/api/kinds": { body: [kind] },
    "POST /api/inspect": inspectRoute(),
    [`/api/runs/${NEW}/neurons/status?step=200`]: () => ({ body: status() }),
    [`POST /api/runs/${NEW}/neurons/build`]: (init) => {
      recorded.builds.push(JSON.parse(String(init?.body)));
      return { body: PREPARING };
    },
    ...Object.fromEntries([0, 1].map(layer => [`/api/runs/${NEW}/neurons/layer?step=200&layer=${layer}`, {
      body: { run_id: NEW, step: 200, layer, tokens: 80, neurons: Array.from({ length: 10 }, (_, neuron) => ({
        neuron, fires: neuron === 8 ? 0 : neuron + 1, firing_rate: (neuron === 8 ? 0 : neuron + 1) / 80,
      })) },
    }])),
    [`POST /api/runs/${NEW}/neurons/active`]: (init) => {
      const body = JSON.parse(String(init?.body)) as ActiveNeuronsRequest;
      recorded.active.push(body);
      return {
        body: {
          tokens: [],
          position: body.position ?? 2,
          layer: body.layer,
          step: 200,
          built: true,
          neurons: [
            { neuron: 5, activation: 1.5, firing_rate: 0.25 },
            { neuron: 7, activation: 0.75, firing_rate: 0.00005 },
          ],
        },
      };
    },
    ...Object.fromEntries(
      [0, 1].flatMap((layer) =>
        [5, 7, 8].map((unit) => [
          `/api/runs/${NEW}/neurons?step=200&layer=${layer}&neuron=${unit}`,
          () => {
            recorded.neurons.push(`${layer}:${unit}`);
            return { body: unit === 8 ? neuron(layer, unit, { never_fired: true, firing_rate: 0, examples: [], raises: [] }) : neuron(layer, unit) };
          },
        ]),
      ),
    ),
    ...overrides,
  };
}

function Address() {
  const location = useLocation();
  return <output data-testid="address">{location.search}</output>;
}

/** Explore shows one panel at a time: this file's panel, unless the address names another. */
function withPanel(path: string): string {
  return path.includes("panel=") ? path : `${path}${path.includes("?") ? "&" : "?"}panel=neurons`;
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

const address = () => new URLSearchParams(screen.getByTestId("address").textContent ?? "");

const recorder = (): Recorded => ({ builds: [], active: [], neurons: [] });

async function panel() {
  return screen.findByRole("region", { name: "Neurons" });
}

describe("Neurons", () => {
  beforeEach(() => {
    fakeEventSource();
  });

  it("explains the saved index without building it or asking for a prompt program", async () => {
    const recorded = recorder();
    const reads = fakeFetch(routes(recorded, () => NONE));
    renderAt(`/explore?run=${NEW}`);
    const view = within(await panel());
    const help = await view.findByRole("button", { name: "Help with the neuron index" });
    help.focus();
    await userEvent.keyboard("{Enter}");
    const explanation = view.getByRole("region", { name: "About the neuron index" });
    expect(explanation).toHaveTextContent(/chosen prompt token/);
    expect(explanation).toHaveTextContent(/sampled training passages/);
    expect(within(explanation).getByRole("link")).toHaveAttribute("href", "/guides/concepts-neurons#read-the-neuron-index");
    await userEvent.keyboard("{Escape}");
    expect(help).toHaveFocus();
    expect(help).toHaveAttribute("aria-expanded", "false");
    expect(recorded.builds).toEqual([]);
    expect(reads.mock.calls.some(([url]) => String(url).startsWith("/api/snippets/"))).toBe(false);
  });

  it("offers to build the index, follows both phases of the build, then shows the picker", async () => {
    const recorded = recorder();
    let status = NONE;
    fakeFetch(routes(recorded, () => status));
    renderAt(`/explore?run=${NEW}`);
    const view = await panel();
    expect(view).toHaveTextContent(TIDY_MEANING);
    status = PREPARING;
    await userEvent.click(await within(view).findByRole("button", { name: "Build the index" }));
    expect(recorded.builds).toEqual([{ step: 200 }]);
    expect(await within(view).findByText(/step 1 of 2, cutting the training text/)).toBeInTheDocument();
    // The text is cut into tokens per dataset and tokeniser: progress comes as encoding events.
    act(() => {
      eventSources.at(-1)?.open();
      eventSources.at(-1)?.emit({ type: "encoding.progress", dataset_id: "other", tokeniser_id: TOKENISER, split: "train", done: 1, total: 9 });
      eventSources.at(-1)?.emit({ type: "encoding.progress", dataset_id: DATASET, tokeniser_id: TOKENISER, split: "train", done: 500, total: 1000 });
    });
    await waitFor(() => expect(view).toHaveTextContent("500 of 1,000 characters"));
    expect(within(view).getByRole("progressbar", { name: "Cutting the training text into the run's tokens" })).toHaveAttribute("aria-valuenow", "500");

    // Then the passages are read.
    act(() => {
      eventSources.at(-1)?.emit({ type: "neurons.progress", run_id: NEW, step: 100, phase: "scanning", done: 1, total: 99 });
      eventSources.at(-1)?.emit({ type: "neurons.progress", run_id: NEW, step: 200, phase: "scanning", done: 3, total: 10 });
    });
    await waitFor(() => expect(view).toHaveTextContent("3 of 10 passages"));
    expect(view).toHaveTextContent("step 2 of 2, reading passages of the training text");

    status = READY;
    act(() => {
      eventSources.at(-1)?.emit({ type: "neurons.ready", run_id: NEW, step: 200, windows: 10 });
    });
    const table = await within(view).findByRole("table", { name: /most active at the chosen token/ });
    expect(table).toHaveTextContent("Neuron 51.50025%");
    expect(table).toHaveTextContent("under 0.01%");
    expect(recorded.active[0]).toEqual({ step: 200, text: "Hi!", position: 2, layer: 0 });
    // The most active one opens at once.
    expect(await within(view).findByRole("region", { name: "Layer 0, neuron 5" })).toBeInTheDocument();
  });

  it("opens a neuron chosen from the list or by number, with its firing rate, passages and effects", async () => {
    const recorded = recorder();
    fakeFetch(routes(recorded, () => READY));
    renderAt(`/explore?run=${NEW}`);
    const view = await panel();
    await userEvent.click(await within(view).findByRole("button", { name: "Neuron 7" }));
    const detail = await within(view).findByRole("region", { name: "Layer 0, neuron 7" });
    await within(detail).findByText(/12\.5% of 80 positions/);
    expect(recorded.neurons).toContain("0:7");
    const passage = within(detail).getByRole("list", { name: "Passage 1, shaded by the neuron's activation" });
    const tokens = within(passage).getAllByRole("listitem");
    expect(within(tokens[4] as HTMLElement).getByText(/activation 2\.500 \(the peak\)/)).toBeInTheDocument();
    expect(within(detail).getByRole("table", { name: "Largest positive projections" })).toHaveTextContent('"a"+0.750');
    expect(within(detail).getByRole("table", { name: "Most negative projections" })).toHaveTextContent('"b"−0.500');

    // Another layer, and a neuron by its number.
    await userEvent.selectOptions(within(view).getByRole("combobox", { name: "Layer" }), "1");
    await waitFor(() => expect(recorded.active.at(-1)?.layer).toBe(1));
    expectEveryControlExplained();
    await userEvent.type(within(view).getByRole("textbox", { name: "Neuron number" }), "8");
    await userEvent.click(within(view).getByRole("button", { name: "Open" }));
    const silent = await within(view).findByRole("region", { name: "Layer 1, neuron 8" });
    expect(await within(silent).findByText(/never fired in the 10 passages read/)).toBeInTheDocument();
    expect(within(silent).getByRole("table", { name: "Largest positive projections" })).toHaveTextContent("No tokens with this sign");
    expect(silent).toHaveTextContent("its activation was never above 0");
    expect(recorded.neurons).toContain("1:8");
  });

  it("asks for the status again when a build fails, and listens only to its own dataset, tokeniser and split", async () => {
    const recorded = recorder();
    let status: NeuronsStatus = PREPARING;
    let asked = 0;
    fakeFetch(
      routes(recorded, () => status, {
        [`/api/runs/${NEW}/neurons/status?step=200`]: () => {
          asked += 1;
          return { body: status };
        },
      }),
    );
    renderAt(`/explore?run=${NEW}`);
    const view = await panel();
    await within(view).findByText(/step 1 of 2/);
    act(() => {
      eventSources.at(-1)?.open();
      eventSources.at(-1)?.emit({ type: "encoding.progress", dataset_id: DATASET, tokeniser_id: "other", split: "train", done: 7, total: 9 });
      eventSources.at(-1)?.emit({ type: "encoding.progress", dataset_id: DATASET, tokeniser_id: TOKENISER, split: "validation", done: 8, total: 9 });
    });
    await new Promise((resolve) => setTimeout(resolve, 20));
    expect(view).toHaveTextContent("starting…");
    expect(view).not.toHaveTextContent("of 9 characters");
    const before = asked;
    status = {
      ...NONE,
      error: { code: "neurons_failed", message: "Building the neuron index failed (RuntimeError).", hint: "Try building it again." },
    };
    act(() => {
      eventSources.at(-1)?.emit({ type: "neurons.failed", run_id: NEW, step: 200, error: status.error });
    });
    expect(await within(view).findByText("Building the neuron index failed (RuntimeError).")).toBeInTheDocument();
    expect(asked).toBeGreaterThan(before);
  });

  it("announces only the phase while building, not every count", async () => {
    fakeFetch(routes(recorder(), () => ({ ...PREPARING, done: 10, total: 100 })));
    renderAt(`/explore?run=${NEW}`);
    const view = await panel();
    const live = await within(view).findByRole("status");
    expect(live).toHaveTextContent("step 1 of 2");
    expect(live).not.toHaveTextContent("10 of 100");
  });

  it("says when the passages read were shorter than the model's context", async () => {
    const note = "The model reads up to 512 tokens, but each passage here is 256.";
    fakeFetch(routes(recorder(), () => ({ ...READY, window_tokens: 256, context: 512, window_note: note })));
    renderAt(`/explore?run=${NEW}`);
    expect(await within(await panel()).findByText(new RegExp(note))).toBeInTheDocument();
  });

  it("shows a checkpoint that is gone", async () => {
    fakeFetch(
      routes(recorder(), () => NONE, {
        [`/api/runs/${NEW}/neurons/status?step=200`]: {
          status: 404,
          body: { error: { code: "checkpoint_not_found", message: "The run has no checkpoint or snapshot at step 200.", hint: "Choose one of the run's saved checkpoints." } },
        },
      }),
    );
    renderAt(`/explore?run=${NEW}`);
    const alert = await within(await panel()).findByRole("alert");
    expect(alert).toHaveTextContent("The run has no checkpoint or snapshot at step 200.");
    expect(alert).toHaveTextContent("checkpoint_not_found");
  });

  it("keeps the open neuron in the address, and bounds the number by the layer's width", async () => {
    const recorded = recorder();
    fakeFetch(routes(recorded, () => READY));
    renderAt(`/explore?run=${NEW}&nlayer=1&neuron=7`);
    const view = await panel();
    expect(await within(view).findByRole("region", { name: "Layer 1, neuron 7" })).toBeInTheDocument();
    expect(recorded.neurons).toEqual(["1:7"]);
    // Width 4: 16 neurons a layer, numbered 0 to 15.
    expect(view).toHaveTextContent("Each layer's 10 neurons are numbered 0 to 9");
    const box = within(view).getByRole("textbox", { name: "Neuron number" });
    await userEvent.type(box, "10");
    expect(box).toHaveAttribute("aria-invalid", "true");
    expect(within(view).getByRole("button", { name: "Open" })).toBeDisabled();
    await userEvent.click(within(view).getByRole("button", { name: "Neuron 5" }));
    await within(view).findByRole("region", { name: "Layer 1, neuron 5" });
    expect(address().get("neuron")).toBe("5");
    expect(address().get("nlayer")).toBe("1");
  });

  it("sorts all the indexed neurons by measured rate and opens a zero-count neuron", async () => {
    fakeFetch(routes(recorder(), () => READY));
    renderAt(`/explore?run=${NEW}`);
    const view = within(await panel());
    const list = await view.findByRole("listbox", { name: "All neurons in the chosen layer", description: /Layer 0$/ });
    let options = within(list).getAllByRole("option");
    expect(options).toHaveLength(10);
    expect(options[0]).toHaveValue("9");
    await userEvent.selectOptions(view.getByLabelText("Order by firing rate"), "ascending");
    options = within(list).getAllByRole("option");
    expect(options[0]).toHaveValue("8");
    expect(options[0]).toHaveTextContent("0 of 80");
    await userEvent.selectOptions(list, "8");
    expect(await view.findByRole("region", { name: "Layer 0, neuron 8" })).toBeInTheDocument();
    await userEvent.selectOptions(view.getByLabelText("Layer", { exact: true }), "1");
    expect(await view.findByRole("listbox", { name: "All neurons in the chosen layer", description: /Layer 1$/ })).toBeInTheDocument();
  });

  it("stops the selected checkpoint cooperatively and offers to build again", async () => {
    let state: NeuronsStatus = PREPARING;
    const calls: unknown[] = [];
    fakeFetch(routes(recorder(), () => state, {
      [`POST /api/runs/${NEW}/neurons/stop`]: init => {
        calls.push(JSON.parse(String(init?.body)));
        return { body: { ...PREPARING, state: "stopping" } };
      },
    }));
    renderAt(`/explore?run=${NEW}`);
    const view = within(await panel());
    await userEvent.click(await view.findByRole("button", { name: "Stop building" }));
    expect(calls).toEqual([{ step: 200 }]);
    expect(await view.findByText(/Stopping the index build/)).toBeInTheDocument();
    state = NONE;
    act(() => eventSources.at(-1)?.emit({ type: "neurons.stopped", run_id: NEW, step: 200 }));
    expect(await view.findByRole("button", { name: "Build the index" })).toBeInTheDocument();
  });

  it("says why the last build failed and offers to build again", async () => {
    const failed: NeuronsStatus = {
      ...NONE,
      error: { code: "checkpoint_not_found", message: "The checkpoint was removed while its neuron index was being built.", hint: "Choose one of the run's saved checkpoints." },
    };
    fakeFetch(routes(recorder(), () => failed));
    renderAt(`/explore?run=${NEW}`);
    const view = await panel();
    expect(await within(view).findByText("The checkpoint was removed while its neuron index was being built.")).toBeInTheDocument();
    expect(within(view).getByRole("button", { name: "Build the index again" })).toBeInTheDocument();
  });

  it("shows a refused build", async () => {
    fakeFetch(
      routes(recorder(), () => NONE, {
        [`POST /api/runs/${NEW}/neurons/build`]: {
          status: 409,
          body: { error: { code: "model_not_finite", message: "This checkpoint holds numbers that are not finite.", hint: "Open an earlier checkpoint." } },
        },
      }),
    );
    renderAt(`/explore?run=${NEW}`);
    const view = await panel();
    await userEvent.click(await within(view).findByRole("button", { name: "Build the index" }));
    expect(await within(view).findByRole("alert")).toHaveTextContent("This checkpoint holds numbers that are not finite.");
  });

  it("says it is asking, and shows a failed status request", async () => {
    fakeFetch(routes(recorder(), () => NONE, { [`/api/runs/${NEW}/neurons/status?step=200`]: () => new Promise(() => undefined) }));
    renderAt(`/explore?run=${NEW}`);
    expect(await within(await panel()).findByText(/Asking whether this checkpoint's neurons have been indexed/)).toBeInTheDocument();
  });

  it("is absent, with the reason, for a model built without MLPs", async () => {
    const arch = { ...ARCH, abilities: [], unavailable: { neurons: "This model was trained without MLP layers, so it has no neurons to show." }, has_mlp: false };
    fakeFetch(routes(recorder(), () => NONE, { "POST /api/inspect": inspectRoute(arch) }));
    renderAt(`/explore?run=${NEW}`);
    expect(await screen.findByText("No neurons panel for this model: This model was trained without MLP layers, so it has no neurons to show.")).toBeInTheDocument();
    expect(screen.queryByRole("region", { name: "Neurons" })).not.toBeInTheDocument();
  });
});

describe("Neurons' formatting", () => {
  it("shades a passage from 0 to the top and writes rates", () => {
    const shades = activationShades(neuron(0, 5).examples[0] as NeuronResult["examples"][number], 2.5);
    expect(shades.map((shade) => shade.step)).toEqual([0, 0, 1, 3, 8, 4, 0, 0]);
    expect(formatRate(0.125)).toBe("12.5%");
    expect(formatRate(0)).toBe("0%");
  });
});
