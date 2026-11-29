import { act, fireEvent, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { Route, Routes } from "react-router";
import { beforeEach, describe, expect, it } from "vitest";
import type { KindInfo, OneStepRequest, OneStepResult, RunInfo } from "../../api/types";
import { eventSources, fakeEventSource, fakeFetch, type Route as FakeRoute, type Routes as FakeRoutes } from "../../test/fakes";
import { renderWithApp } from "../../test/render";
import { CheckpointList } from "./CheckpointList";
import { rounded, written } from "./oneStep";
import { fromCheckpoint, run, threeSteps } from "./oneStepFixtures";
import { RunsScreen } from "./RunsScreen";

const RUN = run.id;
const POST = `POST /api/runs/${RUN}/one-step`;

const gpt = { id: "gpt", name: "Text generator (GPT)", capabilities: ["generate"], explore_panels: [], abilities: ["walkthrough", "one_step"], settings: { presets: {}, fields: [] } } as KindInfo;

// The excerpts each stage marks a line of: short, but with the lines the stages look for.
const code: Record<string, string> = {
  get_batch: "def get_batch(ids, batch_size, block_size, generator):\n    inputs = torch.stack(...)\n    targets = torch.stack(...)",
  loss: "flat_logits = logits.view(B * T, V)\nloss = F.cross_entropy(flat_logits, flat_targets)",
  training_step: "def compute_gradients(model, optimiser, inputs, targets):\n    loss.backward()\n    optimiser.step()",
  optimiser: 'groups = [\n    {"params": decayed, "weight_decay": weight_decay},\n    {"params": not_decayed, "weight_decay": 0.0},\n]',
  lr_schedule: "if step < warmup_steps:\n    return base_lr * step / warmup_steps\nreturn final_lr + (base_lr - final_lr) * shape",
  evaluate: "model.eval()\nwith torch.no_grad():",
};
const excerpts: FakeRoutes = Object.fromEntries(
  Object.entries(code).map(([name, text]) => [`/api/source/${name}`, { body: { name, file: "server/modellab/training/loop.py", start_line: 100, code: text } }]),
);

/** Answers each one-step request with `answer(request)`, remembering the requests. */
function routes(answer: (request: OneStepRequest) => FakeRoute | Promise<FakeRoute>, overrides: FakeRoutes = {}) {
  const requests: OneStepRequest[] = [];
  const all: FakeRoutes = {
    ...excerpts,
    "/api/kinds": { body: [gpt] },
    [`/api/runs/${RUN}`]: { body: run },
    [POST]: async (init) => {
      const request = JSON.parse(String(init?.body)) as OneStepRequest;
      requests.push(request);
      return answer(request);
    },
    ...overrides,
  };
  return { all, requests };
}

/** The real three-step answer cut to its first `steps` steps, as the server reports a shorter run of the same steps. */
function stepsOf(steps: number): OneStepResult {
  return { ...threeSteps, steps, step: 100 + steps, history: threeSteps.history.slice(0, steps), after: threeSteps.history[steps - 1] ?? threeSteps.after };
}

function renderAt(path: string) {
  return renderWithApp(
    <Routes>
      <Route path="/runs/*" element={<RunsScreen />} />
    </Routes>,
    { path },
  );
}

beforeEach(() => fakeEventSource());

describe("One step", () => {
  it("asks for the step, seed, steps and weight the address names", async () => {
    const { all, requests } = routes(() => ({ body: fromCheckpoint }));
    fakeFetch(all);
    renderAt(`/runs/${RUN}/one-step?step=200&seed=1&weight=blocks.0.attn.qkv.weight&index=3,7`);
    expect(await screen.findByText(/Step/, { selector: ".one-step__summary" })).toBeInTheDocument();
    expect(requests[0]).toEqual({ step: 200, seed: 1, steps: 1, weight: { parameter: "blocks.0.attn.qkv.weight", index: [3, 7] } });
  });

  it("starts from fresh weights on the run's own batch, with the largest gradient, when the address names nothing", async () => {
    const { all, requests } = routes(() => ({ body: fromCheckpoint }));
    fakeFetch(all);
    renderAt(`/runs/${RUN}/one-step`);
    await screen.findByText(/Step/, { selector: ".one-step__summary" });
    expect(requests[0]).toEqual({ step: null, seed: null, steps: 1, weight: "largest" });
  });

  it("takes one more step on Step again, and the history gains a point", async () => {
    const { all, requests } = routes((request) => ({ body: stepsOf(request.steps) }));
    fakeFetch(all);
    renderAt(`/runs/${RUN}/one-step?step=100&seed=7`);
    const history = await screen.findByRole("region", { name: "Each step's loss before and after its update" });
    expect(within(history).getAllByRole("row")).toHaveLength(2); // the header and one step
    await userEvent.click(screen.getAllByRole("button", { name: "Step again" })[0] as HTMLElement);
    await waitFor(() => expect(within(history).getAllByRole("row")).toHaveLength(3));
    expect(requests.at(-1)).toEqual({ step: 100, seed: 7, steps: 2, weight: "largest" });
    expect(within(history).getByRole("rowheader", { name: "102" })).toBeInTheDocument();
    expect(screen.getByText(/the last of 2 taken here/)).toBeInTheDocument();
  });

  it("asks again for a weight chosen by name and index", async () => {
    const { all, requests } = routes(() => ({ body: fromCheckpoint }));
    fakeFetch(all);
    renderAt(`/runs/${RUN}/one-step?step=200&seed=1`);
    await userEvent.click(await screen.findByRole("radio", { name: "A weight of my choosing" }));
    await userEvent.selectOptions(screen.getByRole("combobox", { name: "Parameter" }), "ln_f.weight (64)");
    const index = screen.getByRole("spinbutton", { name: "Index, 0 to 63" });
    await userEvent.clear(index);
    await userEvent.type(index, "5");
    await userEvent.click(screen.getByRole("button", { name: "Show this weight" }));
    await waitFor(() => expect(requests.at(-1)).toEqual({ step: 200, seed: 1, steps: 1, weight: { parameter: "ln_f.weight", index: [5] } }));
  });

  it("writes out the reported update with every number labelled, ending at the model's own new value", async () => {
    const { all } = routes(() => ({ body: fromCheckpoint }));
    fakeFetch(all);
    renderAt(`/runs/${RUN}/one-step?step=200&seed=1`);
    const lines = await screen.findByRole("list", { name: /The update of tok_emb\.weight\[2, 7\], line by line/ });
    const { update } = fromCheckpoint;
    const first = within(lines).getByRole("listitem", { name: "First moment, m" });
    expect(first).toHaveTextContent(`${written(update.m_before)}m before`);
    expect(first).toHaveTextContent(`${written(rounded(update.beta1))}β1`);
    const last = within(lines).getByRole("listitem", { name: "New value" });
    expect(last).toHaveTextContent(`= ${written(update.new_value)}`);
    expect(within(lines).getByRole("listitem", { name: "Learning rate, decaying" })).toHaveTextContent(`= ${written(update.lr)}`);
    expect(screen.getByText(/The sums above give the same, to the 6 figures shown/)).toBeInTheDocument();
  });

  it("shows the gradients from the output back, the total against the limit, and whether it clipped", async () => {
    const { all } = routes(() => ({ body: fromCheckpoint }));
    fakeFetch(all);
    renderAt(`/runs/${RUN}/one-step?step=200&seed=1`);
    const bars = await screen.findByRole("list", { name: /Gradient norm of each parameter tensor/ });
    const names = within(bars)
      .getAllByRole("listitem")
      .map((item) => item.querySelector("code")?.textContent);
    expect(names[0]).toBe("tok_emb.weight");
    expect(names.at(-1)).toBe("pos_emb.weight");
    expect(screen.getByText(/Clipped this step\./)).toBeInTheDocument();
    // The stage's line of code is marked.
    const backward = screen.getByRole("region", { name: "3. Backward: the gradients" });
    expect(await within(backward).findByText(/line 101 marked/)).toBeInTheDocument();
  });

  it("shades each target by its loss and reads one out when chosen", async () => {
    const { all } = routes(() => ({ body: fromCheckpoint }));
    fakeFetch(all);
    renderAt(`/runs/${RUN}/one-step?step=200&seed=1`);
    const strip = await screen.findByRole("listbox", { name: "Window 1, targets shaded by their loss" });
    const loss = fromCheckpoint.forward.per_position[0]?.[3] ?? 0;
    await userEvent.click(within(strip).getAllByRole("option")[3] as HTMLElement);
    expect(screen.getByText(/Window 1, position 4/)).toHaveTextContent(loss.toFixed(3));
  });

  it("moves between stages with Next and the arrow keys, but not from inside a control", async () => {
    const { all } = routes(() => ({ body: fromCheckpoint }));
    fakeFetch(all);
    renderAt(`/runs/${RUN}/one-step?step=200&seed=1`);
    const nav = await screen.findByRole("navigation", { name: "Stages of the step" });
    expect(within(nav).getByRole("link", { name: "1. The batch" })).toHaveAttribute("aria-current", "step");
    await userEvent.click(within(nav).getByRole("button", { name: "Next stage" }));
    expect(within(nav).getByRole("link", { name: "2. Forward: the loss" })).toHaveAttribute("aria-current", "step");
    expect(screen.getByRole("heading", { name: "2. Forward: the loss" })).toHaveFocus();
    await userEvent.keyboard("{ArrowRight}");
    expect(within(nav).getByRole("link", { name: "3. Backward: the gradients" })).toHaveAttribute("aria-current", "step");
    fireEvent.keyDown(screen.getByRole("combobox", { name: "Start from" }), { key: "ArrowRight" });
    expect(within(nav).getByRole("link", { name: "3. Backward: the gradients" })).toHaveAttribute("aria-current", "step");
  });

  it("explains that a snapshot cannot be stepped from, and asks nothing", async () => {
    const { all, requests } = routes(() => ({ body: fromCheckpoint }));
    fakeFetch(all);
    renderAt(`/runs/${RUN}/one-step?step=50`);
    expect(await screen.findByRole("heading", { name: "Step 50 is a snapshot" })).toBeInTheDocument();
    expect(screen.getByText(/only a full checkpoint keeps/)).toBeInTheDocument();
    expect(screen.getAllByRole("link", { name: "From the checkpoint at step 200" })[0]).toHaveAttribute("href", `/runs/${RUN}/one-step?step=200`);
    expect(requests).toHaveLength(0);
  });

  it("says when the run's kind cannot show it, and asks nothing", async () => {
    const other = { ...gpt, id: "bigram", name: "Bigram counts", abilities: [] };
    const { all, requests } = routes(() => ({ body: fromCheckpoint }), { "/api/kinds": { body: [other] }, [`/api/runs/${RUN}`]: { body: { ...run, kind: "bigram" } } });
    fakeFetch(all);
    renderAt(`/runs/${RUN}/one-step?step=200`);
    expect(await screen.findByText(/A Bigram counts model cannot show one training step in slow motion/)).toBeInTheDocument();
    expect(requests).toHaveLength(0);
  });

  it("waits with the encoding's progress while the server first encodes the training text", async () => {
    const { all } = routes(() => new Promise(() => {}));
    fakeFetch(all);
    renderAt(`/runs/${RUN}/one-step?step=200`);
    expect(await screen.findByText("Taking the step…")).toBeInTheDocument();
    const source = eventSources[0];
    act(() => {
      source?.open();
      source?.emit({ type: "encoding.progress", dataset_id: run.config.dataset_id, tokeniser_id: run.config.tokeniser_id, split: "train", done: 4000, total: 17802 });
    });
    expect(await screen.findByText(/Cutting the training text into this tokeniser's ids first/)).toHaveTextContent("4,000 of 17,802 characters");
    expect(screen.getByRole("progressbar", { name: "Encoding the training text" })).toHaveAttribute("value", "4000");
  });

  it("shows the server's refusal, with a way back to one step when it is too many at once", async () => {
    const refusal = { code: "too_many_steps", message: "Taking 8 steps of a model with 3,000,000 parameters in one go would take too long.", hint: "Step up one at a time." };
    const { all, requests } = routes((request) => (request.steps > 1 ? { status: 400, body: { error: refusal } } : { body: fromCheckpoint }));
    fakeFetch(all);
    renderAt(`/runs/${RUN}/one-step?step=200&seed=1&steps=8`);
    expect(await screen.findByRole("alert")).toHaveTextContent("would take too long");
    await userEvent.click(screen.getByRole("button", { name: "Start again with one step" }));
    await waitFor(() => expect(requests.at(-1)?.steps).toBe(1));
    expect(await screen.findByText(/Step/, { selector: ".one-step__summary" })).toBeInTheDocument();
  });

  it("says plainly when the run is gone", async () => {
    const gone = { error: { code: "run_not_found", message: "There is no run 2e74891d5f3e.", hint: "Choose one of the runs listed." } };
    const { all } = routes(() => ({ body: fromCheckpoint }), { [`/api/runs/${RUN}`]: { status: 404, body: gone } });
    fakeFetch(all);
    renderAt(`/runs/${RUN}/one-step?step=200`);
    expect(await screen.findByRole("alert")).toHaveTextContent("There is no run");
    expect(screen.getByRole("link", { name: "Back to every run" })).toHaveAttribute("href", "/runs");
  });

  it("says when the run is training, and that the step does not touch it", async () => {
    const training: RunInfo = { ...run, status: "running" };
    const { all } = routes(() => ({ body: fromCheckpoint }), { [`/api/runs/${RUN}`]: { body: training } });
    fakeFetch(all);
    renderAt(`/runs/${RUN}/one-step?step=200`);
    expect(await screen.findByText(/This run is training\. One step reads the checkpoints/)).toBeInTheDocument();
  });
});

describe("Checkpoint list", () => {
  it("links each full checkpoint, and fresh weights, to one step when the kind offers it", () => {
    renderWithApp(<CheckpointList runId={RUN} checkpoints={[100, 200]} evals={[]} interval={100} oneStep />);
    expect(screen.getByRole("link", { name: "Open one step from step 200" })).toHaveAttribute("href", `/runs/${RUN}/one-step?step=200`);
    expect(screen.getByRole("link", { name: "Open one step from fresh weights" })).toHaveAttribute("href", `/runs/${RUN}/one-step`);
  });

  it("offers none for a kind without it", () => {
    renderWithApp(<CheckpointList runId={RUN} checkpoints={[100]} evals={[]} interval={100} />);
    expect(screen.queryByRole("link", { name: /one step/ })).not.toBeInTheDocument();
  });
});
