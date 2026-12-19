import { readFileSync } from "node:fs";
import { act, fireEvent, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { Route, Routes } from "react-router";
import { beforeEach, describe, expect, it } from "vitest";
import type { KindInfo, OneStepRequest, OneStepResult, RunInfo } from "../../api/types";
import { eventSources, fakeEventSource, fakeFetch, type Route as FakeRoute, type Routes as FakeRoutes } from "../../test/fakes";
import { expectEveryControlExplained } from "../../test/explained";
import { renderWithApp } from "../../test/render";
import { CheckpointList } from "./CheckpointList";
import { seedProblemOf, sameAsTheRun } from "./OneStep";
import { rounded, written } from "./oneStepHelpers";
import { dropoutRun, fromCheckpoint, run, threeSteps, withDropout } from "./oneStepFixtures";
import { RunsScreen } from "./RunsScreen";

const RUN = run.id;
const POST = `POST /api/runs/${RUN}/one-step`;

const gpt = { id: "gpt", name: "Text generator (GPT)", capabilities: ["generate"], explore_panels: [], abilities: ["walkthrough", "one_step"], settings: { presets: {}, fields: [] } } as KindInfo;

// The actual loss excerpt guards against a stale forward-stage marker.
const modelSource = readFileSync("../server/modellab/model/gpt.py", "utf8").split("\n");
const lossStart = modelSource.indexOf("# [excerpt: loss]") + 1;
const lossEnd = modelSource.indexOf("# [/excerpt]", lossStart);
const lossSource = modelSource.slice(lossStart, lossEnd).join("\n").trimEnd();

// Short fixtures for the other training stages.
const code: Record<string, string> = {
  get_batch: "def get_batch(ids, batch_size, block_size, generator):\n    inputs = torch.stack(...)\n    targets = torch.stack(...)",
  loss: lossSource,
  training_step: "def compute_gradients(model, optimiser, inputs, targets):\n    loss.backward()\n    optimiser.step()",
  optimiser: 'groups = [\n    {"params": decayed, "weight_decay": weight_decay},\n    {"params": not_decayed, "weight_decay": 0.0},\n]',
  lr_schedule: "if step < warmup_steps:\n    return base_lr * step / warmup_steps\nreturn final_lr + (base_lr - final_lr) * shape",
  evaluate: "model.eval()\nwith torch.no_grad():",
};
const excerpts: FakeRoutes = Object.fromEntries(
  Object.entries(code).map(([name, text]) => [`/api/source/${name}`, { body: { name, file: name === "loss" ? "server/modellab/model/gpt.py" : "server/modellab/training/loop.py", start_line: name === "loss" ? lossStart + 1 : 100, code: text } }]),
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
  it("reproduces the displayed checkpoint, batch, step count and resolved weight", async () => {
    const snippets: unknown[] = [];
    const { all } = routes((request) => ({ body: stepsOf(request.steps) }), {
      "POST /api/snippets/one_step": (init) => {
        snippets.push(JSON.parse(String(init?.body)));
        return { body: { name: "one_step", code: "print(1)", expects: "The last step's loss." } };
      },
    });
    fakeFetch(all);
    renderAt(`/runs/${RUN}/one-step?step=100&seed=7&steps=2`);
    const button = await screen.findByRole("button", { name: "Reproduce this in Python" });
    expect(snippets).toEqual([]);
    await userEvent.click(button);
    const body = { run_id: RUN, step: 100, seed: 7, train_steps: 2, weight: { parameter: threeSteps.update.parameter, index: threeSteps.update.index } };
    await waitFor(() => expect(snippets).toEqual([body]));
    await userEvent.click(screen.getAllByRole("button", { name: "Step again" })[0] as HTMLElement);
    await waitFor(() => expect(snippets.at(-1)).toEqual({ ...body, train_steps: 3 }));
  });

  it("says what a training step is, with this run's own sizes, before the controls", async () => {
    const { all } = routes(() => ({ body: fromCheckpoint }));
    fakeFetch(all);
    renderAt(`/runs/${RUN}/one-step`);
    const intro = await screen.findByRole("region", { name: "What one training step does" });
    const stages = within(intro).getAllByRole("listitem").map(item => item.textContent);
    expect(stages).toEqual([
      "BatchTake 32 windows of 64 tokens from the training text.",
      "ForwardThe model guesses each next token; the loss measures how wrong it was.",
      "BackwardEvery weight gets a gradient: which way, and how strongly, to move to lower the loss.",
      "UpdateAdamW moves every weight a small step, steered by its gradients so far; the learning rate sets how far. If the gradients' total size is over 1, they are all scaled down together to about 1 first.",
    ]);
    expect(intro).toHaveTextContent("This run is set to repeat it 300 times.");
    const start = screen.getByRole("combobox", { name: "Start from" });
    expect(intro.compareDocumentPosition(start) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
  });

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
    const index = screen.getByRole("spinbutton", { name: "Index" });
    expect(index).toHaveAccessibleDescription(/0 to 63$/);
    await userEvent.clear(index);
    await userEvent.type(index, "5");
    expectEveryControlExplained();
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
    // Each number's name comes first for a screen reader: "m before, 0.00245619".
    expect(first).toHaveTextContent(`m before, ${written(update.m_before)}`);
    expect(first).toHaveTextContent(`β1, ${written(rounded(update.beta1))}`);
    const last = within(lines).getByRole("listitem", { name: "New value" });
    expect(last).toHaveTextContent(`= New value, ${written(update.new_value)}`);
    expect(within(lines).getByRole("listitem", { name: "Learning rate, decaying" })).toHaveTextContent(`, ${written(update.lr)}`);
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

  it("marks the actual cross-entropy call in the GPT forward-stage excerpt", async () => {
    const { all } = routes(() => ({ body: fromCheckpoint }));
    fakeFetch(all);
    renderAt(`/runs/${RUN}/one-step?step=200&seed=1`);
    const stage = await screen.findByRole("region", { name: "2. Forward: the loss" });
    const source = await within(stage).findByRole("region", { name: /gpt.py/ });
    expect(source.querySelector("code [aria-current]")).toHaveTextContent("F.cross_entropy(flat_logits, flat_targets)");
  });

  it("shades each target by its loss and reads one out when chosen", async () => {
    const { all } = routes(() => ({ body: fromCheckpoint }));
    fakeFetch(all);
    renderAt(`/runs/${RUN}/one-step?step=200&seed=1`);
    const strip = await screen.findByRole("listbox", { name: "Targets shaded by their loss in window 0" });
    expectEveryControlExplained();
    // Before anything is pressed, the first target is read out with its real numbers.
    const first = fromCheckpoint.forward.per_position[0]?.[0] ?? 0;
    expect(screen.getByText(/Window 0, position 0/)).toHaveTextContent(first.toFixed(3));
    const loss = fromCheckpoint.forward.per_position[0]?.[3] ?? 0;
    await userEvent.click(within(strip).getAllByRole("option")[3] as HTMLElement);
    expect(screen.getByText(/Window 0, position 3/)).toHaveTextContent(loss.toFixed(3));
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

  it.each([
    ["?step=0", "0"],
    ["", "0"],
    ["?step=12", "12"],
    ["?step=-1", "-1"],
    ["?step=", ""],
  ])("links an encoder One step address with step suffix %j without a GPT request", async (suffix, step) => {
    const { all, requests } = routes(() => ({ body: fromCheckpoint }), {
      [`/api/runs/${RUN}`]: { body: { ...run, kind: "embedding", checkpoints: [0, 24] } },
    });
    fakeFetch(all);
    renderAt(`/runs/${RUN}/one-step${suffix}`);
    expect(await screen.findByRole("link", { name: "Inspect encoder" }))
      .toHaveAttribute("href", `/embeddings/inspect?run=${RUN}&step=${step}`);
    expect(requests).toHaveLength(0);
    expect(screen.queryByRole("combobox")).not.toBeInTheDocument();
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

  it("offers the largest-gradient weight when the server refuses the weight asked for", async () => {
    const refusal = { code: "bad_weight", message: "ln_f.weight has the shape [64], so [99] is not one of its weights.", hint: "Give 1 whole numbers." };
    const { all, requests } = routes((request) => (request.weight === "largest" ? { body: fromCheckpoint } : { status: 400, body: { error: refusal } }));
    fakeFetch(all);
    renderAt(`/runs/${RUN}/one-step?step=200&weight=ln_f.weight&index=99`);
    expect(await screen.findByRole("alert")).toHaveTextContent("is not one of its weights");
    await userEvent.click(screen.getByRole("button", { name: "Show the weight with the largest gradient" }));
    await waitFor(() => expect(requests.at(-1)?.weight).toBe("largest"));
    expect(await screen.findByText(/Step/, { selector: ".one-step__summary" })).toBeInTheDocument();
  });

  it("offers the starts there are when the checkpoint was removed meanwhile", async () => {
    const refusal = { code: "checkpoint_not_found", message: "The checkpoint of run 2e74891d5f3e at step 200 was removed while it was being opened.", hint: "Choose one of the run's saved checkpoints." };
    const { all } = routes(() => ({ status: 404, body: { error: refusal } }));
    fakeFetch(all);
    renderAt(`/runs/${RUN}/one-step?step=200`);
    expect(await screen.findByRole("alert")).toHaveTextContent("was removed while it was being opened");
    expect(screen.getByRole("link", { name: "From fresh weights" })).toHaveAttribute("href", `/runs/${RUN}/one-step`);
    expect(screen.getByRole("link", { name: "From the checkpoint at step 300" })).toBeInTheDocument();
  });

  it("says a queued run can be stepped from its fresh weights", async () => {
    const queued: RunInfo = { ...run, status: "queued", checkpoints: [], snapshots: [] };
    const { all } = routes(() => ({ body: fromCheckpoint }), { [`/api/runs/${RUN}`]: { body: queued } });
    fakeFetch(all);
    renderAt(`/runs/${RUN}/one-step`);
    expect(await screen.findByText(/This run is waiting to train\. It has no checkpoints yet, but one step from its fresh weights works now/)).toBeInTheDocument();
  });

  it("shows the server's note when a training run may have changed the step's random draws", async () => {
    const note = "A training run with dropout is using the same random generator on the CPU, so this step's dropout may not repeat exactly.";
    const { all } = routes(() => ({ body: { ...withDropout, deterministic: false, note } }));
    const fetch = fakeFetch(all);
    renderAt(`/runs/${RUN}/one-step?step=100&seed=3`);
    expect(await screen.findByText(note)).toBeInTheDocument();
    await userEvent.click(screen.getByRole("button", { name: "Reproduce this in Python" }));
    expect(await screen.findByText("Nothing to reproduce yet")).toBeInTheDocument();
    expect(fetch.mock.calls.some(([url]) => String(url).includes("/api/snippets/"))).toBe(false);
  });

  it("refuses a seed the server cannot take, saying why, and asks nothing", async () => {
    const { all, requests } = routes(() => ({ body: fromCheckpoint }));
    fakeFetch(all);
    renderAt(`/runs/${RUN}/one-step?step=200&seed=1`);
    await screen.findByText(/Step/, { selector: ".one-step__summary" });
    const field = screen.getByRole("textbox", { name: /Batch seed/ });
    await userEvent.clear(field);
    await userEvent.type(field, "99999999999999999999");
    await userEvent.click(screen.getByRole("button", { name: "Use this batch" }));
    expect(screen.getByText(/A seed is a whole number from 0 to 9,007,199,254,740,991/)).toBeInTheDocument();
    expect(field).toHaveAttribute("aria-invalid", "true");
    expect(requests).toHaveLength(1);
    expect(seedProblemOf("12")).toBeNull();
    expect(seedProblemOf("")).toBeNull();
    expect(seedProblemOf("-3")).not.toBeNull();
  });

  it("says a step on the run's own batch is the run's step only when that is known", () => {
    const onCpu: RunInfo = { ...run, config: { ...run.config, device: "cpu" } };
    expect(sameAsTheRun({ ...fromCheckpoint, seed: null }, onCpu)).toBe("It is the very step the run took next, number for number.");
    expect(sameAsTheRun({ ...fromCheckpoint, seed: null, from_step: null }, onCpu)).toBe("It is the run's own first step, number for number.");
    // "auto" with no summary yet: a session may have used a GPU.
    const auto: RunInfo = { ...run, config: { ...run.config, device: "auto" }, hardware_summary: null };
    expect(sameAsTheRun({ ...fromCheckpoint, seed: null }, auto)).toBe("It is the run's very next batch; if the run trained on a GPU, its own step differs a little, in the last figures.");
    // A GPU named in the settings, before any summary is written.
    const cuda: RunInfo = { ...run, config: { ...run.config, device: "cuda" }, hardware_summary: null };
    expect(sameAsTheRun({ ...fromCheckpoint, seed: null }, cuda)).toMatch(/The run trained on cuda/);
    // A summary naming a GPU, with "auto" in the settings.
    const lastOnGpu: RunInfo = { ...auto, hardware_summary: { ...(run.hardware_summary ?? {}), device: "mps" } as RunInfo["hardware_summary"] };
    expect(sameAsTheRun({ ...fromCheckpoint, seed: null }, lastOnGpu)).toMatch(/The run trained on mps/);
    expect(sameAsTheRun({ ...withDropout, seed: null }, { ...dropoutRun, config: { ...dropoutRun.config, device: "cpu" } })).toMatch(
      /very next batch\. One step starts a fresh CPU dropout stream from the seed\. The training debugger can use recorded dropout state/,
    );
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
  it("shows that an active opted-in run is waiting for the starting weights", () => {
    renderWithApp(<CheckpointList runId={RUN} checkpoints={[]} evals={[]} interval={100} initialSaveState="waiting" />);
    expect(screen.getByText(/Starting weights appear once the run saves them before its first update/)).toBeInTheDocument();
  });

  it("labels the saved zero and leaves its unmeasured losses empty", () => {
    renderWithApp(<CheckpointList runId={RUN} checkpoints={[0, 2]} evals={[]} interval={2} oneStep />);
    const initial = screen.getByRole("rowheader", { name: "0 · starting weights" }).closest("tr")!;
    expect(within(initial).getAllByRole("cell").slice(0, 2).map(cell => cell.textContent)).toEqual(["–", "–"]);
    expect(within(initial).getByRole("link", { name: "Open step 0 in Explore" })).toHaveAttribute("href", `/explore?run=${RUN}&step=0`);
  });

  it("links each full checkpoint, and fresh weights, to one step when the kind offers it", () => {
    renderWithApp(<CheckpointList runId={RUN} checkpoints={[100, 200]} evals={[]} interval={100} oneStep />);
    expect(screen.getByRole("link", { name: "Open one step from step 200" })).toHaveAttribute("href", `/runs/${RUN}/one-step?step=200`);
    expect(screen.getByRole("link", { name: "Open one step from fresh weights" })).toHaveAttribute("href", `/runs/${RUN}/one-step`);
  });

  it("lists a recorded save whose file is gone, with nothing to open", () => {
    renderWithApp(<CheckpointList runId={RUN} checkpoints={[0, 200]} removed={[100]} evals={[]} interval={100} />);
    const row = screen.getByRole("row", { name: /^100/ });
    expect(row).toHaveTextContent("Saved during training; the file is no longer among the run's saves");
    expect(within(row).queryByRole("link")).not.toBeInTheDocument();
    expect(screen.getAllByRole("row").map(item => item.firstElementChild?.textContent)).toEqual(["Step", "200", "100", "0 · starting weights"]);
  });

  it("lists recorded checkpoints whose files are all gone rather than saying none was saved yet", () => {
    renderWithApp(<CheckpointList runId={RUN} checkpoints={[]} removed={[100, 200]} evals={[]} interval={100} />);
    expect(screen.queryByText(/No checkpoint yet/)).not.toBeInTheDocument();
    expect(screen.getByRole("row", { name: /^200/ })).toHaveTextContent("Saved during training; the file is no longer among the run's saves");
    expect(screen.getByRole("row", { name: /^100/ })).toHaveTextContent("Saved during training");
  });

  it("offers none for a kind without it", () => {
    renderWithApp(<CheckpointList runId={RUN} checkpoints={[100]} evals={[]} interval={100} />);
    expect(screen.queryByRole("link", { name: /one step/ })).not.toBeInTheDocument();
  });
});
